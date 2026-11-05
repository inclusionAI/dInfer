"""Context-independent token effects for the small SchemaPDA RTN.

These immutable values describe effects from one *local* byte-ready program
counter.  The compiler in :mod:`effect_compiler` does not enumerate parser
configurations or a tokenizer vocabulary.  The incoming persistent return
stack and absolute JSON-container depth are represented as an opaque boundary.
An effect is reusable whenever consuming the token stays above that boundary;
reaching a rule return that would pop the boundary is recorded as an explicit
residual and must be replayed by the full parser.

The continuation representation is exact rather than an allowed/rejected
bit.  Each continuation retains the local return frames pushed while consuming
the token and its own container-depth path summary.  This is the information a
target-aware forward/backward reducer needs to recover the precise target
configuration without expanding a global configuration-by-vocabulary table.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .actions import ChoiceOp, ChoiceSpec, SemanticChoiceSpec


class LocalTokenEffectRequiresExactReplay(RuntimeError):
    """The token crossed the opaque caller-stack boundary.

    Catching this exception is not permission to approximate the transition.
    The caller must invoke the reference byte-by-byte parser for the complete
    token and source configuration.
    """


@dataclass(frozen=True, order=True, slots=True)
class LocalTokenEffectKey:
    """Stable cache key for one local RTN state and decoder token bytes."""

    program_fingerprint: str
    source_pc: int
    token_bytes: bytes

    def __post_init__(self) -> None:
        if not self.program_fingerprint:
            raise ValueError("program_fingerprint must be non-empty")
        if isinstance(self.source_pc, bool) or not isinstance(self.source_pc, int):
            raise TypeError("source_pc must be an integer")
        if not isinstance(self.token_bytes, bytes):
            raise TypeError("token_bytes must be immutable bytes")

    @classmethod
    def _from_compiler(
        cls,
        program_fingerprint: str,
        source_pc: int,
        token_bytes: bytes,
    ) -> LocalTokenEffectKey:
        result = object.__new__(cls)
        object.__setattr__(result, "program_fingerprint", program_fingerprint)
        object.__setattr__(result, "source_pc", source_pc)
        object.__setattr__(result, "token_bytes", token_bytes)
        return result


@dataclass(frozen=True, order=True, slots=True)
class LocalTokenContinuation:
    """One exact local outcome after all token bytes have been consumed.

    ``local_return_pcs`` is ordered from the oldest (bottom) to the newest
    (top) frame.  It can therefore be appended to any concrete incoming
    persistent stack without inspecting that stack.  Depth summaries are
    relative to the source thread's container depth and include the initial
    zero prefix.
    """

    target_pc: int
    local_return_pcs: tuple[int, ...]
    net_container_delta: int
    minimum_prefix_container_delta: int
    choice_ops: tuple[ChoiceOp, ...] = ()
    semantic_total_pushes: int = 0
    semantic_peak_excursion: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.target_pc, bool) or not isinstance(self.target_pc, int):
            raise TypeError("target_pc must be an integer")
        if any(
            isinstance(pc, bool) or not isinstance(pc, int)
            for pc in self.local_return_pcs
        ):
            raise TypeError("local_return_pcs must contain integers")
        if self.minimum_prefix_container_delta > 0:
            raise ValueError(
                "minimum_prefix_container_delta must include the zero prefix"
            )
        if self.minimum_prefix_container_delta > self.net_container_delta:
            raise ValueError(
                "minimum_prefix_container_delta cannot exceed the final delta"
            )
        if any(not isinstance(op, ChoiceOp) for op in self.choice_ops):
            raise TypeError("choice_ops must contain ChoiceOp values")
        if self.semantic_total_pushes < max(0, self.net_container_delta):
            raise ValueError("semantic_total_pushes is smaller than net growth")
        if self.semantic_peak_excursion < max(0, self.net_container_delta):
            raise ValueError("semantic_peak_excursion is smaller than final depth")
        if self.semantic_peak_excursion > self.semantic_total_pushes:
            raise ValueError("semantic peak cannot exceed total pushes")

    @property
    def is_stack_neutral(self) -> bool:
        return not self.local_return_pcs

    @classmethod
    def _from_compiler(
        cls,
        thread: _AbstractThread,
    ) -> LocalTokenContinuation:
        result = object.__new__(cls)
        object.__setattr__(result, "target_pc", thread.pc)
        object.__setattr__(result, "local_return_pcs", thread.local_return_pcs)
        object.__setattr__(result, "net_container_delta", thread.net_container_delta)
        object.__setattr__(
            result,
            "minimum_prefix_container_delta",
            thread.minimum_prefix_container_delta,
        )
        object.__setattr__(result, "choice_ops", thread.choice_ops)
        object.__setattr__(
            result,
            "semantic_total_pushes",
            thread.semantic_total_pushes,
        )
        object.__setattr__(
            result,
            "semantic_peak_excursion",
            thread.semantic_peak_excursion,
        )
        return result


@dataclass(frozen=True, order=True, slots=True)
class ContextDependentTokenResidual:
    """A locally viable path that needs the unknown caller/base stack.

    ``bytes_consumed`` identifies where the first opaque pop was required.
    The remaining bytes, if any, can only be interpreted after that pop and
    are intentionally not guessed here.
    """

    bytes_consumed: int
    net_container_delta: int
    minimum_prefix_container_delta: int
    choice_ops: tuple[ChoiceOp, ...] = ()
    semantic_total_pushes: int = 0
    semantic_peak_excursion: int = 0

    def __post_init__(self) -> None:
        if (
            isinstance(self.bytes_consumed, bool)
            or not isinstance(self.bytes_consumed, int)
            or self.bytes_consumed < 0
        ):
            raise ValueError("bytes_consumed must be a non-negative integer")
        if self.minimum_prefix_container_delta > 0:
            raise ValueError(
                "minimum_prefix_container_delta must include the zero prefix"
            )
        if self.minimum_prefix_container_delta > self.net_container_delta:
            raise ValueError(
                "minimum_prefix_container_delta cannot exceed the current delta"
            )
        if any(not isinstance(op, ChoiceOp) for op in self.choice_ops):
            raise TypeError("choice_ops must contain ChoiceOp values")
        if self.semantic_total_pushes < max(0, self.net_container_delta):
            raise ValueError("semantic_total_pushes is smaller than net growth")
        if self.semantic_peak_excursion < max(0, self.net_container_delta):
            raise ValueError("semantic_peak_excursion is smaller than final depth")
        if self.semantic_peak_excursion > self.semantic_total_pushes:
            raise ValueError("semantic peak cannot exceed total pushes")


@dataclass(frozen=True, slots=True)
class LocalTokenEffect:
    """Immutable exact effect of token bytes on one local byte-ready PC."""

    key: LocalTokenEffectKey
    continuations: tuple[LocalTokenContinuation, ...]
    residuals: tuple[ContextDependentTokenResidual, ...] = ()

    def __post_init__(self) -> None:
        if tuple(sorted(set(self.continuations))) != self.continuations:
            raise ValueError("continuations must be sorted and unique")
        if tuple(sorted(set(self.residuals))) != self.residuals:
            raise ValueError("residuals must be sorted and unique")
        token_length = len(self.key.token_bytes)
        if any(item.bytes_consumed > token_length for item in self.residuals):
            raise ValueError("residual bytes_consumed exceeds token length")

    @property
    def is_stack_neutral(self) -> bool:
        return all(item.is_stack_neutral for item in self.continuations)

    @property
    def minimum_prefix_container_delta(self) -> int | None:
        """Most negative represented prefix, for diagnostics only.

        Application uses each continuation's own threshold.  This aggregate
        must not be used to discard all alternatives when only one path would
        underflow.
        """

        values = [
            item.minimum_prefix_container_delta for item in self.continuations
        ]
        values.extend(
            item.minimum_prefix_container_delta for item in self.residuals
        )
        return min(values) if values else None

    def requires_exact_replay(self, *, container_depth: int) -> bool:
        """Whether a residual path is viable at ``container_depth``."""

        if (
            isinstance(container_depth, bool)
            or not isinstance(container_depth, int)
            or container_depth < 0
        ):
            raise ValueError("container_depth must be a non-negative integer")
        return any(
            container_depth + residual.minimum_prefix_container_delta >= 0
            for residual in self.residuals
        )

    @classmethod
    def _from_compiler(
        cls,
        key: LocalTokenEffectKey,
        continuations: tuple[LocalTokenContinuation, ...],
        residuals: tuple[ContextDependentTokenResidual, ...],
    ) -> LocalTokenEffect:
        result = object.__new__(cls)
        object.__setattr__(result, "key", key)
        object.__setattr__(result, "continuations", continuations)
        object.__setattr__(result, "residuals", residuals)
        return result


@dataclass(frozen=True, order=True, slots=True)
class _AbstractThread:
    pc: int
    # Bottom-to-top frames pushed since the opaque incoming-stack boundary.
    local_return_pcs: tuple[int, ...]
    net_container_delta: int
    minimum_prefix_container_delta: int
    choice_ops: tuple[ChoiceOp, ...] = ()
    semantic_total_pushes: int = 0
    semantic_peak_excursion: int = 0


@dataclass(frozen=True, slots=True)
class LocalTokenEffectCursor:
    """Immutable local-RTN state after one shared token-byte prefix.

    Cursors are safe to retain along one lexicographic prefix path and roll
    back to an LCP branch.  They never inspect a concrete persistent return
    stack.  Residual witnesses remain part of the cursor because a later
    suffix cannot recover a path that already crossed the opaque boundary.
    """

    program_fingerprint: str
    source_pc: int
    bytes_consumed: int
    active_threads: tuple[_AbstractThread, ...]
    residuals: tuple[ContextDependentTokenResidual, ...]
    # Compiler-owned cursors carry a stable integer handle for the immutable
    # ``active_threads`` tuple.  It is deliberately excluded from semantic
    # equality/order: direct construction and cursors produced by older
    # callers remain equivalent, while the vocabulary-trie hot path can use
    # ``(state_id, byte)`` instead of repeatedly hashing a rich thread tuple.
    active_thread_state_id: int | None = field(
        default=None,
        compare=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        if not self.program_fingerprint:
            raise ValueError("program_fingerprint must be non-empty")
        if isinstance(self.source_pc, bool) or not isinstance(self.source_pc, int):
            raise TypeError("source_pc must be an integer")
        if (
            isinstance(self.bytes_consumed, bool)
            or not isinstance(self.bytes_consumed, int)
            or self.bytes_consumed < 0
        ):
            raise ValueError("bytes_consumed must be a non-negative integer")
        if tuple(sorted(set(self.active_threads))) != self.active_threads:
            raise ValueError("active_threads must be sorted and unique")
        if tuple(sorted(set(self.residuals))) != self.residuals:
            raise ValueError("residuals must be sorted and unique")
        if self.active_thread_state_id is not None and (
            isinstance(self.active_thread_state_id, bool)
            or not isinstance(self.active_thread_state_id, int)
            or self.active_thread_state_id < 0
        ):
            raise ValueError(
                "active_thread_state_id must be a non-negative integer or None"
            )

    @classmethod
    def _from_compiler(
        cls,
        *,
        program_fingerprint: str,
        source_pc: int,
        bytes_consumed: int,
        active_threads: tuple[_AbstractThread, ...],
        residuals: tuple[ContextDependentTokenResidual, ...],
        active_thread_state_id: int,
    ) -> LocalTokenEffectCursor:
        """Construct from already-normalized compiler-owned values.

        ``LocalTokenEffectCompiler`` creates these tuples from sorted maps and
        sets and is the sole caller of this private path.  Re-running the
        public dataclass validation after every shared trie byte would sort
        and hash the same immutable tuples hundreds of thousands of times for
        a real tokenizer.  Public/direct construction keeps the full
        fail-closed validation in :meth:`__post_init__`.
        """

        result = object.__new__(cls)
        object.__setattr__(result, "program_fingerprint", program_fingerprint)
        object.__setattr__(result, "source_pc", source_pc)
        object.__setattr__(result, "bytes_consumed", bytes_consumed)
        object.__setattr__(result, "active_threads", active_threads)
        object.__setattr__(result, "residuals", residuals)
        object.__setattr__(
            result,
            "active_thread_state_id",
            active_thread_state_id,
        )
        return result

def local_program_fingerprint(
    byte_edges: Sequence[Mapping[int, Sequence[tuple[int, int]]]],
    epsilon_edges: Sequence[Sequence[int]],
    call_edges: Sequence[Sequence[tuple[int, int]]],
    rule_accepts: frozenset[int] | set[int],
    choice_edges: Sequence[Sequence[tuple[int, ChoiceOp]]] | None = None,
    choice_specs: Sequence[ChoiceSpec] = (),
    semantic_choice_specs: Sequence[SemanticChoiceSpec] = (),
) -> str:
    """Hash the complete immutable local RTN program semantics."""

    return _local_program_fingerprint(
        byte_edges,
        epsilon_edges,
        call_edges,
        rule_accepts,
        choice_edges,
        tuple(
            (spec.field_count, spec.required_mask)
            for spec in choice_specs
        ),
        tuple(
            (spec.kind, spec.path, spec.alternative_count)
            for spec in semantic_choice_specs
        ),
        version=3,
    )


def local_effect_program_fingerprint(
    byte_edges: Sequence[Mapping[int, Sequence[tuple[int, int]]]],
    epsilon_edges: Sequence[Sequence[int]],
    call_edges: Sequence[Sequence[tuple[int, int]]],
    rule_accepts: frozenset[int] | set[int],
    choice_edges: Sequence[Sequence[tuple[int, ChoiceOp]]] | None = None,
    choice_specs: Sequence[ChoiceSpec] = (),
    semantic_choice_specs: Sequence[SemanticChoiceSpec] = (),
) -> str:
    """Hash only semantics needed to classify immutable token effects.

    ``required_mask`` is deliberately a link-time choice-environment guard.
    It changes whether a ``close`` program applies to one concrete seen mask,
    but it changes neither byte traversal nor the emitted ``ChoiceOp``.  Two
    otherwise identical parameterized object programs can therefore share
    token-effect and projection artifacts while retaining distinct complete
    grammar identities and accepting languages.
    """

    return _local_program_fingerprint(
        byte_edges,
        epsilon_edges,
        call_edges,
        rule_accepts,
        choice_edges,
        tuple((spec.field_count,) for spec in choice_specs),
        tuple(
            (spec.kind, spec.path, spec.alternative_count)
            for spec in semantic_choice_specs
        ),
        version=2,
    )


def _local_program_fingerprint(
    byte_edges: Sequence[Mapping[int, Sequence[tuple[int, int]]]],
    epsilon_edges: Sequence[Sequence[int]],
    call_edges: Sequence[Sequence[tuple[int, int]]],
    rule_accepts: frozenset[int] | set[int],
    choice_edges: Sequence[Sequence[tuple[int, ChoiceOp]]] | None,
    choice_spec_rows: tuple[tuple[int, ...], ...],
    semantic_choice_spec_rows: tuple[tuple[object, ...], ...],
    *,
    version: int,
) -> str:
    """Encode one RTN identity without consulting parser runtime objects."""

    if choice_edges is None:
        choice_edges = ((),) * len(byte_edges)
    if len(choice_edges) != len(byte_edges):
        raise ValueError("choice-edge table must align with RTN states")
    canonical = {
        "version": version,
        "byte_edges": [
            [
                [byte, [[target, delta] for target, delta in targets]]
                for byte, targets in sorted(edges.items())
            ]
            for edges in byte_edges
        ],
        "epsilon_edges": [list(edges) for edges in epsilon_edges],
        "call_edges": [
            [[callee, return_pc] for callee, return_pc in edges]
            for edges in call_edges
        ],
        "choice_specs": choice_spec_rows,
        "semantic_choice_specs": semantic_choice_spec_rows,
        "choice_edges": [
            [
                [target, op.kind, op.spec_id, op.field_index]
                for target, op in edges
            ]
            for edges in choice_edges
        ],
        "rule_accepts": sorted(rule_accepts),
    }
    encoded = json.dumps(
        canonical,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")
    return encoded.hex()



__all__ = [
    "ContextDependentTokenResidual",
    "LocalTokenContinuation",
    "LocalTokenEffect",
    "LocalTokenEffectCursor",
    "LocalTokenEffectKey",
    "LocalTokenEffectRequiresExactReplay",
    "local_effect_program_fingerprint",
    "local_program_fingerprint",
]
