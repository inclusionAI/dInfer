"""Exact token effects for arbitrary finite deterministic byte programs.

The byte program is deliberately small and structural: integer states,
partial byte transitions, and explicit accepting states.  Missing transitions
reject.  A transition may instead cross an opaque ``RESIDUAL`` boundary;
such an effect is kept explicit and is never approximated.

For one immutable program and decoded vocabulary, this module compiles the
token-induced transformation of *all* finite states in one pass.  Vocabulary
entries are visited in byte-lexicographic order, so their LCP table shares
prefix work.  A concrete source state later projects one column from this
shared artifact instead of replaying the entire vocabulary again.
"""

from __future__ import annotations

from array import array
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from struct import pack
from types import MappingProxyType
from typing import TypeAlias

import numpy as np

from .cache import BoundedSingleFlightLRU
from .decoded_vocab import DecodedVocabIndex, _packed_readonly_uint

FINITE_STATE_TOKEN_EFFECTS_VERSION = "finite-state-token-effects-v2-packed"
FINITE_TRANSFORMATION_CACHE_MAXSIZE = 32
FINITE_PACKED_TRANSITION_TABLE_MAX_CELLS = 8_388_608
_PROGRAM_FINGERPRINT_DOMAIN = b"fa_decode.partial-byte-program.v1\0"


class FiniteStateBoundary(Enum):
    """Non-state outcomes of a partial finite byte transition."""

    REJECT = "reject"
    RESIDUAL = "residual"


REJECT = FiniteStateBoundary.REJECT
RESIDUAL = FiniteStateBoundary.RESIDUAL
FiniteStateOutcome: TypeAlias = int | FiniteStateBoundary


def _validate_state(value: object, *, num_states: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value < num_states:
        raise ValueError(f"{name} must be in [0, {num_states})")
    return value


def _validate_transformation_limit(value: int | None) -> int | None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
    ):
        raise ValueError("max_distinct_transformations must be positive")
    return value


class PartialDeterministicByteProgram:
    """Immutable partial deterministic machine over individual bytes.

    ``transitions`` maps ``source -> {byte -> target}``.  A target is another
    integer state, ``RESIDUAL``, or ``REJECT``.  Explicit ``REJECT`` entries
    are normalized away, making them fingerprint-equivalent to missing edges.
    The optional ``name`` is diagnostic only and never affects semantics or
    cache identity.
    """

    __slots__ = (
        "_accept_states",
        "_all_states",
        "_fingerprint_sha256",
        "_frozen",
        "_rows",
        "has_residual_boundaries",
        "name",
        "num_states",
        "start_state",
    )

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError("PartialDeterministicByteProgram is immutable")
        object.__setattr__(self, name, value)

    def __init__(
        self,
        num_states: int,
        start_state: int,
        accept_states: Sequence[int] | set[int] | frozenset[int],
        transitions: Mapping[int, Mapping[int, int | FiniteStateBoundary]],
        *,
        name: str | None = None,
    ) -> None:
        if isinstance(num_states, bool) or not isinstance(num_states, int):
            raise TypeError("num_states must be an integer")
        if not 0 < num_states < (1 << 32):
            raise ValueError("num_states must be in [1, 2**32)")
        if not isinstance(transitions, Mapping):
            raise TypeError("transitions must be a mapping")
        if name is not None and not isinstance(name, str):
            raise TypeError("name must be a string or None")

        checked_start = _validate_state(
            start_state, num_states=num_states, name="start_state"
        )
        try:
            accept_iterator = iter(accept_states)
        except TypeError as error:
            raise TypeError("accept_states must be iterable") from error
        checked_accept = frozenset(
            _validate_state(state, num_states=num_states, name="accept state")
            for state in accept_iterator
        )

        mutable_rows: list[dict[int, int | FiniteStateBoundary]] = [
            {} for _ in range(num_states)
        ]
        has_residual = False
        for raw_source, raw_row in transitions.items():
            source = _validate_state(
                raw_source, num_states=num_states, name="transition source"
            )
            if not isinstance(raw_row, Mapping):
                raise TypeError("each transition row must be a mapping")
            row = mutable_rows[source]
            for byte, raw_target in raw_row.items():
                if isinstance(byte, bool) or not isinstance(byte, int):
                    raise TypeError("transition bytes must be integers")
                if not 0 <= byte <= 0xFF:
                    raise ValueError("transition bytes must be in [0, 255]")
                if isinstance(raw_target, bool):
                    raise TypeError("transition targets cannot be booleans")
                if isinstance(raw_target, int):
                    target: int | FiniteStateBoundary = _validate_state(
                        raw_target,
                        num_states=num_states,
                        name="transition target",
                    )
                elif raw_target is RESIDUAL:
                    target = RESIDUAL
                    has_residual = True
                elif raw_target is REJECT:
                    # A missing edge already has exactly these semantics.
                    continue
                else:
                    raise TypeError(
                        "transition targets must be states, REJECT, or RESIDUAL"
                    )
                row[byte] = target

        rows = tuple(
            MappingProxyType(dict(sorted(row.items()))) for row in mutable_rows
        )
        # Keep the exact canonical spelling once; no attestation pass.
        identity = bytearray(_PROGRAM_FINGERPRINT_DOMAIN)
        identity.extend(pack(">II", num_states, checked_start))
        identity.extend(pack(">I", len(checked_accept)))
        for state in sorted(checked_accept):
            identity.extend(pack(">I", state))
        identity.extend(pack(">Q", sum(len(row) for row in rows)))
        for source, row in enumerate(rows):
            for byte, target in row.items():
                identity.extend(pack(">IB", source, byte))
                identity.extend(
                    b"R" if target is RESIDUAL else b"S" + pack(">I", target)
                )

        self.num_states = num_states
        self.start_state = checked_start
        self.name = name
        self._accept_states = checked_accept
        self._rows = rows
        self._all_states = tuple(range(num_states))
        self._fingerprint_sha256 = identity.hex()
        self.has_residual_boundaries = has_residual
        self._frozen = True

    @property
    def fingerprint_sha256(self) -> str:
        return self._fingerprint_sha256

    @property
    def semantics_fingerprint(self) -> str:
        return self._fingerprint_sha256

    @property
    def all_states(self) -> tuple[int, ...]:
        return self._all_states

    @property
    def accept_states(self) -> frozenset[int]:
        return self._accept_states

    def transition(self, state: int, byte: int) -> FiniteStateOutcome:
        checked_state = _validate_state(state, num_states=self.num_states, name="state")
        if isinstance(byte, bool) or not isinstance(byte, int):
            raise TypeError("byte must be an integer")
        if not 0 <= byte <= 0xFF:
            raise ValueError("byte must be in [0, 255]")
        return self._rows[checked_state].get(byte, REJECT)


@dataclass(frozen=True, slots=True)
class FiniteStateTokenEffect:
    """One exact state-local outcome induced by a complete token."""

    outcome: FiniteStateOutcome

    def __post_init__(self) -> None:
        if isinstance(self.outcome, bool):
            raise TypeError("effect outcome cannot be a boolean")
        if not isinstance(self.outcome, (int, FiniteStateBoundary)):
            raise TypeError("effect outcome must be a state, REJECT, or RESIDUAL")
        if isinstance(self.outcome, int) and self.outcome < 0:
            raise ValueError("effect target states must be non-negative")


@dataclass(frozen=True, slots=True)
class FiniteTokenTransformationArtifact:
    """Packed token transformations shared by every state of one program."""

    program_fingerprint: str
    tokenizer_fingerprint: str
    all_states: tuple[int, ...]
    transformation_ids: memoryview
    transformations: tuple[tuple[FiniteStateOutcome, ...], ...]

    def __post_init__(self) -> None:
        if not self.program_fingerprint or not self.tokenizer_fingerprint:
            raise ValueError("artifact fingerprints must be non-empty")
        if not self.all_states:
            raise ValueError("artifact must contain at least one state")
        if self.all_states != tuple(range(len(self.all_states))):
            raise ValueError("artifact states must be contiguous from zero")
        if not isinstance(self.transformation_ids, memoryview):
            raise TypeError("transformation_ids must be a memoryview")
        if (
            not self.transformation_ids.readonly
            or self.transformation_ids.format != "I"
            or self.transformation_ids.ndim != 1
            or not self.transformation_ids.c_contiguous
            or not isinstance(self.transformation_ids.obj, bytes)
        ):
            raise ValueError("transformation_ids must be an immutable bytes-backed uint32 view")
        if not self.transformations:
            raise ValueError("at least one transformation is required")
        width = len(self.all_states)
        if any(len(item) != width for item in self.transformations):
            raise ValueError("every transformation must cover every state")
        if any(
            int(item) >= len(self.transformations) for item in self.transformation_ids
        ):
            raise ValueError("transformation_ids references an unknown value")

    @property
    def entry_count(self) -> int:
        return len(self.transformation_ids)

    @property
    def packed_bytes(self) -> int:
        return self.transformation_ids.nbytes

    def transformation_at(self, entry_index: int) -> tuple[FiniteStateOutcome, ...]:
        if isinstance(entry_index, bool) or not isinstance(entry_index, int):
            raise TypeError("entry_index must be an integer")
        if not 0 <= entry_index < self.entry_count:
            raise IndexError("entry_index is outside the artifact")
        return self.transformations[int(self.transformation_ids[entry_index])]


_TRANSFORMATION_CACHE: BoundedSingleFlightLRU[
    Hashable, FiniteTokenTransformationArtifact
] = BoundedSingleFlightLRU(FINITE_TRANSFORMATION_CACHE_MAXSIZE)


def _compose_transformation(
    program: PartialDeterministicByteProgram,
    transformation: tuple[FiniteStateOutcome, ...],
    byte: int,
) -> tuple[FiniteStateOutcome, ...]:
    return tuple(
        program.transition(outcome, byte) if isinstance(outcome, int) else outcome
        for outcome in transformation
    )


def _build_finite_token_transformations_reference(
    program: PartialDeterministicByteProgram,
    vocabulary: DecodedVocabIndex,
    max_distinct_transformations: int | None,
) -> FiniteTokenTransformationArtifact:
    identity: tuple[FiniteStateOutcome, ...] = program.all_states
    path: list[tuple[FiniteStateOutcome, ...]] = [identity]
    kernel: dict[
        tuple[tuple[FiniteStateOutcome, ...], int],
        tuple[FiniteStateOutcome, ...],
    ] = {}
    transformations: list[tuple[FiniteStateOutcome, ...]] = []
    transformation_to_id: dict[tuple[FiniteStateOutcome, ...], int] = {}
    ids = array("I")
    if ids.itemsize != 4:
        raise RuntimeError("this platform does not provide a four-byte array('I')")
    for (piece, _token_id), packed_lcp in zip(
        vocabulary.entries, vocabulary.lcp_lengths, strict=True
    ):
        lcp = int(packed_lcp)
        if not 0 <= lcp < len(path):
            raise RuntimeError("decoded-vocabulary LCP exceeds transformation path")
        path = path[: lcp + 1]
        current = path[-1]
        suffix = piece[lcp:]
        for suffix_index, byte in enumerate(suffix):
            if not any(isinstance(outcome, int) for outcome in current):
                remaining = len(suffix) - suffix_index
                path.extend((current,) * remaining)
                break
            key = (current, byte)
            next_transformation = kernel.get(key)
            if next_transformation is None:
                next_transformation = _compose_transformation(program, current, byte)
                kernel[key] = next_transformation
            current = next_transformation
            path.append(current)

        transformation_id = transformation_to_id.get(current)
        if transformation_id is None:
            transformation_id = len(transformations)
            if transformation_id >= (1 << 32):
                raise RuntimeError("token transformations exceeded uint32")
            if (
                max_distinct_transformations is not None
                and transformation_id >= max_distinct_transformations
            ):
                raise RuntimeError(
                    "finite token transformations exceeded configured limit "
                    f"{max_distinct_transformations}"
                )
            transformation_to_id[current] = transformation_id
            transformations.append(current)
        ids.append(transformation_id)

    packed_ids = _packed_readonly_uint(ids, name="transformation_ids")
    return FiniteTokenTransformationArtifact(
        program_fingerprint=program.fingerprint_sha256,
        tokenizer_fingerprint=vocabulary.fingerprint_sha256,
        all_states=program.all_states,
        transformation_ids=packed_ids,
        transformations=tuple(transformations),
    )


def _build_finite_token_transformations(
    program: PartialDeterministicByteProgram,
    vocabulary: DecodedVocabIndex,
    max_distinct_transformations: int | None,
) -> FiniteTokenTransformationArtifact:
    """Compile all-state token effects through a packed native transition table.

    The reference implementation above represents every intermediate
    transformation as a Python tuple and composes it with one virtual
    ``program.transition`` call per DFA state and byte.  Previously unseen
    inputs commonly introduce new finite lexical components, so that Python
    product is paid even when the tokenizer byte/LCP assets are already warm.

    Here the two terminal outcomes occupy reserved uint32 codes after the
    program states.  One byte composition is a NumPy gather over an immutable
    ``[state-or-terminal, byte]`` table, while integer transformation IDs make
    the prefix kernel key compact.  Rich tuples and Enum outcomes are
    materialized only for transformations that actually terminate a decoder
    token.  The token-order assignment of public transformation IDs remains
    identical to the reference implementation.
    """

    state_count = program.num_states
    if (
        state_count > (1 << 32) - 2
        or (state_count + 2) * 256 > FINITE_PACKED_TRANSITION_TABLE_MAX_CELLS
    ):
        # Two exact terminal codes must fit beside every state.  The public
        # program also accepts sparse machines too large for a bounded dense
        # byte table.  Retain the authoritative implementation for either
        # valid corner instead of narrowing the contract or risking an
        # unbounded allocation.
        return _build_finite_token_transformations_reference(
            program,
            vocabulary,
            max_distinct_transformations,
        )

    reject_code = state_count
    residual_code = state_count + 1
    transition_table = np.full(
        (state_count + 2, 256),
        reject_code,
        dtype=np.uint32,
    )
    for source, row in enumerate(program._rows):
        for byte, target in row.items():
            transition_table[source, byte] = (
                target if isinstance(target, int) else residual_code
            )
    transition_table[reject_code, :] = reject_code
    transition_table[residual_code, :] = residual_code
    transition_table.setflags(write=False)

    try:
        from ..native import _local_effect
    except ImportError:
        _local_effect = None
    native = getattr(_local_effect, "compile_finite_transformations", None)
    if native is not None and state_count > 0:
        packed_ids, packed_rows = native(
            state_count,
            transition_table,
            vocabulary.piece_offsets,
            vocabulary.packed_piece_bytes,
            vocabulary.lcp_lengths,
            0
            if max_distinct_transformations is None
            else min(max_distinct_transformations, (1 << 64) - 1),
        )
        rows = np.frombuffer(packed_rows, dtype=np.uint32).reshape(-1, state_count)
        transformations = tuple(
            tuple(
                int(v)
                if v < state_count
                else (REJECT if v == state_count else RESIDUAL)
                for v in row
            )
            for row in rows
        )
        return FiniteTokenTransformationArtifact(
            program_fingerprint=program.fingerprint_sha256,
            tokenizer_fingerprint=vocabulary.fingerprint_sha256,
            all_states=program.all_states,
            transformation_ids=memoryview(packed_ids).cast("I"),
            transformations=transformations,
        )

    identity = np.arange(state_count, dtype=np.uint32)
    identity.setflags(write=False)
    packed_states: list[np.ndarray] = [identity]
    packed_state_ids: dict[bytes, int] = {identity.tobytes(): 0}
    packed_state_has_active: list[bool] = [bool(state_count)]
    transition_kernel: dict[tuple[int, int], int] = {}
    path: list[int] = [0]

    transformations: list[tuple[FiniteStateOutcome, ...]] = []
    token_transformation_by_packed_state: dict[int, int] = {}
    ids = array("I")
    if ids.itemsize != 4:
        raise RuntimeError("this platform does not provide a four-byte array('I')")

    for (piece, _token_id), packed_lcp in zip(
        vocabulary.entries,
        vocabulary.lcp_lengths,
        strict=True,
    ):
        lcp = int(packed_lcp)
        if not 0 <= lcp < len(path):
            raise RuntimeError("decoded-vocabulary LCP exceeds transformation path")
        path = path[: lcp + 1]
        current_state_id = path[-1]
        suffix = piece[lcp:]
        for suffix_index, byte in enumerate(suffix):
            if not packed_state_has_active[current_state_id]:
                remaining = len(suffix) - suffix_index
                path.extend((current_state_id,) * remaining)
                break
            kernel_key = (current_state_id, byte)
            next_state_id = transition_kernel.get(kernel_key)
            if next_state_id is None:
                next_values = transition_table[
                    packed_states[current_state_id],
                    byte,
                ]
                packed_key = next_values.tobytes()
                next_state_id = packed_state_ids.get(packed_key)
                if next_state_id is None:
                    next_state_id = len(packed_states)
                    next_values.setflags(write=False)
                    packed_states.append(next_values)
                    packed_state_ids[packed_key] = next_state_id
                    packed_state_has_active.append(
                        bool(np.any(next_values < state_count))
                    )
                transition_kernel[kernel_key] = next_state_id
            current_state_id = next_state_id
            path.append(current_state_id)

        transformation_id = token_transformation_by_packed_state.get(current_state_id)
        if transformation_id is None:
            transformation_id = len(transformations)
            if transformation_id >= (1 << 32):
                raise RuntimeError("token transformations exceeded uint32")
            if (
                max_distinct_transformations is not None
                and transformation_id >= max_distinct_transformations
            ):
                raise RuntimeError(
                    "finite token transformations exceeded configured limit "
                    f"{max_distinct_transformations}"
                )
            rich = tuple(
                int(value)
                if int(value) < state_count
                else (REJECT if int(value) == reject_code else RESIDUAL)
                for value in packed_states[current_state_id]
            )
            token_transformation_by_packed_state[current_state_id] = transformation_id
            transformations.append(rich)
        ids.append(transformation_id)

    packed_ids = _packed_readonly_uint(ids, name="transformation_ids")
    return FiniteTokenTransformationArtifact(
        program_fingerprint=program.fingerprint_sha256,
        tokenizer_fingerprint=vocabulary.fingerprint_sha256,
        all_states=program.all_states,
        transformation_ids=packed_ids,
        transformations=tuple(transformations),
    )


def compile_finite_token_transformations(
    program: PartialDeterministicByteProgram,
    vocabulary: DecodedVocabIndex,
    *,
    max_distinct_transformations: int | None = None,
) -> FiniteTokenTransformationArtifact:

    if not isinstance(program, PartialDeterministicByteProgram):
        raise TypeError("program must be a PartialDeterministicByteProgram")
    if not isinstance(vocabulary, DecodedVocabIndex):
        raise TypeError("vocabulary must be a DecodedVocabIndex")
    max_distinct_transformations = _validate_transformation_limit(
        max_distinct_transformations
    )
    key = (
        FINITE_STATE_TOKEN_EFFECTS_VERSION,
        program.fingerprint_sha256,
        vocabulary.fingerprint_sha256,
        max_distinct_transformations,
    )
    value = _TRANSFORMATION_CACHE.get_or_build(
        key,
        lambda: _build_finite_token_transformations(
            program, vocabulary, max_distinct_transformations
        ),
    )
    assert isinstance(value, FiniteTokenTransformationArtifact)
    return value


def clear_finite_token_transformation_cache() -> None:
    """Clear all shared finite transformation artifacts."""

    _TRANSFORMATION_CACHE.clear()


__all__ = [
    "FINITE_STATE_TOKEN_EFFECTS_VERSION",
    "FINITE_TRANSFORMATION_CACHE_MAXSIZE",
    "REJECT",
    "RESIDUAL",
    "FiniteStateBoundary",
    "FiniteStateOutcome",
    "FiniteStateTokenEffect",
    "FiniteTokenTransformationArtifact",
    "PartialDeterministicByteProgram",
    "clear_finite_token_transformation_cache",
    "compile_finite_token_transformations",
]
