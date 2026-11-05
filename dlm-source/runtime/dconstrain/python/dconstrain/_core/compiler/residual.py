"""Exact byte replay for token subsets and deterministic parser states.

This module is deliberately separate from the reusable state/token artifact
compiler.  It owns the authoritative byte path used when a token effect is
context-dependent; it does not maintain caches, profiling counters, or a
second approximate transition representation.
"""

from __future__ import annotations

from array import array
from collections.abc import Callable, Hashable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, TypeVar, runtime_checkable

from .canonical import canonical_key_bytes
from .decoded_vocab import DecodedVocabIndex, _common_prefix_length
from .partitions import ExactTokenTargetPartition
from .token_ids import ExactTokenMembershipKey, PackedTokenIds, TokenIdCollection
from .token_membership import (
    REJECT,
    ExactOutcome,
    ExactTargetGroup,
    RejectTokenOutcome,
)

ConfigurationT = TypeVar("ConfigurationT", bound=Hashable)


@runtime_checkable
class DeterministicByteTransitionPlan(Protocol[ConfigurationT]):
    """Minimal exact byte transition contract for a deterministic parser."""

    @property
    def semantics_fingerprint(self) -> str: ...

    def configuration_key(self, configuration: ConfigurationT) -> Hashable: ...

    def transition_byte(
        self, configuration: ConfigurationT, byte: int
    ) -> ConfigurationT | None: ...


@dataclass(frozen=True, slots=True)
class ResidualTokenPlan:
    """Byte-lexicographic replay order for one exact token membership."""

    tokenizer_fingerprint: str
    membership_key: ExactTokenMembershipKey
    entries: tuple[tuple[bytes, int], ...]
    lcp_lengths: tuple[int, ...]


def build_residual_token_plan(
    vocabulary: DecodedVocabIndex,
    token_ids: TokenIdCollection,
) -> ResidualTokenPlan:
    """Build a shared-prefix replay order without scanning other tokens."""

    if not isinstance(vocabulary, DecodedVocabIndex):
        raise TypeError("vocabulary must be a DecodedVocabIndex")
    if not isinstance(token_ids, (tuple, PackedTokenIds)) or not token_ids:
        raise ValueError("token_ids must be a non-empty tuple or PackedTokenIds")

    from ..native.local_effect import _native_module

    native_order = getattr(_native_module, "build_residual_order", None)
    if native_order is not None:
        entries, lcps = native_order(tuple(token_ids), vocabulary._piece_bytes_by_id)
        return ResidualTokenPlan(vocabulary.fingerprint_sha256, ExactTokenMembershipKey(token_ids), entries, lcps)

    entries: list[tuple[bytes, int]] = []
    previous_token_id = -1
    for token_id in token_ids:
        if token_id <= previous_token_id:
            raise ValueError("residual token IDs must be sorted and unique")
        previous_token_id = token_id
        try:
            entries.append((vocabulary.piece_bytes(token_id), token_id))
        except KeyError as error:
            raise ValueError(
                f"residual token ID {token_id} is outside the ordinary vocabulary"
            ) from error
    entries.sort()

    lcp_lengths: list[int] = []
    previous_piece: bytes | None = None
    for piece, _token_id in entries:
        lcp_lengths.append(
            0
            if previous_piece is None
            else _common_prefix_length(previous_piece, piece)
        )
        previous_piece = piece
    return ResidualTokenPlan(
        tokenizer_fingerprint=vocabulary.fingerprint_sha256,
        membership_key=ExactTokenMembershipKey(token_ids),
        entries=tuple(entries),
        lcp_lengths=tuple(lcp_lengths),
    )


def replay_residual_tokens(
    plan: ResidualTokenPlan,
    start_configuration: ConfigurationT,
    transition_byte: Callable[[ConfigurationT, int], ConfigurationT | None],
) -> Mapping[int, ExactOutcome[ConfigurationT]]:
    """Replay every residual token exactly while sharing byte prefixes."""

    return MappingProxyType(dict(_iter_residual_token_outcomes(
        plan, start_configuration, transition_byte
    )))


def _iter_residual_token_outcomes(
    plan: ResidualTokenPlan,
    start_configuration: ConfigurationT,
    transition_byte: Callable[[ConfigurationT, int], ConfigurationT | None],
) -> Iterator[tuple[int, ExactOutcome[ConfigurationT]]]:
    """Shared replay engine; callers can materialize their final result once."""
    if not isinstance(plan, ResidualTokenPlan):
        raise TypeError("plan must be a ResidualTokenPlan")
    yield from _iter_byte_outcomes(
        plan.entries, plan.lcp_lengths, start_configuration, transition_byte,
    )


def _iter_byte_outcomes(entries, lcp_lengths, start_configuration, transition_byte):
    """One exact prefix-sharing traversal for subset and full-vocabulary replay."""
    path: list[ConfigurationT | None] = [start_configuration]
    for (piece, token_id), lcp in zip(entries, lcp_lengths, strict=True):
        lcp = int(lcp)
        assert 0 <= lcp < len(path)
        del path[lcp + 1 :]
        target = path[-1]
        for byte in piece[lcp:]:
            target = None if target is None else transition_byte(target, byte)
            path.append(target)
        yield token_id, REJECT if target is None else target


def compile_deterministic_byte_partition(
    plan: DeterministicByteTransitionPlan[ConfigurationT],
    configuration: ConfigurationT,
    vocabulary: DecodedVocabIndex,
) -> ExactTokenTargetPartition[ConfigurationT]:
    """Compile one deterministic state with exact vocabulary-prefix sharing."""

    if not isinstance(plan, DeterministicByteTransitionPlan):
        raise TypeError("plan must implement DeterministicByteTransitionPlan")
    source_key = plan.configuration_key(configuration)
    source_identity = canonical_key_bytes(source_key).hex()

    outcomes: list[ConfigurationT | RejectTokenOutcome] = []
    outcome_ids: dict[ConfigurationT | RejectTokenOutcome, int] = {}
    counts: list[int] = []
    packed_outcome_ids = array("I")
    for _token_id, outcome in _iter_byte_outcomes(
        vocabulary.entries, vocabulary.lcp_lengths, configuration, plan.transition_byte,
    ):
        outcome_id = outcome_ids.get(outcome)
        if outcome_id is None:
            outcome_id = len(outcomes)
            outcome_ids[outcome] = outcome_id
            outcomes.append(outcome)
            counts.append(0)
        counts[outcome_id] += 1
        packed_outcome_ids.append(outcome_id)

    def sort_key(
        outcome: ConfigurationT | RejectTokenOutcome,
    ) -> tuple[int, bytes]:
        if isinstance(outcome, RejectTokenOutcome):
            return (0, b"")
        return (1, canonical_key_bytes(plan.configuration_key(outcome)))

    default_id = min(
        range(len(outcomes)),
        key=lambda index: (-counts[index], sort_key(outcomes[index])),
    )
    default_outcome = outcomes[default_id]
    tokens_by_outcome: dict[
        ConfigurationT | RejectTokenOutcome, list[int]
    ] = {}
    for (_piece, token_id), outcome_id in zip(
        vocabulary.entries, packed_outcome_ids, strict=True
    ):
        if int(outcome_id) != default_id:
            tokens_by_outcome.setdefault(outcomes[int(outcome_id)], []).append(
                int(token_id)
            )
    override_groups = tuple(
        ExactTargetGroup(outcome, tuple(sorted(tokens_by_outcome[outcome])))
        for outcome in sorted(tokens_by_outcome, key=sort_key)
    )
    return ExactTokenTargetPartition.build(
        vocabulary,
        default_outcome=default_outcome,
        override_groups=override_groups,
        semantic_cache_key=(
            "deterministic-byte-partition-v1:"
            + plan.semantics_fingerprint
            + ":configuration-key="
            + source_identity
        ),
    )


__all__ = [
    "DeterministicByteTransitionPlan",
    "ResidualTokenPlan",
    "build_residual_token_plan",
    "compile_deterministic_byte_partition",
    "replay_residual_tokens",
]
