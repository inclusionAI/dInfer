"""Exact parser outcomes and semantic identities for token partitions."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from typing import Generic, Protocol, TypeAlias, TypeVar, runtime_checkable

from .identity import StructuralKey, structural_key
from .token_ids import (
    ExactTokenMembershipKey,
    PackedTokenIds,
    TokenIdCollection,
    TokenPartitionError,
    ValidatedOrdinaryTokenUniverse,
    _validate_sorted_token_ids,
    _validate_token_id,
)

TargetT = TypeVar("TargetT", bound=Hashable)
ConfigurationT = TypeVar("ConfigurationT", bound=Hashable)


class UnresolvedResidualError(TokenPartitionError):
    """Raised when an exact result is requested for an unresolved residual."""


@dataclass(frozen=True, slots=True)
class RejectTokenOutcome:
    """Explicit outcome for an ordinary token rejected by the parser.

    A dedicated value is used instead of ``None`` so that ``None`` remains a
    valid hashable parser configuration for generic callers.
    """


REJECT = RejectTokenOutcome()
"""Singleton spelling of the rejected-token outcome."""


ExactOutcome: TypeAlias = TargetT | RejectTokenOutcome
ResidualResolver: TypeAlias = Callable[[int], ExactOutcome[TargetT]]


@runtime_checkable
class DecodedVocabIndexProtocol(Protocol):
    """Structural subset of ``DecodedVocabIndex`` required by this module."""

    @property
    def token_ids(self) -> tuple[int, ...]:
        """Unique IDs in the ordinary-token universe.

        The production index orders these IDs by decoded bytes for prefix/LCP
        queries.  Partition membership therefore must not assume numeric order.
        """

    @property
    def fingerprint_sha256(self) -> str:
        """Stable fingerprint of ordinary IDs and their decoded byte pieces."""


@dataclass(frozen=True, slots=True)
class ExactTargetGroup(Generic[TargetT]):
    """A sorted set of ordinary token IDs sharing one exact outcome."""

    outcome: ExactOutcome[TargetT]
    token_ids: TokenIdCollection

    def __post_init__(self) -> None:
        _validate_outcome(self.outcome, where="target group")
        if isinstance(self.token_ids, PackedTokenIds):
            if not self.token_ids:
                raise TokenPartitionError("target group token IDs must not be empty")
        else:
            _validate_sorted_token_ids(
                self.token_ids,
                where="target group token IDs",
                allow_empty=False,
            )


@dataclass(frozen=True, slots=True)
class ExactTokenPartitionShape:
    """Immutable partition cardinalities used by layout construction."""

    ordinary_token_count: int
    default_token_count: int
    override_group_count: int
    override_token_count: int
    residual_token_count: int
    explicit_outcome_count: int

def _normalize_token_ids(
    values: Iterable[int],
    *,
    where: str,
) -> TokenIdCollection:
    if isinstance(values, PackedTokenIds):
        return values
    raw = tuple(values)
    for value in raw:
        _validate_token_id(value, where=where)
    if len(set(raw)) != len(raw):
        raise TokenPartitionError(f"{where} contains duplicate token IDs")
    return tuple(sorted(raw))


def _validate_outcome(outcome: object, *, where: str) -> None:
    try:
        hash(outcome)
    except TypeError as exc:
        raise TokenPartitionError(f"{where} outcome must be hashable") from exc


def _vocabulary_universe(vocabulary: object) -> ValidatedOrdinaryTokenUniverse:
    # Prefer an explicitly numeric view when the vocabulary index exposes one.
    # The production ``token_ids`` view follows decoded-byte lexicographic order
    # and is not generally numeric, so the fallback is normalized here.
    if hasattr(vocabulary, "ordinary_token_ids"):
        token_ids = vocabulary.ordinary_token_ids
        declared_numeric = True
    elif hasattr(vocabulary, "token_ids"):
        token_ids = vocabulary.token_ids
        declared_numeric = False
    else:
        raise TokenPartitionError(
            "vocabulary index must expose token_ids (or ordinary_token_ids)"
        )
    if not isinstance(token_ids, tuple):
        token_ids = tuple(token_ids)
    if not token_ids:
        raise TokenPartitionError("ordinary vocabulary token IDs must not be empty")
    fingerprint = _vocabulary_fingerprint(vocabulary)
    certificate = getattr(
        vocabulary,
        "ordinary_token_universe_certificate",
        None,
    )
    if certificate is not None:
        if not isinstance(certificate, ValidatedOrdinaryTokenUniverse):
            raise TokenPartitionError(
                "ordinary_token_universe_certificate has the wrong type"
            )
        if certificate.token_ids is not token_ids:
            raise TokenPartitionError(
                "ordinary-token certificate does not own the exposed token tuple"
            )
        if certificate.fingerprint_sha256 != fingerprint:
            raise TokenPartitionError(
                "ordinary-token certificate fingerprint does not match vocabulary"
            )
        return certificate
    if not declared_numeric:
        # Reject invalid heterogeneous IDs before sorting; the certificate
        # performs sortedness/uniqueness validation exactly once afterward.
        for token_id in token_ids:
            _validate_token_id(token_id, where="ordinary vocabulary token IDs")
        token_ids = tuple(sorted(token_ids))
    return ValidatedOrdinaryTokenUniverse(token_ids, fingerprint)


def _vocabulary_fingerprint(vocabulary: object) -> str:
    if not hasattr(vocabulary, "fingerprint_sha256"):
        raise TokenPartitionError("vocabulary index must expose fingerprint_sha256")
    value = vocabulary.fingerprint_sha256
    if callable(value):
        value = value()
    if not isinstance(value, str) or not value:
        raise TokenPartitionError(
            "vocabulary fingerprint_sha256 must be a non-empty string"
        )
    return value


def _contains_sorted(values: tuple[int, ...], token_id: int) -> bool:
    index = bisect_left(values, token_id)
    return index < len(values) and values[index] == token_id


def _canonical_bytes(value: object) -> bytes | None:
    """Encode common immutable targets without relying on repr/object identity."""

    if isinstance(value, RejectTokenOutcome):
        return b"R"
    if value is None:
        return b"N"
    if isinstance(value, bool):
        return b"B1" if value else b"B0"
    if isinstance(value, int):
        return b"I" + str(value).encode("ascii") + b";"
    if isinstance(value, float):
        return b"F" + value.hex().encode("ascii") + b";"
    if isinstance(value, bytes):
        return b"Y" + len(value).to_bytes(8, "big") + value
    if isinstance(value, str):
        encoded = value.encode("utf-8")
        return b"S" + len(encoded).to_bytes(8, "big") + encoded
    if isinstance(value, tuple):
        parts: list[bytes] = []
        for item in value:
            encoded = _canonical_bytes(item)
            if encoded is None:
                return None
            parts.append(len(encoded).to_bytes(8, "big") + encoded)
        return b"T" + len(parts).to_bytes(8, "big") + b"".join(parts)
    if isinstance(value, frozenset):
        encoded_items: list[bytes] = []
        for item in value:
            encoded = _canonical_bytes(item)
            if encoded is None:
                return None
            encoded_items.append(encoded)
        encoded_items.sort()
        return (
            b"Z"
            + len(encoded_items).to_bytes(8, "big")
            + b"".join(len(item).to_bytes(8, "big") + item for item in encoded_items)
        )
    return None


def _artifact_identity(
    *,
    tokenizer_fingerprint: str,
    semantic_cache_key: str | StructuralKey | None,
    default_outcome: object,
    override_groups: tuple[ExactTargetGroup[object], ...],
    residual_token_ids: TokenIdCollection,
) -> tuple[StructuralKey | None, tuple[ExactTokenMembershipKey, ...], ExactTokenMembershipKey]:
    # The packed-asset consumer uses these same keys. Do not reconstruct one
    # key per row after already embedding it in the partition's identity.
    from ..native.local_effect import _native_module

    native = getattr(_native_module, "partition_membership_keys", None)
    rows = None if native is None else native(
        override_groups, residual_token_ids, ExactTokenMembershipKey, PackedTokenIds,
    )
    if rows is None:
        rows = (tuple(ExactTokenMembershipKey(group.token_ids) for group in override_groups),
                ExactTokenMembershipKey(residual_token_ids))
    membership_keys, residual_key = rows
    prepare = getattr(_native_module, "prepare_partition_identity_rows", None)
    if prepare is not None:
        encoded = prepare(override_groups, membership_keys, default_outcome, RejectTokenOutcome, _canonical_bytes)
        if encoded is None:
            return None, membership_keys, residual_key
        default_bytes, encoded_groups = encoded
        return structural_key(
            "exact-partition-v3", tokenizer_fingerprint, semantic_cache_key,
            default_bytes, encoded_groups, residual_key,
        ), membership_keys, residual_key
    default_bytes = _canonical_bytes(default_outcome)
    encoded_groups: list[tuple[bytes, ExactTokenMembershipKey]] = []
    if default_bytes is None:
        return None, membership_keys, residual_key
    for group, membership in zip(override_groups, membership_keys, strict=True):
        outcome_bytes = _canonical_bytes(group.outcome)
        if outcome_bytes is None:
            return None, membership_keys, residual_key
        encoded_groups.append((outcome_bytes, membership))
    encoded_groups.sort(key=lambda item: item[0])

    identity = structural_key(
        "exact-partition-v3", tokenizer_fingerprint, semantic_cache_key,
        default_bytes, tuple(encoded_groups), residual_key,
    )
    return identity, membership_keys, residual_key


__all__ = [
    "REJECT",
    "DecodedVocabIndexProtocol",
    "ExactOutcome",
    "ExactTargetGroup",
    "ExactTokenPartitionShape",
    "RejectTokenOutcome",
    "ResidualResolver",
    "UnresolvedResidualError",
]
