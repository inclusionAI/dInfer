"""Content-addressed packed token rows and partitions shared across programs."""

from __future__ import annotations

from dataclasses import dataclass, field

from ...cache import ByteBoundedLRU, CacheLimits, CacheSnapshot
from ..identity import StructuralKey
from ..partitions import ExactTokenTargetPartition
from ..token_ids import ExactTokenMembershipKey
from .kernel_types import (
    PackedKernelPartition,
    PackedKernelTokenIds,
    PackedKernelTokenMembership,
)
from .kernel_types import _retain_packed_identity_rows

_MIB = 1 << 20
_DEFAULT_ROW_LIMITS = CacheLimits(65536, 512 * _MIB)
_DEFAULT_PARTITION_LIMITS = CacheLimits(65536, 128 * _MIB)


def _probation_limits(limits: CacheLimits) -> CacheLimits:
    return CacheLimits(
        max(1, limits.max_entries // 2),
        max(1, limits.max_bytes // 2),
    )


@dataclass(frozen=True, slots=True, init=False, eq=False)
class PackedMembershipKey:
    tokenizer_fingerprint: str
    membership: ExactTokenMembershipKey
    _bucket: int = field(repr=False)

    def __init__(
        self,
        tokenizer_fingerprint: str,
        count: int,
        membership: ExactTokenMembershipKey,
    ):
        if count != membership.token_count:
            raise ValueError("packed membership count disagrees with its exact row")
        object.__setattr__(self, "tokenizer_fingerprint", tokenizer_fingerprint)
        object.__setattr__(self, "membership", membership)
        object.__setattr__(
            self, "_bucket", hash((tokenizer_fingerprint, count, membership))
        )

    @property
    def count(self) -> int:
        # The row already owns count. Reuse that slot for the process-local
        # bucket instead of adding another retained field to every row key.
        return self.membership.token_count

    def __hash__(self) -> int:
        return self._bucket

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if type(other) is not type(self):
            return NotImplemented
        return (
            self._bucket == other._bucket
            and self.tokenizer_fingerprint == other.tokenizer_fingerprint
            and self.membership == other.membership
        )

    def __reduce__(self):
        # Buckets are not persistent identity; reconstruct after process hash
        # randomization. Only the unchanged exact input is serialized.
        return type(self), (self.tokenizer_fingerprint, self.count, self.membership)


@dataclass(frozen=True, slots=True)
class PackedPartitionKey:
    tokenizer_fingerprint: str
    artifact_fingerprint: StructuralKey | str


@dataclass(frozen=True, slots=True)
class PackedPartitionAssetCacheSnapshot:
    membership_rows: CacheSnapshot
    membership_storage: PackedStorageSnapshot
    partitions: CacheSnapshot


@dataclass(frozen=True, slots=True)
class PackedStorageSnapshot:
    """Raw storage accounting for retained compiler-side membership rows."""

    logical_uint32_bytes: int
    encoded_payload_bytes: int
    encoded_to_uint32_ratio: float
    encoding_counts: tuple[tuple[str, int], ...]


def _packed_storage_snapshot(
    values: tuple[PackedKernelTokenMembership, ...],
) -> PackedStorageSnapshot:
    logical = sum(4 * value.count for value in values)
    encoded = sum(len(value.uint32_be) for value in values)
    return PackedStorageSnapshot(
        logical_uint32_bytes=logical,
        encoded_payload_bytes=encoded,
        encoded_to_uint32_ratio=(encoded / logical if logical else 0.0),
        encoding_counts=(("raw_u32be", len(values)),) if values else (),
    )


def _membership_bytes(value: PackedKernelTokenMembership) -> int:
    return value.resident_bytes


def _partition_bytes(value: PackedKernelPartition) -> int:
    # Membership payload belongs to the row tier.  A partition owns outcomes,
    # compact row references, its semantic key and its content identity only.
    csr_bytes = getattr(value.override_groups, "resident_bytes", None)
    return 320 + (
        csr_bytes if csr_bytes is not None else 128 * len(value.override_groups)
    )


class PackedPartitionAssetCache:
    """Intern compiler output below whole-schema granularity.

    Dynamic tool schemas frequently reuse lexical token sets and complete
    partitions even when their surrounding grammar programs differ.  Whole
    program caching cannot exploit that overlap.  This cache gives every
    server one byte-bounded row/partition store and makes program builders hold
    references to those immutable assets.
    """

    def __init__(
        self,
        *,
        row_limits: CacheLimits = _DEFAULT_ROW_LIMITS,
        partition_limits: CacheLimits = _DEFAULT_PARTITION_LIMITS,
    ) -> None:
        self._rows = ByteBoundedLRU[PackedMembershipKey, PackedKernelTokenMembership](
            row_limits,
            size_of=_membership_bytes,
            probation_limits=_probation_limits(row_limits),
        )
        self._partitions = ByteBoundedLRU[PackedPartitionKey, PackedKernelPartition](
            partition_limits,
            size_of=_partition_bytes,
            probation_limits=_probation_limits(partition_limits),
        )

    def pack(
        self,
        partition: ExactTokenTargetPartition[int],
    ) -> PackedKernelPartition:
        fingerprint = partition.artifact_fingerprint
        if fingerprint is None:
            raise ValueError("symbolic kernel partition has no artifact fingerprint")
        tokenizer_fingerprint = partition.tokenizer_fingerprint
        key = PackedPartitionKey(tokenizer_fingerprint, fingerprint)

        def build() -> PackedKernelPartition:
            from ..csr_groups import CompilerCsrGroups

            if isinstance(partition.override_groups, CompilerCsrGroups):
                return PackedKernelPartition.from_partition(partition)
            from ...native.local_effect import _native_module

            membership_keys, residual_key = partition.membership_identity_keys
            has_residual = bool(partition.residual_token_ids)
            keys = (
                membership_keys + (residual_key,) if has_residual else membership_keys
            )
            prepare = getattr(_native_module, "prepare_membership_cache_keys", None)
            cache_keys = (
                prepare(tokenizer_fingerprint, keys, PackedMembershipKey, True)
                if prepare is not None
                and getattr(_native_module, "MEMBERSHIP_KEY_BUCKET_VERSION", 0) == 1
                else tuple(
                    PackedMembershipKey(tokenizer_fingerprint, key.token_count, key)
                    for key in keys
                )
            )
            groups = partition.override_groups

            def build_row(index):
                token_ids = (
                    groups[index].token_ids
                    if index < len(groups)
                    else partition.residual_token_ids
                )
                return PackedKernelTokenIds.from_token_ids(token_ids)

            rows = self._rows.get_or_build_many(cache_keys, build_row)
            _retain_packed_identity_rows(keys, rows)
            return PackedKernelPartition(
                default_outcome=partition.default_outcome,
                override_groups=tuple(
                    (group.outcome, rows[index]) for index, group in enumerate(groups)
                ),
                residual_token_ids=rows[-1] if has_residual else (),
                semantic_cache_key=partition.semantic_cache_key,
                artifact_fingerprint=fingerprint,
            )

        # The key already compares complete structural identity. Do not decode
        # or re-attest immutable rows on a hit.
        return self._partitions.get_or_build(key, build)

    def clear(self) -> None:
        self._partitions.clear()
        self._rows.clear()

    def set_retention(self, enabled: bool) -> None:
        self._rows.set_retention(enabled)
        self._partitions.set_retention(enabled)

    def snapshot(self) -> PackedPartitionAssetCacheSnapshot:
        membership_rows = self._rows.values_snapshot()
        return PackedPartitionAssetCacheSnapshot(
            membership_rows=self._rows.snapshot(),
            membership_storage=_packed_storage_snapshot(membership_rows),
            partitions=self._partitions.snapshot(),
        )


__all__ = [
    "PackedMembershipKey",
    "PackedPartitionAssetCache",
    "PackedPartitionAssetCacheSnapshot",
    "PackedPartitionKey",
    "PackedStorageSnapshot",
]
