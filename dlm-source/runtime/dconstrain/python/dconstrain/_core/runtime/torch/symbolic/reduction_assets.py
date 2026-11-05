"""Content-addressed token-membership assets shared across grammar layouts."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, TypeVar, cast

import numpy as np
import torch
from torch import Tensor

from ....cache import ByteBoundedLRU, CacheLimits, CacheSnapshot
from ....compiler.identity import StructuralKey, structural_key
from ....compiler.native_work_pool import get_native_compile_work_pool
from ....native.symbolic_schema import materialize_compact_token_set
from ..cancellation import (
    CancellationTensors,
    SharedCancellationPlan,
    build_cancellation_geometry_from_memberships,
    cancellation_tensors,
    materialize_cancellation_plan,
)

_MIB = 1 << 20
_DEFAULT_CPU_LIMITS = CacheLimits(4096, 512 * _MIB)
_DEFAULT_CPU_ROW_LIMITS = CacheLimits(65536, 512 * _MIB)
_DEFAULT_DEVICE_LIMITS = CacheLimits(1024, 512 * _MIB)
_DEFAULT_PARTITION_GEOMETRY_LIMITS = CacheLimits(256, 256 * _MIB)
_DEFAULT_TOKEN_SET_LIMITS = CacheLimits(65536, 256 * _MIB)
_DEFAULT_TOKEN_SET_UNION_LIMITS = CacheLimits(65536, 128 * _MIB)
_DEFAULT_CANCELLATION_CPU_LIMITS = CacheLimits(1024, 256 * _MIB)
_DEFAULT_CANCELLATION_DEVICE_LIMITS = CacheLimits(256, 256 * _MIB)
_PARALLEL_MEMBERSHIP_ROW_MIN_COUNT = 64
_PARALLEL_MEMBERSHIP_ROW_MIN_BYTES = 256 * 1024

GeometryT = TypeVar("GeometryT", bound="_ResidentGeometry")


@dataclass(frozen=True, slots=True)
class _OrdinalTokenSubset:
    """Transaction-local union output; never retained in an asset cache."""

    members: np.ndarray
    ordinals: np.ndarray


def _dense_ordinal_index(ordinary: np.ndarray) -> np.ndarray | None:
    """Bounded transaction scratch for an already validated sorted universe."""
    if not ordinary.size or int(ordinary[-1]) + 1 > min(
        4 * 1024 * 1024, max(4096, 8 * int(ordinary.size))
    ):
        return None
    ordinals = np.full(int(ordinary[-1]) + 1, -1, dtype=np.int32)
    ordinals[ordinary] = np.arange(ordinary.size, dtype=np.int32)
    ordinals.setflags(write=False)
    return ordinals


def _probation_limits(limits: CacheLimits) -> CacheLimits:
    return CacheLimits(
        max(1, limits.max_entries // 2),
        max(1, limits.max_bytes // 2),
    )


class _ResidentGeometry(Protocol):
    @property
    def resident_bytes(self) -> int: ...


@dataclass(frozen=True, slots=True, order=True)
class MembershipRowIdentity:
    count: int
    encoded: bytes


@dataclass(frozen=True, slots=True)
class MembershipCollectionKey:
    tokenizer_fingerprint: str
    rows: tuple[MembershipRowIdentity, ...]
    cache_key: StructuralKey = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "cache_key", structural_key(self.tokenizer_fingerprint, self.rows)
        )

    def __hash__(self) -> int:
        return hash(self.cache_key)


@dataclass(frozen=True, slots=True)
class MembershipRowKey:
    tokenizer_fingerprint: str
    identity: MembershipRowIdentity


@dataclass(frozen=True, slots=True)
class PartitionGeometryKey:
    """Content identity for input-determined partition geometry.

    The key deliberately excludes active labels, request coordinates and
    parser topology.  Geometry depends only on the tokenizer's exact ordinary
    token universe and the ordered compiled token partitions.
    """

    tokenizer_fingerprint: str
    ordinary: MembershipRowIdentity
    partition_fingerprints: tuple[str, ...]
    include_marginals: bool = True


@dataclass(frozen=True, slots=True)
class CompactTokenSetKey:
    """Exact subset identity within one tokenizer's ordinary universe."""

    tokenizer_fingerprint: str
    ordinary: MembershipRowIdentity
    members: MembershipRowIdentity


@dataclass(frozen=True, slots=True)
class TokenSetUnionKey:
    """Content recipe for a disjoint union of packed membership rows."""

    tokenizer_fingerprint: str
    ordinary: MembershipRowIdentity
    groups: tuple[MembershipRowIdentity, ...]


@dataclass(frozen=True, slots=True)
class CompactTokenSet:
    """Adaptive immutable storage for one ordinary-token subset.

    Geometry frequently needs either a small override set, its small
    complement, or a dense set.  Retaining a uint32 vector for every parser
    partition makes the dense case four bytes per vocabulary token per row.
    This value instead chooses the smallest exact representation among sparse
    members, sparse rejected members, an ordinal bitmap, and ordinal ranges.
    It is materialized only while binding an active reducer.
    """

    key: CompactTokenSetKey
    encoding: str
    payload: bytes = field(repr=False)
    count: int
    universe_count: int

    @property
    def resident_bytes(self) -> int:
        return 224 + len(self.payload)

    def _ordinals(self, *, complement: bool) -> np.ndarray:
        selected_complement = self.encoding.startswith("complement_")
        mode = self.encoding.removeprefix("complement_")
        invert = selected_complement != complement
        if mode == "sparse":
            raise RuntimeError("sparse token IDs do not encode ordinals")
        if mode == "bitmap":
            bits = np.unpackbits(
                np.frombuffer(self.payload, dtype=np.uint8),
                bitorder="little",
                count=self.universe_count,
            ).astype(np.bool_, copy=False)
            if invert:
                bits = np.logical_not(bits)
            return np.flatnonzero(bits).astype(np.int64, copy=False)
        if mode != "ranges":
            raise RuntimeError(f"unknown compact token-set encoding {self.encoding!r}")
        pairs = np.frombuffer(self.payload, dtype=np.uint32)
        if pairs.size % 2:
            raise RuntimeError("compact token-set range payload is malformed")
        mask = np.zeros(self.universe_count, dtype=np.bool_)
        for start, stop in pairs.reshape(-1, 2):
            mask[int(start) : int(stop)] = True
        if invert:
            mask = np.logical_not(mask)
        return np.flatnonzero(mask).astype(np.int64, copy=False)

    def materialize(
        self,
        ordinary: np.ndarray,
        *,
        complement: bool = False,
    ) -> np.ndarray:
        """Return sorted native-endian uint32 IDs for members or complement."""

        if ordinary.ndim != 1 or ordinary.size != self.universe_count:
            raise ValueError("compact token set belongs to another token universe")
        raw = materialize_compact_token_set(self, ordinary, complement)
        if raw is not None:
            return np.frombuffer(raw, dtype=np.uint32)
        selected_complement = self.encoding.startswith("complement_")
        mode = self.encoding.removeprefix("complement_")
        if mode == "sparse":
            stored = np.frombuffer(self.payload, dtype=np.uint32)
            if selected_complement == complement:
                result = stored
            else:
                result = np.setdiff1d(ordinary, stored, assume_unique=True)
        else:
            result = ordinary[self._ordinals(complement=complement)]
        result = np.asarray(result, dtype=np.uint32)
        result.setflags(write=False)
        expected = self.universe_count - self.count if complement else self.count
        if int(result.size) != expected:
            raise RuntimeError("compact token-set materialization changed cardinality")
        return result

    def materialize_packed(
        self,
        ordinary: np.ndarray,
        *,
        complement: bool = False,
    ) -> bytes:
        """Write the reducer's final big-endian column without an array roundtrip."""
        if ordinary.ndim != 1 or ordinary.size != self.universe_count:
            raise ValueError("compact token set belongs to another token universe")
        raw = materialize_compact_token_set(self, ordinary, complement, big_endian=True)
        if raw is not None:
            return raw
        return (
            self.materialize(ordinary, complement=complement)
            .astype(
                np.dtype(">u4"),
                copy=False,
            )
            .tobytes()
        )


def _build_canonical_membership_row(
    key: MembershipRowKey,
    encoded: bytes,
) -> CanonicalMembershipRow:
    values = np.frombuffer(
        encoded,
        dtype=np.dtype(">u4"),
    ).astype(np.uint32)
    return CanonicalMembershipRow(
        key,
        values.tobytes(),
    )


@dataclass(frozen=True, slots=True)
class CanonicalMembershipRow:
    """One content-addressed CPU token row shared by arbitrary collections."""

    key: MembershipRowKey
    payload: bytes = field(repr=False)

    @property
    def resident_bytes(self) -> int:
        return 224 + len(self.payload)

    @property
    def token_ids(self) -> np.ndarray:
        values = np.frombuffer(self.payload, dtype=np.uint32)
        if int(values.size) != self.key.identity.count:
            raise RuntimeError("raw membership changed row cardinality")
        return values


@dataclass(frozen=True, slots=True)
class CanonicalMembershipCollection:
    """Canonical CPU rows independent of topology-local labels and ordering."""

    key: MembershipCollectionKey
    rows: tuple[CanonicalMembershipRow, ...] = field(repr=False)
    lengths: tuple[int, ...]
    offsets: tuple[int, ...]

    @property
    def resident_bytes(self) -> int:
        # Row payload is owned and charged exactly once by the row cache.
        return int(32 * len(self.rows) + 16 * len(self.lengths) + 192)

    def array(self, row: int) -> np.ndarray:
        return self.rows[row].token_ids

    def packed_token_ids(self) -> np.ndarray:
        if not self.rows:
            packed = np.empty(0, dtype=np.uint32)
        elif len(self.rows) == 1:
            packed = self.rows[0].token_ids
        else:
            packed = np.concatenate(tuple(row.token_ids for row in self.rows))
        packed = np.asarray(packed, dtype=np.uint32)
        packed.setflags(write=False)
        return packed


def device_storage_key(tensor: Tensor) -> tuple[str, int]:
    """Return one allocation identity without reading its device pointer."""

    storage = tensor.untyped_storage()
    storage_identity = getattr(storage, "_cdata", None)
    return (
        str(tensor.device),
        (int(storage_identity) if storage_identity is not None else storage.data_ptr()),
    )


@dataclass(frozen=True, slots=True)
class DeviceMembershipCollection:
    """One device copy of canonical packed membership rows."""

    key: MembershipCollectionKey
    device: str
    token_ids: Tensor = field(repr=False)
    lengths: Tensor = field(repr=False)
    offsets: Tensor = field(repr=False)

    @property
    def resident_bytes(self) -> int:
        storages = {
            device_storage_key(tensor): tensor.untyped_storage().nbytes()
            for tensor in (self.token_ids, self.lengths, self.offsets)
        }
        return sum(storages.values())

    @property
    def storage_keys(self) -> frozenset[tuple[str, int]]:
        return frozenset(
            device_storage_key(tensor)
            for tensor in (self.token_ids, self.lengths, self.offsets)
        )


@dataclass(frozen=True, slots=True)
class DeviceIndexVector:
    """One process-local device copy of an immutable shared index vector.

    ``source`` is retained only as a collision witness.  Device reuse is keyed
    by exact content identity so independently decoded portable host plans and
    the process-resident arbitrary-start base share one upload.  Canonical
    callers provide an identity derived from existing immutable membership rows;
    legacy callers retain a structural key for the immutable source, without SHA.
    """

    source: np.ndarray = field(repr=False, compare=False)
    content_key: StructuralKey | str
    storage_dtype: str
    device: str
    values: Tensor = field(repr=False)

    @property
    def resident_bytes(self) -> int:
        return int(self.values.untyped_storage().nbytes())


@dataclass(frozen=True, slots=True)
class CancellationAssetKey:
    ordinary: MembershipCollectionKey
    exclusions: MembershipCollectionKey


@dataclass(frozen=True, slots=True)
class SharedCancellationAsset:
    key: CancellationAssetKey
    plan: SharedCancellationPlan = field(repr=False)
    requested_membership_rows: tuple[int, ...] = ()

    @property
    def resident_bytes(self) -> int:
        return self.plan.cached_bytes + 192

    def bind_candidates(
        self,
        candidates: tuple[tuple[int, int], ...],
    ) -> tuple[tuple[int, int], ...]:
        """Map request-local exclusion rows into the shared superset plan."""

        row_map = self.requested_membership_rows
        if not row_map:
            row_map = tuple(range(self.plan.membership_count))
        remapped: list[tuple[int, int]] = []
        for partition_id, row in candidates:
            if row < 0 or row >= len(row_map):
                raise ValueError("cancellation membership row is out of range")
            remapped.append((partition_id, row_map[row]))
        return tuple(remapped)


@dataclass(frozen=True, slots=True)
class DeviceCancellationAsset:
    key: CancellationAssetKey
    device: str
    tensors: CancellationTensors = field(repr=False)

    @property
    def resident_bytes(self) -> int:
        return sum(
            tensor.untyped_storage().nbytes()
            for tensor in (
                self.tensors.union_ordinals,
                self.tensors.core_mask,
                self.tensors.default_on_union,
            )
        )

    @property
    def storage_keys(self) -> frozenset[tuple[str, int]]:
        return frozenset(
            device_storage_key(tensor)
            for tensor in (
                self.tensors.union_ordinals,
                self.tensors.core_mask,
                self.tensors.default_on_union,
            )
        )


@dataclass(frozen=True, slots=True)
class ReductionAssetCacheSnapshot:
    cpu_partition_geometry: CacheSnapshot
    cpu_token_sets: CacheSnapshot
    cpu_token_set_unions: CacheSnapshot
    token_set_storage: AdaptiveStorageSnapshot
    cpu_membership_rows: CacheSnapshot
    membership_row_storage: AdaptiveStorageSnapshot
    cpu_memberships: CacheSnapshot
    device_memberships: CacheSnapshot
    device_index_vectors: CacheSnapshot
    cpu_cancellation: CacheSnapshot
    device_cancellation: CacheSnapshot


@dataclass(frozen=True, slots=True)
class AdaptiveStorageSnapshot:
    """Compression evidence for one retained uint32-derived asset tier."""

    logical_uint32_bytes: int
    encoded_payload_bytes: int
    encoded_to_uint32_ratio: float
    encoding_counts: tuple[tuple[str, int], ...]


def _adaptive_storage_snapshot(
    values: tuple[CompactTokenSet | CanonicalMembershipRow, ...],
) -> AdaptiveStorageSnapshot:
    logical = 0
    encoded = 0
    encodings: Counter[str] = Counter()
    for value in values:
        count = (
            value.count
            if isinstance(value, CompactTokenSet)
            else value.key.identity.count
        )
        logical += 4 * count
        encoded += len(value.payload)
        encodings[
            value.encoding if isinstance(value, CompactTokenSet) else "raw_u32"
        ] += 1
    return AdaptiveStorageSnapshot(
        logical_uint32_bytes=logical,
        encoded_payload_bytes=encoded,
        encoded_to_uint32_ratio=(encoded / logical if logical else 0.0),
        encoding_counts=tuple(sorted(encodings.items())),
    )


def _device_identity(device: torch.device | str) -> str:
    selected = torch.device(device)
    if selected.type == "cuda" and selected.index is None:
        selected = torch.device("cuda", torch.cuda.current_device())
    return str(selected)


def _device_runtime_key() -> tuple[str, str | None]:
    return torch.__version__, torch.version.cuda


class ReductionAssetCache:
    """Byte-bounded CPU/device assets owned by one long-lived server."""

    def __init__(
        self,
        *,
        cpu_limits: CacheLimits = _DEFAULT_CPU_LIMITS,
        cpu_row_limits: CacheLimits = _DEFAULT_CPU_ROW_LIMITS,
        device_limits: CacheLimits = _DEFAULT_DEVICE_LIMITS,
        partition_geometry_limits: CacheLimits = (_DEFAULT_PARTITION_GEOMETRY_LIMITS),
        token_set_limits: CacheLimits = _DEFAULT_TOKEN_SET_LIMITS,
        token_set_union_limits: CacheLimits = _DEFAULT_TOKEN_SET_UNION_LIMITS,
        cancellation_cpu_limits: CacheLimits = _DEFAULT_CANCELLATION_CPU_LIMITS,
        cancellation_device_limits: CacheLimits = (_DEFAULT_CANCELLATION_DEVICE_LIMITS),
    ) -> None:
        self._partition_geometry = ByteBoundedLRU[
            PartitionGeometryKey, _ResidentGeometry
        ](
            partition_geometry_limits,
            size_of=lambda geometry: geometry.resident_bytes,
            key_size_of=lambda key: (
                256
                + len(key.tokenizer_fingerprint)
                + 96 * len(key.partition_fingerprints)
            ),
            probation_limits=_probation_limits(partition_geometry_limits),
        )
        self._token_sets = ByteBoundedLRU[CompactTokenSetKey, CompactTokenSet](
            token_set_limits,
            size_of=lambda token_set: token_set.resident_bytes,
            probation_limits=_probation_limits(token_set_limits),
        )
        self._token_set_unions = ByteBoundedLRU[TokenSetUnionKey, CompactTokenSet](
            token_set_union_limits,
            # The payload is owned by ``_token_sets``.  This tier retains only
            # a recipe key and one object reference so a newly active grammar
            # branch need not decode and merge the same packed rows again.
            size_of=lambda _token_set: 64,
            key_size_of=lambda key: (
                256 + len(key.tokenizer_fingerprint) + 96 * len(key.groups)
            ),
            probation_limits=_probation_limits(token_set_union_limits),
        )
        self._cpu_rows = ByteBoundedLRU[MembershipRowKey, CanonicalMembershipRow](
            cpu_row_limits,
            size_of=lambda row: row.resident_bytes,
            probation_limits=_probation_limits(cpu_row_limits),
        )
        self._cpu = ByteBoundedLRU[
            MembershipCollectionKey, CanonicalMembershipCollection
        ](
            cpu_limits,
            size_of=lambda asset: asset.resident_bytes,
            probation_limits=_probation_limits(cpu_limits),
        )
        self._device = ByteBoundedLRU[
            tuple[MembershipCollectionKey, str, tuple[str, str | None]],
            DeviceMembershipCollection,
        ](
            device_limits,
            size_of=lambda asset: asset.resident_bytes,
            probation_limits=_probation_limits(device_limits),
        )
        self._device_indices = ByteBoundedLRU[
            tuple[StructuralKey | str, int, str, str, tuple[str, str | None]],
            DeviceIndexVector,
        ](
            device_limits,
            size_of=lambda asset: asset.resident_bytes,
            probation_limits=_probation_limits(device_limits),
        )

        self._cancellation_cpu = ByteBoundedLRU[
            CancellationAssetKey, SharedCancellationAsset
        ](cancellation_cpu_limits, size_of=lambda asset: asset.resident_bytes)
        self._cancellation_device = ByteBoundedLRU[
            tuple[CancellationAssetKey, str, tuple[str, str | None]],
            DeviceCancellationAsset,
        ](
            cancellation_device_limits,
            size_of=lambda asset: asset.resident_bytes,
        )

    def partition_geometry(
        self,
        key: PartitionGeometryKey,
        builder: Callable[[], GeometryT],
    ) -> GeometryT:
        """Reuse immutable partition geometry without retaining topology."""

        return cast(
            GeometryT,
            self._partition_geometry.get_or_build(key, builder),
        )

    @staticmethod
    def _ordinal_ranges(ordinals: np.ndarray) -> bytes:
        if ordinals.size == 0:
            return b""
        boundaries = np.flatnonzero(np.diff(ordinals) != 1) + 1
        starts = np.concatenate((ordinals[:1], ordinals[boundaries]))
        stops = np.concatenate((ordinals[boundaries - 1] + 1, ordinals[-1:] + 1))
        pairs = np.empty((starts.size, 2), dtype=np.uint32)
        pairs[:, 0] = starts
        pairs[:, 1] = stops
        return pairs.tobytes()

    @staticmethod
    def _complement_ordinal_ranges(
        ordinals: np.ndarray,
        universe_count: int,
    ) -> bytes:
        if universe_count == 0:
            return b""
        if ordinals.size == 0:
            return np.asarray(((0, universe_count),), dtype=np.uint32).tobytes()
        member_starts = np.concatenate(
            (np.asarray((-1,), dtype=np.int64), ordinals.astype(np.int64, copy=False))
        )
        member_stops = np.concatenate(
            (
                ordinals.astype(np.int64, copy=False),
                np.asarray((universe_count,), dtype=np.int64),
            )
        )
        starts = member_starts + 1
        stops = member_stops
        keep = starts < stops
        pairs = np.empty((int(np.count_nonzero(keep)), 2), dtype=np.uint32)
        pairs[:, 0] = starts[keep]
        pairs[:, 1] = stops[keep]
        return pairs.tobytes()

    def compact_token_set(
        self,
        tokenizer_fingerprint: str,
        ordinary_identity: MembershipRowIdentity,
        ordinary: np.ndarray,
        members: np.ndarray,
        *,
        _member_ordinals: np.ndarray | None = None,
    ) -> CompactTokenSet:
        """Intern the smallest exact representation of one token subset."""

        if not tokenizer_fingerprint:
            raise ValueError("compact token sets require a tokenizer fingerprint")
        ordinary_u32 = np.asarray(ordinary, dtype=np.uint32)
        members_u32 = np.asarray(members, dtype=np.uint32)
        if ordinary_u32.ndim != 1 or members_u32.ndim != 1:
            raise ValueError("compact token sets require one-dimensional rows")
        if int(ordinary_u32.size) != ordinary_identity.count:
            raise ValueError("ordinary token identity count mismatch")
        if _member_ordinals is not None:
            positions = np.asarray(_member_ordinals)
            if (
                positions.ndim != 1
                or positions.dtype.kind not in "iu"
                or positions.size != members_u32.size
                or bool(np.any(positions < 0))
                or bool(np.any(positions >= ordinary_u32.size))
                or (
                    positions.size > 1 and bool(np.any(positions[1:] <= positions[:-1]))
                )
                or not np.array_equal(ordinary_u32[positions], members_u32)
            ):
                raise ValueError("compact token-set ordinal evidence is inconsistent")
        elif members_u32.size:
            positions = np.searchsorted(ordinary_u32, members_u32)
            if bool(np.any(positions >= ordinary_u32.size)) or not bool(
                np.array_equal(ordinary_u32[positions], members_u32)
            ):
                raise ValueError("compact token-set member is outside the universe")
        else:
            positions = np.empty(0, dtype=np.int64)
        encoded_members = members_u32.astype(np.dtype(">u4"), copy=False).tobytes()
        members_identity = MembershipRowIdentity(
            count=int(members_u32.size),
            encoded=encoded_members,
        )
        key = CompactTokenSetKey(
            tokenizer_fingerprint=tokenizer_fingerprint,
            ordinary=ordinary_identity,
            members=members_identity,
        )

        def build() -> CompactTokenSet:
            universe_count = int(ordinary_u32.size)
            member_ordinals = positions.astype(np.uint32, copy=False)
            member_runs = (
                0
                if member_ordinals.size == 0
                else 1 + int(np.count_nonzero(np.diff(member_ordinals) != 1))
            )
            complement_runs = (
                0
                if universe_count == members_u32.size
                else int(member_ordinals.size == 0 or member_ordinals[0] > 0)
                + int(np.count_nonzero(np.diff(member_ordinals) > 1))
                + int(
                    member_ordinals.size > 0
                    and member_ordinals[-1] < universe_count - 1
                )
            )
            encoding = min(
                (
                    (4 * int(members_u32.size), "sparse"),
                    (4 * (universe_count - int(members_u32.size)), "complement_sparse"),
                    ((universe_count + 7) // 8, "bitmap"),
                    (8 * member_runs, "ranges"),
                    (8 * complement_runs, "complement_ranges"),
                )
            )[1]
            if encoding == "sparse":
                payload = members_u32.tobytes()
            elif encoding == "complement_sparse":
                member_mask = np.ones(universe_count, dtype=np.bool_)
                member_mask[positions] = False
                payload = ordinary_u32[member_mask].tobytes()
            elif encoding == "bitmap":
                member_mask = np.zeros(universe_count, dtype=np.bool_)
                member_mask[positions] = True
                payload = np.packbits(member_mask, bitorder="little").tobytes()
            elif encoding == "ranges":
                payload = self._ordinal_ranges(member_ordinals)
            else:
                payload = self._complement_ordinal_ranges(
                    member_ordinals,
                    universe_count,
                )
            return CompactTokenSet(
                key=key,
                encoding=encoding,
                payload=payload,
                count=int(members_u32.size),
                universe_count=universe_count,
            )

        token_set = self._token_sets.get_or_build(key, build)
        return token_set

    def compact_token_union(
        self,
        tokenizer_fingerprint: str,
        ordinary_identity: MembershipRowIdentity,
        ordinary: np.ndarray,
        groups: tuple[MembershipRowIdentity, ...],
        builder: Callable[[], np.ndarray | _OrdinalTokenSubset],
    ) -> CompactTokenSet:
        """Materialize one disjoint packed-row union only on its first use.

        The recipe is independent of parser coordinates and active labels.
        Consequently, switching to a new semantic branch builds only unions
        first touched by that branch, while switching back is a pure cache hit.
        """

        if tuple(sorted(groups)) != groups or len(set(groups)) != len(groups):
            raise ValueError("token-set union groups must be sorted and unique")
        return self._compact_token_union_normalized(
            tokenizer_fingerprint,
            ordinary_identity,
            ordinary,
            groups,
            builder,
        )

    def _compact_token_union_normalized(
        self,
        tokenizer_fingerprint,
        ordinary_identity,
        ordinary,
        groups,
        builder,
    ) -> CompactTokenSet:
        """Private seam for the interner's already sorted, unique recipe.

        Public callers still validate above. Compiler callers do not repeat
        sorting, set construction and identity hashing at the next layer.
        """
        if not groups:
            return self.compact_token_set(
                tokenizer_fingerprint,
                ordinary_identity,
                ordinary,
                np.empty(0, dtype=np.uint32),
            )
        key = TokenSetUnionKey(
            tokenizer_fingerprint=tokenizer_fingerprint,
            ordinary=ordinary_identity,
            groups=groups,
        )
        expected_count = sum(group.count for group in groups)

        def build() -> CompactTokenSet:
            built = builder()
            ordinals = (
                built.ordinals if isinstance(built, _OrdinalTokenSubset) else None
            )
            members = np.asarray(
                built.members if isinstance(built, _OrdinalTokenSubset) else built,
                dtype=np.uint32,
            )
            if members.ndim != 1 or int(members.size) != expected_count:
                raise ValueError(
                    "packed token-set union rows are not disjoint and complete"
                )
            return self.compact_token_set(
                tokenizer_fingerprint,
                ordinary_identity,
                ordinary,
                members,
                _member_ordinals=ordinals,
            )

        token_set = self._token_set_unions.get_or_build(key, build)
        if token_set.count != expected_count or token_set.universe_count != int(
            ordinary.size
        ):
            raise RuntimeError("content-addressed token-set union changed identity")
        return token_set

    def canonicalize(
        self,
        tokenizer_fingerprint: str,
        rows: tuple[bytes, ...],
    ) -> tuple[CanonicalMembershipCollection, tuple[int, ...]]:
        """Intern an unordered row set and return local-to-canonical IDs."""

        identities_by_row: dict[bytes, MembershipRowIdentity] = {}
        for encoded in rows:
            if not encoded or len(encoded) % 4:
                raise ValueError("membership rows must contain packed uint32 IDs")
            if encoded in identities_by_row:
                continue
            identities_by_row[encoded] = MembershipRowIdentity(
                count=len(encoded) // 4,
                encoded=encoded,
            )
        asset, unique_remap = self.canonicalize_identified(
            tokenizer_fingerprint,
            tuple(identities_by_row.items()),
        )
        remap_by_row = dict(zip(identities_by_row, unique_remap, strict=True))
        return asset, tuple(remap_by_row[row] for row in rows)

    def canonicalize_identified(
        self,
        tokenizer_fingerprint: str,
        rows: tuple[tuple[bytes, MembershipRowIdentity], ...],
    ) -> tuple[CanonicalMembershipCollection, tuple[int, ...]]:
        """Intern rows carrying compiler-owned exact membership identities."""

        if not tokenizer_fingerprint:
            raise ValueError("membership assets require a tokenizer fingerprint")
        encoded_by_identity: dict[MembershipRowIdentity, bytes] = {}
        for encoded, identity in rows:
            if not encoded or len(encoded) != 4 * identity.count:
                raise ValueError("identified membership row length mismatch")
            if encoded != identity.encoded:
                raise ValueError("identified membership payload differs from identity")
            prior = encoded_by_identity.get(identity)
            if prior is not None and prior != encoded:
                raise RuntimeError("inconsistent canonical token membership identity")
            encoded_by_identity[identity] = encoded
        identities = tuple(sorted(encoded_by_identity))
        canonical_rows = tuple(encoded_by_identity[identity] for identity in identities)

        canonical_row_assets: list[CanonicalMembershipRow | None] = [None] * len(
            identities
        )
        missing_rows: list[tuple[int, MembershipRowKey, bytes]] = []
        for row_index, (identity, encoded) in enumerate(
            zip(identities, canonical_rows, strict=True)
        ):
            row_key = MembershipRowKey(tokenizer_fingerprint, identity)
            # Peeking first makes an exact-warm call a pure hit path: it does
            # not construct chunks, submit Futures, or make worker threads
            # contend with model execution.  Touch a resident row normally so
            # LRU order and hit telemetry retain their existing meaning.
            if self._cpu_rows.peek(row_key) is None:
                missing_rows.append((row_index, row_key, encoded))
                continue
            row = self._cpu_rows.get(row_key)
            if row is None:
                # A concurrent eviction between peek and touch is a cold miss.
                # The content-addressed builder below remains authoritative.
                missing_rows.append((row_index, row_key, encoded))
                continue
            canonical_row_assets[row_index] = row

        if missing_rows:
            work_pool = get_native_compile_work_pool()
            worker_count = min(work_pool.max_workers, len(missing_rows))
            parallel = (
                worker_count > 1
                and len(missing_rows) >= _PARALLEL_MEMBERSHIP_ROW_MIN_COUNT
                and sum(len(encoded) for _index, _key, encoded in missing_rows)
                >= _PARALLEL_MEMBERSHIP_ROW_MIN_BYTES
            )

            def build_chunk(
                rows: tuple[tuple[int, MembershipRowKey, bytes], ...],
            ) -> tuple[tuple[int, CanonicalMembershipRow], ...]:
                built: list[tuple[int, CanonicalMembershipRow]] = []
                for row_index, row_key, encoded in rows:
                    row = self._cpu_rows.get_or_build(
                        row_key,
                        lambda key=row_key, payload=encoded: (
                            _build_canonical_membership_row(key, payload)
                        ),
                    )
                    built.append((row_index, row))
                return tuple(built)

            if parallel:
                # Greedy largest-first packing balances adaptive compression
                # work while bounding queued jobs to the one global compiler
                # pool.  Canonical row order is restored after all chunks
                # complete, so worker completion cannot affect identities.
                ordered = sorted(
                    missing_rows,
                    key=lambda item: (-len(item[2]), item[0]),
                )
                buckets: list[list[tuple[int, MembershipRowKey, bytes]]] = [
                    [] for _ in range(worker_count)
                ]
                bucket_bytes = [0] * worker_count
                for item in ordered:
                    bucket_index = min(
                        range(worker_count),
                        key=lambda candidate: (
                            bucket_bytes[candidate],
                            candidate,
                        ),
                    )
                    buckets[bucket_index].append(item)
                    bucket_bytes[bucket_index] += len(item[2])
                chunks = tuple(
                    tuple(sorted(bucket, key=lambda item: item[0]))
                    for bucket in buckets
                    if bucket
                )
                built_chunks = work_pool.map_ordered(
                    build_chunk,
                    chunks,
                    phase="membership_rows",
                )
            else:
                built_chunks = work_pool.map_ordered(
                    build_chunk,
                    (tuple(missing_rows),),
                    phase="membership_rows",
                )
            for chunk in built_chunks:
                for row_index, row in chunk:
                    canonical_row_assets[row_index] = row

        if any(row is None for row in canonical_row_assets):
            raise RuntimeError("canonical token membership row was not built")
        rows_tuple = tuple(row for row in canonical_row_assets if row is not None)
        # The interned rows own exact identities already. Keeping the incoming
        # equal identities here would retain another full encoded buffer per
        # shared row in every distinct collection.
        identities = tuple(row.key.identity for row in rows_tuple)
        key = MembershipCollectionKey(tokenizer_fingerprint, identities)

        def build() -> CanonicalMembershipCollection:
            lengths = tuple(row.key.identity.count for row in rows_tuple)
            offsets = [0]
            for length in lengths:
                offsets.append(offsets[-1] + length)
            return CanonicalMembershipCollection(
                key=key,
                rows=rows_tuple,
                lengths=lengths,
                offsets=tuple(offsets),
            )

        asset = self._cpu.get_or_build(key, build)
        canonical_id = {identity: index for index, identity in enumerate(identities)}
        return asset, tuple(canonical_id[identity] for _row, identity in rows)

    def device_memberships(
        self,
        cpu: CanonicalMembershipCollection,
        device: torch.device | str,
    ) -> DeviceMembershipCollection:
        device_id = _device_identity(device)
        key = cpu.key, device_id, _device_runtime_key()

        def build() -> DeviceMembershipCollection:
            selected = torch.device(device_id)
            packed = cpu.packed_token_ids()
            # Offsets share the token storage dtype: a collection with many
            # individually small token IDs can still exceed int32 offsets.
            use_int32 = packed.size < (1 << 31) and (
                packed.size == 0 or int(packed.max()) < (1 << 31)
            )
            token_dtype = np.int32 if use_int32 else np.int64
            lengths = np.asarray(cpu.lengths, dtype=token_dtype)
            offsets = np.asarray(cpu.offsets, dtype=token_dtype)
            token_count = int(packed.size)
            length_count = int(lengths.size)
            host = np.empty(
                token_count + length_count + int(offsets.size),
                dtype=token_dtype,
            )
            host[:token_count] = packed
            host[token_count : token_count + length_count] = lengths
            host[token_count + length_count :] = offsets
            device_values = torch.from_numpy(host).to(device=selected)
            return DeviceMembershipCollection(
                key=cpu.key,
                device=device_id,
                token_ids=device_values[:token_count],
                lengths=device_values[token_count : token_count + length_count],
                offsets=device_values[token_count + length_count :],
            )

        return self._device.get_or_build(key, build)

    def device_index_vector(
        self,
        cpu: np.ndarray,
        device: torch.device | str,
    ) -> Tensor:
        """Keep one immutable start-independent int64 vector device-resident."""

        return self._device_index_vector(cpu, device, storage_dtype=np.int64)

    def device_ordinal_vector(
        self,
        cpu: np.ndarray,
        device: torch.device | str,
        *,
        content_identity: StructuralKey | str | None = None,
    ) -> Tensor:
        """Keep nonnegative parser ordinals in the narrowest safe index dtype."""

        # Canonical exclusion vectors are immutable and shared by every compact
        # start view.  If either exact device representation is resident, its
        # content identity is already the fail-closed dtype certificate.  Probe
        # those two bounded keys before rescanning a potentially multi-million
        # element source merely to rediscover the same range.
        if content_identity is not None:
            device_id = _device_identity(device)
            runtime = _device_runtime_key()
            for storage_dtype in (np.int32, np.int64):
                dtype = np.dtype(storage_dtype)
                key = (
                    content_identity,
                    int(cpu.size),
                    dtype.str,
                    device_id,
                    runtime,
                )
                if self._device_indices.peek(key) is None:
                    continue
                asset = self._device_indices.get(key)
                if asset is None:
                    continue
                if asset.content_key != content_identity:
                    raise RuntimeError("device index vector content identity changed")
                if asset.storage_dtype != dtype.str:
                    raise RuntimeError("device index vector storage dtype changed")
                return asset.values

        if cpu.size and (int(cpu.min()) < 0 or int(cpu.max()) >= (1 << 31)):
            return self._device_index_vector(
                cpu,
                device,
                storage_dtype=np.int64,
                content_identity=content_identity,
            )
        return self._device_index_vector(
            cpu,
            device,
            storage_dtype=np.int32,
            content_identity=content_identity,
        )

    def _device_index_vector(
        self,
        cpu: np.ndarray,
        device: torch.device | str,
        *,
        storage_dtype: type[np.int32] | type[np.int64],
        content_identity: StructuralKey | str | None = None,
    ) -> Tensor:
        """Bind immutable native index columns with an explicit device dtype."""

        if (
            cpu.dtype
            not in (np.dtype(np.int64), np.dtype(np.int32), np.dtype(np.uint32))
            or cpu.ndim != 1
        ):
            raise ValueError("device index vectors require one integer dimension")
        if cpu.flags.writeable:
            raise ValueError("device index vectors must be immutable")
        device_id = _device_identity(device)
        content_key = (
            content_identity if content_identity is not None else structural_key(cpu)
        )
        dtype = np.dtype(storage_dtype)
        key = (
            content_key,
            int(cpu.size),
            dtype.str,
            device_id,
            _device_runtime_key(),
        )

        def build() -> DeviceIndexVector:
            selected = torch.device(device_id)
            return DeviceIndexVector(
                source=cpu,
                content_key=content_key,
                storage_dtype=dtype.str,
                device=device_id,
                values=torch.from_numpy(cpu.astype(dtype, copy=False)).to(
                    device=selected
                ),
            )

        asset = self._device_indices.get_or_build(key, build)
        if asset.content_key != content_key:
            raise RuntimeError("device index vector content identity changed")
        if asset.storage_dtype != dtype.str:
            raise RuntimeError("device index vector storage dtype changed")
        return asset.values

    def cancellation(
        self,
        ordinary: CanonicalMembershipCollection,
        exclusions: CanonicalMembershipCollection,
    ) -> SharedCancellationAsset | None:
        if not exclusions.lengths:
            return None
        key = CancellationAssetKey(ordinary.key, exclusions.key)

        from ....native.schema_execution import NativeMemberships

        if isinstance(exclusions, NativeMemberships):
            from ....native import packed_rows
            from ..cancellation import _MAX_PLAN_BYTES

            if (
                not isinstance(ordinary, NativeMemberships)
                or ordinary.owner is not exclusions.owner
            ):
                raise ValueError(
                    "native cancellation memberships have different owners"
                )
            raw = packed_rows._native_module.schema_cancellation_columns(
                exclusions.owner.snapshot._capsule,
                _MAX_PLAN_BYTES,
            )
            if raw is None:
                return None
            union = np.frombuffer(raw[0], dtype=np.int64)
            plan = SharedCancellationPlan(
                union_ordinals=union,
                core_mask=np.frombuffer(raw[1], dtype=np.bool_),
                default_on_union=np.frombuffer(raw[2], dtype=np.bool_).reshape(
                    len(exclusions.lengths), union.size
                ),
            )
            return SharedCancellationAsset(
                key, plan, tuple(range(len(exclusions.lengths)))
            )

        if self._cancellation_cpu.peek(key) is not None:
            exact = self._cancellation_cpu.get(key)
            if exact is not None:
                return exact

        requested_rows = exclusions.key.rows
        requested_set = frozenset(requested_rows)
        covering = tuple(
            asset
            for asset in self._cancellation_cpu.values_snapshot()
            if asset.key.ordinary == ordinary.key
            and requested_set.issubset(asset.key.exclusions.rows)
        )
        for candidate in sorted(
            covering,
            key=lambda asset: len(asset.key.exclusions.rows),
        ):
            retained = self._cancellation_cpu.get(candidate.key)
            if retained is None:
                continue
            shared_row = {
                identity: row
                for row, identity in enumerate(retained.key.exclusions.rows)
            }
            return SharedCancellationAsset(
                key=retained.key,
                plan=retained.plan,
                requested_membership_rows=tuple(
                    shared_row[identity] for identity in requested_rows
                ),
            )

        def build() -> SharedCancellationAsset:
            if len(ordinary.lengths) != 1:
                raise ValueError("ordinary-token asset must contain exactly one row")
            ordinary_ids = tuple(map(int, ordinary.array(0)))
            geometry = build_cancellation_geometry_from_memberships(
                ordinary_ids,
                tuple(
                    (row, exclusions.array(row))
                    for row in range(len(exclusions.lengths))
                ),
            )
            plan = materialize_cancellation_plan(ordinary_ids, geometry)
            if plan is None or plan.shared is None:
                raise RuntimeError("non-empty cancellation asset produced no plan")
            return SharedCancellationAsset(
                key=key,
                plan=plan.shared,
                requested_membership_rows=tuple(range(plan.shared.membership_count)),
            )

        return self._cancellation_cpu.get_or_build(key, build)

    def device_cancellation(
        self,
        cpu: SharedCancellationAsset | None,
        device: torch.device | str,
    ) -> DeviceCancellationAsset | None:
        if cpu is None:
            return None
        device_id = _device_identity(device)
        key = cpu.key, device_id, _device_runtime_key()

        def build() -> DeviceCancellationAsset:
            tensors = cancellation_tensors(cpu.plan, torch.device(device_id))
            if tensors is None:
                raise RuntimeError("cancellation tensor materialization failed")
            return DeviceCancellationAsset(
                key=cpu.key,
                device=device_id,
                tensors=tensors,
            )

        return self._cancellation_device.get_or_build(key, build)

    def clear(self) -> None:
        self._partition_geometry.clear()
        self._token_set_unions.clear()
        self._token_sets.clear()
        self._cancellation_device.clear()
        self._cancellation_cpu.clear()
        self._device_indices.clear()
        self._device.clear()
        self._cpu.clear()
        self._cpu_rows.clear()

    def set_retention(
        self,
        enabled: bool,
    ) -> None:
        """Control schema membership assets; projected device layouts are never cached here."""

        self._partition_geometry.set_retention(enabled)
        self._token_set_unions.set_retention(enabled)
        self._token_sets.set_retention(enabled)
        self._cpu_rows.set_retention(enabled)
        self._cpu.set_retention(enabled)
        self._device.set_retention(enabled)
        self._device_indices.set_retention(enabled)
        self._cancellation_cpu.set_retention(enabled)
        self._cancellation_device.set_retention(enabled)

    def snapshot(self) -> ReductionAssetCacheSnapshot:
        token_sets = self._token_sets.values_snapshot()
        membership_rows = self._cpu_rows.values_snapshot()
        return ReductionAssetCacheSnapshot(
            cpu_partition_geometry=self._partition_geometry.snapshot(),
            cpu_token_sets=self._token_sets.snapshot(),
            cpu_token_set_unions=self._token_set_unions.snapshot(),
            token_set_storage=_adaptive_storage_snapshot(token_sets),
            cpu_membership_rows=self._cpu_rows.snapshot(),
            membership_row_storage=_adaptive_storage_snapshot(membership_rows),
            cpu_memberships=self._cpu.snapshot(),
            device_memberships=self._device.snapshot(),
            device_index_vectors=self._device_indices.snapshot(),
            cpu_cancellation=self._cancellation_cpu.snapshot(),
            device_cancellation=self._cancellation_device.snapshot(),
        )


__all__ = [
    "AdaptiveStorageSnapshot",
    "CanonicalMembershipCollection",
    "CanonicalMembershipRow",
    "CompactTokenSet",
    "CompactTokenSetKey",
    "DeviceCancellationAsset",
    "DeviceIndexVector",
    "DeviceMembershipCollection",
    "MembershipRowIdentity",
    "MembershipRowKey",
    "PartitionGeometryKey",
    "ReductionAssetCache",
    "ReductionAssetCacheSnapshot",
    "SharedCancellationAsset",
    "TokenSetUnionKey",
    "device_storage_key",
]
