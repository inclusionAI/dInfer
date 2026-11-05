"""Direct packed-partition planning for the symbolic Torch runtime.

The symbolic compiler already emits :class:`PackedKernelPartition` objects.
Runtime layout must consume that immutable representation directly: unpacking
it into ``ExactTokenTargetPartition`` values recreates validation objects,
Python token tuples, complement spans, and membership hashes on every first
solve of a new kernel.

This module performs the one device-independent translation the numerical
runtime needs.  Memberships remain canonical big-endian uint32 identities
while they are interned and compared.  Explicit partition sets stay in their
smallest exact sparse/complement/bitmap/range form until an active reducer
needs IDs; reusable rows are materialized as int32 on ordinary-size devices
and fall back to int64 only when the token universe requires it.  No parser or
grammar semantics live here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field, replace
from typing import Protocol

import numpy as np

from ....compiler.csr_groups import PackedCsrGroups
from ....compiler.identity import StructuralKey, structural_key
from ....compiler.native_work_pool import get_native_compile_work_pool
from ....compiler.symbolic.kernel_types import (
    PackedKernelPartition,
    PackedKernelTokenMembership,
)
from ....compiler.token_membership import RejectTokenOutcome
from ....native.packed_rows import _native_module
from .reduction_assets import (
    CanonicalMembershipCollection,
    CompactTokenSet,
    MembershipRowIdentity,
    PartitionGeometryKey,
    ReductionAssetCache,
    _dense_ordinal_index,
    _OrdinalTokenSubset,
)

_native_disjoint_union = getattr(
    _native_module, "build_disjoint_membership_union", None
)


_DEVICE_CONTROL_NAMES = (
    "label_source_index",
    "marginal_default_labels",
    "marginal_term_membership_ids",
    "marginal_term_override_labels",
    "marginal_term_default_labels",
    "marginal_term_lengths",
    "source_membership_group_indices",
    "source_membership_ids",
    "source_default_group_indices",
    "source_default_exclusion_membership_ids",
    "source_default_marginal_term_ids",
    "source_default_marginal_term_offsets",
    "reduction_membership_bucket_ids",
    "exclusion_membership_bucket_ids",
    "marginal_membership_bucket_ids",
)


@dataclass(frozen=True, slots=True)
class PackedReductionControlPlan:
    """CPU-prepared control buffer for one algorithm-specific device view."""

    packed_int64: np.ndarray = field(repr=False, compare=False)
    vector_offsets: tuple[tuple[int, int], ...]
    source_default_group_indices_host: tuple[int, ...]
    source_default_partition_ids: tuple[int, ...]
    source_default_error_multipliers: np.ndarray = field(
        repr=False,
        compare=False,
    )
    source_default_maximum_marginal_terms: int
    reduction_membership_buckets: tuple[tuple[int, int, int], ...]
    exclusion_membership_buckets: tuple[tuple[int, int, int], ...]
    marginal_membership_buckets: tuple[tuple[int, int, int], ...]
    cache_key: StructuralKey

    def vector_offset(self, name: str) -> tuple[int, int]:
        try:
            index = _DEVICE_CONTROL_NAMES.index(name)
        except ValueError as error:
            raise KeyError(name) from error
        return self.vector_offsets[index]

    def vector(self, name: str) -> np.ndarray:
        start, stop = self.vector_offset(name)
        return self.packed_int64[start:stop]


_REDUCTION_RECIPE_COLUMNS = (
    "reducer_offsets",
    "reducer_defaults",
    "reducer_memberships",
    "reducer_exclusion_membership_ids",
    "reducer_override_token_counts",
    "reduction_label_source_index",
    "reduction_label_membership_ids",
    "marginal_default_labels",
    "marginal_term_membership_ids",
    "marginal_term_offsets",
    "marginal_term_override_labels",
    "marginal_term_default_labels",
    "partition_override_marginal_offsets",
    "partition_override_marginal_values",
    "cancellation_memberships",
)


@dataclass(frozen=True, slots=True)
class PackedPartitionRuntimePlan:
    """One immutable columnar recipe, from cold publication through rerooting.

    Reducer defaults use -2 for an inactive partition and -1 for no default;
    memberships and marginal labels use -1 for their absent/default sentinel.
    Offsets address flat columns, never reconstructed per-partition objects.
    Native-backed arrays retain their snapshot through the buffer owner.
    """

    reducer_offsets: np.ndarray
    reducer_defaults: np.ndarray
    reducer_memberships: np.ndarray
    reducer_exclusion_membership_ids: np.ndarray
    reducer_override_token_counts: np.ndarray
    ordinary_memberships: CanonicalMembershipCollection
    reduction_memberships: CanonicalMembershipCollection
    marginal_memberships: CanonicalMembershipCollection
    exclusion_memberships: CanonicalMembershipCollection
    reduction_label_source_index: np.ndarray
    reduction_label_membership_ids: np.ndarray
    marginal_default_labels: np.ndarray
    marginal_term_membership_ids: np.ndarray
    marginal_term_offsets: np.ndarray
    marginal_term_override_labels: np.ndarray
    marginal_term_default_labels: np.ndarray
    partition_override_marginal_offsets: np.ndarray
    partition_override_marginal_values: np.ndarray
    cancellation_memberships: np.ndarray
    maximum_default_exclusions: int
    device_controls: PackedReductionControlPlan | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    _validate: InitVar[bool] = True

    def __post_init__(self, _validate: bool) -> None:
        if not _validate:
            return  # Native admission, or a controls-only view of validated columns.
        for name in _REDUCTION_RECIPE_COLUMNS:
            value = getattr(self, name)
            ndim = 2 if name == "cancellation_memberships" else 1
            if (
                value.dtype != np.dtype(np.int64)
                or value.ndim != ndim
                or not value.flags.c_contiguous
            ):
                raise ValueError(f"reduction recipe {name} must be packed int64")
            value.setflags(write=False)
        partitions = self.reducer_defaults.size
        if not (
            self.reducer_exclusion_membership_ids.size
            == self.reducer_override_token_counts.size
            == partitions
        ):
            raise ValueError("reduction recipe partition columns differ")
        if not (
            self.reduction_label_source_index.size
            == self.reduction_label_membership_ids.size
            == self.reducer_memberships.size
        ):
            raise ValueError("reduction recipe label columns differ")
        if (
            self.marginal_term_override_labels.size
            != self.marginal_term_default_labels.size
        ):
            raise ValueError("reduction recipe marginal labels differ")
        if self.cancellation_memberships.shape[1] != 2:
            raise ValueError("reduction recipe cancellation pairs are malformed")
        for offsets, rows, values in (
            (self.reducer_offsets, partitions, self.reducer_memberships),
            (
                self.marginal_term_offsets,
                self.marginal_term_membership_ids.size,
                self.marginal_term_override_labels,
            ),
            (
                self.partition_override_marginal_offsets,
                partitions,
                self.partition_override_marginal_values,
            ),
        ):
            if (
                offsets.size != rows + 1
                or offsets[0] != 0
                or offsets[-1] != values.size
                or bool(np.any(offsets[1:] < offsets[:-1]))
            ):
                raise ValueError("reduction recipe offsets are malformed")

    @property
    def membership_count(self) -> int:
        return len(self.reduction_memberships.lengths)


def _control_plan_key(
    packed: np.ndarray,
    error_multipliers: np.ndarray,
    *,
    default_group_indices: tuple[int, ...],
    default_partition_ids: tuple[int, ...],
    maximum_marginal_terms: int,
    reduction_buckets: tuple[tuple[int, int, int], ...],
    exclusion_buckets: tuple[tuple[int, int, int], ...],
    marginal_buckets: tuple[tuple[int, int, int], ...],
) -> StructuralKey:
    return structural_key(
        "packed-reduction-controls-v3",
        packed,
        error_multipliers,
        default_group_indices,
        default_partition_ids,
        maximum_marginal_terms,
        reduction_buckets,
        exclusion_buckets,
        marginal_buckets,
    )


def attach_packed_reduction_device_controls(
    plan: PackedPartitionRuntimePlan,
    *,
    cache_key: StructuralKey | None = None,
) -> PackedPartitionRuntimePlan:
    """Pack cold and projected recipes through the same native consumer."""
    from ....native.symbolic_schema import prepare_reduction_controls

    (
        packed_bytes,
        offsets,
        default_group_indices,
        default_partition_ids,
        error_bytes,
        maximum_terms,
        reduction_buckets,
        exclusion_buckets,
        marginal_buckets,
    ) = prepare_reduction_controls(plan)
    return _attach_reduction_control_columns(
        plan,
        np.frombuffer(packed_bytes, dtype=np.int64),
        offsets,
        default_group_indices,
        default_partition_ids,
        np.frombuffer(error_bytes, dtype=np.float64),
        maximum_terms,
        reduction_buckets,
        exclusion_buckets,
        marginal_buckets,
        cache_key,
    )


def _attach_reduction_control_columns(
    plan,
    packed,
    offsets,
    default_group_indices,
    default_partition_ids,
    error_multipliers,
    maximum_marginal_terms,
    reduction_buckets,
    exclusion_buckets,
    marginal_buckets,
    cache_key,
):
    """Attach the device image without changing ownership of recipe columns."""
    if cache_key is None:
        cache_key = _control_plan_key(
            packed,
            error_multipliers,
            default_group_indices=tuple(default_group_indices),
            default_partition_ids=tuple(default_partition_ids),
            maximum_marginal_terms=maximum_marginal_terms,
            reduction_buckets=reduction_buckets,
            exclusion_buckets=exclusion_buckets,
            marginal_buckets=marginal_buckets,
        )
    controls = PackedReductionControlPlan(
        packed_int64=packed,
        vector_offsets=tuple(offsets),
        source_default_group_indices_host=tuple(default_group_indices),
        source_default_partition_ids=tuple(default_partition_ids),
        source_default_error_multipliers=error_multipliers,
        source_default_maximum_marginal_terms=maximum_marginal_terms,
        reduction_membership_buckets=reduction_buckets,
        exclusion_membership_buckets=exclusion_buckets,
        marginal_membership_buckets=marginal_buckets,
        cache_key=cache_key,
    )
    return replace(plan, device_controls=controls, _validate=False)


@dataclass(frozen=True, slots=True)
class _StaticPartitionRow:
    explicit_count: int
    default_count: int
    marginal_membership_ids: tuple[int, ...]
    override_membership_identities: tuple[MembershipRowIdentity, ...]


@dataclass(frozen=True, slots=True)
class _StaticPartitionGeometry:
    """Input-determined partition work shared by every restored topology."""

    rows: tuple[_StaticPartitionRow, ...]
    ordinary_memberships: CanonicalMembershipCollection
    marginal_memberships: CanonicalMembershipCollection

    @property
    def resident_bytes(self) -> int:
        # Token rows and compact token-set payloads are independently owned by
        # ReductionAssetCache tiers.  Geometry owns only immutable recipes and
        # references, so do not charge shared payload again here.
        return int(
            512
            + sum(
                160
                + 16 * len(row.marginal_membership_ids)
                + 96 * len(row.override_membership_identities)
                for row in self.rows
            )
        )


class PackedPartitionKernelProtocol(Protocol):
    """Minimal packed-token contract shared by symbolic kernel backends."""

    @property
    def ordinary_token_ids(self) -> Sequence[int]: ...

    @property
    def partitions(self) -> Sequence[PackedKernelPartition]: ...

    @property
    def tokenizer_fingerprint(self) -> str: ...


def _outcome_id(outcome: object) -> int:
    if isinstance(outcome, bool) or not isinstance(outcome, int):
        raise TypeError("active packed partition outcomes must be integer selectors")
    return int(outcome)


def _encode_membership(values: np.ndarray) -> bytes:
    if values.ndim != 1 or values.size == 0:
        raise ValueError("runtime membership must be a non-empty vector")
    if int(values[0]) < 0 or int(values[-1]) >= (1 << 32):
        raise OverflowError("runtime token membership exceeds uint32")
    return values.astype(np.dtype(">u4"), copy=False).tobytes()


def _packed_row_identity(
    membership: PackedKernelTokenMembership,
) -> MembershipRowIdentity:
    """Reference immutable packed bytes; no content digest or second scan."""
    return MembershipRowIdentity(membership.count, membership.uint32_be)


class _ExplicitMembershipInterner:
    """Content-address and validate override unions only when first active.

    Symbolic partitions often relabel the same token memberships for many
    parser states.  XGrammar similarly treats tokenizer-derived token sets as
    immutable compiled assets.  The compiler attests both the logical token
    sequence and its exact packed uint32 spelling.  Matching both identities
    reuses a union without decompressing the same row per parser-state or
    semantic-branch activation; the authoritative unpack boundary verifies
    the packed identities and the ordinary-token universe.
    """

    def __init__(
        self,
        ordinary: np.ndarray,
        *,
        assets: ReductionAssetCache,
        tokenizer_fingerprint: str,
        ordinary_identity: MembershipRowIdentity,
    ) -> None:
        self._ordinary = ordinary
        self._assets = assets
        self._tokenizer_fingerprint = tokenizer_fingerprint
        self._ordinary_identity = ordinary_identity
        from ....native.symbolic_schema import _require_native

        self._compact_union = _require_native("build_compact_membership_union")
        self._compact_workspace = _require_native("create_compact_union_workspace")(
            ordinary
        )
        # Local scratch, not a new cache tier. Bound the direct-ID map so an
        # otherwise tiny sparse vocabulary cannot allocate a uint32-size map.
        self._ordinal_by_token = _dense_ordinal_index(ordinary)
        empty = np.empty(0, dtype=np.uint32)
        empty.setflags(write=False)
        self._empty = assets.compact_token_set(
            tokenizer_fingerprint,
            ordinary_identity,
            ordinary,
            empty,
        )

    def union(
        self,
        partition: PackedKernelPartition,
        *,
        identities: tuple[MembershipRowIdentity, ...] | None = None,
    ) -> CompactTokenSet:
        groups = partition.override_groups
        if not groups:
            return self._empty
        if isinstance(groups, PackedCsrGroups):
            raw, _offsets = groups._packed_csr
            return self._compact_union(self._compact_workspace, (raw,))
        if identities is None:
            identities = tuple(
                _packed_row_identity(group) for _outcome, group in groups
            )
        group_by_identity = {
            identity: group
            for identity, (_outcome, group) in zip(identities, groups, strict=True)
        }
        if len(group_by_identity) != len(groups):
            raise ValueError(
                "packed kernel partition override memberships are not disjoint"
            )
        group_identities = tuple(sorted(group_by_identity))

        def build_union() -> np.ndarray | _OrdinalTokenSubset:
            ordinals = self._ordinal_by_token
            if ordinals is not None:
                # A partition is a disjoint union. Mark ordinals in one linear
                # pass instead of concatenating endian-converted arrays and
                # comparison-sorting all tokens. Cardinality detects overlap,
                # including duplicate tokens inside an individual membership.
                payloads = []
                for identity in group_identities:
                    group = group_by_identity[identity]
                    raw = identity.encoded
                    if len(raw) != 4 * group.count:
                        raise ValueError(
                            "packed kernel token membership length mismatch"
                        )
                    payloads.append(raw)
                if _native_disjoint_union is None:
                    raise RuntimeError(
                        "native cold compiler requires build_disjoint_membership_union; rebuild the native extension"
                    )
                member_bytes, ordinal_bytes = _native_disjoint_union(
                    self._ordinary,
                    ordinals,
                    tuple(payloads),
                )
                return _OrdinalTokenSubset(
                    np.frombuffer(member_bytes, dtype=np.uint32),
                    np.frombuffer(ordinal_bytes, dtype=np.uint32),
                )
            arrays = tuple(
                np.frombuffer(
                    identity.encoded,
                    dtype=np.dtype(">u4"),
                ).astype(np.uint32)
                for identity in group_identities
            )
            if len(arrays) == 1:
                explicit = arrays[0]
            else:
                explicit = np.concatenate(arrays)
                explicit.sort()
            if explicit.size > 1 and bool(np.any(explicit[1:] <= explicit[:-1])):
                raise ValueError(
                    "packed kernel partition override tokens are not disjoint, "
                    "sorted memberships"
                )
            # compact_token_union -> compact_token_set validates the universe
            # while calculating ordinals. Do not perform the same search here.
            explicit.setflags(write=False)
            return explicit

        return self._assets._compact_token_union_normalized(
            self._tokenizer_fingerprint,
            self._ordinary_identity,
            self._ordinary,
            group_identities,
            build_union,
        )


def _build_active_partition_unions(
    kernel: PackedPartitionKernelProtocol,
    *,
    labels_by_partition: Mapping[int, set[int]],
    geometry: _StaticPartitionGeometry,
    explicit_memberships: _ExplicitMembershipInterner,
) -> dict[int, CompactTokenSet]:
    """Build cold active-branch unions concurrently, then bind in ID order.

    Only topology-active partitions enter this path.  Work is greedily packed
    into at most the process-wide native compilation budget, rather than
    allocating one future per parser partition.  Each union is immutable and
    content-addressed; the underlying cache provides single-flight sharing if
    concurrent layouts request the same recipe.  Results are deliberately
    returned by partition ID so the caller's reducer ordering and tie-breaks
    remain independent of worker completion order.
    """

    active_partition_ids = tuple(
        partition_id
        for partition_id in range(len(kernel.partitions))
        if labels_by_partition.get(partition_id)
    )
    if not active_partition_ids:
        return {}

    work_pool = get_native_compile_work_pool()
    worker_count = min(work_pool.max_workers, len(active_partition_ids))
    if worker_count == 1:
        built = work_pool.map_ordered(
            lambda partition_id: (
                partition_id,
                explicit_memberships.union(
                    kernel.partitions[partition_id],
                    identities=geometry.rows[
                        partition_id
                    ].override_membership_identities,
                ),
            ),
            active_partition_ids,
            phase="active_partition_unions",
        )
        return dict(built)

    # Largest-first deterministic packing avoids one unusually dense token
    # partition dominating a worker while bounding queued futures by the
    # service-wide CPU budget.
    partition_ids_by_weight = sorted(
        active_partition_ids,
        key=lambda partition_id: (
            -geometry.rows[partition_id].explicit_count,
            partition_id,
        ),
    )
    buckets: list[list[int]] = [[] for _ in range(worker_count)]
    bucket_weights = [0] * worker_count
    for partition_id in partition_ids_by_weight:
        bucket_id = min(
            range(worker_count),
            key=lambda candidate: (bucket_weights[candidate], candidate),
        )
        buckets[bucket_id].append(partition_id)
        bucket_weights[bucket_id] += geometry.rows[partition_id].explicit_count
    chunks = tuple(tuple(sorted(bucket)) for bucket in buckets if bucket)

    def build_chunk(
        partition_ids: tuple[int, ...],
    ) -> tuple[tuple[int, CompactTokenSet], ...]:
        return tuple(
            (
                partition_id,
                explicit_memberships.union(
                    kernel.partitions[partition_id],
                    identities=geometry.rows[
                        partition_id
                    ].override_membership_identities,
                ),
            )
            for partition_id in partition_ids
        )

    built_chunks = work_pool.map_ordered(
        build_chunk,
        chunks,
        phase="active_partition_unions",
    )
    return {
        partition_id: membership
        for chunk in built_chunks
        for partition_id, membership in chunk
    }


def _validated_reduction_label_groups(kernel, labels_by_partition, label_by_key):
    from ....native.symbolic_schema import validate_reduction_label_maps

    if validate_reduction_label_maps(
        label_by_key, labels_by_partition, len(kernel.partitions)
    ):
        return labels_by_partition
    # Preserve general Mapping/iterable compatibility when the native exact
    # dict/set boundary does not apply; production maps take the path above.
    expected_labels_by_partition: dict[int, set[int]] = {}
    label_keys_by_id: list[tuple[int, int] | None] = [None] * len(label_by_key)
    for (partition_id, raw_outcome), label_id in label_by_key.items():
        outcome = _outcome_id(raw_outcome)
        if not 0 <= partition_id < len(kernel.partitions):
            raise ValueError("packed label partition is outside the partition table")
        if isinstance(label_id, bool) or not isinstance(label_id, int):
            raise TypeError("packed partition label IDs must be integers")
        if not 0 <= label_id < len(label_by_key):
            raise ValueError("packed partition label IDs must be dense")
        if label_keys_by_id[label_id] is not None:
            raise ValueError("packed partition label IDs must be unique")
        label_keys_by_id[label_id] = (partition_id, outcome)
        expected_labels_by_partition.setdefault(partition_id, set()).add(outcome)
    if any(key is None for key in label_keys_by_id):
        raise ValueError("packed partition label IDs must be dense")
    normalized_labels = {
        partition_id: {_outcome_id(outcome) for outcome in outcomes}
        for partition_id, outcomes in labels_by_partition.items()
    }
    if normalized_labels != expected_labels_by_partition:
        raise ValueError("packed labels_by_partition disagrees with label_by_key")
    return expected_labels_by_partition


def build_packed_partition_runtime_plan(
    kernel: PackedPartitionKernelProtocol,
    *,
    asset_cache: ReductionAssetCache | None = None,
    labels_by_partition: Mapping[int, set[int]],
    label_by_key: Mapping[tuple[int, int], int],
    execution_plan: str = "full",
) -> PackedPartitionRuntimePlan:
    """Build exact reducer geometry without materializing rich partitions."""
    if execution_plan not in {"full", "semiring", "viterbi"}:
        raise ValueError("execution_plan must be 'full', 'semiring', or 'viterbi'")
    include_marginals = execution_plan == "full"
    include_probability_sums = execution_plan != "viterbi"
    assets = asset_cache or ReductionAssetCache()
    ordinary = np.asarray(kernel.ordinary_token_ids, dtype=np.uint32)
    if ordinary.ndim != 1 or ordinary.size == 0:
        raise ValueError("packed symbolic kernel has no ordinary token universe")
    expected_labels_by_partition = _validated_reduction_label_groups(
        kernel,
        labels_by_partition,
        label_by_key,
    )
    ordinary_encoded = _encode_membership(ordinary)
    ordinary_identity = MembershipRowIdentity(
        count=int(ordinary.size),
        encoded=ordinary_encoded,
    )
    key = PartitionGeometryKey(
        tokenizer_fingerprint=kernel.tokenizer_fingerprint,
        ordinary=ordinary_identity,
        partition_fingerprints=tuple(
            partition.artifact_fingerprint for partition in kernel.partitions
        ),
        include_marginals=include_marginals,
    )
    geometry = assets.partition_geometry(
        key,
        lambda: _build_static_partition_geometry(
            kernel,
            assets=assets,
            ordinary=ordinary,
            ordinary_encoded=ordinary_encoded,
            ordinary_identity=ordinary_identity,
            include_marginals=include_marginals,
        ),
    )
    return _build_packed_partition_runtime_plan(
        kernel,
        assets=assets,
        labels_by_partition=expected_labels_by_partition,
        label_by_key=label_by_key,
        ordinary=ordinary,
        geometry=geometry,
        include_marginals=include_marginals,
        include_probability_sums=include_probability_sums,
    )


def _build_static_partition_geometry(
    kernel: PackedPartitionKernelProtocol,
    *,
    assets: ReductionAssetCache,
    ordinary: np.ndarray,
    ordinary_encoded: bytes,
    ordinary_identity: MembershipRowIdentity,
    include_marginals: bool,
) -> _StaticPartitionGeometry:
    """Build cheap recipes; defer union decoding to an active branch."""

    from ....native import symbolic_schema

    prepared = symbolic_schema.prepare_reduction_memberships(
        kernel.partitions,
        int(ordinary.size),
    )
    inputs, encoded_rows = prepared
    identities = tuple(
        MembershipRowIdentity(len(encoded) // 4, encoded) for encoded in encoded_rows
    )
    ordinary_memberships, _ = assets.canonicalize(
        kernel.tokenizer_fingerprint,
        (ordinary_encoded,),
    )
    marginal_memberships, remap = assets.canonicalize_identified(
        kernel.tokenizer_fingerprint,
        tuple(zip(encoded_rows, identities, strict=True)) if include_marginals else (),
    )
    return _StaticPartitionGeometry(
        rows=symbolic_schema.publish_reduction_geometry(
            inputs,
            identities,
            remap if include_marginals else None,
            _StaticPartitionRow,
        ),
        ordinary_memberships=ordinary_memberships,
        marginal_memberships=marginal_memberships,
    )


def _build_packed_partition_runtime_plan(
    kernel: PackedPartitionKernelProtocol,
    *,
    assets: ReductionAssetCache,
    labels_by_partition: Mapping[int, set[int]],
    label_by_key: Mapping[tuple[int, int], int],
    ordinary: np.ndarray,
    geometry: _StaticPartitionGeometry,
    include_marginals: bool,
    include_probability_sums: bool,
) -> PackedPartitionRuntimePlan:
    """Bind native recipes through the existing asset and final-plan interfaces."""
    from ....native.symbolic_schema import (
        finalize_reduction_recipe,
        prepare_packed_reduction_recipe,
    )

    explicit_memberships = _ExplicitMembershipInterner(
        ordinary,
        assets=assets,
        tokenizer_fingerprint=kernel.tokenizer_fingerprint,
        ordinary_identity=geometry.ordinary_memberships.key.rows[0],
    )
    active_explicit_memberships = _build_active_partition_unions(
        kernel,
        labels_by_partition=labels_by_partition,
        geometry=geometry,
        explicit_memberships=explicit_memberships,
    )
    recipe = prepare_packed_reduction_recipe(
        kernel.partitions,
        geometry.rows,
        label_by_key,
        ordinary,
        active_explicit_memberships,
        include_marginals,
        include_probability_sums,
        MembershipRowIdentity,
        RejectTokenOutcome,
    )
    (
        reducers,
        reducer_exclusion_memberships,
        marginal_default_labels,
        marginal_terms,
        cancellation_partitions,
        maximum_default_exclusions,
        reduction_group_label_ids,
        reduction_label_source_index,
        identified_rows,
    ) = recipe
    reduction_memberships, reduction_remap = assets.canonicalize_identified(
        kernel.tokenizer_fingerprint,
        identified_rows,
    )
    exclusion_rows = tuple(
        membership
        for membership in reducer_exclusion_memberships
        if membership is not None
    )
    exclusion_memberships, exclusion_remap = assets.canonicalize(
        kernel.tokenizer_fingerprint,
        exclusion_rows,
    )
    publication = finalize_reduction_recipe(
        reducers,
        reducer_exclusion_memberships,
        reduction_remap,
        exclusion_remap,
        cancellation_partitions,
        reduction_group_label_ids,
        len(label_by_key),
        reduction_label_source_index,
        marginal_default_labels,
        marginal_terms,
        tuple(row.marginal_membership_ids for row in geometry.rows),
    )
    columns = {
        name: np.frombuffer(data, dtype=np.int64)
        for name, data in publication.items()
    }
    columns["cancellation_memberships"] = columns["cancellation_memberships"].reshape(-1, 2)
    return attach_packed_reduction_device_controls(
        PackedPartitionRuntimePlan(
            **columns,
            ordinary_memberships=geometry.ordinary_memberships,
            reduction_memberships=reduction_memberships,
            marginal_memberships=geometry.marginal_memberships,
            exclusion_memberships=exclusion_memberships,
            maximum_default_exclusions=maximum_default_exclusions,
            _validate=False,  # Native finalization validated these immutable bytes.
        )
    )


__all__ = [
    "PackedPartitionRuntimePlan",
    "PackedReductionControlPlan",
    "attach_packed_reduction_device_controls",
    "build_packed_partition_runtime_plan",
]
