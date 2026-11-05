"""Device-resident geometry shared by exact token-partition reducers."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from ..cancellation import (
    CancellationPlan,
    CancellationTensors,
    bind_cancellation_plan,
)
from .partition_plan import PackedPartitionRuntimePlan
from .reduction_assets import (
    DeviceCancellationAsset,
    DeviceMembershipCollection,
    ReductionAssetCache,
    device_storage_key,
)


@dataclass(frozen=True, slots=True)
class PackedReductionDeviceLayout:
    """One canonical device representation for ordinary-token reduction."""

    reducer_offsets: np.ndarray
    reducer_defaults: np.ndarray
    reducer_memberships: np.ndarray
    reducer_exclusion_membership_ids: np.ndarray
    reducer_override_token_counts: np.ndarray
    reducer_excluded_token_ids: tuple[Tensor | None, ...]
    ordinary_memberships: DeviceMembershipCollection
    reduction_memberships: DeviceMembershipCollection
    marginal_memberships: DeviceMembershipCollection | None
    exclusion_memberships: DeviceMembershipCollection
    unique_memberships: int
    maximum_default_exclusions: int
    label_count: int
    label_source_index: Tensor
    marginal_default_labels: Tensor
    marginal_membership_token_ids: tuple[Tensor, ...]
    marginal_membership_override_labels: tuple[Tensor, ...]
    marginal_membership_default_labels: tuple[Tensor, ...]
    cancellation_fallback_plan: CancellationPlan | None
    cancellation_asset: DeviceCancellationAsset | None
    source_membership_group_indices: Tensor | None = None
    source_membership_ids: Tensor | None = None
    source_default_group_indices: Tensor | None = None
    source_default_group_indices_host: tuple[int, ...] = ()
    source_default_partition_ids: tuple[int, ...] = ()
    source_default_exclusion_membership_ids: Tensor | None = None
    source_default_error_multipliers: Tensor | None = None
    source_default_marginal_term_ids: Tensor | None = None
    source_default_marginal_term_offsets: Tensor | None = None
    source_default_maximum_marginal_terms: int = 0
    reduction_membership_bucket_ids: Tensor | None = None
    reduction_membership_buckets: tuple[tuple[int, int, int], ...] = ()
    marginal_membership_bucket_ids: Tensor | None = None
    marginal_membership_buckets: tuple[tuple[int, int, int], ...] = ()
    marginal_term_membership_ids: Tensor | None = None
    marginal_term_override_labels: Tensor | None = None
    marginal_term_default_labels: Tensor | None = None
    marginal_term_lengths: Tensor | None = None
    exclusion_membership_bucket_ids: Tensor | None = None
    exclusion_membership_buckets: tuple[tuple[int, int, int], ...] = ()

    @property
    def ordinary_token_ids(self) -> Tensor:
        return self.ordinary_memberships.token_ids

    @property
    def membership_token_ids(self) -> Tensor:
        return self.reduction_memberships.token_ids

    @property
    def membership_lengths(self) -> Tensor:
        return self.reduction_memberships.lengths

    @property
    def cancellation_fallback_tensors(self) -> CancellationTensors | None:
        if self.cancellation_asset is None:
            return None
        return self.cancellation_asset.tensors

    def direct_device_tensors(self) -> tuple[Tensor, ...]:
        """Return direct tensors without walking host-only reducer metadata."""

        optional = (
            self.source_membership_group_indices,
            self.source_membership_ids,
            self.source_default_group_indices,
            self.source_default_exclusion_membership_ids,
            self.source_default_error_multipliers,
            self.source_default_marginal_term_ids,
            self.source_default_marginal_term_offsets,
            self.reduction_membership_bucket_ids,
            self.marginal_membership_bucket_ids,
            self.marginal_term_membership_ids,
            self.marginal_term_override_labels,
            self.marginal_term_default_labels,
            self.marginal_term_lengths,
            self.exclusion_membership_bucket_ids,
        )
        return (
            *(
                tensor
                for tensor in self.reducer_excluded_token_ids
                if tensor is not None
            ),
            self.label_source_index,
            self.marginal_default_labels,
            *self.marginal_membership_token_ids,
            *self.marginal_membership_override_labels,
            *self.marginal_membership_default_labels,
            *(tensor for tensor in optional if tensor is not None),
        )

    @property
    def shared_storage_keys(self) -> frozenset[tuple[str, int]]:
        keys = set(self.ordinary_memberships.storage_keys)
        keys.update(self.reduction_memberships.storage_keys)
        if self.marginal_memberships is not None:
            keys.update(self.marginal_memberships.storage_keys)
        keys.update(self.exclusion_memberships.storage_keys)
        if self.cancellation_asset is not None:
            keys.update(self.cancellation_asset.storage_keys)
        return frozenset(keys)

    @property
    def resident_bytes(self) -> int:
        """Bytes owned by this binding, excluding shared device assets."""

        seen = set(self.shared_storage_keys)
        total = 0

        def add(value: Tensor) -> None:
            nonlocal total
            storage = value.untyped_storage()
            key = device_storage_key(value)
            if key not in seen:
                seen.add(key)
                total += storage.nbytes()

        for tensor in self.direct_device_tensors():
            add(tensor)
        return max(1, total)


def narrow_reduction_device_layout(
    source: PackedReductionDeviceLayout,
    *,
    execution_plan: str,
) -> PackedReductionDeviceLayout:
    """Share weighted indices while preserving the narrow reducer's arithmetic.

    A full plan's marginal controls select a different CUDA default-sum path.
    Hide those controls for semiring/MAP just as an independently built narrow
    plan does. The remaining views own their storage directly; no source
    executor, score workspace, stream, or mutable solver state is retained.
    """
    if execution_plan not in {"semiring", "viterbi"}:
        raise ValueError("narrow reduction requires a semiring or Viterbi plan")
    return replace(
        source,
        marginal_memberships=None,
        marginal_default_labels=source.marginal_default_labels[:0],
        marginal_membership_token_ids=(),
        marginal_membership_override_labels=(),
        marginal_membership_default_labels=(),
        source_default_marginal_term_ids=None,
        source_default_marginal_term_offsets=None,
        source_default_maximum_marginal_terms=0,
        marginal_membership_bucket_ids=None,
        marginal_membership_buckets=(),
        marginal_term_membership_ids=None,
        marginal_term_override_labels=None,
        marginal_term_default_labels=None,
        marginal_term_lengths=None,
        cancellation_fallback_plan=(
            source.cancellation_fallback_plan if execution_plan == "semiring" else None
        ),
        cancellation_asset=(
            source.cancellation_asset if execution_plan == "semiring" else None
        ),
        source_default_error_multipliers=(
            source.source_default_error_multipliers
            if execution_plan == "semiring"
            else None
        ),
    )


def _packed_exclusion_views(
    plan: PackedPartitionRuntimePlan,
    packed: DeviceMembershipCollection,
) -> tuple[Tensor | None, ...]:
    views: list[Tensor | None] = []
    for membership_id in plan.reducer_exclusion_membership_ids:
        if membership_id < 0:
            views.append(None)
            continue
        start = plan.exclusion_memberships.offsets[membership_id]
        stop = plan.exclusion_memberships.offsets[membership_id + 1]
        views.append(packed.token_ids[start:stop])
    return tuple(views)


def _marginal_views(
    plan: PackedPartitionRuntimePlan,
    packed: DeviceMembershipCollection,
    packed_override_labels: Tensor,
    packed_default_labels: Tensor,
) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...], tuple[Tensor, ...]]:
    token_ids: list[Tensor] = []
    override_labels: list[Tensor] = []
    default_labels: list[Tensor] = []
    for row, membership_id in enumerate(plan.marginal_term_membership_ids):
        start = plan.marginal_memberships.offsets[membership_id]
        stop = plan.marginal_memberships.offsets[membership_id + 1]
        token_ids.append(packed.token_ids[start:stop])
        term_offset, next_term = plan.marginal_term_offsets[row : row + 2]
        override_labels.append(packed_override_labels[term_offset:next_term])
        default_labels.append(packed_default_labels[term_offset:next_term])
    if plan.marginal_term_offsets[-1] != packed_override_labels.numel():
        raise RuntimeError("packed marginal labels are misaligned")
    return (
        tuple(token_ids),
        tuple(override_labels),
        tuple(default_labels),
    )


def materialize_reduction_device_layout(
    plan: PackedPartitionRuntimePlan,
    *,
    label_count: int,
    device: torch.device,
    asset_cache: ReductionAssetCache | None = None,
    execution_plan: str = "full",
    include_legacy_marginal_views: bool = True,
    packed_controls: Tensor | None = None,
    source_default_error_multipliers: Tensor | None = None,
) -> PackedReductionDeviceLayout:
    """Move one exact CPU partition plan to a device without parser objects."""

    if execution_plan not in {"full", "semiring", "viterbi"}:
        raise ValueError("execution_plan must be 'full', 'semiring', or 'viterbi'")

    assets = asset_cache or ReductionAssetCache()
    selected_device = torch.device(device)
    if selected_device.type == "cuda" and selected_device.index is None:
        selected_device = torch.device("cuda", torch.cuda.current_device())
    # The owning request/executor retains this projected layout. Never admit
    # H/start/active-label geometry into the schema asset cache.
    return _materialize_reduction_device_layout(
        plan,
        label_count=label_count,
        device=selected_device,
        assets=assets,
        execution_plan=execution_plan,
        include_legacy_marginal_views=include_legacy_marginal_views,
        packed_controls=packed_controls,
        source_default_error_multipliers=source_default_error_multipliers,
    )


def _materialize_reduction_device_layout(
    plan: PackedPartitionRuntimePlan,
    *,
    label_count: int,
    device: torch.device,
    assets: ReductionAssetCache,
    execution_plan: str,
    include_legacy_marginal_views: bool,
    packed_controls: Tensor | None,
    source_default_error_multipliers: Tensor | None,
) -> PackedReductionDeviceLayout:
    """Build one cache-miss device binding from an exact host plan."""

    include_marginals = execution_plan == "full"
    include_probability_sums = execution_plan != "viterbi"
    ordinary = assets.device_memberships(plan.ordinary_memberships, device)
    reduction = assets.device_memberships(plan.reduction_memberships, device)
    marginal = (
        assets.device_memberships(plan.marginal_memberships, device)
        if include_marginals
        else None
    )
    exclusions = assets.device_memberships(plan.exclusion_memberships, device)
    control_plan = plan.device_controls
    if control_plan is None:
        raise RuntimeError("packed reduction plan has no CPU-prepared controls")
    if packed_controls is None:
        packed_controls = torch.from_numpy(control_plan.packed_int64).to(device=device)
    elif (
        packed_controls.device != device
        or packed_controls.dtype != torch.int64
        or packed_controls.ndim != 1
        or not packed_controls.is_contiguous()
        or packed_controls.numel() != control_plan.packed_int64.size
    ):
        raise ValueError("prepacked reduction controls changed shape or device")

    def control(name: str) -> Tensor:
        start, stop = control_plan.vector_offset(name)
        return packed_controls[start:stop]

    if include_probability_sums:
        shared_cancellation = assets.cancellation(
            plan.ordinary_memberships,
            plan.exclusion_memberships,
        )
        candidates = tuple(
            (int(partition), int(row))
            for partition, row in plan.cancellation_memberships
        )
        fallback_plan = bind_cancellation_plan(
            None if shared_cancellation is None else shared_cancellation.plan,
            candidates
            if shared_cancellation is None
            else shared_cancellation.bind_candidates(candidates),
        )
        cancellation_asset = assets.device_cancellation(shared_cancellation, device)
    else:
        fallback_plan = None
        cancellation_asset = None
    source_default_group_indices_host = control_plan.source_default_group_indices_host
    source_default_partition_ids = control_plan.source_default_partition_ids
    source_default_maximum_marginal_terms = (
        control_plan.source_default_maximum_marginal_terms
    )
    marginal_default_labels = control("marginal_default_labels")
    if marginal is None or not include_legacy_marginal_views:
        marginal_token_ids = ()
        marginal_override_labels = ()
        marginal_membership_default_labels = ()
    else:
        (
            marginal_token_ids,
            marginal_override_labels,
            marginal_membership_default_labels,
        ) = _marginal_views(
            plan,
            marginal,
            control("marginal_term_override_labels"),
            control("marginal_term_default_labels"),
        )
    if include_probability_sums:
        if source_default_error_multipliers is None:
            source_default_error_multipliers = torch.from_numpy(
                control_plan.source_default_error_multipliers
            ).to(device=device)
        elif (
            source_default_error_multipliers.device != device
            or source_default_error_multipliers.dtype != torch.float64
            or source_default_error_multipliers.ndim != 1
            or not source_default_error_multipliers.is_contiguous()
            or source_default_error_multipliers.numel()
            != control_plan.source_default_error_multipliers.size
        ):
            raise ValueError(
                "prepacked reduction error multipliers changed shape or device"
            )
    else:
        source_default_error_multipliers = None
    return PackedReductionDeviceLayout(
        reducer_offsets=plan.reducer_offsets,
        reducer_defaults=plan.reducer_defaults,
        reducer_memberships=plan.reducer_memberships,
        reducer_override_token_counts=plan.reducer_override_token_counts,
        reducer_exclusion_membership_ids=(plan.reducer_exclusion_membership_ids),
        reducer_excluded_token_ids=_packed_exclusion_views(plan, exclusions),
        ordinary_memberships=ordinary,
        reduction_memberships=reduction,
        marginal_memberships=marginal,
        exclusion_memberships=exclusions,
        unique_memberships=plan.membership_count,
        maximum_default_exclusions=plan.maximum_default_exclusions,
        label_count=label_count,
        label_source_index=control("label_source_index"),
        source_membership_group_indices=(control("source_membership_group_indices")),
        source_membership_ids=control("source_membership_ids"),
        source_default_group_indices=control("source_default_group_indices"),
        source_default_group_indices_host=(source_default_group_indices_host),
        source_default_partition_ids=source_default_partition_ids,
        source_default_exclusion_membership_ids=(
            control("source_default_exclusion_membership_ids")
        ),
        source_default_error_multipliers=(source_default_error_multipliers),
        source_default_marginal_term_ids=(
            control("source_default_marginal_term_ids") if include_marginals else None
        ),
        source_default_marginal_term_offsets=(
            control("source_default_marginal_term_offsets")
            if include_marginals
            else None
        ),
        source_default_maximum_marginal_terms=(source_default_maximum_marginal_terms),
        reduction_membership_bucket_ids=(control("reduction_membership_bucket_ids")),
        reduction_membership_buckets=(control_plan.reduction_membership_buckets),
        exclusion_membership_bucket_ids=(control("exclusion_membership_bucket_ids")),
        exclusion_membership_buckets=(control_plan.exclusion_membership_buckets),
        marginal_membership_bucket_ids=(
            control("marginal_membership_bucket_ids") if marginal is not None else None
        ),
        marginal_membership_buckets=(control_plan.marginal_membership_buckets),
        marginal_term_membership_ids=(
            control("marginal_term_membership_ids") if include_marginals else None
        ),
        marginal_term_override_labels=(
            control("marginal_term_override_labels") if include_marginals else None
        ),
        marginal_term_default_labels=(
            control("marginal_term_default_labels") if include_marginals else None
        ),
        marginal_term_lengths=(
            control("marginal_term_lengths") if include_marginals else None
        ),
        marginal_default_labels=marginal_default_labels,
        marginal_membership_token_ids=marginal_token_ids,
        marginal_membership_override_labels=marginal_override_labels,
        marginal_membership_default_labels=marginal_membership_default_labels,
        cancellation_fallback_plan=fallback_plan,
        cancellation_asset=cancellation_asset,
    )


__all__ = [
    "PackedReductionDeviceLayout",
    "materialize_reduction_device_layout",
]
