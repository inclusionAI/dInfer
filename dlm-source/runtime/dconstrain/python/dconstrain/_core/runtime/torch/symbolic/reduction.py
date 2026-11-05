"""Exact token-partition probability reduction for symbolic kernels."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..cancellation import direct_default_sums_from_ordinary
from ..probability import (
    LogScoreValidationCertificate,
    ProbabilityValidationCertificate,
    exact_stable_topk_ordinals,
)
from .reduction_layout import PackedReductionDeviceLayout


@dataclass(frozen=True, slots=True)
class LabelMaximaWorkspace:
    """Caller-owned CUDA outputs for one repeated max-label reduction."""

    ordinary_values: Tensor
    top_values: Tensor
    top_token_ids: Tensor
    membership_maxima: Tensor
    membership_argmax: Tensor
    membership_source_maxima: Tensor
    membership_source_argmax: Tensor
    source_maxima: Tensor
    source_argmax: Tensor
    label_maxima: Tensor
    label_argmax: Tensor
    unresolved: Tensor


def allocate_label_maxima_workspace(
    layout: PackedReductionDeviceLayout,
    *,
    length: int,
    dtype: torch.dtype,
    device: torch.device,
) -> LabelMaximaWorkspace:
    """Allocate one BLOCK-owned max reduction workspace outside hot rounds."""

    if length <= 0 or device.type != "cuda":
        raise ValueError("label-max workspace requires nonempty CUDA geometry")
    membership_count = int(layout.unique_memberships)
    source_count = int(layout.label_count)
    label_count = int(layout.label_source_index.numel())
    membership_source_count = int(
        0
        if layout.source_membership_group_indices is None
        else layout.source_membership_group_indices.numel()
    )
    default_count = int(
        0
        if layout.source_default_group_indices is None
        else layout.source_default_group_indices.numel()
    )
    ordinary_count = int(layout.ordinary_token_ids.numel())
    keep = min(layout.maximum_default_exclusions + 1, 64) if default_count else 0
    return LabelMaximaWorkspace(
        ordinary_values=torch.empty(
            (length, ordinary_count), dtype=dtype, device=device
        ),
        top_values=torch.empty((length, keep), dtype=dtype, device=device),
        top_token_ids=torch.empty(
            (length, keep),
            dtype=layout.ordinary_token_ids.dtype,
            device=device,
        ),
        membership_maxima=torch.empty(
            (length, membership_count),
            dtype=dtype,
            device=device,
        ),
        membership_argmax=torch.empty(
            (length, membership_count),
            dtype=torch.long,
            device=device,
        ),
        membership_source_maxima=torch.empty(
            (length, membership_source_count),
            dtype=dtype,
            device=device,
        ),
        membership_source_argmax=torch.empty(
            (length, membership_source_count),
            dtype=torch.long,
            device=device,
        ),
        source_maxima=torch.empty((length, source_count), dtype=dtype, device=device),
        source_argmax=torch.empty(
            (length, source_count),
            dtype=torch.long,
            device=device,
        ),
        label_maxima=torch.empty((length, label_count), dtype=dtype, device=device),
        label_argmax=torch.empty(
            (length, label_count),
            dtype=torch.long,
            device=device,
        ),
        unresolved=torch.empty(
            (length, default_count), dtype=torch.bool, device=device
        ),
    )


def _segment_min_token_ids(candidates: Tensor, lengths: Tensor) -> Tensor:
    """Reduce stable token ties in int64 without score-dtype truncation."""

    if candidates.ndim != 2 or lengths.ndim != 1:
        raise ValueError("token candidates and segment lengths have invalid shape")
    segment_count = int(lengths.numel())
    groups = torch.repeat_interleave(
        torch.arange(segment_count, dtype=torch.long, device=candidates.device),
        lengths,
        output_size=int(candidates.shape[1]),
    )
    output = torch.full(
        (int(candidates.shape[0]), segment_count),
        torch.iinfo(torch.long).max,
        dtype=torch.long,
        device=candidates.device,
    )
    output.scatter_reduce_(
        1,
        groups.unsqueeze(0).expand(int(candidates.shape[0]), -1),
        candidates,
        reduce="amin",
        include_self=True,
    )
    return output


def _source_group_views(
    layout: PackedReductionDeviceLayout,
) -> tuple[Tensor, Tensor, Tensor, tuple[int, ...], tuple[int, ...]]:
    membership_group_indices = layout.source_membership_group_indices
    membership_ids = layout.source_membership_ids
    default_group_indices = layout.source_default_group_indices
    if (
        membership_group_indices is not None
        and membership_ids is not None
        and default_group_indices is not None
    ):
        return (
            membership_group_indices,
            membership_ids,
            default_group_indices,
            layout.source_default_group_indices_host,
            layout.source_default_partition_ids,
        )

    raise RuntimeError("packed reduction layout has no prepared source controls")


def reduce_packed_memberships(
    layout: PackedReductionDeviceLayout,
    probabilities: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    token_ids = layout.membership_token_ids
    lengths = layout.membership_lengths
    membership_count = layout.unique_memberships
    assert lengths.numel() == membership_count
    if membership_count == 0:
        empty_values = probabilities.new_empty((probabilities.shape[0], 0))
        empty_tokens = torch.empty(
            (probabilities.shape[0], 0),
            dtype=torch.long,
            device=probabilities.device,
        )
        return empty_values, empty_values.clone(), empty_tokens
    if probabilities.device.type == "cuda":
        bucket_ids = layout.reduction_membership_bucket_ids
        if bucket_ids is not None and layout.reduction_membership_buckets:
            from ...triton import reduction as triton_reduction

            return triton_reduction.reduce_memberships(
                layout.reduction_memberships,
                probabilities,
                bucket_ids,
                layout.reduction_membership_buckets,
            )

    values = probabilities.index_select(-1, token_ids)
    row_lengths = lengths.unsqueeze(0).expand(probabilities.shape[0], -1)
    sums = torch.segment_reduce(values, "sum", lengths=row_lengths, axis=1)
    maxima = torch.segment_reduce(values, "max", lengths=row_lengths, axis=1)
    expanded_maxima = torch.repeat_interleave(
        maxima,
        lengths,
        dim=-1,
        output_size=token_ids.numel(),
    )
    candidate_token_ids = torch.where(
        values == expanded_maxima,
        token_ids.to(dtype=torch.long).unsqueeze(0),
        torch.iinfo(torch.long).max,
    )
    argmax_token_ids = _segment_min_token_ids(candidate_token_ids, lengths)
    return sums, maxima, argmax_token_ids


def reduce_packed_membership_sums(
    layout: PackedReductionDeviceLayout,
    probabilities: Tensor,
) -> Tensor:
    """Reduce explicit membership groups without max-plus evidence."""

    token_ids = layout.membership_token_ids
    lengths = layout.membership_lengths
    membership_count = layout.unique_memberships
    if membership_count == 0:
        return probabilities.new_empty((probabilities.shape[0], 0))
    if probabilities.device.type == "cuda":
        bucket_ids = layout.reduction_membership_bucket_ids
        if bucket_ids is not None and layout.reduction_membership_buckets:
            from ...triton import reduction as triton_reduction

            return triton_reduction.reduce_membership_sums(
                layout.reduction_memberships,
                probabilities,
                bucket_ids,
                layout.reduction_membership_buckets,
            )
    values = probabilities.index_select(-1, token_ids)
    row_lengths = lengths.unsqueeze(0).expand(probabilities.shape[0], -1)
    return torch.segment_reduce(values, "sum", lengths=row_lengths, axis=1)


def reduce_packed_membership_maxima(
    layout: PackedReductionDeviceLayout,
    values: Tensor,
    *,
    output_maxima: Tensor | None = None,
    output_argmax: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Reduce only max-plus evidence for explicit membership groups."""

    token_ids = layout.membership_token_ids
    lengths = layout.membership_lengths
    membership_count = layout.unique_memberships
    if membership_count == 0:
        if output_maxima is not None and output_argmax is not None:
            return output_maxima, output_argmax
        return (
            values.new_empty((values.shape[0], 0)),
            torch.empty(
                (values.shape[0], 0),
                dtype=torch.long,
                device=values.device,
            ),
        )
    if values.device.type == "cuda":
        bucket_ids = layout.reduction_membership_bucket_ids
        if bucket_ids is not None and layout.reduction_membership_buckets:
            from ...triton import reduction as triton_reduction

            return triton_reduction.reduce_membership_maxima(
                layout.reduction_memberships,
                values,
                bucket_ids,
                layout.reduction_membership_buckets,
                output_maxima=output_maxima,
                output_argmax=output_argmax,
            )
    selected = values.index_select(-1, token_ids)
    row_lengths = lengths.unsqueeze(0).expand(values.shape[0], -1)
    maxima = torch.segment_reduce(selected, "max", lengths=row_lengths, axis=1)
    expanded = torch.repeat_interleave(
        maxima,
        lengths,
        dim=-1,
        output_size=token_ids.numel(),
    )
    stable_token_ids = token_ids.to(dtype=torch.long)
    candidates = torch.where(
        selected == expanded,
        stable_token_ids.unsqueeze(0),
        torch.iinfo(torch.long).max,
    )
    return maxima, _segment_min_token_ids(candidates, lengths)


def reduce_label_maxima(
    layout: PackedReductionDeviceLayout,
    values: Tensor,
    *,
    validation: ProbabilityValidationCertificate | LogScoreValidationCertificate,
    workspace: LabelMaximaWorkspace | None = None,
) -> tuple[Tensor, Tensor]:
    """Reduce stable max/argmax labels without sums or cancellation assets."""

    length = int(values.shape[0])
    label_count = layout.label_count
    if layout.label_count == 0:
        raise ValueError("symbolic kernel contains no token-labelled edge")
    validation.validate(values)
    (
        membership_group_indices,
        membership_ids,
        _default_group_indices,
        default_group_indices_host,
        default_partition_ids,
    ) = _source_group_views(layout)
    # Membership-only plans have no consumer for ordinary top-k. In
    # particular, do not gather/scan the entire vocabulary for an unused K=1.
    if default_partition_ids:
        ordinary_token_ids = layout.ordinary_token_ids
        ordinary_values = (
            values.index_select(-1, ordinary_token_ids)
            if workspace is None
            else workspace.ordinary_values
        )
        if workspace is not None:
            torch.index_select(
                values,
                -1,
                ordinary_token_ids,
                out=ordinary_values,
            )
        keep = layout.maximum_default_exclusions + 1
        if keep > ordinary_token_ids.numel():
            raise RuntimeError("packed reducer excludes the full ordinary universe")
        if values.is_cuda and workspace is not None:
            # A bounded optimistic shortlist is not a reduced semantic K:
            # unresolved complements are exhaustively reduced on the GPU.
            keep = min(keep, 64)
        top_ordinals = exact_stable_topk_ordinals(ordinary_values, keep)
        if workspace is None:
            top_token_ids = ordinary_token_ids[top_ordinals]
            top_values = ordinary_values.gather(-1, top_ordinals)
        else:
            top_token_ids = workspace.top_token_ids
            top_values = workspace.top_values
            torch.index_select(
                ordinary_token_ids,
                0,
                top_ordinals.reshape(-1),
                out=top_token_ids.reshape(-1),
            )
            torch.gather(ordinary_values, -1, top_ordinals, out=top_values)
    membership_maxima, membership_argmax = reduce_packed_membership_maxima(
        layout,
        values,
        output_maxima=(None if workspace is None else workspace.membership_maxima),
        output_argmax=(None if workspace is None else workspace.membership_argmax),
    )

    source_maxima = (
        values.new_empty((length, label_count))
        if workspace is None
        else workspace.source_maxima
    )
    source_argmax = (
        torch.empty((length, label_count), dtype=torch.long, device=values.device)
        if workspace is None
        else workspace.source_argmax
    )
    if membership_group_indices.numel():
        selected_maxima = (
            membership_maxima.index_select(1, membership_ids)
            if workspace is None
            else workspace.membership_source_maxima
        )
        selected_argmax = (
            membership_argmax.index_select(1, membership_ids)
            if workspace is None
            else workspace.membership_source_argmax
        )
        if workspace is not None:
            torch.index_select(
                membership_maxima,
                1,
                membership_ids,
                out=selected_maxima,
            )
            torch.index_select(
                membership_argmax,
                1,
                membership_ids,
                out=selected_argmax,
            )
        source_maxima.index_copy_(
            1,
            membership_group_indices,
            selected_maxima,
        )
        source_argmax.index_copy_(
            1,
            membership_group_indices,
            selected_argmax,
        )

    if values.device.type == "cuda" and default_partition_ids:
        from ...triton import reduction as triton_reduction

        unresolved = triton_reduction.reduce_default_group_maxima(
            layout,
            top_values,
            top_token_ids,
            source_maxima,
            source_argmax,
            exhaustive=workspace is not None,
            values=(values if workspace is not None else None),
            unresolved_output=(None if workspace is None else workspace.unresolved),
        )
        # Public/legacy callers retain the full exclusion-count+1 shortlist
        # and the existing rare unresolved-row host fallback. Only an admitted
        # request workspace opts into the bounded-K device exhaustive path.
        if workspace is None and bool(unresolved.any().item()):
            flags = unresolved.detach().cpu().tolist()
            for default_offset, partition_id in enumerate(default_partition_ids):
                rows = tuple(
                    row for row, entry in enumerate(flags) if entry[default_offset]
                )
                if not rows:
                    continue
                excluded = layout.reducer_excluded_token_ids[partition_id]
                if excluded is None:
                    raise RuntimeError(
                        "unexcluded default exhausted its top candidates"
                    )
                row_ids = torch.tensor(rows, dtype=torch.long, device=values.device)
                row_tokens = top_token_ids.index_select(0, row_ids)
                positions = torch.searchsorted(excluded, row_tokens)
                available = ~(
                    (positions < excluded.numel())
                    & (
                        excluded[positions.clamp(max=excluded.numel() - 1)]
                        == row_tokens
                    )
                )
                first = available.to(dtype=torch.int8).argmax(dim=-1, keepdim=True)
                group = default_group_indices_host[default_offset]
                source_maxima[row_ids, group] = (
                    top_values.index_select(0, row_ids).gather(-1, first).squeeze(-1)
                )
                source_argmax[row_ids, group] = (
                    row_tokens.gather(-1, first).squeeze(-1).long()
                )
    else:
        for default_offset, partition_id in enumerate(default_partition_ids):
            group = default_group_indices_host[default_offset]
            excluded = layout.reducer_excluded_token_ids[partition_id]
            if excluded is None:
                first = torch.zeros(length, dtype=torch.long, device=values.device)
            else:
                positions = torch.searchsorted(excluded, top_token_ids)
                in_range = positions < excluded.numel()
                clamped = positions.clamp(max=excluded.numel() - 1)
                available = ~(in_range & (excluded[clamped] == top_token_ids))
                first = available.to(dtype=torch.int8).argmax(dim=-1)
            source_maxima[:, group] = top_values.gather(
                -1, first.unsqueeze(-1)
            ).squeeze(-1)
            source_argmax[:, group] = top_token_ids.gather(
                -1, first.unsqueeze(-1)
            ).squeeze(-1)

    source_index = layout.label_source_index
    if workspace is None:
        return (
            source_maxima.index_select(-1, source_index),
            source_argmax.index_select(-1, source_index),
        )
    torch.index_select(source_maxima, -1, source_index, out=workspace.label_maxima)
    torch.index_select(source_argmax, -1, source_index, out=workspace.label_argmax)
    return workspace.label_maxima, workspace.label_argmax


def reduce_labels(
    layout: PackedReductionDeviceLayout,
    probabilities: Tensor,
    *,
    validation: ProbabilityValidationCertificate,
    deferred_exception_status: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Reduce every position and canonical partition in one exact batch."""

    length = probabilities.shape[0]
    label_count = layout.label_count
    if label_count == 0:
        raise ValueError("symbolic kernel contains no token-labelled edge")
    validation.validate(probabilities)
    ordinary_token_ids = layout.ordinary_token_ids
    if ordinary_token_ids.ndim != 1 or ordinary_token_ids.dtype not in {
        torch.int32,
        torch.int64,
    }:
        raise RuntimeError("packed ordinary-token index is invalid")
    membership_sums, membership_maxima, membership_argmax = reduce_packed_memberships(
        layout, probabilities
    )

    source_sums = probabilities.new_empty((length, label_count))
    source_maxima = probabilities.new_empty((length, label_count))
    source_argmax = torch.empty(
        (length, label_count),
        dtype=torch.long,
        device=probabilities.device,
    )
    (
        membership_group_indices,
        membership_ids,
        _default_group_indices,
        default_group_indices_host,
        default_partition_ids,
    ) = _source_group_views(layout)
    if membership_group_indices.numel():
        source_sums.index_copy_(
            1,
            membership_group_indices,
            membership_sums.index_select(1, membership_ids),
        )
        source_maxima.index_copy_(
            1,
            membership_group_indices,
            membership_maxima.index_select(1, membership_ids),
        )
        source_argmax.index_copy_(
            1,
            membership_group_indices,
            membership_argmax.index_select(1, membership_ids),
        )

    # Full alpha/beta keeps the same sums/cancellation arithmetic. Only
    # membership-only plans skip ordinary statistics with no consumer.
    keep = 0
    if default_partition_ids:
        ordinary_probabilities = probabilities.index_select(-1, ordinary_token_ids)
        ordinary_total_high_precision = ordinary_probabilities.to(
            dtype=torch.float64
        ).sum(dim=-1)
        keep = layout.maximum_default_exclusions + 1
        if keep > ordinary_token_ids.numel():
            raise RuntimeError("packed reducer excludes the full ordinary universe")
        top_ordinals = exact_stable_topk_ordinals(ordinary_probabilities, keep)
        top_token_ids = ordinary_token_ids[top_ordinals]
        top_probabilities = ordinary_probabilities.gather(-1, top_ordinals)

    cancellation_flags: list[tuple[int, Tensor]] = []
    use_triton_defaults = (
        probabilities.device.type == "cuda"
        and keep <= 65536
        and bool(default_partition_ids)
    )
    if use_triton_defaults:
        from ...triton import reduction as triton_reduction

        risks, unresolved = triton_reduction.reduce_default_groups(
            layout,
            probabilities,
            ordinary_total_high_precision,
            top_probabilities,
            top_token_ids,
            source_sums,
            source_maxima,
            source_argmax,
        )
        # Cancellation and a top-64 miss are exceptional.  The common path
        # pays one scalar certificate check instead of one implicit D2H sync
        # per partition.
        exceptions = torch.stack((risks, unresolved))
        if deferred_exception_status is not None:
            if (
                deferred_exception_status.shape
                or deferred_exception_status.dtype != torch.int32
                or deferred_exception_status.device != probabilities.device
            ):
                raise ValueError(
                    "deferred reduction status must be a device int32 scalar"
                )
            deferred_exception_status.copy_(exceptions.any().to(dtype=torch.int32))
        elif bool(exceptions.any().item()):
            resolved_risks, resolved_unresolved = (
                exceptions.detach().to(device="cpu").tolist()
            )
            cancellation_flags.extend(
                (
                    default_offset,
                    torch.tensor(
                        tuple(row[default_offset] for row in resolved_risks),
                        dtype=torch.bool,
                        device=probabilities.device,
                    ),
                )
                for default_offset in range(len(default_partition_ids))
                if any(row[default_offset] for row in resolved_risks)
            )
            for default_offset, partition_id in enumerate(default_partition_ids):
                rows = tuple(
                    row
                    for row, flags in enumerate(resolved_unresolved)
                    if flags[default_offset]
                )
                if not rows:
                    continue
                excluded_ids = layout.reducer_excluded_token_ids[partition_id]
                if excluded_ids is None:
                    raise RuntimeError(
                        "unexcluded default group exhausted its top candidates"
                    )
                row_ids = torch.tensor(
                    rows,
                    dtype=torch.long,
                    device=probabilities.device,
                )
                row_tokens = top_token_ids.index_select(0, row_ids)
                positions = torch.searchsorted(excluded_ids, row_tokens)
                in_range = positions < excluded_ids.numel()
                clamped = positions.clamp(max=excluded_ids.numel() - 1)
                available = ~(in_range & (excluded_ids[clamped] == row_tokens))
                first_available = available.to(dtype=torch.int8).argmax(dim=-1)
                source_group = default_group_indices_host[default_offset]
                source_maxima[row_ids, source_group] = top_probabilities[
                    row_ids, first_available
                ]
                source_argmax[row_ids, source_group] = row_tokens[
                    torch.arange(
                        len(rows),
                        dtype=torch.long,
                        device=probabilities.device,
                    ),
                    first_available,
                ].to(dtype=source_argmax.dtype)
    else:
        for default_offset, partition_id in enumerate(default_partition_ids):
            # Keep solve-time Python indexing on the immutable host view.
            source_group_index = default_group_indices_host[default_offset]
            excluded_ids = layout.reducer_excluded_token_ids[partition_id]
            if excluded_ids is None:
                default_sum = ordinary_total_high_precision
                default_max = top_probabilities[:, 0]
                default_argmax = top_token_ids[:, 0]
                cancellation_risk: Tensor | None = None
            else:
                excluded_sum = (
                    probabilities.index_select(
                        -1,
                        excluded_ids,
                    )
                    .to(dtype=torch.float64)
                    .sum(dim=-1)
                )
                default_sum = ordinary_total_high_precision - excluded_sum
                positions = torch.searchsorted(excluded_ids, top_token_ids)
                in_range = positions < excluded_ids.numel()
                clamped = positions.clamp(max=excluded_ids.numel() - 1)
                available = ~(in_range & (excluded_ids[clamped] == top_token_ids))
                first_available = available.to(dtype=torch.int8).argmax(dim=-1)
                default_max = top_probabilities.gather(
                    -1,
                    first_available.unsqueeze(-1),
                ).squeeze(-1)
                default_argmax = top_token_ids.gather(
                    -1,
                    first_available.unsqueeze(-1),
                ).squeeze(-1)
                eps = torch.finfo(torch.float64).eps
                error_bound = (
                    ordinary_total_high_precision.abs()
                    * eps
                    * (
                        ordinary_token_ids.numel()
                        + int(layout.reducer_override_token_counts[partition_id])
                        + 4
                    )
                )
                cancellation_risk = default_sum <= error_bound
            source_sums[:, source_group_index] = default_sum.to(
                dtype=probabilities.dtype
            )
            source_maxima[:, source_group_index] = default_max
            source_argmax[:, source_group_index] = default_argmax
            if cancellation_risk is not None:
                cancellation_flags.append((default_offset, cancellation_risk))

    # Generic large-exclusion reduction must not copy flags to the CPU
    # inside CUDA Graph capture. Preserve the normal eager fallback when no
    # deferred status was supplied; otherwise report the same device flag.
    if cancellation_flags and deferred_exception_status is not None:
        if (
            deferred_exception_status.shape
            or deferred_exception_status.dtype != torch.int32
            or deferred_exception_status.device != probabilities.device
        ):
            raise ValueError("deferred reduction status must be a device int32 scalar")
        deferred_exception_status.bitwise_or_(
            torch.stack([flag for _, flag in cancellation_flags])
            .any()
            .to(dtype=torch.int32)
        )
        cancellation_flags = []
    fallback_rows_by_group: dict[int, tuple[int, ...]] = {}
    if cancellation_flags:
        resolved = (
            torch.stack([flag for _index, flag in cancellation_flags])
            .detach()
            .to(device="cpu")
            .tolist()
        )
        fallback_rows_by_group = {
            default_offset: tuple(
                row for row, risk in enumerate(row_flags) if bool(risk)
            )
            for (default_offset, _flag), row_flags in zip(
                cancellation_flags,
                resolved,
                strict=True,
            )
            if any(bool(risk) for risk in row_flags)
        }

    if fallback_rows_by_group:
        fallback_plan = layout.cancellation_fallback_plan
        fallback_tensors = layout.cancellation_fallback_tensors
        assert fallback_plan is not None
        assert fallback_tensors is not None
        risk_groups_by_position: list[list[int]] = [[] for _ in range(length)]
        for default_offset, rows in fallback_rows_by_group.items():
            for position in rows:
                risk_groups_by_position[position].append(default_offset)

        for position, risk_defaults in enumerate(risk_groups_by_position):
            if not risk_defaults:
                continue
            risk_partition_ids = tuple(
                default_partition_ids[default_offset]
                for default_offset in risk_defaults
            )
            assert len(set(risk_partition_ids)) == len(risk_partition_ids)
            direct_values, _chunks, _unique_rows = direct_default_sums_from_ordinary(
                fallback_plan,
                fallback_tensors,
                ordinary_probabilities[position],
                risk_partition_ids,
            )
            for result_index, default_offset in enumerate(risk_defaults):
                source_group_index = default_group_indices_host[default_offset]
                source_sums[position, source_group_index] = direct_values[
                    result_index
                ].to(dtype=source_sums.dtype)

    source_index = layout.label_source_index
    return (
        source_sums.index_select(-1, source_index),
        source_maxima.index_select(-1, source_index),
        source_argmax.index_select(-1, source_index),
    )


def reduce_label_sums(
    layout: PackedReductionDeviceLayout,
    probabilities: Tensor,
    *,
    validation: ProbabilityValidationCertificate,
    deferred_exception_status: Tensor | None = None,
) -> Tensor:
    """Reduce exact label mass without top-k, maxima, or argmax tensors."""

    length = int(probabilities.shape[0])
    label_count = layout.label_count
    if layout.label_count == 0:
        raise ValueError("symbolic kernel contains no token-labelled edge")
    validation.validate(probabilities)
    ordinary_token_ids = layout.ordinary_token_ids
    if ordinary_token_ids.ndim != 1 or ordinary_token_ids.dtype not in {
        torch.int32,
        torch.int64,
    }:
        raise RuntimeError("packed ordinary-token index is invalid")
    membership_sums = reduce_packed_membership_sums(layout, probabilities)
    source_sums = probabilities.new_empty((length, label_count))
    (
        membership_group_indices,
        membership_ids,
        _default_group_indices,
        default_group_indices_host,
        default_partition_ids,
    ) = _source_group_views(layout)
    if default_partition_ids:
        ordinary_probabilities = probabilities.index_select(-1, ordinary_token_ids)
        ordinary_total = ordinary_probabilities.to(dtype=torch.float64).sum(dim=-1)
    if membership_group_indices.numel():
        source_sums.index_copy_(
            1,
            membership_group_indices,
            membership_sums.index_select(1, membership_ids),
        )

    cancellation_flags: list[tuple[int, Tensor]] = []
    if probabilities.device.type == "cuda" and default_partition_ids:
        from ...triton import reduction as triton_reduction

        risks = triton_reduction.reduce_default_group_sums(
            layout,
            probabilities,
            ordinary_total,
            source_sums,
        )
        if deferred_exception_status is not None:
            if (
                deferred_exception_status.shape
                or deferred_exception_status.dtype != torch.int32
                or deferred_exception_status.device != probabilities.device
            ):
                raise ValueError(
                    "deferred reduction status must be a device int32 scalar"
                )
            deferred_exception_status.copy_(risks.any().to(dtype=torch.int32))
        elif bool(risks.any().item()):
            risks_host = risks.detach().to(device="cpu").tolist()
            cancellation_flags.extend(
                (
                    default_offset,
                    torch.tensor(
                        tuple(row[default_offset] for row in risks_host),
                        dtype=torch.bool,
                        device=probabilities.device,
                    ),
                )
                for default_offset in range(len(default_partition_ids))
                if any(row[default_offset] for row in risks_host)
            )
    else:
        for default_offset, partition_id in enumerate(default_partition_ids):
            source_group = default_group_indices_host[default_offset]
            excluded_ids = layout.reducer_excluded_token_ids[partition_id]
            if excluded_ids is None:
                default_sum = ordinary_total
                cancellation_risk: Tensor | None = None
            else:
                excluded_sum = (
                    probabilities.index_select(-1, excluded_ids)
                    .to(dtype=torch.float64)
                    .sum(dim=-1)
                )
                default_sum = ordinary_total - excluded_sum
                eps = torch.finfo(torch.float64).eps
                error_bound = (
                    ordinary_total.abs()
                    * eps
                    * (
                        ordinary_token_ids.numel()
                        + int(layout.reducer_override_token_counts[partition_id])
                        + 4
                    )
                )
                cancellation_risk = default_sum <= error_bound
            source_sums[:, source_group] = default_sum.to(dtype=probabilities.dtype)
            if cancellation_risk is not None:
                cancellation_flags.append((default_offset, cancellation_risk))

    # Generic large-exclusion reduction must not copy flags to the CPU
    # inside CUDA Graph capture. Preserve the normal eager fallback when no
    # deferred status was supplied; otherwise report the same device flag.
    if cancellation_flags and deferred_exception_status is not None:
        if (
            deferred_exception_status.shape
            or deferred_exception_status.dtype != torch.int32
            or deferred_exception_status.device != probabilities.device
        ):
            raise ValueError("deferred reduction status must be a device int32 scalar")
        deferred_exception_status.bitwise_or_(
            torch.stack([flag for _, flag in cancellation_flags])
            .any()
            .to(dtype=torch.int32)
        )
        cancellation_flags = []
    fallback_rows_by_group: dict[int, tuple[int, ...]] = {}
    if cancellation_flags:
        resolved = (
            torch.stack([flag for _index, flag in cancellation_flags])
            .detach()
            .to(device="cpu")
            .tolist()
        )
        fallback_rows_by_group = {
            default_offset: tuple(
                row for row, risk in enumerate(row_flags) if bool(risk)
            )
            for (default_offset, _flag), row_flags in zip(
                cancellation_flags,
                resolved,
                strict=True,
            )
            if any(bool(risk) for risk in row_flags)
        }
    if fallback_rows_by_group:
        fallback_plan = layout.cancellation_fallback_plan
        fallback_tensors = layout.cancellation_fallback_tensors
        assert fallback_plan is not None
        assert fallback_tensors is not None
        risk_groups_by_position: list[list[int]] = [[] for _ in range(length)]
        for default_offset, rows in fallback_rows_by_group.items():
            for position in rows:
                risk_groups_by_position[position].append(default_offset)
        for position, risk_defaults in enumerate(risk_groups_by_position):
            if not risk_defaults:
                continue
            risk_partition_ids = tuple(
                default_partition_ids[default_offset]
                for default_offset in risk_defaults
            )
            direct_values, _chunks, _unique_rows = direct_default_sums_from_ordinary(
                fallback_plan,
                fallback_tensors,
                ordinary_probabilities[position],
                risk_partition_ids,
            )
            for result_index, default_offset in enumerate(risk_defaults):
                source_group = default_group_indices_host[default_offset]
                source_sums[position, source_group] = direct_values[result_index].to(
                    dtype=source_sums.dtype
                )
    return source_sums.index_select(-1, layout.label_source_index)


__all__ = [
    "reduce_label_maxima",
    "reduce_label_sums",
    "reduce_labels",
    "reduce_packed_membership_sums",
]
