"""Batched CUDA helpers for exact packed token-partition reduction."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor


def _lower_bound_search_steps(maximum_exclusions: int) -> int:
    """Cover all ``n + 1`` insertion points of a sorted exclusion row."""

    return max(1, int(maximum_exclusions).bit_length())


@triton.jit
def _membership_reduce_kernel(
    probabilities,
    token_ids,
    offsets,
    selected_memberships,
    output_sums,
    output_maxima,
    output_argmax,
    vocabulary_size,
    membership_count,
    selected_count,
    BLOCK_SIZE: tl.constexpr,
):
    position = tl.program_id(0)
    selected = tl.program_id(1)
    membership = tl.load(selected_memberships + selected)
    start = tl.load(offsets + membership)
    stop = tl.load(offsets + membership + 1)
    ordinal = tl.arange(0, BLOCK_SIZE)
    active = ordinal < stop - start
    token = tl.load(token_ids + start + ordinal, mask=active, other=0)
    value = tl.load(
        probabilities + position * vocabulary_size + token,
        mask=active,
        other=-float("inf"),
    )
    total = tl.sum(tl.where(active, value, 0.0), axis=0)
    maximum = tl.max(value, axis=0)
    # Membership ids are intentionally stored as int32 whenever the vocabulary
    # fits.  Promote only the tiny reduction value used for the stable argmax;
    # keeping the backing array compact is the material cache-size win.
    winner_token = token.to(tl.int64)
    winner = tl.min(
        tl.where(
            active & (value == maximum),
            winner_token,
            9223372036854775807,
        ),
        axis=0,
    )
    output = position * membership_count + membership
    tl.store(output_sums + output, total)
    tl.store(output_maxima + output, maximum)
    tl.store(output_argmax + output, winner)


@triton.jit
def _membership_sum_kernel(
    probabilities,
    token_ids,
    offsets,
    selected_memberships,
    output_sums,
    vocabulary_size,
    membership_count,
    selected_count,
    BLOCK_SIZE: tl.constexpr,
):
    position = tl.program_id(0)
    selected = tl.program_id(1)
    membership = tl.load(selected_memberships + selected)
    start = tl.load(offsets + membership)
    stop = tl.load(offsets + membership + 1)
    ordinal = tl.arange(0, BLOCK_SIZE)
    active = ordinal < stop - start
    token = tl.load(token_ids + start + ordinal, mask=active, other=0)
    value = tl.load(
        probabilities + position * vocabulary_size + token,
        mask=active,
        other=0.0,
    )
    output = position * membership_count + membership
    tl.store(output_sums + output, tl.sum(value, axis=0))


@triton.jit
def _membership_max_kernel(
    values,
    token_ids,
    offsets,
    selected_memberships,
    output_maxima,
    output_argmax,
    vocabulary_size,
    membership_count,
    selected_count,
    BLOCK_SIZE: tl.constexpr,
):
    """Reduce max-plus membership evidence without probability sums."""

    position = tl.program_id(0)
    selected = tl.program_id(1)
    membership = tl.load(selected_memberships + selected)
    start = tl.load(offsets + membership)
    stop = tl.load(offsets + membership + 1)
    ordinal = tl.arange(0, BLOCK_SIZE)
    active = ordinal < stop - start
    token = tl.load(token_ids + start + ordinal, mask=active, other=0)
    value = tl.load(
        values + position * vocabulary_size + token,
        mask=active,
        other=-float("inf"),
    )
    maximum = tl.max(value, axis=0)
    winner_token = token.to(tl.int64)
    winner = tl.min(
        tl.where(
            active & (value == maximum),
            winner_token,
            9223372036854775807,
        ),
        axis=0,
    )
    output = position * membership_count + membership
    tl.store(output_maxima + output, maximum)
    tl.store(output_argmax + output, winner)


@triton.jit
def _default_sum_kernel(
    ordinary_total,
    marginal_sums,
    marginal_term_ids,
    marginal_term_offsets,
    default_group_indices,
    error_multipliers,
    source_sums,
    cancellation_risks,
    marginal_count,
    label_count,
    default_count,
    EPS: tl.constexpr,
    BLOCK_TERMS: tl.constexpr,
):
    position = tl.program_id(0)
    default = tl.program_id(1)
    start = tl.load(marginal_term_offsets + default)
    stop = tl.load(marginal_term_offsets + default + 1)
    ordinal = tl.arange(0, BLOCK_TERMS)
    active = ordinal < stop - start
    membership = tl.load(
        marginal_term_ids + start + ordinal,
        mask=active,
        other=0,
    )
    excluded = tl.sum(
        tl.load(
            marginal_sums + position * marginal_count + membership,
            mask=active,
            other=0.0,
        ),
        axis=0,
    )
    total = tl.load(ordinary_total + position)
    result = total - excluded
    group = tl.load(default_group_indices + default)
    tl.store(source_sums + position * label_count + group, result)
    multiplier = tl.load(error_multipliers + default)
    risk = (multiplier > 0.0) & (result <= tl.abs(total) * EPS * multiplier)
    tl.store(cancellation_risks + position * default_count + default, risk)


@triton.jit
def _default_exclusion_sum_kernel(
    ordinary_total,
    exclusion_sums,
    exclusion_membership_ids,
    default_group_indices,
    error_multipliers,
    source_sums,
    cancellation_risks,
    exclusion_count,
    label_count,
    default_count,
    EPS: tl.constexpr,
):
    """Reduce complement sums from one canonical exclusion union per group."""

    position = tl.program_id(0)
    default = tl.program_id(1)
    membership = tl.load(exclusion_membership_ids + default)
    has_exclusions = membership >= 0
    safe_membership = tl.maximum(membership, 0)
    excluded = tl.load(
        exclusion_sums + position * exclusion_count + safe_membership,
        mask=has_exclusions,
        other=0.0,
    )
    total = tl.load(ordinary_total + position)
    result = total - excluded
    group = tl.load(default_group_indices + default)
    tl.store(source_sums + position * label_count + group, result)
    multiplier = tl.load(error_multipliers + default)
    risk = (multiplier > 0.0) & (result <= tl.abs(total) * EPS * multiplier)
    tl.store(cancellation_risks + position * default_count + default, risk)


@triton.jit
def _default_argmax_kernel(
    top_probabilities,
    top_token_ids,
    default_group_indices,
    default_exclusion_membership_ids,
    exclusion_token_ids,
    exclusion_offsets,
    source_maxima,
    source_argmax,
    unresolved,
    label_count,
    default_count,
    keep,
    scan_count,
    BLOCK_SCAN: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    position = tl.program_id(0)
    default = tl.program_id(1)
    membership = tl.load(default_exclusion_membership_ids + default)
    has_exclusions = membership >= 0
    safe_membership = tl.maximum(membership, 0)
    start = tl.load(exclusion_offsets + safe_membership, mask=has_exclusions, other=0)
    stop = tl.load(exclusion_offsets + safe_membership + 1, mask=has_exclusions, other=0)
    scan_start = 0
    first = scan_count
    # Deferred weighted consumption must finish the exact complement search
    # on device, including a valid token beyond the ordinary 64-candidate
    # optimistic window. The same stable top-k order is retained.
    while (scan_start < scan_count) & (first == scan_count):
        ordinal = scan_start + tl.arange(0, BLOCK_SCAN)
        active = ordinal < scan_count
        token = tl.load(top_token_ids + position * keep + ordinal, mask=active, other=0)
        low = tl.zeros((BLOCK_SCAN,), dtype=tl.int64)
        high = tl.full((BLOCK_SCAN,), stop - start, dtype=tl.int64)
        for _ in range(SEARCH_STEPS):
            middle = (low + high) // 2
            searching = active & has_exclusions & (low < high)
            probe = tl.load(exclusion_token_ids + start + middle, mask=searching, other=0)
            # Converged lanes must stay frozen even for int32 token storage.
            move_right = searching & (probe < token)
            move_left = searching & ~move_right
            low = tl.where(move_right, middle + 1, low)
            high = tl.where(move_left, middle, high)
        excluded = has_exclusions & (low < stop - start) & (
            tl.load(exclusion_token_ids + start + low,
                    mask=active & has_exclusions & (low < stop - start), other=-1) == token
        )
        first = tl.min(tl.where(active & ~excluded, ordinal, scan_count), axis=0)
        scan_start += BLOCK_SCAN
    resolved = first < scan_count
    safe_first = tl.where(resolved, first, 0)
    group = tl.load(default_group_indices + default)
    output = position * label_count + group
    tl.store(
        source_maxima + output,
        tl.where(resolved, tl.load(top_probabilities + position * keep + safe_first), -float("inf")),
    )
    tl.store(
        source_argmax + output,
        tl.where(resolved, tl.load(top_token_ids + position * keep + safe_first), -1),
    )
    tl.store(unresolved + position * default_count + default, ~resolved)


@triton.jit
def _default_exact_complement_kernel(
    values, ordinary_ids, default_groups, exclusion_memberships,
    exclusion_ids, exclusion_offsets, unresolved, maxima, argmax,
    row_stride, token_stride, ordinary_count, default_count, label_count,
    BLOCK: tl.constexpr, SEARCH_STEPS: tl.constexpr,
):
    position, default = tl.program_id(0), tl.program_id(1)
    # Only unresolved row/group pairs pay for the exact complement. Resolved
    # shortlist answers are neither rewritten nor compared on the host.
    if tl.load(unresolved + position * default_count + default):
        membership = tl.load(exclusion_memberships + default)
        excluded = membership >= 0
        safe_membership = tl.maximum(membership, 0)
        start = tl.load(exclusion_offsets + safe_membership, mask=excluded, other=0)
        stop = tl.load(exclusion_offsets + safe_membership + 1, mask=excluded, other=0)
        ACC: tl.constexpr = tl.float64 if values.dtype.element_ty == tl.float64 else tl.float32
        best = tl.full((), -float("inf"), ACC)
        winner = tl.full((), 9223372036854775807, tl.int64)
        for base in range(0, ordinary_count, BLOCK):
            index = base + tl.arange(0, BLOCK)
            active = index < ordinary_count
            token = tl.load(ordinary_ids + index, mask=active, other=0)
            low = tl.zeros((BLOCK,), tl.int64)
            high = tl.full((BLOCK,), stop - start, tl.int64)
            for _ in range(SEARCH_STEPS):
                middle = (low + high) // 2
                searching = active & excluded & (low < high)
                probe = tl.load(exclusion_ids + start + middle, mask=searching, other=0)
                right = searching & (probe < token)
                low = tl.where(right, middle + 1, low)
                high = tl.where(searching & ~right, middle, high)
            present = excluded & (low < stop - start) & (
                tl.load(exclusion_ids + start + low,
                        mask=active & excluded & (low < stop - start), other=-1) == token)
            valid = active & ~present
            score = tl.load(values + position * row_stride + token * token_stride,
                            mask=valid, other=-float("inf")).to(ACC)
            maximum = tl.max(score, 0)
            candidate = tl.min(tl.where(valid & (score == maximum), token.to(tl.int64),
                                        9223372036854775807), 0)
            take = (maximum > best) | ((maximum == best) & (candidate < winner))
            best = tl.where(take, maximum, best)
            winner = tl.where(take, candidate, winner)
        group = tl.load(default_groups + default)
        tl.store(maxima + position * label_count + group, best)
        tl.store(argmax + position * label_count + group,
                 tl.where(winner < 9223372036854775807, winner, -1))
        tl.store(unresolved + position * default_count + default, winner == 9223372036854775807)


def reduce_memberships(
    collection: Any,
    probabilities: Tensor,
    bucket_ids: Tensor,
    buckets: tuple[tuple[int, int, int], ...],
) -> tuple[Tensor, Tensor, Tensor]:
    """Reduce ragged memberships with one fused sum/max/tie pass."""

    length = int(probabilities.shape[0])
    membership_count = int(collection.lengths.numel())
    sums = probabilities.new_empty((length, membership_count))
    maxima = probabilities.new_empty((length, membership_count))
    argmax = torch.empty(
        (length, membership_count),
        dtype=torch.long,
        device=probabilities.device,
    )
    for block, start, stop in buckets:
        selected = bucket_ids[start:stop]
        count = stop - start
        _membership_reduce_kernel[(length, count)](
            probabilities,
            collection.token_ids,
            collection.offsets,
            selected,
            sums,
            maxima,
            argmax,
            int(probabilities.shape[1]),
            membership_count,
            count,
            BLOCK_SIZE=block,
            num_warps=min(8, max(1, block // 256)),
        )
    return sums, maxima, argmax


def reduce_membership_maxima(
    collection: Any,
    values: Tensor,
    bucket_ids: Tensor,
    buckets: tuple[tuple[int, int, int], ...],
    *,
    output_maxima: Tensor | None = None,
    output_argmax: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Reduce ragged memberships using only max and stable argmax."""

    length = int(values.shape[0])
    membership_count = int(collection.lengths.numel())
    shape = (length, membership_count)
    maxima = values.new_empty(shape) if output_maxima is None else output_maxima
    argmax = (
        torch.empty(shape, dtype=torch.long, device=values.device)
        if output_argmax is None
        else output_argmax
    )
    if (
        maxima.shape != shape
        or maxima.dtype != values.dtype
        or maxima.device != values.device
        or not maxima.is_contiguous()
        or argmax.shape != shape
        or argmax.dtype != torch.long
        or argmax.device != values.device
        or not argmax.is_contiguous()
    ):
        raise ValueError("membership-max output workspace is incompatible")
    for block, start, stop in buckets:
        selected = bucket_ids[start:stop]
        count = stop - start
        _membership_max_kernel[(length, count)](
            values,
            collection.token_ids,
            collection.offsets,
            selected,
            maxima,
            argmax,
            int(values.shape[1]),
            membership_count,
            count,
            BLOCK_SIZE=block,
            num_warps=min(8, max(1, block // 256)),
        )
    return maxima, argmax


def reduce_membership_sums(
    collection: Any,
    probabilities: Tensor,
    bucket_ids: Tensor,
    buckets: tuple[tuple[int, int, int], ...],
) -> Tensor:
    length = int(probabilities.shape[0])
    membership_count = int(collection.lengths.numel())
    sums = probabilities.new_empty((length, membership_count))
    for block, start, stop in buckets:
        selected = bucket_ids[start:stop]
        count = stop - start
        _membership_sum_kernel[(length, count)](
            probabilities,
            collection.token_ids,
            collection.offsets,
            selected,
            sums,
            int(probabilities.shape[1]),
            membership_count,
            count,
            BLOCK_SIZE=block,
            num_warps=min(8, max(1, block // 256)),
        )
    return sums


def reduce_default_group_sums(
    layout: Any,
    probabilities: Tensor,
    ordinary_total: Tensor,
    source_sums: Tensor,
) -> Tensor:
    """Populate complement-group sums without any max/argmax work."""

    group_indices = layout.source_default_group_indices
    error_multipliers = layout.source_default_error_multipliers
    exclusion_membership_ids = layout.source_default_exclusion_membership_ids
    if layout.marginal_memberships is None:
        exclusion_bucket_ids = layout.exclusion_membership_bucket_ids
        exclusion_buckets = layout.exclusion_membership_buckets
        if any(
            item is None
            for item in (
                group_indices,
                error_multipliers,
                exclusion_membership_ids,
                exclusion_bucket_ids,
            )
        ):
            raise RuntimeError("packed semiring default sum geometry is incomplete")
        exclusion_sums = reduce_membership_sums(
            layout.exclusion_memberships,
            probabilities,
            exclusion_bucket_ids,
            exclusion_buckets,
        )
        default_count = int(group_indices.numel())
        risks = torch.empty(
            (probabilities.shape[0], default_count),
            dtype=torch.bool,
            device=probabilities.device,
        )
        _default_exclusion_sum_kernel[
            (int(probabilities.shape[0]), default_count)
        ](
            ordinary_total,
            exclusion_sums,
            exclusion_membership_ids,
            group_indices,
            error_multipliers,
            source_sums,
            risks,
            int(exclusion_sums.shape[1]),
            int(source_sums.shape[1]),
            default_count,
            EPS=torch.finfo(torch.float64).eps,
            num_warps=1,
        )
        return risks
    marginal_term_ids = layout.source_default_marginal_term_ids
    marginal_term_offsets = layout.source_default_marginal_term_offsets
    marginal_bucket_ids = layout.marginal_membership_bucket_ids
    if any(
        item is None
        for item in (
            group_indices,
            error_multipliers,
            marginal_term_ids,
            marginal_term_offsets,
            marginal_bucket_ids,
        )
    ):
        raise RuntimeError("packed default sum geometry is incomplete")
    default_count = int(group_indices.numel())
    marginal_sums = reduce_membership_sums(
        layout.marginal_memberships,
        probabilities,
        marginal_bucket_ids,
        layout.marginal_membership_buckets,
    )
    risks = torch.empty(
        (probabilities.shape[0], default_count),
        dtype=torch.bool,
        device=probabilities.device,
    )
    term_block = max(
        1,
        triton.next_power_of_2(layout.source_default_maximum_marginal_terms),
    )
    _default_sum_kernel[(int(probabilities.shape[0]), default_count)](
        ordinary_total,
        marginal_sums,
        marginal_term_ids,
        marginal_term_offsets,
        group_indices,
        error_multipliers,
        source_sums,
        risks,
        int(marginal_sums.shape[1]),
        int(source_sums.shape[1]),
        default_count,
        EPS=torch.finfo(torch.float64).eps,
        BLOCK_TERMS=term_block,
        num_warps=min(8, max(1, term_block // 256)),
    )
    return risks


def reduce_default_groups(
    layout: Any,
    probabilities: Tensor,
    ordinary_total: Tensor,
    top_probabilities: Tensor,
    top_token_ids: Tensor,
    source_sums: Tensor,
    source_maxima: Tensor,
    source_argmax: Tensor,
) -> tuple[Tensor, Tensor]:
    """Populate every packed default group without exclusion-union scans."""

    risks = reduce_default_group_sums(
        layout, probabilities, ordinary_total, source_sums,
    )
    unresolved = reduce_default_group_maxima(
        layout, top_probabilities, top_token_ids, source_maxima, source_argmax,
    )
    return risks, unresolved


def reduce_default_group_maxima(
    layout: Any,
    top_values: Tensor,
    top_token_ids: Tensor,
    source_maxima: Tensor,
    source_argmax: Tensor,
    *,
    exhaustive: bool = False,
    values: Tensor | None = None,
    unresolved_output: Tensor | None = None,
) -> Tensor:
    """Populate complement-group maxima without marginal sum geometry."""

    group_indices = layout.source_default_group_indices
    exclusion_membership_ids = layout.source_default_exclusion_membership_ids
    if group_indices is None or exclusion_membership_ids is None:
        raise RuntimeError("packed default max geometry is incomplete")
    default_count = int(group_indices.numel())
    keep = int(top_token_ids.shape[1])
    unresolved_shape = (top_values.shape[0], default_count)
    unresolved = (
        torch.empty(
            unresolved_shape,
            dtype=torch.bool,
            device=top_values.device,
        )
        if unresolved_output is None
        else unresolved_output
    )
    if (
        unresolved.shape != unresolved_shape
        or unresolved.dtype != torch.bool
        or unresolved.device != top_values.device
        or not unresolved.is_contiguous()
    ):
        raise ValueError("default-max unresolved workspace is incompatible")
    scan_count = keep if exhaustive else min(keep, 64)
    scan_block = triton.next_power_of_2(min(scan_count, 64))
    _default_argmax_kernel[(int(top_values.shape[0]), default_count)](
        top_values,
        top_token_ids,
        group_indices,
        exclusion_membership_ids,
        layout.exclusion_memberships.token_ids,
        layout.exclusion_memberships.offsets,
        source_maxima,
        source_argmax,
        unresolved,
        int(source_maxima.shape[1]),
        default_count,
        keep,
        scan_count,
        BLOCK_SCAN=scan_block,
        SEARCH_STEPS=_lower_bound_search_steps(
            layout.maximum_default_exclusions
        ),
        num_warps=1,
    )
    if values is not None:
        _default_exact_complement_kernel[(int(values.shape[0]), default_count)](
            values, layout.ordinary_token_ids, group_indices, exclusion_membership_ids,
            layout.exclusion_memberships.token_ids, layout.exclusion_memberships.offsets,
            unresolved, source_maxima, source_argmax, values.stride(0), values.stride(1),
            int(layout.ordinary_token_ids.numel()), default_count, int(source_maxima.shape[1]),
            BLOCK=256, SEARCH_STEPS=_lower_bound_search_steps(layout.maximum_default_exclusions),
            num_warps=4,
        )
    return unresolved


__all__ = [
    "reduce_default_group_maxima",
    "reduce_default_group_sums",
    "reduce_default_groups",
    "reduce_membership_maxima",
    "reduce_membership_sums",
    "reduce_memberships",
]
