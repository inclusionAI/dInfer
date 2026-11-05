"""Fixed-shape CUDA prefix ranking for stable Viterbi tie breaking."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

_SMALL_SORT_BLOCK_SIZES = (256, 512, 1024, 2048, 4096, 8192)
_INT64_MAX = torch.iinfo(torch.long).max


@triton.jit
def _encode_prefix_keys_kernel(
    source_prefix_rank,
    target_scores,
    target_back_token,
    target_back_cell,
    keys,
    count,
    vocabulary_size,
    BLOCK_SIZE: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = index < count
    cell = tl.load(target_back_cell + index, mask=active, other=-1)
    token = tl.load(target_back_token + index, mask=active, other=-1)
    score = tl.load(
        target_scores + index,
        mask=active,
        other=-float("inf"),
    )
    valid = (
        active
        & (cell >= 0)
        & (token >= 0)
        & (score > -float("inf"))
        & (score < float("inf"))
    )
    predecessor = tl.load(
        source_prefix_rank + cell,
        mask=valid,
        other=9223372036854775807,
    )
    valid &= predecessor < 9223372036854775807
    key = predecessor * vocabulary_size + token
    tl.store(keys + index, tl.where(valid, key, 9223372036854775807), mask=active)


@triton.jit
def _encode_selected_prefix_keys_kernel(
    source_prefix_rank,
    target_scores,
    target_back_token,
    target_back_cell,
    active_cells,
    keys,
    count,
    vocabulary_size,
    BLOCK_SIZE: tl.constexpr,
):
    ordinal = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = ordinal < count
    index = tl.load(active_cells + ordinal, mask=active, other=0)
    cell = tl.load(target_back_cell + index, mask=active, other=-1)
    token = tl.load(target_back_token + index, mask=active, other=-1)
    score = tl.load(target_scores + index, mask=active, other=-float("inf"))
    valid = (
        active
        & (cell >= 0)
        & (token >= 0)
        & (score > -float("inf"))
        & (score < float("inf"))
    )
    predecessor = tl.load(
        source_prefix_rank + cell,
        mask=valid,
        other=9223372036854775807,
    )
    valid &= predecessor < 9223372036854775807
    key = predecessor * vocabulary_size + token
    tl.store(keys + ordinal, tl.where(valid, key, 9223372036854775807), mask=active)


@triton.jit
def _extend_selected_prefix_keys_kernel(
    target_scores,
    target_back_token,
    target_back_prefix_rank,
    count,
    vocabulary_size,
    BLOCK_SIZE: tl.constexpr,
):
    """Extend already selected predecessor ranks without an indirect gather."""

    index = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = index < count
    predecessor = tl.load(
        target_back_prefix_rank + index,
        mask=active,
        other=9223372036854775807,
    )
    token = tl.load(target_back_token + index, mask=active, other=-1)
    score = tl.load(
        target_scores + index,
        mask=active,
        other=-float("inf"),
    )
    valid = (
        active
        & (predecessor < 9223372036854775807)
        & (token >= 0)
        & (score > -float("inf"))
        & (score < float("inf"))
    )
    key = predecessor * vocabulary_size + token
    tl.store(
        target_back_prefix_rank + index,
        tl.where(valid, key, 9223372036854775807),
        mask=active,
    )


@triton.jit
def _gather_extended_prefix_keys_kernel(
    target_scores,
    target_back_token,
    target_back_prefix_rank,
    active_cells,
    keys,
    count,
    vocabulary_size,
    BLOCK_SIZE: tl.constexpr,
):
    ordinal = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = ordinal < count
    index = tl.load(active_cells + ordinal, mask=active, other=0)
    predecessor = tl.load(
        target_back_prefix_rank + index,
        mask=active,
        other=9223372036854775807,
    )
    token = tl.load(target_back_token + index, mask=active, other=-1)
    score = tl.load(target_scores + index, mask=active, other=-float("inf"))
    valid = (
        active
        & (predecessor < 9223372036854775807)
        & (token >= 0)
        & (score > -float("inf"))
        & (score < float("inf"))
    )
    key = predecessor * vocabulary_size + token
    tl.store(keys + ordinal, tl.where(valid, key, 9223372036854775807), mask=active)


@triton.jit
def _mark_distinct_keys_kernel(
    sorted_keys,
    distinct,
    count,
    BLOCK_SIZE: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = index < count
    key = tl.load(
        sorted_keys + index,
        mask=active,
        other=9223372036854775807,
    )
    previous = tl.load(
        sorted_keys + index - 1,
        mask=active & (index > 0),
        other=-1,
    )
    valid = key < 9223372036854775807
    tl.store(
        distinct + index,
        (valid & ((index == 0) | (key != previous))).to(tl.int64),
        mask=active,
    )


@triton.jit
def _scatter_dense_ranks_kernel(
    sorted_keys,
    sorted_indices,
    inclusive_ranks,
    target_rank,
    count,
    BLOCK_SIZE: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = index < count
    key = tl.load(
        sorted_keys + index,
        mask=active,
        other=9223372036854775807,
    )
    target = tl.load(sorted_indices + index, mask=active, other=0)
    rank = tl.load(inclusive_ranks + index, mask=active, other=0) - 1
    value = tl.where(key < 9223372036854775807, rank, 9223372036854775807)
    # ``sorted_indices`` is a permutation of every target ordinal, so this
    # launch initializes both valid dense ranks and invalid sentinels.
    tl.store(target_rank + target, value, mask=active)


@triton.jit
def _scatter_selected_dense_ranks_kernel(
    sorted_keys,
    sorted_indices,
    inclusive_ranks,
    active_cells,
    target_rank,
    count,
    BLOCK_SIZE: tl.constexpr,
):
    ordinal = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = ordinal < count
    key = tl.load(sorted_keys + ordinal, mask=active, other=9223372036854775807)
    selected = tl.load(sorted_indices + ordinal, mask=active, other=0)
    target = tl.load(active_cells + selected, mask=active, other=0)
    rank = tl.load(inclusive_ranks + ordinal, mask=active, other=0) - 1
    value = tl.where(key < 9223372036854775807, rank, 9223372036854775807)
    tl.store(target_rank + target, value, mask=active)


@triton.jit
def _sort_small_selected_prefix_keys_kernel(
    source_prefix_rank,
    target_scores,
    target_back_token,
    target_back_cell,
    target_back_prefix_rank,
    active_cells,
    sorted_packed_keys,
    count,
    vocabulary_size,
    HAS_SELECTED_PREDECESSOR: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Encode and stably sort a small selected-cell row in one CTA."""

    ordinal = tl.arange(0, BLOCK_SIZE)
    active = ordinal < count
    index = tl.load(active_cells + ordinal, mask=active, other=0)
    token = tl.load(target_back_token + index, mask=active, other=-1)
    score = tl.load(target_scores + index, mask=active, other=-float("inf"))
    if HAS_SELECTED_PREDECESSOR:
        predecessor = tl.load(
            target_back_prefix_rank + index,
            mask=active,
            other=9223372036854775807,
        )
        valid = active & (predecessor < 9223372036854775807)
    else:
        cell = tl.load(target_back_cell + index, mask=active, other=-1)
        valid = active & (cell >= 0)
        predecessor = tl.load(
            source_prefix_rank + cell,
            mask=valid,
            other=9223372036854775807,
        )
        valid &= predecessor < 9223372036854775807
    valid &= (
        (token >= 0)
        & (score > -float("inf"))
        & (score < float("inf"))
    )
    key = predecessor * vocabulary_size + token
    # The low bits preserve the original ordinal, giving exactly the same
    # stable ordering as ``torch.sort(keys, stable=True)`` without a separate
    # argsort vector.  The host checks the multiplication for int64 overflow.
    packed = key * BLOCK_SIZE + ordinal
    packed = tl.where(valid, packed, 9223372036854775807)
    tl.store(sorted_packed_keys + ordinal, tl.sort(packed))


@triton.jit
def _rank_small_sorted_prefix_keys_kernel(
    sorted_packed_keys,
    active_cells,
    target_rank,
    count,
    BLOCK_SIZE: tl.constexpr,
):
    """Dense-rank and scatter one in-CTA sorted selected-cell row."""

    ordinal = tl.arange(0, BLOCK_SIZE)
    packed = tl.load(sorted_packed_keys + ordinal)
    key = packed // BLOCK_SIZE
    previous_packed = tl.load(
        sorted_packed_keys + ordinal - 1,
        mask=ordinal > 0,
        other=-1,
    )
    previous_key = previous_packed // BLOCK_SIZE
    valid = (ordinal < count) & (packed < 9223372036854775807)
    distinct = valid & ((ordinal == 0) | (key != previous_key))
    rank = tl.cumsum(distinct.to(tl.int64), axis=0) - 1
    selected = packed % BLOCK_SIZE
    target = tl.load(active_cells + selected, mask=valid, other=0)
    tl.store(target_rank + target, rank, mask=valid)


def _small_selected_sort_block(
    *,
    maximum_source_prefix_rank: int | None,
    selected_count: int,
    vocabulary_size: int,
) -> int | None:
    block_size = next(
        (
            candidate
            for candidate in _SMALL_SORT_BLOCK_SIZES
            if selected_count <= candidate
        ),
        None,
    )
    if (
        selected_count <= 0
        or block_size is None
        or maximum_source_prefix_rank is None
    ):
        return None
    maximum_key = (
        maximum_source_prefix_rank * vocabulary_size + vocabulary_size - 1
    )
    if maximum_key > (_INT64_MAX - (block_size - 1)) // block_size:
        return None
    return block_size


def rank_prefixes(
    *,
    source_prefix_rank: Tensor,
    target_scores: Tensor,
    target_back_token: Tensor,
    target_back_cell: Tensor,
    vocabulary_size: int,
    output: Tensor | None = None,
    target_back_prefix_rank: Tensor | None = None,
    active_cells: Tensor | None = None,
    maximum_source_prefix_rank: int | None = None,
    preserve_inactive_output: bool = False,
    compress: bool = True,
) -> Tensor:
    """Assign dense lexicographic ranks without dynamic-shape CUDA ops.

    ``torch.unique`` materializes a dynamically sized output and therefore
    synchronizes the host once per diffusion position.  Sorting the fixed
    cell vector and scanning adjacent changes has the same ordering contract
    while keeping the complete pipeline asynchronous on the GPU.
    """

    target_rank = torch.empty_like(target_back_cell) if output is None else output
    if (target_rank.shape != target_back_cell.shape
            or target_rank.dtype != torch.long
            or target_rank.device != target_back_cell.device
            or not target_rank.is_contiguous()):
        raise ValueError("prefix-rank output must match the contiguous long target-cell vector")
    if target_back_prefix_rank is not None and (
        target_back_prefix_rank.shape != target_back_cell.shape
        or target_back_prefix_rank.dtype != torch.long
        or target_back_prefix_rank.device != target_back_cell.device
        or not target_back_prefix_rank.is_contiguous()
    ):
        raise ValueError("selected predecessor ranks must match the target-cell vector")
    full_count = int(target_back_cell.numel())
    if active_cells is not None:
        if (
            active_cells.ndim != 1
            or active_cells.dtype != torch.long
            or active_cells.device != target_back_cell.device
            or not active_cells.is_contiguous()
        ):
            raise ValueError("active rank cells must be a same-device long vector")
        if not compress:
            raise ValueError("active rank cells require dense compression")
    if preserve_inactive_output and (active_cells is None or output is None):
        raise ValueError(
            "preserving inactive ranks requires active cells and an output vector"
        )
    count = full_count if active_cells is None else int(active_cells.numel())
    if count == 0:
        if not preserve_inactive_output:
            target_rank.fill_(_INT64_MAX)
        return target_rank
    block = 256
    grid = (triton.cdiv(count, block),)
    small_selected_sort_block = (
        _small_selected_sort_block(
            maximum_source_prefix_rank=maximum_source_prefix_rank,
            selected_count=count,
            vocabulary_size=vocabulary_size,
        )
        if active_cells is not None
        else None
    )
    if small_selected_sort_block is not None:
        small_sort_warps = 4 if small_selected_sort_block <= 256 else 8
        sorted_packed_keys = torch.empty(
            (small_selected_sort_block,),
            dtype=torch.long,
            device=target_back_cell.device,
        )
        _sort_small_selected_prefix_keys_kernel[(1,)](
            source_prefix_rank,
            target_scores,
            target_back_token,
            target_back_cell,
            (
                target_back_prefix_rank
                if target_back_prefix_rank is not None
                else target_back_cell
            ),
            active_cells,
            sorted_packed_keys,
            count,
            vocabulary_size,
            HAS_SELECTED_PREDECESSOR=target_back_prefix_rank is not None,
            BLOCK_SIZE=small_selected_sort_block,
            num_warps=small_sort_warps,
        )
        if not preserve_inactive_output:
            target_rank.fill_(_INT64_MAX)
        _rank_small_sorted_prefix_keys_kernel[(1,)](
            sorted_packed_keys,
            active_cells,
            target_rank,
            count,
            BLOCK_SIZE=small_selected_sort_block,
            num_warps=small_sort_warps,
        )
        return target_rank
    if target_back_prefix_rank is None:
        keys = torch.empty(
            (count,), dtype=torch.long, device=target_back_cell.device
        )
        if active_cells is None:
            _encode_prefix_keys_kernel[grid](
                source_prefix_rank,
                target_scores,
                target_back_token,
                target_back_cell,
                keys,
                count,
                vocabulary_size,
                BLOCK_SIZE=block,
                num_warps=4,
            )
        else:
            _encode_selected_prefix_keys_kernel[grid](
                source_prefix_rank,
                target_scores,
                target_back_token,
                target_back_cell,
                active_cells,
                keys,
                count,
                vocabulary_size,
                BLOCK_SIZE=block,
                num_warps=4,
            )
    else:
        if active_cells is None:
            keys = target_back_prefix_rank
            _extend_selected_prefix_keys_kernel[grid](
                target_scores,
                target_back_token,
                keys,
                count,
                vocabulary_size,
                BLOCK_SIZE=block,
                num_warps=4,
            )
        else:
            keys = torch.empty(
                (count,), dtype=torch.long, device=target_back_cell.device
            )
            _gather_extended_prefix_keys_kernel[grid](
                target_scores,
                target_back_token,
                target_back_prefix_rank,
                active_cells,
                keys,
                count,
                vocabulary_size,
                BLOCK_SIZE=block,
                num_warps=4,
            )
    if not compress:
        if target_rank.data_ptr() != keys.data_ptr():
            target_rank.copy_(keys)
        return target_rank
    if active_cells is not None:
        if not preserve_inactive_output:
            target_rank.fill_(torch.iinfo(torch.long).max)
    sorted_keys, sorted_indices = torch.sort(keys)
    distinct = torch.empty_like(keys)
    _mark_distinct_keys_kernel[grid](
        sorted_keys,
        distinct,
        count,
        BLOCK_SIZE=block,
        num_warps=4,
    )
    inclusive_ranks = torch.cumsum(distinct, dim=0)
    if active_cells is None:
        _scatter_dense_ranks_kernel[grid](
            sorted_keys,
            sorted_indices,
            inclusive_ranks,
            target_rank,
            count,
            BLOCK_SIZE=block,
            num_warps=4,
        )
    else:
        _scatter_selected_dense_ranks_kernel[grid](
            sorted_keys,
            sorted_indices,
            inclusive_ranks,
            active_cells,
            target_rank,
            count,
            BLOCK_SIZE=block,
            num_warps=4,
        )
    return target_rank


__all__ = ["rank_prefixes"]
