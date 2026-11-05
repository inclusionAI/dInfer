"""Stable Viterbi updates for factored parametric coordinates."""

from __future__ import annotations

import torch
from torch import Tensor


def advance_prefix_rank_bound(
    current: int,
    *,
    vocabulary_size: int,
    rank_count: int,
    tie_cell_count: int,
    has_next: bool,
) -> tuple[bool, int]:
    """Choose exact rank compression before a prefix/token key can overflow.

    A prefix rank need only preserve ordering; it does not need to be dense at
    every position.  Extending the integer key directly avoids a radix sort.
    The source-cell tie is reduced separately, so its cardinality does not
    consume bits in this key.  Compact only when the following position's
    prefix/token key would exceed int64, retaining the authoritative
    full-prefix lexicographic order.
    """

    if vocabulary_size <= 0 or rank_count <= 0 or tie_cell_count <= 0:
        raise ValueError("prefix-rank geometry must be positive")
    maximum_key = torch.iinfo(torch.long).max - 1
    extended = current * vocabulary_size + vocabulary_size - 1
    if extended > maximum_key:
        raise OverflowError("current Viterbi prefix/token key exceeds int64")
    compress = False
    if has_next:
        following = extended * vocabulary_size + vocabulary_size - 1
        compress = following > maximum_key
        if compress:
            compressed_extended = rank_count * vocabulary_size - 1
            if compressed_extended > maximum_key:
                raise OverflowError("dense Viterbi prefix/token key exceeds int64")
    return compress, rank_count - 1 if compress else extended


def update_parametric_viterbi(
    *,
    target_scores: Tensor,
    target_back_token: Tensor,
    target_back_cell: Tensor,
    target_back_prefix_rank: Tensor,
    target_cells: Tensor,
    candidates: Tensor,
    tokens: Tensor,
    source_cells: Tensor,
    source_prefix_ranks: Tensor,
) -> None:
    """Update scores using the authoritative full-prefix lexicographic order."""

    previous_scores = target_scores.clone()
    previous_tokens = target_back_token.clone()
    previous_cells = target_back_cell.clone()
    previous_ranks = target_back_prefix_rank.clone()
    target_scores.scatter_reduce_(
        0, target_cells, candidates, reduce="amax", include_self=True
    )
    sentinel = torch.iinfo(torch.long).max
    winning = torch.isfinite(candidates) & (
        candidates == target_scores.index_select(0, target_cells)
    )
    keep_previous = torch.isfinite(previous_scores) & (previous_scores == target_scores)

    best_ranks = torch.where(keep_previous, previous_ranks, sentinel)
    best_ranks.scatter_reduce_(
        0,
        target_cells,
        torch.where(winning, source_prefix_ranks, sentinel),
        reduce="amin",
        include_self=True,
    )
    rank_winning = winning & (
        source_prefix_ranks == best_ranks.index_select(0, target_cells)
    )
    keep_previous_rank = keep_previous & (previous_ranks == best_ranks)

    best_tokens = torch.where(keep_previous_rank, previous_tokens, sentinel)
    best_tokens.scatter_reduce_(
        0,
        target_cells,
        torch.where(rank_winning, tokens, sentinel),
        reduce="amin",
        include_self=True,
    )
    token_winning = rank_winning & (tokens == best_tokens.index_select(0, target_cells))
    keep_previous_token = keep_previous_rank & (previous_tokens == best_tokens)
    best_cells = torch.where(keep_previous_token, previous_cells, sentinel)
    best_cells.scatter_reduce_(
        0,
        target_cells,
        torch.where(token_winning, source_cells, sentinel),
        reduce="amin",
        include_self=True,
    )
    finite = torch.isfinite(target_scores)
    target_back_token.copy_(torch.where(finite, best_tokens, -1))
    target_back_cell.copy_(torch.where(finite, best_cells, -1))
    target_back_prefix_rank.copy_(torch.where(finite, best_ranks, sentinel))


def rank_viterbi_prefixes(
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
    """Assign dense lexicographic ranks to the selected target prefixes."""

    sentinel = torch.iinfo(torch.long).max
    if target_scores.numel() * vocabulary_size > sentinel:
        raise OverflowError("Viterbi prefix-rank key exceeds int64")
    if target_scores.device.type == "cuda":
        from ...triton import parametric_rank

        return parametric_rank.rank_prefixes(
            source_prefix_rank=source_prefix_rank,
            target_scores=target_scores,
            target_back_token=target_back_token,
            target_back_cell=target_back_cell,
            vocabulary_size=vocabulary_size,
            output=output,
            target_back_prefix_rank=target_back_prefix_rank,
            active_cells=active_cells,
            maximum_source_prefix_rank=maximum_source_prefix_rank,
            preserve_inactive_output=preserve_inactive_output,
            compress=compress,
        )
    if (
        output is not None
        or target_back_prefix_rank is not None
        or active_cells is not None
        or maximum_source_prefix_rank is not None
        or preserve_inactive_output
        or not compress
    ):
        raise ValueError("advanced prefix-rank execution requires CUDA")
    valid = torch.isfinite(target_scores) & (target_back_cell >= 0)
    target_rank = torch.full_like(target_back_cell, sentinel)
    predecessor_rank = source_prefix_rank.index_select(0, target_back_cell[valid])
    keys = predecessor_rank * vocabulary_size + target_back_token[valid]
    _unique, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    target_rank[valid] = inverse
    return target_rank


__all__ = [
    "advance_prefix_rank_bound",
    "rank_viterbi_prefixes",
    "update_parametric_viterbi",
]
