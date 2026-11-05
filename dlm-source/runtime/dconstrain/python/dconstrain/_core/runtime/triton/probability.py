"""Fixed-shape CUDA helpers for exact probability selection."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _compact_selected_ordinals_kernel(
    selected,
    selected_ranks,
    ordinals,
    candidate_count,
    keep,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    linear = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = linear < total
    chosen = tl.load(selected + linear, mask=active, other=0).to(tl.int1)
    rank = tl.load(selected_ranks + linear, mask=active, other=-1)
    row = linear // candidate_count
    token = linear - row * candidate_count
    valid = active & chosen & (rank >= 0) & (rank < keep)
    tl.store(ordinals + row * keep + rank, token, mask=valid)


def compact_selected_ordinals(
    selected: Tensor,
    selected_ranks: Tensor,
    *,
    keep: int,
) -> Tensor:
    """Compact one exact boolean selection per row in token-ID order."""

    if selected.ndim != 2 or selected_ranks.shape != selected.shape:
        raise ValueError("selected mask and ranks must share shape [rows, candidates]")
    if selected.dtype != torch.bool or selected_ranks.dtype != torch.int32:
        raise TypeError("selected mask/ranks must use bool and int32")
    if selected.device.type != "cuda" or selected_ranks.device != selected.device:
        raise ValueError("fixed-shape compaction requires co-located CUDA tensors")
    if not selected.is_contiguous() or not selected_ranks.is_contiguous():
        raise ValueError("selected mask and ranks must be contiguous")
    if isinstance(keep, bool) or not isinstance(keep, int) or keep <= 0:
        raise ValueError("keep must be a positive int")
    row_count, candidate_count = map(int, selected.shape)
    output = torch.full(
        (row_count, keep),
        -1,
        dtype=torch.long,
        device=selected.device,
    )
    total = row_count * candidate_count
    if total == 0:
        return output
    block = 256
    _compact_selected_ordinals_kernel[(triton.cdiv(total, block),)](
        selected,
        selected_ranks,
        output,
        candidate_count,
        keep,
        total,
        BLOCK_SIZE=block,
        num_warps=4,
    )
    return output


__all__ = ["compact_selected_ordinals"]
