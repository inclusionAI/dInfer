"""Serial-on-device Viterbi backtrace for short diffusion blocks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from ...errors import NoAcceptingPathError


@triton.jit
def _backtrace_kernel(
    start_cell,
    best_score,
    back_token,
    back_cell,
    output_tokens,
    status,
    probability_validity,
    partition,
    cell_count,
    LENGTH: tl.constexpr,
    CHECK_PROBABILITIES: tl.constexpr,
    CHECK_PARTITION: tl.constexpr,
    VOCABULARY_SIZE: tl.constexpr,
):
    score = tl.load(best_score)
    has_path = (score > -float("inf")) & (score < float("inf"))
    current = tl.load(start_cell).to(tl.int64)
    valid = has_path & (current >= 0) & (current < cell_count)
    for step in range(LENGTH):
        position = LENGTH - step
        index = position * cell_count + current
        token = tl.load(back_token + index, mask=valid, other=-1)
        following = tl.load(back_cell + index, mask=valid, other=-1)
        valid &= (token >= 0) & (following >= 0) & (following < cell_count)
        if VOCABULARY_SIZE > 0:
            valid &= token < VOCABULARY_SIZE
        # Fully overwrite even a reused BLOCK buffer. A failed path never
        # leaves yesterday's token available to a subsequent gather/apply.
        tl.store(output_tokens + position - 1, tl.where(valid, token, -1))
        current = tl.where(valid, following, 0)
    outcome = tl.where(has_path, valid.to(tl.int32), tl.where(score == -float("inf"), -1, -3))
    if CHECK_PARTITION:
        mass = tl.load(partition)
        mass_valid = (mass >= 0.0) & (mass < float("inf"))
        outcome = tl.where((outcome == 1) & (mass == 0.0), -2, outcome)
        outcome = tl.where(mass_valid, outcome, -3)
    if CHECK_PROBABILITIES:
        values_valid = tl.load(probability_validity).to(tl.int1)
        outcome = tl.where(values_valid, outcome, -3)
    tl.store(status, outcome)


def backtrace(
    start_cell: Tensor,
    best_score: Tensor,
    back_token: Tensor,
    back_cell: Tensor,
    *,
    probability_validity: Tensor | None = None,
    partition: Tensor | None = None,
    defer_validation: bool = False,
    deferred_status: Tensor | None = None,
    output_tokens: Tensor | None = None,
    vocabulary_size: int = 0,
) -> Tensor:
    """Follow all backpointers in one GPU launch and one final status sync."""

    if back_token.ndim != 2 or back_cell.shape != back_token.shape:
        raise ValueError("backpointer tensors must share shape [length + 1, cells]")
    length = int(back_token.shape[0]) - 1
    if length < 0 or back_token.shape[1] <= 0 or vocabulary_size < 0:
        raise ValueError("backtrace output/geometry is invalid")
    tokens = (torch.empty((length,), dtype=torch.long, device=back_token.device)
              if output_tokens is None else output_tokens)
    if (tokens.shape != (length,) or tokens.dtype != torch.long
            or tokens.device != back_token.device or not tokens.is_contiguous()):
        raise ValueError("backtrace output/geometry is invalid")
    status = (
        torch.zeros((), dtype=torch.int32, device=back_token.device)
        if deferred_status is None
        else deferred_status
    )
    if (
        status.shape
        or status.dtype != torch.int32
        or status.device != back_token.device
    ):
        raise ValueError("deferred backtrace status must be a device int32 scalar")
    # Caller-owned status must not overwrite tokens/backpointers while reporting
    # success. Pointer/shape metadata is host-resident; this adds no CUDA wait.
    outputs = (tokens, status)
    inputs = (start_cell, best_score, back_token, back_cell,
              probability_validity, partition)
    for index, output in enumerate(outputs):
        begin = output.data_ptr()
        end = begin + output.numel() * output.element_size()
        for other in (*inputs, *outputs[:index]):
            if other is None:
                continue
            if not other.is_contiguous():
                raise ValueError("backtrace inputs must be contiguous")
            other_begin = other.data_ptr()
            other_end = other_begin + other.numel() * other.element_size()
            if begin < other_end and other_begin < end:
                raise ValueError("backtrace output/status overlaps input or output")
    _backtrace_kernel[(1,)](
        start_cell,
        best_score,
        back_token,
        back_cell,
        tokens,
        status,
        status if probability_validity is None else probability_validity,
        best_score if partition is None else partition,
        int(back_token.shape[1]),
        LENGTH=length,
        CHECK_PROBABILITIES=probability_validity is not None,
        CHECK_PARTITION=partition is not None,
        VOCABULARY_SIZE=vocabulary_size,
        num_warps=1,
    )
    if defer_validation:
        # CUDA Graph capture cannot synchronize a device scalar to the host.
        # The graph caller validates the fully overwritten probability input,
        # partition, and returned token vector immediately after replay.
        return tokens
    outcome = int(status.item())
    if outcome == -3:
        raise ValueError("invalid probabilities or non-finite solver result")
    if outcome == -2:
        raise NoAcceptingPathError("parametric kernel has zero probability mass")
    if outcome == -1:
        raise NoAcceptingPathError("parametric kernel has no finite Viterbi witness")
    if outcome == 0:
        raise RuntimeError("parametric Viterbi backpointer is incomplete")
    if outcome != 1:
        raise RuntimeError(f"unexpected parametric backtrace status: {outcome}")
    return tokens


__all__ = ["backtrace"]
