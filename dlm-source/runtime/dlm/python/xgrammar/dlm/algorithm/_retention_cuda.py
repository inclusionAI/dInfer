"""Lazy CUDA construction with one owned FP64 objective and O(H) row data.

Torch retains its FP64 exp/sum implementation. The two CUDA kernels fuse input
conversion with the stable maximum shift, then normalize and add the candidate
bonus in place. Division remains FP64 division, not reciprocal multiplication;
no second full matrix or full-vocabulary validation mask is allocated.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_objective(
    Scores,
    Maxima,
    Fixed,
    Output,
    V: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    FS: tl.constexpr,
    HAS_FIXED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile, row = tl.program_id(0), tl.program_id(1)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(Scores + row * S0 + columns * S1, mask=columns < V, other=-float("inf")).to(tl.float64)
    maximum = tl.load(Maxima + row).to(tl.float64)
    if HAS_FIXED:
        frozen = tl.load(Fixed + row * FS)
        values = tl.where(frozen, 0.0, values)
    shift = tl.where(maximum == -float("inf"), 0.0, maximum)
    tl.store(Output + row * V + columns, values - shift, mask=columns < V)


@triton.jit
def _finish_objective(
    Output,
    Totals,
    Proposed,
    Candidates,
    V: tl.constexpr,
    H: tl.constexpr,
    PS: tl.constexpr,
    CS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile, row = tl.program_id(0), tl.program_id(1)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    total = tl.load(Totals + row)
    # A finite row has a shifted exp sum >= 1; all-inf rows have zero weights.
    denominator = tl.where(total > 0.0, total, 1.0)
    weights = tl.load(Output + row * V + columns, mask=columns < V, other=0.0)
    proposed = tl.load(Proposed + row * PS)
    candidate = tl.load(Candidates + row * CS)
    bonus = tl.where(candidate & (columns == proposed), H + 1, 0).to(tl.float64)
    tl.store(Output + row * V + columns, weights / denominator + bonus, mask=columns < V)


def retention_objective(scores, proposed_tokens, candidate_mask, fixed_mask):
    """Build a contiguous FP64 target from the inputs admitted by solve.

    Selecting a maximum in the input dtype is exact: it selects an existing
    score. Conversion precedes subtraction in the kernel, including FP64 input
    with huge finite offsets. Frozen rows ignore their model values entirely.
    """
    scores = scores.detach()
    horizon, vocabulary = scores.shape
    with torch.cuda.device(scores.device):
        maxima = scores.amax(dim=-1)
        if fixed_mask is not None:
            maxima = maxima.masked_fill(fixed_mask, 0.0)
        # amax propagates NaN. Validation has only H elements, not H*V.
        if bool((torch.isnan(maxima) | torch.isposinf(maxima)).any().item()):
            raise ValueError("unfrozen model scores must not contain NaN or positive infinity")
        output = torch.empty((horizon, vocabulary), dtype=torch.float64, device=scores.device)
        fixed = candidate_mask if fixed_mask is None else fixed_mask
        block = 4096
        grid = (triton.cdiv(vocabulary, block), horizon)
        _prepare_objective[grid](
            scores,
            maxima,
            fixed,
            output,
            V=vocabulary,
            S0=scores.stride(0),
            S1=scores.stride(1),
            FS=fixed.stride(0),
            HAS_FIXED=fixed_mask is not None,
            BLOCK=block,
            num_warps=4,
        )
        output.exp_()
        totals = output.sum(dim=-1)
        _finish_objective[grid](
            output,
            totals,
            proposed_tokens,
            candidate_mask,
            V=vocabulary,
            H=horizon,
            PS=proposed_tokens.stride(0),
            CS=candidate_mask.stride(0),
            BLOCK=block,
            num_warps=4,
        )
    return output
