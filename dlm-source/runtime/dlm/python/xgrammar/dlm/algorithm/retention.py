"""A full-witness retention objective, separate from position commitment."""

from dataclasses import dataclass
from typing import ClassVar

from .base import AlgorithmInfo, validate_call
from .native import certify_native_candidates


def _torch_objective(log_scores, proposed_tokens, candidate_mask, fixed_mask):
    """Reference and optional-dependency fallback, with one owned FP64 matrix."""
    import torch

    objective = log_scores.detach().to(dtype=torch.float64, copy=True, memory_format=torch.contiguous_format)
    if fixed_mask is not None:
        objective[fixed_mask] = 0
    maxima = objective.amax(dim=-1, keepdim=True)
    # amax propagates NaN, so validation only needs one value per row.
    if bool((torch.isnan(maxima) | torch.isposinf(maxima)).any().item()):
        raise ValueError("unfrozen model scores must not contain NaN or positive infinity")
    objective -= torch.where(torch.isfinite(maxima), maxima, torch.zeros_like(maxima))
    objective.exp_()
    objective /= objective.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(objective.dtype).tiny)
    positions = torch.nonzero(candidate_mask, as_tuple=False).flatten()
    objective[positions, proposed_tokens[positions]] += log_scores.shape[0] + 1
    return objective


def _retention_objective(log_scores, proposed_tokens, candidate_mask, fixed_mask):
    if log_scores.device.type == "cuda":
        try:
            from ._retention_cuda import retention_objective
        except ModuleNotFoundError as error:
            # CUDA without the optional Triton installation keeps the exact
            # Torch implementation. A broken installed dependency is an error.
            if error.name != "triton":
                raise
        else:
            return retention_objective(log_scores, proposed_tokens, candidate_mask, fixed_mask)
    return _torch_objective(log_scores, proposed_tokens, candidate_mask, fixed_mask)


@dataclass(frozen=True, slots=True)
class MaxLegalCommitSampler:
    """Maximize retained candidate proposals, then original model probability.

    The additive objective is (H + 1) times the count of retained candidate
    tokens, plus the sum of their full-vocabulary model probabilities. Each
    probability is in [0,1], so one extra retention dominates all H secondary
    terms. Despite its historical name, this strategy returns a full legal
    witness and does not decide which positions the caller will commit.

    Native hooks first certify the complete candidate batch. A successful
    Boolean proof preserves every candidate without building this objective;
    only an infeasible batch needs the witness solver. Direct solve always
    returns the optimal full witness, including the secondary objective.

    Zero-probability tokens remain admissible grammar repairs. An all-negative-
    infinity row has zero secondary preferences. Grammar, frozen tokens and
    explicit exclusions impose hard constraints; this is not a probability
    sampler and does not inherit MAP's negative-infinity support restriction.
    """

    info: ClassVar[AlgorithmInfo] = AlgorithmInfo("max_legal_commit", False, ("cpu", "cuda"), True)

    certify_native = certify_native_candidates

    def solve(
        self,
        decoder,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ):
        import torch

        validate_call(self.info, log_scores, generator, proposed_tokens, candidate_mask)
        horizon, vocab_size = log_scores.shape
        if (
            not isinstance(proposed_tokens, torch.Tensor)
            or proposed_tokens.dtype != torch.long
            or proposed_tokens.shape != (horizon,)
            or proposed_tokens.device != log_scores.device
        ):
            raise ValueError("max_legal_commit requires int64 proposed_tokens on the score device")
        if (
            not isinstance(candidate_mask, torch.Tensor)
            or candidate_mask.dtype != torch.bool
            or candidate_mask.shape != (horizon,)
            or candidate_mask.device != log_scores.device
        ):
            raise ValueError("max_legal_commit requires a boolean candidate_mask on the score device")
        if bool(((proposed_tokens < 0) | (proposed_tokens >= vocab_size)).any().item()):
            raise ValueError("proposed_tokens must contain in-vocabulary IDs")
        if (fixed_tokens is None) != (fixed_mask is None):
            raise ValueError("fixed_tokens and fixed_mask must be supplied together")
        if fixed_mask is not None:
            if (
                not isinstance(fixed_mask, torch.Tensor)
                or fixed_mask.dtype != torch.bool
                or fixed_mask.shape != (horizon,)
                or fixed_mask.device != log_scores.device
            ):
                raise ValueError("fixed_mask must be a boolean horizon vector on the score device")
        # Every frozen row contributes a constant; invalid model scores there
        # may be ignored. Both paths subtract the maximum *before* exp/sum in
        # FP64, preserving normalization even at very large finite offsets.
        objective = _retention_objective(log_scores, proposed_tokens, candidate_mask, fixed_mask)
        return decoder.maximize(
            objective, reserved_token_ids, fixed_tokens=fixed_tokens, fixed_mask=fixed_mask
        )
