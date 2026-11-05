"""Position commitment is independent of the backend's path algorithm.

The backend supplies a legal full witness. These policies choose which still
mutable positions become model observations for the next denoising round.
Neither policy rewrites the witness, changes the grammar, or consumes RNG.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CommitPolicyInfo:
    name: str
    description: str
    requires_candidates: bool


COMMIT_POLICIES = (
    CommitPolicyInfo(
        "confidence",
        "Commit the most confident remaining positions under a bounded schedule.",
        False,
    ),
    CommitPolicyInfo(
        "native",
        "Use the model's proposed acceptance positions with constrained tokens.",
        True,
    ),
)


def select_commit(
    witness,
    log_scores,
    frozen_mask,
    *,
    step,
    max_steps,
    policy="confidence",
    candidate_mask=None,
    confidence=None,
):
    """Return a fresh boolean acceptance mask for a legal witness.

    ``step`` is zero based. Confidence policy accepts at least
    ``ceil(remaining / remaining_steps)`` positions, ordered by the supplied
    per-position confidence or by model log probability of each witness token.
    Equal confidence uses ascending position, so ties consume no randomness.
    Native policy preserves the caller's unfrozen candidate positions. Its
    tokens still come from the constrained witness, as in ordinary constrained
    MAP decoding; it does not promise native-token retention.

    A native policy with no new candidates raises instead of silently changing
    the model's acceptance rule. The generic controller separately documents
    its final-step completion rule. Scores and all supplied masks stay intact.
    """
    import torch

    if type(step) is not int or type(max_steps) is not int:
        raise TypeError("step and max_steps must be integers")
    if max_steps < 1 or not 0 <= step < max_steps:
        raise ValueError("step must be in [0, max_steps)")
    if policy not in ("confidence", "native"):
        raise ValueError("commit policy must be confidence or native")
    if not isinstance(witness, torch.Tensor) or witness.ndim != 1:
        raise ValueError("witness must be a one-dimensional token tensor")
    if witness.dtype not in (torch.int32, torch.int64):
        raise TypeError("witness must contain integer token IDs")
    if not isinstance(log_scores, torch.Tensor) or log_scores.ndim != 2:
        raise ValueError("log_scores must have shape (horizon, vocab_size)")
    if not log_scores.is_floating_point():
        raise TypeError("log_scores must be floating point")
    if log_scores.shape[0] != witness.numel() or log_scores.device != witness.device:
        raise ValueError("scores and witness must share horizon and device")
    if bool(((witness < 0) | (witness >= log_scores.shape[1])).any().item()):
        raise ValueError("witness token is outside the score vocabulary")
    _check_mask(frozen_mask, witness, "frozen_mask")
    if candidate_mask is not None:
        _check_mask(candidate_mask, witness, "candidate_mask")
    if confidence is not None:
        if (
            not isinstance(confidence, torch.Tensor)
            or confidence.shape != witness.shape
            or confidence.device != witness.device
            or not confidence.is_floating_point()
        ):
            raise ValueError("confidence must be a floating horizon vector on the same device")
        if not bool(torch.isfinite(confidence).all().item()):
            raise ValueError("confidence must be finite")
    mutable = ~frozen_mask
    remaining = int(mutable.sum().item())
    if remaining == 0:
        return torch.zeros_like(frozen_mask)
    if policy == "native":
        if candidate_mask is None:
            raise ValueError("native commit policy requires candidate_mask")
        selected = candidate_mask & mutable
        if not bool(selected.any().item()):
            raise RuntimeError("Native model proposed no new acceptance positions")
        return selected

    if confidence is None:
        # Normalize per position: raw logit offsets must not change which
        # position is considered most confident. Reject undefined mutable rows.
        mutable_scores = log_scores[mutable]
        if bool((torch.isnan(mutable_scores) | torch.isposinf(mutable_scores)).any().item()):
            raise ValueError("mutable scores must not contain NaN or positive infinity")
        normalizer = torch.logsumexp(mutable_scores, dim=-1)
        if not bool(torch.isfinite(normalizer).all().item()):
            raise ValueError("mutable score rows need finite mass")
        confidence = torch.full_like(witness, -torch.inf, dtype=log_scores.dtype)
        selected_scores = mutable_scores.gather(1, witness[mutable].long()[:, None]).squeeze(1)
        confidence[mutable] = selected_scores - normalizer
    positions = torch.nonzero(mutable, as_tuple=False).flatten()
    order = torch.argsort(confidence[positions], descending=True, stable=True)
    count = (remaining + (max_steps - step) - 1) // (max_steps - step)
    selected = torch.zeros_like(frozen_mask)
    selected[positions[order[:count]]] = True
    return selected


def _check_mask(mask, reference, name):
    import torch

    if (
        not isinstance(mask, torch.Tensor)
        or mask.dtype != torch.bool
        or mask.shape != reference.shape
        or mask.device != reference.device
    ):
        raise ValueError(f"{name} must be a boolean horizon vector on the same device")


__all__ = ["CommitPolicyInfo", "COMMIT_POLICIES", "select_commit"]
