"""Boolean native proposal certification shared by deterministic strategies."""

from .base import validate_call


def native_tape(scores, proposed_tokens, candidate_mask, fixed_tokens=None, fixed_mask=None):
    """Build a native action tape; -1 denotes unknown positions, never a token."""
    import torch

    horizon, vocabulary = scores.shape
    if (
        not isinstance(proposed_tokens, torch.Tensor)
        or proposed_tokens.dtype != torch.long
        or proposed_tokens.shape != (horizon,)
        or proposed_tokens.device != scores.device
        or proposed_tokens.layout != torch.strided
    ):
        raise ValueError("native certification needs dense int64 proposed_tokens on the score device")
    if (
        not isinstance(candidate_mask, torch.Tensor)
        or candidate_mask.dtype != torch.bool
        or candidate_mask.shape != (horizon,)
        or candidate_mask.device != scores.device
        or candidate_mask.layout != torch.strided
    ):
        raise ValueError("native certification needs a dense boolean candidate_mask on the score device")
    if (fixed_tokens is None) != (fixed_mask is None):
        raise ValueError("fixed_tokens and fixed_mask must be supplied together")
    result = torch.where(candidate_mask, proposed_tokens, -1)
    known = candidate_mask
    if fixed_mask is not None:
        if (
            not isinstance(fixed_mask, torch.Tensor)
            or fixed_mask.dtype != torch.bool
            or fixed_mask.shape != (horizon,)
            or fixed_mask.device != scores.device
            or fixed_mask.layout != torch.strided
        ):
            raise ValueError("fixed_mask must be a dense boolean horizon vector")
        if (
            not isinstance(fixed_tokens, torch.Tensor)
            or fixed_tokens.dtype != torch.long
            or fixed_tokens.shape != (horizon,)
            or fixed_tokens.device != scores.device
            or fixed_tokens.layout != torch.strided
        ):
            raise ValueError("fixed_tokens must be a dense int64 horizon vector")
        result = torch.where(fixed_mask, fixed_tokens, result)
        known = known | fixed_mask
    if bool((known & ((result < 0) | (result >= vocabulary))).any().item()):
        raise ValueError("known native/fixed token is outside the score vocabulary")
    return result


def certify_native_candidates(
    self,
    decoder,
    log_scores,
    reserved_token_ids=(),
    *,
    fixed_tokens=None,
    fixed_mask=None,
    proposed_tokens=None,
    candidate_mask=None,
):
    """Prove all candidate and frozen tokens admit a legal completion.

    The proof reads no score values, constructs no probability objective and
    consumes no RNG. Noncandidate proposals remain unconstrained.
    """
    validate_call(self.info, log_scores, None, proposed_tokens, candidate_mask)
    tape = native_tape(log_scores, proposed_tokens, candidate_mask, fixed_tokens, fixed_mask)
    return decoder.certify_partial(tape, reserved_token_ids)
