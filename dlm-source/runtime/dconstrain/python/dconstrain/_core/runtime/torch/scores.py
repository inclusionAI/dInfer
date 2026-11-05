"""Canonical model-score normalization for Torch runtimes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral

import torch
from torch import Tensor


def _committed_token_vector(
    committed_tokens: Tensor | Sequence[int | None] | Mapping[int, int] | None,
    *,
    length: int,
    vocab_size: int,
    device: torch.device,
) -> Tensor:
    fixed = torch.full((length,), -1, dtype=torch.long, device=device)
    if committed_tokens is None:
        return fixed
    if isinstance(committed_tokens, Mapping):
        for position, token_id in committed_tokens.items():
            if (
                isinstance(position, bool)
                or not isinstance(position, Integral)
                or not 0 <= position < length
            ):
                raise ValueError("committed token position is outside the score rows")
            if isinstance(token_id, bool) or not isinstance(token_id, Integral):
                raise ValueError("committed token IDs must be integers")
            fixed[int(position)] = int(token_id)
    elif isinstance(committed_tokens, Tensor):
        if committed_tokens.ndim != 1 or committed_tokens.dtype not in {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }:
            raise ValueError(
                "committed_tokens must be a one-dimensional integer tensor"
            )
        fixed = committed_tokens.to(device=device, dtype=torch.long)
    else:
        values = list(committed_tokens)
        if any(
            value is not None
            and (isinstance(value, bool) or not isinstance(value, Integral))
            for value in values
        ):
            raise ValueError("committed token IDs must be integers or None")
        fixed = torch.tensor(
            [-1 if value is None else int(value) for value in values],
            dtype=torch.long,
            device=device,
        )
    if fixed.shape != (length,):
        raise ValueError(
            f"committed_tokens must have shape [{length}], got {tuple(fixed.shape)}"
        )
    observed = fixed >= 0
    if bool((fixed[observed] >= vocab_size).any()) or bool((fixed < -1).any()):
        raise ValueError("committed token ID is outside the score vocabulary")
    return fixed


def _score_type(input_is_logits: bool, score_type: str | None) -> str:
    if score_type is None:
        return "logits" if input_is_logits else "probabilities"
    if not isinstance(score_type, str):
        raise ValueError("score_type must be a string")
    key = score_type.lower().replace("-", "_")
    aliases = {
        "logit": "logits",
        "logits": "logits",
        "prob": "probabilities",
        "probs": "probabilities",
        "probability": "probabilities",
        "probabilities": "probabilities",
        "log_prob": "log_probabilities",
        "log_probs": "log_probabilities",
        "log_probability": "log_probabilities",
        "log_probabilities": "log_probabilities",
    }
    try:
        return aliases[key]
    except KeyError as error:
        raise ValueError(
            "score_type must be logits, probabilities, or log_probabilities"
        ) from error


def prepare_log_token_weights(
    scores: Tensor | Sequence[Sequence[float]],
    *,
    input_is_logits: bool = True,
    score_type: str | None = None,
    committed_tokens: Tensor | Sequence[int | None] | Mapping[int, int] | None = None,
    normalize_scores: bool = True,
) -> Tensor:
    """Normalize ``[length, vocabulary]`` scores into exact log weights.

    A committed row becomes a delta distribution.  Its original model score
    is a path-independent factor and therefore cancels from the conditioned
    posterior.
    """

    tensor = torch.as_tensor(scores)
    if tensor.ndim != 2 or tensor.shape[1] <= 0:
        raise ValueError("scores must have shape [length, nonempty vocabulary]")
    if tensor.is_complex():
        raise TypeError("scores must be real-valued")
    if not tensor.is_floating_point():
        tensor = tensor.to(torch.get_default_dtype())

    length, vocab_size = tensor.shape
    fixed = _committed_token_vector(
        committed_tokens,
        length=length,
        vocab_size=vocab_size,
        device=tensor.device,
    )
    fixed_rows = torch.nonzero(fixed >= 0, as_tuple=False).flatten()
    free_rows = torch.nonzero(fixed < 0, as_tuple=False).flatten()
    canonical_type = _score_type(input_is_logits, score_type)

    if canonical_type == "logits":
        free = tensor[free_rows]
        if bool(torch.isnan(free).any()):
            raise ValueError("logits contain NaN")
        if bool(torch.isposinf(free).any()) or bool(
            (~torch.isfinite(free)).all(dim=-1).any()
        ):
            raise ValueError("every uncommitted logits row must have finite mass")
        if fixed_rows.numel():
            log_weights = torch.full_like(tensor, -torch.inf)
            log_weights[free_rows] = torch.log_softmax(free, dim=-1)
        else:
            log_weights = torch.log_softmax(tensor, dim=-1)
    elif canonical_type == "probabilities":
        free = tensor[free_rows]
        if bool(torch.isnan(free).any()):
            raise ValueError("probabilities contain NaN")
        if bool((free < 0).any()) or bool(torch.isinf(free).any()):
            raise ValueError("probabilities must be finite and non-negative")
        if bool((free <= 0).all(dim=-1).any()):
            raise ValueError("every probability row must have positive mass")
        # Normalize in log space: finite positive weights can have an infinite
        # sum or underflow to zero after division despite a finite log weight.
        work = free.float() if free.dtype in {torch.float16, torch.bfloat16} else free
        free_log_weights = torch.log(work)
        if normalize_scores:
            free_log_weights = free_log_weights - torch.logsumexp(
                free_log_weights, dim=-1, keepdim=True
            )
        free_log_weights = free_log_weights.to(tensor.dtype)
        if fixed_rows.numel():
            log_weights = torch.full_like(tensor, -torch.inf)
            log_weights[free_rows] = free_log_weights
        else:
            log_weights = free_log_weights
    else:
        free = tensor[free_rows]
        if bool(torch.isnan(free).any()):
            raise ValueError("log-probabilities contain NaN")
        if bool(torch.isposinf(free).any()):
            raise ValueError("log-probabilities contain positive infinity")
        if normalize_scores:
            normalizer = torch.logsumexp(free, dim=-1, keepdim=True)
            if bool((~torch.isfinite(normalizer)).any()):
                raise ValueError("every log-probability row must have finite mass")
            free = free - normalizer
        if fixed_rows.numel():
            log_weights = torch.full_like(tensor, -torch.inf)
            log_weights[free_rows] = free
        else:
            log_weights = free

    if fixed_rows.numel():
        log_weights[fixed_rows] = -torch.inf
        log_weights[fixed_rows, fixed[fixed_rows]] = 0.0
    return log_weights


__all__ = ["prepare_log_token_weights"]
