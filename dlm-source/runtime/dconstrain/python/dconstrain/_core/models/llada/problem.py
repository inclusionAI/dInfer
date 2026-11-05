"""One LLaDA block-solve input and its model-side score transformation."""

from __future__ import annotations
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any
import torch
from torch import Tensor
from ...protocols.kimi.parametric import ParametricSemanticGuideEvent
from .config import DEFAULT_LLADA_DECODING_SETTINGS, LLaDADecodingSettings
from .replay import ParametricSemanticValueSpan

CommittedTokens = Tensor | Sequence[int | None] | Mapping[int, int] | None


@dataclass(frozen=True, slots=True)
class LLaDABlockProblem:
    """Model outputs and canvas observations for one compiled block."""

    compiled: Any
    logits: Tensor
    current_tokens: Tensor
    committed_tokens: CommittedTokens = None
    previous_tokens: Tensor | None = None
    t2t_penalty: float = 0.0
    flip_penalty: float = 0.0
    settings: LLaDADecodingSettings = DEFAULT_LLADA_DECODING_SETTINGS
    structural_actions: object | None = None
    semantic_commitments: tuple[ParametricSemanticGuideEvent, ...] = ()
    semantic_value_spans: tuple[ParametricSemanticValueSpan, ...] = ()
    semantic_prefix_tokens: tuple[int, ...] = ()
    semantic_loss_viterbi: bool = False
    single_pass_semantic_loss_viterbi: bool = False
    native_branch_witness: bool = False
    native_semantic_prefix: object | None = None
    local_confidence_only: bool = False
    local_confidence_override: bool = False
    sample_greedily: bool = False
    generator: torch.Generator | None = None


def token_vector(
    value: Tensor,
    *,
    name: str,
    length: int,
    vocab_size: int,
    device: torch.device,
) -> Tensor:
    result = _token_vector_shape_dtype_device(
        value,
        name=name,
        length=length,
        device=device,
    )
    if bool(((result < 0) | (result >= vocab_size)).any()):
        raise ValueError(f"{name} contains a token outside [0, {vocab_size})")
    return result


def _authoritative_token_vector(
    value: Tensor,
    *,
    name: str,
    length: int,
    device: torch.device,
) -> Tensor:
    """Normalize an internally produced token canvas without a CUDA range sync.

    Only callers that own the token-producing state machine may use this helper.
    Public problem inputs must continue through :func:`token_vector`, including
    its fail-closed vocabulary range validation.
    """

    return _token_vector_shape_dtype_device(
        value,
        name=name,
        length=length,
        device=device,
    )


def _token_vector_shape_dtype_device(
    value: Tensor,
    *,
    name: str,
    length: int,
    device: torch.device,
) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tuple(value.shape) != (length,):
        raise ValueError(f"{name} must have shape [{length}]")
    if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
        raise TypeError(f"{name} must contain integer token IDs")
    return value.to(device=device, dtype=torch.long)


def canonical_committed_tokens(
    value: CommittedTokens,
    *,
    length: int,
    vocab_size: int,
) -> tuple[int | None, ...]:
    """Snapshot explicit hard observations; -1 is the tensor sentinel."""

    if value is None:
        return (None,) * length
    if isinstance(value, Mapping):
        result: list[int | None] = [None] * length
        for position, token_id in value.items():
            if isinstance(position, bool) or not isinstance(position, int):
                raise TypeError("committed position must be an int")
            if not 0 <= position < length:
                raise ValueError("committed position is outside the block")
            result[position] = _sequence_token(token_id, vocab_size=vocab_size)
        return tuple(result)
    if isinstance(value, Tensor):
        if tuple(value.shape) != (length,):
            raise ValueError(f"committed_tokens must have shape [{length}]")
        if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
            raise TypeError("committed_tokens must contain integer token IDs")
        values = value.detach().cpu().tolist()
        return tuple(
            None if token_id == -1 else _sequence_token(token_id, vocab_size=vocab_size)
            for token_id in values
        )
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("committed_tokens must be a sequence, mapping, tensor, or None")
    if len(value) != length:
        raise ValueError(f"committed_tokens must have length {length}")
    return tuple(
        None if token_id is None else _sequence_token(token_id, vocab_size=vocab_size)
        for token_id in value
    )


def apply_logit_priors(
    problem: LLaDABlockProblem,
    *,
    current_tokens: Tensor,
    previous_tokens: Tensor | None,
    committed_tokens: tuple[int | None, ...],
    mask_token_id: int,
    delete_token_id: int,
    split_token_id: int,
) -> Tensor:
    """Apply LLaDA edit priors without touching grammar topology."""
    effective = problem.logits.clone()
    device = effective.device
    uncommitted = torch.tensor(
        tuple((token is None for token in committed_tokens)),
        dtype=torch.bool,
        device=device,
    )
    # All constrained plugins use a fixed canvas. Reserved edit controls and
    # MASK cannot be emitted by an uncommitted ordinary-token solve.
    reserved = torch.tensor(
        (mask_token_id, delete_token_id, split_token_id),
        dtype=torch.long,
        device=device,
    )
    rows = torch.nonzero(uncommitted, as_tuple=False).flatten()
    if rows.numel() and reserved.numel():
        effective[rows[:, None], reserved[None, :]] = -torch.inf
    t2t_penalty = _penalty("t2t_penalty", problem.t2t_penalty)
    t2t_rows = torch.nonzero(
        uncommitted & (current_tokens != mask_token_id), as_tuple=False
    ).flatten()
    effective[t2t_rows] -= t2t_penalty
    effective[t2t_rows, current_tokens[t2t_rows]] += t2t_penalty
    flip_penalty = _penalty("flip_penalty", problem.flip_penalty)
    if previous_tokens is not None:
        effective[rows] -= flip_penalty
        effective[rows, previous_tokens[rows]] += flip_penalty
    return effective


def _sequence_token(value: object, *, vocab_size: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("committed token must be an int or None")
    if not 0 <= value < vocab_size:
        raise ValueError("committed token is outside the vocabulary")
    return value


def _penalty(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite non-negative real")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite non-negative real")
    return result


__all__ = [
    "CommittedTokens",
    "LLaDABlockProblem",
    "apply_logit_priors",
    "canonical_committed_tokens",
    "token_vector",
]
