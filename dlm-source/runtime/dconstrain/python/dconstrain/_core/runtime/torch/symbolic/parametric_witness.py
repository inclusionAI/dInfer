"""Exact terminal selection and Viterbi backtrace."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ....errors import NoAcceptingPathError


def backtrace_parametric_witness(
    terminal: Tensor,
    viterbi: Tensor,
    back_token: Tensor,
    back_cell: Tensor,
    terminal_prefix_rank: Tensor,
    *,
    probability_validity: Tensor | None = None,
    partition: Tensor | None = None,
    defer_validation: bool = False,
    deferred_status: Tensor | None = None,
    output_tokens: Tensor | None = None,
    vocabulary_size: int = 0,
) -> Tensor:
    """Select the best terminal and reconstruct one exact token path."""

    terminal_scores = torch.where(
        terminal,
        viterbi[-1],
        torch.full_like(viterbi[-1], float("-inf")),
    )
    best_score = terminal_scores.max()
    if viterbi.device.type != "cuda":
        if probability_validity is not None and not bool(probability_validity.item()):
            raise ValueError("probabilities must be finite and non-negative")
        score = float(best_score.item())
        if math.isnan(score) or score == math.inf:
            raise ValueError("parametric kernel produced an invalid Viterbi score")
        mass = None if partition is None else float(partition.item())
        if mass is not None and (mass < 0 or not math.isfinite(mass)):
            raise ValueError("parametric kernel produced an invalid probability partition")
        if score == -math.inf:
            raise NoAcceptingPathError("parametric kernel has no finite Viterbi witness")
        if mass == 0:
            raise NoAcceptingPathError("parametric kernel has zero probability mass")
    sentinel = torch.iinfo(torch.long).max
    winning_rank = torch.where(
        terminal_scores == best_score,
        terminal_prefix_rank,
        sentinel,
    )
    best_rank = winning_rank.min()
    winning_cell = torch.where(
        winning_rank == best_rank,
        torch.arange(viterbi.shape[1], device=viterbi.device),
        sentinel,
    )
    selected_cell = winning_cell.min()
    if viterbi.device.type == "cuda":
        from ...triton import parametric_witness

        return parametric_witness.backtrace(
            selected_cell,
            best_score,
            back_token,
            back_cell,
            probability_validity=probability_validity,
            partition=partition,
            defer_validation=defer_validation,
            deferred_status=deferred_status,
            output_tokens=output_tokens,
            vocabulary_size=vocabulary_size,
        )
    current_cell = int(selected_cell.item())
    length = back_token.shape[0] - 1
    tokens = torch.empty(length, dtype=torch.long, device=viterbi.device)
    for position in range(length, 0, -1):
        token = int(back_token[position, current_cell].item())
        if token < 0 or (vocabulary_size > 0 and token >= vocabulary_size):
            raise RuntimeError("parametric Viterbi token is outside the vocabulary")
        tokens[position - 1] = token
        current_cell = int(back_cell[position, current_cell].item())
        if current_cell < 0 or current_cell >= back_cell.shape[1]:
            raise RuntimeError("parametric Viterbi backpointer is incomplete")
    return tokens


__all__ = [
    "backtrace_parametric_witness",
]
