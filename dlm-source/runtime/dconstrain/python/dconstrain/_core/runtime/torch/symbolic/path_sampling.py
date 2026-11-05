"""Coherent local or block-beta sampling over a parametric block."""

from __future__ import annotations

import math

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ....errors import NoAcceptingPathError

from .parametric_beta import ParametricSamplingContext
from .parametric_boolean import token_label_ids

if TYPE_CHECKING:
    from .parametric_chain import (
        ParametricKernelExecutor,
    )


@dataclass(frozen=True, slots=True)
class SampledParametricPath:
    tokens: Tensor
    selected_confidence: Tensor
    current_confidence: Tensor


def _sample_token_from_label(
    executor: ParametricKernelExecutor,
    probabilities: Tensor,
    *,
    log_probabilities: Tensor | None,
    position: int,
    label_id: int,
    generator: torch.Generator | None,
    greedy: bool,
) -> int:
    reduction = executor.reduction
    if label_id >= reduction.ordinary_label_count:
        special_index = label_id - reduction.ordinary_label_count
        return reduction.special_token_ids_host[special_index]
    indices = reduction.token_ids_for_ordinary_label(label_id)
    values = (
        probabilities[position].index_select(0, indices)
        if log_probabilities is None
        else log_probabilities[position].index_select(0, indices)
    )
    exclusions = reduction.exclusion_positions_for_ordinary_label(label_id)
    if exclusions is not None and exclusions.numel():
        values[exclusions] = 0 if log_probabilities is None else float("-inf")
    if log_probabilities is None:
        weights = values
        mass = float(weights.sum().item())
        if mass == 0:
            raise NoAcceptingPathError("selected grammar label has zero token mass")
        if mass < 0 or not math.isfinite(mass):
            raise ValueError("selected grammar label has invalid token mass")
    else:
        maximum = values.max()
        score = float(maximum.item())
        if score == -math.inf:
            raise NoAcceptingPathError("selected grammar label has no finite token score")
        if not math.isfinite(score):
            raise ValueError("selected grammar label has an invalid token score")
        weights = torch.exp(values - maximum)
    selected = int(
        values.argmax().item()
        if greedy
        else torch.multinomial(weights, 1, replacement=True, generator=generator).item()
    )
    return int(indices[selected].item())


def _conditional_token_mass(
    probabilities: Tensor,
    suffix_weights: Tensor | None,
    *,
    token_labels: tuple[int, ...],
    position: int,
    token_id: int,
    candidates: list[tuple[int, int]],
) -> Tensor:
    total = torch.zeros((), dtype=probabilities.dtype, device=probabilities.device)
    for target, candidate_label in candidates:
        if candidate_label not in token_labels:
            continue
        contribution = probabilities[position, token_id]
        if suffix_weights is not None:
            contribution = contribution * suffix_weights[position + 1, target]
        total = total + contribution
    return total


def _conditional_token_log_mass(
    log_probabilities: Tensor,
    candidate_log_suffix: Tensor,
    *,
    token_labels: tuple[int, ...],
    position: int,
    token_id: int,
    candidates: list[tuple[int, int]],
) -> Tensor:
    matching = []
    for candidate_index, (_target, candidate_label) in enumerate(
        candidates
    ):
        if candidate_label not in token_labels:
            continue
        matching.append(candidate_index)
    if not matching:
        return log_probabilities.new_full((), float("-inf"))
    matching_indices = torch.tensor(
        matching,
        dtype=torch.long,
        device=candidate_log_suffix.device,
    )
    contributions = candidate_log_suffix.index_select(0, matching_indices)
    contributions = contributions + log_probabilities[position, token_id]
    return torch.logsumexp(contributions, dim=0)


def _packed_log_candidate_weights(
    label_log_sums: Tensor,
    log_beta: Tensor,
    *,
    position: int,
    ordinary_label_ids: list[int],
    target_cells: list[int],
) -> tuple[Tensor, Tensor]:
    """Gather one source cell's conditional actions in two device batches."""

    target_indices = torch.tensor(
        target_cells,
        dtype=torch.long,
        device=log_beta.device,
    )
    candidate_log_suffix = log_beta[position + 1].index_select(0, target_indices)
    label_indices = torch.tensor(
        ordinary_label_ids, dtype=torch.long, device=label_log_sums.device,
    )
    return (
        label_log_sums[position].index_select(0, label_indices) + candidate_log_suffix,
        candidate_log_suffix,
    )


def sample_parametric_path(
    executor: ParametricKernelExecutor,
    context: ParametricSamplingContext,
    *,
    current_tokens: Tensor,
    generator: torch.Generator | None = None,
    greedy: bool = False,
) -> SampledParametricPath:
    """Sample one legal block path with local or block-end-beta weights."""

    probabilities = context.probabilities
    if current_tokens.ndim != 1 or current_tokens.numel() != probabilities.shape[0]:
        raise ValueError("current_tokens must contain one token per block position")
    log_probabilities = context.log_probabilities
    beta = context.beta
    log_beta = context.log_beta
    viability = context.terminal_viability
    suffix_weights = beta if beta is not None else viability
    current_cell = executor.start_cell
    tokens = torch.empty(
        probabilities.shape[0],
        dtype=torch.long,
        device=probabilities.device,
    )
    selected_confidence = torch.empty(
        tokens.numel(), dtype=probabilities.dtype, device=tokens.device
    )
    current_confidence = torch.empty_like(selected_confidence)
    current_token_ids = tuple(int(token) for token in current_tokens.cpu().tolist())
    for position in range(tokens.numel()):
        core_id = int(executor.layout.host_cell_coordinates[current_cell, 0])
        candidates: list[tuple[int, int]] = []
        weights: list[Tensor] = []
        ordinary_label_ids: list[int] = []
        target_cells: list[int] = []
        entry = executor.kernel.entries[core_id]
        label_offsets = executor.reduction.edge_label_offsets[core_id]
        for edge_index, target_cell in executor.layout.demanded_outgoing(
            core_id, current_cell, entry.edges
        ):
            start = label_offsets[edge_index]
            stop = label_offsets[edge_index + 1]
            for label_id in executor.reduction.edge_label_ids_host[start:stop]:
                if log_beta is not None:
                    ordinary_label_ids.append(label_id)
                    target_cells.append(target_cell)
                else:
                    assert context.label_sums is not None
                    weight = context.label_sums[position, label_id]
                    if beta is not None:
                        weight = weight * beta[position + 1, target_cell]
                    elif viability is not None:
                        weight = weight * viability[position + 1, target_cell]
                    weights.append(weight)
                candidates.append((target_cell, label_id))
        if not candidates:
            raise NoAcceptingPathError("decoding path has no legal action")
        if log_beta is not None:
            assert context.label_log_sums is not None
            assert log_probabilities is not None
            stacked, candidate_log_suffix = _packed_log_candidate_weights(
                context.label_log_sums,
                log_beta,
                position=position,
                ordinary_label_ids=ordinary_label_ids,
                target_cells=target_cells,
            )
            maximum = stacked.max()
            score = float(maximum.item())
            if score == -math.inf:
                raise NoAcceptingPathError("decoding path has no finite action mass")
            if not math.isfinite(score):
                raise ValueError("decoding path has invalid action mass")
            sampling_weights = torch.exp(stacked - maximum)
        else:
            candidate_log_suffix = None
            stacked = torch.stack(weights)
            mass = float(stacked.sum().item())
            if mass == 0:
                raise NoAcceptingPathError("decoding path has no positive action mass")
            if mass < 0 or not math.isfinite(mass):
                raise ValueError("decoding path has invalid action mass")
            sampling_weights = stacked
        choice = int(
            stacked.argmax().item()
            if greedy
            else torch.multinomial(
                sampling_weights, 1, replacement=True, generator=generator
            ).item()
        )
        target_cell, label_id = candidates[choice]
        selected_token = _sample_token_from_label(
            executor,
            probabilities,
            log_probabilities=log_probabilities,
            position=position,
            label_id=label_id,
            generator=generator,
            greedy=greedy,
        )
        tokens[position] = selected_token
        selected_labels, current_labels = token_label_ids(
            executor, (selected_token, current_token_ids[position])
        )
        if log_beta is not None:
            assert log_probabilities is not None
            denominator = torch.logsumexp(stacked, dim=0)
            selected_confidence[position] = torch.exp(
                _conditional_token_log_mass(
                    log_probabilities,
                    candidate_log_suffix,
                    token_labels=selected_labels,
                    position=position,
                    token_id=selected_token,
                    candidates=candidates,
                )
                - denominator
            )
            current_confidence[position] = torch.exp(
                _conditional_token_log_mass(
                    log_probabilities,
                    candidate_log_suffix,
                    token_labels=current_labels,
                    position=position,
                    token_id=current_token_ids[position],
                    candidates=candidates,
                )
                - denominator
            )
        else:
            denominator = stacked.sum()
            selected_confidence[position] = (
                _conditional_token_mass(
                    probabilities,
                    suffix_weights,
                    token_labels=selected_labels,
                    position=position,
                    token_id=selected_token,
                    candidates=candidates,
                )
                / denominator
            )
            current_confidence[position] = (
                _conditional_token_mass(
                    probabilities,
                    suffix_weights,
                    token_labels=current_labels,
                    position=position,
                    token_id=current_token_ids[position],
                    candidates=candidates,
                )
                / denominator
            )
        current_cell = target_cell
    terminal = executor.terminal
    if not bool(terminal[current_cell].item()):
        raise RuntimeError("sampled path ended outside the block terminal set")
    return SampledParametricPath(
        tokens,
        selected_confidence,
        current_confidence,
    )


__all__ = ["SampledParametricPath", "sample_parametric_path"]
