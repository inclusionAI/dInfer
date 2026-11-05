"""Beta-only semiring execution for block-end-conditioned sampling."""

from __future__ import annotations

import math

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ....errors import NoAcceptingPathError

from .parametric_reduction import (
    reduce_parametric_labels,
    reduce_parametric_log_labels,
)

if TYPE_CHECKING:
    from .parametric_chain import ParametricKernelExecutor


@dataclass(frozen=True, slots=True)
class ParametricSamplingContext:
    probabilities: Tensor
    log_probabilities: Tensor | None
    label_sums: Tensor | None
    label_log_sums: Tensor | None
    beta: Tensor | None
    log_beta: Tensor | None
    terminal_viability: Tensor | None
    log_z: Tensor | None


def prepare_work_probabilities(
    probabilities: Tensor,
    device: torch.device,
) -> Tensor:
    if probabilities.ndim != 2:
        raise ValueError("probabilities must have shape [length, vocabulary]")
    if probabilities.device != device:
        raise ValueError("probabilities and executor must share a device")
    with torch.inference_mode(False):
        return probabilities.to(
            dtype=torch.float64,
            copy=bool(torch.is_inference(probabilities)),
        )


def _segment_logsumexp(values: Tensor, lengths: Tensor) -> Tensor:
    if values.ndim == 2:
        row_lengths = lengths.unsqueeze(0).expand(values.shape[0], -1)
        maxima = torch.segment_reduce(
            values,
            "max",
            lengths=row_lengths,
            axis=1,
        )
        expanded = torch.repeat_interleave(
            maxima,
            lengths,
            dim=1,
            output_size=values.shape[1],
        )
        shifted = torch.where(
            torch.isfinite(expanded),
            torch.exp(values - expanded),
            torch.zeros_like(values),
        )
        totals = torch.segment_reduce(
            shifted,
            "sum",
            lengths=row_lengths,
            axis=1,
        )
        return torch.where(
            torch.isfinite(maxima),
            maxima + torch.log(totals),
            maxima,
        )
    if values.ndim != 1:
        raise ValueError("segment values must be one- or two-dimensional")
    maxima = torch.segment_reduce(values, "max", lengths=lengths)
    expanded = torch.repeat_interleave(maxima, lengths)
    shifted = torch.where(
        torch.isfinite(expanded),
        torch.exp(values - expanded),
        torch.zeros_like(values),
    )
    totals = torch.segment_reduce(shifted, "sum", lengths=lengths)
    return torch.where(torch.isfinite(maxima), maxima + torch.log(totals), maxima)


def _scatter_logsumexp(
    target: Tensor,
    index: Tensor,
    values: Tensor,
) -> None:
    maxima = torch.full_like(target, float("-inf"))
    maxima.scatter_reduce_(0, index, values, reduce="amax", include_self=True)
    expanded = maxima.index_select(0, index)
    scaled = torch.where(
        torch.isfinite(values) & torch.isfinite(expanded),
        torch.exp(values - expanded),
        torch.zeros_like(values),
    )
    totals = torch.zeros_like(target)
    totals.index_add_(0, index, scaled)
    target.copy_(torch.where(totals > 0, maxima + torch.log(totals), maxima))


def _execute_parametric_log_beta(
    executor: ParametricKernelExecutor,
    log_probabilities: Tensor,
    label_log_sums: Tensor,
    cell_count: int,
) -> Tensor:
    """Execute exact beta in the log semiring."""

    log_beta = torch.full(
        (
            log_probabilities.shape[0] + 1,
            cell_count,
        ),
        float("-inf"),
        dtype=torch.float64,
        device=log_probabilities.device,
    )
    terminal = executor.terminal
    log_beta[-1][terminal] = 0.0
    program = executor.program
    applications = executor.applications
    batch = program if program is not None else applications
    if batch is None:
        raise RuntimeError("executor has no edge program")
    group_logs_by_position = _segment_logsumexp(
        label_log_sums.index_select(1, batch.group_label_ids),
        batch.group_label_lengths,
    )
    for position in range(log_probabilities.shape[0] - 1, -1, -1):
        group_logs = group_logs_by_position[position]
        if program is not None:
            from ...triton import parametric_posterior

            parametric_posterior.log_beta_step(
                program,
                executor.layout,
                log_beta[position + 1],
                log_beta[position],
                group_logs,
            )
        else:
            assert applications is not None
            application_source = applications.source_cell
            application_target = applications.target_cell
            values = log_beta[position + 1].index_select(0, application_target) + (
                group_logs.index_select(0, applications.application_group)
            )
            _scatter_logsumexp(
                log_beta[position], application_source, values
            )
    return log_beta


def _try_cooperative_parametric_beta(
    executor: ParametricKernelExecutor,
    probabilities: Tensor,
    group_sums: Tensor | None,
    beta: Tensor,
    *,
    marginal_alpha: Tensor | None,
    marginal_group_factors: Tensor | None,
) -> bool:
    """Run the bounded experimental CUDA path when its exact domain matches."""

    from ....native.cooperative_beta import (
        cooperative_beta_available,
        cooperative_beta_enabled,
        run_cooperative_beta,
    )

    if not cooperative_beta_enabled():
        return False
    program = executor.program
    if (
        program is None
        or probabilities.device.type != "cuda"
        or group_sums is None
    ):
        return False
    if not (
        probabilities.is_contiguous()
        and group_sums.is_contiguous()
        and beta.is_contiguous()
        and (marginal_alpha is None or marginal_alpha.is_contiguous())
        and (marginal_group_factors is None or marginal_group_factors.is_contiguous())
    ):
        return False
    if not cooperative_beta_available():
        return False
    applications, status = executor.cooperative_beta_applications()
    if applications is None:
        if status == "building":
            raise RuntimeError("cooperative beta application cache remained building")
        return False
    run_cooperative_beta(
        beta=beta,
        group_sums=group_sums,
        application_sources=applications.source_cells,
        application_targets=applications.target_cells,
        application_groups=applications.application_groups,
        source_alpha=marginal_alpha,
        group_factors=marginal_group_factors,
        probabilities=probabilities,
        structural_token=None,
        structural_allowed=None,
    )
    return True


def run_parametric_beta(
    executor: ParametricKernelExecutor,
    probabilities: Tensor,
    label_sums: Tensor,
    cell_count: int,
    *,
    group_sums: Tensor | None = None,
    marginal_alpha: Tensor | None = None,
    marginal_group_factors: Tensor | None = None,
) -> Tensor:
    """Execute the probability semiring used by the full chain solver."""

    beta = torch.zeros(
        (
            probabilities.shape[0] + 1,
            cell_count,
        ),
        dtype=torch.float64,
        device=probabilities.device,
    )
    terminal = executor.terminal
    beta[-1][terminal] = 1.0
    program = executor.program
    applications = executor.applications
    if _try_cooperative_parametric_beta(
        executor,
        probabilities,
        group_sums,
        beta,
        marginal_alpha=marginal_alpha,
        marginal_group_factors=marginal_group_factors,
    ):
        return beta
    if program is not None:
        from ...triton import parametric_posterior

        collect_marginals = marginal_alpha is not None
        if collect_marginals != (marginal_group_factors is not None):
            raise ValueError("marginal alpha and factors must be provided together")
        for position in range(probabilities.shape[0] - 1, -1, -1):
            position_group_sums = (
                group_sums[position]
                if group_sums is not None
                else torch.segment_reduce(
                    label_sums[position].index_select(0, program.group_label_ids),
                    "sum",
                    lengths=program.group_label_lengths,
                )
            )
            parametric_posterior.beta_step(
                program,
                executor.layout,
                beta[position + 1],
                beta[position],
                position_group_sums,
                source_alpha=(
                    None
                    if marginal_alpha is None
                    else marginal_alpha[position]
                ),
                group_factors=(
                    None
                    if marginal_group_factors is None
                    else marginal_group_factors[position]
                ),
            )
        return beta

    if applications is None:
        raise RuntimeError("CPU executor has no edge applications")
    for position in range(probabilities.shape[0] - 1, -1, -1):
        position_group_sums = (
            group_sums[position]
            if group_sums is not None
            else torch.segment_reduce(
                label_sums[position].index_select(0, applications.group_label_ids),
                "sum",
                lengths=applications.group_label_lengths,
            )
        )
        weights = position_group_sums.index_select(0, applications.application_group)
        source = applications.source_cell
        target = applications.target_cell
        contribution = beta[position + 1].index_select(0, target) * weights
        beta[position].index_add_(0, source, contribution)
    return beta


def prepare_parametric_sampling(
    executor: ParametricKernelExecutor,
    probabilities: Tensor,
    *,
    log_probabilities: Tensor | None = None,
    use_beta: bool,
    structural_actions: object | None = None,
) -> ParametricSamplingContext:
    """Reduce token labels and optionally run only the backward semiring."""

    work = prepare_work_probabilities(probabilities, executor.device)
    if structural_actions is not None:
        raise ValueError("constrained INSERT/DELETE is not supported by this package")
    if not use_beta:
        label_sums, _label_maxima, _label_tokens = reduce_parametric_labels(
            executor.reduction,
            work,
        )
        viability = (
            None
            if bool(executor.terminal.all().item())
            else _terminal_viability(executor, work, label_sums)
        )
        return ParametricSamplingContext(
            work,
            None,
            label_sums,
            None,
            None,
            None,
            viability,
            None,
        )

    if log_probabilities is None:
        raise ValueError("block-beta sampling requires log probabilities")
    log_work = prepare_work_probabilities(log_probabilities, executor.device)
    label_log_sums = reduce_parametric_log_labels(
        executor.reduction,
        log_work,
    )
    cell_count = int(executor.layout.cell_coordinates.shape[0])
    log_beta = _execute_parametric_log_beta(
        executor,
        log_work,
        label_log_sums,
        cell_count,
    )
    start = executor.start_cell
    log_partition = log_beta[0, start]
    log_mass = float(log_partition.item())
    if log_mass == -math.inf:
        raise NoAcceptingPathError("parametric kernel has zero probability mass")
    if not math.isfinite(log_mass):
        raise ValueError("parametric kernel produced an invalid log partition")
    return ParametricSamplingContext(
        work,
        log_work,
        None,
        label_log_sums,
        None,
        log_beta,
        None,
        log_partition,
    )


def _terminal_viability(
    executor: ParametricKernelExecutor,
    probabilities: Tensor,
    label_sums: Tensor,
) -> Tensor:
    """Exact boolean suffix support, without probability-valued beta."""

    length = probabilities.shape[0]
    viability = torch.zeros(
        (
            length + 1,
            executor.layout.cell_coordinates.shape[0],
        ),
        dtype=torch.float64,
        device=probabilities.device,
    )
    terminal = executor.terminal
    viability[-1, terminal] = 1.0
    program = executor.program
    applications = executor.applications
    for position in range(length - 1, -1, -1):
        if program is not None:
            from ...triton import parametric_posterior

            group_support = torch.segment_reduce(
                (label_sums[position] > 0)
                .to(dtype=torch.float64)
                .index_select(0, program.group_label_ids),
                "max",
                lengths=program.group_label_lengths,
            )
            parametric_posterior.beta_step(
                program,
                executor.layout,
                viability[position + 1],
                viability[position],
                group_support,
            )
        else:
            if applications is None:
                raise RuntimeError("CPU executor has no edge applications")
            group_support = torch.segment_reduce(
                (label_sums[position] > 0)
                .to(dtype=torch.float64)
                .index_select(0, applications.group_label_ids),
                "max",
                lengths=applications.group_label_lengths,
            )
            weights = group_support.index_select(0, applications.application_group)
            source = applications.source_cell
            target = applications.target_cell
            supported = viability[position + 1].index_select(0, target) * weights
            viability[position].index_add_(0, source, supported)
        viability[position].copy_(viability[position] > 0)
    start = executor.start_cell
    if not bool(viability[0, start].item()):
        raise NoAcceptingPathError("parametric kernel has no terminal-reaching path")
    return viability


__all__ = [
    "ParametricSamplingContext",
    "prepare_parametric_sampling",
    "prepare_work_probabilities",
    "run_parametric_beta",
]
