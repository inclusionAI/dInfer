"""Exact posterior materialization for the parametric semiring runtime."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .parametric_chain import ParametricKernelExecutor


@dataclass(frozen=True, slots=True)
class ParametricMarginalQueryPlan:
    """Host-classified query geometry prepared before the beta pass."""

    query_tokens: Tensor
    row_indices: tuple[Tensor, ...]
    label_indices: tuple[Tensor, ...]
    device_projection: object | None = None
    invalid: Tensor | None = None


def device_queries_enabled(device) -> bool:
    return device.type == 'cuda' and os.environ.get('DCONSTRAIN_QUERY_DEVICE', '1') != '0'


def _fixed_segment_sum(values: Tensor, lengths: Tensor) -> Tensor:
    """Sum fixed ragged rows without a capture-time dynamic output shape."""

    prefix = torch.cat(
        (
            torch.zeros(
                (values.shape[0], 1),
                dtype=values.dtype,
                device=values.device,
            ),
            torch.cumsum(values, dim=1),
        ),
        dim=1,
    )
    ends = torch.cumsum(lengths, dim=0)
    starts = ends - lengths
    return prefix.index_select(1, ends) - prefix.index_select(1, starts)


def _group_factors(
    executor: ParametricKernelExecutor,
    alpha: Tensor,
    beta: Tensor,
    label_sums: Tensor,
    *,
    precomputed_group_factors: Tensor | None = None,
) -> Tensor:
    program = executor.program
    applications = executor.applications
    if program is not None:
        from ...triton import parametric_posterior

        group_factors = precomputed_group_factors
        if group_factors is not None and tuple(group_factors.shape) != (
            label_sums.shape[0],
            program.edge_count,
        ):
            raise ValueError("precomputed marginal group factors have wrong shape")
        if group_factors is None:
            group_factors = torch.zeros(
                (label_sums.shape[0], program.edge_count),
                dtype=torch.float64,
                device=label_sums.device,
            )
        if precomputed_group_factors is not None:
            return group_factors
        parametric_posterior.marginal_all_positions(
            program,
            executor.layout,
            alpha,
            beta,
            group_factors,
        )
        return group_factors

    if applications is None:
        raise RuntimeError("CPU executor has no edge applications")
    group_factors = torch.zeros(
        (
            label_sums.shape[0],
            applications.application_lengths.numel(),
        ),
        dtype=torch.float64,
        device=label_sums.device,
    )
    for position in range(label_sums.shape[0]):
        application_factors = alpha[position].index_select(
            0, applications.source_cell
        ) * beta[position + 1].index_select(
            0, applications.target_cell
        )
        group_factors[position].add_(
            torch.segment_reduce(
                application_factors,
                "sum",
                lengths=applications.application_lengths,
            )
        )
    return group_factors


def _label_factors(
    executor: ParametricKernelExecutor,
    alpha: Tensor,
    beta: Tensor,
    label_sums: Tensor,
    *,
    precomputed_group_factors: Tensor | None = None,
) -> Tensor:
    factors = torch.zeros_like(label_sums)
    group_factors = _group_factors(
        executor,
        alpha,
        beta,
        label_sums,
        precomputed_group_factors=precomputed_group_factors,
    )
    batch = executor.program if executor.program is not None else executor.applications
    if batch is None:
        raise RuntimeError("executor has no edge program")
    factors.index_add_(
        1,
        batch.group_label_ids,
        torch.repeat_interleave(
            group_factors,
            batch.group_label_lengths,
            dim=1,
            output_size=batch.group_label_ids.numel(),
        ),
    )
    return factors


def _token_marginals(
    executor: ParametricKernelExecutor,
    probabilities: Tensor,
    label_factors: Tensor,
    partition: Tensor,
) -> Tensor:
    reduction = executor.reduction
    packed = reduction.packed
    padded_factors = torch.cat(
        (
            torch.zeros(
                (probabilities.shape[0], 1),
                dtype=probabilities.dtype,
                device=probabilities.device,
            ),
            label_factors[:, : reduction.ordinary_label_count],
        ),
        dim=1,
    )
    if packed.marginal_default_labels.numel():
        base = label_factors.index_select(1, packed.marginal_default_labels).sum(dim=1)
    else:
        base = torch.zeros(
            probabilities.shape[0],
            dtype=probabilities.dtype,
            device=probabilities.device,
        )
    token_factors = torch.zeros_like(probabilities)
    ordinary_ids = packed.ordinary_token_ids
    token_factors.index_add_(
        1,
        ordinary_ids,
        base[:, None].expand(-1, ordinary_ids.numel()),
    )
    term_membership_ids = packed.marginal_term_membership_ids
    term_override_labels = packed.marginal_term_override_labels
    term_default_labels = packed.marginal_term_default_labels
    term_lengths = packed.marginal_term_lengths
    if (
        term_membership_ids is not None
        and term_override_labels is not None
        and term_default_labels is not None
        and term_lengths is not None
        and term_membership_ids.numel()
    ):
        term_corrections = padded_factors.index_select(
            1, term_override_labels
        ) - padded_factors.index_select(1, term_default_labels)
        active_corrections = _fixed_segment_sum(
            term_corrections,
            term_lengths,
        )
        membership_corrections = torch.zeros(
            (
                probabilities.shape[0],
                packed.marginal_memberships.lengths.numel(),
            ),
            dtype=probabilities.dtype,
            device=probabilities.device,
        )
        membership_corrections.index_copy_(
            1,
            term_membership_ids,
            active_corrections,
        )
        expanded_corrections = torch.repeat_interleave(
            membership_corrections,
            packed.marginal_memberships.lengths,
            dim=1,
            output_size=packed.marginal_memberships.token_ids.numel(),
        )
        token_factors.index_add_(
            1,
            packed.marginal_memberships.token_ids,
            expanded_corrections,
        )
    else:
        for token_ids, override_labels, default_labels in zip(
            packed.marginal_membership_token_ids,
            packed.marginal_membership_override_labels,
            packed.marginal_membership_default_labels,
            strict=True,
        ):
            correction = padded_factors.index_select(1, override_labels).sum(
                dim=1
            ) - padded_factors.index_select(1, default_labels).sum(dim=1)
            token_factors.index_add_(
                1,
                token_ids,
                correction[:, None].expand(-1, token_ids.numel()),
            )
    if reduction.special_token_ids.numel():
        special_factors = label_factors[:, reduction.ordinary_label_count :]
        token_factors.index_add_(
            1,
            reduction.special_token_ids,
            special_factors,
        )
    return probabilities * token_factors / partition


def materialize_parametric_marginals(
    executor: ParametricKernelExecutor,
    probabilities: Tensor,
    alpha: Tensor,
    beta: Tensor,
    label_sums: Tensor,
    partition: Tensor,
    *,
    precomputed_group_factors: Tensor | None = None,
) -> Tensor:
    """Materialize the complete exact posterior for audits and confidence."""

    label_factors = _label_factors(
        executor,
        alpha,
        beta,
        label_sums,
        precomputed_group_factors=precomputed_group_factors,
    )
    token = _token_marginals(
        executor,
        probabilities,
        label_factors,
        partition,
    )
    return token


def prepare_parametric_marginal_queries(
    executor: ParametricKernelExecutor,
    probabilities: Tensor,
    query_tokens: Tensor,
) -> ParametricMarginalQueryPlan:
    """Classify a small per-row token query before launching beta work.

    Token classification needs host token IDs.  Performing that device-to-host
    transfer inside posterior materialization splits beta and the final GPU
    reductions into two separately synchronized regions.  Prepare the compact
    row/label indices as soon as the witness is known, then let beta and the
    queried posterior execute as one uninterrupted GPU queue.
    """

    if query_tokens.ndim != 2 or query_tokens.shape[0] != probabilities.shape[0]:
        raise ValueError("marginal query tokens must have shape [length, queries]")
    if query_tokens.dtype != torch.long:
        raise TypeError("marginal query tokens must use torch.long")
    if query_tokens.device != probabilities.device:
        raise ValueError("marginal query tokens and probabilities must share a device")

    if device_queries_enabled(probabilities.device):
        from ...triton import parametric_query
        projection = parametric_query.prepare(executor, probabilities.shape[1])
        return ParametricMarginalQueryPlan(query_tokens, (), (), projection,
            torch.zeros((), dtype=torch.int32, device=probabilities.device))

    from .parametric_boolean import token_label_ids

    host_rows = tuple(
        tuple(int(token) for token in row)
        for row in query_tokens.detach().cpu().tolist()
    )
    flat_tokens = tuple(token for row in host_rows for token in row)
    if any(token < 0 or token >= probabilities.shape[1] for token in flat_tokens):
        raise ValueError("marginal query token lies outside the vocabulary")
    flat_labels = token_label_ids(executor, flat_tokens)
    query_count = int(query_tokens.shape[1])
    labels_by_row = tuple(
        flat_labels[row * query_count : (row + 1) * query_count]
        for row in range(len(host_rows))
    )
    row_indices = []
    label_indices = []
    for column in range(query_count):
        column_labels = tuple(row[column] for row in labels_by_row)
        row_ids = tuple(
            row for row, labels in enumerate(column_labels) for _label in labels
        )
        label_ids = tuple(label for labels in column_labels for label in labels)
        row_indices.append(
            torch.tensor(row_ids, dtype=torch.long, device=probabilities.device)
        )
        label_indices.append(
            torch.tensor(label_ids, dtype=torch.long, device=probabilities.device)
        )
    return ParametricMarginalQueryPlan(
        query_tokens,
        tuple(row_indices),
        tuple(label_indices),
    )


def materialize_parametric_marginal_queries(
    executor: ParametricKernelExecutor,
    probabilities: Tensor,
    alpha: Tensor,
    beta: Tensor,
    label_sums: Tensor,
    partition: Tensor,
    query_plan: ParametricMarginalQueryPlan,
    *,
    precomputed_group_factors: Tensor | None = None,
) -> Tensor:
    """Return exact posteriors for a small token query per physical row.

    Global semantic-loss decoding consumes only the selected witness token and
    the current canvas token from each posterior row.  Materializing the full
    ``H x vocabulary`` posterior for those two reads wastes both a large
    float64 allocation and a vocabulary-wide scatter/multiply.  Edge-group
    factors are already produced by the beta pass; map them only to compact
    grammar labels, classify the requested tokens, and reduce those labels
    instead of scattering across the vocabulary.
    """

    query_tokens = query_plan.query_tokens

    label_factors = _label_factors(
        executor,
        alpha,
        beta,
        label_sums,
        precomputed_group_factors=precomputed_group_factors,
    )
    if query_plan.device_projection is not None:
        from ...triton import parametric_query
        reduction = executor.reduction
        packed = reduction.packed
        padded = torch.cat((label_factors.new_zeros((probabilities.shape[0], 1)),
                            label_factors[:, :reduction.ordinary_label_count]), dim=1)
        base = (label_factors.index_select(1, packed.marginal_default_labels).sum(dim=1)
                if packed.marginal_default_labels.numel() else label_factors.new_zeros(probabilities.shape[0]))
        term_ids = packed.marginal_term_membership_ids
        if term_ids is not None and term_ids.numel():
            terms = (padded.index_select(1, packed.marginal_term_override_labels)
                     - padded.index_select(1, packed.marginal_term_default_labels))
            corrections = label_factors.new_zeros((probabilities.shape[0], packed.marginal_memberships.lengths.numel()))
            corrections.index_copy_(1, term_ids, _fixed_segment_sum(terms, packed.marginal_term_lengths))
        else:
            columns = [padded.index_select(1, overrides).sum(dim=1) - padded.index_select(1, defaults).sum(dim=1)
                       for overrides, defaults in zip(packed.marginal_membership_override_labels,
                                                      packed.marginal_membership_default_labels, strict=True)]
            corrections = torch.stack(columns, dim=1) if columns else label_factors.new_empty((probabilities.shape[0], 0))
        return parametric_query.run(probabilities, query_tokens, base, corrections, label_factors,
                                    partition, query_plan.device_projection, query_plan.invalid)
    columns = []
    for query, row_index, label_index in zip(
        query_tokens.unbind(dim=1),
        query_plan.row_indices,
        query_plan.label_indices,
        strict=True,
    ):
        factors = torch.zeros(
            probabilities.shape[0],
            dtype=label_factors.dtype,
            device=label_factors.device,
        )
        if label_index.numel():
            factors.index_add_(
                0,
                row_index,
                label_factors[row_index, label_index],
            )
        columns.append(
            probabilities.gather(1, query[:, None]).squeeze(1) * factors / partition
        )
    if not columns:
        return torch.empty(
            (probabilities.shape[0], 0),
            dtype=probabilities.dtype,
            device=probabilities.device,
        )
    return torch.stack(columns, dim=1)


__all__ = [
    "ParametricMarginalQueryPlan",
    "materialize_parametric_marginal_queries",
    "materialize_parametric_marginals",
    "prepare_parametric_marginal_queries",
]
