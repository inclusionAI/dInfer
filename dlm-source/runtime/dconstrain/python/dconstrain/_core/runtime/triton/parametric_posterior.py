"""Exact beta and marginal Triton kernels over packed parametric programs."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor

from .parametric_program import (
    _arguments,
    _constants,
    _grid,
    _jit_options,
    _resolve_application,
)


@triton.jit(
    **_jit_options(
        "application_sources",
        "application_targets",
        "application_groups",
    )
)
def _materialize_applications_kernel(
    application_sources,
    application_targets,
    application_groups,
    edge_application_offsets,
    edge_source_cell_start,
    edge_target_core,
    continuation_kind,
    continuation_source_count,
    continuation_guard_word_offset,
    continuation_guard_words,
    continuation_constant,
    continuation_table_offset,
    continuation_table,
    choice_op_offset,
    choice_op_count,
    choice_op_kind,
    choice_op_spec,
    choice_op_field,
    choice_op_alternative_end,
    choice_op_step_end,
    choice_op_step_commit,
    cell_coordinates,
    sorted_cell_keys,
    sorted_cell_indices,
    environment_spec,
    environment_seen,
    environment_parent,
    sorted_environment_keys,
    sorted_environment_ids,
    required_masks,
    total_applications,
    edge_count,
    cell_count,
    environment_count,
    continuation_stride,
    mask_stride,
    EDGE_SEARCH_STEPS: tl.constexpr,
    CELL_SEARCH_STEPS: tl.constexpr,
    ENV_SEARCH_STEPS: tl.constexpr,
    MAX_CHOICE_OPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    linear = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    edge, source, target, valid = _resolve_application(
        linear,
        total_applications,
        edge_application_offsets,
        edge_source_cell_start,
        edge_target_core,
        continuation_kind,
        continuation_source_count,
        continuation_guard_word_offset,
        continuation_guard_words,
        continuation_constant,
        continuation_table_offset,
        continuation_table,
        choice_op_offset,
        choice_op_count,
        choice_op_kind,
        choice_op_spec,
        choice_op_field,
        choice_op_alternative_end,
        choice_op_step_end,
        choice_op_step_commit,
        cell_coordinates,
        sorted_cell_keys,
        sorted_cell_indices,
        environment_spec,
        environment_seen,
        environment_parent,
        sorted_environment_keys,
        sorted_environment_ids,
        required_masks,
        edge_count,
        cell_count,
        environment_count,
        continuation_stride,
        mask_stride,
        EDGE_SEARCH_STEPS,
        CELL_SEARCH_STEPS,
        ENV_SEARCH_STEPS,
        MAX_CHOICE_OPS,
    )
    in_bounds = linear < total_applications
    tl.store(
        application_sources + linear,
        tl.where(valid, source, -1).to(tl.int32),
        mask=in_bounds,
    )
    tl.store(
        application_targets + linear,
        tl.where(valid, target, -1).to(tl.int32),
        mask=in_bounds,
    )
    tl.store(
        application_groups + linear,
        tl.where(valid, edge, -1).to(tl.int32),
        mask=in_bounds,
    )


@triton.jit
def _unpack_boolean_group_rows_kernel(
    packed_rows,
    row_slots,
    wildcard_rows,
    output,
    GROUP_COUNT: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    group = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    row = tl.program_id(1)
    valid = group < GROUP_COUNT
    slot = tl.load(row_slots + row).to(tl.int64)
    byte = tl.load(
        packed_rows + slot * ROW_BYTES + group // 8,
        mask=valid,
        other=0,
    ).to(tl.int32)
    wildcard = tl.load(wildcard_rows + row) != 0
    value = wildcard | (((byte >> (group % 8)) & 1) != 0)
    tl.store(output + row * GROUP_COUNT + group, value != 0, mask=valid)


@triton.jit(
    **_jit_options(
        "target_beta",
        "source_beta",
        "group_sums",
        "source_alpha",
        "group_factors",
    )
)
def _beta_kernel(
    target_beta,
    source_beta,
    group_sums,
    source_alpha,
    group_factors,
    edge_application_offsets,
    edge_source_cell_start,
    edge_target_core,
    continuation_kind,
    continuation_source_count,
    continuation_guard_word_offset,
    continuation_guard_words,
    continuation_constant,
    continuation_table_offset,
    continuation_table,
    choice_op_offset,
    choice_op_count,
    choice_op_kind,
    choice_op_spec,
    choice_op_field,
    choice_op_alternative_end,
    choice_op_step_end,
    choice_op_step_commit,
    cell_coordinates,
    sorted_cell_keys,
    sorted_cell_indices,
    environment_spec,
    environment_seen,
    environment_parent,
    sorted_environment_keys,
    sorted_environment_ids,
    required_masks,
    total_applications,
    edge_count,
    cell_count,
    environment_count,
    continuation_stride,
    mask_stride,
    EDGE_SEARCH_STEPS: tl.constexpr,
    CELL_SEARCH_STEPS: tl.constexpr,
    ENV_SEARCH_STEPS: tl.constexpr,
    MAX_CHOICE_OPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COLLECT_MARGINALS: tl.constexpr,
):
    linear = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    edge, source, target, valid = _resolve_application(
        linear,
        total_applications,
        edge_application_offsets,
        edge_source_cell_start,
        edge_target_core,
        continuation_kind,
        continuation_source_count,
        continuation_guard_word_offset,
        continuation_guard_words,
        continuation_constant,
        continuation_table_offset,
        continuation_table,
        choice_op_offset,
        choice_op_count,
        choice_op_kind,
        choice_op_spec,
        choice_op_field,
        choice_op_alternative_end,
        choice_op_step_end,
        choice_op_step_commit,
        cell_coordinates,
        sorted_cell_keys,
        sorted_cell_indices,
        environment_spec,
        environment_seen,
        environment_parent,
        sorted_environment_keys,
        sorted_environment_ids,
        required_masks,
        edge_count,
        cell_count,
        environment_count,
        continuation_stride,
        mask_stride,
        EDGE_SEARCH_STEPS,
        CELL_SEARCH_STEPS,
        ENV_SEARCH_STEPS,
        MAX_CHOICE_OPS,
    )
    beta = tl.load(target_beta + target, mask=valid, other=0.0)
    weight = tl.load(group_sums + edge, mask=valid, other=0.0)
    tl.atomic_add(source_beta + source, beta * weight, mask=valid)
    if COLLECT_MARGINALS:
        alpha = tl.load(source_alpha + source, mask=valid, other=0.0)
        tl.atomic_add(group_factors + edge, alpha * beta, mask=valid)


@triton.jit(
    **_jit_options(
        "target_viability",
        "source_viability",
        "group_support",
    )
)
def _boolean_beta_kernel(
    target_viability,
    source_viability,
    group_support,
    edge_application_offsets,
    edge_source_cell_start,
    edge_target_core,
    continuation_kind,
    continuation_source_count,
    continuation_guard_word_offset,
    continuation_guard_words,
    continuation_constant,
    continuation_table_offset,
    continuation_table,
    choice_op_offset,
    choice_op_count,
    choice_op_kind,
    choice_op_spec,
    choice_op_field,
    choice_op_alternative_end,
    choice_op_step_end,
    choice_op_step_commit,
    cell_coordinates,
    sorted_cell_keys,
    sorted_cell_indices,
    environment_spec,
    environment_seen,
    environment_parent,
    sorted_environment_keys,
    sorted_environment_ids,
    required_masks,
    total_applications,
    edge_count,
    cell_count,
    environment_count,
    continuation_stride,
    mask_stride,
    EDGE_SEARCH_STEPS: tl.constexpr,
    CELL_SEARCH_STEPS: tl.constexpr,
    ENV_SEARCH_STEPS: tl.constexpr,
    MAX_CHOICE_OPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    linear = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    edge, source, target, valid = _resolve_application(
        linear,
        total_applications,
        edge_application_offsets,
        edge_source_cell_start,
        edge_target_core,
        continuation_kind,
        continuation_source_count,
        continuation_guard_word_offset,
        continuation_guard_words,
        continuation_constant,
        continuation_table_offset,
        continuation_table,
        choice_op_offset,
        choice_op_count,
        choice_op_kind,
        choice_op_spec,
        choice_op_field,
        choice_op_alternative_end,
        choice_op_step_end,
        choice_op_step_commit,
        cell_coordinates,
        sorted_cell_keys,
        sorted_cell_indices,
        environment_spec,
        environment_seen,
        environment_parent,
        sorted_environment_keys,
        sorted_environment_ids,
        required_masks,
        edge_count,
        cell_count,
        environment_count,
        continuation_stride,
        mask_stride,
        EDGE_SEARCH_STEPS,
        CELL_SEARCH_STEPS,
        ENV_SEARCH_STEPS,
        MAX_CHOICE_OPS,
    )
    suffix = tl.load(target_viability + target, mask=valid, other=0)
    supported = tl.load(group_support + edge, mask=valid, other=0)
    contribution = (suffix != 0) & (supported != 0)
    tl.atomic_max(
        source_viability + source,
        contribution.to(tl.int32),
        mask=valid,
    )


@triton.jit(
    **_jit_options(
        "target_log_beta",
        "source_max",
        "group_log_sums",
    )
)
def _log_beta_max_kernel(
    target_log_beta,
    source_max,
    group_log_sums,
    edge_application_offsets,
    edge_source_cell_start,
    edge_target_core,
    continuation_kind,
    continuation_source_count,
    continuation_guard_word_offset,
    continuation_guard_words,
    continuation_constant,
    continuation_table_offset,
    continuation_table,
    choice_op_offset,
    choice_op_count,
    choice_op_kind,
    choice_op_spec,
    choice_op_field,
    choice_op_alternative_end,
    choice_op_step_end,
    choice_op_step_commit,
    cell_coordinates,
    sorted_cell_keys,
    sorted_cell_indices,
    environment_spec,
    environment_seen,
    environment_parent,
    sorted_environment_keys,
    sorted_environment_ids,
    required_masks,
    total_applications,
    edge_count,
    cell_count,
    environment_count,
    continuation_stride,
    mask_stride,
    EDGE_SEARCH_STEPS: tl.constexpr,
    CELL_SEARCH_STEPS: tl.constexpr,
    ENV_SEARCH_STEPS: tl.constexpr,
    MAX_CHOICE_OPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    linear = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    edge, source, target, valid = _resolve_application(
        linear,
        total_applications,
        edge_application_offsets,
        edge_source_cell_start,
        edge_target_core,
        continuation_kind,
        continuation_source_count,
        continuation_guard_word_offset,
        continuation_guard_words,
        continuation_constant,
        continuation_table_offset,
        continuation_table,
        choice_op_offset,
        choice_op_count,
        choice_op_kind,
        choice_op_spec,
        choice_op_field,
        choice_op_alternative_end,
        choice_op_step_end,
        choice_op_step_commit,
        cell_coordinates,
        sorted_cell_keys,
        sorted_cell_indices,
        environment_spec,
        environment_seen,
        environment_parent,
        sorted_environment_keys,
        sorted_environment_ids,
        required_masks,
        edge_count,
        cell_count,
        environment_count,
        continuation_stride,
        mask_stride,
        EDGE_SEARCH_STEPS,
        CELL_SEARCH_STEPS,
        ENV_SEARCH_STEPS,
        MAX_CHOICE_OPS,
    )
    target_value = tl.load(target_log_beta + target, mask=valid, other=-float("inf"))
    edge_value = tl.load(group_log_sums + edge, mask=valid, other=-float("inf"))
    contribution = target_value + edge_value
    tl.atomic_max(source_max + source, contribution, mask=valid)


@triton.jit(
    **_jit_options(
        "target_log_beta",
        "source_max",
        "source_sum",
        "group_log_sums",
    )
)
def _log_beta_sum_kernel(
    target_log_beta,
    source_max,
    source_sum,
    group_log_sums,
    edge_application_offsets,
    edge_source_cell_start,
    edge_target_core,
    continuation_kind,
    continuation_source_count,
    continuation_guard_word_offset,
    continuation_guard_words,
    continuation_constant,
    continuation_table_offset,
    continuation_table,
    choice_op_offset,
    choice_op_count,
    choice_op_kind,
    choice_op_spec,
    choice_op_field,
    choice_op_alternative_end,
    choice_op_step_end,
    choice_op_step_commit,
    cell_coordinates,
    sorted_cell_keys,
    sorted_cell_indices,
    environment_spec,
    environment_seen,
    environment_parent,
    sorted_environment_keys,
    sorted_environment_ids,
    required_masks,
    total_applications,
    edge_count,
    cell_count,
    environment_count,
    continuation_stride,
    mask_stride,
    EDGE_SEARCH_STEPS: tl.constexpr,
    CELL_SEARCH_STEPS: tl.constexpr,
    ENV_SEARCH_STEPS: tl.constexpr,
    MAX_CHOICE_OPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    linear = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    edge, source, target, valid = _resolve_application(
        linear,
        total_applications,
        edge_application_offsets,
        edge_source_cell_start,
        edge_target_core,
        continuation_kind,
        continuation_source_count,
        continuation_guard_word_offset,
        continuation_guard_words,
        continuation_constant,
        continuation_table_offset,
        continuation_table,
        choice_op_offset,
        choice_op_count,
        choice_op_kind,
        choice_op_spec,
        choice_op_field,
        choice_op_alternative_end,
        choice_op_step_end,
        choice_op_step_commit,
        cell_coordinates,
        sorted_cell_keys,
        sorted_cell_indices,
        environment_spec,
        environment_seen,
        environment_parent,
        sorted_environment_keys,
        sorted_environment_ids,
        required_masks,
        edge_count,
        cell_count,
        environment_count,
        continuation_stride,
        mask_stride,
        EDGE_SEARCH_STEPS,
        CELL_SEARCH_STEPS,
        ENV_SEARCH_STEPS,
        MAX_CHOICE_OPS,
    )
    target_value = tl.load(target_log_beta + target, mask=valid, other=-float("inf"))
    edge_value = tl.load(group_log_sums + edge, mask=valid, other=-float("inf"))
    maximum = tl.load(source_max + source, mask=valid, other=-float("inf"))
    contribution = target_value + edge_value
    finite = valid & (contribution != -float("inf")) & (maximum != -float("inf"))
    tl.atomic_add(
        source_sum + source,
        tl.exp(contribution - maximum),
        mask=finite,
    )


@triton.jit(
    **_jit_options(
        "source_alpha",
        "target_beta",
        "group_factors",
    )
)
def _marginal_kernel(
    source_alpha,
    target_beta,
    group_factors,
    edge_application_offsets,
    edge_source_cell_start,
    edge_target_core,
    continuation_kind,
    continuation_source_count,
    continuation_guard_word_offset,
    continuation_guard_words,
    continuation_constant,
    continuation_table_offset,
    continuation_table,
    choice_op_offset,
    choice_op_count,
    choice_op_kind,
    choice_op_spec,
    choice_op_field,
    choice_op_alternative_end,
    choice_op_step_end,
    choice_op_step_commit,
    cell_coordinates,
    sorted_cell_keys,
    sorted_cell_indices,
    environment_spec,
    environment_seen,
    environment_parent,
    sorted_environment_keys,
    sorted_environment_ids,
    required_masks,
    total_applications,
    edge_count,
    cell_count,
    environment_count,
    continuation_stride,
    mask_stride,
    EDGE_SEARCH_STEPS: tl.constexpr,
    CELL_SEARCH_STEPS: tl.constexpr,
    ENV_SEARCH_STEPS: tl.constexpr,
    MAX_CHOICE_OPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    linear = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    edge, source, target, valid = _resolve_application(
        linear,
        total_applications,
        edge_application_offsets,
        edge_source_cell_start,
        edge_target_core,
        continuation_kind,
        continuation_source_count,
        continuation_guard_word_offset,
        continuation_guard_words,
        continuation_constant,
        continuation_table_offset,
        continuation_table,
        choice_op_offset,
        choice_op_count,
        choice_op_kind,
        choice_op_spec,
        choice_op_field,
        choice_op_alternative_end,
        choice_op_step_end,
        choice_op_step_commit,
        cell_coordinates,
        sorted_cell_keys,
        sorted_cell_indices,
        environment_spec,
        environment_seen,
        environment_parent,
        sorted_environment_keys,
        sorted_environment_ids,
        required_masks,
        edge_count,
        cell_count,
        environment_count,
        continuation_stride,
        mask_stride,
        EDGE_SEARCH_STEPS,
        CELL_SEARCH_STEPS,
        ENV_SEARCH_STEPS,
        MAX_CHOICE_OPS,
    )
    alpha = tl.load(source_alpha + source, mask=valid, other=0.0)
    beta = tl.load(target_beta + target, mask=valid, other=0.0)
    tl.atomic_add(group_factors + edge, alpha * beta, mask=valid)


@triton.jit(
    **_jit_options(
        "alpha",
        "beta",
        "group_factors",
    )
)
def _marginal_all_positions_kernel(
    alpha,
    beta,
    group_factors,
    edge_application_offsets,
    edge_source_cell_start,
    edge_target_core,
    continuation_kind,
    continuation_source_count,
    continuation_guard_word_offset,
    continuation_guard_words,
    continuation_constant,
    continuation_table_offset,
    continuation_table,
    choice_op_offset,
    choice_op_count,
    choice_op_kind,
    choice_op_spec,
    choice_op_field,
    choice_op_alternative_end,
    choice_op_step_end,
    choice_op_step_commit,
    cell_coordinates,
    sorted_cell_keys,
    sorted_cell_indices,
    environment_spec,
    environment_seen,
    environment_parent,
    sorted_environment_keys,
    sorted_environment_ids,
    required_masks,
    total_applications,
    edge_count,
    cell_count,
    environment_count,
    continuation_stride,
    mask_stride,
    length,
    EDGE_SEARCH_STEPS: tl.constexpr,
    CELL_SEARCH_STEPS: tl.constexpr,
    ENV_SEARCH_STEPS: tl.constexpr,
    MAX_CHOICE_OPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    linear = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    position = tl.program_id(1)
    edge, source, target, valid = _resolve_application(
        linear,
        total_applications,
        edge_application_offsets,
        edge_source_cell_start,
        edge_target_core,
        continuation_kind,
        continuation_source_count,
        continuation_guard_word_offset,
        continuation_guard_words,
        continuation_constant,
        continuation_table_offset,
        continuation_table,
        choice_op_offset,
        choice_op_count,
        choice_op_kind,
        choice_op_spec,
        choice_op_field,
        choice_op_alternative_end,
        choice_op_step_end,
        choice_op_step_commit,
        cell_coordinates,
        sorted_cell_keys,
        sorted_cell_indices,
        environment_spec,
        environment_seen,
        environment_parent,
        sorted_environment_keys,
        sorted_environment_ids,
        required_masks,
        edge_count,
        cell_count,
        environment_count,
        continuation_stride,
        mask_stride,
        EDGE_SEARCH_STEPS,
        CELL_SEARCH_STEPS,
        ENV_SEARCH_STEPS,
        MAX_CHOICE_OPS,
    )
    source_offset = position * cell_count
    target_offset = (position + 1) * cell_count
    alpha_value = tl.load(
        alpha + source_offset + source,
        mask=valid,
        other=0.0,
    )
    beta_value = tl.load(
        beta + target_offset + target,
        mask=valid,
        other=0.0,
    )
    tl.atomic_add(
        group_factors + position * edge_count + edge,
        alpha_value * beta_value,
        mask=valid & (position < length),
    )


def unpack_boolean_group_rows(
    packed_rows: Tensor,
    row_slots: Tensor,
    wildcard_rows: Tensor,
    output: Tensor,
) -> None:
    """Expand selected uint8 rows and wildcard overrides in one CUDA launch."""

    if packed_rows.dtype != torch.uint8 or packed_rows.ndim != 2:
        raise TypeError("packed Boolean group rows must be a uint8 matrix")
    if row_slots.dtype != torch.long or row_slots.ndim != 1:
        raise TypeError("Boolean group row slots must be a one-dimensional long tensor")
    if wildcard_rows.dtype != torch.bool or wildcard_rows.ndim != 1:
        raise TypeError("Boolean wildcard rows must be a one-dimensional bool tensor")
    if output.dtype != torch.bool or output.ndim != 2:
        raise TypeError("Boolean group output must be a bool matrix")
    if output.shape[0] != row_slots.numel() or output.shape[0] != wildcard_rows.numel():
        raise ValueError("Boolean group rows and output height differ")
    group_count = int(output.shape[1])
    row_bytes = (group_count + 7) // 8
    if int(packed_rows.shape[1]) != row_bytes:
        raise ValueError("packed Boolean row width differs from the group count")
    if not (
        packed_rows.device == row_slots.device == wildcard_rows.device == output.device
        and output.device.type == "cuda"
    ):
        raise ValueError("Boolean group unpack requires one CUDA device")
    block_size = 256
    _unpack_boolean_group_rows_kernel[
        (triton.cdiv(group_count, block_size), int(output.shape[0]))
    ](
        packed_rows,
        row_slots,
        wildcard_rows,
        output,
        GROUP_COUNT=group_count,
        ROW_BYTES=row_bytes,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )


def beta_step(
    program: Any,
    layout: Any,
    target_beta: Tensor,
    source_beta: Tensor,
    group_sums: Tensor,
    *,
    source_alpha: Tensor | None = None,
    group_factors: Tensor | None = None,
) -> None:
    collect_marginals = source_alpha is not None
    if collect_marginals != (group_factors is not None):
        raise ValueError("source_alpha and group_factors must be provided together")
    _beta_kernel[_grid(program)](
        target_beta,
        source_beta,
        group_sums,
        source_beta if source_alpha is None else source_alpha,
        source_beta if group_factors is None else group_factors,
        *_arguments(program, layout),
        **_constants(program, layout),
        COLLECT_MARGINALS=collect_marginals,
        num_warps=4,
    )


def materialize_applications(
    program: Any,
    layout: Any,
) -> tuple[Tensor, Tensor, Tensor]:
    """Resolve the immutable sparse application table in one CUDA launch."""

    application_count = int(program.total_logical_applications)
    cell_count = int(layout.cell_coordinates.shape[0])
    if application_count >= 1 << 31 or cell_count >= 1 << 31:
        raise OverflowError("cooperative beta application geometry exceeds int32")
    device = layout.cell_coordinates.device
    sources = torch.empty(application_count, dtype=torch.int32, device=device)
    targets = torch.empty_like(sources)
    groups = torch.empty_like(sources)
    _materialize_applications_kernel[_grid(program)](
        sources,
        targets,
        groups,
        *_arguments(program, layout),
        **_constants(program, layout),
        num_warps=4,
    )
    return sources, targets, groups


def boolean_beta_step(
    program: Any,
    layout: Any,
    target_viability: Tensor,
    source_viability: Tensor,
    group_support: Tensor,
) -> None:
    """Apply one exact Boolean backward step using int32 atomic OR/max."""

    _boolean_beta_kernel[_grid(program)](
        target_viability,
        source_viability,
        group_support,
        *_arguments(program, layout),
        **_constants(program, layout),
        num_warps=4,
    )


def log_beta_step(
    program: Any,
    layout: Any,
    target_log_beta: Tensor,
    source_log_beta: Tensor,
    group_log_sums: Tensor,
) -> None:
    """Apply one exact log-semiring beta step without probability underflow."""

    source_max = source_log_beta
    source_max.fill_(float("-inf"))
    _log_beta_max_kernel[_grid(program)](
        target_log_beta,
        source_max,
        group_log_sums,
        *_arguments(program, layout),
        **_constants(program, layout),
        num_warps=4,
    )
    source_sum = source_log_beta.new_zeros(source_log_beta.shape)
    _log_beta_sum_kernel[_grid(program)](
        target_log_beta,
        source_max,
        source_sum,
        group_log_sums,
        *_arguments(program, layout),
        **_constants(program, layout),
        num_warps=4,
    )
    source_log_beta.copy_(
        torch.where(
            source_sum > 0,
            source_max + torch.log(source_sum),
            source_max,
        )
    )


def marginal_step(
    program: Any,
    layout: Any,
    source_alpha: Tensor,
    target_beta: Tensor,
    group_factors: Tensor,
) -> None:
    _marginal_kernel[_grid(program)](
        source_alpha,
        target_beta,
        group_factors,
        *_arguments(program, layout),
        **_constants(program, layout),
        num_warps=4,
    )


def marginal_all_positions(
    program: Any,
    layout: Any,
    alpha: Tensor,
    beta: Tensor,
    group_factors: Tensor,
) -> None:
    """Accumulate all position factors in one launch."""

    length = int(group_factors.shape[0])
    application_grid = _grid(program)[0]
    _marginal_all_positions_kernel[(application_grid, length)](
        alpha,
        beta,
        group_factors,
        *_arguments(program, layout),
        length=length,
        **_constants(program, layout),
        num_warps=4,
    )


__all__ = [
    "beta_step",
    "boolean_beta_step",
    "log_beta_step",
    "marginal_all_positions",
    "marginal_step",
]
