"""Triton min-plus and loss-conditioned max-plus semantic witness kernels."""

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


def _bucket_semantic_events(required: int) -> int:
    return 1 << (max(1, required) - 1).bit_length()


@triton.jit
def _application_cut_loss(
    edge,
    source,
    valid,
    guide_source_cell,
    guide_event_count,
    guide_occurrences,
    guide_alternatives,
    guide_cut_weights,
    edge_source_cell_start,
    edge_choice_base,
    edge_choice_count,
    edge_event_offsets,
    event_choice_local,
    event_alternative_local,
    MAX_SEMANTIC_EVENTS: tl.constexpr,
):
    source_start = tl.load(
        edge_source_cell_start + edge, mask=valid, other=0
    )
    source_local = source - source_start
    choice_base = tl.load(edge_choice_base + edge, mask=valid, other=0)
    choice_count = tl.load(edge_choice_count + edge, mask=valid, other=0)
    event_start = tl.load(edge_event_offsets + edge, mask=valid, other=0)
    event_stop = tl.load(edge_event_offsets + edge + 1, mask=valid, other=0)
    still_matching = valid & (source == guide_source_cell)
    cut_loss = tl.zeros_like(source).to(tl.int32)
    for slot in range(MAX_SEMANTIC_EVENTS):
        expected = still_matching & (slot < guide_event_count)
        listed = expected & (event_start + slot < event_stop)
        event_index = event_start + slot
        choice_local = tl.load(
            event_choice_local + event_index, mask=listed, other=-1
        )
        alternative_local = tl.load(
            event_alternative_local + event_index, mask=listed, other=-1
        )
        occurrence = choice_base + source_local * choice_count + choice_local
        expected_occurrence = tl.load(guide_occurrences + slot)
        expected_alternative = tl.load(guide_alternatives + slot)
        matches = (
            listed
            & (occurrence == expected_occurrence)
            & (alternative_local == expected_alternative)
        )
        weight = tl.load(guide_cut_weights + slot)
        mismatch = expected & ~matches
        cut_loss = tl.where(mismatch & (cut_loss == 0), weight, cut_loss)
        still_matching &= matches
    return cut_loss


@triton.jit
def _filter_application(
    valid,
    source,
    cut_loss,
    application_filter,
    filter_source_cell,
):
    cut_zero = cut_loss == 0
    track = (source == filter_source_cell) & cut_zero
    selected = tl.where(
        application_filter == 0,
        True,
        tl.where(
            application_filter == 1,
            track,
            tl.where(
                application_filter == 2,
                ~track,
                tl.where(application_filter == 3, cut_zero, ~cut_zero),
            ),
        ),
    )
    return valid & selected


@triton.jit(
    **_jit_options(
        "source_loss",
        "target_loss",
        "group_maxima",
        "guide_occurrences",
        "guide_alternatives",
        "guide_cut_weights",
        "edge_choice_base",
        "edge_choice_count",
        "edge_event_offsets",
        "event_choice_local",
        "event_alternative_local",
    )
)
def _minimum_loss_kernel(
    source_loss,
    target_loss,
    group_maxima,
    guide_source_cell,
    guide_event_count,
    guide_occurrences,
    guide_alternatives,
    guide_cut_weights,
    application_filter,
    filter_source_cell,
    extra_cost,
    edge_choice_base,
    edge_choice_count,
    edge_event_offsets,
    event_choice_local,
    event_alternative_local,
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
    MAX_SEMANTIC_EVENTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    linear = (
        tl.program_id(0).to(tl.int64) * BLOCK_SIZE
        + tl.arange(0, BLOCK_SIZE).to(tl.int64)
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
    cut_loss = _application_cut_loss(
        edge,
        source,
        valid,
        guide_source_cell,
        guide_event_count,
        guide_occurrences,
        guide_alternatives,
        guide_cut_weights,
        edge_source_cell_start,
        edge_choice_base,
        edge_choice_count,
        edge_event_offsets,
        event_choice_local,
        event_alternative_local,
        MAX_SEMANTIC_EVENTS,
    )
    valid = _filter_application(
        valid,
        source,
        cut_loss,
        application_filter,
        filter_source_cell,
    )
    current = tl.load(source_loss + source, mask=valid, other=1073741824)
    maximum = tl.load(group_maxima + edge, mask=valid, other=0.0)
    supported = valid & (maximum > 0.0) & (current < 1073741824)
    tl.atomic_min(
        target_loss + target,
        current + cut_loss + extra_cost,
        mask=supported,
    )


@triton.jit
def _loss_conditioned_valid(
    edge,
    source,
    target,
    valid,
    source_loss,
    target_loss,
    guide_source_cell,
    guide_event_count,
    guide_occurrences,
    guide_alternatives,
    guide_cut_weights,
    application_filter,
    filter_source_cell,
    extra_cost,
    edge_source_cell_start,
    edge_choice_base,
    edge_choice_count,
    edge_event_offsets,
    event_choice_local,
    event_alternative_local,
    MAX_SEMANTIC_EVENTS: tl.constexpr,
):
    cut_loss = _application_cut_loss(
        edge,
        source,
        valid,
        guide_source_cell,
        guide_event_count,
        guide_occurrences,
        guide_alternatives,
        guide_cut_weights,
        edge_source_cell_start,
        edge_choice_base,
        edge_choice_count,
        edge_event_offsets,
        event_choice_local,
        event_alternative_local,
        MAX_SEMANTIC_EVENTS,
    )
    valid = _filter_application(
        valid,
        source,
        cut_loss,
        application_filter,
        filter_source_cell,
    )
    current = tl.load(source_loss + source, mask=valid, other=1073741824)
    wanted = tl.load(target_loss + target, mask=valid, other=1073741824)
    return (
        valid
        & (current < 1073741824)
        & (current + cut_loss + extra_cost == wanted)
    )


@triton.jit(
    **_jit_options(
        "source_loss",
        "target_loss",
        "source_viterbi",
        "target_viterbi",
        "group_maxima",
        "guide_occurrences",
        "guide_alternatives",
        "guide_cut_weights",
        "edge_choice_base",
        "edge_choice_count",
        "edge_event_offsets",
        "event_choice_local",
        "event_alternative_local",
    )
)
def _viterbi_max_kernel(
    source_loss,
    target_loss,
    source_viterbi,
    target_viterbi,
    group_maxima,
    guide_source_cell,
    guide_event_count,
    guide_occurrences,
    guide_alternatives,
    guide_cut_weights,
    application_filter,
    filter_source_cell,
    extra_cost,
    edge_choice_base,
    edge_choice_count,
    edge_event_offsets,
    event_choice_local,
    event_alternative_local,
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
    MAX_SEMANTIC_EVENTS: tl.constexpr,
    LOG_WEIGHTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    linear = (
        tl.program_id(0).to(tl.int64) * BLOCK_SIZE
        + tl.arange(0, BLOCK_SIZE).to(tl.int64)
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
    valid = _loss_conditioned_valid(
        edge,
        source,
        target,
        valid,
        source_loss,
        target_loss,
        guide_source_cell,
        guide_event_count,
        guide_occurrences,
        guide_alternatives,
        guide_cut_weights,
        application_filter,
        filter_source_cell,
        extra_cost,
        edge_source_cell_start,
        edge_choice_base,
        edge_choice_count,
        edge_event_offsets,
        event_choice_local,
        event_alternative_local,
        MAX_SEMANTIC_EVENTS,
    )
    source_score = tl.load(
        source_viterbi + source, mask=valid, other=-float("inf")
    )
    maximum = tl.load(group_maxima + edge, mask=valid, other=0.0)
    if LOG_WEIGHTS:
        supported_weight = maximum > -float("inf")
    else:
        supported_weight = maximum > 0.0
    supported = valid & supported_weight & (source_score > -float("inf"))
    if LOG_WEIGHTS:
        edge_score = maximum
    else:
        edge_score = tl.log(maximum)
    tl.atomic_max(
        target_viterbi + target,
        source_score + edge_score,
        mask=supported,
    )


@triton.jit(
    **_jit_options(
        "source_loss",
        "target_loss",
        "source_viterbi",
        "target_viterbi",
        "source_prefix_rank",
        "target_back_prefix_rank",
        "group_maxima",
        "guide_occurrences",
        "guide_alternatives",
        "guide_cut_weights",
        "edge_choice_base",
        "edge_choice_count",
        "edge_event_offsets",
        "event_choice_local",
        "event_alternative_local",
    )
)
def _tie_rank_kernel(
    source_loss,
    target_loss,
    source_viterbi,
    target_viterbi,
    source_prefix_rank,
    target_back_prefix_rank,
    group_maxima,
    guide_source_cell,
    guide_event_count,
    guide_occurrences,
    guide_alternatives,
    guide_cut_weights,
    application_filter,
    filter_source_cell,
    extra_cost,
    edge_choice_base,
    edge_choice_count,
    edge_event_offsets,
    event_choice_local,
    event_alternative_local,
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
    MAX_SEMANTIC_EVENTS: tl.constexpr,
    LOG_WEIGHTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    linear = (
        tl.program_id(0).to(tl.int64) * BLOCK_SIZE
        + tl.arange(0, BLOCK_SIZE).to(tl.int64)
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
    valid = _loss_conditioned_valid(
        edge,
        source,
        target,
        valid,
        source_loss,
        target_loss,
        guide_source_cell,
        guide_event_count,
        guide_occurrences,
        guide_alternatives,
        guide_cut_weights,
        application_filter,
        filter_source_cell,
        extra_cost,
        edge_source_cell_start,
        edge_choice_base,
        edge_choice_count,
        edge_event_offsets,
        event_choice_local,
        event_alternative_local,
        MAX_SEMANTIC_EVENTS,
    )
    source_score = tl.load(
        source_viterbi + source, mask=valid, other=-float("inf")
    )
    maximum = tl.load(group_maxima + edge, mask=valid, other=0.0)
    if LOG_WEIGHTS:
        edge_score = maximum
    else:
        edge_score = tl.log(maximum)
    candidate = source_score + edge_score
    target_score = tl.load(
        target_viterbi + target, mask=valid, other=-float("inf")
    )
    prefix_rank = tl.load(
        source_prefix_rank + source,
        mask=valid,
        other=9223372036854775807,
    )
    if LOG_WEIGHTS:
        supported_weight = maximum > -float("inf")
    else:
        supported_weight = maximum > 0.0
    winner = (
        valid
        & supported_weight
        & (source_score > -float("inf"))
        & (candidate == target_score)
        & (prefix_rank < 9223372036854775807)
    )
    tl.atomic_min(target_back_prefix_rank + target, prefix_rank, mask=winner)


@triton.jit(
    **_jit_options(
        "source_loss",
        "target_loss",
        "source_viterbi",
        "target_viterbi",
        "source_prefix_rank",
        "target_back_prefix_rank",
        "target_back_key",
        "group_maxima",
        "group_tokens",
        "guide_occurrences",
        "guide_alternatives",
        "guide_cut_weights",
        "edge_choice_base",
        "edge_choice_count",
        "edge_event_offsets",
        "event_choice_local",
        "event_alternative_local",
    )
)
def _tie_key_kernel(
    source_loss,
    target_loss,
    source_viterbi,
    target_viterbi,
    source_prefix_rank,
    target_back_prefix_rank,
    target_back_key,
    group_maxima,
    group_tokens,
    guide_source_cell,
    guide_event_count,
    guide_occurrences,
    guide_alternatives,
    guide_cut_weights,
    application_filter,
    filter_source_cell,
    extra_cost,
    edge_choice_base,
    edge_choice_count,
    edge_event_offsets,
    event_choice_local,
    event_alternative_local,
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
    MAX_SEMANTIC_EVENTS: tl.constexpr,
    LOG_WEIGHTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    linear = (
        tl.program_id(0).to(tl.int64) * BLOCK_SIZE
        + tl.arange(0, BLOCK_SIZE).to(tl.int64)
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
    valid = _loss_conditioned_valid(
        edge,
        source,
        target,
        valid,
        source_loss,
        target_loss,
        guide_source_cell,
        guide_event_count,
        guide_occurrences,
        guide_alternatives,
        guide_cut_weights,
        application_filter,
        filter_source_cell,
        extra_cost,
        edge_source_cell_start,
        edge_choice_base,
        edge_choice_count,
        edge_event_offsets,
        event_choice_local,
        event_alternative_local,
        MAX_SEMANTIC_EVENTS,
    )
    source_score = tl.load(
        source_viterbi + source, mask=valid, other=-float("inf")
    )
    maximum = tl.load(group_maxima + edge, mask=valid, other=0.0)
    if LOG_WEIGHTS:
        edge_score = maximum
    else:
        edge_score = tl.log(maximum)
    candidate = source_score + edge_score
    target_score = tl.load(
        target_viterbi + target, mask=valid, other=-float("inf")
    )
    token = tl.load(group_tokens + edge, mask=valid, other=-1).to(tl.int64)
    prefix_rank = tl.load(
        source_prefix_rank + source,
        mask=valid,
        other=9223372036854775807,
    )
    best_rank = tl.load(
        target_back_prefix_rank + target,
        mask=valid,
        other=9223372036854775807,
    )
    if LOG_WEIGHTS:
        supported_weight = maximum > -float("inf")
    else:
        supported_weight = maximum > 0.0
    winner = (
        valid
        & supported_weight
        & (source_score > -float("inf"))
        & (candidate == target_score)
        & (prefix_rank == best_rank)
        & (token >= 0)
    )
    packed = token * cell_count + source
    tl.atomic_min(target_back_key + target, packed, mask=winner)


def _semantic_arguments(semantic: Any) -> tuple[Any, ...]:
    return (
        semantic.edge_choice_base,
        semantic.edge_choice_count,
        semantic.edge_event_offsets,
        semantic.event_choice_local,
        semantic.event_alternative_local,
    )


def _guide_arguments(
    semantic: Any, row: Any | None, device: torch.device
) -> tuple[int, int, Tensor, Tensor, Tensor]:
    padded_length = _bucket_semantic_events(semantic.maximum_events)
    if row is None:
        empty = torch.full(
            (padded_length,), -1, dtype=torch.long, device=device
        )
        weights = torch.zeros(
            padded_length, dtype=torch.int32, device=device
        )
        return -1, 0, empty, empty, weights
    return (
        row.source_cell,
        row.event_count,
        row.occurrences,
        row.alternatives,
        row.cut_weights,
    )


def _semantic_constants(semantic: Any) -> dict[str, int]:
    return {
        "MAX_SEMANTIC_EVENTS": _bucket_semantic_events(
            semantic.maximum_events
        )
    }


def minimum_step(
    program: Any,
    layout: Any,
    semantic: Any,
    row: Any | None,
    source_loss: Tensor,
    target_loss: Tensor,
    group_maxima: Tensor,
    *,
    application_filter: int = 0,
    filter_source_cell: int = -1,
    extra_cost: int = 0,
) -> None:
    _minimum_loss_kernel[_grid(program)](
        source_loss,
        target_loss,
        group_maxima,
        *_guide_arguments(semantic, row, source_loss.device),
        application_filter,
        filter_source_cell,
        extra_cost,
        *_semantic_arguments(semantic),
        *_arguments(program, layout),
        **_constants(program, layout),
        **_semantic_constants(semantic),
        num_warps=4,
    )


def viterbi_step(
    program: Any,
    layout: Any,
    semantic: Any,
    row: Any | None,
    source_loss: Tensor,
    target_loss: Tensor,
    source_viterbi: Tensor,
    target_viterbi: Tensor,
    source_prefix_rank: Tensor,
    target_back_prefix_rank: Tensor,
    target_back_key: Tensor,
    group_maxima: Tensor,
    group_tokens: Tensor,
    *,
    application_filter: int = 0,
    filter_source_cell: int = -1,
    extra_cost: int = 0,
    log_weights: bool = False,
) -> None:
    common = (
        *_guide_arguments(semantic, row, source_loss.device),
        application_filter,
        filter_source_cell,
        extra_cost,
        *_semantic_arguments(semantic),
        *_arguments(program, layout),
    )
    constants = {
        **_constants(program, layout),
        **_semantic_constants(semantic),
        "LOG_WEIGHTS": log_weights,
    }
    _viterbi_max_kernel[_grid(program)](
        source_loss,
        target_loss,
        source_viterbi,
        target_viterbi,
        group_maxima,
        *common,
        **constants,
        num_warps=4,
    )
    _tie_rank_kernel[_grid(program)](
        source_loss,
        target_loss,
        source_viterbi,
        target_viterbi,
        source_prefix_rank,
        target_back_prefix_rank,
        group_maxima,
        *common,
        **constants,
        num_warps=4,
    )
    _tie_key_kernel[_grid(program)](
        source_loss,
        target_loss,
        source_viterbi,
        target_viterbi,
        source_prefix_rank,
        target_back_prefix_rank,
        target_back_key,
        group_maxima,
        group_tokens,
        *common,
        **constants,
        num_warps=4,
    )


__all__ = ["minimum_step", "viterbi_step"]
