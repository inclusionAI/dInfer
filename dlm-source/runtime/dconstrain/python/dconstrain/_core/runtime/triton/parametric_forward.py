"""Exact alpha/Viterbi Triton kernels over packed parametric programs."""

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




@triton.jit
def _initialize_semiring_state_kernel(
    alpha,
    viterbi,
    back_token,
    back_cell,
    prefix_rank,
    total,
    cell_count,
    start,
    BLOCK_SIZE: tl.constexpr,
):
    linear = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    active = linear < total
    position = linear // cell_count
    cell = linear - position * cell_count
    initial = active & (position == 0) & (cell == start)
    tl.store(alpha + linear, tl.where(initial, 1.0, 0.0), mask=active)
    tl.store(
        viterbi + linear,
        tl.where(initial, 0.0, -float("inf")),
        mask=active,
    )
    # The direct CUDA tie reducer reuses these buffers as its prefix/token
    # and source-cell atomic-min keys before decoding them in place to the
    # final backpointer.  Initializing the complete tape here avoids one
    # sentinel-fill launch per diffusion position.
    tl.store(back_token + linear, 9223372036854775807, mask=active)
    tl.store(back_cell + linear, 9223372036854775807, mask=active)
    first_row = active & (linear < cell_count)
    tl.store(
        prefix_rank + linear,
        tl.where(linear == start, 0, 9223372036854775807),
        mask=first_row,
    )


@triton.jit
def _initialize_viterbi_state_kernel(
    viterbi,
    back_token,
    back_cell,
    prefix_rank,
    total,
    cell_count,
    start,
    BLOCK_SIZE: tl.constexpr,
):
    linear = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    active = linear < total
    position = linear // cell_count
    cell = linear - position * cell_count
    initial = active & (position == 0) & (cell == start)
    tl.store(
        viterbi + linear,
        tl.where(initial, 0.0, -float("inf")),
        mask=active,
    )
    tl.store(back_token + linear, 9223372036854775807, mask=active)
    tl.store(back_cell + linear, 9223372036854775807, mask=active)
    first_row = active & (linear < cell_count)
    tl.store(
        prefix_rank + linear,
        tl.where(linear == start, 0, 9223372036854775807),
        mask=first_row,
    )


@triton.jit
def _group_label_values_kernel(
    label_sums,
    label_maxima,
    label_tokens,
    selected_groups,
    group_label_ids,
    group_label_offsets,
    group_sums,
    group_maxima,
    group_tokens,
    label_count,
    group_count,
    BLOCK_LABELS: tl.constexpr,
):
    """Reduce one position/edge label list entirely on the device."""

    # Large schemas can exceed CUDA grid.y's 65,535-block limit. Put the
    # unbounded group axis on grid.x and the bounded horizon on grid.y.
    position = tl.program_id(1)
    selected = tl.program_id(0)
    group = tl.load(selected_groups + selected)
    ordinal = tl.arange(0, BLOCK_LABELS)
    start = tl.load(group_label_offsets + group)
    stop = tl.load(group_label_offsets + group + 1)
    active = ordinal < stop - start
    label = tl.load(
        group_label_ids + start + ordinal,
        mask=active,
        other=0,
    )
    flat_label = position * label_count + label
    sums = tl.load(label_sums + flat_label, mask=active, other=0.0)
    maxima = tl.load(
        label_maxima + flat_label,
        mask=active,
        other=-float("inf"),
    )
    maximum = tl.max(maxima, axis=0)
    tokens = tl.load(
        label_tokens + flat_label,
        mask=active,
        other=9223372036854775807,
    ).to(tl.int64)
    winning_tokens = tl.where(
        active & (maxima == maximum),
        tokens,
        9223372036854775807,
    )
    output = position * group_count + group
    tl.store(group_sums + output, tl.sum(sums, axis=0))
    tl.store(group_maxima + output, maximum)
    tl.store(group_tokens + output, tl.min(winning_tokens, axis=0))


@triton.jit
def _group_label_maxima_kernel(
    label_maxima,
    label_tokens,
    selected_groups,
    group_label_ids,
    group_label_offsets,
    group_maxima,
    group_tokens,
    label_count,
    group_count,
    BLOCK_LABELS: tl.constexpr,
):
    """Reduce edge groups without materializing probability sums."""

    position = tl.program_id(1)
    selected = tl.program_id(0)
    group = tl.load(selected_groups + selected)
    ordinal = tl.arange(0, BLOCK_LABELS)
    start = tl.load(group_label_offsets + group)
    stop = tl.load(group_label_offsets + group + 1)
    active = ordinal < stop - start
    label = tl.load(group_label_ids + start + ordinal, mask=active, other=0)
    flat_label = position * label_count + label
    maxima = tl.load(
        label_maxima + flat_label,
        mask=active,
        other=-float("inf"),
    )
    maximum = tl.max(maxima, axis=0)
    tokens = tl.load(
        label_tokens + flat_label,
        mask=active,
        other=9223372036854775807,
    ).to(tl.int64)
    winner = tl.min(
        tl.where(
            active & (maxima == maximum),
            tokens,
            9223372036854775807,
        ),
        axis=0,
    )
    output = position * group_count + group
    tl.store(group_maxima + output, maximum)
    tl.store(group_tokens + output, winner)


@triton.jit
def _group_label_sums_kernel(
    label_sums,
    selected_groups,
    group_label_ids,
    group_label_offsets,
    group_sums,
    label_count,
    group_count,
    BLOCK_LABELS: tl.constexpr,
):
    """Reduce edge-group mass without max/argmax work."""

    position = tl.program_id(1)
    selected = tl.program_id(0)
    group = tl.load(selected_groups + selected)
    ordinal = tl.arange(0, BLOCK_LABELS)
    start = tl.load(group_label_offsets + group)
    stop = tl.load(group_label_offsets + group + 1)
    active = ordinal < stop - start
    label = tl.load(group_label_ids + start + ordinal, mask=active, other=0)
    values = tl.load(
        label_sums + position * label_count + label,
        mask=active,
        other=0.0,
    )
    tl.store(
        group_sums + position * group_count + group,
        tl.sum(values, axis=0),
    )


@triton.jit(
    **_jit_options(
        "source_alpha",
        "source_viterbi",
        "target_alpha",
        "target_viterbi",
        "group_sums",
        "group_maxima",
    )
)
def _alpha_viterbi_kernel(
    source_alpha,
    source_viterbi,
    target_alpha,
    target_viterbi,
    group_sums,
    group_maxima,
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
    WITH_VITERBI: tl.constexpr,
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
    weight = tl.load(group_sums + edge, mask=valid, other=0.0)
    tl.atomic_add(target_alpha + target, alpha * weight, mask=valid)
    if WITH_VITERBI:
        source_score = tl.load(source_viterbi + source, mask=valid, other=-float("inf"))
        maximum = tl.load(group_maxima + edge, mask=valid, other=0.0)
        score_valid = valid & (maximum > 0.0) & (source_score > -float("inf"))
        tl.atomic_max(
            target_viterbi + target,
            source_score + tl.log(maximum),
            mask=score_valid,
        )


@triton.jit(
    **_jit_options(
        "source_viterbi",
        "target_viterbi",
        "group_maxima",
    )
)
def _viterbi_kernel(
    source_viterbi,
    target_viterbi,
    group_maxima,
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
    LOG_WEIGHTS: tl.constexpr,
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
    source_score = tl.load(source_viterbi + source, mask=valid, other=-float("inf"))
    maximum = tl.load(group_maxima + edge, mask=valid, other=0.0)
    if LOG_WEIGHTS:
        score_valid = valid & (maximum > -float("inf")) & (source_score > -float("inf"))
        candidate = source_score + maximum
    else:
        score_valid = valid & (maximum > 0.0) & (source_score > -float("inf"))
        candidate = source_score + tl.log(maximum)
    tl.atomic_max(
        target_viterbi + target,
        candidate,
        mask=score_valid,
    )


@triton.jit(
    **_jit_options(
        "source_viterbi",
        "target_viterbi",
        "source_prefix_rank",
        "target_back_key",
        "group_maxima",
        "group_tokens",
    )
)
def _tie_prefix_token_key_kernel(
    source_viterbi,
    target_viterbi,
    source_prefix_rank,
    target_back_key,
    group_maxima,
    group_tokens,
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
    vocabulary_size,
    EDGE_SEARCH_STEPS: tl.constexpr,
    CELL_SEARCH_STEPS: tl.constexpr,
    ENV_SEARCH_STEPS: tl.constexpr,
    MAX_CHOICE_OPS: tl.constexpr,
    LOG_WEIGHTS: tl.constexpr,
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
    source_score = tl.load(source_viterbi + source, mask=valid, other=-float("inf"))
    maximum = tl.load(group_maxima + edge, mask=valid, other=0.0)
    if LOG_WEIGHTS:
        candidate = source_score + maximum
        weight_valid = maximum > -float("inf")
    else:
        candidate = source_score + tl.log(maximum)
        weight_valid = maximum > 0.0
    target_score = tl.load(target_viterbi + target, mask=valid, other=-float("inf"))
    token = tl.load(group_tokens + edge, mask=valid, other=-1).to(tl.int64)
    prefix_rank = tl.load(
        source_prefix_rank + source,
        mask=valid,
        other=9223372036854775807,
    )
    winner = (
        valid
        & weight_valid
        & (source_score > -float("inf"))
        & (candidate == target_score)
        & (prefix_rank < 9223372036854775807)
        & (token >= 0)
    )
    # Source-cell cardinality can make a single packed
    # (prefix-rank, token, source-cell) key exceed uint64 for large augmented
    # structural state spaces.  Reduce the first two lexicographic components
    # here and the source cell in a second pass after this reduction settles.
    prefix_token = prefix_rank * vocabulary_size + token
    tl.atomic_min(target_back_key + target, prefix_token, mask=winner)


@triton.jit(
    **_jit_options(
        "source_viterbi",
        "target_viterbi",
        "source_prefix_rank",
        "target_back_key",
        "target_back_cell",
        "group_maxima",
        "group_tokens",
    )
)
def _tie_source_cell_kernel(
    source_viterbi,
    target_viterbi,
    source_prefix_rank,
    target_back_key,
    target_back_cell,
    group_maxima,
    group_tokens,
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
    vocabulary_size,
    source_cell_offset,
    EDGE_SEARCH_STEPS: tl.constexpr,
    CELL_SEARCH_STEPS: tl.constexpr,
    ENV_SEARCH_STEPS: tl.constexpr,
    MAX_CHOICE_OPS: tl.constexpr,
    LOG_WEIGHTS: tl.constexpr,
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
    source_score = tl.load(source_viterbi + source, mask=valid, other=-float("inf"))
    maximum = tl.load(group_maxima + edge, mask=valid, other=0.0)
    if LOG_WEIGHTS:
        candidate = source_score + maximum
        weight_valid = maximum > -float("inf")
    else:
        candidate = source_score + tl.log(maximum)
        weight_valid = maximum > 0.0
    target_score = tl.load(target_viterbi + target, mask=valid, other=-float("inf"))
    token = tl.load(group_tokens + edge, mask=valid, other=-1).to(tl.int64)
    prefix_rank = tl.load(
        source_prefix_rank + source,
        mask=valid,
        other=9223372036854775807,
    )
    chosen_prefix_token = tl.load(
        target_back_key + target,
        mask=valid,
        other=9223372036854775807,
    )
    prefix_token = prefix_rank * vocabulary_size + token
    winner = (
        valid
        & weight_valid
        & (source_score > -float("inf"))
        & (candidate == target_score)
        & (prefix_rank < 9223372036854775807)
        & (token >= 0)
        & (prefix_token == chosen_prefix_token)
    )
    global_source = (source + source_cell_offset).to(tl.int64)
    tl.atomic_min(target_back_cell + target, global_source, mask=winner)


@triton.jit(
    **_jit_options(
        "source_viterbi",
        "target_viterbi",
        "source_prefix_rank",
        "target_back_key",
        "group_maxima",
        "group_tokens",
    )
)
def _tie_packed_key_kernel(
    source_viterbi,
    target_viterbi,
    source_prefix_rank,
    target_back_key,
    group_maxima,
    group_tokens,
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
    vocabulary_size,
    tie_cell_count,
    source_cell_offset,
    EDGE_SEARCH_STEPS: tl.constexpr,
    CELL_SEARCH_STEPS: tl.constexpr,
    ENV_SEARCH_STEPS: tl.constexpr,
    MAX_CHOICE_OPS: tl.constexpr,
    LOG_WEIGHTS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Reduce the complete (prefix, token, source) tie key in one edge scan."""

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
    source_score = tl.load(source_viterbi + source, mask=valid, other=-float("inf"))
    maximum = tl.load(group_maxima + edge, mask=valid, other=0.0)
    if LOG_WEIGHTS:
        candidate = source_score + maximum
        weight_valid = maximum > -float("inf")
    else:
        candidate = source_score + tl.log(maximum)
        weight_valid = maximum > 0.0
    target_score = tl.load(target_viterbi + target, mask=valid, other=-float("inf"))
    token = tl.load(group_tokens + edge, mask=valid, other=-1).to(tl.int64)
    prefix_rank = tl.load(
        source_prefix_rank + source,
        mask=valid,
        other=9223372036854775807,
    )
    winner = (
        valid
        & weight_valid
        & (source_score > -float("inf"))
        & (candidate == target_score)
        & (prefix_rank < 9223372036854775807)
        & (token >= 0)
    )
    global_source = (source + source_cell_offset).to(tl.int64)
    prefix_token = prefix_rank * vocabulary_size + token
    packed = prefix_token * tie_cell_count + global_source
    tl.atomic_min(target_back_key + target, packed, mask=winner)


@triton.jit
def _decode_packed_tie_kernel(
    target_back_key,
    target_back_prefix_rank,
    target_back_token,
    target_back_cell,
    count,
    vocabulary_size,
    tie_cell_count,
    BLOCK_SIZE: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    active = index < count
    sentinel = 9223372036854775807
    packed = tl.load(target_back_key + index, mask=active, other=sentinel)
    valid = active & (packed != sentinel)
    source = packed % tie_cell_count
    prefix_token = packed // tie_cell_count
    token = prefix_token % vocabulary_size
    prefix_rank = prefix_token // vocabulary_size
    tl.store(
        target_back_prefix_rank + index,
        tl.where(valid, prefix_rank, sentinel),
        mask=active,
    )
    tl.store(target_back_token + index, tl.where(valid, token, -1), mask=active)
    tl.store(target_back_cell + index, tl.where(valid, source, -1), mask=active)


@triton.jit
def _decode_prefix_token_tie_kernel(
    target_back_key,
    target_back_prefix_rank,
    target_back_token,
    target_back_cell,
    count,
    vocabulary_size,
    BLOCK_SIZE: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(
        tl.int64
    )
    active = index < count
    sentinel = 9223372036854775807
    ordered = tl.load(target_back_key + index, mask=active, other=sentinel)
    source = tl.load(target_back_cell + index, mask=active, other=sentinel)
    valid = active & (ordered != sentinel) & (source != sentinel)
    token = ordered % vocabulary_size
    prefix_rank = ordered // vocabulary_size
    tl.store(
        target_back_prefix_rank + index,
        tl.where(valid, prefix_rank, sentinel),
        mask=active,
    )
    tl.store(target_back_token + index, tl.where(valid, token, -1), mask=active)
    tl.store(
        target_back_cell + index,
        tl.where(valid, source, -1),
        mask=active,
    )


def alpha_viterbi_step(
    program: Any,
    layout: Any,
    source_alpha: Tensor,
    source_viterbi: Tensor,
    target_alpha: Tensor,
    target_viterbi: Tensor,
    group_sums: Tensor,
    group_maxima: Tensor,
) -> None:
    _alpha_viterbi_kernel[_grid(program)](
        source_alpha,
        source_viterbi,
        target_alpha,
        target_viterbi,
        group_sums,
        group_maxima,
        *_arguments(program, layout),
        **_constants(program, layout),
        WITH_VITERBI=True,
        num_warps=4,
    )


def alpha_step(
    program: Any,
    layout: Any,
    source_alpha: Tensor,
    target_alpha: Tensor,
    group_sums: Tensor,
) -> None:
    """Advance only the probability forward semiring."""

    _alpha_viterbi_kernel[_grid(program)](
        source_alpha,
        source_alpha,
        target_alpha,
        target_alpha,
        group_sums,
        group_sums,
        *_arguments(program, layout),
        **_constants(program, layout),
        WITH_VITERBI=False,
        num_warps=4,
    )


def viterbi_step(
    program: Any,
    layout: Any,
    source_viterbi: Tensor,
    target_viterbi: Tensor,
    group_maxima: Tensor,
    *,
    log_weights: bool = False,
) -> None:
    """Advance only the max-plus semiring."""

    _viterbi_kernel[_grid(program)](
        source_viterbi,
        target_viterbi,
        group_maxima,
        *_arguments(program, layout),
        **_constants(program, layout),
        LOG_WEIGHTS=log_weights,
        num_warps=4,
    )


def initialize_semiring_state(
    alpha: Tensor,
    viterbi: Tensor,
    back_token: Tensor,
    back_cell: Tensor,
    prefix_rank: Tensor,
    *,
    start: int,
) -> None:
    """Initialize all semiring buffers in one CUDA launch."""

    if alpha.ndim != 2 or viterbi.shape != alpha.shape:
        raise ValueError("alpha and Viterbi buffers must share shape")
    if back_token.shape != alpha.shape or back_cell.shape != alpha.shape:
        raise ValueError("backpointer buffers must match semiring state")
    if prefix_rank.shape != (alpha.shape[1],):
        raise ValueError("prefix-rank buffer must match the cell axis")
    if not 0 <= start < alpha.shape[1]:
        raise ValueError("semiring start cell is outside the state vector")
    total = int(alpha.numel())
    block = 256
    _initialize_semiring_state_kernel[(triton.cdiv(total, block),)](
        alpha,
        viterbi,
        back_token,
        back_cell,
        prefix_rank,
        total,
        int(alpha.shape[1]),
        start,
        BLOCK_SIZE=block,
        num_warps=4,
    )


def initialize_viterbi_state(
    viterbi: Tensor,
    back_token: Tensor,
    back_cell: Tensor,
    prefix_rank: Tensor,
    *,
    start: int,
) -> None:
    """Initialize max-plus and backpointer buffers without alpha."""

    if viterbi.ndim != 2:
        raise ValueError("Viterbi buffer must have shape [length + 1, cells]")
    if back_token.shape != viterbi.shape or back_cell.shape != viterbi.shape:
        raise ValueError("backpointer buffers must match Viterbi state")
    if prefix_rank.shape != (viterbi.shape[1],):
        raise ValueError("prefix-rank buffer must match the cell axis")
    if not 0 <= start < viterbi.shape[1]:
        raise ValueError("Viterbi start cell is outside the state vector")
    total = int(viterbi.numel())
    block = 256
    _initialize_viterbi_state_kernel[(triton.cdiv(total, block),)](
        viterbi,
        back_token,
        back_cell,
        prefix_rank,
        total,
        int(viterbi.shape[1]),
        start,
        BLOCK_SIZE=block,
        num_warps=4,
    )


def group_label_values(
    program: Any,
    label_sums: Tensor,
    label_maxima: Tensor,
    label_tokens: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Reduce all edge-label groups with one two-dimensional Triton launch."""

    if label_sums.ndim != 2:
        raise ValueError("Triton group reduction requires [length, labels]")
    if label_maxima.shape != label_sums.shape or label_tokens.shape != label_sums.shape:
        raise ValueError("label tensors must share shape")
    shape = (int(label_sums.shape[0]), program.edge_count)
    sums = torch.empty(shape, dtype=label_sums.dtype, device=label_sums.device)
    maxima = torch.empty_like(sums)
    tokens = torch.empty(shape, dtype=torch.long, device=label_sums.device)
    for block, start, stop in program.group_label_buckets:
        if block <= 0 or block > 65536:
            raise ValueError("edge label group exceeds Triton reduction capacity")
        selected = program.group_label_bucket_ids[start:stop]
        _group_label_values_kernel[(stop - start, shape[0])](
            label_sums,
            label_maxima,
            label_tokens,
            selected,
            program.group_label_ids,
            program.group_label_offsets,
            sums,
            maxima,
            tokens,
            int(label_sums.shape[1]),
            program.edge_count,
            BLOCK_LABELS=block,
            num_warps=min(8, max(1, block // 256)),
        )
    return sums, maxima, tokens


def group_label_maxima(
    program: Any,
    label_maxima: Tensor,
    label_tokens: Tensor,
    *,
    output_maxima: Tensor | None = None,
    output_tokens: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Reduce all edge-label groups using only max and stable argmax."""

    if label_maxima.ndim != 2 or label_tokens.shape != label_maxima.shape:
        raise ValueError("label maxima/tokens must share shape [length, labels]")
    shape = (int(label_maxima.shape[0]), program.edge_count)
    maxima = (
        torch.empty(shape, dtype=label_maxima.dtype, device=label_maxima.device)
        if output_maxima is None
        else output_maxima
    )
    tokens = (
        torch.empty(shape, dtype=torch.long, device=label_maxima.device)
        if output_tokens is None
        else output_tokens
    )
    if (
        maxima.shape != shape
        or not maxima.is_floating_point()
        or maxima.device != label_maxima.device
        or not maxima.is_contiguous()
        or tokens.shape != shape
        or tokens.dtype != torch.long
        or tokens.device != label_maxima.device
        or not tokens.is_contiguous()
    ):
        raise ValueError("group-max output workspace is incompatible")
    for block, start, stop in program.group_label_buckets:
        if block <= 0 or block > 65536:
            raise ValueError("edge label group exceeds Triton reduction capacity")
        selected = program.group_label_bucket_ids[start:stop]
        _group_label_maxima_kernel[(stop - start, shape[0])](
            label_maxima,
            label_tokens,
            selected,
            program.group_label_ids,
            program.group_label_offsets,
            maxima,
            tokens,
            int(label_maxima.shape[1]),
            program.edge_count,
            BLOCK_LABELS=block,
            num_warps=min(8, max(1, block // 256)),
        )
    return maxima, tokens


def group_label_sums(
    program: Any,
    label_sums: Tensor,
) -> Tensor:
    """Reduce all edge-label groups without max-plus evidence."""

    if label_sums.ndim != 2:
        raise ValueError("label sums must have shape [length, labels]")
    shape = (int(label_sums.shape[0]), program.edge_count)
    sums = torch.empty(shape, dtype=label_sums.dtype, device=label_sums.device)
    for block, start, stop in program.group_label_buckets:
        if block <= 0 or block > 65536:
            raise ValueError("edge label group exceeds Triton reduction capacity")
        selected = program.group_label_bucket_ids[start:stop]
        _group_label_sums_kernel[(stop - start, shape[0])](
            label_sums,
            selected,
            program.group_label_ids,
            program.group_label_offsets,
            sums,
            int(label_sums.shape[1]),
            program.edge_count,
            BLOCK_LABELS=block,
            num_warps=min(8, max(1, block // 256)),
        )
    return sums




def viterbi_tie_accumulate(
    program: Any,
    layout: Any,
    source_viterbi: Tensor,
    target_viterbi: Tensor,
    source_prefix_rank: Tensor,
    target_back_key: Tensor,
    group_maxima: Tensor,
    group_tokens: Tensor,
    *,
    vocabulary_size: int,
    maximum_prefix_rank: int,
    tie_cell_count: int,
    source_cell_offset: int = 0,
    log_weights: bool = False,
) -> None:
    """Accumulate the winning prefix-rank/token key for each target."""

    if target_back_key.dtype != torch.long:
        raise TypeError("Viterbi prefix/token tie keys must use int64")
    if (
        source_cell_offset < 0
        or source_cell_offset + int(source_viterbi.numel()) > tie_cell_count
    ):
        raise ValueError("source layer is outside the tie-cell domain")
    maximum_extended = maximum_prefix_rank * vocabulary_size + vocabulary_size - 1
    if maximum_extended >= torch.iinfo(torch.long).max:
        raise OverflowError("Viterbi prefix/token tie key exceeds int64")
    arguments = _arguments(program, layout)
    constants = _constants(program, layout)
    _tie_prefix_token_key_kernel[_grid(program)](
        source_viterbi,
        target_viterbi,
        source_prefix_rank,
        target_back_key,
        group_maxima,
        group_tokens,
        *arguments,
        vocabulary_size=vocabulary_size,
        **constants,
        LOG_WEIGHTS=log_weights,
        num_warps=4,
    )


def viterbi_tie_source_accumulate(
    program: Any,
    layout: Any,
    source_viterbi: Tensor,
    target_viterbi: Tensor,
    source_prefix_rank: Tensor,
    target_back_key: Tensor,
    target_back_cell: Tensor,
    group_maxima: Tensor,
    group_tokens: Tensor,
    *,
    vocabulary_size: int,
    tie_cell_count: int,
    source_cell_offset: int = 0,
    log_weights: bool = False,
) -> None:
    """Resolve the source-cell tie after prefix rank and token are final."""

    if target_back_key.dtype != torch.long or target_back_cell.dtype != torch.long:
        raise TypeError("Viterbi tie keys and source cells must use int64")
    if (
        source_cell_offset < 0
        or source_cell_offset + int(source_viterbi.numel()) > tie_cell_count
    ):
        raise ValueError("source layer is outside the tie-cell domain")
    arguments = _arguments(program, layout)
    constants = _constants(program, layout)
    _tie_source_cell_kernel[_grid(program)](
        source_viterbi,
        target_viterbi,
        source_prefix_rank,
        target_back_key,
        target_back_cell,
        group_maxima,
        group_tokens,
        *arguments,
        vocabulary_size=vocabulary_size,
        source_cell_offset=source_cell_offset,
        **constants,
        LOG_WEIGHTS=log_weights,
        num_warps=4,
    )


def can_pack_viterbi_ties(
    *,
    maximum_prefix_rank: int,
    vocabulary_size: int,
    tie_cell_count: int,
) -> bool:
    """Whether the exact lexicographic tie tuple fits one signed int64 key."""

    if maximum_prefix_rank < 0 or vocabulary_size <= 0 or tie_cell_count <= 0:
        return False
    maximum_prefix_token = maximum_prefix_rank * vocabulary_size + vocabulary_size - 1
    maximum_key = maximum_prefix_token * tie_cell_count + tie_cell_count - 1
    return maximum_key < torch.iinfo(torch.long).max


def viterbi_packed_tie_accumulate(
    program: Any,
    layout: Any,
    source_viterbi: Tensor,
    target_viterbi: Tensor,
    source_prefix_rank: Tensor,
    target_back_key: Tensor,
    group_maxima: Tensor,
    group_tokens: Tensor,
    *,
    vocabulary_size: int,
    maximum_prefix_rank: int,
    tie_cell_count: int,
    source_cell_offset: int = 0,
    log_weights: bool = False,
) -> None:
    """Resolve all three stable tie components in one ordinary edge scan."""

    if not can_pack_viterbi_ties(
        maximum_prefix_rank=maximum_prefix_rank,
        vocabulary_size=vocabulary_size,
        tie_cell_count=tie_cell_count,
    ):
        raise OverflowError("packed Viterbi tie key exceeds int64")
    if (
        source_cell_offset < 0
        or source_cell_offset + int(source_viterbi.numel()) > tie_cell_count
    ):
        raise ValueError("source layer is outside the packed tie-cell domain")
    _tie_packed_key_kernel[_grid(program)](
        source_viterbi,
        target_viterbi,
        source_prefix_rank,
        target_back_key,
        group_maxima,
        group_tokens,
        *_arguments(program, layout),
        vocabulary_size=vocabulary_size,
        tie_cell_count=tie_cell_count,
        source_cell_offset=source_cell_offset,
        **_constants(program, layout),
        LOG_WEIGHTS=log_weights,
        num_warps=4,
    )


def decode_viterbi_packed_ties(
    target_back_key: Tensor,
    target_back_prefix_rank: Tensor,
    target_back_token: Tensor,
    target_back_cell: Tensor,
    *,
    vocabulary_size: int,
    tie_cell_count: int,
) -> None:
    """Decode one overflow-checked packed lexicographic tie key."""

    block_size = 256
    count = int(target_back_key.numel())
    _decode_packed_tie_kernel[(triton.cdiv(count, block_size),)](
        target_back_key,
        target_back_prefix_rank,
        target_back_token,
        target_back_cell,
        count,
        vocabulary_size,
        tie_cell_count,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )


def decode_viterbi_ties(
    target_back_key: Tensor,
    target_back_prefix_rank: Tensor,
    target_back_token: Tensor,
    target_back_cell: Tensor,
    *,
    vocabulary_size: int,
) -> None:
    """Decode accumulated prefix/token keys and source-cell winners."""

    block_size = 256
    count = int(target_back_key.numel())
    _decode_prefix_token_tie_kernel[(triton.cdiv(count, block_size),)](
        target_back_key,
        target_back_prefix_rank,
        target_back_token,
        target_back_cell,
        count,
        vocabulary_size,
        BLOCK_SIZE=block_size,
        num_warps=4,
    )


def decode_backpointers(
    back_key: Tensor,
    *,
    cell_count: int,
) -> tuple[Tensor, Tensor]:
    sentinel = torch.iinfo(torch.long).max
    valid = back_key != sentinel
    token = torch.where(valid, back_key // cell_count, -1)
    cell = torch.where(valid, back_key % cell_count, -1)
    return token, cell


__all__ = [
    "alpha_step",
    "alpha_viterbi_step",
    "can_pack_viterbi_ties",
    "decode_backpointers",
    "decode_viterbi_packed_ties",
    "decode_viterbi_ties",
    "group_label_maxima",
    "group_label_sums",
    "group_label_values",
    "initialize_semiring_state",
    "initialize_viterbi_state",
    "viterbi_packed_tie_accumulate",
    "viterbi_step",
    "viterbi_tie_accumulate",
    "viterbi_tie_source_accumulate",
]
