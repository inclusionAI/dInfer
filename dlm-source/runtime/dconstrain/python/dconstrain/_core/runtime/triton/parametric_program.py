"""Packed continuation/choice application interpreter shared by Triton semirings."""

from __future__ import annotations

import inspect
from typing import Any

import triton
import triton.language as tl

_BLOCK_SIZE = 256
_RUNTIME_SCALAR_ARGUMENTS = (
    "total_applications",
    "edge_count",
    "cell_count",
    "environment_count",
    "continuation_stride",
    "mask_stride",
)


def _jit_options(*alignment_independent: str) -> dict[str, tuple[str, ...]]:
    """Keep topology values and workspace alignment out of Triton cache keys."""

    parameters = inspect.signature(triton.jit).parameters
    options: dict[str, tuple[str, ...]] = {}
    if "do_not_specialize" in parameters:
        options["do_not_specialize"] = _RUNTIME_SCALAR_ARGUMENTS
    if "do_not_specialize_on_alignment" in parameters:
        options["do_not_specialize_on_alignment"] = alignment_independent
    return options


def _bucket_search_steps(required: int, *, floor: int) -> int:
    """Round a binary-search bound up without ever shortening the search."""

    required = max(1, required)
    if required <= floor:
        return floor
    return ((required + 3) // 4) * 4


def _bucket_choice_ops(required: int) -> int:
    """Use logarithmically many exact interpreter loop bounds."""

    if required < 0:
        raise ValueError("choice-operation count must be non-negative")
    # Zero is a meaningful specialization: schema-order programs without
    # choice operations can omit the entire environment interpreter.
    if required == 0:
        return 0
    return 1 << (required - 1).bit_length()


@triton.jit
def _lower_bound(
    keys,
    key,
    count,
    active,
    SEARCH_STEPS: tl.constexpr,
):
    low = tl.zeros(key.shape, tl.int64)
    high = tl.full(key.shape, count, tl.int64)
    for _ in range(SEARCH_STEPS):
        searching = active & (low < high)
        middle = (low + high) // 2
        value = tl.load(keys + middle, mask=searching, other=0)
        smaller = value < key
        low = tl.where(searching & smaller, middle + 1, low)
        high = tl.where(searching & ~smaller, middle, high)
    return low


@triton.jit
def _edge_for_application(
    offsets,
    linear,
    edge_count,
    active,
    SEARCH_STEPS: tl.constexpr,
):
    low = tl.zeros(linear.shape, tl.int64)
    high = tl.full(linear.shape, edge_count, tl.int64)
    for _ in range(SEARCH_STEPS):
        searching = active & (low < high)
        middle = (low + high) // 2
        edge_end = tl.load(offsets + middle + 1, mask=searching, other=0)
        completed = edge_end <= linear
        low = tl.where(searching & completed, middle + 1, low)
        high = tl.where(searching & ~completed, middle, high)
    return low


@triton.jit
def _resolve_application(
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
    EDGE_SEARCH_STEPS: tl.constexpr,
    CELL_SEARCH_STEPS: tl.constexpr,
    ENV_SEARCH_STEPS: tl.constexpr,
    MAX_CHOICE_OPS: tl.constexpr,
):
    active = linear < total_applications
    edge = _edge_for_application(
        edge_application_offsets,
        linear,
        edge_count,
        active,
        EDGE_SEARCH_STEPS,
    )
    active &= edge < edge_count
    edge_start = tl.load(edge_application_offsets + edge, mask=active, other=0)
    source_start = tl.load(edge_source_cell_start + edge, mask=active, other=0)
    source_cell = source_start + linear - edge_start
    source_continuation = tl.load(
        cell_coordinates + source_cell * 3 + 1, mask=active, other=0
    )
    source_environment = tl.load(
        cell_coordinates + source_cell * 3 + 2, mask=active, other=0
    )

    source_count = tl.load(continuation_source_count + edge, mask=active, other=0)
    in_continuation_domain = source_continuation < source_count
    guard_word_index = source_continuation // 64
    guard_bit_index = source_continuation - guard_word_index * 64
    guard_word_offset = tl.load(
        continuation_guard_word_offset + edge, mask=active, other=0
    )
    guard_word = tl.load(
        continuation_guard_words + guard_word_offset + guard_word_index,
        mask=active & in_continuation_domain,
        other=0,
    )
    active &= in_continuation_domain & (((guard_word >> guard_bit_index) & 1) != 0)
    kind = tl.load(continuation_kind + edge, mask=active, other=0)
    constant = tl.load(continuation_constant + edge, mask=active, other=-1)
    table_offset = tl.load(continuation_table_offset + edge, mask=active, other=0)
    table_target = tl.load(
        continuation_table + table_offset + source_continuation,
        mask=active & (kind == 2),
        other=-1,
    )
    target_continuation = tl.where(
        kind == 0,
        source_continuation,
        tl.where(kind == 1, constant, table_target),
    )
    active &= target_continuation >= 0

    current_environment = source_environment
    if MAX_CHOICE_OPS > 0:
        op_offset = tl.load(choice_op_offset + edge, mask=active, other=0)
        op_count = tl.load(choice_op_count + edge, mask=active, other=0)
        temporary_environment = source_environment
        alternative_valid = active
        any_alternative_valid = active & False
        for op_index in range(MAX_CHOICE_OPS):
            op_listed = active & (op_index < op_count)
            op_active = op_listed & alternative_valid
            index = op_offset + op_index
            op_kind = tl.load(choice_op_kind + index, mask=op_listed, other=0)
            op_spec = tl.load(choice_op_spec + index, mask=op_listed, other=0)
            op_field = tl.load(choice_op_field + index, mask=op_listed, other=0)
            alternative_end = tl.load(
                choice_op_alternative_end + index, mask=op_listed, other=0
            )
            step_end = tl.load(choice_op_step_end + index, mask=op_listed, other=0)
            step_commit = tl.load(
                choice_op_step_commit + index, mask=op_listed, other=0
            )

            nonempty = temporary_environment != 0
            safe_environment = tl.maximum(temporary_environment, 0)
            node_spec = tl.load(
                environment_spec + safe_environment,
                mask=op_active & nonempty,
                other=-1,
            )
            node_seen = tl.load(
                environment_seen + safe_environment,
                mask=op_active & nonempty,
                other=0,
            )
            node_parent = tl.load(
                environment_parent + safe_environment,
                mask=op_active & nonempty,
                other=0,
            )
            safe_field = tl.maximum(op_field, 0)
            field_bit = 1 << safe_field
            is_push = op_kind == 0
            is_first = op_kind == 1
            is_next = op_kind == 2
            is_select = is_first | is_next
            is_close = op_kind == 3
            matching_spec = nonempty & (node_spec == op_spec)
            select_guard = (
                matching_spec
                & tl.where(is_first, node_seen == 0, node_seen != 0)
                & ((node_seen & field_bit) == 0)
            )
            lookup_spec = tl.where(is_push, op_spec, node_spec)
            lookup_seen = tl.where(is_push, 0, node_seen | field_bit)
            lookup_parent = tl.where(is_push, temporary_environment, node_parent)
            environment_key = (
                lookup_spec * mask_stride + lookup_seen
            ) * environment_count + lookup_parent
            needs_lookup = op_active & (is_push | is_select)
            environment_position = _lower_bound(
                sorted_environment_keys,
                environment_key,
                environment_count - 1,
                needs_lookup,
                ENV_SEARCH_STEPS,
            )
            environment_in_range = environment_position < environment_count - 1
            safe_position = tl.minimum(environment_position, environment_count - 2)
            matched_key = tl.load(
                sorted_environment_keys + safe_position,
                mask=needs_lookup & environment_in_range,
                other=-1,
            )
            found_environment = environment_in_range & (matched_key == environment_key)
            lookup_target = tl.load(
                sorted_environment_ids + safe_position,
                mask=needs_lookup & found_environment,
                other=0,
            )
            required = tl.load(
                required_masks + tl.maximum(node_spec, 0),
                mask=op_active & is_close & matching_spec,
                other=0,
            )
            close_guard = matching_spec & ((node_seen & required) == required)
            op_valid = tl.where(
                is_push,
                found_environment,
                tl.where(
                    is_select,
                    select_guard & found_environment,
                    close_guard,
                ),
            )
            next_environment = tl.where(is_close, node_parent, lookup_target)
            alternative_valid &= ~op_listed | op_valid
            completed_alternative_valid = any_alternative_valid | alternative_valid
            ending_alternative = op_listed & alternative_end
            ending_step = op_listed & step_end
            active &= ~ending_step | completed_alternative_valid
            committed_environment = tl.where(
                step_commit, next_environment, current_environment
            )
            next_current_environment = tl.where(
                ending_step,
                committed_environment,
                current_environment,
            )
            temporary_environment = tl.where(
                ending_alternative,
                next_current_environment,
                tl.where(op_listed, next_environment, temporary_environment),
            )
            current_environment = next_current_environment
            any_alternative_valid = tl.where(
                ending_step,
                active & False,
                tl.where(
                    ending_alternative,
                    completed_alternative_valid,
                    any_alternative_valid,
                ),
            )
            alternative_valid = tl.where(
                ending_alternative,
                active,
                alternative_valid,
            )

    target_core = tl.load(edge_target_core + edge, mask=active, other=0)
    target_key = (
        target_core * continuation_stride + target_continuation
    ) * environment_count + current_environment
    cell_position = _lower_bound(
        sorted_cell_keys,
        target_key,
        cell_count,
        active,
        CELL_SEARCH_STEPS,
    )
    cell_in_range = cell_position < cell_count
    safe_cell_position = tl.minimum(cell_position, cell_count - 1)
    matched_cell_key = tl.load(
        sorted_cell_keys + safe_cell_position,
        mask=active & cell_in_range,
        other=-1,
    )
    target_cell = tl.load(
        sorted_cell_indices + safe_cell_position,
        mask=active & cell_in_range & (matched_cell_key == target_key),
        other=0,
    )
    active &= cell_in_range & (matched_cell_key == target_key)
    return edge, source_cell, target_cell, active


def _arguments(program: Any, layout: Any) -> tuple[Any, ...]:
    return (
        program.edge_application_offsets,
        program.edge_source_cell_start,
        program.edge_target_core,
        program.continuation_kind,
        program.continuation_source_count,
        program.continuation_guard_word_offset,
        program.continuation_guard_words,
        program.continuation_constant,
        program.continuation_table_offset,
        program.continuation_table,
        program.choice_op_offset,
        program.choice_op_count,
        program.choice_op_kind,
        program.choice_op_spec,
        program.choice_op_field,
        program.choice_op_alternative_end,
        program.choice_op_step_end,
        program.choice_op_step_commit,
        layout.cell_coordinates,
        layout.sorted_cell_keys,
        layout.sorted_cell_indices,
        layout.environment_spec,
        layout.environment_seen,
        layout.environment_parent,
        layout.sorted_environment_keys,
        layout.sorted_environment_ids,
        layout.required_masks,
    )


def _constants(program: Any, layout: Any) -> dict[str, int]:
    return {
        "total_applications": program.total_logical_applications,
        "edge_count": program.edge_count,
        "cell_count": int(layout.cell_coordinates.shape[0]),
        "environment_count": layout.environment_count,
        "continuation_stride": layout.continuation_stride,
        "mask_stride": layout.mask_stride,
        "EDGE_SEARCH_STEPS": _bucket_search_steps(
            program.edge_search_steps,
            floor=16,
        ),
        "CELL_SEARCH_STEPS": _bucket_search_steps(
            int(layout.cell_coordinates.shape[0]).bit_length() + 1,
            floor=16,
        ),
        "ENV_SEARCH_STEPS": _bucket_search_steps(
            max(1, layout.environment_count - 1).bit_length() + 1,
            floor=12,
        ),
        "MAX_CHOICE_OPS": _bucket_choice_ops(program.maximum_choice_ops),
        "BLOCK_SIZE": _BLOCK_SIZE,
    }


def _grid(program: Any) -> tuple[int]:
    return (triton.cdiv(program.total_logical_applications, _BLOCK_SIZE),)


__all__: list[str] = []
