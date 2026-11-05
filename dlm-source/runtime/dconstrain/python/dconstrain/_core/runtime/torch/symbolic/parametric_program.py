"""Packed device program for continuation-parametric semiring execution.

The layout stores one row per grammar edge plus the immutable coordinate and
choice-environment tables.  It deliberately does not materialize
``edge x source-cell`` applications; Triton interprets the programs directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ....compiler.identity import StructuralKey, structural_key
from ....protocols.kimi.parametric_kernel import (
    PackedParametricKimiEntries,
    ParametricKimiKernel,
)
from .parametric import (
    CompactParametricTopologyHostIndex,
    build_compact_parametric_topology_host_index,
)
from .parametric_reduction import ParametricReductionLayout

_CHOICE_OP_KIND = {
    "push": 0,
    "select_first": 1,
    "select_next": 2,
    "close": 3,
}
_CONTINUATION_KIND = {"identity": 0, "constant": 1, "table": 2}

_DEVICE_INT64_FIELDS = (
    "edge_source_cell_start",
    "edge_application_offsets",
    "edge_target_core",
    "continuation_source_count",
    "continuation_guard_word_offset",
    "continuation_guard_words",
    "continuation_constant",
    "continuation_table_offset",
    "continuation_table",
    "choice_op_offset",
    "choice_op_count",
    "choice_op_spec",
    "choice_op_field",
    "group_label_offsets",
    "group_label_lengths",
    "group_label_bucket_ids",
)
_DEVICE_INT8_FIELDS = (
    "continuation_kind",
    "choice_op_kind",
)
_DEVICE_BOOL_FIELDS = (
    "choice_op_alternative_end",
    "choice_op_step_end",
    "choice_op_step_commit",
)
_DEVICE_BYTE_FIELDS = (*_DEVICE_INT8_FIELDS, *_DEVICE_BOOL_FIELDS)


def _signed_word(value: int) -> int:
    value &= (1 << 64) - 1
    return value if value < (1 << 63) else value - (1 << 64)


@dataclass(frozen=True, slots=True)
class PackedParametricProgram:
    """Device-resident edge programs without application-pair expansion."""

    edge_source_cell_start: Tensor
    edge_application_offsets: Tensor
    edge_target_core: Tensor
    continuation_kind: Tensor
    continuation_source_count: Tensor
    continuation_guard_word_offset: Tensor
    continuation_guard_words: Tensor
    continuation_constant: Tensor
    continuation_table_offset: Tensor
    continuation_table: Tensor
    choice_op_offset: Tensor
    choice_op_count: Tensor
    choice_op_kind: Tensor
    choice_op_spec: Tensor
    choice_op_field: Tensor
    choice_op_alternative_end: Tensor
    choice_op_step_end: Tensor
    choice_op_step_commit: Tensor
    group_label_ids: Tensor
    group_label_offsets: Tensor
    group_label_lengths: Tensor
    group_label_bucket_ids: Tensor
    group_label_buckets: tuple[tuple[int, int, int], ...]
    total_logical_applications: int
    maximum_choice_ops: int
    maximum_group_labels: int

    @property
    def edge_count(self) -> int:
        return int(self.edge_source_cell_start.numel())

    @property
    def edge_search_steps(self) -> int:
        return max(1, self.edge_count.bit_length() + 1)


@dataclass(frozen=True, slots=True)
class PackedParametricProgramHostPlan:
    """Immutable CPU edge geometry ready for a thin device bind."""

    edge_source_cell_start: np.ndarray
    edge_application_offsets: np.ndarray
    edge_target_core: np.ndarray
    continuation_kind: np.ndarray
    continuation_source_count: np.ndarray
    continuation_guard_word_offset: np.ndarray
    continuation_guard_words: np.ndarray
    continuation_constant: np.ndarray
    continuation_table_offset: np.ndarray
    continuation_table: np.ndarray
    choice_op_offset: np.ndarray
    choice_op_count: np.ndarray
    choice_op_kind: np.ndarray
    choice_op_spec: np.ndarray
    choice_op_field: np.ndarray
    choice_op_alternative_end: np.ndarray
    choice_op_step_end: np.ndarray
    choice_op_step_commit: np.ndarray
    group_label_ids_host: tuple[int, ...]
    group_label_offsets: np.ndarray
    group_label_lengths: np.ndarray
    group_label_bucket_ids: np.ndarray
    group_label_buckets: tuple[tuple[int, int, int], ...]
    total_logical_applications: int
    maximum_choice_ops: int
    maximum_group_labels: int
    identity: StructuralKey
    resident_bytes: int
    device_controls: np.ndarray
    device_int64_controls: np.ndarray
    device_byte_controls: np.ndarray
    device_control_offsets: tuple[tuple[str, int, int], ...]


@dataclass(frozen=True, slots=True)
class PackedParametricProgramBaseHostPlan:
    """Start-independent edge-program recipes for compact reroot projections.

    The base stores each continuation and choice template once.  It is not an
    executable universal program: it contains no source-cell offsets,
    application offsets, active edge list, token-label IDs, or bucket layout.
    A concrete H view must select its active source cores and repack only the
    templates referenced by that compact topology before device binding.
    """

    continuation_kind: np.ndarray
    continuation_source_count: np.ndarray
    continuation_guard_offsets: np.ndarray
    continuation_guard_words: np.ndarray
    continuation_constant: np.ndarray
    continuation_table_offsets: np.ndarray
    continuation_table: np.ndarray
    choice_op_offsets: np.ndarray
    choice_op_kind: np.ndarray
    choice_op_spec: np.ndarray
    choice_op_field: np.ndarray
    choice_op_alternative_end: np.ndarray
    choice_op_step_end: np.ndarray
    choice_op_step_commit: np.ndarray
    core_count: int
    edge_count: int
    continuation_program_count: int
    choice_effect_count: int
    identity: StructuralKey
    resident_bytes: int

    def __post_init__(self) -> None:
        arrays = (
            self.continuation_kind,
            self.continuation_source_count,
            self.continuation_guard_offsets,
            self.continuation_guard_words,
            self.continuation_constant,
            self.continuation_table_offsets,
            self.continuation_table,
            self.choice_op_offsets,
            self.choice_op_kind,
            self.choice_op_spec,
            self.choice_op_field,
            self.choice_op_alternative_end,
            self.choice_op_step_end,
            self.choice_op_step_commit,
        )
        if any(array.ndim != 1 or not array.flags.c_contiguous for array in arrays):
            raise ValueError("packed program-base arrays must be contiguous vectors")
        if self.continuation_kind.size != self.continuation_program_count:
            raise ValueError("packed program-base continuation count differs")
        if self.continuation_source_count.size != self.continuation_program_count:
            raise ValueError("packed program-base continuation sources differ")
        if self.continuation_constant.size != self.continuation_program_count:
            raise ValueError("packed program-base continuation constants differ")
        if self.continuation_guard_offsets.size != self.continuation_program_count + 1:
            raise ValueError("packed program-base guard offsets differ")
        if self.continuation_table_offsets.size != self.continuation_program_count + 1:
            raise ValueError("packed program-base table offsets differ")
        if self.choice_op_offsets.size != self.choice_effect_count + 1:
            raise ValueError("packed program-base choice offsets differ")
        if (
            int(self.continuation_guard_offsets[-1])
            != self.continuation_guard_words.size
        ):
            raise ValueError("packed program-base guard payload differs")
        if int(self.continuation_table_offsets[-1]) != self.continuation_table.size:
            raise ValueError("packed program-base continuation payload differs")
        if int(self.choice_op_offsets[-1]) != self.choice_op_kind.size:
            raise ValueError("packed program-base choice payload differs")
        if not all(
            array.size == self.choice_op_kind.size
            for array in (
                self.choice_op_spec,
                self.choice_op_field,
                self.choice_op_alternative_end,
                self.choice_op_step_end,
                self.choice_op_step_commit,
            )
        ):
            raise ValueError("packed program-base choice columns differ")
        for array in arrays:
            array.setflags(write=False)


def _host_array(values: list[int] | list[bool], dtype: np.dtype[Any]) -> np.ndarray:
    return np.asarray(values, dtype=dtype)


def _pack_device_controls(
    arrays: dict[str, np.ndarray],
) -> tuple[
    dict[str, np.ndarray],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[tuple[str, int, int], ...],
]:
    """Pack program columns into one aligned immutable H2D buffer.

    The public host-plan fields remain typed NumPy views, so this changes only
    storage and upload granularity.  The int64 prefix is naturally aligned and
    the byte controls occupy the tail, allowing device binding to issue one
    allocation and one H2D instead of one transfer per dtype family.
    """

    unknown = set(arrays) - set((*_DEVICE_INT64_FIELDS, *_DEVICE_BYTE_FIELDS))
    if unknown:
        raise ValueError(f"unclassified device program columns: {sorted(unknown)}")
    offsets: list[tuple[str, int, int]] = []
    int64_count = sum(int(arrays[name].size) for name in _DEVICE_INT64_FIELDS)
    byte_count = sum(int(arrays[name].size) for name in _DEVICE_BYTE_FIELDS)
    packed = np.empty(
        int64_count * np.dtype(np.int64).itemsize + byte_count,
        dtype=np.uint8,
    )
    packed_int64 = packed[: int64_count * np.dtype(np.int64).itemsize].view(np.int64)
    cursor = 0
    views: dict[str, np.ndarray] = {}
    for name in _DEVICE_INT64_FIELDS:
        values = arrays[name]
        stop = cursor + int(values.size)
        packed_int64[cursor:stop] = values
        views[name] = packed_int64[cursor:stop]
        offsets.append((name, cursor, stop))
        cursor = stop

    packed_bytes = packed[int64_count * np.dtype(np.int64).itemsize :].view(np.int8)
    cursor = 0
    for name in _DEVICE_BYTE_FIELDS:
        values = arrays[name]
        stop = cursor + int(values.size)
        packed_bytes[cursor:stop].view(np.uint8)[:] = values.view(np.uint8)
        view = packed_bytes[cursor:stop]
        if name in _DEVICE_BOOL_FIELDS:
            view = view.view(np.bool_)
        views[name] = view
        offsets.append((name, cursor, stop))
        cursor = stop

    # Child views retain independent write flags when their owner is frozen.
    # They are also referenced by exact structural cache keys.
    for view in views.values():
        view.setflags(write=False)
    packed.setflags(write=False)
    packed_int64.setflags(write=False)
    packed_bytes.setflags(write=False)
    return views, packed, packed_int64, packed_bytes, tuple(offsets)


def prepare_packed_parametric_program_base_host_plan(
    entries: PackedParametricKimiEntries,
) -> PackedParametricProgramBaseHostPlan:
    """Pack unique program recipes without selecting any start or active edge."""

    continuation_kind: list[int] = []
    continuation_source_count: list[int] = []
    continuation_guard_offsets = [0]
    continuation_guard_words: list[int] = []
    continuation_constant: list[int] = []
    continuation_table_offsets = [0]
    continuation_table: list[int] = []
    for continuation in entries.continuation_programs:
        continuation_kind.append(_CONTINUATION_KIND[continuation.kind])
        continuation_source_count.append(continuation.source_count)
        word_count = max(1, (continuation.source_count + 63) // 64)
        continuation_guard_words.extend(
            _signed_word(continuation.source_guard_bits >> (64 * word_index))
            for word_index in range(word_count)
        )
        continuation_guard_offsets.append(len(continuation_guard_words))
        continuation_constant.append(continuation.target_constant)
        continuation_table.extend(continuation.target_table)
        continuation_table_offsets.append(len(continuation_table))

    choice_op_offsets = [0]
    choice_op_kind: list[int] = []
    choice_op_spec: list[int] = []
    choice_op_field: list[int] = []
    choice_op_alternative_end: list[bool] = []
    choice_op_step_end: list[bool] = []
    choice_op_step_commit: list[bool] = []
    for effect in entries.choice_effects:
        for step in effect.steps:
            for program_index, program in enumerate(step.programs):
                for op_index, op in enumerate(program.ops):
                    choice_op_kind.append(_CHOICE_OP_KIND[op.kind])
                    choice_op_spec.append(op.spec_id)
                    choice_op_field.append(op.field_index)
                    alternative_end = op_index + 1 == len(program.ops)
                    step_end = alternative_end and program_index + 1 == len(
                        step.programs
                    )
                    choice_op_alternative_end.append(alternative_end)
                    choice_op_step_end.append(step_end)
                    choice_op_step_commit.append(step_end and step.commit)
        choice_op_offsets.append(len(choice_op_kind))

    arrays = {
        "continuation_kind": _host_array(continuation_kind, np.dtype(np.int8)),
        "continuation_source_count": _host_array(
            continuation_source_count, np.dtype(np.int64)
        ),
        "continuation_guard_offsets": _host_array(
            continuation_guard_offsets, np.dtype(np.int64)
        ),
        "continuation_guard_words": _host_array(
            continuation_guard_words, np.dtype(np.int64)
        ),
        "continuation_constant": _host_array(continuation_constant, np.dtype(np.int64)),
        "continuation_table_offsets": _host_array(
            continuation_table_offsets, np.dtype(np.int64)
        ),
        "continuation_table": _host_array(continuation_table, np.dtype(np.int64)),
        "choice_op_offsets": _host_array(choice_op_offsets, np.dtype(np.int64)),
        "choice_op_kind": _host_array(choice_op_kind, np.dtype(np.int8)),
        "choice_op_spec": _host_array(choice_op_spec, np.dtype(np.int64)),
        "choice_op_field": _host_array(choice_op_field, np.dtype(np.int64)),
        "choice_op_alternative_end": _host_array(
            choice_op_alternative_end, np.dtype(np.bool_)
        ),
        "choice_op_step_end": _host_array(choice_op_step_end, np.dtype(np.bool_)),
        "choice_op_step_commit": _host_array(choice_op_step_commit, np.dtype(np.bool_)),
    }
    identity = structural_key(
        "parametric-program-base-v3",
        tuple(arrays.items()),
        entries.edge_offsets,
        entries.edge_target_core_ids,
        entries.edge_continuation_program_ids,
        entries.edge_choice_effect_ids,
    )
    return PackedParametricProgramBaseHostPlan(
        **arrays,
        core_count=len(entries),
        edge_count=entries.metrics.edge_count,
        continuation_program_count=len(entries.continuation_programs),
        choice_effect_count=len(entries.choice_effects),
        identity=identity,
        resident_bytes=sum(array.nbytes for array in arrays.values()),
    )


def _project_ragged_indices(
    offsets: np.ndarray,
    selected_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build one reusable gather for ordered ragged rows."""

    starts = offsets[selected_rows]
    lengths = offsets[selected_rows + 1] - starts
    projected_offsets = np.empty(selected_rows.size + 1, dtype=np.int64)
    projected_offsets[0] = 0
    np.cumsum(lengths, out=projected_offsets[1:])
    if not projected_offsets[-1]:
        indices = np.empty(0, dtype=np.int64)
    else:
        row_starts = np.repeat(starts, lengths)
        local_offsets = np.arange(
            int(projected_offsets[-1]), dtype=np.int64
        ) - np.repeat(projected_offsets[:-1], lengths)
        indices = np.ascontiguousarray(row_starts + local_offsets)
    return projected_offsets, indices


def _project_ragged_rows(
    offsets: np.ndarray,
    values: np.ndarray,
    selected_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Gather ordered ragged rows without a Python loop over row payloads."""

    projected_offsets, indices = _project_ragged_indices(offsets, selected_rows)
    return projected_offsets, np.ascontiguousarray(values[indices])


def _dense_unique_inverse(
    values: np.ndarray,
    *,
    universe_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Canonical unique IDs and inverse without sorting an active edge list."""

    if values.ndim != 1 or values.dtype != np.dtype(np.int64):
        raise ValueError("dense ID projection requires one int64 vector")
    if universe_size <= 0 or values.size == 0:
        raise ValueError("dense ID projection requires a non-empty universe")
    if int(values.min()) < 0 or int(values.max()) >= universe_size:
        raise ValueError("dense ID projection references an unknown recipe")
    present = np.zeros(universe_size, dtype=np.bool_)
    present[values] = True
    selected = np.flatnonzero(present).astype(np.int64, copy=False)
    remap = np.empty(universe_size, dtype=np.int64)
    remap[selected] = np.arange(selected.size, dtype=np.int64)
    return selected, np.ascontiguousarray(remap[values])


def project_packed_parametric_program_host_plan(
    kernel: ParametricKimiKernel,
    source_cell_offsets: tuple[int, ...],
    edge_label_ids_host: tuple[int, ...],
    base: PackedParametricProgramBaseHostPlan,
    *,
    topology: CompactParametricTopologyHostIndex | None = None,
) -> PackedParametricProgramHostPlan:
    """Project one compact active edge program from shared immutable recipes."""

    entries = kernel.entries
    if not isinstance(entries, PackedParametricKimiEntries):
        raise TypeError("program-base projection requires packed entries")
    if (
        base.core_count != len(entries)
        or base.edge_count != entries.metrics.edge_count
        or base.continuation_program_count != len(entries.continuation_programs)
        or base.choice_effect_count != len(entries.choice_effects)
    ):
        raise ValueError("packed program base belongs to another entry table")

    active = topology or build_compact_parametric_topology_host_index(
        kernel,
        source_cell_offsets,
    )
    active_edge_ids = active.active_edge_ids
    source_counts = active.edge_source_cell_counts
    application_offsets = np.empty(active_edge_ids.size + 1, dtype=np.int64)
    application_offsets[0] = 0
    np.cumsum(source_counts, out=application_offsets[1:])

    continuation_ids = entries.edge_continuation_program_ids[active_edge_ids].astype(
        np.int64, copy=False
    )
    active_continuations, continuation_inverse = _dense_unique_inverse(
        continuation_ids,
        universe_size=base.continuation_program_count,
    )
    guard_offsets, guard_words = _project_ragged_rows(
        base.continuation_guard_offsets,
        base.continuation_guard_words,
        active_continuations,
    )
    table_offsets, continuation_table = _project_ragged_rows(
        base.continuation_table_offsets,
        base.continuation_table,
        active_continuations,
    )

    choice_ids = entries.edge_choice_effect_ids[active_edge_ids].astype(
        np.int64,
        copy=False,
    )
    active_choices, choice_inverse = _dense_unique_inverse(
        choice_ids,
        universe_size=base.choice_effect_count,
    )
    choice_offsets, choice_indices = _project_ragged_indices(
        base.choice_op_offsets,
        active_choices,
    )
    choice_op_kind = np.ascontiguousarray(base.choice_op_kind[choice_indices])
    choice_op_spec = np.ascontiguousarray(base.choice_op_spec[choice_indices])
    choice_op_field = np.ascontiguousarray(base.choice_op_field[choice_indices])
    choice_op_alternative_end = np.ascontiguousarray(
        base.choice_op_alternative_end[choice_indices]
    )
    choice_op_step_end = np.ascontiguousarray(base.choice_op_step_end[choice_indices])
    choice_op_step_commit = np.ascontiguousarray(
        base.choice_op_step_commit[choice_indices]
    )

    group_label_lengths = active.edge_label_lengths
    group_label_offsets = np.empty(active_edge_ids.size + 1, dtype=np.int64)
    group_label_offsets[0] = 0
    np.cumsum(group_label_lengths, out=group_label_offsets[1:])
    if int(group_label_offsets[-1]) != len(edge_label_ids_host):
        raise RuntimeError("compact edge program labels differ from reduction view")

    # Group the active edges by the launch block that covers their token-label
    # row.  The number of distinct powers of two is tiny; only this bounded
    # loop remains in Python.
    blocks = np.left_shift(
        np.int64(1),
        np.ceil(np.log2(group_label_lengths)).astype(np.int64),
    )
    bucket_parts: list[np.ndarray] = []
    group_label_buckets: list[tuple[int, int, int]] = []
    bucket_stop = 0
    for block in np.unique(blocks):
        group_ids = np.flatnonzero(blocks == block).astype(np.int64, copy=False)
        bucket_parts.append(group_ids)
        start = bucket_stop
        bucket_stop += group_ids.size
        group_label_buckets.append((int(block), start, bucket_stop))
    bucket_ids = np.concatenate(bucket_parts)

    choice_counts = np.diff(choice_offsets)
    arrays = {
        "edge_source_cell_start": np.ascontiguousarray(active.edge_source_cell_starts),
        "edge_application_offsets": application_offsets,
        "edge_target_core": np.ascontiguousarray(
            entries.edge_target_core_ids[active_edge_ids], dtype=np.int64
        ),
        "continuation_kind": np.ascontiguousarray(
            base.continuation_kind[active_continuations][continuation_inverse]
        ),
        "continuation_source_count": np.ascontiguousarray(
            base.continuation_source_count[active_continuations][continuation_inverse]
        ),
        "continuation_guard_word_offset": np.ascontiguousarray(
            guard_offsets[:-1][continuation_inverse]
        ),
        "continuation_guard_words": guard_words,
        "continuation_constant": np.ascontiguousarray(
            base.continuation_constant[active_continuations][continuation_inverse]
        ),
        "continuation_table_offset": np.ascontiguousarray(
            table_offsets[:-1][continuation_inverse]
        ),
        "continuation_table": continuation_table,
        "choice_op_offset": np.ascontiguousarray(choice_offsets[:-1][choice_inverse]),
        "choice_op_count": np.ascontiguousarray(choice_counts[choice_inverse]),
        "choice_op_kind": choice_op_kind,
        "choice_op_spec": choice_op_spec,
        "choice_op_field": choice_op_field,
        "choice_op_alternative_end": choice_op_alternative_end,
        "choice_op_step_end": choice_op_step_end,
        "choice_op_step_commit": choice_op_step_commit,
        "group_label_offsets": group_label_offsets,
        "group_label_lengths": np.ascontiguousarray(group_label_lengths),
        "group_label_bucket_ids": np.ascontiguousarray(bucket_ids),
    }
    (
        arrays,
        device_controls,
        device_int64_controls,
        device_byte_controls,
        device_offsets,
    ) = _pack_device_controls(arrays)
    # Every projected output column is a deterministic function of the
    # start-independent base, compact active topology, and local label
    # renumbering.  Hash those compact inputs once instead of endian-copying
    # all expanded continuation/choice payloads merely to derive an identity.
    label_id_array = np.asarray(edge_label_ids_host, dtype=np.int64)
    identity = structural_key(
        "parametric-program-projection-v4",
        base.identity,
        active.active_edge_ids,
        active.edge_source_cell_starts,
        active.edge_source_cell_counts,
        active.edge_label_lengths,
        label_id_array,
        tuple(group_label_buckets),
    )
    resident_bytes = (
        device_int64_controls.nbytes
        + device_byte_controls.nbytes
        + int(label_id_array.nbytes + 24 * len(group_label_buckets))
    )
    return PackedParametricProgramHostPlan(
        **arrays,
        group_label_ids_host=edge_label_ids_host,
        group_label_buckets=tuple(group_label_buckets),
        total_logical_applications=int(application_offsets[-1]),
        maximum_choice_ops=int(choice_counts.max(initial=0)),
        maximum_group_labels=int(group_label_lengths.max()),
        identity=identity,
        resident_bytes=resident_bytes,
        device_controls=device_controls,
        device_int64_controls=device_int64_controls,
        device_byte_controls=device_byte_controls,
        device_control_offsets=device_offsets,
    )


def prepare_packed_parametric_program_host_plan(
    kernel: ParametricKimiKernel,
    source_cell_offsets: tuple[int, ...],
    edge_label_offsets: tuple[tuple[int, ...], ...],
    edge_label_ids_host: tuple[int, ...],
) -> PackedParametricProgramHostPlan:
    """Pack grammar programs without creating a Torch or device tensor."""

    source_start: list[int] = []
    application_offsets = [0]
    target_core: list[int] = []
    continuation_kind: list[int] = []
    continuation_source_count: list[int] = []
    continuation_guard_word_offset: list[int] = []
    continuation_guard_words: list[int] = []
    continuation_constant: list[int] = []
    continuation_table_offset: list[int] = []
    continuation_table: list[int] = []
    choice_op_offset: list[int] = []
    choice_op_count: list[int] = []
    choice_op_kind: list[int] = []
    choice_op_spec: list[int] = []
    choice_op_field: list[int] = []
    choice_op_alternative_end: list[bool] = []
    choice_op_step_end: list[bool] = []
    choice_op_step_commit: list[bool] = []
    group_label_lengths: list[int] = []
    maximum_choice_ops = 0

    entries = kernel.entries
    continuation_cache: dict[
        int,
        tuple[int, int, tuple[int, ...], int, tuple[int, ...]],
    ] = {}
    choice_cache: dict[
        int,
        tuple[
            tuple[int, ...],
            tuple[int, ...],
            tuple[int, ...],
            tuple[bool, ...],
            tuple[bool, ...],
            tuple[bool, ...],
        ],
    ] = {}

    def append_program(
        *,
        core_start: int,
        core_count: int,
        target: int,
        continuation_id: int,
        choice_effect_id: int,
        label_length: int,
    ) -> None:
        nonlocal maximum_choice_ops
        source_start.append(core_start)
        application_offsets.append(application_offsets[-1] + core_count)
        target_core.append(target)

        continuation_data = continuation_cache.get(continuation_id)
        if continuation_data is None:
            if not isinstance(entries, PackedParametricKimiEntries):
                raise RuntimeError("packed program cache used for rich entries")
            continuation = entries.continuation_programs[continuation_id]
            word_count = max(1, (continuation.source_count + 63) // 64)
            continuation_data = (
                _CONTINUATION_KIND[continuation.kind],
                continuation.source_count,
                tuple(
                    _signed_word(continuation.source_guard_bits >> (64 * word_index))
                    for word_index in range(word_count)
                ),
                continuation.target_constant,
                continuation.target_table,
            )
            continuation_cache[continuation_id] = continuation_data
        kind, source_count, guard_words, constant, table = continuation_data
        continuation_kind.append(kind)
        continuation_source_count.append(source_count)
        continuation_guard_word_offset.append(len(continuation_guard_words))
        continuation_guard_words.extend(guard_words)
        continuation_constant.append(constant)
        continuation_table_offset.append(len(continuation_table))
        continuation_table.extend(table)

        choice_data = choice_cache.get(choice_effect_id)
        if choice_data is None:
            if not isinstance(entries, PackedParametricKimiEntries):
                raise RuntimeError("packed choice cache used for rich entries")
            kinds: list[int] = []
            specs: list[int] = []
            fields: list[int] = []
            alternative_ends: list[bool] = []
            step_ends: list[bool] = []
            step_commits: list[bool] = []
            effect = entries.choice_effects[choice_effect_id]
            for step in effect.steps:
                for program_index, program in enumerate(step.programs):
                    for op_index, op in enumerate(program.ops):
                        kinds.append(_CHOICE_OP_KIND[op.kind])
                        specs.append(op.spec_id)
                        fields.append(op.field_index)
                        alternative_end = op_index + 1 == len(program.ops)
                        step_end = alternative_end and program_index + 1 == len(
                            step.programs
                        )
                        alternative_ends.append(alternative_end)
                        step_ends.append(step_end)
                        step_commits.append(step_end and step.commit)
            choice_data = (
                tuple(kinds),
                tuple(specs),
                tuple(fields),
                tuple(alternative_ends),
                tuple(step_ends),
                tuple(step_commits),
            )
            choice_cache[choice_effect_id] = choice_data
        kinds, specs, fields, alternative_ends, step_ends, step_commits = choice_data
        choice_op_offset.append(len(choice_op_kind))
        choice_op_count.append(len(kinds))
        choice_op_kind.extend(kinds)
        choice_op_spec.extend(specs)
        choice_op_field.extend(fields)
        choice_op_alternative_end.extend(alternative_ends)
        choice_op_step_end.extend(step_ends)
        choice_op_step_commit.extend(step_commits)
        maximum_choice_ops = max(maximum_choice_ops, len(kinds))
        group_label_lengths.append(label_length)

    if isinstance(entries, PackedParametricKimiEntries):
        for core_id in range(len(entries)):
            core_start = source_cell_offsets[core_id]
            core_count = source_cell_offsets[core_id + 1] - core_start
            if core_count == 0:
                continue
            global_edge_start = int(entries.edge_offsets[core_id])
            global_edge_stop = int(entries.edge_offsets[core_id + 1])
            label_offsets = edge_label_offsets[core_id]
            for local_edge_index, global_edge_id in enumerate(
                range(global_edge_start, global_edge_stop)
            ):
                append_program(
                    core_start=core_start,
                    core_count=core_count,
                    target=int(entries.edge_target_core_ids[global_edge_id]),
                    continuation_id=int(
                        entries.edge_continuation_program_ids[global_edge_id]
                    ),
                    choice_effect_id=int(
                        entries.edge_choice_effect_ids[global_edge_id]
                    ),
                    label_length=(
                        label_offsets[local_edge_index + 1]
                        - label_offsets[local_edge_index]
                    ),
                )
    else:
        for core_id in range(len(entries)):
            core_start = source_cell_offsets[core_id]
            core_count = source_cell_offsets[core_id + 1] - core_start
            if core_count == 0:
                continue
            entry = entries[core_id]
            for edge_index, edge in enumerate(entry.edges):
                source_start.append(core_start)
                application_offsets.append(application_offsets[-1] + core_count)
                target_core.append(edge.target_core_id)
                continuation = edge.continuation_program
                continuation_kind.append(_CONTINUATION_KIND[continuation.kind])
                continuation_source_count.append(continuation.source_count)
                word_count = max(1, (continuation.source_count + 63) // 64)
                continuation_guard_word_offset.append(len(continuation_guard_words))
                continuation_guard_words.extend(
                    _signed_word(continuation.source_guard_bits >> (64 * word_index))
                    for word_index in range(word_count)
                )
                continuation_constant.append(continuation.target_constant)
                continuation_table_offset.append(len(continuation_table))
                continuation_table.extend(continuation.target_table)

                choice_op_offset.append(len(choice_op_kind))
                edge_op_count = 0
                for step in edge.choice_effect.steps:
                    for program_index, program in enumerate(step.programs):
                        for op_index, op in enumerate(program.ops):
                            edge_op_count += 1
                            choice_op_kind.append(_CHOICE_OP_KIND[op.kind])
                            choice_op_spec.append(op.spec_id)
                            choice_op_field.append(op.field_index)
                            alternative_end = op_index + 1 == len(program.ops)
                            step_end = alternative_end and program_index + 1 == len(
                                step.programs
                            )
                            choice_op_alternative_end.append(alternative_end)
                            choice_op_step_end.append(step_end)
                            choice_op_step_commit.append(step_end and step.commit)
                choice_op_count.append(edge_op_count)
                maximum_choice_ops = max(maximum_choice_ops, edge_op_count)

                label_offsets = edge_label_offsets[core_id]
                group_label_lengths.append(
                    int(label_offsets[edge_index + 1] - label_offsets[edge_index])
                )

    if not source_start:
        raise ValueError("parametric kernel contains no grammar edges")
    if sum(group_label_lengths) != len(edge_label_ids_host):
        raise ValueError("packed edge program labels differ from reduction view")
    ids_by_block: dict[int, list[int]] = {}
    for group, length in enumerate(group_label_lengths):
        length = int(length)
        if length <= 0:
            raise RuntimeError("parametric edge has no token labels")
        block = 1 << (length - 1).bit_length()
        ids_by_block.setdefault(block, []).append(group)
    bucket_ids: list[int] = []
    group_label_buckets: list[tuple[int, int, int]] = []
    for block, groups in sorted(ids_by_block.items()):
        start = len(bucket_ids)
        bucket_ids.extend(groups)
        group_label_buckets.append((block, start, len(bucket_ids)))
    arrays = {
        "edge_source_cell_start": _host_array(source_start, np.dtype(np.int64)),
        "edge_application_offsets": _host_array(
            application_offsets, np.dtype(np.int64)
        ),
        "edge_target_core": _host_array(target_core, np.dtype(np.int64)),
        "continuation_kind": _host_array(continuation_kind, np.dtype(np.int8)),
        "continuation_source_count": _host_array(
            continuation_source_count, np.dtype(np.int64)
        ),
        "continuation_guard_word_offset": _host_array(
            continuation_guard_word_offset, np.dtype(np.int64)
        ),
        "continuation_guard_words": _host_array(
            continuation_guard_words, np.dtype(np.int64)
        ),
        "continuation_constant": _host_array(continuation_constant, np.dtype(np.int64)),
        "continuation_table_offset": _host_array(
            continuation_table_offset, np.dtype(np.int64)
        ),
        "continuation_table": _host_array(continuation_table, np.dtype(np.int64)),
        "choice_op_offset": _host_array(choice_op_offset, np.dtype(np.int64)),
        "choice_op_count": _host_array(choice_op_count, np.dtype(np.int64)),
        "choice_op_kind": _host_array(choice_op_kind, np.dtype(np.int8)),
        "choice_op_spec": _host_array(choice_op_spec, np.dtype(np.int64)),
        "choice_op_field": _host_array(choice_op_field, np.dtype(np.int64)),
        "choice_op_alternative_end": _host_array(
            choice_op_alternative_end, np.dtype(np.bool_)
        ),
        "choice_op_step_end": _host_array(choice_op_step_end, np.dtype(np.bool_)),
        "choice_op_step_commit": _host_array(choice_op_step_commit, np.dtype(np.bool_)),
        "group_label_offsets": _host_array(
            [0, *accumulate(group_label_lengths)], np.dtype(np.int64)
        ),
        "group_label_lengths": _host_array(group_label_lengths, np.dtype(np.int64)),
        "group_label_bucket_ids": _host_array(bucket_ids, np.dtype(np.int64)),
    }
    (
        arrays,
        device_controls,
        device_int64_controls,
        device_byte_controls,
        device_offsets,
    ) = _pack_device_controls(arrays)
    identity = structural_key(
        "parametric-program-v2",
        tuple(arrays.items()),
        tuple(edge_label_ids_host),
        tuple(group_label_buckets),
    )
    resident_bytes = (
        device_int64_controls.nbytes
        + device_byte_controls.nbytes
        + 8 * (len(edge_label_ids_host) + 3 * len(group_label_buckets))
    )
    return PackedParametricProgramHostPlan(
        **arrays,
        group_label_ids_host=edge_label_ids_host,
        group_label_buckets=tuple(group_label_buckets),
        total_logical_applications=application_offsets[-1],
        maximum_choice_ops=maximum_choice_ops,
        maximum_group_labels=max(group_label_lengths),
        identity=identity,
        resident_bytes=resident_bytes,
        device_controls=device_controls,
        device_int64_controls=device_int64_controls,
        device_byte_controls=device_byte_controls,
        device_control_offsets=device_offsets,
    )


def materialize_packed_parametric_program(
    host_plan: PackedParametricProgramHostPlan,
    device: torch.device | str,
    reduction: ParametricReductionLayout,
    *,
    packed_device_controls: Tensor | None = None,
) -> PackedParametricProgram:
    """Upload one prepared edge program without repeating Python packing."""

    selected_device = torch.device(device)
    if selected_device.type == "cuda" and selected_device.index is None:
        selected_device = torch.device("cuda", torch.cuda.current_device())
    if reduction.edge_label_ids_host != host_plan.group_label_ids_host:
        raise ValueError("packed edge program label identity changed")

    packed = packed_device_controls
    if packed is None:
        packed = torch.from_numpy(host_plan.device_controls).to(selected_device)
    elif (
        packed.device != selected_device
        or packed.dtype != torch.uint8
        or packed.ndim != 1
        or not packed.is_contiguous()
        or packed.numel() != host_plan.device_controls.size
    ):
        raise ValueError("prepacked edge-program storage changed")
    int64_bytes = host_plan.device_int64_controls.nbytes
    packed_int64 = packed[:int64_bytes].view(torch.int64)
    packed_bytes = packed[int64_bytes:].view(torch.int8)
    offsets = {
        name: (start, stop) for name, start, stop in host_plan.device_control_offsets
    }

    def bind(name: str) -> Tensor:
        start, stop = offsets[name]
        if name in _DEVICE_INT64_FIELDS:
            return packed_int64[start:stop]
        values = packed_bytes[start:stop]
        if name in _DEVICE_BOOL_FIELDS:
            return values.view(torch.bool)
        return values

    return PackedParametricProgram(
        edge_source_cell_start=bind("edge_source_cell_start"),
        edge_application_offsets=bind("edge_application_offsets"),
        edge_target_core=bind("edge_target_core"),
        continuation_kind=bind("continuation_kind"),
        continuation_source_count=bind("continuation_source_count"),
        continuation_guard_word_offset=bind("continuation_guard_word_offset"),
        continuation_guard_words=bind("continuation_guard_words"),
        continuation_constant=bind("continuation_constant"),
        continuation_table_offset=bind("continuation_table_offset"),
        continuation_table=bind("continuation_table"),
        choice_op_offset=bind("choice_op_offset"),
        choice_op_count=bind("choice_op_count"),
        choice_op_kind=bind("choice_op_kind"),
        choice_op_spec=bind("choice_op_spec"),
        choice_op_field=bind("choice_op_field"),
        choice_op_alternative_end=bind("choice_op_alternative_end"),
        choice_op_step_end=bind("choice_op_step_end"),
        choice_op_step_commit=bind("choice_op_step_commit"),
        group_label_ids=reduction.edge_label_ids,
        group_label_offsets=bind("group_label_offsets"),
        group_label_lengths=bind("group_label_lengths"),
        group_label_bucket_ids=bind("group_label_bucket_ids"),
        group_label_buckets=host_plan.group_label_buckets,
        total_logical_applications=host_plan.total_logical_applications,
        maximum_choice_ops=host_plan.maximum_choice_ops,
        maximum_group_labels=host_plan.maximum_group_labels,
    )


__all__ = [
    "PackedParametricProgram",
    "PackedParametricProgramBaseHostPlan",
    "PackedParametricProgramHostPlan",
    "materialize_packed_parametric_program",
    "prepare_packed_parametric_program_base_host_plan",
    "prepare_packed_parametric_program_host_plan",
    "project_packed_parametric_program_host_plan",
]
