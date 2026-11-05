"""Packed exact evaluation of choice effects over frontier bitsets."""

from __future__ import annotations

import sys
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import packed_rows as _packed_rows

from .extensions import load_optional_extension

if TYPE_CHECKING:
    from ..compiler.symbolic.coordinates import (
        ChoiceEffectProgram,
        ChoiceEnvironmentRegistry,
    )
    from ..grammars.json.actions import ChoiceSpec


_native_module = load_optional_extension("_choice_frontier", "FA_DECODE_CHOICE_FRONTIER_EXTENSION")

def native_choice_frontier_available() -> bool:
    """Return whether the packed choice-frontier primitive is loaded."""

    return _native_module is not None


def require_native_choice_frontier() -> None:
    """Fail when serving would fall back to scalar choice application."""

    if not native_choice_frontier_available():
        raise RuntimeError(
            "the native choice-frontier compiler is unavailable; run "
            "`python tools/build_native.py` from the package root"
        )


@dataclass(frozen=True, slots=True)
class PackedChoiceEffects:
    """One immutable integer program shared by all horizon layers."""

    spec_field_counts: np.ndarray
    spec_required_masks: np.ndarray
    effect_step_offsets: np.ndarray
    step_program_offsets: np.ndarray
    step_commits: np.ndarray
    program_op_offsets: np.ndarray
    op_kinds: np.ndarray
    op_specs: np.ndarray
    op_fields: np.ndarray

    @classmethod
    def build(
        cls,
        specs: Sequence[ChoiceSpec],
        effects: Sequence[ChoiceEffectProgram],
    ) -> PackedChoiceEffects:
        effect_step_offsets = [0]
        step_program_offsets = [0]
        step_commits: list[int] = []
        program_op_offsets = [0]
        op_kinds: list[int] = []
        op_specs: list[int] = []
        op_fields: list[int] = []
        kind_id = {
            "push": 0,
            "select_first": 1,
            "select_next": 2,
            "close": 3,
        }
        for effect in effects:
            for step in effect.steps:
                step_commits.append(int(step.commit))
                for program in step.programs:
                    for op in program.ops:
                        op_kinds.append(kind_id[op.kind])
                        op_specs.append(op.spec_id)
                        op_fields.append(op.field_index)
                    program_op_offsets.append(len(op_kinds))
                step_program_offsets.append(len(program_op_offsets) - 1)
            effect_step_offsets.append(len(step_commits))
        return cls(
            spec_field_counts=np.asarray(
                [spec.field_count for spec in specs], dtype=np.uint32
            ),
            spec_required_masks=np.asarray(
                [spec.required_mask for spec in specs], dtype=np.uint32
            ),
            effect_step_offsets=np.asarray(
                effect_step_offsets, dtype=np.uint32
            ),
            step_program_offsets=np.asarray(
                step_program_offsets, dtype=np.uint32
            ),
            step_commits=np.asarray(step_commits, dtype=np.uint8),
            program_op_offsets=np.asarray(
                program_op_offsets, dtype=np.uint32
            ),
            op_kinds=np.asarray(op_kinds, dtype=np.uint8),
            op_specs=np.asarray(op_specs, dtype=np.uint32),
            op_fields=np.asarray(op_fields, dtype=np.int32),
        )


@dataclass(frozen=True, slots=True)
class PackedUInt32Rows(Sequence[int]):
    """Read-only native-endian uint32 IDs without eager Python integers."""

    payload: bytes | memoryview

    def __post_init__(self) -> None:
        if len(self.payload) % 4:
            raise ValueError("packed uint32 row IDs have an invalid size")

    def __len__(self) -> int:
        return len(self.payload) // 4

    def __getitem__(self, index: int | slice) -> int | tuple[int, ...]:
        if isinstance(index, slice):
            return tuple(self[position] for position in range(*index.indices(len(self))))
        position = int(index)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError("packed uint32 row index out of range")
        start = position * 4
        return int.from_bytes(
            self.payload[start : start + 4],
            byteorder=sys.byteorder,
            signed=False,
        )

    def __iter__(self):
        yield from (
            int(value)
            for value in np.frombuffer(self.payload, dtype=np.uint32)
        )

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, PackedUInt32Rows):
            return self.payload == other.payload
        if not isinstance(other, Sequence) or len(other) != len(self):
            return False
        return all(left == right for left, right in zip(self, other, strict=True))


@dataclass(frozen=True, slots=True)
class PackedEnvironmentBitRows(Sequence[int]):
    """Immutable fixed-stride environment bitsets returned by native reroot.

    Keeping the native slab packed is important for the arbitrary-start
    contract: rerooting produces a compact topology view, while expansion to
    Python integers belongs to a later algorithm/device binding step.  The
    sequence interface preserves the existing public behaviour for callers
    that do need individual rows without allocating thousands of temporary
    ``bytes`` and ``int`` objects on every reroot.
    """

    payload: bytes | memoryview
    row_count: int
    word_stride: int

    def __post_init__(self) -> None:
        if self.row_count < 0:
            raise ValueError("packed environment row count must be non-negative")
        if self.word_stride <= 0:
            raise ValueError("packed environment word stride must be positive")
        if len(self.payload) != self.row_count * self.word_stride * 8:
            raise ValueError("packed environment payload has an invalid size")

    @property
    def row_byte_stride(self) -> int:
        return self.word_stride * 8

    @property
    def resident_bytes(self) -> int:
        return len(self.payload)

    def __len__(self) -> int:
        return self.row_count

    def __getitem__(self, index: int | slice) -> int | tuple[int, ...]:
        if isinstance(index, slice):
            return tuple(self[position] for position in range(*index.indices(self.row_count)))
        position = int(index)
        if position < 0:
            position += self.row_count
        if not 0 <= position < self.row_count:
            raise IndexError("packed environment row index out of range")
        start = position * self.row_byte_stride
        return int.from_bytes(
            self.payload[start : start + self.row_byte_stride],
            byteorder="little",
            signed=False,
        )

    def __iter__(self):
        stride = self.row_byte_stride
        for start in range(0, len(self.payload), stride):
            yield int.from_bytes(
                self.payload[start : start + stride],
                byteorder="little",
                signed=False,
            )

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, PackedEnvironmentBitRows):
            return (
                self.row_count == other.row_count
                and self.word_stride == other.word_stride
                and self.payload == other.payload
            )
        if not isinstance(other, Sequence) or len(other) != self.row_count:
            return False
        return all(left == right for left, right in zip(self, other, strict=True))


@dataclass(frozen=True, slots=True)
class PackedRerootableHorizonResult:
    """Sparse native reroot result before protocol coordinates are attached."""

    active_row_ids: PackedUInt32Rows
    reachable_environment_bits: PackedEnvironmentBitRows
    productive_environment_bits: PackedEnvironmentBitRows
    positions_visited: int
    fixed_point_position: int | None
    frontier_state_visits: int
    frontier_edge_visits: int
    choice_environment_applications: int
    frontier_cells_by_position: tuple[int, ...]
    setup_nanoseconds: int
    traversal_nanoseconds: int
    productivity_nanoseconds: int
    packing_nanoseconds: int


class NativePlannerRegistryConflictError(RuntimeError):
    """A request-local native registry suffix conflicts with live numeric IDs."""


@dataclass(frozen=True, slots=True)
class _NativeValidatedPlannerResult:
    topology: object
    owner: object
    expected: object
    candidate: object

    def commit_registry(self, registry):
        if registry is not self.owner:
            raise RuntimeError("native request registry owner changed")
        registry.commit_adoption(self.expected, self.candidate)


@dataclass(frozen=True, slots=True)
class _ValidatedPlannerRerootableResult:
    topology: PackedRerootableHorizonResult
    schema_count: int
    registry_count: int
    current_count: int
    suffix: tuple[bytes | memoryview, ...]
    overlap_conflict: bool
    registry_owner: object
    registry_columns: tuple[object, ...]
    registry_specs: object

    def commit_registry(self, registry: ChoiceEnvironmentRegistry) -> None:
        # Production validates and commits under program.lock. All supported
        # registry mutations append or replace whole columns; they never edit
        # existing numeric nodes in place. Reject a stale validation rather
        # than reusing it against a different owner/column generation.
        current = (
            registry._spec_ids,
            registry._seen_masks,
            registry._parent_ids,
            registry._depths,
        )
        if (
            registry is not self.registry_owner
            or registry.specs is not self.registry_specs
            or any(
                column is not expected or len(column) != self.current_count
                for column, expected in zip(current, self.registry_columns, strict=True)
            )
        ):
            raise RuntimeError("native planner registry validation became stale")
        if self.overlap_conflict:
            raise NativePlannerRegistryConflictError(
                "request-local native registry IDs conflict with the live registry"
            )
        if self.current_count < self.registry_count:
            missing = self.current_count - self.schema_count
            # The immutable suffix has already passed the full spec, mask,
            # parent and depth checks below. Do not repeat that Python loop in
            # the generic append API. Construct ALL replacements first: an
            # allocation failure must leave all four live columns untouched.
            replacements = []
            for column, addition in zip(current, self.suffix, strict=True):
                tail = array("I")
                tail.frombytes(addition[missing * 4 :])
                replacement = array("I", column)
                replacement.extend(tail)
                replacements.append(replacement)
            (
                registry._spec_ids,
                registry._seen_masks,
                registry._parent_ids,
                registry._depths,
            ) = replacements
            registry._ids_complete = False


def packed_rerootable_result_from_planner(
    result: object,
    registry: ChoiceEnvironmentRegistry,
) -> _ValidatedPlannerRerootableResult:
    """Validate one planner topology without mutating the live registry."""

    from .schema_request import NativeChoiceEnvironmentRegistry

    if isinstance(registry, NativeChoiceEnvironmentRegistry):
        suffix = tuple(getattr(result, name) for name in
                       ("appended_specs", "appended_masks", "appended_parents", "appended_depths"))
        if result.schema_registry_count != 1 or result.registry_count != 1 + len(suffix[0]) // 4:
            raise ValueError("native request registry count changed")
        expected, candidate = registry.stage_adoption(suffix)
        active = PackedUInt32Rows(_packed_rows._immutable_topology_buffer(result.active_row_ids))
        if result.word_stride <= 0:
            raise ValueError("native planner topology has an invalid word stride")
        reachable = PackedEnvironmentBitRows(_packed_rows._immutable_topology_buffer(result.reachable_words),
                                             len(active), result.word_stride)
        productive = PackedEnvironmentBitRows(_packed_rows._immutable_topology_buffer(result.productive_words),
                                              len(active), result.word_stride)
        frontier = tuple(int(x) for x in np.frombuffer(result.frontier_cells, dtype=np.uint64))
        topology = PackedRerootableHorizonResult(
            active, reachable, productive, result.positions_visited, result.fixed_point_position,
            result.state_visits, result.edge_visits, result.choice_applications, frontier,
            0, result.traversal_nanoseconds, result.productivity_nanoseconds, 0)
        return _NativeValidatedPlannerResult(topology, registry, expected, candidate)

    suffix = tuple(
        _packed_rows._immutable_topology_buffer(getattr(result, name))
        for name in (
            "appended_specs",
            "appended_masks",
            "appended_parents",
            "appended_depths",
        )
    )
    if any(len(column) % 4 for column in suffix):
        raise ValueError("native planner registry suffix is not uint32-aligned")
    suffix_counts = {len(column) // 4 for column in suffix}
    if len(suffix_counts) != 1:
        raise ValueError("native planner registry suffix columns differ")
    schema_count = int(getattr(result, "schema_registry_count"))
    registry_count = int(getattr(result, "registry_count"))
    suffix_count = suffix_counts.pop()
    if schema_count < 1 or registry_count != schema_count + suffix_count:
        raise ValueError("native planner registry identity is inconsistent")
    current = tuple(
        memoryview(column).cast("B") for column in registry.packed_buffers()
    )
    current_counts = {len(column) // 4 for column in current}
    if len(current_counts) != 1:
        raise RuntimeError("live choice registry columns differ")
    current_count = current_counts.pop()
    if current_count < schema_count:
        raise RuntimeError("live choice registry lost its schema prefix")
    if not suffix_count:
        overlap_conflict = False
    elif _packed_rows._native_module is not None:
        overlap_conflict = bool(_packed_rows._native_module.validate_planner_registry_suffix(
            tuple(spec.field_count for spec in registry.specs),
            schema_count,
            registry_count,
            current,
            suffix,
        ))
    else:
        suffix_values = tuple(
            np.frombuffer(column, dtype=np.uint32) for column in suffix
        )
        specs, masks, parents, depths = suffix_values
        for offset in range(suffix_count):
            environment_id = schema_count + offset
            spec_id = int(specs[offset])
            parent_id = int(parents[offset])
            if spec_id >= len(registry.specs):
                raise ValueError("native planner suffix references an unknown spec")
            if int(masks[offset]) >= (1 << registry.specs[spec_id].field_count):
                raise ValueError("native planner suffix mask exceeds its spec")
            if parent_id >= environment_id:
                raise ValueError("native planner suffix parent is not already defined")
            if parent_id < schema_count:
                parent_depth = int.from_bytes(
                    current[3][parent_id * 4 : (parent_id + 1) * 4],
                    byteorder=sys.byteorder,
                )
            else:
                parent_depth = int(depths[parent_id - schema_count])
            if int(depths[offset]) != parent_depth + 1:
                raise ValueError("native planner suffix depth is inconsistent")
        overlap_count = min(current_count, registry_count) - schema_count
        overlap_conflict = any(
            existing[schema_count * 4 : (schema_count + overlap_count) * 4]
            != appended[: overlap_count * 4]
            for existing, appended in zip(current, suffix, strict=True)
        )
    active = PackedUInt32Rows(
        _packed_rows._immutable_topology_buffer(getattr(result, "active_row_ids"))
    )
    word_stride = int(getattr(result, "word_stride"))
    if word_stride <= 0:
        raise ValueError("native planner topology has an invalid word stride")
    reachable = PackedEnvironmentBitRows(
        _packed_rows._immutable_topology_buffer(getattr(result, "reachable_words")),
        len(active), word_stride
    )
    productive = PackedEnvironmentBitRows(
        _packed_rows._immutable_topology_buffer(getattr(result, "productive_words")),
        len(active), word_stride
    )
    frontier_payload = _packed_rows._immutable_topology_buffer(
        getattr(result, "frontier_cells")
    )
    if len(frontier_payload) % 8:
        raise ValueError("native planner frontier counts are not uint64-aligned")
    frontier = tuple(
        int(value) for value in np.frombuffer(frontier_payload, dtype=np.uint64)
    )
    topology = PackedRerootableHorizonResult(
        active_row_ids=active,
        reachable_environment_bits=reachable,
        productive_environment_bits=productive,
        positions_visited=int(getattr(result, "positions_visited")),
        fixed_point_position=getattr(result, "fixed_point_position"),
        frontier_state_visits=int(getattr(result, "state_visits")),
        frontier_edge_visits=int(getattr(result, "edge_visits")),
        choice_environment_applications=int(getattr(result, "choice_applications")),
        frontier_cells_by_position=frontier,
        setup_nanoseconds=0,
        traversal_nanoseconds=int(getattr(result, "traversal_nanoseconds")),
        productivity_nanoseconds=int(getattr(result, "productivity_nanoseconds")),
        packing_nanoseconds=0,
    )
    return _ValidatedPlannerRerootableResult(
        topology=topology,
        schema_count=schema_count,
        registry_count=registry_count,
        current_count=current_count,
        suffix=suffix,
        overlap_conflict=overlap_conflict,
        registry_owner=registry,
        registry_columns=tuple(column.obj for column in current),
        registry_specs=registry.specs,
    )


def materialize_rerootable_horizon(
    graph: object,
    plan: PackedChoiceEffects,
    registry: ChoiceEnvironmentRegistry,
    *,
    start_row: int,
    start_environment_id: int,
    horizon: int,
) -> PackedRerootableHorizonResult | None:
    """Run exact layered reachability in the optional packed native primitive."""

    if _native_module is None:
        return None
    if (
        bool(getattr(graph, "row_only", False))
        and start_environment_id == 0
    ):
        result = _native_module.materialize_row_only_horizon(
            graph.row_offsets,
            graph.transition_target_rows,
            graph.productivity_modes,
            start_row,
            start_environment_id,
            horizon,
        )
        (
            packed_row_ids,
            reachable_payload,
            productive_payload,
            metrics,
        ) = result
        appended_specs = appended_masks = appended_parents = appended_depths = b""
        word_stride = 1
    else:
        registry_specs, registry_masks, registry_parents, registry_depths = (
            registry.packed_buffers()
        )
        result = _native_module.materialize_rerootable_horizon(
            graph.row_offsets,
            graph.transition_target_rows,
            graph.transition_choice_effect_ids,
            graph.productivity_modes,
            graph.productivity_choice_effect_ids,
            plan.spec_field_counts,
            plan.spec_required_masks,
            registry_specs,
            registry_masks,
            registry_parents,
            registry_depths,
            plan.effect_step_offsets,
            plan.step_program_offsets,
            plan.step_commits,
            plan.program_op_offsets,
            plan.op_kinds,
            plan.op_specs,
            plan.op_fields,
            start_row,
            start_environment_id,
            horizon,
        )
        del registry_specs, registry_masks, registry_parents, registry_depths
        (
            packed_row_ids,
            reachable_payload,
            productive_payload,
            word_stride,
            appended_specs,
            appended_masks,
            appended_parents,
            appended_depths,
            metrics,
        ) = result
    row_ids = PackedUInt32Rows(packed_row_ids)
    reachable_bits = PackedEnvironmentBitRows(
        payload=reachable_payload,
        row_count=len(row_ids),
        word_stride=int(word_stride),
    )
    productive_bits = PackedEnvironmentBitRows(
        payload=productive_payload,
        row_count=len(row_ids),
        word_stride=int(word_stride),
    )
    (
        positions_visited,
        fixed_point_position,
        state_visits,
        edge_visits,
        choice_applications,
        frontier_cells,
        setup_nanoseconds,
        traversal_nanoseconds,
        productivity_nanoseconds,
        packing_nanoseconds,
    ) = metrics
    topology = PackedRerootableHorizonResult(
        active_row_ids=row_ids,
        reachable_environment_bits=reachable_bits,
        productive_environment_bits=productive_bits,
        positions_visited=int(positions_visited),
        fixed_point_position=(
            None if int(fixed_point_position) < 0 else int(fixed_point_position)
        ),
        frontier_state_visits=int(state_visits),
        frontier_edge_visits=int(edge_visits),
        choice_environment_applications=int(choice_applications),
        frontier_cells_by_position=tuple(int(value) for value in frontier_cells),
        setup_nanoseconds=int(setup_nanoseconds),
        traversal_nanoseconds=int(traversal_nanoseconds),
        productivity_nanoseconds=int(productivity_nanoseconds),
        packing_nanoseconds=int(packing_nanoseconds),
    )
    # Reject malformed topology before publishing dynamic registry nodes.
    registry._append_packed_nodes_from_native(
        appended_specs, appended_masks, appended_parents, appended_depths,
    )
    return topology


def expand_rerootable_cells(
    active_row_ids: PackedUInt32Rows,
    environment_bits: PackedEnvironmentBitRows,
    state_local_core_ids: np.ndarray,
    state_continuation_ids: np.ndarray,
    *,
    core_count: int,
) -> tuple[bytes, bytes, int] | None:
    """Expand one compact bitset view without a dense Python bit matrix."""

    if _native_module is None:
        return None
    coordinates, offsets, cell_count = _native_module.expand_rerootable_cells(
        active_row_ids.payload,
        environment_bits.payload,
        environment_bits.word_stride,
        state_local_core_ids,
        state_continuation_ids,
        core_count,
    )
    return coordinates, offsets, int(cell_count)


def apply_choice_frontier_batch(
    plan: PackedChoiceEffects,
    registry: ChoiceEnvironmentRegistry,
    effect_ids: Sequence[int],
    source_bits: Sequence[int],
    *,
    export_new_environments: bool = True,
) -> tuple[int, ...] | None:
    """Apply ordered requests, optionally exporting native-interned nodes."""

    if _native_module is None:
        return None
    if len(effect_ids) != len(source_bits):
        raise ValueError("choice effect IDs and source bitsets differ in length")
    if not isinstance(export_new_environments, bool):
        raise TypeError("export_new_environments must be bool")
    if not export_new_environments and bool(plan.step_commits.any()):
        raise ValueError(
            "non-exporting choice evaluation requires guard-only effects"
        )
    if not effect_ids:
        return ()
    registry_specs, registry_masks, registry_parents, registry_depths = (
        registry.packed_buffers()
    )
    packed_sources = tuple(
        bits.to_bytes((bits.bit_length() + 7) // 8, byteorder="little")
        for bits in source_bits
    )
    result = _native_module.apply_choice_frontier_batch(
        plan.spec_field_counts,
        plan.spec_required_masks,
        registry_specs,
        registry_masks,
        registry_parents,
        registry_depths,
        plan.effect_step_offsets,
        plan.step_program_offsets,
        plan.step_commits,
        plan.program_op_offsets,
        plan.op_kinds,
        plan.op_specs,
        plan.op_fields,
        np.asarray(effect_ids, dtype=np.uint32),
        packed_sources,
    )
    del registry_specs, registry_masks, registry_parents, registry_depths
    target_payloads, specs, masks, parents, depths = result
    targets = tuple(
        int.from_bytes(payload, byteorder="little")
        for payload in target_payloads
    )
    if export_new_environments:
        registry._append_packed_nodes_from_native(specs, masks, parents, depths)
    return targets


__all__ = [
    "PackedChoiceEffects",
    "PackedEnvironmentBitRows",
    "PackedRerootableHorizonResult",
    "PackedUInt32Rows",
    "NativePlannerRegistryConflictError",
    "apply_choice_frontier_batch",
    "expand_rerootable_cells",
    "materialize_rerootable_horizon",
    "packed_rerootable_result_from_planner",
    "native_choice_frontier_available",
    "require_native_choice_frontier",
]
