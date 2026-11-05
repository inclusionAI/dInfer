"""Position-independent continuation-parametric Kimi token kernel."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from operator import index as integer_index

import numpy as np

from ...compiler.identity import StructuralKey
from ...compiler.partitions import ExactTokenTargetPartition
from ...compiler.state_token import ExactTokenEffectProjection
from ...compiler.symbolic.coordinates import (
    ChoiceEffectProgram,
    ChoiceEnvironmentRegistry,
    ContinuationProgram,
)
from ...compiler.symbolic.kernel_types import PackedKernelPartition
from ...compiler.symbolic.kernel_types import _CompilerMembershipPacker
from ...grammars.json.actions import SemanticChoiceSpec
from ...native.choice_frontier import (
    PackedChoiceEffects,
    PackedEnvironmentBitRows,
    PackedUInt32Rows,
    apply_choice_frontier_batch,
    materialize_rerootable_horizon,
    packed_rerootable_result_from_planner,
)
from .parametric import (
    ParametricKimiCompiler,
    ParametricKimiState,
    ParametricSemanticAlternative,
)
from .parametric_token_resolution import ParametricKimiTokenOracle


def _choice_effect_key(effect: ChoiceEffectProgram) -> tuple[object, ...]:
    return tuple(
        (
            step.commit,
            tuple(
                tuple((op.kind, op.spec_id, op.field_index) for op in program.ops)
                for program in step.programs
            ),
        )
        for step in effect.steps
    )


def _filter_choice_guard_without_interning(
    registry: ChoiceEnvironmentRegistry,
    effect: ChoiceEffectProgram,
    source_bits: int,
) -> int:
    """Return source environments accepted by one pure choice guard."""

    accepted_bits = 0
    remaining = source_bits
    while remaining:
        bit = remaining & -remaining
        environment_id = bit.bit_length() - 1
        if effect.guard_is_applicable(registry, environment_id):
            accepted_bits |= bit
        remaining ^= bit
    return accepted_bits


def _continuation_program_key(
    program: ContinuationProgram,
) -> tuple[object, ...]:
    return (
        program.target_core_id,
        program.kind,
        program.source_count,
        program.source_guard_bits,
        program.target_constant,
        program.target_table,
    )


@dataclass(frozen=True, order=True, slots=True)
class ParametricTokenLabel:
    """An ordinary selector or one atomic special token."""

    kind: str
    value: int


@dataclass(frozen=True, slots=True)
class ParametricKimiEdgeTemplate:
    labels: tuple[ParametricTokenLabel, ...]
    target_core_id: int
    continuation_program: ContinuationProgram
    choice_effect: ChoiceEffectProgram
    semantic_alternatives: tuple[ParametricSemanticAlternative, ...] = ()



@dataclass(frozen=True, slots=True)
class ParametricKimiKernelEntry:
    source_core_id: int
    partition_id: int
    source_continuation_count: int
    edges: tuple[ParametricKimiEdgeTemplate, ...]


@dataclass(frozen=True, slots=True)
class PackedParametricKimiEntryMetrics:
    """Representation-stable cardinalities for one packed entry table."""

    edge_count: int
    label_count: int
    continuation_table_entries: int
    semantic_events: int
    choice_steps: int
    choice_programs: int
    choice_ops: int


@dataclass(slots=True, eq=False)
class PackedParametricKimiEntries(Sequence[ParametricKimiKernelEntry]):
    """Lazy columnar view of the start-independent token edge table.

    The portable arbitrary-start artifact keeps these read-only columns rather
    than hydrating hundreds of thousands of ``ParametricTokenLabel`` and edge
    dataclasses at process start.  A compact H-specific execution bind touches
    only active core rows; decoded immutable edge values are memoized for
    subsequent algorithm views.  This table is grammar data, never a universal
    GPU executor.
    """

    partition_ids: np.ndarray
    source_continuation_counts: np.ndarray
    edge_offsets: np.ndarray
    edge_target_core_ids: np.ndarray
    edge_continuation_program_ids: np.ndarray
    edge_choice_effect_ids: np.ndarray
    label_offsets: np.ndarray
    label_kinds: np.ndarray
    label_values: np.ndarray
    semantic_offsets: np.ndarray
    semantic_choice_ids: np.ndarray
    semantic_alternative_ids: np.ndarray
    semantic_occurrence_ids: np.ndarray
    continuation_programs: tuple[ContinuationProgram, ...]
    choice_effects: tuple[ChoiceEffectProgram, ...]
    metrics: PackedParametricKimiEntryMetrics
    _entry_cache: list[ParametricKimiKernelEntry | None] = field(
        default_factory=list,
        init=False,
        repr=False,
    )
    _edge_cache: list[ParametricKimiEdgeTemplate | None] = field(
        default_factory=list,
        init=False,
        repr=False,
    )

    _ORDINARY_KIND = 0
    _SPECIAL_KIND = 1
    _MEMOIZE_RECIPES = True

    def __post_init__(self) -> None:
        arrays = (
            (self.partition_ids, np.dtype(np.uint32)),
            (self.source_continuation_counts, np.dtype(np.uint32)),
            (self.edge_offsets, np.dtype(np.uint32)),
            (self.edge_target_core_ids, np.dtype(np.uint32)),
            (self.edge_continuation_program_ids, np.dtype(np.uint32)),
            (self.edge_choice_effect_ids, np.dtype(np.uint32)),
            (self.label_offsets, np.dtype(np.uint32)),
            (self.label_kinds, np.dtype(np.uint8)),
            (self.label_values, np.dtype(np.uint32)),
            (self.semantic_offsets, np.dtype(np.uint32)),
            (self.semantic_choice_ids, np.dtype(np.uint32)),
            (self.semantic_alternative_ids, np.dtype(np.uint32)),
            (self.semantic_occurrence_ids, np.dtype(np.uint32)),
        )
        for array, dtype in arrays:
            if array.dtype != dtype or array.ndim != 1 or not array.flags.c_contiguous:
                raise ValueError(
                    "packed Kimi entry column has an invalid representation"
                )
            array.setflags(write=False)
        core_count = self.partition_ids.size
        edge_count = self.edge_target_core_ids.size
        label_count = self.label_kinds.size
        semantic_count = self.semantic_choice_ids.size
        if self.source_continuation_counts.size != core_count:
            raise ValueError("packed Kimi entry core columns differ")
        if (
            self.edge_offsets.size != core_count + 1
            or int(self.edge_offsets[0]) != 0
            or int(self.edge_offsets[-1]) != edge_count
            or bool(np.any(self.edge_offsets[1:] < self.edge_offsets[:-1]))
        ):
            raise ValueError("packed Kimi entry edge offsets are invalid")
        if not all(
            column.size == edge_count
            for column in (
                self.edge_continuation_program_ids,
                self.edge_choice_effect_ids,
            )
        ):
            raise ValueError("packed Kimi edge columns differ")
        if (
            self.label_offsets.size != edge_count + 1
            or int(self.label_offsets[0]) != 0
            or int(self.label_offsets[-1]) != label_count
            or bool(np.any(self.label_offsets[1:] < self.label_offsets[:-1]))
            or self.label_values.size != label_count
            or bool(np.any(self.label_kinds > self._SPECIAL_KIND))
        ):
            raise ValueError("packed Kimi label columns are invalid")
        if (
            self.semantic_offsets.size != edge_count + 1
            or int(self.semantic_offsets[0]) != 0
            or int(self.semantic_offsets[-1]) != semantic_count
            or bool(np.any(self.semantic_offsets[1:] < self.semantic_offsets[:-1]))
            or self.semantic_alternative_ids.size != semantic_count
            or self.semantic_occurrence_ids.size != semantic_count
        ):
            raise ValueError("packed Kimi semantic columns are invalid")
        if edge_count and (
            bool(np.any(self.edge_target_core_ids >= core_count))
            or bool(
                np.any(
                    self.edge_continuation_program_ids
                    >= len(self.continuation_programs)
                )
            )
            or bool(np.any(self.edge_choice_effect_ids >= len(self.choice_effects)))
        ):
            raise ValueError("packed Kimi edge references an unknown program")
        if (
            self.metrics.edge_count != edge_count
            or self.metrics.label_count != label_count
        ):
            raise ValueError("packed Kimi entry metrics are inconsistent")
        self._entry_cache = [None] * core_count if self._MEMOIZE_RECIPES else None
        self._edge_cache = [None] * edge_count if self._MEMOIZE_RECIPES else None

    @classmethod
    def from_entries(
        cls,
        entries: Sequence[ParametricKimiKernelEntry],
    ) -> PackedParametricKimiEntries:
        if isinstance(entries, cls):
            return entries
        return cls._from_rows(
            (
                entry.source_core_id,
                entry.partition_id,
                entry.source_continuation_count,
                (
                    (
                        edge.labels,
                        edge.target_core_id,
                        edge.continuation_program,
                        edge.choice_effect,
                        edge.semantic_alternatives,
                    )
                    for edge in entry.edges
                ),
            )
            for entry in entries
        )

    @classmethod
    def _from_rows(cls, rows) -> PackedParametricKimiEntries:
        """Single packing implementation for public entries and compiler rows.

        Compiler rows avoid creating rich edge objects only to unpack them here.
        Ordering, program interning, metrics and constructor validation are shared.
        """
        partition_ids: list[int] = []
        continuation_counts: list[int] = []
        edge_offsets = [0]
        targets: list[int] = []
        continuation_ids: list[int] = []
        choice_ids: list[int] = []
        label_offsets = [0]
        label_kinds: list[int] = []
        label_values: list[int] = []
        semantic_offsets = [0]
        semantic_choice_ids: list[int] = []
        semantic_alternative_ids: list[int] = []
        semantic_occurrence_ids: list[int] = []
        continuation_programs: list[ContinuationProgram] = []
        continuation_id_by_program: dict[ContinuationProgram, int] = {}
        choice_effects: list[ChoiceEffectProgram] = []
        choice_id_by_effect: dict[ChoiceEffectProgram, int] = {}
        continuation_table_entries = 0
        choice_steps = 0
        choice_program_count = 0
        choice_ops = 0
        semantic_events = 0
        for expected_core, (
            source_core,
            partition_id,
            continuation_count,
            edges,
        ) in enumerate(rows):
            if source_core != expected_core:
                raise ValueError("Kimi entry table is not indexed by source core")
            partition_ids.append(partition_id)
            continuation_counts.append(continuation_count)
            for (
                labels,
                target,
                continuation_program,
                choice_effect,
                semantic_alternatives,
            ) in edges:
                targets.append(target)
                continuation_id = continuation_id_by_program.get(continuation_program)
                if continuation_id is None:
                    continuation_id = len(continuation_programs)
                    continuation_id_by_program[continuation_program] = continuation_id
                    continuation_programs.append(continuation_program)
                continuation_ids.append(continuation_id)
                choice_id = choice_id_by_effect.get(choice_effect)
                if choice_id is None:
                    choice_id = len(choice_effects)
                    choice_id_by_effect[choice_effect] = choice_id
                    choice_effects.append(choice_effect)
                choice_ids.append(choice_id)
                for label in labels:
                    if label.kind == "ordinary":
                        label_kinds.append(cls._ORDINARY_KIND)
                    elif label.kind == "special":
                        label_kinds.append(cls._SPECIAL_KIND)
                    else:
                        raise ValueError("unknown parametric token label kind")
                    label_values.append(label.value)
                label_offsets.append(len(label_values))
                for alternative in semantic_alternatives:
                    semantic_choice_ids.append(alternative.choice_id)
                    semantic_alternative_ids.append(alternative.alternative_id)
                    semantic_occurrence_ids.append(alternative.occurrence_id)
                semantic_offsets.append(len(semantic_choice_ids))
                continuation_table_entries += len(continuation_program.target_table)
                semantic_events += len(semantic_alternatives)
                choice_steps += len(choice_effect.steps)
                for step in choice_effect.steps:
                    choice_program_count += len(step.programs)
                    choice_ops += sum(len(program.ops) for program in step.programs)
            edge_offsets.append(len(targets))
        arrays = tuple(
            np.asarray(values, dtype=dtype)
            for values, dtype in (
                (partition_ids, np.uint32),
                (continuation_counts, np.uint32),
                (edge_offsets, np.uint32),
                (targets, np.uint32),
                (continuation_ids, np.uint32),
                (choice_ids, np.uint32),
                (label_offsets, np.uint32),
                (label_kinds, np.uint8),
                (label_values, np.uint32),
                (semantic_offsets, np.uint32),
                (semantic_choice_ids, np.uint32),
                (semantic_alternative_ids, np.uint32),
                (semantic_occurrence_ids, np.uint32),
            )
        )
        return cls(
            *arrays,
            tuple(continuation_programs),
            tuple(choice_effects),
            PackedParametricKimiEntryMetrics(
                edge_count=len(targets),
                label_count=len(label_values),
                continuation_table_entries=continuation_table_entries,
                semantic_events=semantic_events,
                choice_steps=choice_steps,
                choice_programs=choice_program_count,
                choice_ops=choice_ops,
            ),
        )

    def __len__(self) -> int:
        return int(self.partition_ids.size)

    def edge_count(self, core_id: int) -> int:
        if not 0 <= core_id < len(self):
            raise IndexError(core_id)
        return int(self.edge_offsets[core_id + 1] - self.edge_offsets[core_id])

    @property
    def partition_id_tuple(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self.partition_ids)

    @property
    def maximum_source_continuation_count(self) -> int:
        return int(self.source_continuation_counts.max(initial=1)) if len(self) else 1

    @property
    def resident_bytes(self) -> int:
        return sum(
            int(array.nbytes)
            for array in (
                self.partition_ids,
                self.source_continuation_counts,
                self.edge_offsets,
                self.edge_target_core_ids,
                self.edge_continuation_program_ids,
                self.edge_choice_effect_ids,
                self.label_offsets,
                self.label_kinds,
                self.label_values,
                self.semantic_offsets,
                self.semantic_choice_ids,
                self.semantic_alternative_ids,
                self.semantic_occurrence_ids,
            )
        )

    def _edge(self, edge_id: int) -> ParametricKimiEdgeTemplate:
        known = self._edge_cache[edge_id] if self._edge_cache is not None else None
        if known is not None:
            return known
        label_start = int(self.label_offsets[edge_id])
        label_stop = int(self.label_offsets[edge_id + 1])
        labels = tuple(
            ParametricTokenLabel(
                (
                    "ordinary"
                    if int(self.label_kinds[index]) == self._ORDINARY_KIND
                    else "special"
                ),
                int(self.label_values[index]),
            )
            for index in range(label_start, label_stop)
        )
        semantic_start = int(self.semantic_offsets[edge_id])
        semantic_stop = int(self.semantic_offsets[edge_id + 1])
        semantic = tuple(
            ParametricSemanticAlternative(
                int(self.semantic_choice_ids[index]),
                int(self.semantic_alternative_ids[index]),
                int(self.semantic_occurrence_ids[index]),
            )
            for index in range(semantic_start, semantic_stop)
        )
        edge = ParametricKimiEdgeTemplate(
            labels=labels,
            target_core_id=int(self.edge_target_core_ids[edge_id]),
            continuation_program=self.continuation_programs[
                int(self.edge_continuation_program_ids[edge_id])
            ],
            choice_effect=self.choice_effects[
                int(self.edge_choice_effect_ids[edge_id])
            ],
            semantic_alternatives=semantic,
        )
        if self._edge_cache is not None:
            self._edge_cache[edge_id] = edge
        return edge

    def __getitem__(
        self,
        index: int | slice,
    ) -> ParametricKimiKernelEntry | tuple[ParametricKimiKernelEntry, ...]:
        if isinstance(index, slice):
            return tuple(self[item] for item in range(*index.indices(len(self))))
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        known = self._entry_cache[index] if self._entry_cache is not None else None
        if known is not None:
            return known
        edge_start = int(self.edge_offsets[index])
        edge_stop = int(self.edge_offsets[index + 1])
        entry = ParametricKimiKernelEntry(
            source_core_id=index,
            partition_id=int(self.partition_ids[index]),
            source_continuation_count=int(self.source_continuation_counts[index]),
            edges=tuple(
                self._edge(edge_id) for edge_id in range(edge_start, edge_stop)
            ),
        )
        if self._entry_cache is not None:
            self._entry_cache[index] = entry
        return entry


@dataclass(frozen=True, slots=True)
class ParametricHorizonMetrics:
    """Small integer audit of H-dependent reachability work."""

    requested_horizon: int
    positions_visited: int
    positions_reused: int
    frontier_fixed_point_position: int | None
    reused_fixed_point: bool
    frontier_state_visits: int
    frontier_edge_visits: int
    choice_environment_applications: int
    frontier_cells_by_position: tuple[int, ...]
    temporary_continuation_mapping_entries: int
    active_continuation_pairs: int
    stored_continuation_table_entries: int
    native_setup_nanoseconds: int = 0
    native_traversal_nanoseconds: int = 0
    native_productivity_nanoseconds: int = 0
    native_packing_nanoseconds: int = 0


@dataclass(frozen=True, slots=True)
class _PackedReachabilityRows(Sequence[tuple[int, int, int]]):
    """Lazy coordinate attachment for one compact native topology view."""

    state_coordinates: tuple[tuple[int, int], ...]
    active_row_ids: Sequence[int]
    environment_bits: PackedEnvironmentBitRows
    state_local_core_ids: np.ndarray | None = None
    state_continuation_ids: np.ndarray | None = None
    core_count: int | None = None

    def __post_init__(self) -> None:
        if len(self.active_row_ids) != len(self.environment_bits):
            raise ValueError("packed reachability row columns differ")
        if any(
            row_id < 0 or row_id >= len(self.state_coordinates)
            for row_id in self.active_row_ids
        ):
            raise ValueError("packed reachability references an unknown state row")
        if tuple(sorted(self.active_row_ids)) != self.active_row_ids:
            raise ValueError("packed reachability row IDs must be ordered")
        packed_columns = (
            self.state_local_core_ids,
            self.state_continuation_ids,
            self.core_count,
        )
        if any(value is None for value in packed_columns) and any(
            value is not None for value in packed_columns
        ):
            raise ValueError("packed reachability state columns differ")

    @classmethod
    def _from_trusted_native(
        cls,
        *,
        state_coordinates: tuple[tuple[int, int], ...],
        active_row_ids: PackedUInt32Rows,
        environment_bits: PackedEnvironmentBitRows,
        state_local_core_ids: np.ndarray | None = None,
        state_continuation_ids: np.ndarray | None = None,
        core_count: int | None = None,
    ) -> _PackedReachabilityRows:
        value = object.__new__(cls)
        object.__setattr__(value, "state_coordinates", state_coordinates)
        object.__setattr__(value, "active_row_ids", active_row_ids)
        object.__setattr__(value, "environment_bits", environment_bits)
        object.__setattr__(value, "state_local_core_ids", state_local_core_ids)
        object.__setattr__(value, "state_continuation_ids", state_continuation_ids)
        object.__setattr__(value, "core_count", core_count)
        return value

    def __len__(self) -> int:
        return len(self.active_row_ids)

    def __getitem__(
        self,
        index: int | slice,
    ) -> tuple[int, int, int] | tuple[tuple[int, int, int], ...]:
        if isinstance(index, slice):
            return tuple(
                self[position] for position in range(*index.indices(len(self)))
            )
        position = int(index)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError("packed reachability row index out of range")
        core_id, continuation_id = self.state_coordinates[self.active_row_ids[position]]
        return core_id, continuation_id, self.environment_bits[position]

    def __iter__(self) -> Iterator[tuple[int, int, int]]:
        for row_id, environment_bits in zip(
            self.active_row_ids,
            self.environment_bits,
            strict=True,
        ):
            core_id, continuation_id = self.state_coordinates[row_id]
            yield core_id, continuation_id, environment_bits

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, _PackedReachabilityRows):
            return (
                self.state_coordinates is other.state_coordinates
                and self.active_row_ids == other.active_row_ids
                and self.environment_bits == other.environment_bits
            ) or tuple(self) == tuple(other)
        if not isinstance(other, Sequence) or len(other) != len(self):
            return False
        return all(left == right for left, right in zip(self, other, strict=True))


@dataclass(frozen=True, slots=True)
class ParametricReachability:
    """CSR-like rows with one environment bitset per core/continuation."""

    rows: Sequence[tuple[int, int, int]]
    cell_count: int

    def __post_init__(self) -> None:
        if tuple(sorted(self.rows)) != self.rows:
            raise ValueError("parametric reachability rows must be ordered")
        if any(
            environment_bits <= 0
            for _core, _continuation, environment_bits in self.rows
        ):
            raise ValueError("parametric reachability rows must be non-empty")
        if (
            sum(bits.bit_count() for _core, _continuation, bits in self.rows)
            != self.cell_count
        ):
            raise ValueError("parametric reachability cell count is inconsistent")

    @classmethod
    def _from_trusted_native(
        cls,
        *,
        state_coordinates: tuple[tuple[int, int], ...],
        active_row_ids: PackedUInt32Rows,
        environment_bits: PackedEnvironmentBitRows,
        cell_count: int,
        state_local_core_ids: np.ndarray | None = None,
        state_continuation_ids: np.ndarray | None = None,
        core_count: int | None = None,
    ) -> ParametricReachability:
        """Attach rows already proved by the exact packed reroot primitive.

        The public constructor remains defensive.  The native primitive emits
        row IDs in canonical order, non-empty reachability words and exact
        novel-frontier counts; sorting and recounting every large Python
        integer here would only repeat those authoritative checks on the hot
        arbitrary-start path.
        """

        value = object.__new__(cls)
        object.__setattr__(
            value,
            "rows",
            _PackedReachabilityRows._from_trusted_native(
                state_coordinates=state_coordinates,
                active_row_ids=active_row_ids,
                environment_bits=environment_bits,
                state_local_core_ids=state_local_core_ids,
                state_continuation_ids=state_continuation_ids,
                core_count=core_count,
            ),
        )
        object.__setattr__(value, "cell_count", cell_count)
        return value

    def iter_coordinates(self):
        for core_id, continuation_id, environment_bits in self.rows:
            while environment_bits:
                least = environment_bits & -environment_bits
                yield core_id, continuation_id, least.bit_length() - 1
                environment_bits ^= least

    def contains(
        self,
        core_id: int,
        continuation_id: int,
        environment_id: int,
    ) -> bool:
        """Return whether one exact coordinate is present in the CSR rows."""

        position = bisect_left(self.rows, (core_id, continuation_id, 0))
        if position >= len(self.rows):
            return False
        row_core, row_continuation, environment_bits = self.rows[position]
        return (
            row_core == core_id
            and row_continuation == continuation_id
            and bool(environment_bits & (1 << environment_id))
        )

    @property
    def local_core_count(self) -> int:
        return len({core_id for core_id, _continuation, _bits in self.rows})

    @property
    def core_continuation_count(self) -> int:
        return len(self.rows)

    @property
    def environment_count(self) -> int:
        environment_bits = 0
        for _core_id, _continuation_id, row_bits in self.rows:
            environment_bits |= row_bits
        return environment_bits.bit_count()


@dataclass(frozen=True, slots=True)
class ParametricKimiKernel:
    entries: Sequence[ParametricKimiKernelEntry]
    partitions: tuple[PackedKernelPartition, ...]
    ordinary_token_ids: tuple[int, ...]
    tokenizer_fingerprint: str
    reachability: ParametricReachability
    productive_environment_bits: Sequence[int]
    semantic_choice_specs: tuple[SemanticChoiceSpec, ...]
    semantic_choice_depths: tuple[int, ...]
    start_coordinate: tuple[int, int, int]
    horizon_metrics: ParametricHorizonMetrics
    materialized_continuation_pairs: int = 0
    materialized_choice_pairs: int = 0
    native_schema_snapshot: object | None = field(
        default=None, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        if len(self.semantic_choice_depths) != len(self.semantic_choice_specs):
            raise ValueError(
                "semantic choice depths differ from the semantic spec table"
            )
        if any(depth < 0 for depth in self.semantic_choice_depths):
            raise ValueError("semantic choice depths must be non-negative")
        if len(self.productive_environment_bits) != len(self.reachability.rows):
            raise ValueError("productive environment rows differ from reachability")
        if isinstance(
            self.reachability.rows,
            _PackedReachabilityRows,
        ) and isinstance(
            self.productive_environment_bits,
            PackedEnvironmentBitRows,
        ):
            return
        if any(
            productive_bits & ~source_bits
            for (_core, _continuation, source_bits), productive_bits in zip(
                self.reachability.rows,
                self.productive_environment_bits,
                strict=True,
            )
        ):
            raise ValueError("productive environments exceed reachable environments")

    def entry(self, core_id: int) -> ParametricKimiKernelEntry:
        return self.entries[core_id]


@dataclass(frozen=True, slots=True)
class ParametricRerootableStateRow:
    """One environment-parametric row in a rerootable transition base.

    The row deliberately omits choice-environment IDs.  Those IDs are
    request/runtime values and can be exponentially numerous for any-order
    objects.  A row instead stores exact symbolic choice programs and lets an
    H-specific view apply them only to the environments reachable from its
    concrete start coordinate.
    """

    local_core_id: int
    continuation_id: int
    transition_target_rows: tuple[int, ...]
    transition_choice_effect_ids: tuple[int, ...]
    productivity_mode: str
    productivity_choice_effect: ChoiceEffectProgram | None = None

    def __post_init__(self) -> None:
        if len(self.transition_target_rows) != len(self.transition_choice_effect_ids):
            raise ValueError("rerootable transition targets and effects differ")
        if self.productivity_mode not in {
            "none",
            "environment_zero",
            "identity",
            "choice_guard",
        }:
            raise ValueError("unknown rerootable productivity mode")
        if (self.productivity_mode == "choice_guard") != (
            self.productivity_choice_effect is not None
        ):
            raise ValueError("rerootable productivity guard is inconsistent")


@dataclass(frozen=True, slots=True)
class PackedRerootableGraph:
    """CSR transition geometry used only to derive compact start views."""

    row_offsets: np.ndarray
    transition_target_rows: np.ndarray
    transition_choice_effect_ids: np.ndarray
    productivity_modes: np.ndarray
    productivity_choice_effect_ids: np.ndarray
    state_local_core_ids: np.ndarray
    state_continuation_ids: np.ndarray
    row_only: bool

    @classmethod
    def build(
        cls,
        rows: tuple[ParametricRerootableStateRow, ...],
        productivity_effect_ids: tuple[int, ...],
    ) -> PackedRerootableGraph:
        if len(rows) != len(productivity_effect_ids):
            raise ValueError("rerootable productivity IDs differ from rows")
        from ...native.symbolic_schema import pack_rerootable_graph

        native = pack_rerootable_graph(rows, productivity_effect_ids)
        if native is not None:
            return cls(*native)
        offsets = [0]
        targets = []
        effects = []
        modes = {"none": 0, "environment_zero": 1, "identity": 2, "choice_guard": 3}
        for row in rows:
            targets.extend(row.transition_target_rows)
            effects.extend(row.transition_choice_effect_ids)
            offsets.append(len(targets))
        arrays = (
            np.asarray(offsets, dtype=np.uint32),
            np.asarray(targets, dtype=np.uint32),
            np.asarray(effects, dtype=np.int32),
            np.asarray([modes[row.productivity_mode] for row in rows], dtype=np.uint8),
            np.asarray(productivity_effect_ids, dtype=np.int32),
            np.asarray([row.local_core_id for row in rows], dtype=np.uint32),
            np.asarray([row.continuation_id for row in rows], dtype=np.uint32),
        )
        for array in arrays:
            array.setflags(write=False)
        row_only = all(
            effect_id < 0
            for row in rows
            for effect_id in row.transition_choice_effect_ids
        ) and all(row.productivity_mode != "choice_guard" for row in rows)
        return cls(*arrays, row_only=row_only)

    def __post_init__(self) -> None:
        arrays = (
            (self.row_offsets, np.dtype(np.uint32)),
            (self.transition_target_rows, np.dtype(np.uint32)),
            (self.transition_choice_effect_ids, np.dtype(np.int32)),
            (self.productivity_modes, np.dtype(np.uint8)),
            (self.productivity_choice_effect_ids, np.dtype(np.int32)),
            (self.state_local_core_ids, np.dtype(np.uint32)),
            (self.state_continuation_ids, np.dtype(np.uint32)),
        )
        for array, dtype in arrays:
            if array.dtype != dtype or array.ndim != 1 or not array.flags.c_contiguous:
                raise ValueError("rerootable CSR arrays have an invalid representation")
        row_count = self.productivity_modes.size
        if self.row_offsets.size != row_count + 1:
            raise ValueError("rerootable CSR offsets differ from row count")
        if (
            self.transition_target_rows.size != self.transition_choice_effect_ids.size
            or self.productivity_choice_effect_ids.size != row_count
            or self.state_local_core_ids.size != row_count
            or self.state_continuation_ids.size != row_count
        ):
            raise ValueError("rerootable CSR columns have inconsistent lengths")
        if self.row_offsets.size and (
            int(self.row_offsets[0]) != 0
            or int(self.row_offsets[-1]) != self.transition_target_rows.size
            or bool(np.any(self.row_offsets[1:] < self.row_offsets[:-1]))
        ):
            raise ValueError("rerootable CSR offsets are not ordered")
        if self.transition_target_rows.size and bool(
            np.any(self.transition_target_rows >= row_count)
        ):
            raise ValueError("rerootable CSR target is outside its row table")
        if self.productivity_modes.size and bool(np.any(self.productivity_modes > 3)):
            raise ValueError("rerootable CSR productivity mode is unknown")
        exact_row_only = bool(
            not np.any(self.transition_choice_effect_ids >= 0)
            and not np.any(self.productivity_modes == 3)
        )
        if self.row_only != exact_row_only:
            raise ValueError("rerootable CSR row-only capability is inconsistent")

    @property
    def resident_bytes(self) -> int:
        return sum(
            int(array.nbytes)
            for array in (
                self.row_offsets,
                self.transition_target_rows,
                self.transition_choice_effect_ids,
                self.productivity_modes,
                self.productivity_choice_effect_ids,
                self.state_local_core_ids,
                self.state_continuation_ids,
            )
        )


@dataclass(frozen=True, slots=True, eq=False)
class PackedStateCoordinates(Sequence[tuple[int, int]]):
    """Compatibility indexing, with no retained per-state Python tuples."""

    graph: PackedRerootableGraph

    def __len__(self) -> int:
        return int(self.graph.state_local_core_ids.size)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        index = integer_index(index)
        return (
            int(self.graph.state_local_core_ids[index]),
            int(self.graph.state_continuation_ids[index]),
        )

    def __eq__(self, other: object) -> bool:
        if self is other or (
            isinstance(other, PackedStateCoordinates) and self.graph is other.graph
        ):
            return True
        return (
            isinstance(other, Sequence)
            and len(self) == len(other)
            and all(a == b for a, b in zip(self, other, strict=True))
        )


@dataclass(frozen=True, slots=True, eq=False)
class PackedRerootableStateRows(Sequence[ParametricRerootableStateRow]):
    """Legacy fallback view. Native cold/warm paths never instantiate rows."""

    graph: PackedRerootableGraph
    choice_effects: tuple[ChoiceEffectProgram, ...]

    def __len__(self) -> int:
        return int(self.graph.productivity_modes.size)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        index = integer_index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("packed state row out of range")
        graph = self.graph
        first, last = graph.row_offsets[index : index + 2]
        effect = int(graph.productivity_choice_effect_ids[index])
        return ParametricRerootableStateRow(
            int(graph.state_local_core_ids[index]),
            int(graph.state_continuation_ids[index]),
            tuple(map(int, graph.transition_target_rows[first:last])),
            tuple(map(int, graph.transition_choice_effect_ids[first:last])),
            ("none", "environment_zero", "identity", "choice_guard")[
                int(graph.productivity_modes[index])
            ],
            None if effect < 0 else self.choice_effects[effect],
        )

    def __eq__(self, other: object) -> bool:
        if self is other or (
            isinstance(other, PackedRerootableStateRows)
            and self.graph is other.graph
            and self.choice_effects is other.choice_effects
        ):
            return True
        return (
            isinstance(other, Sequence)
            and len(self) == len(other)
            and all(a == b for a, b in zip(self, other, strict=True))
        )


@dataclass(frozen=True, slots=True)
class ParametricRerootableBaseMetrics:
    """Bounded audit for one start-independent symbolic graph closure."""

    state_count: int
    transition_count: int
    breadth_first_layers: int
    maximum_frontier_states: int
    state_limit: int
    transition_limit: int


class ParametricRerootableBaseLimitError(RuntimeError):
    """A finite rerootable-base build exceeded its declared exactness cap."""


CANONICAL_CLASSIFIER_PACK_LAYOUT_VERSION = "fa_decode.canonical-classifier-pack.v3"


@dataclass(frozen=True, slots=True)
class CanonicalClassifierPack:
    """Schema-wide canonical token classifier inputs.

    This portable value deliberately contains no active labels, groups,
    start/H geometry, terminal/productive state, workspace, or execution-plan
    data.  Compact membership encodings are normalized exactly once when the
    rerootable schema bundle is built or hydrated.
    """

    layout_version: str
    tokenizer_fingerprint: str
    partition_fingerprints: tuple[str, ...]
    full_partition_plan_identity: str
    ordinary_token_ids: np.ndarray
    partition_defaults: np.ndarray
    partition_override_offsets: np.ndarray
    override_outcomes: np.ndarray
    membership_offsets: np.ndarray
    membership_tokens_u32be: bytes = field(repr=False)
    source_encoded_membership_bytes: int
    membership_row_ids: np.ndarray | None = field(default=None, repr=False)

    @property
    def resident_bytes(self) -> int:
        return int(
            512
            + sum(
                value.nbytes
                for value in (
                    self.ordinary_token_ids,
                    self.partition_defaults,
                    self.partition_override_offsets,
                    self.override_outcomes,
                    self.membership_offsets,
                )
            )
            + len(self.membership_tokens_u32be)
            + (0 if self.membership_row_ids is None else self.membership_row_ids.nbytes)
            + 80 * len(self.partition_fingerprints)
        )


def build_canonical_classifier_pack(
    base: ParametricRerootableTransitionBase,
    reduction_base: object,
) -> CanonicalClassifierPack:
    """Publish compiler-owned membership columns without content attestation."""
    from ...native.symbolic_schema import canonical_classifier_columns

    full_plan = getattr(reduction_base, "full_partition_plan", None)
    full_controls = None if full_plan is None else full_plan.device_controls
    full_plan_identity = None if full_controls is None else full_controls.cache_key
    if full_plan_identity is None:
        raise ValueError("canonical classifier full partition plan has no identity")
    ordinary = np.asarray(base.ordinary_token_ids, dtype=np.dtype("<u4"))
    if ordinary.ndim != 1 or not ordinary.flags.c_contiguous:
        raise ValueError("canonical classifier ordinary tokens are not packed")
    if ordinary.size > 1 and bool(np.any(ordinary[1:] <= ordinary[:-1])):
        raise ValueError("canonical classifier ordinary tokens are not ordered")
    columns = canonical_classifier_columns(base.partitions, shared_rows=True)
    columns = (
        *(np.frombuffer(column, dtype=np.dtype("<u4")) for column in columns[:4]),
        *columns[4:7],
        np.frombuffer(columns[7], dtype=np.dtype("<u4")),
    )
    (
        default_array,
        partition_offset_array,
        outcome_array,
        membership_offset_array,
        raw_memberships,
        encoded_bytes,
        partition_fingerprints,
        row_ids,
    ) = columns
    for array in (
        ordinary,
        default_array,
        partition_offset_array,
        outcome_array,
        membership_offset_array,
        row_ids,
    ):
        array.setflags(write=False)
    return CanonicalClassifierPack(
        layout_version=CANONICAL_CLASSIFIER_PACK_LAYOUT_VERSION,
        tokenizer_fingerprint=base.tokenizer_fingerprint,
        partition_fingerprints=partition_fingerprints,
        full_partition_plan_identity=full_plan_identity,
        ordinary_token_ids=ordinary,
        partition_defaults=default_array,
        partition_override_offsets=partition_offset_array,
        override_outcomes=outcome_array,
        membership_offsets=membership_offset_array,
        membership_tokens_u32be=raw_memberships,
        source_encoded_membership_bytes=encoded_bytes,
        membership_row_ids=row_ids,
    )


def validate_canonical_classifier_pack(
    pack: CanonicalClassifierPack,
    base: ParametricRerootableTransitionBase,
    reduction_base: object,
    *,
    verify_memberships: bool = True,
) -> None:
    """Validate restored packs fully; compiler-owned writes reuse certificates.

    The trusted caller must first verify the compiler's pinned object identities.
    Restored/external packs always use the default full content validation.
    """

    if pack.layout_version != CANONICAL_CLASSIFIER_PACK_LAYOUT_VERSION:
        raise ValueError("canonical classifier pack layout version changed")
    native_owner = getattr(pack, "native_schema_snapshot", None)
    if native_owner is not None:
        if (
            getattr(base.entries, "snapshot", None) is not native_owner
            or reduction_base.native_schema_snapshot is not native_owner
            or pack.tokenizer_fingerprint != base.tokenizer_fingerprint
        ):
            raise ValueError("native classifier owner changed")
        return
    fingerprints = tuple(
        partition.artifact_fingerprint for partition in base.partitions
    )
    if (
        pack.tokenizer_fingerprint != base.tokenizer_fingerprint
        or pack.partition_fingerprints != fingerprints
    ):
        raise ValueError("canonical classifier pack schema identity changed")
    if getattr(reduction_base, "partition_fingerprints", None) != fingerprints:
        raise ValueError("canonical classifier reduction base changed")
    full_plan = getattr(reduction_base, "full_partition_plan", None)
    if (
        full_plan is None
        or full_plan.ordinary_memberships.key.tokenizer_fingerprint
        != base.tokenizer_fingerprint
    ):
        raise ValueError("canonical classifier full partition plan changed")
    full_controls = full_plan.device_controls
    if (
        full_controls is None
        or pack.full_partition_plan_identity != full_controls.cache_key
    ):
        raise ValueError("canonical classifier full partition plan identity changed")
    ordinary = pack.ordinary_token_ids
    arrays = (
        (ordinary, np.dtype("<u4")),
        (pack.partition_defaults, np.dtype("<u4")),
        (pack.partition_override_offsets, np.dtype("<u4")),
        (pack.override_outcomes, np.dtype("<u4")),
        (pack.membership_offsets, np.dtype("<u4")),
    )
    row_ids = pack.membership_row_ids
    if row_ids is not None:
        arrays += ((row_ids, np.dtype("<u4")),)
    if any(
        value.dtype != dtype
        or value.ndim != 1
        or not value.flags.c_contiguous
        or value.flags.writeable
        for value, dtype in arrays
    ):
        raise ValueError("canonical classifier pack array layout changed")
    if tuple(int(value) for value in ordinary) != base.ordinary_token_ids:
        raise ValueError("canonical classifier ordinary universe changed")
    partition_count = len(base.partitions)
    override_count = sum(
        len(partition.override_groups) for partition in base.partitions
    )
    if (
        pack.partition_defaults.size != partition_count
        or pack.partition_override_offsets.size != partition_count + 1
        or pack.partition_override_offsets[0] != 0
        or int(pack.partition_override_offsets[-1]) != override_count
        or pack.override_outcomes.size != override_count
        or pack.membership_offsets.size == 0
        or (row_ids is None and pack.membership_offsets.size != override_count + 1)
        or (
            row_ids is not None
            and (
                row_ids.size != override_count
                or (
                    row_ids.size
                    and int(row_ids.max()) >= pack.membership_offsets.size - 1
                )
            )
        )
        or pack.membership_offsets[0] != 0
        or int(pack.membership_offsets[-1]) * 4 != len(pack.membership_tokens_u32be)
    ):
        raise ValueError("canonical classifier pack cardinality changed")
    if not verify_memberships:
        # These immutable memberships were certified during construction. The
        # codec has already checked every component's exact compiler owner.
        return
    expected_defaults = []
    expected_outcomes = []
    expected_source_encoded_bytes = 0
    checked_rows = set()
    source_sizes = {}
    index = 0
    for partition_index, partition in enumerate(base.partitions):
        expected_defaults.append(int(partition.default_outcome))
        if int(pack.partition_override_offsets[partition_index]) != index:
            raise ValueError("canonical classifier partition order changed")
        for outcome, membership in partition.override_groups:
            member_id = id(membership)
            if member_id not in source_sizes:
                source_sizes[member_id] = len(membership.uint32_be)
            expected_source_encoded_bytes += source_sizes[member_id]
            if int(pack.override_outcomes[index]) != int(outcome):
                raise ValueError("canonical classifier outcome order changed")
            row = index if row_ids is None else int(row_ids[index])
            start = int(pack.membership_offsets[row]) * 4
            stop = int(pack.membership_offsets[row + 1]) * 4
            check_key = (row, id(membership))
            if check_key in checked_rows:
                expected_outcomes.append(int(outcome))
                index += 1
                continue
            raw = pack.membership_tokens_u32be[start:stop]
            if len(raw) != 4 * membership.count:
                raise ValueError("canonical classifier row count changed")
            if raw != membership.uint32_be:
                raise ValueError("canonical classifier row contents changed")
            values = np.frombuffer(raw, dtype=np.dtype(">u4"))
            if values.size > 1 and bool(np.any(values[1:] <= values[:-1])):
                raise ValueError("canonical classifier row order changed")
            positions = np.searchsorted(ordinary, values.astype(np.uint32, copy=False))
            if bool(np.any(positions >= ordinary.size)) or (
                values.size
                and bool(
                    np.any(ordinary[positions] != values.astype(np.uint32, copy=False))
                )
            ):
                raise ValueError("canonical classifier row exceeds ordinary universe")
            expected_outcomes.append(int(outcome))
            checked_rows.add(check_key)
            index += 1
    if pack.source_encoded_membership_bytes != expected_source_encoded_bytes:
        raise ValueError("canonical classifier source byte accounting changed")
    if not np.array_equal(
        pack.partition_defaults,
        np.asarray(expected_defaults, dtype=np.dtype("<u4")),
    ) or not np.array_equal(
        pack.override_outcomes,
        np.asarray(expected_outcomes, dtype=np.dtype("<u4")),
    ):
        raise ValueError("canonical classifier pack values changed")


@dataclass(frozen=True, slots=True)
class ParametricRerootableTransitionBase:
    """Start-independent factored transitions for exact compact H views.

    This is explicitly *not* a universal executor kernel.  It contains every finite
    ``(local_core, continuation)`` row reachable when choice guards are kept
    symbolic, plus the token/continuation/choice programs shared by all
    starts.  ``materialize_horizon_view`` applies those programs to one real
    choice environment and returns the ordinary compact
    :class:`ParametricKimiKernel` consumed by the existing runtime.
    """

    entries: Sequence[ParametricKimiKernelEntry]
    partitions: tuple[PackedKernelPartition, ...]
    ordinary_token_ids: tuple[int, ...]
    tokenizer_fingerprint: str
    semantic_choice_specs: tuple[SemanticChoiceSpec, ...]
    semantic_choice_depths: tuple[int, ...]
    state_coordinates: Sequence[tuple[int, int]]
    state_rows: Sequence[ParametricRerootableStateRow]
    packed_graph: PackedRerootableGraph
    choice_effects: tuple[ChoiceEffectProgram, ...]
    packed_choice_effects: PackedChoiceEffects
    initial_coordinate: tuple[int, int, int]
    metrics: ParametricRerootableBaseMetrics
    materialized_continuation_pairs: int = 0
    _resident_accounting_bytes: int | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        coordinates = self.state_coordinates
        if isinstance(self.state_rows, PackedRerootableStateRows):
            self._validate_packed_state_owner()
            return
        if not coordinates or tuple(sorted(coordinates)) != coordinates:
            raise ValueError("rerootable state rows must be non-empty and ordered")
        if coordinates != tuple(
            (row.local_core_id, row.continuation_id) for row in self.state_rows
        ):
            raise ValueError("rerootable coordinate index differs from state rows")
        if len(set(coordinates)) != len(coordinates):
            raise ValueError("rerootable state rows must be unique")
        if self.initial_coordinate[:2] not in set(coordinates):
            raise ValueError("rerootable base does not contain its initial state")
        if len(self.semantic_choice_depths) != len(self.semantic_choice_specs):
            raise ValueError("rerootable semantic choice metadata differs")
        for row in self.state_rows:
            if not 0 <= row.local_core_id < len(self.entries):
                raise ValueError("rerootable row references an unknown local core")
            source_continuation_count = (
                int(self.entries.source_continuation_counts[row.local_core_id])
                if isinstance(self.entries, PackedParametricKimiEntries)
                else self.entries[row.local_core_id].source_continuation_count
            )
            if not 0 <= row.continuation_id < source_continuation_count:
                raise ValueError("rerootable row references an unknown continuation")
            if any(
                target < 0 or target >= len(self.state_rows)
                for target in row.transition_target_rows
            ):
                raise ValueError("rerootable row references an unknown target")
            if any(
                effect_id < -1 or effect_id >= len(self.choice_effects)
                for effect_id in row.transition_choice_effect_ids
            ):
                raise ValueError("rerootable row references an unknown choice effect")
        if self.metrics.state_count != len(self.state_rows):
            raise ValueError("rerootable state metric is inconsistent")
        if self.metrics.transition_count != sum(
            len(row.transition_target_rows) for row in self.state_rows
        ):
            raise ValueError("rerootable transition metric is inconsistent")
        if self.packed_graph.productivity_modes.size != len(self.state_rows):
            raise ValueError("rerootable packed graph differs from state rows")

    def _validate_packed_state_owner(self) -> None:
        """Validate typed columns without reconstructing rows/edge tuples."""
        graph = self.packed_graph
        if (
            not isinstance(self.state_coordinates, PackedStateCoordinates)
            or self.state_coordinates.graph is not graph
            or self.state_rows.graph is not graph
            or self.state_rows.choice_effects is not self.choice_effects
        ):
            raise ValueError("packed state views lost their schema owner")
        cores, continuations = graph.state_local_core_ids, graph.state_continuation_ids
        if not len(cores) or np.any(
            (cores[1:] < cores[:-1])
            | ((cores[1:] == cores[:-1]) & (continuations[1:] <= continuations[:-1]))
        ):
            raise ValueError(
                "rerootable state rows must be non-empty, unique and ordered"
            )
        if np.any(cores >= len(self.entries)):
            raise ValueError("rerootable row references an unknown local core")
        counts = (
            self.entries.source_continuation_counts
            if isinstance(self.entries, PackedParametricKimiEntries)
            else np.asarray([entry.source_continuation_count for entry in self.entries])
        )
        if np.any(continuations >= counts[cores]):
            raise ValueError("rerootable row references an unknown continuation")
        effects = graph.transition_choice_effect_ids
        productivity = graph.productivity_choice_effect_ids
        if (
            np.any(effects < -1)
            or np.any(effects >= len(self.choice_effects))
            or np.any(productivity < -1)
            or np.any(productivity >= len(self.choice_effects))
            or np.any((graph.productivity_modes == 3) != (productivity >= 0))
        ):
            raise ValueError("rerootable row references an unknown choice effect")
        self._state_row_index(*self.initial_coordinate[:2])
        if len(self.semantic_choice_depths) != len(self.semantic_choice_specs):
            raise ValueError("rerootable semantic choice metadata differs")
        if (
            self.metrics.state_count != len(cores)
            or self.metrics.transition_count != graph.transition_target_rows.size
        ):
            raise ValueError("rerootable state/transition metric is inconsistent")

    def _state_row_index(self, local_core_id: int, continuation_id: int) -> int:
        key = local_core_id, continuation_id
        coordinates = self.state_coordinates
        position = bisect_left(coordinates, key)
        if position >= len(coordinates) or coordinates[position] != key:
            raise ValueError(
                f"start state is outside the rerootable grammar base: {key!r}"
            )
        return position

    @staticmethod
    def _environment_ids(bits: int) -> tuple[int, ...]:
        result: list[int] = []
        remaining = bits
        while remaining:
            bit = remaining & -remaining
            result.append(bit.bit_length() - 1)
            remaining ^= bit
        return tuple(result)

    def _apply_choice_requests(
        self,
        registry: ChoiceEnvironmentRegistry,
        requests: list[tuple[int, int]],
    ) -> tuple[int, ...]:
        if not requests:
            return ()
        resolved = apply_choice_frontier_batch(
            self.packed_choice_effects,
            registry,
            [effect_id for effect_id, _source_bits in requests],
            [source_bits for _effect_id, source_bits in requests],
        )
        if resolved is not None:
            return resolved
        result = []
        for effect_id, source_bits in requests:
            effect = self.choice_effects[effect_id]
            target_bits = 0
            for environment_id in self._environment_ids(source_bits):
                target = effect.apply(registry, environment_id)
                if target is not None:
                    target_bits |= 1 << target
            result.append(target_bits)
        return tuple(result)

    def materialize_horizon_view(
        self,
        *,
        length: int,
        start_state: ParametricKimiState,
        start_environment_id: int,
        choice_environments: ChoiceEnvironmentRegistry,
    ) -> ParametricKimiKernel:
        """Reroot, layer-expand and compact one exact H view.

        The returned kernel contains only the current start's reachable cells.
        It is the only topology handed to an algorithm/device binder; the
        transition base itself must never be bound as a dense executor graph.
        """

        if length <= 0:
            raise ValueError("length must be positive")
        if not 0 <= start_environment_id < len(choice_environments):
            raise ValueError("start choice environment is not registered")
        start_row = self._state_row_index(
            start_state.local_core_id,
            start_state.continuation_id,
        )
        start_coordinate = (
            start_state.local_core_id,
            start_state.continuation_id,
            start_environment_id,
        )
        start_bits = 1 << start_environment_id
        native = materialize_rerootable_horizon(
            self.packed_graph,
            self.packed_choice_effects,
            choice_environments,
            start_row=start_row,
            start_environment_id=start_environment_id,
            horizon=length,
        )
        if native is not None:
            return self._assemble_native_horizon_view(
                length=length,
                start_state=start_state,
                start_environment_id=start_environment_id,
                native=native,
            )
        frontier: dict[int, int] = {start_row: start_bits}
        reachable: dict[int, int] = {start_row: start_bits}
        frontier_cells_by_position = [1]
        state_visits = 0
        edge_visits = 0
        choice_applications = 0
        positions_visited = 0
        closed_position: int | None = None

        for position in range(length):
            if not frontier:
                closed_position = position
                break
            positions_visited += 1
            state_visits += len(frontier)
            following: dict[int, int] = {}
            choice_edges: list[tuple[int, int, int]] = []
            for source_row, environments in frontier.items():
                row = self.state_rows[source_row]
                for target_row, effect_id in zip(
                    row.transition_target_rows,
                    row.transition_choice_effect_ids,
                    strict=True,
                ):
                    edge_visits += 1
                    if effect_id < 0:
                        following[target_row] = (
                            following.get(target_row, 0) | environments
                        )
                    else:
                        choice_applications += environments.bit_count()
                        choice_edges.append((target_row, effect_id, environments))
            applied = self._apply_choice_requests(
                choice_environments,
                [
                    (effect_id, environments)
                    for _target, effect_id, environments in choice_edges
                ],
            )
            for (target_row, _effect_id, _source), target_bits in zip(
                choice_edges, applied, strict=True
            ):
                if target_bits:
                    following[target_row] = following.get(target_row, 0) | target_bits

            next_frontier: dict[int, int] = {}
            for target_row, target_bits in following.items():
                new_bits = target_bits & ~reachable.get(target_row, 0)
                if not new_bits:
                    continue
                reachable[target_row] = reachable.get(target_row, 0) | new_bits
                next_frontier[target_row] = new_bits
            frontier = next_frontier
            frontier_cells_by_position.append(
                sum(bits.bit_count() for bits in frontier.values())
            )
            if not frontier:
                closed_position = position + 1
                break

        ordered_reachable = sorted(reachable.items())
        reachability = ParametricReachability(
            rows=tuple(
                (
                    self.state_rows[row_id].local_core_id,
                    self.state_rows[row_id].continuation_id,
                    environments,
                )
                for row_id, environments in ordered_reachable
            ),
            cell_count=sum(bits.bit_count() for bits in reachable.values()),
        )
        productive_bits = []
        for row_id, environments in ordered_reachable:
            row = self.state_rows[row_id]
            if row.productivity_mode == "none":
                productive = 0
            elif row.productivity_mode == "environment_zero":
                productive = environments & 1
            elif row.productivity_mode == "identity":
                productive = environments
            else:
                assert row.productivity_choice_effect is not None
                productive = _filter_choice_guard_without_interning(
                    choice_environments,
                    row.productivity_choice_effect,
                    environments,
                )
            productive_bits.append(productive)

        return ParametricKimiKernel(
            entries=self.entries,
            partitions=self.partitions,
            ordinary_token_ids=self.ordinary_token_ids,
            tokenizer_fingerprint=self.tokenizer_fingerprint,
            reachability=reachability,
            productive_environment_bits=tuple(productive_bits),
            semantic_choice_specs=self.semantic_choice_specs,
            semantic_choice_depths=self.semantic_choice_depths,
            start_coordinate=start_coordinate,
            horizon_metrics=ParametricHorizonMetrics(
                requested_horizon=length,
                positions_visited=positions_visited,
                positions_reused=0,
                frontier_fixed_point_position=closed_position,
                reused_fixed_point=False,
                frontier_state_visits=state_visits,
                frontier_edge_visits=edge_visits,
                choice_environment_applications=choice_applications,
                frontier_cells_by_position=tuple(frontier_cells_by_position),
                temporary_continuation_mapping_entries=0,
                active_continuation_pairs=(self.metrics.transition_count),
                stored_continuation_table_entries=(
                    self.materialized_continuation_pairs
                ),
            ),
            materialized_continuation_pairs=(self.materialized_continuation_pairs),
        )

    def materialize_horizon_view_from_native_result(
        self,
        *,
        length: int,
        start_state: ParametricKimiState,
        start_environment_id: int,
        choice_environments: ChoiceEnvironmentRegistry,
        result: object,
        schema_snapshot: object | None = None,
    ) -> ParametricKimiKernel:
        """Attach a ticket topology to this immutable base without rerooting."""

        if length <= 0:
            raise ValueError("length must be positive")
        if not 0 <= start_environment_id < len(choice_environments):
            raise ValueError("start choice environment is not registered")
        if schema_snapshot is None:
            start_row = self._state_row_index(
                start_state.local_core_id, start_state.continuation_id
            )
        else:
            start_row = schema_snapshot.state_row_index(
                start_state.local_core_id, start_state.continuation_id
            )
        packed_state = (int(start_state.local_core_id) << 32) | int(
            start_state.continuation_id
        )
        if (
            int(getattr(result, "start_state")) != packed_state
            or int(getattr(result, "start_row")) != start_row
            or int(getattr(result, "start_environment")) != start_environment_id
            or int(getattr(result, "horizon")) != length
        ):
            raise RuntimeError("native planner topology start identity changed")
        adoption = packed_rerootable_result_from_planner(result, choice_environments)
        kernel = self._assemble_native_horizon_view(
            length=length,
            start_state=start_state,
            start_environment_id=start_environment_id,
            native=adoption.topology,
            schema_snapshot=schema_snapshot,
        )
        # Registry publication is the final step.  Invalid topology payloads
        # and numeric-ID conflicts therefore leave the shared registry intact.
        adoption.commit_registry(choice_environments)
        return kernel

    def _assemble_native_horizon_view(
        self,
        *,
        length: int,
        start_state: ParametricKimiState,
        start_environment_id: int,
        native: object,
        schema_snapshot: object | None = None,
    ) -> ParametricKimiKernel:
        reachability = ParametricReachability._from_trusted_native(
            state_coordinates=self.state_coordinates,
            active_row_ids=native.active_row_ids,
            environment_bits=native.reachable_environment_bits,
            cell_count=sum(native.frontier_cells_by_position),
            state_local_core_ids=self.packed_graph.state_local_core_ids,
            state_continuation_ids=self.packed_graph.state_continuation_ids,
            core_count=len(self.entries),
        )
        return ParametricKimiKernel(
            entries=self.entries,
            partitions=self.partitions,
            ordinary_token_ids=self.ordinary_token_ids,
            tokenizer_fingerprint=self.tokenizer_fingerprint,
            reachability=reachability,
            productive_environment_bits=native.productive_environment_bits,
            semantic_choice_specs=self.semantic_choice_specs,
            semantic_choice_depths=self.semantic_choice_depths,
            start_coordinate=(
                start_state.local_core_id,
                start_state.continuation_id,
                start_environment_id,
            ),
            horizon_metrics=ParametricHorizonMetrics(
                requested_horizon=length,
                positions_visited=native.positions_visited,
                positions_reused=0,
                frontier_fixed_point_position=native.fixed_point_position,
                reused_fixed_point=False,
                frontier_state_visits=native.frontier_state_visits,
                frontier_edge_visits=native.frontier_edge_visits,
                choice_environment_applications=(
                    native.choice_environment_applications
                ),
                frontier_cells_by_position=native.frontier_cells_by_position,
                temporary_continuation_mapping_entries=0,
                active_continuation_pairs=self.metrics.transition_count,
                stored_continuation_table_entries=(
                    self.materialized_continuation_pairs
                ),
                native_setup_nanoseconds=native.setup_nanoseconds,
                native_traversal_nanoseconds=native.traversal_nanoseconds,
                native_productivity_nanoseconds=native.productivity_nanoseconds,
                native_packing_nanoseconds=native.packing_nanoseconds,
            ),
            materialized_continuation_pairs=self.materialized_continuation_pairs,
            native_schema_snapshot=schema_snapshot,
        )


class ParametricKimiKernelBuilder:
    """Build the factored, horizon-independent schema transition base."""

    def __init__(
        self,
        compiler: ParametricKimiCompiler,
        token_oracle: ParametricKimiTokenOracle,
        *,
        eos_token_id: int,
        pad_token_id: int,
        eos_token_ids: tuple[int, ...] | frozenset[int] | None = None,
        pad_token_ids: tuple[int, ...] | frozenset[int] | None = None,
        partition_packer: Callable[
            [ExactTokenTargetPartition[int]], PackedKernelPartition
        ]
        | None = None,
    ) -> None:
        self.compiler = compiler
        self.token_oracle = token_oracle
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        # Model-owned end/pad aliases share the same grammar transition.
        # The single-ID API remains compatible with the frozen LLaDA path.
        self.eos_token_ids = frozenset(
            (eos_token_id,) if eos_token_ids is None else eos_token_ids
        )
        self.pad_token_ids = frozenset(
            (pad_token_id,) if pad_token_ids is None else pad_token_ids
        )
        if (
            eos_token_id not in self.eos_token_ids
            or pad_token_id not in self.pad_token_ids
        ):
            raise ValueError("primary EOS/pad ID must belong to its alias set")
        if any(
            type(token_id) is not int or token_id < 0
            for token_id in self.eos_token_ids | self.pad_token_ids
        ):
            raise ValueError("EOS/pad aliases must be nonnegative integer token IDs")
        self._membership_packer = _CompilerMembershipPacker()
        self._partition_packer = partition_packer or partial(
            PackedKernelPartition.from_partition,
            membership_packer=self._membership_packer,
        )
        self._packed_partition_payload_is_shared = partition_packer is not None
        self.special_token_ids = tuple(
            sorted(
                {
                    *compiler.oracle.control_token_ids,
                    *self.eos_token_ids,
                    *self.pad_token_ids,
                }
            )
        )
        if set(self.special_token_ids).intersection(
            token_oracle.vocabulary.ordinary_token_ids
        ):
            raise ValueError("special tokens overlap ordinary vocabulary")
        self._resolved: dict[
            ParametricKimiState,
            tuple[
                tuple[
                    ParametricTokenLabel,
                    ParametricKimiState,
                    ChoiceEffectProgram,
                    tuple[ParametricSemanticAlternative, ...],
                ],
                ...,
            ],
        ] = {}
        # Immutable label records belong to this construction workspace, not
        # the persistent program or any request's dynamic exact preparation.
        from ...native.symbolic_schema import create_transition_label_owner

        self._transition_label_owner = create_transition_label_owner()
        self._projections: dict[int, ExactTokenEffectProjection[object]] = {}
        self._state_ids: dict[ParametricKimiState, int] = {}
        self._states: list[ParametricKimiState] = []
        self._frontier_edges: dict[int, tuple[tuple[int, int], ...]] = {}
        self._choice_effect_ids: dict[ChoiceEffectProgram, int] = {}
        self._choice_effects: list[ChoiceEffectProgram] = []
        self._partitions: list[PackedKernelPartition] = []
        self._packed_partition_bytes = 0
        self._partition_ids: dict[StructuralKey, int] = {}
        self._partition_by_core: dict[int, int] = {}
        self._ordinary_token_ids: tuple[int, ...] | None = None
        self._tokenizer_fingerprint: str | None = None
        self._projection_bytes = 0

    @staticmethod
    def _estimate_projection_bytes(
        projection: ExactTokenEffectProjection[object],
    ) -> int:
        partition = projection.selector_partition
        membership_bytes = 4 * (
            partition.shape.override_token_count + partition.shape.residual_token_count
        )
        effect_items = sum(
            len(descriptor.effects) for descriptor in projection.selector_effects
        )
        replay = projection.packed_replay_token_ids
        replay_bytes = (
            replay.nbytes if isinstance(replay, memoryview) else 8 * len(replay)
        )
        return (
            512
            + getattr(
                partition.override_groups,
                "resident_bytes",
                192 * len(partition.override_groups) + membership_bytes,
            )
            + 256 * len(projection.selector_effects)
            + 128 * effect_items
            + 96 * len(projection.namespace_certificate)
            + replay_bytes
        )

    @staticmethod
    def _estimate_packed_partition_bytes(
        partitions: tuple[PackedKernelPartition, ...] | list[PackedKernelPartition],
    ) -> int:
        total = 0
        for partition in partitions:
            total += 256
            csr_bytes = getattr(partition.override_groups, "resident_bytes", None)
            if csr_bytes is not None:
                total += csr_bytes
                continue
            for _outcome, membership in partition.override_groups:
                total += 192 + membership.resident_bytes
            residual = partition.residual_token_ids
            if residual:
                total += 128 + residual.resident_bytes
        return total

    def estimated_resident_bytes(self) -> int:
        """Estimate builder-owned lazy specialization without walking vocab."""

        resolved_records = sum(map(len, self._resolved.values()))
        frontier_edges = sum(map(len, self._frontier_edges.values()))
        return max(
            1,
            4096
            + 192 * len(self._resolved)
            + 256 * resolved_records
            + self._projection_bytes
            + 160 * len(self._state_ids)
            + 16 * len(self._states)
            + 160 * len(self._frontier_edges)
            + 96 * frontier_edges
            + 192 * len(self._choice_effects)
            + self._packed_partition_bytes
            + 160 * len(self._partition_ids)
            + 96 * len(self._partition_by_core)
            + (
                0
                if self._ordinary_token_ids is None
                else 8 * len(self._ordinary_token_ids)
            ),
        )

    def release_transient_token_artifacts(self) -> None:
        """Drop rich compiler intermediates after exact transitions are packed."""

        self.token_oracle.release_transient_artifacts()
        self.release_native_construction_workspace()
        # The published rerootable base owns immutable tuples/packed columns.
        # These builder indexes only constructed it; retaining them makes direct
        # admission much larger than the equivalent restored schema owner.
        self._resolved.clear()
        self._state_ids.clear()
        self._states.clear()
        self._frontier_edges.clear()
        self._choice_effect_ids.clear()
        self._choice_effects.clear()
        self._partition_by_core.clear()
        self._partition_ids.clear()
        # Keep the published partition references and their admission charge.
        # They are final assets, not construction keys; clearing them would
        # undercount the program tier which owns their physical storage.
        self._projections.clear()
        self._projection_bytes = 0
        self._membership_packer.clear()

    def release_native_construction_workspace(self) -> None:
        """Never admit temporary native closure/input owners as schema assets."""
        self._transition_label_owner = None
        self.token_oracle.release_native_construction_workspace()
        for schema in self.compiler.schema_compilers:
            # Native closure/input memoization is construction workspace, not
            # part of the retained SCHEMA asset or a sample exact cache.
            schema._native_transitions = None
            schema._local_transitions._native_inputs = None

    def _state_id(self, state: ParametricKimiState) -> int:
        known = self._state_ids.get(state)
        if known is not None:
            return known
        state_id = len(self._states)
        self._states.append(state)
        self._state_ids[state] = state_id
        return state_id

    def _choice_effect_id(self, effect: ChoiceEffectProgram) -> int:
        known = self._choice_effect_ids.get(effect)
        if known is not None:
            return known
        effect_id = len(self._choice_effects)
        self._choice_effects.append(effect)
        self._choice_effect_ids[effect] = effect_id
        return effect_id

    def _frontier_transitions(
        self,
        state_id: int,
    ) -> tuple[tuple[int, int], ...]:
        known = self._frontier_edges.get(state_id)
        if known is not None:
            return known
        from ...native.symbolic_schema import unique_frontier_targets

        unique: dict[tuple[int, int], None] = {}
        for target, effect in unique_frontier_targets(
            self._expand(self._states[state_id])
        ):
            target_id = self._state_id(target)
            effect_id = -1 if not effect.steps else self._choice_effect_id(effect)
            unique[target_id, effect_id] = None
        result = tuple(unique)
        self._frontier_edges[state_id] = result
        return result

    def _partition_id(
        self,
        core_id: int,
        partition: ExactTokenTargetPartition[int],
        *,
        cache_for_core: bool,
    ) -> int:
        known_core = self._partition_by_core.get(core_id)
        if known_core is not None:
            return known_core
        ordinary = tuple(partition.ordinary_token_ids)
        fingerprint = partition.tokenizer_fingerprint
        if self._ordinary_token_ids is None:
            self._ordinary_token_ids = ordinary
            self._tokenizer_fingerprint = fingerprint
        elif (
            ordinary is not self._ordinary_token_ids
            and ordinary != self._ordinary_token_ids
            or fingerprint != self._tokenizer_fingerprint
        ):
            raise ValueError("parametric kernel mixes tokenizer universes")
        artifact = partition.artifact_fingerprint
        if artifact is None:
            raise ValueError("parametric partition has no artifact fingerprint")
        partition_id = self._partition_ids.get(artifact)
        if partition_id is None:
            partition_id = len(self._partitions)
            packed = self._partition_packer(partition)
            self._partitions.append(packed)
            self._packed_partition_bytes += (
                16
                if self._packed_partition_payload_is_shared
                else self._estimate_packed_partition_bytes((packed,))
            )
            self._partition_ids[artifact] = partition_id
        if cache_for_core:
            self._partition_by_core[core_id] = partition_id
        return partition_id

    def _expand(self, state):
        rows = self._expand_base(state)
        completion = getattr(self.compiler, 'counter_completion_programs', None)
        if completion is None:
            return rows
        done = getattr(self, '_counter_completion_published', None)
        if done is None:
            self._counter_completion_published = done = set()
        if state in done:
            return rows
        done.add(state)
        from dconstrain._core.compiler.symbolic.coordinates import ChoiceEffectProgram
        extra = tuple(((ParametricTokenLabel('special', token), self.compiler.padding, ChoiceEffectProgram.update(program), ()) for program in completion(state) if program.ops for token in sorted(self.eos_token_ids)))
        if extra:
            rows = tuple(rows) + extra
        prefix_effect = getattr(self.compiler, 'counter_prefix_effect', None)
        if prefix_effect is not None:
            rows = tuple(((label, target, effect.then(guard) if (guard := prefix_effect(target)) is not None else effect, semantic) for label, target, effect, semantic in rows))
        self._resolved[state] = rows
        return rows

    def _expand_base(
        self, state: ParametricKimiState
    ) -> tuple[
        tuple[
            ParametricTokenLabel,
            ParametricKimiState,
            ChoiceEffectProgram,
            tuple[ParametricSemanticAlternative, ...],
        ],
        ...,
    ]:
        known = self._resolved.get(state)
        if known is not None:
            return known
        projection = self.token_oracle.projection(state)
        previous_projection = self._projections.get(state.local_core_id)
        if previous_projection is not projection:
            if previous_projection is not None:
                self._projection_bytes -= self._estimate_projection_bytes(
                    previous_projection
                )
            self._projection_bytes += self._estimate_projection_bytes(projection)
        self._projections[state.local_core_id] = projection
        # Replay selectors already form one canonical contiguous token-ID
        # suffix.  Preserve that representation here instead of rebuilding
        # and validating one
        # temporary StableEffectVector per replay token.
        descriptors = projection.selector_effects
        replay_token_ids = projection.packed_replay_token_ids
        replayed = {}
        if replay_token_ids:
            replayed = self.token_oracle.resolve_replay_tokens(
                state,
                replay_token_ids,
            )
        if (projection.selector_partition.shape.default_token_count == 0
                and not descriptors[0].effects):
            # Preserve selector numbering without executing the absent default.
            ordinary = (None, *self.token_oracle.resolve_many(state, descriptors[1:])) if len(descriptors) > 1 else (None,)
        else:
            ordinary = self.token_oracle.resolve_many(state, descriptors)
        special = []
        for token_id in self.special_token_ids:
            transition = None
            if state == self.compiler.padding:
                if token_id in self.pad_token_ids:
                    transition = (state, ChoiceEffectProgram(), ())
            elif token_id in self.eos_token_ids:
                if self.compiler.is_complete(state):
                    transition = (
                        self.compiler.padding,
                        ChoiceEffectProgram(),
                        (),
                    )
            elif token_id in self.compiler.oracle.control_token_ids:
                control = self.compiler.transition_control_effect(state, token_id)
                if control is not None:
                    transition = (
                        control.target,
                        control.choice_effect,
                        control.semantic_alternatives,
                    )
            if transition is not None:
                special.append((token_id, *transition))
        from ...native.symbolic_schema import publish_resolved_transitions

        result = publish_resolved_transitions(
            ordinary,
            replay_token_ids,
            replayed,
            special,
            self._transition_label_owner,
        )
        self._resolved[state] = result
        return result

    def _materialize_rerootable_entries(
        self,
        active_state_ids: Collection[int],
        *,
        fallback_state: ParametricKimiState,
    ) -> tuple[
        PackedParametricKimiEntries,
        int,
        int,
        int,
    ]:
        """Pack shared transition templates without any start reachability."""

        from ...native.symbolic_schema import assemble_entries, available

        if available():
            fallback_projection = self.token_oracle.projection(fallback_state)
            fallback_partition_id = self._partition_id(
                fallback_state.local_core_id,
                fallback_projection.selector_partition,
                cache_for_core=fallback_state.local_core_id in self._projections,
            )
            partitions = []
            for core_id in range(len(self.compiler.states.cores)):
                partition_id = self._partition_by_core.get(core_id)
                if partition_id is None:
                    projection = self._projections.get(core_id)
                    partition_id = (
                        fallback_partition_id
                        if projection is None
                        else self._partition_id(
                            core_id,
                            projection.selector_partition,
                            cache_for_core=True,
                        )
                    )
                partitions.append(partition_id)
            # Native lowering already visits each authoritative source. Derive
            # continuation domains there, without another Python set/max pass.
            entries, mapping_entries = assemble_entries(
                self, active_state_ids, None, partitions
            )
            return (
                entries,
                mapping_entries,
                mapping_entries,
                entries.metrics.continuation_table_entries,
            )

        continuations_by_core: dict[int, set[int]] = {}
        for state_id in active_state_ids:
            state = self._states[state_id]
            continuations_by_core.setdefault(state.local_core_id, set()).add(
                state.continuation_id
            )
        entry_rows = []
        temporary_mapping_entries = 0
        active_continuation_pairs = 0
        continuation_programs: dict[
            tuple[int, int, tuple[tuple[int, int], ...]],
            ContinuationProgram,
        ] = {}
        fallback_projection = self.token_oracle.projection(fallback_state)
        fallback_partition_id = self._partition_id(
            fallback_state.local_core_id,
            fallback_projection.selector_partition,
            cache_for_core=fallback_state.local_core_id in self._projections,
        )
        for core_id in range(len(self.compiler.states.cores)):
            source_continuations = continuations_by_core.get(core_id, set())
            continuation_count = (
                max(source_continuations) + 1 if source_continuations else 1
            )
            grouped: dict[
                tuple[
                    ParametricTokenLabel,
                    int,
                    ChoiceEffectProgram,
                    tuple[ParametricSemanticAlternative, ...],
                ],
                list[tuple[int, int]],
            ] = {}
            for continuation_id in sorted(source_continuations):
                source = ParametricKimiState(core_id, continuation_id)
                for (
                    label,
                    target,
                    choice_effect,
                    semantic_alternatives,
                ) in self._resolved.get(source, ()):
                    key = (
                        label,
                        target.local_core_id,
                        choice_effect,
                        semantic_alternatives,
                    )
                    grouped.setdefault(key, []).append(
                        (continuation_id, target.continuation_id)
                    )
            transition_groups: dict[
                tuple[
                    int,
                    ContinuationProgram,
                    ChoiceEffectProgram,
                    tuple[ParametricSemanticAlternative, ...],
                ],
                list[ParametricTokenLabel],
            ] = {}
            for (
                label,
                target_core_id,
                choice_effect,
                semantic_alternatives,
            ), mapping in grouped.items():
                # Canonical order is imposed once on final edges and labels
                # below; sorting this intermediate grouping has no effect on
                # continuation mappings (already in source-continuation order).
                mapping_key = tuple(mapping)
                program_key = target_core_id, continuation_count, mapping_key
                continuation_program = continuation_programs.get(program_key)
                if continuation_program is None:
                    continuation_program = ContinuationProgram.from_pairs(
                        target_core_id=target_core_id,
                        source_count=continuation_count,
                        target_continuation_by_source=mapping_key,
                    )
                    continuation_programs[program_key] = continuation_program
                transition_groups.setdefault(
                    (
                        target_core_id,
                        continuation_program,
                        choice_effect,
                        semantic_alternatives,
                    ),
                    [],
                ).append(label)
            mapping_entries = sum(len(mapping) for mapping in grouped.values())
            temporary_mapping_entries += mapping_entries
            active_continuation_pairs += mapping_entries
            edges = tuple(
                (
                    tuple(sorted(labels)),
                    target_core_id,
                    continuation_program,
                    choice_effect,
                    semantic_alternatives,
                )
                for (
                    target_core_id,
                    continuation_program,
                    choice_effect,
                    semantic_alternatives,
                ), labels in sorted(
                    transition_groups.items(),
                    key=lambda item: (
                        item[0][0],
                        _continuation_program_key(item[0][1]),
                        _choice_effect_key(item[0][2]),
                        item[0][3],
                    ),
                )
            )
            partition_id = self._partition_by_core.get(core_id)
            if partition_id is None:
                projection = self._projections.get(core_id)
                partition_id = (
                    fallback_partition_id
                    if projection is None
                    else self._partition_id(
                        core_id,
                        projection.selector_partition,
                        cache_for_core=True,
                    )
                )
            entry_rows.append((core_id, partition_id, continuation_count, edges))
        entries = PackedParametricKimiEntries._from_rows(entry_rows)
        stored_table_entries = entries.metrics.continuation_table_entries
        return (
            entries,
            temporary_mapping_entries,
            active_continuation_pairs,
            stored_table_entries,
        )

    def _rerootable_productivity(
        self,
        state: ParametricKimiState,
    ) -> tuple[str, ChoiceEffectProgram | None]:
        if state == self.compiler.padding:
            return "environment_zero", None
        core = self.compiler.core(state)
        if core.schema_local_core_id is None:
            return (
                (
                    "environment_zero"
                    if self.compiler.is_productive(state, 0)
                    else "none"
                ),
                None,
            )
        effect = self.compiler.productivity_effect(state)
        if effect is None:
            return "none", None
        if not effect.steps:
            return "identity", None
        return "choice_guard", effect

    def compile_rerootable_transition_base(
        self,
        *,
        max_states: int = 1_000_000,
        max_transitions: int = 8_000_000,
    ) -> ParametricRerootableTransitionBase:
        """Compile all finite state/continuation rows with symbolic choices.

        Choice environments are intentionally not enumerated here.  This
        prevents any-order seen masks from turning a reusable grammar base
        into an exponential graph.  The limits are semantic resource bounds:
        hitting either one raises rather than falling back to an incomplete
        base or a request-time grammar compile.
        """

        if (
            isinstance(max_states, bool)
            or not isinstance(max_states, int)
            or max_states <= 0
        ):
            raise ValueError("max_states must be a positive integer")
        if (
            isinstance(max_transitions, bool)
            or not isinstance(max_transitions, int)
            or max_transitions <= 0
        ):
            raise ValueError("max_transitions must be a positive integer")

        start_state = self.compiler.start
        start_id = self._state_id(start_state)
        from ...native.symbolic_schema import assemble_cold_base, expand_cold_frontier

        native_frontier = expand_cold_frontier(
            self,
            start_id,
            max_states,
            max_transitions,
        )
        if native_frontier is not None:
            active_state_ids, breadth_first_layers, maximum_frontier_states, _ = (
                native_frontier
            )
        else:
            active_state_ids = {start_id}
            frontier = {start_id}
            breadth_first_layers = 0
            maximum_frontier_states = 1
            transition_count = 0
            while frontier:
                breadth_first_layers += 1
                maximum_frontier_states = max(maximum_frontier_states, len(frontier))
                ordered_frontier = tuple(sorted(frontier))
                self.token_oracle.prepare_projections(
                    tuple(self._states[state_id] for state_id in ordered_frontier)
                )
                following: set[int] = set()
                for source_id in ordered_frontier:
                    transitions = self._frontier_transitions(source_id)
                    transition_count += len(transitions)
                    if transition_count > max_transitions:
                        raise ParametricRerootableBaseLimitError(
                            "rerootable grammar transition limit exceeded: "
                            f"{transition_count}>{max_transitions}"
                        )
                    following.update(target for target, _effect in transitions)
                    if len(self._states) > max_states:
                        raise ParametricRerootableBaseLimitError(
                            "rerootable grammar state limit exceeded: "
                            f"{len(self._states)}>{max_states}"
                        )
                frontier = following - active_state_ids
                active_state_ids.update(frontier)

        entries, _temporary, _active_pairs, stored_table_entries = (
            self._materialize_rerootable_entries(
                active_state_ids,
                fallback_state=start_state,
            )
        )
        native_base = assemble_cold_base(self, active_state_ids)
        if native_base is not None:
            state_coordinates, state_rows, packed_graph = native_base
        else:
            ordered_state_ids = tuple(
                sorted(
                    active_state_ids,
                    key=lambda state_id: (
                        self._states[state_id].local_core_id,
                        self._states[state_id].continuation_id,
                    ),
                )
            )
            row_by_state_id = {
                state_id: row_id for row_id, state_id in enumerate(ordered_state_ids)
            }
            state_rows = []
            productivity_effect_ids = []
            for state_id in ordered_state_ids:
                productivity_mode, productivity_effect = self._rerootable_productivity(
                    self._states[state_id]
                )
                transitions = self._frontier_transitions(state_id)
                state_rows.append(
                    ParametricRerootableStateRow(
                        local_core_id=self._states[state_id].local_core_id,
                        continuation_id=self._states[state_id].continuation_id,
                        transition_target_rows=tuple(
                            row_by_state_id[target_id]
                            for target_id, _effect_id in transitions
                        ),
                        transition_choice_effect_ids=tuple(
                            effect_id for _target_id, effect_id in transitions
                        ),
                        productivity_mode=productivity_mode,
                        productivity_choice_effect=productivity_effect,
                    )
                )
                productivity_effect_ids.append(
                    -1
                    if productivity_effect is None
                    else self._choice_effect_id(productivity_effect)
                )
            state_rows = tuple(state_rows)
            state_coordinates = tuple(
                (
                    self._states[state_id].local_core_id,
                    self._states[state_id].continuation_id,
                )
                for state_id in ordered_state_ids
            )
            packed_graph = PackedRerootableGraph.build(
                state_rows,
                tuple(productivity_effect_ids),
            )
        effects = (
            state_rows.choice_effects
            if isinstance(state_rows, PackedRerootableStateRows)
            else tuple(self._choice_effects)
        )
        assert self._ordinary_token_ids is not None
        assert self._tokenizer_fingerprint is not None
        result = ParametricRerootableTransitionBase(
            entries=entries,
            partitions=tuple(self._partitions),
            ordinary_token_ids=self._ordinary_token_ids,
            tokenizer_fingerprint=self._tokenizer_fingerprint,
            semantic_choice_specs=self.compiler.semantic_specs,
            semantic_choice_depths=self.compiler.semantic_depths,
            state_coordinates=state_coordinates,
            state_rows=state_rows,
            packed_graph=packed_graph,
            choice_effects=effects,
            packed_choice_effects=PackedChoiceEffects.build(
                self.compiler.choice_environments.specs,
                effects,
            ),
            initial_coordinate=(
                start_state.local_core_id,
                start_state.continuation_id,
                0,
            ),
            metrics=ParametricRerootableBaseMetrics(
                state_count=len(state_rows),
                transition_count=int(packed_graph.transition_target_rows.size),
                breadth_first_layers=breadth_first_layers,
                maximum_frontier_states=maximum_frontier_states,
                state_limit=max_states,
                transition_limit=max_transitions,
            ),
            materialized_continuation_pairs=stored_table_entries,
        )
        self._projections.clear()
        self._projection_bytes = 0
        return result


__all__ = [
    "CANONICAL_CLASSIFIER_PACK_LAYOUT_VERSION",
    "CanonicalClassifierPack",
    "ParametricHorizonMetrics",
    "ParametricKimiEdgeTemplate",
    "ParametricKimiKernel",
    "ParametricKimiKernelBuilder",
    "ParametricKimiKernelEntry",
    "ParametricReachability",
    "ParametricTokenLabel",
    "ParametricRerootableBaseLimitError",
    "ParametricRerootableBaseMetrics",
    "PackedRerootableGraph",
    "ParametricRerootableStateRow",
    "ParametricRerootableTransitionBase",
    "build_canonical_classifier_pack",
    "validate_canonical_classifier_pack",
]
