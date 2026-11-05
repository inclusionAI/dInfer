"""Torch layout for direct continuation- and choice-parametric execution.

The layout stores only reachable ``(core, continuation, environment)`` cells.
Edge programs are evaluated over those cells in batches; no persistent
``edge x continuation`` or ``edge x seen-mask`` table is constructed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
import torch
from torch import Tensor

from ....compiler.identity import StructuralKey, structural_key
from ....compiler.symbolic.coordinates import (
    ChoiceEffectProgram,
    ChoiceEnvironmentRegistry,
    ChoiceProgram,
)
from ....native.choice_frontier import expand_rerootable_cells
from ....protocols.kimi.parametric_kernel import PackedParametricKimiEntries


@dataclass(frozen=True, slots=True)
class ParametricEdgeApplication:
    source_cell: Tensor
    target_cell: Tensor


@dataclass(frozen=True, slots=True)
class FactoredHostPlan:
    """Immutable, fully ordered host indexing for device-layout binding."""

    coordinates: np.ndarray
    cell_offsets: tuple[int, ...]
    cell_lookup: np.ndarray
    environment_columns: np.ndarray
    environment_lookup: np.ndarray
    required_masks: np.ndarray
    packed_device_int64: np.ndarray
    device_vector_offsets: tuple[tuple[int, int], ...]
    cell_order_identity: bool
    environment_count: int
    continuation_stride: int
    mask_stride: int
    identity: StructuralKey | None
    resident_bytes: int

    def validate_device_transfer(self) -> None:
        packed = self.packed_device_int64
        if (
            packed.dtype != np.dtype(np.int64)
            or packed.ndim != 1
            or not packed.flags.c_contiguous
            or packed.flags.writeable
        ):
            raise ValueError("factored device transfer has an invalid layout")
        expected_sizes = tuple(
            int(vector.size)
            for vector in (
                self.coordinates,
                self.cell_lookup,
                self.environment_columns,
                self.environment_lookup,
                self.required_masks,
            )
        )
        if len(self.device_vector_offsets) != len(expected_sizes):
            raise ValueError("factored device transfer offsets differ")
        cursor = 0
        for (start, stop), expected in zip(
            self.device_vector_offsets,
            expected_sizes,
            strict=True,
        ):
            if start != cursor or stop - start != expected:
                raise ValueError("factored device transfer segment differs")
            cursor = stop
        if cursor != packed.size:
            raise ValueError("factored device transfer length differs")

    def device_vector_offset(self, name: str) -> tuple[int, int]:
        try:
            index = _FACTORED_DEVICE_VECTOR_NAMES.index(name)
        except ValueError as error:
            raise KeyError(name) from error
        return self.device_vector_offsets[index]


@dataclass(frozen=True, slots=True)
class CompactParametricTopologyHostIndex:
    """Start-specific indices shared by all compact execution projections.

    The index contains only cores, edges and labels active in one rerooted
    ``reachable & productive`` H view.  It is never persisted and never sent
    to a device as a universal graph; reduction and edge-program binders use
    it to avoid independently rescanning the start-independent recipe base.
    """

    active_core_ids: np.ndarray
    active_edge_ids: np.ndarray
    edge_source_cores: np.ndarray
    edge_source_cell_starts: np.ndarray
    edge_source_cell_counts: np.ndarray
    active_label_indices: np.ndarray
    edge_label_lengths: np.ndarray
    active_core_edge_offsets: np.ndarray
    compact_edge_label_offsets: np.ndarray
    resident_bytes: int

    def __post_init__(self) -> None:
        arrays = (
            self.active_core_ids,
            self.active_edge_ids,
            self.edge_source_cores,
            self.edge_source_cell_starts,
            self.edge_source_cell_counts,
            self.active_label_indices,
            self.edge_label_lengths,
            self.active_core_edge_offsets,
            self.compact_edge_label_offsets,
        )
        if any(
            array.dtype != np.dtype(np.int64)
            or array.ndim != 1
            or not array.flags.c_contiguous
            for array in arrays
        ):
            raise ValueError("compact topology indices must be int64 vectors")
        if not (
            self.active_edge_ids.size
            == self.edge_source_cores.size
            == self.edge_source_cell_starts.size
            == self.edge_source_cell_counts.size
            == self.edge_label_lengths.size
        ):
            raise ValueError("compact topology active edge columns differ")
        if int(self.edge_label_lengths.sum()) != self.active_label_indices.size:
            raise ValueError("compact topology active label count differs")
        if (
            self.active_core_edge_offsets.size != self.active_core_ids.size + 1
            or int(self.active_core_edge_offsets[0]) != 0
            or int(self.active_core_edge_offsets[-1]) != self.active_edge_ids.size
        ):
            raise ValueError("compact topology core-edge offsets differ")
        if (
            self.compact_edge_label_offsets.size != self.active_edge_ids.size + 1
            or int(self.compact_edge_label_offsets[0]) != 0
            or int(self.compact_edge_label_offsets[-1])
            != self.active_label_indices.size
        ):
            raise ValueError("compact topology edge-label offsets differ")
        for array in arrays:
            array.setflags(write=False)


BuildStepRunner: TypeAlias = Callable[
    [str, Callable[[], Any]],
    Any,
]


_FACTORED_DEVICE_VECTOR_NAMES = (
    "coordinates",
    "cell_lookup",
    "environment_columns",
    "environment_lookup",
    "required_masks",
)


def _pack_factored_device_vectors(
    coordinates: np.ndarray,
    cell_lookup_keys: np.ndarray,
    cell_lookup_order: np.ndarray | None,
    environment_columns: np.ndarray,
    environment_lookup: np.ndarray,
    required_masks: np.ndarray,
) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    """Build compact lookup views directly in their final H2D buffer."""

    if cell_lookup_keys.shape != (coordinates.shape[0],):
        raise ValueError("factored cell lookup keys differ from coordinates")
    if cell_lookup_order is not None and cell_lookup_order.shape != (
        coordinates.shape[0],
    ):
        raise ValueError("factored cell lookup order differs from coordinates")
    vectors = (
        coordinates,
        environment_columns,
        environment_lookup,
        required_masks,
    )
    if any(
        vector.dtype != np.dtype(np.int64) or not vector.flags.c_contiguous
        for vector in vectors
    ):
        raise ValueError("factored device vectors must be contiguous int64")
    if (
        cell_lookup_keys.dtype != np.dtype(np.int64)
        or not cell_lookup_keys.flags.c_contiguous
        or (
            cell_lookup_order is not None
            and (
                cell_lookup_order.dtype != np.dtype(np.int64)
                or not cell_lookup_order.flags.c_contiguous
            )
        )
    ):
        raise ValueError("factored cell lookup must be contiguous int64")

    sizes = (
        int(coordinates.size),
        int(2 * coordinates.shape[0]),
        int(environment_columns.size),
        int(environment_lookup.size),
        int(required_masks.size),
    )
    offsets: list[tuple[int, int]] = []
    total = 0
    for size in sizes:
        offsets.append((total, total + size))
        total += size
    packed = np.empty(total, dtype=np.int64)
    for vector, (start, stop) in zip(
        (
            coordinates,
            environment_columns,
            environment_lookup,
            required_masks,
        ),
        (offsets[0], offsets[2], offsets[3], offsets[4]),
        strict=True,
    ):
        if stop != start:
            packed[start:stop] = vector.reshape(-1)
    lookup_start, lookup_stop = offsets[1]
    cell_lookup = packed[lookup_start:lookup_stop].reshape(2, -1)
    cell_lookup[0] = cell_lookup_keys
    if cell_lookup_order is None:
        cell_lookup[1] = np.arange(coordinates.shape[0], dtype=np.int64)
    else:
        cell_lookup[1] = cell_lookup_order
    packed.setflags(write=False)
    return packed, tuple(offsets)


def _run_build_step(_name: str, operation: Callable[[], Any]) -> Any:
    """Execute one pure build step when no external observer is installed."""

    return operation()


def _environment_ids(environment_bits: int) -> np.ndarray:
    """Return the ordered set-bit indices without creating Python integers."""

    byte_count = (environment_bits.bit_length() + 7) // 8
    packed = np.frombuffer(
        environment_bits.to_bytes(byte_count, byteorder="little"),
        dtype=np.uint8,
    )
    return np.flatnonzero(np.unpackbits(packed, bitorder="little")).astype(
        np.int64, copy=False
    )


def _has_canonical_packed_coordinate_order(kernel: Any) -> bool:
    """Return whether native compact rows already define canonical cell order.

    The serving path used to prove this by hashing every compact coordinate
    buffer.  Ordering is a structural property of the trusted packed result;
    re-reading all payload bytes only added an O(view) identity tax.
    """

    reachability = getattr(kernel, "reachability", None)
    rows = None if reachability is None else reachability.rows
    active_row_ids = getattr(rows, "active_row_ids", None)
    environment_bits = getattr(rows, "environment_bits", None)
    state_local_core_ids = getattr(rows, "state_local_core_ids", None)
    state_continuation_ids = getattr(rows, "state_continuation_ids", None)
    core_count = getattr(rows, "core_count", None)
    if not (
        isinstance(getattr(active_row_ids, "payload", None), bytes)
        and isinstance(getattr(environment_bits, "payload", None), bytes)
        and isinstance(state_local_core_ids, np.ndarray)
        and isinstance(state_continuation_ids, np.ndarray)
        and isinstance(core_count, int)
    ):
        return False
    return True


def _packed_coordinates(
    kernel: Any,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Build packed coordinates and core CSR offsets.

    Kimi kernels expose compressed reachability rows.  The generic schema
    kernel still exposes the original coordinate tuple and uses the fallback
    below until its compiler adopts the same compressed representation.
    """

    core_count = len(kernel.entries)
    reachability = getattr(kernel, "reachability", None)
    if reachability is not None:
        rows = reachability.rows
        active_row_ids = getattr(rows, "active_row_ids", None)
        environment_bits = getattr(rows, "environment_bits", None)
        state_coordinates = getattr(rows, "state_coordinates", None)
        state_local_core_ids = getattr(rows, "state_local_core_ids", None)
        state_continuation_ids = getattr(rows, "state_continuation_ids", None)
        packed_core_count = getattr(rows, "core_count", None)
        if (
            active_row_ids is not None
            and environment_bits is not None
            and isinstance(state_local_core_ids, np.ndarray)
            and isinstance(state_continuation_ids, np.ndarray)
            and packed_core_count == core_count
        ):
            expanded = expand_rerootable_cells(
                active_row_ids,
                environment_bits,
                state_local_core_ids,
                state_continuation_ids,
                core_count=core_count,
            )
        else:
            expanded = None
        if expanded is not None:
            packed_cell_coordinates, packed_core_cell_offsets, cell_count = expanded
            coordinates = np.frombuffer(
                packed_cell_coordinates,
                dtype=np.int64,
            ).reshape(-1, 3)
            offsets = np.frombuffer(
                packed_core_cell_offsets,
                dtype=np.int64,
            )
            if coordinates.shape[0] != reachability.cell_count or (
                cell_count != reachability.cell_count
            ):
                raise ValueError("packed reachability cell count is inconsistent")
            if offsets.size != core_count + 1:
                raise ValueError("packed reachability core offsets are inconsistent")
            return coordinates, tuple(int(value) for value in offsets)
        if (
            active_row_ids is not None
            and environment_bits is not None
            and state_coordinates is not None
            and isinstance(getattr(active_row_ids, "payload", None), bytes)
            and isinstance(getattr(environment_bits, "payload", None), bytes)
        ):
            # Native arbitrary-start rerooting already returns canonical row
            # IDs and a fixed-stride environment bit slab.  Expanding every
            # slab row through a Python ``int`` used to dominate compact view
            # binding for large any-order objects.  Interpret the authoritative
            # read-only buffers in one vectorized pass instead.  This remains a
            # start-specific expansion: no inactive coordinate is introduced.
            row_ids = np.frombuffer(
                active_row_ids.payload,
                dtype=np.uint32,
            ).astype(np.int64, copy=False)
            selected_rows = np.asarray(
                state_coordinates,
                dtype=np.int64,
            )[row_ids]
            byte_stride = int(environment_bits.row_byte_stride)
            packed_bits = np.frombuffer(
                environment_bits.payload,
                dtype=np.uint8,
            ).reshape(len(row_ids), byte_stride)
            expanded_bits = np.unpackbits(
                packed_bits,
                axis=1,
                bitorder="little",
            )
            row_positions, environment_ids = np.nonzero(expanded_bits)
            coordinates = np.empty(
                (row_positions.size, 3),
                dtype=np.int64,
            )
            coordinates[:, :2] = selected_rows[row_positions]
            coordinates[:, 2] = environment_ids
            cells_per_row = np.count_nonzero(expanded_bits, axis=1)
            counts = np.bincount(
                selected_rows[:, 0],
                weights=cells_per_row,
                minlength=core_count,
            ).astype(np.int64, copy=False)
            if coordinates.shape[0] != reachability.cell_count:
                raise ValueError("packed reachability cell count is inconsistent")
        else:
            coordinates = np.empty((reachability.cell_count, 3), dtype=np.int64)
            counts = np.zeros(core_count, dtype=np.int64)
            offset = 0
            for core_id, continuation_id, row_environment_bits in rows:
                environment_ids = _environment_ids(row_environment_bits)
                following = offset + environment_ids.size
                coordinates[offset:following, 0] = core_id
                coordinates[offset:following, 1] = continuation_id
                coordinates[offset:following, 2] = environment_ids
                counts[core_id] += environment_ids.size
                offset = following
            if offset != reachability.cell_count:
                raise ValueError("compressed reachability cell count is inconsistent")
    else:
        coordinates = np.asarray(kernel.reachable_state_coordinates, dtype=np.int64)
        if coordinates.size == 0:
            coordinates = coordinates.reshape(0, 3)
        elif coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError("parametric coordinates must have three columns")
        if coordinates.shape[0] and np.any(np.diff(coordinates[:, 0]) < 0):
            raise ValueError("parametric coordinates are not ordered by core")
        counts = np.bincount(coordinates[:, 0], minlength=core_count).astype(
            np.int64, copy=False
        )
        if counts.shape[0] != core_count:
            raise ValueError("parametric coordinate references an unknown core")

    offsets = np.empty(core_count + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    return coordinates, tuple(int(value) for value in offsets)


def _ragged_row_indices(
    offsets: np.ndarray,
    selected_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return selected ragged payload indices and their row lengths."""

    starts = offsets[selected_rows].astype(np.int64, copy=False)
    lengths = offsets[selected_rows + 1].astype(np.int64, copy=False) - starts
    total = int(lengths.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64), lengths
    projected_offsets = np.empty(selected_rows.size + 1, dtype=np.int64)
    projected_offsets[0] = 0
    np.cumsum(lengths, out=projected_offsets[1:])
    indices = np.repeat(starts, lengths) + (
        np.arange(total, dtype=np.int64) - np.repeat(projected_offsets[:-1], lengths)
    )
    return np.ascontiguousarray(indices), np.ascontiguousarray(lengths)


def build_compact_parametric_topology_host_index(
    kernel: Any,
    source_cell_offsets: tuple[int, ...],
) -> CompactParametricTopologyHostIndex:
    """Index exactly one compact H view without expanding inactive base rows."""

    entries = kernel.entries
    if not isinstance(entries, PackedParametricKimiEntries):
        raise TypeError("compact topology indexing requires packed entries")
    cell_offsets = np.asarray(source_cell_offsets, dtype=np.int64)
    if cell_offsets.ndim != 1 or cell_offsets.size != len(entries) + 1:
        raise ValueError("compact topology cell offsets differ from entry table")
    cell_counts = np.diff(cell_offsets)
    if cell_offsets[0] != 0 or np.any(cell_counts < 0):
        raise ValueError(
            "compact topology cell offsets must start at zero and be monotone"
        )
    active_core_ids = np.flatnonzero(cell_counts).astype(np.int64, copy=False)
    active_edge_ids, core_edge_counts = _ragged_row_indices(
        entries.edge_offsets,
        active_core_ids,
    )
    if active_edge_ids.size == 0:
        raise ValueError("parametric kernel contains no grammar edges")
    edge_source_cores = np.repeat(active_core_ids, core_edge_counts)
    edge_source_cell_starts = cell_offsets[edge_source_cores]
    edge_source_cell_counts = cell_counts[edge_source_cores]
    active_label_indices, edge_label_lengths = _ragged_row_indices(
        entries.label_offsets,
        active_edge_ids,
    )
    if np.any(edge_label_lengths <= 0):
        raise RuntimeError("parametric edge has no token labels")
    active_core_edge_offsets = np.empty(active_core_ids.size + 1, dtype=np.int64)
    active_core_edge_offsets[0] = 0
    np.cumsum(core_edge_counts, out=active_core_edge_offsets[1:])
    compact_edge_label_offsets = np.empty(active_edge_ids.size + 1, dtype=np.int64)
    compact_edge_label_offsets[0] = 0
    np.cumsum(edge_label_lengths, out=compact_edge_label_offsets[1:])
    arrays = (
        active_core_ids,
        active_edge_ids,
        edge_source_cores,
        edge_source_cell_starts,
        edge_source_cell_counts,
        active_label_indices,
        edge_label_lengths,
        active_core_edge_offsets,
        compact_edge_label_offsets,
    )
    return CompactParametricTopologyHostIndex(
        *arrays,
        resident_bytes=sum(array.nbytes for array in arrays),
    )


def build_factored_host_plan(
    kernel: Any,
    choice_environments: ChoiceEnvironmentRegistry,
    run_step: BuildStepRunner,
    *,
    compute_content_identity: bool = False,
) -> FactoredHostPlan:
    canonical_packed_order = _has_canonical_packed_coordinate_order(kernel)
    coordinates, cell_offsets = _packed_coordinates(kernel)
    cell_count = coordinates.shape[0]
    if cell_count == 0:
        raise ValueError("parametric kernel contains no reachable cells")
    environment_count = len(choice_environments)
    entries = kernel.entries
    maximum_continuations = (
        entries.maximum_source_continuation_count
        if isinstance(entries, PackedParametricKimiEntries)
        else max(
            (entry.source_continuation_count for entry in entries),
            default=1,
        )
    )
    continuation_stride = max(1, maximum_continuations)
    host_cell_keys = (
        coordinates[:, 0] * continuation_stride + coordinates[:, 1]
    ) * environment_count + coordinates[:, 2]
    host_cell_order: np.ndarray | None = run_step(
        "coordinate_host_sort",
        lambda: (
            None
            if canonical_packed_order
            else np.argsort(host_cell_keys, kind="stable").astype(np.int64, copy=False)
        ),
    )
    host_cell_lookup_keys = np.ascontiguousarray(
        host_cell_keys if host_cell_order is None else host_cell_keys[host_cell_order],
        dtype=np.int64,
    )

    # Consume the registry's native uint32 columns directly.  Calling
    # ``packed_columns()`` boxed every scalar into four Python tuples before
    # NumPy immediately unpacked three of them again.
    spec_buffer, seen_buffer, parent_buffer, _depth_buffer = (
        choice_environments.packed_buffers()
    )
    host_environment_columns = np.empty((3, environment_count), dtype=np.int64)
    for target, source in zip(
        host_environment_columns,
        (spec_buffer, seen_buffer, parent_buffer),
        strict=True,
    ):
        target[:] = np.frombuffer(source, dtype=np.uint32)
    del spec_buffer, seen_buffer, parent_buffer, _depth_buffer
    maximum_fields = max(
        (choice_spec.field_count for choice_spec in choice_environments.specs),
        default=0,
    )
    mask_stride = 1 << maximum_fields
    host_node_ids = np.arange(1, environment_count, dtype=np.int64)
    host_node_keys = (
        host_environment_columns[0, 1:] * mask_stride + host_environment_columns[1, 1:]
    ) * environment_count + host_environment_columns[2, 1:]
    host_environment_order = run_step(
        "coordinate_host_sort",
        lambda: np.argsort(host_node_keys, kind="stable").astype(np.int64, copy=False),
    )
    host_environment_lookup = np.stack(
        (
            host_node_keys[host_environment_order],
            host_node_ids[host_environment_order],
        ),
        axis=0,
    )
    host_required_masks = np.asarray(
        tuple(spec.required_mask for spec in choice_environments.specs),
        dtype=np.int64,
    )

    packed_device_int64, device_vector_offsets = _pack_factored_device_vectors(
        coordinates,
        host_cell_lookup_keys,
        host_cell_order,
        host_environment_columns,
        host_environment_lookup,
        host_required_masks,
    )

    def packed_view(name: str, shape: tuple[int, ...]) -> np.ndarray:
        index = _FACTORED_DEVICE_VECTOR_NAMES.index(name)
        start, stop = device_vector_offsets[index]
        view = packed_device_int64[start:stop].reshape(shape)
        view.setflags(write=False)
        return view

    coordinates = packed_view("coordinates", coordinates.shape)
    host_cell_lookup = packed_view("cell_lookup", (2, cell_count))
    host_environment_columns = packed_view(
        "environment_columns", host_environment_columns.shape
    )
    host_environment_lookup = packed_view(
        "environment_lookup", host_environment_lookup.shape
    )
    host_required_masks = packed_view("required_masks", host_required_masks.shape)

    if compute_content_identity:
        identity = structural_key(
            "factored-host-plan-v2",
            coordinates,
            host_cell_lookup,
            tuple(cell_offsets),
            host_environment_columns,
            host_environment_lookup,
            host_required_masks,
        )
    else:
        identity = None
    return FactoredHostPlan(
        coordinates=coordinates,
        cell_offsets=cell_offsets,
        cell_lookup=host_cell_lookup,
        environment_columns=host_environment_columns,
        environment_lookup=host_environment_lookup,
        required_masks=host_required_masks,
        packed_device_int64=packed_device_int64,
        device_vector_offsets=device_vector_offsets,
        cell_order_identity=canonical_packed_order,
        environment_count=environment_count,
        continuation_stride=continuation_stride,
        mask_stride=mask_stride,
        identity=identity,
        resident_bytes=int(
            coordinates.nbytes
            + host_cell_lookup.nbytes
            + 8 * len(cell_offsets)
            + host_environment_columns.nbytes
            + host_environment_lookup.nbytes
            + host_required_masks.nbytes
        ),
    )


class FactoredTorchLayout:
    """Protocol-neutral packed coordinate and program executor."""

    def __init__(
        self,
        kernel: Any,
        choice_environments: ChoiceEnvironmentRegistry,
        device: torch.device | str,
        *,
        host_plan: FactoredHostPlan | None = None,
        packed_device_int64: Tensor | None = None,
        cell_indices: Tensor | None = None,
        _build_step: BuildStepRunner | None = None,
    ) -> None:
        run_step = _build_step or _run_build_step
        self.choice_environments = choice_environments
        self.device = torch.device(device)
        if host_plan is None:
            host_plan = run_step(
                "coordinate_host_plan",
                lambda: build_factored_host_plan(kernel, choice_environments, run_step),
            )
        host_plan.validate_device_transfer()
        self.environment_count = host_plan.environment_count
        self.continuation_stride = host_plan.continuation_stride
        self.mask_stride = host_plan.mask_stride
        self.cell_order_identity = host_plan.cell_order_identity
        self.host_plan_sha256 = host_plan.identity
        self.host_plan_bytes = host_plan.resident_bytes

        def bind_device() -> tuple[
            Tensor,
            Tensor,
            Tensor,
            tuple[Tensor, ...],
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            Tensor,
            Tensor,
        ]:
            packed = packed_device_int64
            if packed is None:
                packed = torch.from_numpy(host_plan.packed_device_int64).to(self.device)
            elif (
                packed.device != self.device
                or packed.dtype != torch.int64
                or packed.ndim != 1
                or not packed.is_contiguous()
                or packed.numel() != host_plan.packed_device_int64.size
            ):
                raise ValueError("prepacked coordinate storage changed")

            def device_view(name: str) -> Tensor:
                start, stop = host_plan.device_vector_offset(name)
                return packed[start:stop]

            cell_coordinates = device_view("coordinates").view(
                host_plan.coordinates.shape
            )
            cell_lookup = device_view("cell_lookup").view(host_plan.cell_lookup.shape)
            # Compact arbitrary-start views are emitted in canonical cell
            # order.  Their lookup permutation is therefore already the
            # exact ``0..cell_count-1`` index vector needed by every core
            # slice; reuse that view instead of launching and retaining a
            # second device allocation for ``torch.arange``.
            if host_plan.cell_order_identity:
                resolved_cell_indices = cell_lookup[1]
                if cell_indices is not None:
                    raise ValueError("identity coordinate layout received cell indices")
            elif cell_indices is None:
                resolved_cell_indices = torch.arange(
                    host_plan.coordinates.shape[0],
                    dtype=torch.long,
                    device=self.device,
                )
            else:
                if (
                    cell_indices.device != self.device
                    or cell_indices.dtype != torch.int64
                    or cell_indices.ndim != 1
                    or not cell_indices.is_contiguous()
                    or cell_indices.numel() != host_plan.coordinates.shape[0]
                ):
                    raise ValueError("prepacked cell indices changed")
                resolved_cell_indices = cell_indices
            source_cells_by_core = tuple(
                resolved_cell_indices[
                    host_plan.cell_offsets[core_id] : host_plan.cell_offsets[
                        core_id + 1
                    ]
                ]
                for core_id in range(len(kernel.entries))
            )
            environment_columns = device_view("environment_columns").view(
                host_plan.environment_columns.shape
            )
            environment_lookup = device_view("environment_lookup").view(
                host_plan.environment_lookup.shape
            )
            required_masks = device_view("required_masks").view(
                host_plan.required_masks.shape
            )
            return (
                cell_coordinates,
                cell_lookup[0],
                cell_lookup[1],
                source_cells_by_core,
                environment_columns[0],
                environment_columns[1],
                environment_columns[2],
                environment_lookup[0],
                environment_lookup[1],
                required_masks,
            )

        (
            self.cell_coordinates,
            self.sorted_cell_keys,
            self.sorted_cell_indices,
            self.source_cells_by_core,
            self.environment_spec,
            self.environment_seen,
            self.environment_parent,
            self.sorted_environment_keys,
            self.sorted_environment_ids,
            self.required_masks,
        ) = run_step("coordinate_device_bind", bind_device)
        host_plan.coordinates.setflags(write=False)
        self.host_cell_coordinates = host_plan.coordinates
        self.source_cell_offsets = host_plan.cell_offsets
        self._continuation_guards: dict[object, Tensor] = {}
        self._continuation_tables: dict[object, Tensor] = {}
        self._host_cells_by_core: dict[int, dict[tuple[int, int], int]] = {}
        self._demanded_outgoing: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}

    def resident_device_tensors(self) -> tuple[Tensor, ...]:
        """Return one representative per owned device-storage family."""

        source_cells = next(
            (cells for cells in self.source_cells_by_core if cells.numel()),
            None,
        )
        return (
            self.cell_coordinates,
            *((source_cells,) if source_cells is not None else ()),
            *self._continuation_guards.values(),
            *self._continuation_tables.values(),
        )

    def _host_target_cells(self, core_id: int) -> dict[tuple[int, int], int]:
        known = self._host_cells_by_core.get(core_id)
        if known is not None:
            return known
        start = self.source_cell_offsets[core_id]
        stop = self.source_cell_offsets[core_id + 1]
        known = {
            (int(continuation), int(environment)): cell
            for cell, (_core, continuation, environment) in enumerate(
                self.host_cell_coordinates[start:stop], start=start
            )
        }
        self._host_cells_by_core[core_id] = known
        return known

    def demanded_outgoing(
        self,
        source_core_id: int,
        source_cell: int,
        edges: tuple[Any, ...],
    ) -> tuple[tuple[int, int], ...]:
        """Resolve only the outgoing applications demanded by one path cell.

        The semiring kernels continue to consume the packed program directly.
        Sequential sampling visits one cell per position, so expanding every
        edge over every cell in the source core is unnecessary.  This cache
        stores only ``(edge index, target cell)`` pairs for cells that an
        actual sampled path reaches.
        """

        key = (source_core_id, source_cell)
        known = self._demanded_outgoing.get(key)
        if known is not None:
            return known
        core, source_continuation, source_environment = (
            int(value) for value in self.host_cell_coordinates[source_cell]
        )
        if core != source_core_id:
            raise ValueError("source cell does not belong to the requested core")
        resolved: list[tuple[int, int]] = []
        for edge_index, edge in enumerate(edges):
            target_continuation = edge.continuation_program.apply(source_continuation)
            if target_continuation is None:
                continue
            target_environment = edge.choice_effect.apply(
                self.choice_environments, source_environment
            )
            if target_environment is None:
                continue
            target_cell = self._host_target_cells(edge.target_core_id).get(
                (target_continuation, target_environment)
            )
            if target_cell is not None:
                resolved.append((edge_index, target_cell))
        known = tuple(resolved)
        self._demanded_outgoing[key] = known
        return known

    def _coordinate_key(
        self, core: Tensor, continuation: Tensor, environment: Tensor
    ) -> Tensor:
        return (
            core * self.continuation_stride + continuation
        ) * self.environment_count + environment

    def _environment_key(self, spec: Tensor, seen: Tensor, parent: Tensor) -> Tensor:
        return (spec * self.mask_stride + seen) * self.environment_count + parent

    def _lookup_environments(
        self, spec: Tensor, seen: Tensor, parent: Tensor
    ) -> tuple[Tensor, Tensor]:
        # A short request-local horizon may not enter any choice environment.
        # No precompiled initial block is available to populate this table.
        if self.sorted_environment_keys.numel() == 0:
            return parent, torch.zeros_like(parent, dtype=torch.bool)
        keys = self._environment_key(spec, seen, parent)
        positions = torch.searchsorted(self.sorted_environment_keys, keys)
        in_range = positions < self.sorted_environment_keys.numel()
        safe = positions.clamp(max=max(0, self.sorted_environment_keys.numel() - 1))
        matched = in_range & (
            self.sorted_environment_keys.index_select(0, safe) == keys
        )
        targets = self.sorted_environment_ids.index_select(0, safe)
        return targets, matched

    def _apply_choice_program(
        self, program: ChoiceProgram, environments: Tensor
    ) -> tuple[Tensor, Tensor]:
        current = environments
        valid = torch.ones_like(current, dtype=torch.bool)
        for op in program.ops:
            if op.kind == "push":
                spec = torch.full_like(current, op.spec_id)
                seen = torch.zeros_like(current)
                current, found = self._lookup_environments(spec, seen, current)
                valid &= found
                continue
            nonempty = current != 0
            safe_current = current.clamp(min=0)
            spec = self.environment_spec.index_select(0, safe_current)
            seen = self.environment_seen.index_select(0, safe_current)
            parent = self.environment_parent.index_select(0, safe_current)
            matching_spec = nonempty & (spec == op.spec_id)
            if op.kind in {"select_first", "select_next"}:
                field_bit = 1 << op.field_index
                phase_guard = seen == 0 if op.kind == "select_first" else seen != 0
                guard = matching_spec & phase_guard & ((seen & field_bit) == 0)
                target, found = self._lookup_environments(
                    spec, seen | field_bit, parent
                )
                valid &= guard & found
                current = target
                continue
            required = self.required_masks.index_select(0, spec.clamp(min=0))
            valid &= matching_spec & ((seen & required) == required)
            current = parent
        return current, valid

    def _apply_choice_effect(
        self,
        effect: ChoiceEffectProgram,
        environments: Tensor,
    ) -> tuple[Tensor, Tensor]:
        current = environments
        valid = torch.ones_like(current, dtype=torch.bool)
        for step in effect.steps:
            step_valid = torch.zeros_like(current, dtype=torch.bool)
            target = current
            for program in step.programs:
                alternative_target, alternative_valid = self._apply_choice_program(
                    program, current
                )
                step_valid |= alternative_valid
                if step.commit:
                    target = alternative_target
            valid &= step_valid
            if step.commit:
                current = target
        return current, valid

    def _lookup_cells(
        self, core: Tensor, continuation: Tensor, environment: Tensor
    ) -> tuple[Tensor, Tensor]:
        keys = self._coordinate_key(core, continuation, environment)
        positions = torch.searchsorted(self.sorted_cell_keys, keys)
        in_range = positions < self.sorted_cell_keys.numel()
        safe = positions.clamp(max=self.sorted_cell_keys.numel() - 1)
        matched = in_range & (self.sorted_cell_keys.index_select(0, safe) == keys)
        return self.sorted_cell_indices.index_select(0, safe), matched

    def apply_edge(
        self,
        source_core_id: int,
        edge: Any,
    ) -> ParametricEdgeApplication:
        source_cells = self.source_cells_by_core[source_core_id]
        if source_cells.numel() == 0:
            empty = torch.empty(0, dtype=torch.long, device=self.device)
            return ParametricEdgeApplication(empty, empty)
        coordinates = self.cell_coordinates.index_select(0, source_cells)
        source_continuations = coordinates[:, 1]
        source_environments = coordinates[:, 2]
        continuation = edge.continuation_program
        guard_table = self._continuation_guards.get(continuation)
        if guard_table is None:
            guard_table = torch.tensor(
                tuple(
                    bool((continuation.source_guard_bits >> source_id) & 1)
                    for source_id in range(continuation.source_count)
                ),
                dtype=torch.bool,
                device=self.device,
            )
            self._continuation_guards[continuation] = guard_table
        guard = guard_table.index_select(0, source_continuations)
        if continuation.kind == "identity":
            target_continuations = source_continuations
        elif continuation.kind == "constant":
            target_continuations = torch.full_like(
                source_continuations, continuation.target_constant
            )
        else:
            continuation_map = self._continuation_tables.get(continuation)
            if continuation_map is None:
                continuation_map = torch.tensor(
                    continuation.target_table,
                    dtype=torch.long,
                    device=self.device,
                )
                self._continuation_tables[continuation] = continuation_map
            target_continuations = continuation_map.index_select(
                0, source_continuations
            )
        target_environments, choice_valid = self._apply_choice_effect(
            edge.choice_effect, source_environments
        )
        valid = guard & (target_continuations >= 0) & choice_valid
        target_cores = torch.full_like(target_continuations, edge.target_core_id)
        target_cells, target_exists = self._lookup_cells(
            target_cores, target_continuations.clamp(min=0), target_environments
        )
        valid &= target_exists
        return ParametricEdgeApplication(
            source_cell=source_cells[valid],
            target_cell=target_cells[valid],
        )


__all__ = [
    "BuildStepRunner",
    "CompactParametricTopologyHostIndex",
    "FactoredHostPlan",
    "FactoredTorchLayout",
    "ParametricEdgeApplication",
    "build_compact_parametric_topology_host_index",
    "build_factored_host_plan",
]
