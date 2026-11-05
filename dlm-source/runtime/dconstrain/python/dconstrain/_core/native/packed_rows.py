"""Exact packed-row interning with a NumPy reference fallback."""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from .extensions import load_optional_extension

_EMPTY_U64 = np.empty(0, dtype=np.uint64)
_EMPTY_I64 = np.empty(0, dtype=np.int64)
_EMPTY_U32 = np.empty(0, dtype=np.uint32)


_native_module = load_optional_extension("_packed_rows", "FA_DECODE_PACKED_ROWS_EXTENSION")


_MAX_CLASSIFIER_BLOCK_PLAN_BYTES = 256 * 1024


class PlannerTicketStatus(IntEnum):
    FREE = 0
    RESERVED = 1
    ARMED = 2
    RUNNING = 3
    READY = 4
    OVERSIZE = 5
    CANCELED = 6
    ERROR = 7
    CLOSED = 8
    STALE = 9
    BUSY = 10


class NativePlannerTopologyCapacityError(RuntimeError):
    """A bounded topology transaction produced no adoptable result."""


class PlannerDmaStatus(IntEnum):
    FREE = 0
    STAGED = 1
    ARMED = 2
    WAITING_PLANNER = 3
    EVENT_RECORDED = 4
    CONSUMED = 5
    CANCELED = 6
    OVERSIZE = 7
    ERROR = 8
    CLOSED = 9
    STALE = 10
    BUSY = 11


class RerootableSchemaSnapshot:
    """Native ownership of schema-universal topology and classifier state."""

    __slots__ = ("_capsule",)

    def __init__(self, capsule: object) -> None:
        self._capsule = capsule

    @property
    def info(self) -> dict[str, int | float]:
        return dict(_native_module.rerootable_schema_snapshot_info(self._capsule))

    @property
    def resident_bytes(self) -> int:
        """Native allocations including the immutable exclusion dictionary."""
        return _native_module.schema_snapshot_owned_bytes(self._capsule)

    def to_bytes(self) -> bytes:
        """Serialize only native-owned schema columns, never tickets or CUDA."""
        return _native_module.serialize_rerootable_schema_snapshot(self._capsule)

    def exclusion_positions_view(self) -> np.ndarray:
        """Borrow immutable native storage; the array keeps its owner alive."""
        return np.frombuffer(
            _native_module.schema_snapshot_exclusion_buffer(self._capsule),
            dtype=np.uint32,
        )

    def graph_views(self) -> tuple[np.ndarray, ...]:
        """Compatibility views only: the seven columns remain native-owned."""
        return tuple(
            np.frombuffer(column, dtype=dtype)
            for column, dtype in zip(
                _native_module.schema_snapshot_graph_buffers(self._capsule),
                (
                    np.uint32,
                    np.uint32,
                    np.int32,
                    np.uint8,
                    np.int32,
                    np.uint32,
                    np.uint32,
                ),
                strict=True,
            )
        )

    def runtime_geometry(self) -> tuple[int, ...]:
        return _native_module.schema_snapshot_runtime_geometry(self._capsule)

    def state_row_index(self, core: int, continuation: int) -> int:
        return _native_module.schema_snapshot_state_row(
            self._capsule, core, continuation
        )

    def protocol_coordinates(self) -> tuple[int, int, int, int] | None:
        return _native_module.schema_snapshot_protocol_coordinates(self._capsule)

    def core_flags(self, core: int) -> int:
        return _native_module.schema_snapshot_core_flags(self._capsule, core)

    def scalar_edge_flags_view(self) -> np.ndarray:
        return np.frombuffer(
            _native_module.schema_snapshot_scalar_flags(self._capsule), dtype=np.uint8
        ).reshape(-1, 2)

    def replay_semantic_views(self):
        values = _native_module.schema_snapshot_replay_semantics(self._capsule)
        return (
            None
            if values is None
            else tuple(
                np.frombuffer(value, dtype=np.uint8 if i == 4 else np.uint32)
                for i, value in enumerate(values)
            )
        )


def restore_rerootable_schema_snapshot(payload: bytes) -> RerootableSchemaSnapshot:
    """Restore the same ready C++ representation without rebuilding indexes."""
    if _native_module is None:
        raise RuntimeError("native rerootable snapshot support is unavailable")
    return RerootableSchemaSnapshot(
        _native_module.deserialize_rerootable_schema_snapshot(payload)
    )


@dataclass(frozen=True, slots=True)
class NativeTopologyResult:
    """Python-owned compact copy of one ticket's authoritative topology.

    Public export uses bytes columns. The private adoption route uses read-only
    views of a single immutable bytes owner; neither route retains ticket RAM.
    """

    status: PlannerTicketStatus
    request_identity: int
    generation: int
    start_state: int
    start_row: int
    start_environment: int
    horizon: int
    schema_registry_count: int
    registry_count: int
    active_row_ids: bytes | memoryview
    reachable_words: bytes | memoryview
    productive_words: bytes | memoryview
    frontier_cells: bytes | memoryview
    appended_specs: bytes | memoryview
    appended_masks: bytes | memoryview
    appended_parents: bytes | memoryview
    appended_depths: bytes | memoryview
    positions_visited: int
    fixed_point_position: int | None
    state_visits: int
    edge_visits: int
    choice_applications: int
    traversal_nanoseconds: int
    productivity_nanoseconds: int
    word_stride: int


def _immutable_topology_buffer(value: object) -> bytes | memoryview:
    """Keep only proven immutable bytes ownership; freeze all other inputs."""

    if isinstance(value, bytes):
        return value
    if (
        isinstance(value, memoryview)
        and value.readonly
        and value.c_contiguous
        and isinstance(value.obj, bytes)
    ):
        return value if value.format == "B" and value.ndim == 1 else value.cast("B")
    return bytes(value)


def _unpack_owned_topology_payload(payload: object) -> tuple[memoryview, ...]:
    if not isinstance(payload, bytes) or len(payload) < 64:
        raise ValueError("native topology packed payload has an invalid header")
    lengths = struct.unpack_from("=8Q", payload)
    view = memoryview(payload)
    columns = []
    offset = 64
    for length, width in zip(lengths, (4, 8, 8, 8, 4, 4, 4, 4), strict=True):
        padded = (length + 7) & ~7
        if length % width or padded > len(payload) - offset:
            raise ValueError("native topology packed section has an invalid size")
        if any(view[offset + length : offset + padded]):
            raise ValueError("native topology packed section has invalid padding")
        columns.append(view[offset : offset + length])
        offset += padded
    if offset != len(payload):
        raise ValueError("native topology packed payload has trailing bytes")
    return tuple(columns)


class PlannerTicket:
    """POD identity for one bounded request-local native transaction."""

    __slots__ = ("_generation", "_request_identity", "_service", "_slot")

    def __init__(
        self,
        service: PersistentPlannerService,
        slot: int,
        request_identity: int,
        generation: int,
    ) -> None:
        self._service = service
        self._slot = slot
        self._request_identity = request_identity
        self._generation = generation

    def _args(self) -> tuple[object, int, int, int]:
        return (
            self._service._capsule,
            self._slot,
            self._request_identity,
            self._generation,
        )

    def arm(self) -> PlannerTicketStatus:
        return PlannerTicketStatus(_native_module.arm_planner_ticket(*self._args()))

    def poll(self) -> dict[str, int]:
        return dict(_native_module.poll_planner_ticket(*self._args()))

    def wait(self, *, timeout_ns: int = 5_000_000_000) -> dict[str, int]:
        return dict(_native_module.wait_planner_ticket(*self._args(), timeout_ns))

    def cancel(self) -> PlannerTicketStatus:
        return PlannerTicketStatus(_native_module.cancel_planner_ticket(*self._args()))

    def release(self) -> PlannerTicketStatus:
        return PlannerTicketStatus(_native_module.release_planner_ticket(*self._args()))

    def result(self) -> tuple[object, ...]:
        return tuple(_native_module.planner_ticket_result(*self._args()))

    def replay(
        self, token_ids, *, padding_coordinate, pad_token_id, non_emitting_token_ids=()
    ):
        """Thin native call: no Python token/byte transition interpreter."""
        tokens = np.ascontiguousarray(token_ids, dtype=np.int64)
        ignored = np.ascontiguousarray(tuple(non_emitting_token_ids), dtype=np.int64)
        if tokens.ndim != 1 or ignored.ndim != 1:
            raise ValueError("native replay requires one-dimensional token tapes")
        return _native_module.replay_planner_ticket(
            *self._args(),
            tokens,
            ignored,
            *padding_coordinate,
            pad_token_id,
        )

    def topology_result(
        self, *, timeout_ns: int = 5_000_000_000, _packed: bool = False
    ) -> NativeTopologyResult:
        """Copy only the compact reroot result after a terminal transaction."""

        try:
            raw = _native_module.planner_ticket_topology_result(*self._args(), timeout_ns)
        except RuntimeError as error:
            # Only failure reads this existing POD descriptor. Preserve the
            # native phase/code before request cleanup retires the ticket;
            # status alone cannot distinguish geometry capacity from a bug.
            diagnostic = self.poll()
            if (
                diagnostic.get("status") == PlannerTicketStatus.OVERSIZE
                and diagnostic.get("error_domain") == 1
                and diagnostic.get("error_code") == 2
            ):
                raise NativePlannerTopologyCapacityError(
                    f"native topology capacity exceeded: {diagnostic}"
                ) from error
            raise RuntimeError(f"{error}; planner diagnostic: {diagnostic}") from error
        if len(raw) == 3:
            identity, payload, metrics = raw
            columns = _unpack_owned_topology_payload(payload)
        else:
            # Compatibility with an older optional extension, never an excuse
            # to expose mutable native slot storage through the public API.
            identity, *columns, metrics = raw
            if len(columns) != 8:
                raise ValueError("native topology result has invalid columns")
        columns = tuple(
            _immutable_topology_buffer(column) if _packed else bytes(column)
            for column in columns
        )
        active, reachable, productive, frontier, specs, masks, parents, depths = columns
        (
            status,
            request_identity,
            generation,
            start_state,
            start_row,
            start_environment,
            horizon,
            schema_registry_count,
            registry_count,
        ) = identity
        (
            positions_visited,
            fixed_point_position,
            state_visits,
            edge_visits,
            choice_applications,
            traversal_nanoseconds,
            productivity_nanoseconds,
            word_stride,
        ) = metrics
        fixed = int(fixed_point_position)
        return NativeTopologyResult(
            status=PlannerTicketStatus(int(status)),
            request_identity=int(request_identity),
            generation=int(generation),
            start_state=int(start_state),
            start_row=int(start_row),
            start_environment=int(start_environment),
            horizon=int(horizon),
            schema_registry_count=int(schema_registry_count),
            registry_count=int(registry_count),
            active_row_ids=active,
            reachable_words=reachable,
            productive_words=productive,
            frontier_cells=frontier,
            appended_specs=specs,
            appended_masks=masks,
            appended_parents=parents,
            appended_depths=depths,
            positions_visited=int(positions_visited),
            fixed_point_position=None if fixed < 0 else fixed,
            state_visits=int(state_visits),
            edge_visits=int(edge_visits),
            choice_applications=int(choice_applications),
            traversal_nanoseconds=int(traversal_nanoseconds),
            productivity_nanoseconds=int(productivity_nanoseconds),
            word_stride=int(word_stride),
        )

    def transfer_result(self) -> tuple[dict[str, int], bytes]:
        """Copy the compact production H2D input prefix for tests."""

        layout, payload = _native_module.planner_ticket_transfer_result(*self._args())
        return dict(layout), bytes(payload)

    def consume_boolean_into(
        self,
        active_indices: object,
        token_rows: object,
        group_ids: object,
        active_rows: object,
        group_support: object,
    ) -> PlannerTicketStatus:
        """Run the native solver ingress without materializing ticket results.

        Inputs and outputs must expose contiguous typed buffers.  This method
        is the Python test/compatibility bridge; native production callers use
        ``PersistentPlannerService::ConsumeBoolean`` directly.
        """

        return PlannerTicketStatus(
            _native_module.consume_planner_ticket_boolean_into(
                *self._args(),
                active_indices,
                token_rows,
                group_ids,
                active_rows,
                group_support,
            )
        )


class PersistentPlannerService:
    """One CPU-only worker and a bounded preallocated native ticket ring."""

    __slots__ = ("_capsule", "_closed", "_membership_only")

    def __init__(self, capsule: object) -> None:
        self._capsule = capsule
        self._closed = False
        self._membership_only = False

    @property
    def info(self) -> dict[str, object]:
        return dict(_native_module.persistent_planner_service_info(self._capsule))

    def reserve(
        self,
        *,
        request_identity: int,
        generation: int,
        start_state: int,
        start_row: int,
        start_core: int | None = None,
        start_continuation: int | None = None,
        start_environment: int,
        horizon: int,
        active_codes: np.ndarray,
        edge_label_ids: np.ndarray,
        group_label_lengths: np.ndarray,
        total_label_count: int,
        token_ids: np.ndarray,
        special_token_ids: np.ndarray,
        ordinary_label_count: int,
        derive_classifier_from_snapshot: bool = False,
    ) -> PlannerTicket:
        if self._membership_only:
            raise ValueError("membership-only planner requires reserve_schema_ticket")
        resolve_start_row = start_core is not None or start_continuation is not None
        if resolve_start_row and (start_core is None or start_continuation is None):
            raise ValueError("start_core and start_continuation must be paired")
        slot, request, ticket_generation = _native_module.reserve_planner_ticket(
            self._capsule,
            request_identity,
            generation,
            start_state,
            start_row,
            0 if start_core is None else start_core,
            0 if start_continuation is None else start_continuation,
            start_environment,
            horizon,
            np.ascontiguousarray(active_codes, dtype=np.uint64),
            np.ascontiguousarray(edge_label_ids, dtype=np.int64),
            np.ascontiguousarray(group_label_lengths, dtype=np.int64),
            total_label_count,
            np.ascontiguousarray(token_ids, dtype=np.uint32),
            np.ascontiguousarray(special_token_ids, dtype=np.uint32),
            ordinary_label_count,
            derive_classifier_from_snapshot,
            resolve_start_row,
        )
        return PlannerTicket(self, slot, request, ticket_generation)

    def close(self) -> None:
        if not self._closed:
            _native_module.close_persistent_planner_service(self._capsule)
            self._closed = True

    def reserve_schema_ticket(
        self,
        *,
        request_identity: int,
        generation: int,
        start_core: int,
        start_continuation: int,
        start_environment: int,
        horizon: int,
        registry_suffix: tuple[bytes | memoryview, ...] | None = None,
        terminal_coordinate: tuple[int, int, int] | None = None,
        require_sampling: bool = True,
        require_semantic: bool = False,
    ) -> PlannerTicket:
        """Reserve using only authoritative POD state and schema snapshot."""

        if self._membership_only and (require_sampling or require_semantic):
            raise ValueError("membership-only planner excludes sampling and semantic payloads")
        suffix = (b"", b"", b"", b"") if registry_suffix is None else registry_suffix
        if len(suffix) != 4:
            raise ValueError("registry suffix must contain four uint32 columns")
        suffix_arrays = tuple(
            np.frombuffer(column, dtype=np.uint32) for column in suffix
        )
        terminal = (0, 0, 0) if terminal_coordinate is None else terminal_coordinate
        if len(terminal) != 3 or any(
            type(value) is not int or not 0 <= value < 2**32 for value in terminal
        ):
            raise ValueError("terminal coordinate must contain three uint32 values")
        slot, request, ticket_generation = _native_module.reserve_schema_planner_ticket(
            self._capsule,
            request_identity,
            generation,
            start_core,
            start_continuation,
            start_environment,
            horizon,
            *suffix_arrays,
            terminal_coordinate is not None,
            *terminal,
            require_sampling,
            require_semantic,
        )
        return PlannerTicket(self, slot, request, ticket_generation)

    def __enter__(self) -> PersistentPlannerService:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


class PlannerDmaTicket:
    """Request-owned native DMA lease keyed to one planner ticket."""

    __slots__ = ("_dma", "_ticket")

    def __init__(self, dma: PersistentPlannerDmaService, ticket: PlannerTicket) -> None:
        self._dma = dma
        self._ticket = ticket

    def _args(self) -> tuple[object, int, int, int]:
        return (self._dma._capsule, *self._ticket._args()[1:])

    def arm_on_next_graph_replay(self) -> PlannerDmaStatus:
        return PlannerDmaStatus(_native_module.stage_planner_dma_replay(*self._args()))

    def stage_for_serial(self) -> PlannerDmaStatus:
        """Stage without publishing a Graph replay callback."""

        return PlannerDmaStatus(_native_module.stage_planner_dma_serial(*self._args()))

    def arm_now(self) -> PlannerDmaStatus:
        """Arm an already staged strict native serial ticket."""

        return PlannerDmaStatus(_native_module.arm_planner_dma_now(*self._args()))

    def poll(self) -> dict[str, int | float]:
        return dict(_native_module.poll_planner_dma_ticket(*self._args()))

    def status(self) -> PlannerDmaStatus:
        """Return the O(1) publication status without descriptor allocation."""

        return PlannerDmaStatus(_native_module.poll_planner_dma_status(*self._args()))

    def failure_diagnostics(self) -> dict[str, dict[str, int | float]]:
        """Materialize native error metadata only after a failed consume."""

        return {"dma": self.poll(), "planner": self._ticket.poll()}

    def topology_result(
        self, *, timeout_ns: int = 5_000_000_000, _packed: bool = False
    ) -> NativeTopologyResult:
        return self._ticket.topology_result(timeout_ns=timeout_ns, _packed=_packed)

    def replay(self, token_ids, **kwargs):
        return self._ticket.replay(token_ids, **kwargs)

    def wait(self, *, timeout_ns: int = 5_000_000_000) -> dict[str, int | float]:
        return dict(_native_module.wait_planner_dma_ticket(*self._args(), timeout_ns))

    def wait_on_stream(self, cuda_stream: int) -> tuple[dict, dict] | PlannerDmaStatus:
        result = _native_module.wait_planner_dma_on_stream(*self._args(), cuda_stream)
        if isinstance(result, int):
            return PlannerDmaStatus(result)
        descriptor, layout = result
        return dict(descriptor), dict(layout)

    def cancel(self) -> PlannerDmaStatus:
        return PlannerDmaStatus(_native_module.cancel_planner_dma_ticket(*self._args()))

    def record_consumption(self, cuda_stream: int) -> PlannerDmaStatus:
        return PlannerDmaStatus(
            _native_module.record_planner_dma_consumption(*self._args(), cuda_stream)
        )

    def native_boolean_bridge(self) -> object:
        """Return the request-owned raw CUDA bridge without materialization."""

        return _native_module.create_planner_dma_boolean_bridge(*self._args())

    def release(self) -> PlannerDmaStatus:
        return PlannerDmaStatus(_native_module.release_planner_dma_ticket(*self._args()))

    def synchronize_for_test(self) -> PlannerDmaStatus:
        return PlannerDmaStatus(_native_module.synchronize_planner_dma_ticket_for_test(*self._args()))

    def device_bytes_for_test(self, *, applications_only: bool = False) -> bytes:
        """Synchronous test-only copy; optional exact expanded S/T/G columns."""
        if applications_only:
            return bytes(
                _native_module.copy_planner_dma_device_bytes_for_test(*self._args(), 1)
            )
        return bytes(_native_module.copy_planner_dma_device_bytes_for_test(*self._args()))


class PersistentPlannerDmaService:
    """Prewarmed pinned/device slots plus a persistent native DMA lane."""

    __slots__ = ("_capsule", "_closed", "_planner")

    def __init__(self, capsule: object, planner: PersistentPlannerService) -> None:
        self._capsule = capsule
        self._planner = planner
        self._closed = False

    @property
    def info(self) -> dict[str, object]:
        return dict(_native_module.persistent_planner_dma_service_info(self._capsule))

    def stage(self, ticket: PlannerTicket) -> PlannerDmaTicket:
        if ticket._service is not self._planner:
            raise ValueError("planner DMA ticket belongs to a different service")
        return PlannerDmaTicket(self, ticket)

    def close(self) -> None:
        if not self._closed:
            _native_module.close_persistent_planner_dma_service(self._capsule)
            self._closed = True

    def __enter__(self) -> PersistentPlannerDmaService:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def _close_native_services(planner, dma=None, *, cause=None):
    """Try both owned services; cleanup must not replace the primary error."""
    first = cause
    for service in (dma, planner):
        if service is None:
            continue
        try:
            service.close()
        except BaseException as error:
            if first is None:
                first = error
            else:
                note = f"Additional native planner cleanup failure: {error!r}"
                if hasattr(first, "add_note"):
                    first.add_note(note)
                else:
                    logging.getLogger(__name__).warning(note)
    if cause is None and first is not None:
        raise first


class NativePlannerRuntime:
    """Schema-owned native snapshot plus CPU planner and CUDA DMA lane."""

    __slots__ = (
        "program",
        "schema_registry_count",
        "snapshot",
        "planner",
        "dma",
        "_retired",
        "_sampling_schema",
        "_scalar_schema",
        "_scalar_schema_attempted",
    )

    def __init__(
        self,
        program: object,
        snapshot: RerootableSchemaSnapshot,
        planner: PersistentPlannerService,
        dma: PersistentPlannerDmaService,
    ) -> None:
        # Retain the schema program for CPU fallback and semantic consumers.
        # The snapshot owns its native columns independently.
        self.program = program
        self.schema_registry_count = int(snapshot.info["initial_registry_count"])
        self.snapshot = snapshot
        self.planner = planner
        self.dma = dma
        self._retired: list[PlannerDmaTicket] = []
        self._sampling_schema = None
        self._scalar_schema = None
        self._scalar_schema_attempted = False

    def scalar_schema(self, ticket, device):
        """Lazy immutable original-byte/enum source, on this existing owner."""
        if ticket._dma is not self.dma:
            raise RuntimeError("scalar ticket belongs to another schema runtime")
        if self.dma._closed:
            raise RuntimeError("scalar schema runtime is closed")
        if not self._scalar_schema_attempted:
            from ..runtime.torch.symbolic.native_scalar_prefix import (
                prepare_native_scalar_schema,
            )

            self._scalar_schema = prepare_native_scalar_schema(
                self.program, device=device
            )
            self._scalar_schema_attempted = True
        if self._scalar_schema is not None:
            import torch

            requested = torch.device(device)
            actual = self._scalar_schema.edge_flags.device
            if requested.type != actual.type or requested.index not in (
                None,
                actual.index,
            ):
                raise RuntimeError("scalar schema device changed")
        return self._scalar_schema

    def sampling_schema(self, ticket, bridge, module, device_anchor):
        """Lazy universal GPU membership owner; never a pointer-keyed cache.

        Only an actual ordered-sampling BLOCK calls this method. The native
        adapter checks the live ticket and exact immutable schema identity.
        Dynamic tables and numerical outputs remain owned by that BLOCK.
        """
        if ticket._dma is not self.dma:
            raise RuntimeError("sampling ticket belongs to another schema runtime")
        if self._sampling_schema is None:
            self._sampling_schema = module.make_planner_sampling_schema_291(
                bridge,
                device_anchor,
            )
        return self._sampling_schema

    def validate_program(self, program: object) -> None:
        if self.program is not program:
            raise RuntimeError("native planner runtime belongs to another program")

    def validate_topology_result(self, topology: NativeTopologyResult) -> None:
        if topology.schema_registry_count != self.schema_registry_count:
            raise RuntimeError("native planner topology schema registry changed")

    def reclaim(self) -> None:
        for ticket in tuple(self._retired):
            self.retire(ticket)

    def retire(self, ticket: PlannerDmaTicket) -> None:
        # Retain the exact cleanup key before either native call can fail.
        # A retry must also repeat cancel if the first call never completed.
        if all(pending is not ticket for pending in self._retired):
            self._retired.append(ticket)
        ticket.cancel()
        status = ticket.release()
        if status in {PlannerDmaStatus.FREE, PlannerDmaStatus.STALE}:
            self._retired[:] = [pending for pending in self._retired if pending is not ticket]
        elif status is not PlannerDmaStatus.BUSY:
            raise RuntimeError(
                f"native planner ticket release failed with status {int(status)}"
            )

    def close(self) -> None:
        _close_native_services(self.planner, self.dma)
        self._retired.clear()
        self._sampling_schema = None
        self._scalar_schema = None
        self._scalar_schema_attempted = False


def notify_planner_dma_after_cuda_graph_replay() -> PlannerDmaStatus:
    """Consume the current thread's one-shot replay notification."""

    return PlannerDmaStatus(_native_module.notify_planner_dma_replay())


def disarm_planner_dma_replay() -> PlannerDmaStatus:
    """Fail closed when replay/eager/cancel exits without the expected hook."""

    return PlannerDmaStatus(_native_module.disarm_planner_dma_replay())


def create_rerootable_schema_snapshot(
    topology_columns: tuple[np.ndarray, ...],
    classifier_snapshot: tuple,
    program_columns: tuple[np.ndarray, ...] | None = None,
    reduction_columns: tuple[np.ndarray, ...] | None = None,
    weighted_columns: tuple[np.ndarray, ...] | None = None,
    runtime_columns: tuple[np.ndarray, ...] | None = None,
    kernel_columns: tuple[np.ndarray, ...] | None = None,
    execution_columns: tuple[np.ndarray, ...] | None = None,
) -> RerootableSchemaSnapshot:
    """Copy immutable topology/program/registry columns into native ownership."""

    if _native_module is None:
        raise RuntimeError("native rerootable snapshot support is unavailable")
    if len(topology_columns) != 18:
        raise ValueError("rerootable topology requires exactly 18 columns")
    dtypes = (
        np.uint32,
        np.uint32,
        np.int32,
        np.uint8,
        np.int32,
        np.uint32,
        np.uint32,
        np.uint32,
        np.uint32,
        np.uint32,
        np.uint32,
        np.uint32,
        np.uint32,
        np.uint8,
        np.uint32,
        np.uint8,
        np.uint32,
        np.int32,
    )
    columns = tuple(
        np.ascontiguousarray(column, dtype=dtype)
        for column, dtype in zip(topology_columns, dtypes, strict=True)
    )
    if program_columns is None:
        program = ()
    else:
        if len(program_columns) != 20:
            raise ValueError("rerootable packed program requires exactly 20 columns")
        program_dtypes = (
            np.uint32,
            np.uint32,
            np.uint32,
            np.uint32,
            np.uint32,
            np.int32,
            np.int8,
            np.int64,
            np.int64,
            np.int64,
            np.int64,
            np.int64,
            np.int64,
            np.uint32,
            np.uint8,
            np.uint32,
            np.int32,
            np.uint8,
            np.uint8,
            np.uint8,
        )
        program = tuple(
            np.ascontiguousarray(column, dtype=dtype)
            for column, dtype in zip(program_columns, program_dtypes, strict=True)
        )
    if reduction_columns is None:
        reduction = ()
    else:
        if len(reduction_columns) not in (4, 10):
            raise ValueError("rerootable reduction base requires 4 or 10 columns")
        reduction_dtypes = (np.uint64, np.uint32, np.int64, np.uint32)
        if len(reduction_columns) == 10:
            reduction_dtypes += (
                np.int64,
                np.uint32,
                np.int64,
                np.int64,
                np.uint32,
                np.int64,
            )
        reduction = tuple(
            np.ascontiguousarray(column, dtype=dtype)
            for column, dtype in zip(reduction_columns, reduction_dtypes, strict=True)
        )
    return RerootableSchemaSnapshot(
        _native_module.create_rerootable_schema_snapshot(
            columns,
            classifier_snapshot,
            program,
            reduction,
            None
            if weighted_columns is None
            else tuple(
                np.ascontiguousarray(column, dtype=np.int64)
                for column in weighted_columns
            ),
            None
            if runtime_columns is None
            else tuple(
                np.ascontiguousarray(column, dtype=dtype)
                for column, dtype in zip(
                    runtime_columns,
                    (np.uint32, np.uint32, np.uint32, np.uint8, np.uint32, np.uint32)[
                        : len(runtime_columns)
                    ],
                    strict=True,
                )
            ),
            None
            if kernel_columns is None
            else tuple(
                np.ascontiguousarray(column, dtype=np.uint32 if i < 9 else np.uint8)
                for i, column in enumerate(kernel_columns)
            ),
            execution_columns,
        )
    )


def create_persistent_planner_service(
    snapshot: RerootableSchemaSnapshot,
    *,
    ring_capacity: int,
    environment_capacity: int,
    horizon_capacity: int,
    active_code_capacity: int,
    edge_label_capacity: int,
    group_capacity: int,
    total_label_capacity: int,
    token_capacity: int,
    special_token_capacity: int,
    cell_capacity: int | None = None,
    application_capacity: int | None = None,
    diagnostics: bool = False,
    elastic_topology: bool = False,
) -> PersistentPlannerService:
    """Create a CPU worker; elastic topology treats capacities as initial sizes."""

    if type(diagnostics) is not bool:
        raise TypeError("planner diagnostics must be bool")
    if type(elastic_topology) is not bool:
        raise TypeError("elastic_topology must be bool")
    if _native_module is None:
        raise RuntimeError("native persistent planner support is unavailable")
    if cell_capacity is None:
        cell_capacity = max(1, int(snapshot.info["row_count"]) * environment_capacity)
    if application_capacity is None:
        application_capacity = max(
            1, int(snapshot.info["transition_count"]) * environment_capacity
        )
    return PersistentPlannerService(
        _native_module.create_persistent_planner_service(
            snapshot._capsule,
            ring_capacity,
            environment_capacity,
            horizon_capacity,
            active_code_capacity,
            edge_label_capacity,
            group_capacity,
            total_label_capacity,
            token_capacity,
            special_token_capacity,
            cell_capacity,
            application_capacity,
            diagnostics,
            elastic_topology,
        )
    )


def create_persistent_planner_dma_service(
    planner: PersistentPlannerService,
    *,
    slot_bytes: int = 1024 * 1024 * 1024,
    component_timing: bool = False,
) -> PersistentPlannerDmaService:
    """Create the Phase 4 native pinned/device transfer lane.

    CUDA resources are allocated once here. Dynamic contents remain owned by
    one planner ticket and are invalidated on release.
    """

    if _native_module is None:
        raise RuntimeError("native persistent planner DMA support is unavailable")
    if slot_bytes <= 0 or slot_bytes > 1024 * 1024 * 1024:
        raise ValueError("planner DMA slot_bytes must be in (0, 1 GiB]")
    if type(component_timing) is not bool:
        raise TypeError("component_timing must be bool")
    return PersistentPlannerDmaService(
        _native_module.create_persistent_planner_dma_service(
            planner._capsule,
            slot_bytes,
            component_timing,
        ),
        planner,
    )


def _weighted_schema_columns(program):
    """SCHEMA-only immutable recipes, never an adopted BLOCK projection.

    Consume packed entry CSR directly: do not instantiate Python edges,
    labels or continuation objects just to read their semantic columns.
    """
    from .symbolic_schema import prepare_schema_semantic_columns

    base = program.base
    reduction = program.reduction_base
    source = reduction.full_partition_plan
    semantic = prepare_schema_semantic_columns(base)
    return tuple(
        np.asarray(column, dtype=np.int64)
        for column in (
            source.marginal_default_labels,
            reduction.marginal_term_override_global_ids,
            reduction.marginal_term_default_global_ids,
            reduction.marginal_term_row_ids,
            reduction.marginal_term_membership_ids,
            source.marginal_memberships.offsets,
            source.marginal_memberships.packed_token_ids(),
            *semantic,
            np.argsort(reduction.marginal_term_membership_ids, kind="stable"),
        )
    )


def _runtime_schema_columns(program: object) -> tuple[np.ndarray, ...]:
    """Cold-only lowering. No compiler/edge objects survive in these columns."""
    from ..protocols.kimi.parametric import ParametricKimiState

    compiler = program.compiler
    entries = program.base.entries
    metadata = np.empty(4 + len(entries), dtype=np.uint32)
    metadata[:4] = (
        compiler.start.local_core_id,
        compiler.start.continuation_id,
        compiler.padding.local_core_id,
        compiler.padding.continuation_id,
    )
    for core_id, core in enumerate(compiler.states.cores):
        flags = int(core.phase == "prefix")
        flags |= 2 * int(
            core.phase
            in {"schema_leading_whitespace", "schema", "schema_trailing_whitespace"}
        )
        flags |= 4 * int(compiler.is_complete(ParametricKimiState(core_id, 0)))
        flags |= 8 * int(core_id == compiler.padding.local_core_id)
        flags |= 16 * int(core.schema_local_core_id is not None)
        metadata[4 + core_id] = flags
    return (
        metadata,
        entries.semantic_offsets,
        entries.semantic_choice_ids,
        np.fromiter(
            (spec.kind == "enum_value" for spec in compiler.semantic_specs),
            dtype=np.uint8,
            count=len(compiler.semantic_specs),
        ),
        entries.semantic_alternative_ids,
        entries.semantic_occurrence_ids,
    )


def _kernel_schema_columns(base):
    """One cold lowering; the published owner retains no Python edge/spec nodes."""
    entries = base.entries
    terminals, terminal_offsets, text, text_offsets = [], [0], bytearray(), [0]
    for spec in base.semantic_choice_specs:
        terminals.extend(spec.terminal_alternative_ids)
        terminal_offsets.append(len(terminals))
        for value in (spec.kind, spec.path):
            text.extend(value.encode("utf-8"))
            text_offsets.append(len(text))
    return (
        entries.partition_ids,
        entries.source_continuation_counts,
        entries.label_values,
        np.asarray(
            [s.alternative_count for s in base.semantic_choice_specs], dtype=np.uint32
        ),
        np.asarray(base.semantic_choice_depths, dtype=np.uint32),
        np.asarray(terminal_offsets, dtype=np.uint32),
        np.asarray(terminals, dtype=np.uint32),
        np.asarray(text_offsets, dtype=np.uint32),
        np.asarray(
            [p.target_core_id for p in entries.continuation_programs], dtype=np.uint32
        ),
        entries.label_kinds,
        np.frombuffer(text, dtype=np.uint8),
    )


def _build_native_planner_schema_snapshot(
    program: object,
) -> RerootableSchemaSnapshot:
    """CPU-only cold preparation; all resulting columns are schema-universal."""
    from .schema_execution import lower_execution_columns

    base = program.base
    if program._service_vocabulary is None:
        program._service_vocabulary = program.builder.token_oracle.vocabulary
    graph = base.packed_graph
    choices = base.packed_choice_effects
    entries = base.entries
    classifier = program.classifier_pack
    reduction = program.reduction_base
    packed_program = program.program_base
    registry = program.compiler.choice_environments
    registry_buffers = registry.packed_buffers()
    if len(registry) < 1 or any(len(column) < 1 for column in registry_buffers):
        raise RuntimeError("choice registry lost its universal empty environment")
    # Only environment zero is schema-universal.  A runtime created after an
    # earlier sample has extended the shared Python registry must not capture
    # those dynamic numeric IDs in its persistent snapshot.
    registry_columns = tuple(
        np.asarray([int(column[0])], dtype=np.uint32) for column in registry_buffers
    )
    del registry_buffers
    if any(int(column[0]) != 0 for column in registry_columns):
        raise RuntimeError("universal empty choice environment changed")
    classifier_snapshot = (
        classifier.ordinary_token_ids,
        classifier.partition_defaults,
        classifier.partition_override_offsets,
        classifier.override_outcomes,
        classifier.membership_offsets,
        classifier.membership_tokens_u32be,
        classifier.membership_row_ids,
    )
    topology_columns = (
        graph.row_offsets,
        graph.transition_target_rows,
        graph.transition_choice_effect_ids,
        graph.productivity_modes,
        graph.productivity_choice_effect_ids,
        choices.spec_field_counts,
        choices.spec_required_masks,
        *(np.asarray(column, dtype=np.uint32) for column in registry_columns),
        choices.effect_step_offsets,
        choices.step_program_offsets,
        choices.step_commits,
        choices.program_op_offsets,
        choices.op_kinds,
        choices.op_specs,
        choices.op_fields,
    )
    program_columns = (
        graph.state_local_core_ids,
        graph.state_continuation_ids,
        entries.edge_offsets,
        entries.edge_target_core_ids,
        entries.edge_continuation_program_ids,
        entries.edge_choice_effect_ids,
        packed_program.continuation_kind,
        packed_program.continuation_source_count,
        packed_program.continuation_guard_offsets,
        packed_program.continuation_guard_words,
        packed_program.continuation_constant,
        packed_program.continuation_table_offsets,
        packed_program.continuation_table,
        packed_program.choice_op_offsets,
        packed_program.choice_op_kind,
        packed_program.choice_op_spec,
        packed_program.choice_op_field,
        packed_program.choice_op_alternative_end,
        packed_program.choice_op_step_end,
        packed_program.choice_op_step_commit,
    )
    reduction_columns = (
        reduction.ordinary_label_codes,
        entries.label_offsets,
        reduction.all_edge_label_ids,
        np.asarray(reduction.special_token_ids_host, dtype=np.uint32),
        np.asarray(
            reduction.full_partition_plan.reduction_memberships.offsets, dtype=np.int64
        ),
        reduction.full_partition_plan.reduction_memberships.packed_token_ids(),
        reduction.ordinary_label_membership_ids[
            reduction.ordinary_label_source_indices
        ],
        np.asarray(reduction.ordinary_exclusion_membership_offsets, dtype=np.int64),
        np.asarray(reduction.ordinary_exclusion_membership_values, dtype=np.uint32),
        reduction.ordinary_label_exclusion_membership_ids_array,
    )
    return create_rerootable_schema_snapshot(
        topology_columns,
        classifier_snapshot,
        program_columns,
        reduction_columns,
        _weighted_schema_columns(program),
        _runtime_schema_columns(program),
        _kernel_schema_columns(base),
        lower_execution_columns(program),
    )


def create_native_planner_schema_snapshot(
    program: object,
) -> RerootableSchemaSnapshot:
    """Build once per immutable schema owner; restored owners bypass the build."""
    with program.lock:
        snapshot = program._native_planner_schema_snapshot
        if snapshot is None:
            snapshot = getattr(
                program.classifier_pack, "native_schema_snapshot", None
            )
            if snapshot is not None:
                if snapshot is not getattr(
                    program.reduction_base, "native_schema_snapshot", None
                ):
                    raise ValueError(
                        "native execution columns have different schema owners"
                    )
            else:
                snapshot = _build_native_planner_schema_snapshot(program)
            program._native_planner_schema_snapshot = snapshot
        return snapshot


def _membership_dma_slot_bytes(
    slot_bytes: int, snapshot_info: dict, *, token_capacity: int,
    application_capacity: int, cell_capacity: int, group_capacity: int,
    horizon_capacity: int,
) -> int:
    """Bound every native membership BLOCK permitted by the existing capacities.

    PackTransfer's shared-predicate path contains full schema rows, two token
    uint32 columns, optional 20-byte affine application ranges, terminal bytes,
    group predicate IDs, three expanded int32 application columns, two int32
    viability rows and H*G Boolean support bytes. Sampling/semantic columns are
    forbidden by the planner admission flag, not merely assumed absent.

    The ranged path bounds dense/deferred paths too: their 12*A application
    bytes move before terminal bytes and omit ranges. Round up exactly at the
    two byte-to-uint32 transitions; all other column widths align to four.
    Counts are upper bounds across *all* future blocks, never a first-block
    observation. Python integer arithmetic cannot overflow. The final minimum
    preserves the previous caller-selected/1-GiB native limit, including when
    the conservative bound exceeds the native address/descriptor range.
    """
    if type(slot_bytes) is not int or not 0 < slot_bytes <= 1024 * 1024 * 1024:
        raise ValueError("planner DMA slot_bytes must be in (0, 1 GiB]")
    if not snapshot_info.get("support_predicate_count", 0):
        return slot_bytes  # Older/generic classifier layout keeps its capacity.
    rows = snapshot_info["support_predicate_bytes"]
    counts = (rows, token_capacity, application_capacity, cell_capacity,
              group_capacity, horizon_capacity)
    if any(type(value) is not int or value < 0 for value in counts):
        raise ValueError("membership DMA capacities must be nonnegative integers")
    ranges = min(application_capacity // 3, 2 * group_capacity)
    cursor = ((rows + 3) // 4) * 4
    cursor += 8 * token_capacity + 20 * ranges + cell_capacity
    cursor = ((cursor + 3) // 4) * 4
    cursor += (4 * group_capacity + 12 * application_capacity
               + 8 * cell_capacity + horizon_capacity * group_capacity)
    return min(slot_bytes, max(1, cursor))


def _membership_runtime_allocation_seeds(
    environment_capacity: int, cell_capacity: int, application_capacity: int,
    *, row_count: int, edge_count: int, elastic_topology: bool,
) -> tuple[int, int, int]:
    """Small initial workspaces for the checked, growable membership owner.

    These are allocation seeds, never admission limits. The native planner
    grows registry/cell/application storage before publishing a ticket, and
    GrowTransfer grows its pinned/device slab before copying or model use.
    A fixed-capacity owner retains its original complete allocation bound.
    """
    if not elastic_topology:
        return environment_capacity, cell_capacity, application_capacity
    return (
        min(environment_capacity, 64),
        min(cell_capacity, max(row_count, 65536)),
        min(application_capacity, max(edge_count, 262144)),
    )


def create_native_planner_runtime(
    program: object,
    *,
    horizon_capacity: int = 32,
    ring_capacity: int = 2,
    slot_bytes: int = 1024 * 1024 * 1024,
    diagnostics: bool = False,
    extra_environment_capacity: int = 1024,
    component_timing: bool = False,
    membership_only: bool = False,
    elastic_topology: bool = True,
) -> NativePlannerRuntime:
    """Create device-local slots/DMA, sharing the immutable schema CPU owner.

    membership_only opts into schema-only MAP/Boolean tickets and a proven DMA
    allocation bound. Legacy callers retain their existing capacity and all
    sampling/semantic admission paths by default. With elastic_topology the
    environment/cell/application/DMA capacities are allocation seeds, not
    quotas. Slabs grow during checked native preflight before publication;
    integer representation and actual CPU/CUDA memory limits still apply.
    """
    if type(diagnostics) is not bool:
        raise TypeError("planner diagnostics must be bool")
    if type(extra_environment_capacity) is not int or extra_environment_capacity < 0:
        raise ValueError("extra_environment_capacity must be a nonnegative integer")
    if type(component_timing) is not bool:
        raise TypeError("component_timing must be bool")
    if type(membership_only) is not bool:
        raise TypeError("membership_only must be bool")
    if type(elastic_topology) is not bool:
        raise TypeError("elastic_topology must be bool")
    snapshot = create_native_planner_schema_snapshot(program)
    (
        row_count,
        edge_count,
        label_count,
        ordinary_label_count,
        special_token_count,
        ordinary_token_count,
    ) = snapshot.runtime_geometry()
    total_label_count = ordinary_label_count + special_token_count
    initial_environment_count = 1
    environment_capacity = max(
        initial_environment_count,
        min(
            initial_environment_count + horizon_capacity * max(1, edge_count),
            initial_environment_count + extra_environment_capacity,
        ),
    )
    # The transfer slab and CPU planner workspace have different scaling.
    # Dense classifier rows and application columns have independent sizes.
    # Increasing transport capacity must not multiply cell/hash workspaces.
    # All dynamic BLOCK contents remain owned by the current request.
    planner_initial_cell_bytes = 16 * 1024 * 1024
    # Applications are six int32 columns in the persistent worker.  The
    # dynamic second BLOCK of large schemas can exceed one million
    # applications while its cell geometry remains within the old bound.
    # Admit that dimension independently instead of doubling all cell/hash
    # workspaces as the old shared slot_bytes formula did.
    planner_initial_application_bytes = 1024 * 1024 * 1024
    cell_capacity = max(
        row_count,
        min(row_count * environment_capacity, planner_initial_cell_bytes // 16),
    )
    application_capacity = max(
        edge_count,
        min(
            edge_count * environment_capacity,
            planner_initial_application_bytes // 16,
        ),
    )
    if membership_only:
        # Elastic owners grow checked workspaces before publication. These
        # initial allocations are independent of the denoising horizon;
        # retaining worst-case H256 geometry allocates/frees large pinned
        # and device slabs for every request without changing admission.
        environment_capacity, cell_capacity, application_capacity = (
            _membership_runtime_allocation_seeds(
                environment_capacity, cell_capacity, application_capacity,
                row_count=row_count, edge_count=edge_count,
                elastic_topology=elastic_topology,
            )
        )
        slot_bytes = _membership_dma_slot_bytes(
            slot_bytes, snapshot.info, token_capacity=max(1, ordinary_token_count + special_token_count),
            application_capacity=application_capacity, cell_capacity=cell_capacity,
            group_capacity=max(1, edge_count), horizon_capacity=horizon_capacity,
        )
    planner = create_persistent_planner_service(
        snapshot,
        ring_capacity=ring_capacity,
        environment_capacity=environment_capacity,
        horizon_capacity=horizon_capacity,
        active_code_capacity=max(1, ordinary_label_count),
        edge_label_capacity=max(1, label_count),
        group_capacity=max(1, edge_count),
        total_label_capacity=max(1, total_label_count),
        token_capacity=max(1, ordinary_token_count + special_token_count),
        special_token_capacity=max(1, special_token_count),
        cell_capacity=cell_capacity,
        application_capacity=application_capacity,
        diagnostics=diagnostics,
        elastic_topology=elastic_topology,
    )
    dma = None
    try:
        planner._membership_only = membership_only
        dma = create_persistent_planner_dma_service(
            planner, slot_bytes=slot_bytes, component_timing=component_timing
        )
        return NativePlannerRuntime(program, snapshot, planner, dma)
    except BaseException as error:
        _close_native_services(planner, dma, cause=error)
        raise


def native_packed_rows_available() -> bool:
    """Return whether both exact native packed-row operations are loaded."""

    return _native_module is not None


def require_native_packed_rows() -> None:
    """Fail when a latency-sensitive runtime would use the NumPy fallback."""

    if not native_packed_rows_available():
        raise RuntimeError(
            "the native packed-row compiler is unavailable; run "
            "`python tools/build_native.py` from the package root"
        )


def _pack_projection_tables(tables):
    native = getattr(_native_module, "pack_projection_tables", None)
    if native is not None:
        offsets, effects = native(tables)
        return (
            [len(table) for table in tables],
            np.frombuffer(offsets, dtype=np.uint32),
            np.frombuffer(effects, dtype=np.uint32),
        )
    sentinel = 2**32 - 1
    lengths = [len(table) for table in tables]
    if any(not n for n in lengths) or sum(lengths) >= sentinel:
        raise ValueError("invalid effect table size")
    offsets = np.empty(len(tables) + 1, dtype=np.uint32)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    effects = np.fromiter(
        (sentinel if value is None else value for table in tables for value in table),
        dtype=np.uint32,
        count=sum(lengths),
    )
    return lengths, offsets, effects


def build_projected_signature_csr(artifacts, token_ids, tables, *, max_cells):
    """Borrow cold rows and emit final descriptor/membership columns once.

    None selects the bounded alternative only when native capacity is exceeded.
    Missing native support is a build error, not a second Python compiler.
    No sample state, CUDA object or retained cache is created.
    """
    native = getattr(_native_module, "build_projected_signature_csr", None)
    if native is None:
        raise RuntimeError(
            "native cold compiler requires build_projected_signature_csr; rebuild the native extension"
        )
    if not artifacts or len(artifacts) != len(tables):
        raise ValueError("one effect table is required per local artifact")
    defaults = np.asarray([a.default_signature_id for a in artifacts], dtype=np.uint32)
    packed = native(
        defaults,
        tuple(a.exception_entry_indices for a in artifacts),
        tuple(a.exception_signature_ids for a in artifacts),
        token_ids,
        len(token_ids),
        max_cells,
        tables,
    )
    if packed is None:
        return None
    descriptors, row_offsets, members, replay_count = packed
    return (
        np.frombuffer(descriptors, dtype=np.uint32).reshape(-1, len(artifacts)),
        memoryview(row_offsets).cast("I"),
        memoryview(members).cast("I"),
        replay_count,
    )


def project_signature_rows(matrix, defaults, tables):
    """Return stable descriptor rows (default first) and row selector IDs.

    UINT32_MAX denotes an explicit replay row, never a normal effect ID.
    The native transaction fuses column gather, replay detection and exact
    interning; only final unique rows are materialized as Python descriptors.
    """
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.dtype != np.uint32:
        raise TypeError("signature rows must be a uint32 matrix")
    columns = matrix.shape[1]
    if len(defaults) != columns or len(tables) != columns:
        raise ValueError("effect tables/defaults must match signature width")
    sentinel = 2**32 - 1
    # Tables/defaults are compiler-owned bounded integer IDs, not user tokens.
    lengths, offsets, effects = _pack_projection_tables(tables)
    default_ids = np.asarray(defaults, dtype=np.uint32)
    native = getattr(_native_module, "project_signature_rows", None)
    if native is not None and columns:
        selector_bytes, row_bytes = native(
            np.ascontiguousarray(matrix), default_ids, offsets, effects
        )
        return (
            np.frombuffer(row_bytes, dtype=np.uint32).reshape(-1, columns),
            np.frombuffer(selector_bytes, dtype=np.uint32),
        )

    def resolve(signatures, *, default=False):
        result = []
        for column, signature in enumerate(signatures):
            signature = int(signature)
            if default and signature == sentinel:
                result.append(sentinel)
                continue
            if signature >= lengths[column]:
                raise ValueError("unknown signature in projection")
            value = tables[column][signature]
            if default and (value is None or value == sentinel):
                raise ValueError("default effect requires replay")
            result.append(sentinel if value is None else value)
        return tuple(result)

    default = resolve(defaults, default=True)
    unique = [default]
    interned = {default: 0}
    selectors = []
    for signatures in matrix:
        row = resolve(signatures)
        if sentinel in row:
            selectors.append(sentinel)
            continue
        selector = interned.get(row)
        if selector is None:
            selector = len(unique)
            interned[row] = selector
            unique.append(row)
        selectors.append(selector)
    return np.array(unique, dtype=np.uint32), np.array(selectors, dtype=np.uint32)


def canonicalize_u32_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return lexicographic first-row indices and one group ID per row."""

    matrix = np.asarray(rows)
    if matrix.dtype != np.uint32 or matrix.ndim != 2:
        raise TypeError("rows must be a two-dimensional uint32 array")
    matrix = np.ascontiguousarray(matrix)
    row_count, column_count = matrix.shape
    if column_count <= 0:
        raise ValueError("rows must have at least one column")
    if _native_module is not None:
        first_bytes, inverse_bytes = _native_module.canonicalize_u32_rows(
            matrix,
            row_count,
            column_count,
        )
        first = np.frombuffer(first_bytes, dtype=np.uint32)
        inverse = np.frombuffer(inverse_bytes, dtype=np.uint32)
        if inverse.size != row_count:
            raise RuntimeError("native packed-row inverse length mismatch")
        return first, inverse

    row_width = matrix.dtype.itemsize * column_count
    keys = matrix.view(np.dtype((np.void, row_width))).reshape(-1)
    _unique, byte_first, byte_inverse = np.unique(
        keys,
        return_index=True,
        return_inverse=True,
    )
    unique_rows = matrix[byte_first]
    lexical_order = np.lexsort(
        tuple(unique_rows[:, column] for column in range(column_count - 1, -1, -1))
    )
    byte_to_lexical = np.empty_like(lexical_order)
    byte_to_lexical[lexical_order] = np.arange(
        lexical_order.size,
        dtype=lexical_order.dtype,
    )
    return (
        byte_first[lexical_order].astype(np.uint32, copy=False),
        byte_to_lexical[byte_inverse].astype(np.uint32, copy=False),
    )


def build_signature_csr(
    default_signature_ids: np.ndarray,
    exception_entry_indices: tuple[np.ndarray, ...],
    exception_signature_ids: tuple[np.ndarray, ...],
    token_ids_by_entry: np.ndarray,
    *,
    max_cells: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Build canonical signature rows and grouped token CSR natively.

    ``None`` means the optional native module is unavailable or the exact
    temporary row matrix would exceed ``max_cells``.  The caller then uses
    the allocation-bounded Python reference path.
    """

    if _native_module is None:
        return None
    defaults = np.ascontiguousarray(default_signature_ids, dtype=np.uint32)
    tokens = np.ascontiguousarray(token_ids_by_entry, dtype=np.uint32)
    entries = tuple(
        np.ascontiguousarray(values, dtype=np.uint32)
        for values in exception_entry_indices
    )
    signatures = tuple(
        np.ascontiguousarray(values, dtype=np.uint32)
        for values in exception_signature_ids
    )
    if defaults.ndim != 1 or tokens.ndim != 1:
        raise TypeError("defaults and token IDs must be one-dimensional")
    if len(entries) != defaults.size or len(signatures) != defaults.size:
        raise ValueError("one sparse exception stream is required per column")
    if any(values.ndim != 1 for values in (*entries, *signatures)):
        raise TypeError("sparse exception streams must be one-dimensional")
    if isinstance(max_cells, bool) or not isinstance(max_cells, int) or max_cells <= 0:
        raise ValueError("max_cells must be a positive integer")
    packed = _native_module.build_signature_csr(
        defaults,
        entries,
        signatures,
        tokens,
        tokens.size,
        max_cells,
    )
    if packed is None:
        return None
    vector_bytes, offset_bytes, token_bytes = packed
    vectors = np.frombuffer(vector_bytes, dtype=np.uint32)
    if vectors.size % defaults.size:
        raise RuntimeError("native signature row width mismatch")
    return (
        vectors.reshape(-1, defaults.size),
        np.frombuffer(offset_bytes, dtype=np.uint32),
        np.frombuffer(token_bytes, dtype=np.uint32),
    )


def build_classifier_block_plan(
    active_label_codes: np.ndarray,
    partition_defaults: np.ndarray,
    partition_override_offsets: np.ndarray,
    override_outcomes: np.ndarray,
    edge_label_ids: np.ndarray,
    group_label_lengths: np.ndarray,
    *,
    total_label_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Build one bounded exact-view classifier plan without the GIL.

    The returned arrays are BLOCK-owned.  ``None`` means the optional native
    primitive is absent or the bounded plan would exceed its workspace cap;
    callers retain the exact Python classifier in either case.
    """

    if _native_module is None:
        return None
    active = np.ascontiguousarray(active_label_codes, dtype=np.uint64)
    defaults = np.ascontiguousarray(partition_defaults, dtype=np.uint32)
    offsets = np.ascontiguousarray(partition_override_offsets, dtype=np.uint32)
    outcomes = np.ascontiguousarray(override_outcomes, dtype=np.uint32)
    labels = np.ascontiguousarray(edge_label_ids, dtype=np.int64)
    lengths = np.ascontiguousarray(group_label_lengths, dtype=np.int64)
    if any(
        value.ndim != 1
        for value in (active, defaults, offsets, outcomes, labels, lengths)
    ):
        raise TypeError("classifier block-plan inputs must be one-dimensional")
    if isinstance(total_label_count, bool) or total_label_count < 0:
        raise ValueError("total_label_count must be a nonnegative integer")
    output_bytes = (
        4 * defaults.size
        + 4 * outcomes.size
        + 8 * (total_label_count + 1)
        + 4 * labels.size
    )
    if output_bytes > _MAX_CLASSIFIER_BLOCK_PLAN_BYTES:
        return None
    packed = _native_module.build_classifier_block_plan(
        active,
        defaults,
        offsets,
        outcomes,
        labels,
        lengths,
        total_label_count,
    )
    result = (
        np.frombuffer(packed[0], dtype=np.int32),
        np.frombuffer(packed[1], dtype=np.int32),
        np.frombuffer(packed[2], dtype=np.int64),
        np.frombuffer(packed[3], dtype=np.int32),
    )
    for value in result:
        value.setflags(write=False)
    return result


def classify_packed_group_rows(
    token_ids: np.ndarray,
    ordinary_token_ids: np.ndarray,
    special_token_ids: np.ndarray,
    partition_defaults: np.ndarray,
    partition_override_offsets: np.ndarray,
    override_outcomes: np.ndarray,
    membership_offsets: np.ndarray,
    membership_tokens_u32be: bytes,
    default_labels: np.ndarray,
    override_labels: np.ndarray,
    group_offsets: np.ndarray,
    group_ids: np.ndarray,
    *,
    ordinary_label_count: int,
    group_count: int,
    membership_row_ids: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return bit-packed BLOCK group rows from one SCHEMA pack."""

    if _native_module is None:
        return None
    tokens = np.ascontiguousarray(token_ids, dtype=np.uint32)
    packed = _native_module.classify_packed_group_rows(
        tokens,
        np.ascontiguousarray(ordinary_token_ids, dtype=np.uint32),
        np.ascontiguousarray(special_token_ids, dtype=np.uint32),
        np.ascontiguousarray(partition_defaults, dtype=np.uint32),
        np.ascontiguousarray(partition_override_offsets, dtype=np.uint32),
        np.ascontiguousarray(override_outcomes, dtype=np.uint32),
        np.ascontiguousarray(membership_offsets, dtype=np.uint32),
        membership_tokens_u32be,
        np.ascontiguousarray(default_labels, dtype=np.int32),
        np.ascontiguousarray(override_labels, dtype=np.int32),
        np.ascontiguousarray(group_offsets, dtype=np.int64),
        np.ascontiguousarray(group_ids, dtype=np.int32),
        ordinary_label_count,
        group_count,
        None
        if membership_row_ids is None
        else np.ascontiguousarray(membership_row_ids, dtype=np.uint32),
    )
    row_bytes = (group_count + 7) // 8
    result = np.frombuffer(packed, dtype=np.uint8)
    if result.size != tokens.size * row_bytes:
        raise RuntimeError("native classifier group-row length mismatch")
    return result.reshape(tokens.size, row_bytes)


__all__ = [
    "PersistentPlannerService",
    "PersistentPlannerDmaService",
    "NativePlannerRuntime",
    "NativeTopologyResult",
    "PlannerTicket",
    "PlannerTicketStatus",
    "PlannerDmaStatus",
    "PlannerDmaTicket",
    "RerootableSchemaSnapshot",
    "build_classifier_block_plan",
    "build_signature_csr",
    "canonicalize_u32_rows",
    "classify_packed_group_rows",
    "create_persistent_planner_service",
    "create_persistent_planner_dma_service",
    "create_native_planner_runtime",
    "create_rerootable_schema_snapshot",
    "native_packed_rows_available",
    "notify_planner_dma_after_cuda_graph_replay",
    "disarm_planner_dma_replay",
    "require_native_packed_rows",
]
