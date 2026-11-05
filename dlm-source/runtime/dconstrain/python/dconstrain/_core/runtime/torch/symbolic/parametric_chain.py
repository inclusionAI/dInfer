"""Exact semiring solver over factored Kimi grammar coordinates.

This is the executable counterpart of the continuation-parametric compiler.
The persistent layout contains local cores, continuation programs and nested
choice environments.  Edge programs are applied in device batches; complete
parser skeletons are never reconstructed.  The current layout stores only
applicable source/target coordinate pairs, not the full Cartesian product.
"""

from __future__ import annotations

import itertools
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import Any

import numpy as np
import torch
from torch import Tensor

from ....errors import NoAcceptingPathError
from ....native.cooperative_beta import (
    GLOBAL_VITERBI_MAX_CELLS,
    NATIVE_LAYOUT_MAX_BYTES,
    persistent_viterbi_rank_elements,
)
from ....protocols.kimi.parametric import (
    ParametricKimiCompiler,
    ParametricKimiState,
)
from ....protocols.kimi.parametric_kernel import ParametricKimiKernel
from ..probability import (
    LogScoreValidationCertificate,
    ProbabilityValidationCertificate,
)
from ._cuda_graph_capture import _CudaGraphCaptureUnavailable, capture_cuda_graph
from .parametric import (
    BuildStepRunner,
    FactoredHostPlan,
    FactoredTorchLayout,
    build_compact_parametric_topology_host_index,
    build_factored_host_plan,
)
from .parametric_beta import (
    ParametricSamplingContext,
    prepare_work_probabilities,
    run_parametric_beta,
)
from .parametric_boolean import BooleanSupportCache
from .parametric_marginal import (
    device_queries_enabled as _device_queries_enabled,
    materialize_parametric_marginal_queries,
    materialize_parametric_marginals,
    prepare_parametric_marginal_queries,
)
from .parametric_program import (
    PackedParametricProgram,
    PackedParametricProgramBaseHostPlan,
    PackedParametricProgramHostPlan,
    materialize_packed_parametric_program,
    prepare_packed_parametric_program_host_plan,
    project_packed_parametric_program_host_plan,
)
from .parametric_reduction import (
    PackedEdgeLabelOffsets,
    ParametricLabelMaximaWorkspace,
    ParametricReductionBaseHostPlan,
    ParametricReductionHostPlan,
    ParametricReductionLayout,
    allocate_parametric_label_maxima_workspace,
    build_parametric_reduction_layout,
    prepare_parametric_reduction_host_plan,
    project_parametric_reduction_host_plan,
    reduction_plan_covers,
    reduce_parametric_label_maxima,
    reduce_parametric_label_sums,
    reduce_parametric_labels,
    share_parametric_reduction_host_plan,
    share_parametric_reduction_layout,
)
from .parametric_viterbi import (
    advance_prefix_rank_bound,
    rank_viterbi_prefixes,
    update_parametric_viterbi,
)
from .parametric_witness import backtrace_parametric_witness
from .reduction_assets import ReductionAssetCache
from .semantic_loss_lexicographic_viterbi import (
    semantic_loss_viterbi_witness,
)
from .semantic_marginal_viterbi import (
    SemanticChoiceLayout,
    build_semantic_choice_layout,
)

_ORDERED_PREFIX_RANK_MIN_CELLS = 2048
_ORDERED_PREFIX_RANK_FAST_PATH_ENABLED = True


def _ordered_prefix_rank_active_cells_applicable(
    executor: Any,
    work: Tensor,
    *,
    cell_count: int,
) -> bool:
    """Use active-cell ranking only for large ordered CUDA views."""

    program = executor.program
    return bool(
        _ORDERED_PREFIX_RANK_FAST_PATH_ENABLED
        and program is not None
        and work.device.type == "cuda"
        and program.maximum_choice_ops == 0
        and executor.layout.environment_count == 1
        and cell_count >= _ORDERED_PREFIX_RANK_MIN_CELLS
    )


@dataclass(frozen=True, slots=True)
class ParametricKernelChainResult:
    """Exact alpha/beta/Viterbi/marginals on factored coordinates."""

    alpha: Tensor
    beta: Tensor
    log_partition: Tensor
    viterbi_tokens: Tensor
    token_marginals: Tensor | None
    queried_token_ids: Tensor | None = field(default=None, repr=False, compare=False)
    marginal_query_invalid: Tensor | None = field(default=None, repr=False, compare=False)
    queried_token_marginals: Tensor | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    marginal_materialization_mode: str = "full"
    cuda_phase_events: tuple[tuple[str, Any, Any], ...] = field(
        default=(),
        repr=False,
        compare=False,
    )
    semantic_loss_requested_atom_count: int = 0
    semantic_loss_mapped_atom_count: int = 0
    semantic_loss_minimum: int = 0
    semantic_loss_fallback: bool = False
    semantic_loss_guided_viterbi_seconds: float = 0.0
    semantic_loss_viterbi_pass_count: int = 0
    semantic_row_argmax_certificate_hit: bool = False
    semantic_row_argmax_viterbi_skipped: bool = False
    semantic_incoming_csr_used: bool = False
    semantic_incoming_csr_resident_bytes: int = 0
    semantic_incoming_csr_fallback: str = "not_requested"
    cuda_graph_mode: str = "disabled"
    cuda_graph_workspace_bytes: int = 0
    cuda_graph_validation_status: Tensor | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    @property
    def log_z(self) -> Tensor:
        return self.log_partition


@dataclass(slots=True)
class _CudaGraphSlot:
    """One fully overwritten, exclusively leased CUDA Graph workspace."""

    signature: tuple[Any, ...]
    graph: Any
    static_work: Tensor
    static_result: ParametricKernelChainResult
    workspace_bytes: int
    executor: Any
    graph_stream: Any
    static_queries: Tensor | None = None


class _CudaGraphDeviceState:
    """Bound CUDA Graph residency to one mutable service workspace/device."""

    def __init__(self, device=None) -> None:
        self.lock = Lock()
        self.device = device
        self.slot: _CudaGraphSlot | None = None
        self.unsupported: set[tuple[Any, ...]] = set()
        self.candidate_signature: tuple[Any, ...] | None = None
        self.candidate_consecutive_uses = 0
        from dconstrain.graph_cache import RetainedGraphCache
        self.retained = RetainedGraphCache(1, 0, self._evict)

    @property
    def closed(self):
        return not self.lock.locked()

    def _evict(self, key, slot):
        slot.graph_stream.synchronize()
        if self.slot is slot:
            self.slot = None


_CUDA_GRAPH_STATES_LOCK = Lock()
_CUDA_GRAPH_STATES: dict[tuple[str, int | None], _CudaGraphDeviceState] = {}


class _CudaGraphExactFallback(RuntimeError):
    """Captured fast reduction encountered an input-specific exact fallback."""


@dataclass(frozen=True, slots=True)
class ParametricViterbiResult:
    """Max-plus witness produced without alpha, beta, or marginals."""

    viterbi_tokens: Tensor

    @property
    def log_z(self) -> None:
        return None


@dataclass(frozen=True, slots=True)
class ParametricSemanticViterbiResult:
    """Semantic-loss max-plus witness without alpha, beta, or marginals."""

    viterbi_tokens: Tensor
    semantic_loss_requested_atom_count: int = 0
    semantic_loss_mapped_atom_count: int = 0
    semantic_loss_minimum: int = 0
    semantic_loss_fallback: bool = False
    semantic_loss_guided_viterbi_seconds: float = 0.0
    semantic_loss_viterbi_pass_count: int = 0
    semantic_probability_fallback_materialized: bool = False
    semantic_row_argmax_certificate_hit: bool = False
    semantic_row_argmax_viterbi_skipped: bool = False
    semantic_incoming_csr_used: bool = False
    semantic_incoming_csr_resident_bytes: int = 0
    semantic_incoming_csr_fallback: str = "not_requested"

    @property
    def log_z(self) -> None:
        return None


@dataclass(frozen=True, slots=True)
class ParametricExecutorHostPlan:
    """All immutable CPU executor geometry, with no device-side work."""

    execution_plan: str
    coordinate: FactoredHostPlan
    reduction: ParametricReductionHostPlan
    semiring_runtime: str | None = None
    packed_program: PackedParametricProgramHostPlan | None = None


@dataclass(frozen=True, slots=True)
class ParametricExecutorDeviceBindings:
    """Request-owned views into one already-transferred device slab."""

    coordinate_packed_int64: Tensor
    coordinate_cell_indices: Tensor | None
    reduction_packed_int64: Tensor
    program_packed_uint8: Tensor | None
    terminal_bool: Tensor
    resident_bytes: int
    storage_id: int
    host_plan: ParametricExecutorHostPlan = field(repr=False, compare=False)
    owner: object = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ParametricExecutorDeviceTransferSegment:
    """One typed view inside a request-owned byte transfer."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    offset: int
    nbytes: int


@dataclass(frozen=True, slots=True)
class ParametricExecutorDeviceTransferPlan:
    """Final CPU byte layout for one exact request/block executor."""

    host_plan: ParametricExecutorHostPlan = field(repr=False)
    arrays: tuple[np.ndarray, ...] = field(repr=False)
    segments: tuple[ParametricExecutorDeviceTransferSegment, ...]
    nbytes: int

    def fill_pinned(self, storage: Tensor) -> None:
        if (
            storage.device.type != "cpu"
            or not storage.is_pinned()
            or storage.dtype != torch.uint8
            or storage.ndim != 1
            or storage.numel() < self.nbytes
        ):
            raise ValueError("executor transfer requires a large enough pinned slab")
        target = storage[: self.nbytes].numpy()
        for segment, array in zip(self.segments, self.arrays, strict=True):
            raw = np.ascontiguousarray(array).view(np.uint8).reshape(-1)
            if raw.size != segment.nbytes:
                raise RuntimeError("executor transfer segment changed size")
            np.copyto(
                target[segment.offset : segment.offset + segment.nbytes],
                raw,
            )

    def bindings(
        self,
        storage: Tensor,
        *,
        owner: object,
    ) -> ParametricExecutorDeviceBindings:
        if (
            storage.device.type != "cuda"
            or storage.dtype != torch.uint8
            or storage.ndim != 1
            or storage.numel() < self.nbytes
        ):
            raise ValueError("executor transfer requires a large enough device slab")
        tensors: dict[str, Tensor] = {}
        for segment in self.segments:
            values = storage[segment.offset : segment.offset + segment.nbytes]
            dtype = np.dtype(segment.dtype)
            if dtype == np.dtype(np.int64):
                values = values.view(torch.int64)
            elif dtype == np.dtype(np.bool_):
                values = values.view(torch.bool)
            elif dtype != np.dtype(np.uint8):
                raise TypeError(f"unsupported executor transfer dtype: {dtype}")
            tensors[segment.name] = values.view(segment.shape)
        return ParametricExecutorDeviceBindings(
            coordinate_packed_int64=tensors["coordinate"].reshape(-1),
            coordinate_cell_indices=(
                None
                if tensors["cell_indices"].numel() == 0
                else tensors["cell_indices"].reshape(-1)
            ),
            reduction_packed_int64=tensors["reduction"].reshape(-1),
            program_packed_uint8=(
                None
                if tensors["program"].numel() == 0
                else tensors["program"].reshape(-1)
            ),
            terminal_bool=tensors["terminal"].reshape(-1),
            resident_bytes=self.nbytes,
            storage_id=int(storage.untyped_storage()._cdata),
            host_plan=self.host_plan,
            owner=owner,
        )


def _complete_terminal_coordinates(kernel, compiler):
    """Native-adopted kernels never reopen the Python compiler/core table."""
    snapshot = kernel.native_schema_snapshot
    if snapshot is not None and snapshot.protocol_coordinates() is not None:
        return tuple(
            (core, continuation, 0)
            for core, continuation, bits in kernel.reachability.rows
            if bits & 1 and snapshot.core_flags(core) & (4 | 8)
        )
    padding = (compiler.padding.local_core_id, compiler.padding.continuation_id, 0)
    complete = []
    for core, continuation, bits in kernel.reachability.rows:
        if not bits & 1 or compiler.states.cores[core].schema_local_core_id is not None:
            continue
        coordinate = (core, continuation, 0)
        if coordinate == padding or compiler.is_complete(
            ParametricKimiState(core, continuation)
        ):
            complete.append(coordinate)
    return tuple(complete)


def _executor_terminal_host(
    kernel: ParametricKimiKernel,
    compiler: ParametricKimiCompiler,
    coordinate: FactoredHostPlan,
    *,
    terminal_coordinates: tuple[tuple[int, int, int], ...] | None,
    terminal_mode: str,
) -> np.ndarray:
    cell_count = int(coordinate.coordinates.shape[0])
    if terminal_mode == "reachable":
        terminal = np.ones(cell_count, dtype=np.bool_)
    elif terminal_mode == "productive":
        terminal = np.zeros(cell_count, dtype=np.bool_)
        offset = 0
        for (_core, _continuation, source_bits), accepted_bits in zip(
            kernel.reachability.rows,
            kernel.productive_environment_bits,
            strict=True,
        ):
            source_bits = int(source_bits)
            accepted_bits = int(accepted_bits)
            if accepted_bits & ~source_bits:
                raise RuntimeError("terminal bitset exceeds reachable environments")
            following = offset + source_bits.bit_count()
            if accepted_bits == source_bits:
                terminal[offset:following] = True
            elif accepted_bits:
                byte_count = (accepted_bits.bit_length() + 7) // 8
                accepted = np.flatnonzero(
                    np.unpackbits(
                        np.frombuffer(
                            accepted_bits.to_bytes(byte_count, byteorder="little"),
                            dtype=np.uint8,
                        ),
                        bitorder="little",
                    )
                )
                environments = coordinate.coordinates[offset:following, 2]
                positions = np.searchsorted(environments, accepted)
                terminal[offset + positions] = True
            offset = following
        if offset != cell_count:
            raise RuntimeError("terminal rows do not cover the packed layout")
    else:
        requested = terminal_coordinates
        if requested is None:
            requested = _complete_terminal_coordinates(kernel, compiler)
        cells = {
            tuple(map(int, row)): index
            for index, row in enumerate(coordinate.coordinates)
        }
        terminal = np.zeros(cell_count, dtype=np.bool_)
        for requested_coordinate in requested:
            cell = cells.get(requested_coordinate)
            if cell is not None:
                terminal[cell] = True
    if not terminal.any():
        if terminal_mode == "productive":
            raise NoAcceptingPathError("parametric solve has no productive terminal coordinate")
        raise NoAcceptingPathError(
            "parametric fixed horizon cannot reach a terminal coordinate"
        )
    terminal.setflags(write=False)
    return terminal


def prepare_parametric_executor_device_transfer(
    kernel: ParametricKimiKernel,
    compiler: ParametricKimiCompiler,
    host_plan: ParametricExecutorHostPlan,
    *,
    terminal_coordinates: tuple[tuple[int, int, int], ...] | None = None,
    terminal_mode: str = "complete",
) -> ParametricExecutorDeviceTransferPlan:
    """Pack every request-local device vector before touching CUDA."""

    if terminal_mode not in {"complete", "productive", "reachable"}:
        raise ValueError("invalid executor terminal mode")
    if terminal_coordinates is not None and terminal_mode != "complete":
        raise ValueError(
            "terminal coordinates and non-complete mode are mutually exclusive"
        )
    cell_indices = (
        np.empty(0, dtype=np.int64)
        if host_plan.coordinate.cell_order_identity
        else np.arange(host_plan.coordinate.coordinates.shape[0], dtype=np.int64)
    )
    program = (
        np.empty(0, dtype=np.uint8)
        if host_plan.packed_program is None
        else host_plan.packed_program.device_controls
    )
    arrays = (
        host_plan.coordinate.packed_device_int64,
        cell_indices,
        host_plan.reduction.packed_device_int64,
        program,
        _executor_terminal_host(
            kernel,
            compiler,
            host_plan.coordinate,
            terminal_coordinates=terminal_coordinates,
            terminal_mode=terminal_mode,
        ),
    )
    names = ("coordinate", "cell_indices", "reduction", "program", "terminal")
    segments: list[ParametricExecutorDeviceTransferSegment] = []
    cursor = 0
    for name, array in zip(names, arrays, strict=True):
        contiguous = np.ascontiguousarray(array)
        cursor += (-cursor) % max(1, min(8, contiguous.dtype.itemsize))
        nbytes = int(contiguous.nbytes)
        segments.append(
            ParametricExecutorDeviceTransferSegment(
                name=name,
                dtype=contiguous.dtype.str,
                shape=tuple(map(int, contiguous.shape)),
                offset=cursor,
                nbytes=nbytes,
            )
        )
        cursor += nbytes
    return ParametricExecutorDeviceTransferPlan(
        host_plan=host_plan,
        arrays=arrays,
        segments=tuple(segments),
        nbytes=cursor,
    )


def prepare_parametric_executor_host_plan(
    kernel: ParametricKimiKernel,
    compiler: ParametricKimiCompiler,
    *,
    reduction_asset_cache: ReductionAssetCache | None = None,
    execution_plan: str = "full",
    semiring_runtime: str | None = None,
    reduction_base: ParametricReductionBaseHostPlan | None = None,
    program_base: PackedParametricProgramBaseHostPlan | None = None,
    shared_host_plan: ParametricExecutorHostPlan | None = None,
    compute_content_identity: bool = False,
    _build_step: BuildStepRunner | None = None,
) -> ParametricExecutorHostPlan:
    """Prepare exact host geometry without initializing or touching CUDA."""

    if execution_plan not in {"boolean", "full", "semiring", "viterbi"}:
        raise ValueError(
            "execution_plan must be 'boolean', 'full', 'semiring', or 'viterbi'"
        )
    if semiring_runtime not in {None, "torch", "triton"}:
        raise ValueError("semiring_runtime must be resolved before host preparation")
    if shared_host_plan is not None:
        if (
            shared_host_plan.semiring_runtime is not None
            and semiring_runtime is not None
            and shared_host_plan.semiring_runtime != semiring_runtime
        ):
            raise ValueError("shared host preparation semiring runtime changed")
        if reduction_plan_covers(shared_host_plan.execution_plan, execution_plan):
            return replace(
                shared_host_plan,
                execution_plan=execution_plan,
                reduction=share_parametric_reduction_host_plan(
                    shared_host_plan.reduction, execution_plan=execution_plan
                ),
            )
    run_step = _build_step or _run_executor_build_step
    if kernel.native_schema_snapshot is not None and (
        reduction_base is None or program_base is None
    ):
        from ....native.schema_execution import native_execution_assets

        native_reduction, native_program, _classifier = native_execution_assets(
            kernel.native_schema_snapshot,
            kernel.tokenizer_fingerprint,
        )
        reduction_base = native_reduction if reduction_base is None else reduction_base
        program_base = native_program if program_base is None else program_base
    coordinate = (
        shared_host_plan.coordinate
        if shared_host_plan is not None
        else run_step(
            "coordinate_host_plan",
            lambda: build_factored_host_plan(
                kernel,
                compiler.choice_environments,
                run_step,
                compute_content_identity=compute_content_identity,
            ),
        )
    )
    topology = (
        run_step(
            "compact_topology_host_index",
            lambda: build_compact_parametric_topology_host_index(
                kernel,
                coordinate.cell_offsets,
            ),
        )
        if reduction_base is not None or program_base is not None
        else None
    )
    reduction = run_step(
        "reduction_host_plan",
        lambda: (
            prepare_parametric_reduction_host_plan(
                kernel,
                asset_cache=reduction_asset_cache,
                execution_plan=execution_plan,
            )
            if reduction_base is None
            else project_parametric_reduction_host_plan(
                kernel,
                reduction_base,
                execution_plan=execution_plan,
                topology=topology,
            )
        ),
    )
    packed_program = (
        shared_host_plan.packed_program
        if shared_host_plan is not None
        else (
            run_step(
                "edge_program_host_plan",
                lambda: (
                    prepare_packed_parametric_program_host_plan(
                        kernel,
                        coordinate.cell_offsets,
                        reduction.edge_label_offsets,
                        reduction.edge_label_ids_host,
                    )
                    if program_base is None
                    else project_packed_parametric_program_host_plan(
                        kernel,
                        coordinate.cell_offsets,
                        reduction.edge_label_ids_host,
                        program_base,
                        topology=topology,
                    )
                ),
            )
            if semiring_runtime == "triton"
            else None
        )
    )
    return ParametricExecutorHostPlan(
        execution_plan,
        coordinate,
        reduction,
        semiring_runtime,
        packed_program,
    )


def shares_parametric_kernel_geometry(
    left: ParametricKimiKernel,
    right: ParametricKimiKernel,
) -> bool:
    """Return whether two starts own the exact same immutable topology.

    Closed topologies may be rebound to another start coordinate, but device
    layouts and edge programs are indexed by the identity of these compiler
    products.  Content equality is deliberately insufficient: an independently
    compiled, equivalent-looking kernel may use a different local-ID owner.
    """

    return (
        left.entries is right.entries
        and left.partitions is right.partitions
        and left.ordinary_token_ids is right.ordinary_token_ids
        and left.tokenizer_fingerprint == right.tokenizer_fingerprint
        and left.reachability is right.reachability
        and left.productive_environment_bits is right.productive_environment_bits
        and left.semantic_choice_specs is right.semantic_choice_specs
        and left.semantic_choice_depths is right.semantic_choice_depths
    )


@dataclass(frozen=True, slots=True)
class _ApplicationBatch:
    """One solve-local packed realization of parametric edge programs."""

    source_cell: Tensor
    target_cell: Tensor
    application_group: Tensor
    application_lengths: Tensor
    group_label_ids: Tensor
    group_label_lengths: Tensor
    group_edge_keys: tuple[tuple[int, int], ...]


class _SemanticChoiceCache:
    __slots__ = (
        "layout",
        "lock",
        "native_branch_layout",
        "native_prefix_admission",
        "native_prefix_lock",
        "native_prefix_workspace",
    )

    def __init__(self) -> None:
        self.layout: SemanticChoiceLayout | None = None
        self.lock = Lock()
        self.native_branch_layout: tuple[Tensor, Tensor] | None = None
        self.native_prefix_workspace = None
        self.native_prefix_admission = None
        self.native_prefix_lock = Lock()


@dataclass(frozen=True, slots=True)
class _CooperativeBetaApplications:
    """Resolved int32 applications consumed by the optional native kernel."""

    source_cells: Tensor
    target_cells: Tensor
    application_groups: Tensor
    resident_bytes: int
    target_offsets: Tensor | None = None


class _CooperativeBetaCache:
    __slots__ = ("layout", "lock", "status")

    def __init__(self) -> None:
        self.layout: _CooperativeBetaApplications | None = None
        self.lock = Lock()
        self.status = "uninitialized"


class _PrefixRankReachabilityCache:
    """Lazy exact per-position cell supersets for compact rank sorting."""

    __slots__ = ("layouts", "lock")

    def __init__(self) -> None:
        # Rebound executors deliberately share this cache, but topology
        # reachability starts from the executor's dynamic start cell.  Length
        # alone therefore is not a valid identity: reusing a row set compiled
        # for another grammar branch can omit the current start and leave a
        # finite Viterbi score without a corresponding prefix rank/backpointer.
        self.layouts: dict[tuple[int, int], tuple[Tensor | None, ...]] = {}
        self.lock = Lock()


@dataclass(frozen=True, slots=True)
class _SemiringState:
    cell_count: int
    terminal: Tensor
    alpha: Tensor
    viterbi: Tensor
    back_token: Tensor
    back_cell: Tensor
    prefix_rank: Tensor
    native_prefix_rank: Tensor | None = None


@dataclass(frozen=True, slots=True)
class _ViterbiState:
    cell_count: int
    terminal: Tensor
    viterbi: Tensor
    back_token: Tensor
    back_cell: Tensor
    prefix_rank: Tensor
    native_prefix_rank: Tensor | None = None


def _viterbi_reduction_tensors(
    reduction: ParametricLabelMaximaWorkspace,
    group_maxima: Tensor,
    group_tokens: Tensor,
) -> tuple[tuple[str, Tensor], ...]:
    return (
        ("ordinary_values", reduction.packed.ordinary_values),
        ("top_values", reduction.packed.top_values),
        ("top_token_ids", reduction.packed.top_token_ids),
        ("membership_maxima", reduction.packed.membership_maxima),
        ("membership_argmax", reduction.packed.membership_argmax),
        ("membership_source_maxima", reduction.packed.membership_source_maxima),
        ("membership_source_argmax", reduction.packed.membership_source_argmax),
        ("source_maxima", reduction.packed.source_maxima),
        ("source_argmax", reduction.packed.source_argmax),
        ("ordinary_label_maxima", reduction.ordinary_maxima),
        ("ordinary_label_tokens", reduction.ordinary_tokens),
        ("special_values", reduction.special_values),
        ("label_maxima", reduction.maxima),
        ("label_tokens", reduction.tokens),
        ("unresolved", reduction.packed.unresolved),
        ("group_maxima", group_maxima),
        ("group_tokens", group_tokens),
    )


@dataclass(frozen=True, slots=True)
class NonstructuralViterbiDeviceWorkspace:
    """Request/BLOCK-owned reusable storage for ordinary CUDA MAP rounds."""

    executor: ParametricKernelExecutor
    length: int
    vocabulary_size: int
    terminal: Tensor
    viterbi: Tensor
    back_token: Tensor
    back_cell: Tensor
    prefix_rank: Tensor
    reserved_token_ids: Tensor | None
    invalid_rows: Tensor
    label_reduction: ParametricLabelMaximaWorkspace
    group_maxima: Tensor
    group_tokens: Tensor
    _owned_ranges: tuple[tuple[int, int, str], ...]


def _validate_nonstructural_viterbi_device_workspace(
    executor: ParametricKernelExecutor,
    scores: Tensor,
    status: Tensor,
    tokens: Tensor,
    workspace: NonstructuralViterbiDeviceWorkspace,
    *,
    additional_tensors: tuple[tuple[str, Tensor], ...] = (),
) -> None:
    """Check caller buffers against the immutable request-owned workspace."""
    if (
        workspace.executor is not executor
        or tuple(scores.shape) != (workspace.length, workspace.vocabulary_size)
        or scores.device != executor.device
        or not scores.is_contiguous()
        or status.dtype != torch.int32 or status.shape != ()
        or tokens.dtype != torch.long or tokens.shape != (workspace.length,)
        or any(t.device != scores.device or not t.is_contiguous() for t in (status, tokens))
    ):
        raise RuntimeError("nonstructural Viterbi workspace is stale or has incompatible inputs")
    # Allocations are private and held by the frozen workspace. Their ranges
    # are captured once; only externally supplied tensors vary between rounds.
    ranges = list(workspace._owned_ranges)
    ranges.extend(
        (tensor.data_ptr(), tensor.data_ptr() + tensor.nbytes, name)
        for name, tensor in (("scores", scores), ("status", status), ("tokens", tokens), *additional_tensors)
    )
    ranges.sort()
    for previous, current in itertools.pairwise(ranges):
        if previous[1] > current[0]:
            raise RuntimeError(
                "nonstructural Viterbi workspace aliases "
                f"{previous[2]} and {current[2]}"
            )


@dataclass(frozen=True, slots=True)
class _AlphaState:
    cell_count: int
    terminal: Tensor
    alpha: Tensor


def _run_executor_build_step(
    _name: str,
    operation: Callable[[], Any],
) -> Any:
    """Execute a pure construction step without retaining observer state."""

    return operation()


def resolve_parametric_semiring_runtime(
    device: torch.device | str,
    requested: str,
) -> str:
    """Return the canonical runtime used for execution and cache identity."""

    if requested not in {"auto", "torch", "triton"}:
        raise ValueError("semiring_runtime must be 'auto', 'torch', or 'triton'")
    selected_device = torch.device(device)
    runtime = (
        "triton"
        if requested == "auto" and selected_device.type == "cuda"
        else "torch"
        if requested == "auto"
        else requested
    )
    if runtime == "triton" and selected_device.type != "cuda":
        raise ValueError("the Triton semiring runtime requires CUDA")
    return runtime


def _cooperative_beta_application_max_bytes() -> int:
    raw = os.environ.get(
        "FA_DECODE_COOPERATIVE_BETA_MAX_MIB",
        str(NATIVE_LAYOUT_MAX_BYTES // (1024 * 1024)),
    )
    try:
        mib = int(raw)
    except ValueError as exc:
        raise ValueError(
            "FA_DECODE_COOPERATIVE_BETA_MAX_MIB must be an integer"
        ) from exc
    if mib <= 0:
        raise ValueError("FA_DECODE_COOPERATIVE_BETA_MAX_MIB must be positive")
    return mib * 1024 * 1024


def _semantic_prefix_rank_active_cells_enabled() -> bool:
    raw = (
        os.environ.get("FA_DECODE_SEMANTIC_PREFIX_RANK_ACTIVE_CELLS", "1")
        .strip()
        .lower()
    )
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError("FA_DECODE_SEMANTIC_PREFIX_RANK_ACTIVE_CELLS must be a boolean")


def _semantic_prefix_rank_active_cells_max_bytes() -> int:
    raw = os.environ.get("FA_DECODE_SEMANTIC_PREFIX_RANK_ACTIVE_CELLS_MAX_MIB", "1")
    try:
        mib = int(raw)
    except ValueError as exc:
        raise ValueError(
            "FA_DECODE_SEMANTIC_PREFIX_RANK_ACTIVE_CELLS_MAX_MIB must be an integer"
        ) from exc
    if mib <= 0:
        raise ValueError(
            "FA_DECODE_SEMANTIC_PREFIX_RANK_ACTIVE_CELLS_MAX_MIB must be positive"
        )
    return mib * 1024 * 1024


def _cell_index(
    layout: FactoredTorchLayout,
    coordinate: tuple[int, int, int],
) -> int:
    core_id, continuation_id, environment_id = coordinate
    cell = layout._host_target_cells(core_id).get((continuation_id, environment_id))
    if cell is None:
        raise ValueError(f"coordinate is outside the kernel: {coordinate!r}")
    return cell


def _terminal_mask(
    layout: FactoredTorchLayout,
    coordinates: tuple[tuple[int, int, int], ...],
) -> Tensor:
    terminal = np.zeros(layout.cell_coordinates.shape[0], dtype=np.bool_)
    for coordinate in coordinates:
        try:
            cell = _cell_index(layout, coordinate)
        except ValueError:
            # A requested terminal may be valid in the grammar but absent
            # from this fixed-horizon reachable layout.  That is an ordinary
            # no-path result, not a malformed kernel or a serving failure.
            continue
        terminal[cell] = True
    if not terminal.any():
        raise NoAcceptingPathError(
            "parametric fixed horizon cannot reach a terminal coordinate"
        )
    return torch.from_numpy(terminal).to(layout.device)


def _terminal_mask_from_row_bits(
    layout: FactoredTorchLayout,
    kernel: ParametricKimiKernel,
    row_bits: tuple[int, ...],
) -> Tensor:
    """Expand row-compressed terminal bits without Python per-cell lookup."""

    if len(row_bits) != len(kernel.reachability.rows):
        raise ValueError("terminal row bitsets differ from reachability")
    reachable_rows = getattr(
        kernel.reachability.rows,
        "environment_bits",
        None,
    )
    if (
        reachable_rows is not None
        and hasattr(reachable_rows, "payload")
        and hasattr(row_bits, "payload")
        and int(reachable_rows.row_count) == int(row_bits.row_count)
        and int(reachable_rows.word_stride) == int(row_bits.word_stride)
        and int(reachable_rows.word_stride) == 1
    ):
        row_count = int(reachable_rows.row_count)
        row_bytes = int(reachable_rows.word_stride) * 8
        reachable = np.unpackbits(
            np.frombuffer(reachable_rows.payload, dtype=np.uint8).reshape(
                row_count,
                row_bytes,
            ),
            axis=1,
            bitorder="little",
        ).astype(np.bool_, copy=False)
        productive = np.unpackbits(
            np.frombuffer(row_bits.payload, dtype=np.uint8).reshape(
                row_count,
                row_bytes,
            ),
            axis=1,
            bitorder="little",
        ).astype(np.bool_, copy=False)
        if bool(np.any(productive & ~reachable)):
            raise RuntimeError("terminal bitset exceeds reachable environments")
        terminal = np.ascontiguousarray(productive[reachable])
        if terminal.size != layout.host_cell_coordinates.shape[0]:
            raise RuntimeError("terminal rows do not cover the packed layout")
        if not terminal.any():
            raise NoAcceptingPathError("parametric solve has no productive terminal coordinate")
        return torch.from_numpy(terminal).to(layout.device)
    terminal = np.zeros(layout.host_cell_coordinates.shape[0], dtype=np.bool_)
    offset = 0
    for (
        _core_id,
        _continuation_id,
        source_bits,
    ), accepted_bits in zip(kernel.reachability.rows, row_bits, strict=True):
        if accepted_bits & ~source_bits:
            raise RuntimeError("terminal bitset exceeds reachable environments")
        count = source_bits.bit_count()
        following = offset + count
        if accepted_bits == source_bits:
            terminal[offset:following] = True
        elif accepted_bits:
            byte_count = (accepted_bits.bit_length() + 7) // 8
            accepted = np.flatnonzero(
                np.unpackbits(
                    np.frombuffer(
                        accepted_bits.to_bytes(byte_count, byteorder="little"),
                        dtype=np.uint8,
                    ),
                    bitorder="little",
                )
            )
            environments = layout.host_cell_coordinates[offset:following, 2]
            positions = np.searchsorted(environments, accepted)
            terminal[offset + positions] = True
        offset = following
    if offset != terminal.size:
        raise RuntimeError("terminal rows do not cover the packed layout")
    if not terminal.any():
        raise NoAcceptingPathError("parametric solve has no productive terminal coordinate")
    return torch.from_numpy(terminal).to(layout.device)


def _build_executor_terminal(
    kernel: ParametricKimiKernel,
    compiler: ParametricKimiCompiler,
    layout: FactoredTorchLayout,
    *,
    terminal_coordinates: tuple[tuple[int, int, int], ...] | None,
    terminal_mode: str,
) -> Tensor:
    if terminal_mode == "reachable":
        return torch.ones(
            layout.cell_coordinates.shape[0],
            dtype=torch.bool,
            device=layout.device,
        )
    if terminal_mode == "productive":
        return _terminal_mask_from_row_bits(
            layout,
            kernel,
            kernel.productive_environment_bits,
        )
    if terminal_coordinates is not None:
        return _terminal_mask(layout, terminal_coordinates)

    return _terminal_mask(layout, _complete_terminal_coordinates(kernel, compiler))


def _application_batch(
    kernel: ParametricKimiKernel,
    layout: FactoredTorchLayout,
    reduction: ParametricReductionLayout,
) -> _ApplicationBatch:
    sources = []
    targets = []
    labels = []
    application_lengths = []
    edge_keys = []
    for core_id in range(len(kernel.entries)):
        if (
            layout.source_cell_offsets[core_id]
            == layout.source_cell_offsets[core_id + 1]
        ):
            continue
        entry = kernel.entries[core_id]
        label_offsets = reduction.edge_label_offsets[core_id]
        for edge_index, edge in enumerate(entry.edges):
            application = layout.apply_edge(core_id, edge)
            if application.source_cell.numel():
                sources.append(application.source_cell)
                targets.append(application.target_cell)
                labels.append(
                    reduction.edge_label_ids[
                        label_offsets[edge_index] : label_offsets[edge_index + 1]
                    ]
                )
                application_lengths.append(application.source_cell.numel())
                edge_keys.append((core_id, edge_index))
    if not sources:
        raise ValueError("parametric kernel contains no applicable edge")
    application_length_tensor = torch.tensor(
        application_lengths, dtype=torch.long, device=layout.device
    )
    label_lengths = torch.tensor(
        tuple(label.numel() for label in labels),
        dtype=torch.long,
        device=layout.device,
    )
    return _ApplicationBatch(
        source_cell=torch.cat(sources),
        target_cell=torch.cat(targets),
        application_group=torch.repeat_interleave(
            torch.arange(len(sources), dtype=torch.long, device=layout.device),
            application_length_tensor,
        ),
        application_lengths=application_length_tensor,
        group_label_ids=torch.cat(labels),
        group_label_lengths=label_lengths,
        group_edge_keys=tuple(edge_keys),
    )


def _group_label_values(
    label_sums: Tensor,
    label_maxima: Tensor,
    label_tokens: Tensor,
    batch: _ApplicationBatch | PackedParametricProgram,
) -> tuple[Tensor, Tensor, Tensor]:
    if label_sums.ndim not in {1, 2}:
        raise ValueError("label values must have shape [labels] or [length, labels]")
    if label_maxima.shape != label_sums.shape or label_tokens.shape != label_sums.shape:
        raise ValueError("label sums, maxima, and tokens must share shape")
    if (
        isinstance(batch, PackedParametricProgram)
        and label_sums.ndim == 2
        and label_sums.device.type == "cuda"
        and 0 < batch.maximum_group_labels <= 65536
    ):
        from ...triton import parametric_forward

        return parametric_forward.group_label_values(
            batch,
            label_sums,
            label_maxima,
            label_tokens,
        )
    label_axis = label_sums.ndim - 1
    sums = label_sums.index_select(label_axis, batch.group_label_ids)
    maxima = label_maxima.index_select(label_axis, batch.group_label_ids)
    tokens = label_tokens.index_select(label_axis, batch.group_label_ids)
    lengths = batch.group_label_lengths
    if label_sums.ndim == 2:
        lengths = lengths.unsqueeze(0).expand(label_sums.shape[0], -1)
    group_sums = torch.segment_reduce(
        sums,
        "sum",
        lengths=lengths,
        axis=label_axis,
    )
    group_maxima = torch.segment_reduce(
        maxima,
        "max",
        lengths=lengths,
        axis=label_axis,
    )
    expanded_maxima = torch.repeat_interleave(
        group_maxima,
        batch.group_label_lengths,
        dim=label_axis,
        output_size=batch.group_label_ids.numel(),
    )
    candidates = torch.where(
        maxima == expanded_maxima,
        tokens,
        torch.iinfo(torch.long).max,
    )
    segment_ids = torch.repeat_interleave(
        torch.arange(
            int(batch.group_label_lengths.numel()),
            dtype=torch.long,
            device=tokens.device,
        ),
        batch.group_label_lengths,
        output_size=int(batch.group_label_ids.numel()),
    )
    group_tokens = torch.full(
        group_maxima.shape,
        torch.iinfo(torch.long).max,
        dtype=torch.long,
        device=tokens.device,
    )
    group_tokens.scatter_reduce_(
        label_axis,
        (
            segment_ids
            if tokens.ndim == 1
            else segment_ids.unsqueeze(0).expand(int(tokens.shape[0]), -1)
        ),
        candidates,
        reduce="amin",
        include_self=True,
    )
    return group_sums, group_maxima, group_tokens


def _group_label_maxima(
    label_maxima: Tensor,
    label_tokens: Tensor,
    batch: _ApplicationBatch | PackedParametricProgram,
    *,
    output_maxima: Tensor | None = None,
    output_tokens: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    if label_maxima.ndim not in {1, 2}:
        raise ValueError("label maxima must have shape [labels] or [length, labels]")
    if label_tokens.shape != label_maxima.shape:
        raise ValueError("label maxima and tokens must share shape")
    if (
        isinstance(batch, PackedParametricProgram)
        and label_maxima.ndim == 2
        and label_maxima.device.type == "cuda"
        and 0 < batch.maximum_group_labels <= 65536
    ):
        from ...triton import parametric_forward

        return parametric_forward.group_label_maxima(
            batch,
            label_maxima,
            label_tokens,
            output_maxima=output_maxima,
            output_tokens=output_tokens,
        )
    label_axis = label_maxima.ndim - 1
    maxima = label_maxima.index_select(label_axis, batch.group_label_ids)
    tokens = label_tokens.index_select(label_axis, batch.group_label_ids)
    lengths = batch.group_label_lengths
    if label_maxima.ndim == 2:
        lengths = lengths.unsqueeze(0).expand(label_maxima.shape[0], -1)
    group_maxima = torch.segment_reduce(maxima, "max", lengths=lengths, axis=label_axis)
    expanded = torch.repeat_interleave(
        group_maxima,
        batch.group_label_lengths,
        dim=label_axis,
        output_size=batch.group_label_ids.numel(),
    )
    candidates = torch.where(
        maxima == expanded,
        tokens,
        torch.iinfo(torch.long).max,
    )
    segment_ids = torch.repeat_interleave(
        torch.arange(
            int(batch.group_label_lengths.numel()),
            dtype=torch.long,
            device=tokens.device,
        ),
        batch.group_label_lengths,
        output_size=int(batch.group_label_ids.numel()),
    )
    group_tokens = torch.full(
        group_maxima.shape,
        torch.iinfo(torch.long).max,
        dtype=torch.long,
        device=tokens.device,
    )
    group_tokens.scatter_reduce_(
        label_axis,
        (
            segment_ids
            if tokens.ndim == 1
            else segment_ids.unsqueeze(0).expand(int(tokens.shape[0]), -1)
        ),
        candidates,
        reduce="amin",
        include_self=True,
    )
    return group_maxima, group_tokens


def _group_label_sums(
    label_sums: Tensor,
    batch: _ApplicationBatch | PackedParametricProgram,
) -> Tensor:
    if label_sums.ndim not in {1, 2}:
        raise ValueError("label sums must have shape [labels] or [length, labels]")
    if (
        isinstance(batch, PackedParametricProgram)
        and label_sums.ndim == 2
        and label_sums.device.type == "cuda"
        and 0 < batch.maximum_group_labels <= 65536
    ):
        from ...triton import parametric_forward

        return parametric_forward.group_label_sums(batch, label_sums)
    label_axis = label_sums.ndim - 1
    selected = label_sums.index_select(label_axis, batch.group_label_ids)
    lengths = batch.group_label_lengths
    if label_sums.ndim == 2:
        lengths = lengths.unsqueeze(0).expand(label_sums.shape[0], -1)
    return torch.segment_reduce(selected, "sum", lengths=lengths, axis=label_axis)


def _initialize_semiring_state(
    executor: ParametricKernelExecutor,
    work: Tensor,
) -> _SemiringState:
    length = int(work.shape[0])
    cell_count = int(executor.layout.cell_coordinates.shape[0])
    alpha = torch.empty(
        (length + 1, cell_count),
        dtype=torch.float64,
        device=work.device,
    )
    viterbi = torch.empty_like(alpha)
    back_token = torch.empty(
        (length + 1, cell_count),
        dtype=torch.long,
        device=work.device,
    )
    back_cell = torch.empty_like(back_token)
    start = executor.start_cell
    sentinel = torch.iinfo(torch.long).max
    native_prefix_rank = torch.empty(
        (persistent_viterbi_rank_elements(cell_count, work.device),),
        dtype=torch.long,
        device=work.device,
    )
    prefix_rank = (
        native_prefix_rank
        if native_prefix_rank.numel() == cell_count
        else native_prefix_rank[:cell_count]
    )
    if work.device.type == "cuda":
        from ...triton import parametric_forward

        parametric_forward.initialize_semiring_state(
            alpha,
            viterbi,
            back_token,
            back_cell,
            prefix_rank,
            start=start,
        )
    else:
        alpha.zero_()
        viterbi.fill_(float("-inf"))
        back_token.fill_(-1)
        back_cell.fill_(-1)
        prefix_rank.fill_(sentinel)
        alpha[0, start] = 1.0
        viterbi[0, start] = 0.0
        prefix_rank[start] = 0
    return _SemiringState(
        cell_count=cell_count,
        terminal=executor.terminal,
        alpha=alpha,
        viterbi=viterbi,
        back_token=back_token,
        back_cell=back_cell,
        prefix_rank=prefix_rank,
        native_prefix_rank=native_prefix_rank,
    )


def _initialize_viterbi_state(
    executor: ParametricKernelExecutor,
    work: Tensor,
    workspace: NonstructuralViterbiDeviceWorkspace | None = None,
    *,
    initialize: bool = True,
) -> _ViterbiState:
    length = int(work.shape[0])
    cell_count = int(executor.layout.cell_coordinates.shape[0])
    if workspace is None:
        viterbi = torch.empty(
            (length + 1, cell_count), dtype=torch.float64, device=work.device
        )
        back_token = torch.empty_like(viterbi, dtype=torch.long)
        back_cell = torch.empty_like(back_token)
        native_prefix_rank = torch.empty(
            (persistent_viterbi_rank_elements(cell_count, work.device),),
            dtype=torch.long,
            device=work.device,
        )
        terminal = executor.terminal
    else:
        viterbi = workspace.viterbi
        back_token = workspace.back_token
        back_cell = workspace.back_cell
        native_prefix_rank = workspace.prefix_rank
        terminal = workspace.terminal
    # Legacy loops see exactly C ranks; native DP additionally owns the sort
    # scratch in the SAME allocation. Never count scratch as semantic states.
    prefix_rank = (
        native_prefix_rank
        if native_prefix_rank.numel() == cell_count
        else native_prefix_rank[:cell_count]
    )
    start = executor.start_cell
    sentinel = torch.iinfo(torch.long).max
    if not initialize and work.device.type != "cuda":
        raise ValueError("deferred Viterbi initialization requires CUDA")
    if not initialize:
        pass
    elif work.device.type == "cuda":
        from ...triton import parametric_forward

        parametric_forward.initialize_viterbi_state(
            viterbi,
            back_token,
            back_cell,
            prefix_rank,
            start=start,
        )
    else:
        viterbi.fill_(float("-inf"))
        back_token.fill_(-1)
        back_cell.fill_(-1)
        prefix_rank.fill_(sentinel)
        viterbi[0, start] = 0.0
        prefix_rank[start] = 0
    return _ViterbiState(
        cell_count=cell_count,
        terminal=terminal,
        viterbi=viterbi,
        back_token=back_token,
        back_cell=back_cell,
        prefix_rank=prefix_rank,
        native_prefix_rank=native_prefix_rank,
    )


def _initialize_alpha_state(
    executor: ParametricKernelExecutor,
    work: Tensor,
) -> _AlphaState:
    """Allocate exactly the forward probability state and no max-plus assets."""

    length = int(work.shape[0])
    cell_count = int(executor.layout.cell_coordinates.shape[0])
    alpha = torch.zeros(
        (length + 1, cell_count),
        dtype=torch.float64,
        device=work.device,
    )
    start = executor.start_cell
    alpha[0, start] = 1.0
    return _AlphaState(
        cell_count=cell_count,
        terminal=executor.terminal,
        alpha=alpha,
    )


def _finish_semiring(
    executor: ParametricKernelExecutor,
    work: Tensor,
    *,
    cell_count: int,
    terminal: Tensor,
    alpha: Tensor,
    witness: Tensor,
    label_sums: Tensor,
    validation: ProbabilityValidationCertificate,
    group_sums: Tensor | None = None,
    materialize_marginals: bool = True,
    marginal_query_tokens: Tensor | None = None,
    defer_cuda_validation: bool = False,
) -> ParametricKernelChainResult:
    if not materialize_marginals and marginal_query_tokens is not None:
        raise ValueError("marginal queries require marginal materialization")
    queried_token_ids = None
    query_plan = None
    if marginal_query_tokens is not None:
        if (
            marginal_query_tokens.ndim != 2
            or marginal_query_tokens.shape[0] != work.shape[0]
        ):
            raise ValueError(
                "additional marginal query tokens must have shape [length, queries]"
            )
        queried_token_ids = torch.cat(
            (witness.to(dtype=torch.long)[:, None], marginal_query_tokens),
            dim=1,
        )
        query_plan = prepare_parametric_marginal_queries(
            executor,
            work,
            queried_token_ids,
        )
    fused_group_factors = None
    if materialize_marginals and executor.program is not None:
        fused_group_factors = torch.zeros(
            (work.shape[0], executor.program.edge_count),
            dtype=torch.float64,
            device=work.device,
        )
    beta = run_parametric_beta(
        executor,
        work,
        label_sums,
        cell_count,
        group_sums=group_sums,
        marginal_alpha=(alpha if fused_group_factors is not None else None),
        marginal_group_factors=fused_group_factors,
    )
    # Keep terminal reduction fixed-shape so the exact chain is CUDA-Graph
    # capturable; boolean advanced indexing first materializes a dynamic
    # ``nonzero`` result and is forbidden during capture.
    partition = torch.where(
        terminal,
        alpha[-1],
        torch.zeros_like(alpha[-1]),
    ).sum()
    queried_token_marginals = None
    if not materialize_marginals:
        token_marginals = None
        marginal_materialization_mode = "none"
    elif marginal_query_tokens is None:
        token_marginals = materialize_parametric_marginals(
            executor,
            work,
            alpha,
            beta,
            label_sums,
            partition,
            precomputed_group_factors=fused_group_factors,
        )
        marginal_materialization_mode = "full"
    else:
        if query_plan is None:
            raise RuntimeError("marginal query plan was not prepared")
        queried_token_marginals = materialize_parametric_marginal_queries(
            executor,
            work,
            alpha,
            beta,
            label_sums,
            partition,
            query_plan,
            precomputed_group_factors=fused_group_factors,
        )
        token_marginals = None
        marginal_materialization_mode = (
            "queried_labels"
        )
    # The witness is reconstructed before beta so its Viterbi/backpointer
    # buffers can be released on large structural products.  Validate the
    # deferred probability certificate and partition here, after all queued
    # probability-semiring work has been issued.
    if work.device.type != "cuda" or not defer_cuda_validation:
        valid = validation.validity & (partition > 0) & torch.isfinite(partition)
        if query_plan is not None and query_plan.invalid is not None:
            valid = valid & (query_plan.invalid == 0)
        if not bool(valid.item()):
            if query_plan is not None and query_plan.invalid is not None and int(query_plan.invalid.item()):
                raise ValueError("marginal query token lies outside the vocabulary")
            validation.assert_valid()
            if float(partition.item()) == 0:
                raise NoAcceptingPathError("parametric kernel has zero probability mass")
            raise ValueError("parametric kernel produced an invalid probability partition")
    result = ParametricKernelChainResult(
        alpha=alpha,
        beta=beta,
        log_partition=torch.log(partition),
        viterbi_tokens=witness,
        token_marginals=token_marginals,
        queried_token_ids=queried_token_ids,
        queried_token_marginals=queried_token_marginals,
        marginal_materialization_mode=marginal_materialization_mode,
    )
    if query_plan is not None and query_plan.invalid is not None:
        result = replace(result, marginal_query_invalid=query_plan.invalid)
    return result


def _try_cooperative_parametric_alpha(
    executor: ParametricKernelExecutor,
    work: Tensor,
    position_group_sums: Tensor,
    alpha: Tensor,
    *,
    viterbi: Tensor | None = None,
    position_group_maxima: Tensor | None = None,
) -> bool:
    """Run the bounded cooperative forward kernel when its exact domain matches.

    Supplying both max-plus tensors also advances Viterbi scores.  Tie and
    backpointer reconstruction intentionally remain in the existing exact
    kernels; callers may then skip only the redundant score traversal.
    """

    from ....native.cooperative_beta import (
        cooperative_beta_available,
        cooperative_beta_enabled,
        run_cooperative_alpha,
        run_cooperative_alpha_viterbi,
    )

    if (viterbi is None) != (position_group_maxima is None):
        raise ValueError("cooperative Viterbi requires both scores and group maxima")

    if not cooperative_beta_enabled():
        return False
    program = executor.program
    if program is None or work.device.type != "cuda":
        return False
    forward_tensors = (work, position_group_sums, alpha)
    if viterbi is not None:
        assert position_group_maxima is not None
        forward_tensors += (viterbi, position_group_maxima)
    if not all(value.is_contiguous() for value in forward_tensors):
        return False
    if not cooperative_beta_available():
        return False
    applications, status = executor.cooperative_beta_applications()
    if applications is None:
        if status == "building":
            raise RuntimeError(
                "cooperative semiring application cache remained building"
            )
        return False
    common = {
        "alpha": alpha,
        "group_sums": position_group_sums,
        "application_sources": applications.source_cells,
        "application_targets": applications.target_cells,
        "application_groups": applications.application_groups,
        "probabilities": work,
        "structural_token": None,
        "structural_allowed": None,
    }
    if viterbi is None:
        run_cooperative_alpha(**common)
    else:
        assert position_group_maxima is not None
        run_cooperative_alpha_viterbi(
            **common,
            viterbi=viterbi,
            group_maxima=position_group_maxima,
        )
    return True


def _run_alpha_only(
    executor: ParametricKernelExecutor,
    work: Tensor,
    position_group_sums: Tensor,
) -> _AlphaState:
    """Run the exact forward semiring without max-plus or backpointers."""

    state = _initialize_alpha_state(executor, work)
    if _try_cooperative_parametric_alpha(
        executor,
        work,
        position_group_sums,
        state.alpha,
    ):
        return state
    program = executor.program
    applications = executor.applications
    for position in range(work.shape[0]):
        group_sums = position_group_sums[position]
        if program is not None:
            from ...triton import parametric_forward

            parametric_forward.alpha_step(
                program,
                executor.layout,
                state.alpha[position],
                state.alpha[position + 1],
                group_sums,
            )
        else:
            if applications is None:
                raise RuntimeError("alpha-only executor has no edge applications")
            weights = group_sums.index_select(0, applications.application_group)
            source = applications.source_cell
            target = applications.target_cell
            state.alpha[position + 1].index_add_(
                0,
                target,
                state.alpha[position].index_select(0, source) * weights,
            )
    return state


def _semantic_result_fields(guided: Any) -> dict[str, Any]:
    """Map the selected single-pass witness to shared result evidence."""
    return {
        "semantic_loss_requested_atom_count": guided.requested_atom_count,
        "semantic_loss_mapped_atom_count": guided.mapped_atom_count,
        "semantic_loss_minimum": guided.minimum_loss,
        "semantic_loss_fallback": guided.fallback_to_ordinary,
        "semantic_loss_viterbi_pass_count": 1,
    }


def _run_single_pass_semantic_viterbi_only(
    executor: ParametricKernelExecutor,
    work: Tensor,
    *,
    semantic_commitments: tuple[Any, ...],
    semantic_value_spans: tuple[Any, ...],
    semantic_prefix_tokens: tuple[int, ...],
    witness_runner: Callable[[Callable[[], Any]], Any] | None,
    log_scores: bool,
    native_branch_witness: bool = False,
    native_prefix: Any = None,
) -> ParametricSemanticViterbiResult:
    """Run exactly one lexicographic max-plus traversal and no alpha/beta."""

    batch = executor.program if executor.program is not None else executor.applications
    if batch is None:
        raise RuntimeError("executor has no edge program")
    certificate_type = (
        LogScoreValidationCertificate
        if log_scores
        else ProbabilityValidationCertificate
    )
    validation = (
        certificate_type.issue_deferred(work)
        if work.device.type == "cuda"
        else certificate_type.issue(work)
    )
    label_maxima, label_tokens = reduce_parametric_label_maxima(
        executor.reduction,
        work,
        validation=validation,
    )
    group_maxima, group_tokens = _group_label_maxima(
        label_maxima,
        label_tokens,
        batch,
    )
    if log_scores:
        group_maxima = group_maxima.to(dtype=torch.float64)
    # Scalar witnesses own a separate three-state product. Its successful
    # path needs only executor geometry, not an ordinary Viterbi workspace.
    state = None if semantic_value_spans else _initialize_viterbi_state(executor, work)

    def run_witness() -> Any:
        return semantic_loss_viterbi_witness(
            executor,
            work,
            state,
            group_maxima if native_branch_witness else tuple(group_maxima.unbind(0)),
            group_tokens if native_branch_witness else tuple(group_tokens.unbind(0)),
            semantic_commitments,
            semantic_value_spans,
            native_prefix_tokens=semantic_prefix_tokens,
            log_weights=log_scores,
            native_branch_witness=native_branch_witness,
            native_prefix=native_prefix,
            validation=validation,
        )

    try:
        guided = run_witness() if witness_runner is None else witness_runner(run_witness)
    except NoAcceptingPathError:
        # Deferred invalid inputs must not be mistaken for an empty support set.
        validation.assert_valid()
        raise
    validation.assert_valid()
    return ParametricSemanticViterbiResult(
        viterbi_tokens=guided.tokens,
        semantic_probability_fallback_materialized=False,
        semantic_incoming_csr_used=False,
        semantic_incoming_csr_resident_bytes=0,
        semantic_incoming_csr_fallback=(
            "single_pass_direct_program"
            if executor.program is not None
            else "non_triton_runtime"
        ),
        **_semantic_result_fields(guided),
    )


def _run_single_pass_semantic_alpha_beta(
    executor: ParametricKernelExecutor,
    work: Tensor,
    *,
    semantic_commitments: tuple[Any, ...],
    semantic_value_spans: tuple[Any, ...],
    semantic_prefix_tokens: tuple[int, ...],
    materialize_marginals: bool,
    marginal_query_tokens: Tensor | None,
    witness_runner: Callable[[Callable[[], Any]], Any] | None,
) -> ParametricKernelChainResult:
    """Run probability alpha/beta around one independent semantic witness."""

    validation = (
        ProbabilityValidationCertificate.issue_deferred(work)
        if work.device.type == "cuda"
        else ProbabilityValidationCertificate.issue(work)
    )
    label_maxima, label_tokens = reduce_parametric_label_maxima(
        executor.reduction,
        work,
        validation=validation,
    )
    batch = executor.program if executor.program is not None else executor.applications
    if batch is None:
        raise RuntimeError("executor has no edge program")
    position_group_maxima, position_group_tokens = _group_label_maxima(
        label_maxima,
        label_tokens,
        batch,
    )
    viterbi_state = _initialize_viterbi_state(executor, work)

    def run_witness(
        state: Any = viterbi_state,
        maxima: tuple[Tensor, ...] = tuple(position_group_maxima.unbind(0)),
        tokens: tuple[Tensor, ...] = tuple(position_group_tokens.unbind(0)),
    ) -> Any:
        return semantic_loss_viterbi_witness(
            executor,
            work,
            state,
            maxima,
            tokens,
            semantic_commitments,
            semantic_value_spans,
            native_prefix_tokens=semantic_prefix_tokens,
            log_weights=False,
        )

    try:
        guided = run_witness() if witness_runner is None else witness_runner(run_witness)
    except NoAcceptingPathError:
        # Deferred invalid inputs must not be mistaken for an empty support set.
        validation.assert_valid()
        raise
    # Beta is independent of the semantic witness.  Drop the one-pass
    # max-plus/backpointer and max-reduction buffers before allocating suffix
    # state so the global-confidence arm does not overlap both memory peaks.
    del (
        run_witness,
        viterbi_state,
        label_maxima,
        label_tokens,
        position_group_maxima,
        position_group_tokens,
    )
    label_sums = reduce_parametric_label_sums(
        executor.reduction,
        work,
        validation=validation,
    )
    position_group_sums = _group_label_sums(label_sums, batch)
    alpha_state = _run_alpha_only(
        executor,
        work,
        position_group_sums,
    )
    result = _finish_semiring(
        executor,
        work,
        cell_count=alpha_state.cell_count,
        terminal=alpha_state.terminal,
        alpha=alpha_state.alpha,
        witness=guided.tokens,
        label_sums=label_sums,
        validation=validation,
        group_sums=position_group_sums,
        materialize_marginals=materialize_marginals,
        marginal_query_tokens=marginal_query_tokens,
    )
    return replace(
        result,
        viterbi_tokens=guided.tokens,
        semantic_incoming_csr_used=False,
        semantic_incoming_csr_resident_bytes=0,
        semantic_incoming_csr_fallback=(
            "single_pass_direct_program"
            if executor.program is not None
            else "non_triton_runtime"
        ),
        **_semantic_result_fields(guided),
    )


def _finish_viterbi_only(
    state: _SemiringState | _ViterbiState,
    validation: (
        ProbabilityValidationCertificate | LogScoreValidationCertificate | None
    ) = None,
    *,
    defer_cuda_validation: bool = False,
    deferred_status: Tensor | None = None,
    output_tokens: Tensor | None = None,
    vocabulary_size: int = 0,
) -> Tensor:
    """Backtrace max-plus evidence without beta or marginal materialization."""

    return backtrace_parametric_witness(
        state.terminal,
        state.viterbi,
        state.back_token,
        state.back_cell,
        state.prefix_rank,
        probability_validity=(None if validation is None else validation.validity),
        defer_validation=defer_cuda_validation,
        deferred_status=deferred_status,
        output_tokens=output_tokens,
        vocabulary_size=vocabulary_size,
    )


class ParametricKernelExecutor:
    """Request/device-local immutable runtime geometry for repeated solves."""

    def __init__(
        self,
        kernel: ParametricKimiKernel,
        compiler: ParametricKimiCompiler,
        device: torch.device | str,
        *,
        terminal_coordinates: tuple[tuple[int, int, int], ...] | None = None,
        terminal_mode: str = "complete",
        semiring_runtime: str = "auto",
        reduction_asset_cache: ReductionAssetCache | None = None,
        execution_plan: str = "full",
        host_plan: ParametricExecutorHostPlan | None = None,
        prepared_host_plan_sha256: str | None = None,
        shared_geometry_executor: ParametricKernelExecutor | None = None,
        device_bindings: ParametricExecutorDeviceBindings | None = None,
        _build_step: BuildStepRunner | None = None,
    ) -> None:
        run_step = _build_step or _run_executor_build_step
        if terminal_mode not in {"complete", "productive", "reachable"}:
            raise ValueError(
                "terminal_mode must be 'complete', 'productive', or 'reachable'"
            )
        if terminal_coordinates is not None and terminal_mode != "complete":
            raise ValueError(
                "terminal_coordinates and non-complete terminal modes are "
                "mutually exclusive"
            )
        self.kernel = kernel
        self._host_plan = host_plan
        self.device = torch.device(device)
        if execution_plan not in {
            "boolean",
            "full",
            "semiring",
            "viterbi",
        }:
            raise ValueError(
                "execution_plan must be 'boolean', 'full', 'semiring', or 'viterbi'"
            )
        if host_plan is not None and host_plan.execution_plan != execution_plan:
            raise ValueError("executor host preparation execution plan changed")
        if prepared_host_plan_sha256 is not None and host_plan is None:
            raise ValueError("prepared host-plan identity requires a host plan")
        runtime_only_host_plan = (
            host_plan is not None and host_plan.coordinate.identity is None
        ) or (
            shared_geometry_executor is not None
            and shared_geometry_executor.layout.host_plan_sha256 is None
        )
        if runtime_only_host_plan and prepared_host_plan_sha256 is not None:
            raise ValueError(
                "runtime-only prepared host plan must not carry a content digest"
            )
        if device_bindings is not None and device_bindings.host_plan is not host_plan:
            raise ValueError("request device bindings changed host plan")
        self.execution_plan = execution_plan
        runtime = resolve_parametric_semiring_runtime(self.device, semiring_runtime)
        if host_plan is None and kernel.native_schema_snapshot is not None:
            host_plan = prepare_parametric_executor_host_plan(
                kernel,
                compiler,
                execution_plan=execution_plan,
                semiring_runtime=runtime,
                shared_host_plan=(
                    None
                    if shared_geometry_executor is None
                    else shared_geometry_executor._host_plan
                ),
                _build_step=run_step,
            )
            self._host_plan = host_plan
            runtime_only_host_plan = host_plan.coordinate.identity is None
        if (
            host_plan is not None
            and host_plan.semiring_runtime is not None
            and host_plan.semiring_runtime != runtime
        ):
            raise ValueError("executor host preparation semiring runtime changed")
        self.semiring_runtime = runtime
        self.terminal_mode = terminal_mode
        self.terminal_coordinates = terminal_coordinates
        if shared_geometry_executor is not None:
            if device_bindings is not None:
                raise ValueError(
                    "shared executor geometry cannot use request device bindings"
                )
            source = shared_geometry_executor
            if getattr(source, "_device_bindings", None) is not None:
                raise ValueError(
                    "request device bindings cannot source shared executor geometry"
                )
            if source.device != self.device:
                raise ValueError("shared executor geometry changed device")
            if source.semiring_runtime != runtime:
                raise ValueError("shared executor geometry changed semiring runtime")
            if source.terminal_mode != terminal_mode:
                raise ValueError("shared executor geometry changed terminal mode")
            if source.terminal_coordinates != terminal_coordinates:
                raise ValueError(
                    "shared executor geometry changed terminal coordinates"
                )
            # A closed topology may be rebound to a different start coordinate,
            # but its immutable edge/reachability geometry must remain the exact
            # same objects.  Fail closed instead of aliasing merely similar
            # tensors from an independently compiled topology.
            if not shares_parametric_kernel_geometry(source.kernel, kernel):
                raise ValueError("shared executor geometry changed topology")
            if host_plan is not None and source._host_plan is not None:
                if host_plan.coordinate is not source._host_plan.coordinate:
                    raise ValueError("shared executor host plan changed coordinates")
                if reduction_plan_covers(source.execution_plan, execution_plan) and (
                    host_plan.reduction.packed_device_int64
                    is not source._host_plan.reduction.packed_device_int64
                ):
                    raise ValueError("shared executor host plan changed reduction")
            self.layout = source.layout
        else:
            self.layout = run_step(
                "coordinate_layout",
                lambda: FactoredTorchLayout(
                    kernel,
                    compiler.choice_environments,
                    self.device,
                    host_plan=(None if host_plan is None else host_plan.coordinate),
                    packed_device_int64=(
                        None
                        if device_bindings is None
                        else device_bindings.coordinate_packed_int64
                    ),
                    cell_indices=(
                        None
                        if device_bindings is None
                        else device_bindings.coordinate_cell_indices
                    ),
                    _build_step=run_step,
                ),
            )
        self.reduction = run_step(
            "reduction_bind",
            lambda: (
                share_parametric_reduction_layout(
                    shared_geometry_executor.reduction,
                    source_plan=shared_geometry_executor.execution_plan,
                    execution_plan=execution_plan,
                )
                if shared_geometry_executor is not None
                and reduction_plan_covers(
                    shared_geometry_executor.execution_plan, execution_plan
                )
                else build_parametric_reduction_layout(
                    kernel,
                    self.device,
                    asset_cache=reduction_asset_cache,
                    execution_plan=execution_plan,
                    host_plan=(None if host_plan is None else host_plan.reduction),
                    packed_device_int64=(
                        None
                        if device_bindings is None
                        else device_bindings.reduction_packed_int64
                    ),
                )
            ),
        )
        self.applications: _ApplicationBatch | None
        self.program: PackedParametricProgram | None

        def bind_edge_program() -> tuple[
            _ApplicationBatch | None,
            PackedParametricProgram | None,
        ]:
            if runtime == "triton":
                program_host_plan = (
                    None if host_plan is None else host_plan.packed_program
                )
                if program_host_plan is None:
                    program_host_plan = run_step(
                        "edge_program_host_plan",
                        lambda: prepare_packed_parametric_program_host_plan(
                            kernel,
                            self.layout.source_cell_offsets,
                            self.reduction.edge_label_offsets,
                            self.reduction.edge_label_ids_host,
                        ),
                    )
                return (
                    None,
                    materialize_packed_parametric_program(
                        program_host_plan,
                        self.device,
                        self.reduction,
                        packed_device_controls=(
                            None
                            if device_bindings is None
                            else device_bindings.program_packed_uint8
                        ),
                    ),
                )
            return (
                _application_batch(kernel, self.layout, self.reduction),
                None,
            )

        if shared_geometry_executor is None:
            self.applications, self.program = run_step(
                "edge_program_bind",
                bind_edge_program,
            )
        else:
            if (
                self.reduction.edge_label_ids_host
                != shared_geometry_executor.reduction.edge_label_ids_host
                or self.reduction.edge_label_offsets
                != shared_geometry_executor.reduction.edge_label_offsets
            ):
                raise ValueError("shared executor geometry changed edge labels")
            self.applications = shared_geometry_executor.applications
            self.program = shared_geometry_executor.program
        self._semantic_choice_cache = _SemanticChoiceCache()
        self._cooperative_beta_cache = _CooperativeBetaCache()
        self._prefix_rank_reachability_cache = _PrefixRankReachabilityCache()
        self._boolean_support_cache = BooleanSupportCache()
        self.start_cell = _cell_index(self.layout, kernel.start_coordinate)
        if shared_geometry_executor is None:
            if device_bindings is None:
                self.terminal = run_step(
                    "terminal_bind",
                    lambda: _build_executor_terminal(
                        kernel,
                        compiler,
                        self.layout,
                        terminal_coordinates=terminal_coordinates,
                        terminal_mode=terminal_mode,
                    ),
                )
            else:
                terminal = device_bindings.terminal_bool
                if (
                    terminal.device != self.device
                    or terminal.dtype != torch.bool
                    or terminal.ndim != 1
                    or terminal.numel() != self.layout.cell_coordinates.shape[0]
                ):
                    raise ValueError("prepacked terminal storage changed")
                self.terminal = terminal
        else:
            self.terminal = shared_geometry_executor.terminal
        self._device_bindings = device_bindings
        self.shared_geometry = shared_geometry_executor is not None
        self.shared_geometry_source_plan = (
            None
            if shared_geometry_executor is None
            else shared_geometry_executor.execution_plan
        )
        self.host_plan_sha256 = (
            None if runtime_only_host_plan else prepared_host_plan_sha256
        )
        self.host_plan_bytes = int(
            self.layout.host_plan_bytes
            + 8 * len(self.reduction.edge_label_ids_host)
            + 8
            * (
                self.reduction.edge_label_offsets.logical_value_count
                if isinstance(
                    self.reduction.edge_label_offsets,
                    PackedEdgeLabelOffsets,
                )
                else sum(map(len, self.reduction.edge_label_offsets))
            )
            + 16 * len(self.reduction.ordinary_label_keys)
            + 8 * len(self.reduction.special_token_ids_host)
            + 8 * len(self.reduction.ordinary_label_token_membership_ids)
            + 8 * len(self.reduction.ordinary_token_membership_offsets)
            + 8 * len(self.reduction.ordinary_label_exclusion_membership_ids)
            + 8 * len(self.reduction.ordinary_exclusion_membership_offsets)
        )

    def _semantic_prefix_rank_active_cells(
        self,
        length: int,
    ) -> tuple[Tensor | None, ...] | None:
        """Return static forward-reachable cells for each target position.

        Every runtime-finite path is contained in this topology-only set.
        Zero-probability labels can remove cells but can never add one.
        """

        if not _semantic_prefix_rank_active_cells_enabled():
            return None
        if self.device.type != "cuda" or self.program is None:
            return None
        from ....native.schema_request import NativeChoiceEnvironmentRegistry

        registry = self.layout.choice_environments
        snapshot = self.kernel.native_schema_snapshot
        if snapshot is None or not isinstance(
            registry, NativeChoiceEnvironmentRegistry
        ):
            # This optional pruning index is not an exactness requirement.
            # Reference-only kernels use the full device rank set, never the
            # removed Python per-position entry/choice traversal.
            return None
        if length <= 0:
            raise ValueError("prefix-rank reachability length must be positive")
        cache = self._prefix_rank_reachability_cache
        cache_key = (length, self.start_cell)
        with cache.lock:
            known = cache.layouts.get(cache_key)
            if known is not None:
                return known
            maximum_bytes = _semantic_prefix_rank_active_cells_max_bytes()
            offsets, packed_host = registry.prefix_rank_rows(
                snapshot,
                self.layout.host_cell_coordinates,
                self.start_cell,
                length,
                maximum_bytes,
            )
            # Copy the bounded numeric column, not schema objects. No CPU
            # per-row construction and no device readback.
            packed = torch.tensor(packed_host, device=self.device)
            retained = len(offsets) - 1
            rows = [
                packed[int(offsets[i]) : int(offsets[i + 1])] for i in range(retained)
            ]
            rows.extend([None] * (length - retained))
            known = tuple(rows)
            cache.layouts[cache_key] = known
            return known

    def run(
        self,
        probabilities: Tensor,
        *,
        structural_actions: object | None = None,
        materialize_marginals: bool = True,
        marginal_query_tokens: Tensor | None = None,
    ) -> ParametricKernelChainResult:
        if self.execution_plan not in {"full", "semiring"}:
            raise RuntimeError(
                "full semiring execution requires a full executor plan or semiring-capable executor plan"
            )
        if self.execution_plan == "semiring" and materialize_marginals:
            raise RuntimeError(
                "semiring executor plan cannot materialize token marginals"
            )
        if not materialize_marginals and marginal_query_tokens is not None:
            raise ValueError("marginal queries require marginal materialization")
        work = prepare_work_probabilities(probabilities, self.device)
        if structural_actions is not None:
            raise ValueError("constrained INSERT/DELETE is not supported by this package")
        if self.program is not None and (not materialize_marginals):
            return _normal_prepared_program(
                self, work, materialize_marginals=False
            )
        if self.program is not None:
            return _run_prepared_program_cuda_graph(
                self,
                work,
                marginal_query_tokens=marginal_query_tokens,
            )
        return _run_prepared_pairs(
            self,
            work,
            materialize_marginals=materialize_marginals,
            marginal_query_tokens=marginal_query_tokens,
        )

    def run_constrained_posterior_chain(
        self,
        probabilities: Tensor,
        *,
        current_tokens: Tensor,
        structural_actions: object | None = None,
    ) -> tuple[ParametricKernelChainResult, ParametricSamplingContext]:
        """Run alpha/beta/marginals without constructing a MAP witness.

        The returned sampling context reuses the exact beta and label
        reduction from the same pass.  It is consumed by
        :func:`sample_parametric_path` to select one coherent legal target;
        commitment confidence is then read from the chain's global token
        marginals.  ``current_tokens`` is carried only as a shape-stable
        placeholder while the marginal chain is finalized and is replaced by
        the selected posterior path before the result leaves the model layer.
        """

        if self.execution_plan != "full":
            raise RuntimeError(
                "constrained-posterior sampling requires a full executor plan"
            )
        work = prepare_work_probabilities(probabilities, self.device)
        if current_tokens.ndim != 1 or current_tokens.shape[0] != work.shape[0]:
            raise ValueError("current tokens must have shape [length]")
        if current_tokens.device != work.device:
            raise ValueError("current tokens and probabilities must share a device")
        if structural_actions is not None:
            raise ValueError("constrained INSERT/DELETE is not supported by this package")
        validation = (
            ProbabilityValidationCertificate.issue_deferred(work)
            if work.device.type == "cuda"
            else ProbabilityValidationCertificate.issue(work)
        )
        label_sums = reduce_parametric_label_sums(
            self.reduction,
            work,
            validation=validation,
        )
        batch = self.program if self.program is not None else self.applications
        if batch is None:
            raise RuntimeError("executor has no edge program")
        position_group_sums = _group_label_sums(label_sums, batch)
        alpha_state = _run_alpha_only(
            self,
            work,
            position_group_sums,
        )
        chain = _finish_semiring(
            self,
            work,
            cell_count=alpha_state.cell_count,
            terminal=alpha_state.terminal,
            alpha=alpha_state.alpha,
            witness=current_tokens.to(dtype=torch.long),
            label_sums=label_sums,
            validation=validation,
            group_sums=position_group_sums,
            materialize_marginals=True,
        )
        if chain.token_marginals is None:
            raise RuntimeError("posterior chain did not materialize token marginals")
        context = ParametricSamplingContext(
            probabilities=work,
            log_probabilities=None,
            label_sums=label_sums,
            label_log_sums=None,
            beta=chain.beta,
            log_beta=None,
            terminal_viability=None,
            log_z=chain.log_partition,
        )
        return chain, context

    def run_viterbi(
        self,
        probabilities: Tensor,
        *,
        structural_actions: object | None = None,
    ) -> Tensor:
        """Return only the max-plus witness for a token-weight lattice.

        This path deliberately skips beta and token marginals.  It is used by
        proposal-lattice optimization, where the weights encode native action
        acceptance rather than a model distribution.
        """

        return self.run_viterbi_chain(
            probabilities,
            structural_actions=structural_actions,
        ).viterbi_tokens

    def run_viterbi_chain(
        self,
        probabilities: Tensor,
        *,
        structural_actions: object | None = None,
    ) -> ParametricViterbiResult:
        """Return a witness plus structural audit identity."""

        work = prepare_work_probabilities(probabilities, self.device)
        if structural_actions is not None:
            raise ValueError("constrained INSERT/DELETE is not supported by this package")
        return _run_viterbi_only(self, work)

    def run_log_score_viterbi_chain(
        self,
        log_scores: Tensor,
        *,
        structural_actions: object | None = None,
    ) -> ParametricViterbiResult:
        """Run MAP-only Viterbi directly on raw log scores.

        Row-wise softmax normalizers are path-independent because every
        physical row contributes exactly one ordinary or structural action.
        Reducing raw logits therefore preserves the exact witness while
        avoiding a full-vocabulary float64 softmax/exp materialization.
        """

        if log_scores.ndim != 2:
            raise ValueError("log_scores must have shape [length, vocabulary]")
        if log_scores.device != self.device:
            raise ValueError("log_scores and executor must share a device")
        if not log_scores.is_floating_point():
            raise TypeError("log_scores must be floating point")
        if structural_actions is not None:
            raise ValueError("constrained INSERT/DELETE is not supported by this package")
        return _run_viterbi_only(
            self,
            log_scores,
            log_scores=True,
        )

    def validate_log_score_viterbi_device_workspace(
        self,
        scores: Tensor,
        *,
        status: Tensor,
        tokens: Tensor,
        workspace: NonstructuralViterbiDeviceWorkspace,
        additional_tensors: tuple[tuple[str, Tensor], ...] = (),
    ) -> None:
        """Fail closed on stale or aliased request/BLOCK storage."""

        _validate_nonstructural_viterbi_device_workspace(
            self,
            scores,
            status,
            tokens,
            workspace,
            additional_tensors=additional_tensors,
        )

    def run_log_score_viterbi_device(
        self,
        log_scores: Tensor,
        *,
        status: Tensor,
        tokens: Tensor,
        workspace: NonstructuralViterbiDeviceWorkspace | None = None,
        validation: LogScoreValidationCertificate | None = None,
    ) -> ParametricViterbiResult:
        """Nonstructural exact MAP with caller-owned, device-validated output.

        The consumer MUST gate every gather/apply/history write on status == 1.
        Scores, stable prefix ranks and backpointers use the ordinary oracle;
        this API changes only their final host validation/publication boundary.
        BLOCK_VITERBI has no logZ; full alpha/beta and structural APIs are unchanged.
        """
        if (
            log_scores.ndim != 2
            or not log_scores.is_cuda
            or log_scores.device != self.device
            or not log_scores.is_floating_point()
            or log_scores.shape[0] <= 0
            or log_scores.shape[1] <= 0
        ):
            raise ValueError("device Viterbi requires a nonempty CUDA score matrix")
        if (
            not log_scores.is_contiguous()
            or status.shape != ()
            or status.dtype != torch.int32
            or status.device != log_scores.device
            or not status.is_contiguous()
            or tokens.shape != (int(log_scores.shape[0]),)
            or tokens.dtype != torch.long
            or tokens.device != log_scores.device
            or not tokens.is_contiguous()
        ):
            raise ValueError("device Viterbi output has incompatible geometry")
        if workspace is not None:
            _validate_nonstructural_viterbi_device_workspace(
                self,
                log_scores,
                status,
                tokens,
                workspace,
            )
        return _run_viterbi_only(
            self,
            log_scores,
            log_scores=True,
            device_status=status,
            output_tokens=tokens,
            device_workspace=workspace,
            validation_certificate=validation,
        )

    def run_native_semantic_prefix_device(
        self,
        log_scores: Tensor,
        *,
        native_prefix: Any,
        status: Tensor,
        tokens: Tensor,
        workspace: NonstructuralViterbiDeviceWorkspace,
        validation: LogScoreValidationCertificate,
    ) -> ParametricViterbiResult:
        """Borrow the shared MAP/reduction backing for guarded semantic loss.

        The consumer must gate on status == 1 and use status == 2 only for the
        original native-tape fallback. Results are device-owned, overwritten
        by the next same-BLOCK call and invalid after its owner is retired.
        Public semantic result APIs retain their independent token ownership.
        """
        from .native_semantic_prefix import validate_native_prefix
        from .semantic_loss_lexicographic_viterbi import enqueue_native_semantic_prefix

        validate_native_prefix(native_prefix, self, log_scores)
        if self.execution_plan != "full" or log_scores.dtype != torch.float32:
            raise ValueError("device semantic scores require a full FP32 BLOCK")
        if self.prepared_native_semantic_prefix(int(log_scores.shape[0])) is None:
            raise RuntimeError("device semantic consumer was not admitted")
        self.validate_log_score_viterbi_device_workspace(
            log_scores,
            status=status,
            tokens=tokens,
            workspace=workspace,
            additional_tensors=(("original_native_tape", native_prefix.tape),),
        )
        if not isinstance(validation, LogScoreValidationCertificate):
            raise TypeError("device semantic validation changed score domain")
        validation.validate(log_scores)
        label_maxima, label_tokens = reduce_parametric_label_maxima(
            self.reduction,
            log_scores,
            validation=validation,
            workspace=workspace.label_reduction,
        )
        group_maxima, group_tokens = _group_label_maxima(
            label_maxima,
            label_tokens,
            self.program,
            output_maxima=workspace.group_maxima,
            output_tokens=workspace.group_tokens,
        )
        state = _initialize_viterbi_state(
            self,
            log_scores,
            workspace=workspace,
            initialize=False,
        )
        enqueue_native_semantic_prefix(
            self,
            log_scores,
            state,
            self.semantic_choice_layout(),
            group_maxima,
            group_tokens,
            validation.validity,
            native_prefix,
            status=status,
            tokens=tokens,
        )
        return ParametricViterbiResult(viterbi_tokens=tokens)

    def allocate_log_score_viterbi_device_workspace(
        self,
        *,
        length: int,
        vocabulary_size: int,
        reserved_token_ids: tuple[int, int, int] | None = None,
        native_semantic: bool = False,
    ) -> NonstructuralViterbiDeviceWorkspace:
        """Allocate one lazy request/BLOCK workspace for repeated unsafe rounds."""

        if (
            self.device.type != "cuda"
            or self.execution_plan != ("full" if native_semantic else "viterbi")
            or not 0 < length <= 128
            or vocabulary_size <= 0
        ):
            raise ValueError("device Viterbi workspace geometry is unsupported")
        # Only the admitted device consumer reaches this request-local
        # allocation. Do not prepare this table in the generic cache builder:
        # Other executor plans may never use the persistent MAP kernel.
        if native_semantic:
            if self.prepared_native_semantic_prefix(length) is None:
                raise RuntimeError("device semantic workspace was not admitted")
        else:
            self.prepare_persistent_viterbi()
        cell_count = int(self.layout.cell_coordinates.shape[0])
        viterbi = torch.empty(
            (length + 1, cell_count),
            dtype=torch.float64,
            device=self.device,
        )
        back_token = torch.empty_like(viterbi, dtype=torch.long)
        back_cell = torch.empty_like(back_token)
        prefix_rank = torch.empty(
            (persistent_viterbi_rank_elements(cell_count, self.device),),
            dtype=torch.long,
            device=self.device,
        )
        if reserved_token_ids is not None and (
            len(set(reserved_token_ids)) != 3
            or any(
                type(token_id) is not int or not 0 <= token_id < vocabulary_size
                for token_id in reserved_token_ids
            )
        ):
            raise ValueError("reserved token ids changed vocabulary identity")
        reserved_tokens = (
            None
            if reserved_token_ids is None
            else torch.tensor(
                reserved_token_ids,
                dtype=torch.long,
                device=self.device,
            )
        )
        invalid_rows = torch.empty((length,), dtype=torch.int32, device=self.device)
        label_reduction = allocate_parametric_label_maxima_workspace(
            self.reduction,
            length=length,
            dtype=torch.float32,
            device=self.device,
        )
        batch = self.program if self.program is not None else self.applications
        if batch is None:
            raise RuntimeError("executor has no edge program")
        group_count = (
            batch.edge_count
            if isinstance(batch, PackedParametricProgram)
            else int(batch.application_lengths.numel())
        )
        group_maxima = torch.empty(
            (length, group_count),
            dtype=torch.float64,
            device=self.device,
        )
        group_tokens = torch.empty(
            (length, group_count),
            dtype=torch.long,
            device=self.device,
        )
        terminal = self.terminal
        owned = (("terminal", terminal), ("viterbi", viterbi),
                 ("back_token", back_token), ("back_cell", back_cell),
                 ("prefix_rank", prefix_rank), ("invalid_rows", invalid_rows))
        if reserved_tokens is not None:
            owned += (("reserved_tokens", reserved_tokens),)
        ranges = [(t.data_ptr(), t.data_ptr() + t.nbytes, name) for name, t in owned]
        for name, t in _viterbi_reduction_tensors(label_reduction, group_maxima, group_tokens):
            storage = t.untyped_storage()
            ranges.append((storage.data_ptr(), storage.data_ptr() + storage.nbytes(), name))
        return NonstructuralViterbiDeviceWorkspace(
            executor=self,
            length=length,
            vocabulary_size=vocabulary_size,
            terminal=terminal,
            viterbi=viterbi,
            back_token=back_token,
            back_cell=back_cell,
            prefix_rank=prefix_rank,
            reserved_token_ids=reserved_tokens,
            invalid_rows=invalid_rows,
            label_reduction=label_reduction,
            group_maxima=group_maxima,
            group_tokens=group_tokens,
            _owned_ranges=tuple(ranges),
        )

    def run_single_pass_semantic_loss_viterbi_chain(
        self,
        probabilities: Tensor,
        *,
        structural_actions: object | None = None,
        semantic_commitments: tuple[Any, ...] = (),
        semantic_value_spans: tuple[Any, ...] = (),
        semantic_prefix_tokens: tuple[int, ...] = (),
        materialize_marginals: bool = True,
        marginal_query_tokens: Tensor | None = None,
        witness_runner: Callable[[Callable[[], Any]], Any] | None = None,
    ) -> ParametricKernelChainResult:
        """Run alpha/beta confidence plus one lexicographic witness pass.

        This is an explicit opt-in API for the native-fast four-cell arms.
        The legacy semantic-loss entry points above retain their historical
        ordinary/minimum/guided execution and audit semantics.
        """

        if self.execution_plan != "full":
            raise RuntimeError(
                "single-pass semantic loss requires a full executor plan"
            )
        work = prepare_work_probabilities(probabilities, self.device)
        if structural_actions is not None:
            raise ValueError("constrained INSERT/DELETE is not supported by this package")
        return _run_single_pass_semantic_alpha_beta(
            self,
            work,
            semantic_commitments=semantic_commitments,
            semantic_value_spans=semantic_value_spans,
            semantic_prefix_tokens=semantic_prefix_tokens,
            materialize_marginals=materialize_marginals,
            marginal_query_tokens=marginal_query_tokens,
            witness_runner=witness_runner,
        )

    def run_single_pass_semantic_loss_log_score_viterbi_chain(
        self,
        log_scores: Tensor,
        *,
        structural_actions: object | None = None,
        semantic_commitments: tuple[Any, ...] = (),
        semantic_value_spans: tuple[Any, ...] = (),
        semantic_prefix_tokens: tuple[int, ...] = (),
        witness_runner: Callable[[Callable[[], Any]], Any] | None = None,
        native_branch_witness: bool = False,
        native_prefix: Any = None,
    ) -> ParametricSemanticViterbiResult:
        """Run one raw-log-score witness pass without alpha, beta, or marginals."""

        if self.execution_plan != "full":
            raise RuntimeError(
                "single-pass semantic loss requires a full executor plan"
            )
        if log_scores.ndim != 2:
            raise ValueError("log_scores must have shape [length, vocabulary]")
        if log_scores.device != self.device:
            raise ValueError("log_scores and executor must share a device")
        if not log_scores.is_floating_point():
            raise TypeError("log_scores must be floating point")
        if native_prefix is not None:
            from .native_semantic_prefix import validate_native_prefix

            validate_native_prefix(native_prefix, self, log_scores)
            if not native_branch_witness or structural_actions is not None:
                raise RuntimeError(
                    "device prefix requires nonstructural branch preparation"
                )
            # Compatibility entry: production sessions prepare at the weighted
            # BLOCK bind. A direct executor caller uses exactly the same gate.
            self.prepare_native_semantic_prefix(int(log_scores.shape[0]))
        if structural_actions is not None:
            raise ValueError("constrained INSERT/DELETE is not supported by this package")
        return _run_single_pass_semantic_viterbi_only(
            self,
            log_scores,
            semantic_commitments=semantic_commitments,
            semantic_value_spans=semantic_value_spans,
            semantic_prefix_tokens=semantic_prefix_tokens,
            witness_runner=witness_runner,
            log_scores=True,
            native_branch_witness=native_branch_witness,
            native_prefix=native_prefix,
        )

    def semantic_choice_layout(self) -> SemanticChoiceLayout:
        """Lazily bind provenance only for the experimental witness arm."""

        cache = self._semantic_choice_cache
        if cache.layout is not None:
            return cache.layout
        with cache.lock:
            if cache.layout is None:
                batch = self.program if self.program is not None else self.applications
                if batch is None:
                    raise RuntimeError("executor has no edge program")
                cache.layout = build_semantic_choice_layout(
                    self.kernel,
                    self.layout,
                    batch,
                    direct_program=self.program is not None,
                )
        return cache.layout

    def cooperative_beta_applications(
        self,
    ) -> tuple[_CooperativeBetaApplications | None, str]:
        """Lazily resolve a bounded application table for cooperative beta.

        The packed direct program remains authoritative.  Materialization is
        opt-in, topology-only, and bounded by an explicit resident-byte gate;
        a rejected table leaves ordinary Triton beta completely unchanged.
        """

        cache = self._cooperative_beta_cache
        if cache.layout is not None:
            return cache.layout, "ready"
        if cache.status not in {"uninitialized", "building"}:
            return None, cache.status
        with cache.lock:
            if cache.layout is not None:
                return cache.layout, "ready"
            if cache.status not in {"uninitialized", "building"}:
                return None, cache.status
            program = self.program
            if program is None or self.device.type != "cuda":
                cache.status = "non_triton_runtime"
                return None, cache.status
            application_count = int(program.total_logical_applications)
            cell_count = int(self.layout.cell_coordinates.shape[0])
            if application_count >= 1 << 31 or cell_count >= 1 << 31:
                cache.status = "int32_geometry_overflow"
                return None, cache.status
            resident_bytes = 3 * 4 * application_count
            if resident_bytes > _cooperative_beta_application_max_bytes():
                cache.status = "resident_budget_exceeded"
                return None, cache.status
            cache.status = "building"
            from ...triton import parametric_posterior

            source, target, group = parametric_posterior.materialize_applications(
                program,
                self.layout,
            )
            cache.layout = _CooperativeBetaApplications(
                source_cells=source,
                target_cells=target,
                application_groups=group,
                resident_bytes=resident_bytes,
            )
            cache.status = "ready"
            return cache.layout, cache.status

    def prepare_native_semantic_prefix(self, horizon: int) -> bool:
        """Prepare once after weighted ownership is requested, never on safe.

        This is not speculative work hidden by an earlier model forward. For
        native-fast its first unsafe round pays this BLOCK preparation; later
        rounds with the same exact owner/H reuse it, including a cached exact
        unsupported outcome. Neither contents nor admission survive an owner
        change through executor rebinding.
        """
        from ....native.cooperative_beta import native_semantic_prefix_available
        from .native_semantic_prefix import (
            native_prefix_capacity_supported,
            prepare_native_prefix_workspace,
        )

        cache = self._semantic_choice_cache

        value = cache.native_prefix_admission
        if value is not None and value[0] is self.kernel and value[1] == horizon:
            return value[2]
        with cache.native_prefix_lock:
            value = cache.native_prefix_admission
            if value is not None and value[0] is self.kernel and value[1] == horizon:
                return value[2]
            cache.native_prefix_admission = None
            cache.native_prefix_workspace = None
            supported = False
            if (
                self.execution_plan == "full"
                and self.device.type == "cuda"
                and horizon > 0
                and native_semantic_prefix_available()
            ):
                semantic = self.semantic_choice_layout()
                if native_prefix_capacity_supported(
                    self, semantic, horizon
                ) and self.prepare_persistent_viterbi(branch_semantic=True):
                    supported = (
                        prepare_native_prefix_workspace(self, semantic, horizon)
                        is not None
                    )
            cache.native_prefix_admission = (self.kernel, horizon, supported)
            return supported

    def prepared_native_semantic_prefix(self, horizon: int) -> Any:
        """O(1) lookup only. A witness may not silently do BLOCK preparation."""
        cache = self._semantic_choice_cache
        value = cache.native_prefix_admission
        if value is None or value[0] is not self.kernel or value[1] != horizon:
            raise RuntimeError(
                "native semantic BLOCK was not prepared for this owner/H"
            )
        return cache.native_prefix_workspace if value[2] else None

    def prepare_persistent_viterbi(self, *, branch_semantic: bool = False) -> bool:
        """Lazy preparation for an eligible request-owned device MAP consumer.

        Reorder the existing exact COO into target-major ownership, retaining
        every parallel application. Only C+1 int32 offsets remain as sidecar;
        their bytes and all three COO columns share the native layout budget.
        """
        from ....native.cooperative_beta import persistent_log_viterbi_available

        eligible_plan = self.execution_plan == "viterbi" or (
            branch_semantic and self.execution_plan == "full"
        )
        if (
            not eligible_plan
            or self.device.type != "cuda"
            or self.program is None
            or not 0 < self.layout.cell_coordinates.shape[0] <= GLOBAL_VITERBI_MAX_CELLS
            or self.program.total_logical_applications * 12
            + 4 * (self.layout.cell_coordinates.shape[0] + 1)
            > NATIVE_LAYOUT_MAX_BYTES
            or not persistent_log_viterbi_available()
        ):
            return False
        applications, _ = self.cooperative_beta_applications()
        if applications is None:
            return False
        cache = self._cooperative_beta_cache
        with cache.lock:
            applications = cache.layout
            if applications.target_offsets is not None:
                return True
            cells = int(self.layout.cell_coordinates.shape[0])
            target = applications.target_cells
            keys = torch.where((target >= 0) & (target < cells), target, cells).long()
            order = torch.argsort(keys, stable=True)
            counts = torch.zeros(cells + 1, dtype=torch.int32, device=self.device)
            counts.scatter_add_(0, keys, torch.ones_like(target))
            offsets = torch.cat(
                (counts.new_zeros(1), counts[:cells].cumsum(0, dtype=torch.int32))
            )
            cache.layout = _CooperativeBetaApplications(
                source_cells=applications.source_cells.index_select(0, order),
                target_cells=target.index_select(0, order),
                application_groups=applications.application_groups.index_select(
                    0, order
                ),
                resident_bytes=applications.resident_bytes + offsets.numel() * 4,
                target_offsets=offsets,
            )
        return True

    def rebind_start(
        self,
        kernel: ParametricKimiKernel,
    ) -> ParametricKernelExecutor:
        """Share immutable device geometry with another start coordinate."""

        if not shares_parametric_kernel_geometry(self.kernel, kernel):
            raise ValueError("executor rebind changed topology")

        rebound = object.__new__(type(self))
        rebound.kernel = kernel
        rebound._host_plan = self._host_plan
        rebound._device_bindings = self._device_bindings
        rebound.device = self.device
        rebound.semiring_runtime = self.semiring_runtime
        rebound.execution_plan = self.execution_plan
        rebound.terminal_mode = self.terminal_mode
        rebound.terminal_coordinates = self.terminal_coordinates
        rebound.layout = self.layout
        rebound.reduction = self.reduction
        rebound.applications = self.applications
        rebound.program = self.program
        rebound._semantic_choice_cache = self._semantic_choice_cache
        rebound._cooperative_beta_cache = self._cooperative_beta_cache
        rebound._prefix_rank_reachability_cache = self._prefix_rank_reachability_cache
        rebound._boolean_support_cache = self._boolean_support_cache
        rebound.host_plan_sha256 = self.host_plan_sha256
        rebound.host_plan_bytes = self.host_plan_bytes
        rebound.shared_geometry = self.shared_geometry
        rebound.shared_geometry_source_plan = self.shared_geometry_source_plan
        if hasattr(self, "estimated_resident_bytes"):
            rebound.estimated_resident_bytes = self.estimated_resident_bytes
        if hasattr(self, "semantic_choice_layout_estimated_bytes"):
            rebound.semantic_choice_layout_estimated_bytes = (
                self.semantic_choice_layout_estimated_bytes
            )
        rebound.terminal = self.terminal
        rebound.start_cell = _cell_index(self.layout, kernel.start_coordinate)
        return rebound


def _run_viterbi_only(
    executor: ParametricKernelExecutor,
    work: Tensor,
    *,
    log_scores: bool = False,
    device_status: Tensor | None = None,
    output_tokens: Tensor | None = None,
    device_workspace: NonstructuralViterbiDeviceWorkspace | None = None,
    validation_certificate: ProbabilityValidationCertificate
    | LogScoreValidationCertificate
    | None = None,
) -> ParametricViterbiResult | ParametricSemanticViterbiResult:
    """Run a max-plus-only plan with no alpha, beta, sums, or marginals."""
    if device_status is not None and work.device.type != "cuda":
        raise ValueError("device result supports only ordinary nonstructural Viterbi")
    if device_workspace is not None and device_status is None:
        raise ValueError("device Viterbi workspace requires device-owned publication")
    batch = executor.program if executor.program is not None else executor.applications
    if batch is None:
        raise RuntimeError("executor has no edge program")
    certificate_type = (
        LogScoreValidationCertificate
        if log_scores
        else ProbabilityValidationCertificate
    )
    if validation_certificate is None:
        validation = (
            certificate_type.issue_deferred(work)
            if work.device.type == "cuda"
            else certificate_type.issue(work)
        )
    else:
        if not isinstance(validation_certificate, certificate_type):
            raise TypeError("Viterbi validation certificate changed score domain")
        validation_certificate.validate(work)
        validation = validation_certificate
    reusable_reduction = (
        device_workspace.label_reduction
        if device_workspace is not None and work.dtype == torch.float32
        else None
    )
    label_maxima, label_tokens = reduce_parametric_label_maxima(
        executor.reduction,
        work,
        validation=validation,
        workspace=reusable_reduction,
    )
    reusable_group_outputs = (
        device_workspace is not None
        and reusable_reduction is not None
        and isinstance(batch, PackedParametricProgram)
        and (label_maxima.ndim == 2)
        and (label_maxima.device.type == "cuda")
        and (0 < batch.maximum_group_labels <= 65536)
    )
    group_maxima, group_tokens = _group_label_maxima(
        label_maxima,
        label_tokens,
        batch,
        output_maxima=device_workspace.group_maxima if reusable_group_outputs else None,
        output_tokens=device_workspace.group_tokens if reusable_group_outputs else None,
    )
    if log_scores and group_maxima.dtype != torch.float64:
        group_maxima = group_maxima.to(dtype=torch.float64)
    applications = executor._cooperative_beta_cache.layout
    cell_count = int(executor.layout.cell_coordinates.shape[0])
    persistent_geometry = (
        work.is_cuda
        and log_scores
        and (applications is not None)
        and (0 < cell_count <= GLOBAL_VITERBI_MAX_CELLS)
        and (applications.source_cells.numel() <= NATIVE_LAYOUT_MAX_BYTES // 12)
        and (getattr(applications, "target_offsets", None) is not None)
        and (applications.resident_bytes <= NATIVE_LAYOUT_MAX_BYTES)
        and (work.shape[1] <= (torch.iinfo(torch.long).max - 1) // cell_count)
        and group_maxima.is_contiguous()
        and group_tokens.is_contiguous()
    )
    persistent = False
    if persistent_geometry:
        from ....native.cooperative_beta import (
            persistent_log_viterbi_available,
            run_persistent_log_viterbi_fused,
        )

        persistent = persistent_log_viterbi_available()
    state = _initialize_viterbi_state(
        executor,
        work,
        workspace=device_workspace,
        initialize=not persistent,
    )
    if persistent:
        witness = (
            torch.empty((int(work.shape[0]),), dtype=torch.long, device=work.device)
            if output_tokens is None
            else output_tokens
        )
        status = (
            torch.empty((), dtype=torch.int32, device=work.device)
            if device_status is None
            else device_status
        )
        run_persistent_log_viterbi_fused(
            state.viterbi,
            state.back_token,
            state.back_cell,
            state.native_prefix_rank,
            group_maxima,
            group_tokens,
            applications.source_cells,
            applications.target_cells,
            applications.application_groups,
            int(work.shape[1]),
            applications.target_offsets,
            state.terminal,
            validation.validity,
            status,
            witness,
            executor.start_cell,
        )
        if device_status is None:
            outcome = int(status.item())
            if outcome == -3:
                validation.assert_valid()
                raise ValueError("invalid Viterbi layout or non-finite solver score")
            if outcome == -1:
                raise NoAcceptingPathError("parametric kernel has no finite Viterbi witness")
            if outcome == 0:
                raise RuntimeError("parametric Viterbi backpointer is incomplete")
            if outcome != 1:
                raise RuntimeError(f"unexpected parametric Viterbi status: {outcome}")
        return ParametricViterbiResult(viterbi_tokens=witness)
    ordered_prefix_rank_fast_path = _ordered_prefix_rank_active_cells_applicable(
        executor, work, cell_count=state.cell_count
    )
    sentinel = torch.iinfo(torch.long).max
    prefix_rank_bound = 0
    prefix_rank_active_cells = (
        executor._semantic_prefix_rank_active_cells(int(work.shape[0]))
        if ordered_prefix_rank_fast_path
        else None
    )
    for position in range(work.shape[0]):
        back_prefix_rank = (
            torch.empty((state.viterbi.shape[1],), dtype=torch.long, device=work.device)
            if executor.program is not None
            else torch.full(
                (state.viterbi.shape[1],),
                sentinel,
                dtype=torch.long,
                device=work.device,
            )
        )
        back_key = (
            state.back_token[position + 1] if executor.program is not None else None
        )
        maxima = group_maxima[position]
        tokens = group_tokens[position]
        if executor.program is not None:
            from ...triton import parametric_forward

            packed_ties = (
                parametric_forward.can_pack_viterbi_ties(
                    maximum_prefix_rank=prefix_rank_bound,
                    vocabulary_size=int(work.shape[1]),
                    tie_cell_count=int(state.viterbi.shape[1]),
                )
            )
            parametric_forward.viterbi_step(
                executor.program,
                executor.layout,
                state.viterbi[position],
                state.viterbi[position + 1],
                maxima,
                log_weights=log_scores,
            )
            assert back_key is not None
            tie_accumulator = (
                parametric_forward.viterbi_packed_tie_accumulate
                if packed_ties
                else parametric_forward.viterbi_tie_accumulate
            )
            tie_accumulator(
                executor.program,
                executor.layout,
                state.viterbi[position],
                state.viterbi[position + 1],
                state.prefix_rank,
                back_key,
                maxima,
                tokens,
                vocabulary_size=int(work.shape[1]),
                maximum_prefix_rank=prefix_rank_bound,
                tie_cell_count=int(state.viterbi.shape[1]),
                source_cell_offset=0,
                log_weights=log_scores,
            )
            if not packed_ties:
                assert back_key is not None
                parametric_forward.viterbi_tie_source_accumulate(
                    executor.program,
                    executor.layout,
                    state.viterbi[position],
                    state.viterbi[position + 1],
                    state.prefix_rank,
                    back_key,
                    state.back_cell[position + 1],
                    maxima,
                    tokens,
                    vocabulary_size=int(work.shape[1]),
                    tie_cell_count=int(state.viterbi.shape[1]),
                    source_cell_offset=0,
                    log_weights=log_scores,
                )
            assert back_key is not None
            if packed_ties:
                parametric_forward.decode_viterbi_packed_ties(
                    back_key,
                    back_prefix_rank,
                    state.back_token[position + 1],
                    state.back_cell[position + 1],
                    vocabulary_size=int(work.shape[1]),
                    tie_cell_count=int(state.viterbi.shape[1]),
                )
            else:
                parametric_forward.decode_viterbi_ties(
                    back_key,
                    back_prefix_rank,
                    state.back_token[position + 1],
                    state.back_cell[position + 1],
                    vocabulary_size=int(work.shape[1]),
                )
        else:
            applications = executor.applications
            if applications is None:
                raise RuntimeError("pair executor has no applications")
            edge_maxima = maxima.index_select(0, applications.application_group)
            edge_tokens = tokens.index_select(0, applications.application_group)
            source = applications.source_cell
            target = applications.target_cell
            edge_scores = edge_maxima if log_scores else torch.log(edge_maxima)
            candidates = (
                state.viterbi[position].index_select(0, source) + edge_scores
            )
            update_parametric_viterbi(
                target_scores=state.viterbi[position + 1],
                target_back_token=state.back_token[position + 1],
                target_back_cell=state.back_cell[position + 1],
                target_back_prefix_rank=back_prefix_rank,
                target_cells=target,
                candidates=candidates,
                tokens=edge_tokens,
                source_cells=source,
                source_prefix_ranks=state.prefix_rank.index_select(0, source),
            )
        if work.device.type == "cuda":
            maximum_source_prefix_rank = prefix_rank_bound
            compress, prefix_rank_bound = advance_prefix_rank_bound(
                prefix_rank_bound,
                vocabulary_size=int(work.shape[1]),
                rank_count=int(state.prefix_rank.numel()),
                tie_cell_count=int(state.prefix_rank.numel()),
                has_next=position + 1 < work.shape[0],
            )
            active_rank_cells = (
                prefix_rank_active_cells[position]
                if compress and prefix_rank_active_cells is not None
                else None
            )
            rank_viterbi_prefixes(
                source_prefix_rank=state.prefix_rank,
                target_scores=state.viterbi[position + 1],
                target_back_token=state.back_token[position + 1],
                target_back_cell=state.back_cell[position + 1],
                vocabulary_size=int(work.shape[1]),
                output=state.prefix_rank,
                target_back_prefix_rank=back_prefix_rank,
                active_cells=active_rank_cells,
                maximum_source_prefix_rank=maximum_source_prefix_rank
                if active_rank_cells is not None
                else None,
                preserve_inactive_output=active_rank_cells is not None,
                compress=compress,
            )
        else:
            state.prefix_rank.copy_(
                rank_viterbi_prefixes(
                    source_prefix_rank=state.prefix_rank,
                    target_scores=state.viterbi[position + 1],
                    target_back_token=state.back_token[position + 1],
                    target_back_cell=state.back_cell[position + 1],
                    vocabulary_size=int(work.shape[1]),
                )
            )
    ordinary_witness = _finish_viterbi_only(
        state,
        validation,
        defer_cuda_validation=device_status is not None,
        deferred_status=device_status,
        output_tokens=output_tokens,
        vocabulary_size=int(work.shape[1]),
    )
    return ParametricViterbiResult(viterbi_tokens=ordinary_witness)


def _run_prepared_pairs(
    executor: ParametricKernelExecutor,
    work: Tensor,
    *,
    materialize_marginals: bool = True,
    marginal_query_tokens: Tensor | None = None,
) -> ParametricKernelChainResult:
    reduction = executor.reduction
    applications = executor.applications
    if applications is None:
        raise RuntimeError("pair backend requires materialized applications")
    validation = (
        ProbabilityValidationCertificate.issue_deferred(work)
        if work.device.type == "cuda"
        else ProbabilityValidationCertificate.issue(work)
    )
    label_sums, label_maxima, label_tokens = reduce_parametric_labels(
        reduction, work, validation=validation
    )
    position_group_sums, position_group_maxima, position_group_tokens = (
        _group_label_values(label_sums, label_maxima, label_tokens, applications)
    )
    state = _initialize_semiring_state(executor, work)
    sentinel = torch.iinfo(torch.long).max
    for position in range(work.shape[0]):
        back_prefix_rank = torch.full(
            (state.viterbi.shape[1],), sentinel, dtype=torch.long, device=work.device
        )
        group_sums = position_group_sums[position]
        group_maxima = position_group_maxima[position]
        group_tokens = position_group_tokens[position]
        weights = group_sums.index_select(0, applications.application_group)
        maxima = group_maxima.index_select(0, applications.application_group)
        tokens = group_tokens.index_select(0, applications.application_group)
        source = applications.source_cell
        target = applications.target_cell
        state.alpha[position + 1].index_add_(
            0, target, state.alpha[position].index_select(0, source) * weights
        )
        candidates = state.viterbi[position].index_select(0, source) + torch.log(
            maxima
        )
        update_parametric_viterbi(
            target_scores=state.viterbi[position + 1],
            target_back_token=state.back_token[position + 1],
            target_back_cell=state.back_cell[position + 1],
            target_back_prefix_rank=back_prefix_rank,
            target_cells=target,
            candidates=candidates,
            tokens=tokens,
            source_cells=source,
            source_prefix_ranks=state.prefix_rank.index_select(0, source),
        )
        state.prefix_rank.copy_(
            rank_viterbi_prefixes(
                source_prefix_rank=state.prefix_rank,
                target_scores=state.viterbi[position + 1],
                target_back_token=state.back_token[position + 1],
                target_back_cell=state.back_cell[position + 1],
                vocabulary_size=int(work.shape[1]),
            )
        )
    ordinary_witness = _finish_viterbi_only(state, validation)
    witness = ordinary_witness
    alpha = state.alpha
    terminal = state.terminal
    cell_count = state.cell_count
    del state
    result = _finish_semiring(
        executor,
        work,
        cell_count=cell_count,
        terminal=terminal,
        alpha=alpha,
        witness=witness,
        label_sums=label_sums,
        validation=validation,
        group_sums=position_group_sums,
        materialize_marginals=materialize_marginals,
        marginal_query_tokens=marginal_query_tokens,
    )
    return result


def _run_prepared_program(
    executor: ParametricKernelExecutor,
    work: Tensor,
    *,
    materialize_marginals: bool = True,
    marginal_query_tokens: Tensor | None = None,
    defer_cuda_validation: bool = False,
) -> ParametricKernelChainResult:
    """Run CUDA semirings while interpreting packed edge programs directly."""
    from ...triton import parametric_forward

    layout = executor.layout
    reduction = executor.reduction
    program = executor.program
    if program is None:
        raise RuntimeError("direct backend requires a packed program")
    validation = (
        ProbabilityValidationCertificate.issue_deferred(work)
        if work.device.type == "cuda"
        else ProbabilityValidationCertificate.issue(work)
    )
    reduction_exception_status = (
        torch.zeros((), dtype=torch.int32, device=work.device)
        if defer_cuda_validation
        else None
    )
    label_sums, label_maxima, label_tokens = reduce_parametric_labels(
        reduction,
        work,
        validation=validation,
        deferred_exception_status=reduction_exception_status,
    )
    position_group_sums, position_group_maxima, position_group_tokens = (
        _group_label_values(label_sums, label_maxima, label_tokens, program)
    )
    state = _initialize_semiring_state(executor, work)
    cooperative_alpha = _try_cooperative_parametric_alpha(
        executor,
        work,
        position_group_sums,
        state.alpha,
        viterbi=state.viterbi,
        position_group_maxima=position_group_maxima,
    )
    prefix_rank_bound = 0
    ordered_prefix_rank_fast_path = _ordered_prefix_rank_active_cells_applicable(
        executor, work, cell_count=state.cell_count
    )
    prefix_rank_active_cells = (
        executor._semantic_prefix_rank_active_cells(int(work.shape[0]))
        if ordered_prefix_rank_fast_path
        else None
    )
    for position in range(work.shape[0]):
        back_prefix_rank = torch.empty(
            (state.viterbi.shape[1],), dtype=torch.long, device=work.device
        )
        back_key = state.back_token[position + 1]
        group_sums = position_group_sums[position]
        group_maxima = position_group_maxima[position]
        group_tokens = position_group_tokens[position]
        packed_ties = (
            parametric_forward.can_pack_viterbi_ties(
                maximum_prefix_rank=prefix_rank_bound,
                vocabulary_size=int(work.shape[1]),
                tie_cell_count=int(state.viterbi.shape[1]),
            )
        )
        if not cooperative_alpha:
            parametric_forward.alpha_viterbi_step(
                program,
                layout,
                state.alpha[position],
                state.viterbi[position],
                state.alpha[position + 1],
                state.viterbi[position + 1],
                group_sums,
                group_maxima,
            )
        tie_accumulator = (
            parametric_forward.viterbi_packed_tie_accumulate
            if packed_ties
            else parametric_forward.viterbi_tie_accumulate
        )
        tie_accumulator(
            program,
            layout,
            state.viterbi[position],
            state.viterbi[position + 1],
            state.prefix_rank,
            back_key,
            group_maxima,
            group_tokens,
            vocabulary_size=int(work.shape[1]),
            maximum_prefix_rank=prefix_rank_bound,
            tie_cell_count=int(state.viterbi.shape[1]),
            source_cell_offset=0,
        )
        if not packed_ties:
            parametric_forward.viterbi_tie_source_accumulate(
                program,
                layout,
                state.viterbi[position],
                state.viterbi[position + 1],
                state.prefix_rank,
                back_key,
                state.back_cell[position + 1],
                group_maxima,
                group_tokens,
                vocabulary_size=int(work.shape[1]),
                tie_cell_count=int(state.viterbi.shape[1]),
                source_cell_offset=0,
            )
        if packed_ties:
            parametric_forward.decode_viterbi_packed_ties(
                back_key,
                back_prefix_rank,
                state.back_token[position + 1],
                state.back_cell[position + 1],
                vocabulary_size=int(work.shape[1]),
                tie_cell_count=int(state.viterbi.shape[1]),
            )
        else:
            parametric_forward.decode_viterbi_ties(
                back_key,
                back_prefix_rank,
                state.back_token[position + 1],
                state.back_cell[position + 1],
                vocabulary_size=int(work.shape[1]),
            )
        maximum_source_prefix_rank = prefix_rank_bound
        compress, prefix_rank_bound = advance_prefix_rank_bound(
            prefix_rank_bound,
            vocabulary_size=int(work.shape[1]),
            rank_count=int(state.prefix_rank.numel()),
            tie_cell_count=int(state.prefix_rank.numel()),
            has_next=position + 1 < work.shape[0],
        )
        active_rank_cells = (
            prefix_rank_active_cells[position]
            if compress and prefix_rank_active_cells is not None
            else None
        )
        preserve_inactive_ranks = active_rank_cells is not None
        rank_viterbi_prefixes(
            source_prefix_rank=state.prefix_rank,
            target_scores=state.viterbi[position + 1],
            target_back_token=state.back_token[position + 1],
            target_back_cell=state.back_cell[position + 1],
            vocabulary_size=int(work.shape[1]),
            output=state.prefix_rank,
            target_back_prefix_rank=back_prefix_rank,
            active_cells=active_rank_cells,
            maximum_source_prefix_rank=maximum_source_prefix_rank
            if preserve_inactive_ranks
            else None,
            preserve_inactive_output=preserve_inactive_ranks,
            compress=compress,
        )
    deferred_status = (
        torch.empty((), dtype=torch.int32, device=work.device)
        if defer_cuda_validation
        else None
    )
    witness = _finish_viterbi_only(
        state,
        validation,
        defer_cuda_validation=defer_cuda_validation,
        deferred_status=deferred_status,
    )
    alpha = state.alpha
    terminal = state.terminal
    cell_count = state.cell_count
    del state
    result = _finish_semiring(
        executor,
        work,
        cell_count=cell_count,
        terminal=terminal,
        alpha=alpha,
        witness=witness,
        label_sums=label_sums,
        validation=validation,
        group_sums=position_group_sums,
        materialize_marginals=materialize_marginals,
        marginal_query_tokens=marginal_query_tokens,
        defer_cuda_validation=defer_cuda_validation,
    )
    if defer_cuda_validation:
        assert deferred_status is not None
        assert reduction_exception_status is not None
        deferred_status.copy_(
            torch.where(
                reduction_exception_status == 0,
                deferred_status,
                torch.full_like(deferred_status, -5),
            )
        )
        result = replace(result, cuda_graph_validation_status=deferred_status)
        if result.marginal_query_invalid is not None:
            deferred_status.copy_(torch.where((result.marginal_query_invalid != 0) & (deferred_status == 1),
                                               torch.full_like(deferred_status, -3), deferred_status))
    return result


def _cuda_graph_enabled() -> bool:
    raw = os.environ.get("FA_DECODE_PARAMETRIC_CUDA_GRAPH", "1").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError("FA_DECODE_PARAMETRIC_CUDA_GRAPH must be a boolean")


def _deferred_normal_validation_enabled() -> bool:
    """Allow one end-of-chain sync instead of a reduction-time sync."""

    raw = (
        os.environ.get("FA_DECODE_PARAMETRIC_DEFER_NORMAL_VALIDATION", "1")
        .strip()
        .lower()
    )
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError("FA_DECODE_PARAMETRIC_DEFER_NORMAL_VALIDATION must be a boolean")


def _cuda_graph_max_bytes() -> int:
    raw = os.environ.get("FA_DECODE_PARAMETRIC_CUDA_GRAPH_MAX_MIB", "256")
    try:
        mib = int(raw)
    except ValueError as exc:
        raise ValueError(
            "FA_DECODE_PARAMETRIC_CUDA_GRAPH_MAX_MIB must be an integer"
        ) from exc
    if mib <= 0:
        raise ValueError("FA_DECODE_PARAMETRIC_CUDA_GRAPH_MAX_MIB must be positive")
    return mib * 1024 * 1024


def _cuda_graph_min_consecutive_uses() -> int:
    """Capture a stable resident execution signature after one eager solve.

    The first use provides the required eager Triton/JIT execution and records
    the exact signature.  The second consecutive use captures and replays that
    signature.  A larger deployment-specific threshold remains available via
    the environment override.
    """

    raw = os.environ.get("FA_DECODE_PARAMETRIC_CUDA_GRAPH_MIN_USES", "2")
    try:
        uses = int(raw)
    except ValueError as exc:
        raise ValueError(
            "FA_DECODE_PARAMETRIC_CUDA_GRAPH_MIN_USES must be an integer"
        ) from exc
    if uses < 2:
        raise ValueError("FA_DECODE_PARAMETRIC_CUDA_GRAPH_MIN_USES must be at least 2")
    return uses


def _cuda_graph_strict() -> bool:
    """Expose capture failures in tests without weakening serving fallback."""

    raw = os.environ.get("FA_DECODE_PARAMETRIC_CUDA_GRAPH_STRICT", "0")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _cuda_graph_device_state(device: torch.device) -> _CudaGraphDeviceState:
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (device.type, index)
    with _CUDA_GRAPH_STATES_LOCK:
        state = _CUDA_GRAPH_STATES.get(key)
        if state is None:
            state = _CudaGraphDeviceState(torch.device(device.type, index))
            _CUDA_GRAPH_STATES[key] = state
        return state


def _cuda_graph_signature(
    executor: ParametricKernelExecutor,
    work: Tensor,
    marginal_query_tokens: Tensor | None = None,
) -> tuple[Any, ...]:
    program = executor.program
    if program is None:
        raise RuntimeError("CUDA Graph execution requires a packed program")
    return (
        id(program),
        id(executor.layout),
        int(executor.start_cell),
        int(executor.terminal.data_ptr()),
        tuple(work.shape),
        str(work.dtype),
        None if marginal_query_tokens is None else (tuple(marginal_query_tokens.shape), str(marginal_query_tokens.dtype)),
    )


def _estimate_cuda_graph_workspace_bytes(
    executor: ParametricKernelExecutor,
    work: Tensor,
) -> int:
    """Conservatively gate graph pooling before any capture allocation."""

    length, vocabulary_size = map(int, work.shape)
    cell_count = int(executor.layout.cell_coordinates.shape[0])
    label_count = int(executor.reduction.ordinary_label_count) + int(
        executor.reduction.special_token_ids.numel()
    )
    edge_count = 0 if executor.program is None else int(executor.program.edge_count)
    # Work, validation/reduction temporaries, and materialized marginals.
    vocabulary_workspace = 4 * length * vocabulary_size * 8
    # Alpha, Viterbi, two backpointer grids, beta, plus graph-owned scratch.
    semiring_workspace = 7 * (length + 1) * cell_count * 8
    reduction_workspace = length * (3 * label_count + 4 * edge_count) * 8
    return vocabulary_workspace + semiring_workspace + reduction_workspace


def _normal_prepared_program(
    executor: ParametricKernelExecutor,
    work: Tensor,
    *,
    materialize_marginals: bool = True,
    marginal_query_tokens: Tensor | None = None,
    graph_mode: str = "disabled",
) -> ParametricKernelChainResult:
    defer_validation = bool(
        work.device.type == "cuda"
        and _deferred_normal_validation_enabled()
        and (marginal_query_tokens is None or _device_queries_enabled(work.device))
    )
    result = _run_prepared_program(
        executor,
        work,
        materialize_marginals=materialize_marginals,
        marginal_query_tokens=marginal_query_tokens,
        defer_cuda_validation=defer_validation,
    )
    if not isinstance(result, ParametricKernelChainResult):
        raise TypeError("full semiring execution returned a Viterbi-only result")
    if defer_validation:
        status = result.cuda_graph_validation_status
        if status is None:
            raise RuntimeError("deferred normal execution lost validation status")
        outcome = int(status.item())
        if outcome == -5:
            return _normal_prepared_program_exact(
                executor,
                work,
                materialize_marginals=materialize_marginals,
                marginal_query_tokens=marginal_query_tokens,
                graph_mode="exact_reduction_fallback",
            )
        if outcome == -3:
            raise ValueError("invalid probabilities or non-finite solver result")
        if outcome == -2:
            raise NoAcceptingPathError("parametric kernel has zero probability mass")
        if outcome == -1:
            raise NoAcceptingPathError("parametric kernel has no finite Viterbi witness")
        if outcome == 0:
            raise RuntimeError("parametric Viterbi backpointer is incomplete")
        if outcome != 1:
            raise RuntimeError(f"unexpected parametric Viterbi status: {outcome}")
        log_mass = float(result.log_partition.item())
        if log_mass == -math.inf:
            raise NoAcceptingPathError("parametric kernel has zero probability mass")
        if not math.isfinite(log_mass):
            raise ValueError("parametric kernel produced an invalid log partition")
        result = replace(result, cuda_graph_validation_status=None)
    return replace(result, cuda_graph_mode=graph_mode)


def _normal_prepared_program_exact(
    executor: ParametricKernelExecutor,
    work: Tensor,
    *,
    materialize_marginals: bool = True,
    marginal_query_tokens: Tensor | None = None,
    graph_mode: str = "disabled",
) -> ParametricKernelChainResult:
    result = _run_prepared_program(
        executor,
        work,
        materialize_marginals=materialize_marginals,
        marginal_query_tokens=marginal_query_tokens,
    )
    if not isinstance(result, ParametricKernelChainResult):
        raise TypeError("full semiring execution returned a Viterbi-only result")
    return replace(result, cuda_graph_mode=graph_mode)


def _validate_and_clone_cuda_graph_result(
    slot: _CudaGraphSlot,
    *,
    mode: str,
) -> ParametricKernelChainResult:
    result = slot.static_result
    status = result.cuda_graph_validation_status
    if status is None:
        raise RuntimeError("captured semiring result has no validation status")
    if result.token_marginals is None and result.queried_token_marginals is None:
        raise RuntimeError("captured full semiring lost posterior outputs")
    # Queue all copies before the one status synchronization.  The exclusive
    # lease is released only after these immutable caller-owned outputs exist.
    cloned = replace(
        result,
        alpha=result.alpha.clone(),
        beta=result.beta.clone(),
        log_partition=result.log_partition.clone(),
        viterbi_tokens=result.viterbi_tokens.clone(),
        token_marginals=None if result.token_marginals is None else result.token_marginals.clone(),
        queried_token_ids=None if result.queried_token_ids is None else result.queried_token_ids.clone(),
        queried_token_marginals=None if result.queried_token_marginals is None else result.queried_token_marginals.clone(),
        marginal_query_invalid=None,
        cuda_graph_mode=mode,
        cuda_graph_workspace_bytes=slot.workspace_bytes,
        cuda_graph_validation_status=None,
    )
    outcome = int(status.item())
    if outcome == -5:
        raise _CudaGraphExactFallback(
            "captured reduction requires the exact cancellation fallback"
        )
    if outcome == -3:
        raise ValueError("invalid probabilities or non-finite solver result")
    if outcome == -2:
        raise NoAcceptingPathError("parametric kernel has zero probability mass")
    if outcome == -1:
        raise NoAcceptingPathError("parametric kernel has no finite Viterbi witness")
    if outcome == 0:
        raise RuntimeError("parametric Viterbi backpointer is incomplete")
    if outcome != 1:
        raise RuntimeError(f"unexpected parametric Viterbi status: {outcome}")
    log_mass = float(result.log_partition.item())
    if log_mass == -math.inf:
        raise NoAcceptingPathError("parametric kernel has zero probability mass")
    if not math.isfinite(log_mass):
        raise ValueError("parametric kernel produced an invalid log partition")
    return cloned


def _replay_cuda_graph_slot(
    slot: _CudaGraphSlot,
    work: Tensor,
    *,
    mode: str,
    marginal_query_tokens: Tensor | None = None,
) -> ParametricKernelChainResult:
    current = torch.cuda.current_stream(work.device)
    stream = slot.graph_stream
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        slot.static_work.copy_(work)
        if slot.static_queries is not None:
            slot.static_queries.copy_(marginal_query_tokens)
        slot.graph.replay()
        result = _validate_and_clone_cuda_graph_result(slot, mode=mode)
    current.wait_stream(stream)
    return result


def _capture_cuda_graph_slot(
    executor: ParametricKernelExecutor,
    work: Tensor,
    *,
    signature: tuple[Any, ...],
    maximum_bytes: int,
    marginal_query_tokens: Tensor | None = None,
) -> _CudaGraphSlot:
    device = work.device
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    capture_stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    capture_stream.wait_stream(current)
    with torch.cuda.stream(capture_stream):
        static_work = work.clone()
        static_queries = None if marginal_query_tokens is None else marginal_query_tokens.clone()
    capture_stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with capture_cuda_graph(graph, stream=capture_stream):
        captured = _run_prepared_program(
            executor,
            static_work,
            marginal_query_tokens=static_queries,
            defer_cuda_validation=True,
        )
    if not isinstance(captured, ParametricKernelChainResult):
        raise TypeError("captured full semiring returned a Viterbi-only result")
    after = torch.cuda.memory_allocated(device)
    workspace_bytes = max(1, after - before)
    if workspace_bytes > maximum_bytes:
        raise _CudaGraphCaptureUnavailable(
            "captured parametric CUDA Graph exceeded its workspace budget: "
            f"{workspace_bytes} > {maximum_bytes}"
        )
    return _CudaGraphSlot(
        signature=signature,
        graph=graph,
        static_work=static_work,
        static_result=captured,
        workspace_bytes=workspace_bytes,
        executor=executor,
        graph_stream=capture_stream,
        static_queries=static_queries,
    )


def _run_prepared_program_cuda_graph(
    executor: ParametricKernelExecutor,
    work: Tensor,
    *,
    marginal_query_tokens: Tensor | None,
) -> ParametricKernelChainResult:
    if marginal_query_tokens is not None:
        if marginal_query_tokens.ndim != 2 or marginal_query_tokens.shape[0] != work.shape[0]:
            raise ValueError("additional marginal query tokens must have shape [length, queries]")
        if marginal_query_tokens.device != work.device:
            raise ValueError("marginal query tokens and probabilities must share a device")
    graph_eligible = (
        work.device.type == "cuda"
        and _cuda_graph_enabled()
        and (getattr(executor, "_device_bindings", None) is None)
        and (not torch.cuda.is_current_stream_capturing())
        and (marginal_query_tokens is None or _device_queries_enabled(work.device))
    )
    if not graph_eligible:
        return _normal_prepared_program(
            executor,
            work,
            marginal_query_tokens=marginal_query_tokens,
        )
    signature = _cuda_graph_signature(executor, work, marginal_query_tokens)
    maximum_bytes = _cuda_graph_max_bytes()
    minimum_uses = _cuda_graph_min_consecutive_uses()
    estimate = _estimate_cuda_graph_workspace_bytes(executor, work)
    if estimate > maximum_bytes:
        return _normal_prepared_program(
            executor, work, marginal_query_tokens=marginal_query_tokens, graph_mode="oversize_fallback"
        )
    device_state = _cuda_graph_device_state(work.device)
    if not device_state.lock.acquire(blocking=False):
        return _normal_prepared_program(
            executor, work, marginal_query_tokens=marginal_query_tokens, graph_mode="busy_fallback"
        )
    try:
        slot = device_state.slot
        if slot is not None and slot.signature == signature:
            device_state.retained.touch(signature, device_state)
            try:
                return _replay_cuda_graph_slot(
                    slot, work, mode="replay", marginal_query_tokens=marginal_query_tokens
                )
            except _CudaGraphExactFallback:
                return _normal_prepared_program(
                    executor,
                    work,
                    marginal_query_tokens=marginal_query_tokens,
                    graph_mode="exact_reduction_fallback",
                )
        if signature in device_state.unsupported:
            return _normal_prepared_program(
                executor, work, marginal_query_tokens=marginal_query_tokens, graph_mode="unsupported_fallback"
            )
        if device_state.candidate_signature == signature:
            device_state.candidate_consecutive_uses += 1
        else:
            device_state.candidate_signature = signature
            device_state.candidate_consecutive_uses = 1
        if device_state.candidate_consecutive_uses < minimum_uses:
            return _normal_prepared_program(
                executor, work, marginal_query_tokens=marginal_query_tokens, graph_mode="reuse_observation"
            )
        # Drop BOTH references before allocating the replacement. Retirement
        # waits only for this slot's stream and preserves returned output clones.
        slot = None
        device_state.retained.clear()
        if device_state.slot is not None:
            device_state.slot.graph_stream.synchronize()
            device_state.slot = None
        budget = device_state.retained.budget
        admitted = (budget.admit(work.device, estimate) if budget is not None else
                    torch.cuda.mem_get_info(work.device)[0] >= estimate)
        if not admitted:
            return _normal_prepared_program(executor, work, marginal_query_tokens=marginal_query_tokens,
                                            graph_mode="memory_fallback")
        capture_failure = None
        try:
            slot = _capture_cuda_graph_slot(
                executor,
                work,
                signature=signature,
                maximum_bytes=maximum_bytes,
                marginal_query_tokens=marginal_query_tokens,
            )
            device_state.slot = slot
            device_state.retained.put(signature, slot, {('legacy_graph', id(slot)): slot.workspace_bytes}, device_state)
            device_state.candidate_signature = None
            device_state.candidate_consecutive_uses = 0
        except (_CudaGraphCaptureUnavailable, torch.cuda.OutOfMemoryError) as error:
            device_state.slot = None
            if _cuda_graph_strict():
                raise
            capture_failure = 'oom_fallback' if isinstance(error, torch.cuda.OutOfMemoryError) else 'capture_fallback'
            if capture_failure == 'capture_fallback':
                device_state.unsupported.add(signature)
            device_state.candidate_signature = None
            device_state.candidate_consecutive_uses = 0
            # A traceback can retain the failed graph, its private pool and
            # intermediates throughout eager fallback. Release stopped frames.
            import traceback
            traceback.clear_frames(error.__traceback__)
            if error.__context__ is not None:
                traceback.clear_frames(error.__context__.__traceback__)
        if capture_failure is not None:
            slot = None
            if capture_failure == 'oom_fallback':
                if budget is not None:budget.admit(work.device, estimate)
                with torch.cuda.device(work.device):torch.cuda.empty_cache()
            return _normal_prepared_program(
                executor, work, marginal_query_tokens=marginal_query_tokens, graph_mode=capture_failure
            )
        try:
            return _replay_cuda_graph_slot(
                slot, work, mode="capture_replay", marginal_query_tokens=marginal_query_tokens
            )
        except _CudaGraphExactFallback:
            return _normal_prepared_program(
                executor,
                work,
                marginal_query_tokens=marginal_query_tokens,
                graph_mode="exact_reduction_fallback",
            )
    finally:
        device_state.lock.release()


__all__ = [
    "ParametricExecutorDeviceBindings",
    "ParametricExecutorDeviceTransferPlan",
    "ParametricExecutorDeviceTransferSegment",
    "ParametricExecutorHostPlan",
    "ParametricKernelChainResult",
    "ParametricKernelExecutor",
    "ParametricSemanticViterbiResult",
    "ParametricViterbiResult",
    "prepare_parametric_executor_device_transfer",
    "prepare_parametric_executor_host_plan",
    "resolve_parametric_semiring_runtime",
    "shares_parametric_kernel_geometry",
]
