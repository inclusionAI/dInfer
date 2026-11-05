"""Block-local LLaDA session over nested-choice parametric Kimi kernels."""

from __future__ import annotations
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from logging import getLogger
from time import perf_counter
import os
import torch
from torch import Tensor
from ...algorithms import ConstraintDecodingAlgorithm
from ...native.choice_frontier import NativePlannerRegistryConflictError
from ...native.packed_rows import (
    NativePlannerRuntime,
    NativePlannerTopologyCapacityError,
    PlannerDmaStatus,
    PlannerDmaTicket,
    PlannerTicketStatus,
    create_native_planner_runtime,
)
from ...protocols.kimi.parametric import ParametricKimiState
from ...runtime.torch.probability import LogScoreValidationCertificate
from ...runtime.torch.symbolic.parametric_boolean import (
    check_native_planner_partial_assignment,
    check_partial_assignment,
    launch_native_planner_partial_assignment_device,
    launch_partial_assignment_device,
)
from ...runtime.torch.symbolic.parametric_chain import (
    NonstructuralViterbiDeviceWorkspace,
    ParametricExecutorDeviceBindings,
    ParametricKernelExecutor,
    shares_parametric_kernel_geometry,
)
from ...runtime.torch.symbolic.parametric_reduction import reduction_plan_covers
from ...server.kimi import (
    CompiledParametricKimiKernel,
    KimiExecutorBindAudit,
    KimiExecutorHostPreparation,
    ParametricKimiProgram,
    ParametricKimiServerCache,
)
from .config import LLaDADecodingSettings
from .problem import (
    LLaDABlockProblem,
    _authoritative_token_vector,
    apply_logit_priors,
    canonical_committed_tokens,
    token_vector,
)
from .profile import DEFAULT_LLADA22_PROFILE, LLaDA22Profile
from .replay import (
    ParametricReplay,
    ParametricSemanticPrefix,
    replay_parametric_semantic_prefix,
    replay_parametric_tape,
)
from ...runtime.torch import results as _results
from .result import build_solve_audit
from .solve import solve_parametric_block


@dataclass(frozen=True, slots=True)
class CompiledParametricKimiBlock:
    length: int
    final_block: bool
    session_revision: int
    compiled: CompiledParametricKimiKernel
    start_state: ParametricKimiState
    start_environment_id: int
    terminal_mode: str
    _owner: ParametricKimiBlockSession = field(repr=False, compare=False)

    def accepted_replay(
        self,
        token_ids: Sequence[int],
    ) -> AcceptedParametricBlockReplay | None:
        """Return an accepted replay bound to this exact compiled block."""

        token_ids = tuple(int(t) for t in token_ids)
        replay = self._owner._replay(self, token_ids)
        if replay is None:
            return None
        return AcceptedParametricBlockReplay(block=self, replay=replay, token_ids=token_ids)

    def semantic_prefix(
        self,
        token_ids: Sequence[int],
        *,
        hole_token_ids: frozenset[int],
    ) -> ParametricSemanticPrefix:
        """Recover certain compiler provenance before the first tape hole."""

        return self._owner._semantic_prefix(
            self,
            token_ids,
            hole_token_ids=hole_token_ids,
        )


@dataclass(frozen=True, slots=True)
class AcceptedParametricBlockReplay:
    """Authoritative accepted replay tied to one live compiled block."""

    block: CompiledParametricKimiBlock = field(repr=False, compare=False)
    replay: ParametricReplay
    token_ids: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class TransientExecutorPublication:
    """Process-local proof that one active-block executor owns a slab lease."""

    session: ParametricKimiBlockSession = field(repr=False, compare=False)
    key: tuple[int, bool, str, str]
    executor: ParametricKernelExecutor = field(repr=False, compare=False)
    audit: KimiExecutorBindAudit = field(repr=False, compare=False)
    owner: object = field(repr=False, compare=False)
    compiled: CompiledParametricKimiKernel = field(repr=False, compare=False)


@dataclass(slots=True)
class NativePlannerBlockPublication:
    """One request-owned native planner/DMA ticket for an exact BLOCK."""

    key: tuple[int, int, bool]
    runtime: NativePlannerRuntime = field(repr=False)
    ticket: PlannerDmaTicket = field(repr=False)
    bridge: object = field(repr=False)
    start_state: ParametricKimiState
    start_environment_id: int
    request_identity: int = 0
    release_after_replay: bool = True
    serial_armed: bool = False
    require_semantic: bool = False
    require_sampling: bool = True


@dataclass(frozen=True, slots=True)
class LegalLogPartitionResult:
    """Beta-only legal mass for one fresh-forward block distribution."""

    log_z: Tensor
    elapsed_seconds: float
    layout_seconds: float
    beta_seconds: float


class ParametricKimiBlockSession:
    """Exact multi-block session with independent continuation/choice axes."""

    def __init__(
        self,
        program: ParametricKimiProgram,
        cache: ParametricKimiServerCache,
        *,
        profile: LLaDA22Profile = DEFAULT_LLADA22_PROFILE,
        semiring_runtime: str = "auto",
    ) -> None:
        self.program = program
        self._native_schema = program._native_planner_schema_snapshot
        self.cache = cache
        self.request_cache = cache.request_cache(program)
        if not isinstance(profile, LLaDA22Profile):
            raise TypeError("profile must be LLaDA22Profile")
        self.profile = profile
        if semiring_runtime not in {"auto", "torch", "triton"}:
            raise ValueError("semiring_runtime must be 'auto', 'torch', or 'triton'")
        self.semiring_runtime = semiring_runtime
        self.mask_token_id = profile.mask_token_id
        self.eos_token_id = profile.eos_token_id
        self.pad_token_id = profile.pad_token_id
        self.delete_token_id = profile.delete_token_id
        self.split_token_id = profile.split_token_id
        self._vocabulary = program._service_vocabulary
        if self._vocabulary is None:
            self._vocabulary = program.builder.token_oracle.vocabulary
        coordinates = (
            None
            if self._native_schema is None
            else self._native_schema.protocol_coordinates()
        )
        self._native_metadata_ready = coordinates is not None
        if coordinates is None:
            self._state = self.compiler.start
            self._padding = self.compiler.padding
        else:
            self._state = ParametricKimiState(*coordinates[:2])
            self._padding = ParametricKimiState(*coordinates[2:])
        self._environment_id = 0
        self._revision = 0
        self._complete = False
        self._compiled: dict[tuple[int, int, bool], CompiledParametricKimiBlock] = {}
        # Executor and original bind audit are one publication: they cannot be
        # independently replaced or invalidated during reroot/cleanup.
        self._block_executor_records: dict[
            tuple[int, bool, str, str], tuple[object, KimiExecutorBindAudit]
        ] = {}
        self._native_planner_blocks: dict[
            tuple[int, int, bool], NativePlannerBlockPublication
        ] = {}
        self._native_planner_registry_suffix: tuple[bytes | memoryview, ...] | None = (
            b"",
            b"",
            b"",
            b"",
        )

    def stage_native_planner_block(
        self,
        length: int,
        *,
        final_block: bool,
        device: object,
        request_identity: int,
        release_after_replay: bool = True,
        require_semantic: bool = False,
        require_sampling: bool = True,
    ) -> NativePlannerBlockPublication:
        """Stage one exact BLOCK using only schema-native state and POD identity."""

        if self._complete:
            raise RuntimeError("cannot stage a native planner after completion")
        target_device = torch.device(device)
        if target_device.type != "cuda":
            raise ValueError("native planner DMA requires a CUDA device")
        key = self._revision, length, final_block
        known = self._native_planner_blocks.get(key)
        if known is not None:
            if (
                known.start_state != self._state
                or known.start_environment_id != self._environment_id
                or known.release_after_replay != release_after_replay
                or known.require_semantic != require_semantic
                or known.require_sampling != require_sampling
            ):
                raise RuntimeError("native planner BLOCK identity changed")
            return known
        registry_suffix = (
            self._native_planner_registry_suffix
            if self.request_cache.native_registry is None
            else self.request_cache.native_registry.suffix_buffers()
        )
        if registry_suffix is None:
            raise BufferError("native planner registry provenance is not request-local")
        # MAP/Boolean need no semantic or ordered-sampling payload. Reuse the
        # existing checked growable allocation path instead of retaining two
        # 1-GiB DMA slabs for every entry of the CPU schema cache. This changes
        # allocation seeds only: topology grows before ticket publication.
        membership_only = (
            not require_semantic and not require_sampling
            and os.environ.get("DCONSTRAIN_LLADA_COMPACT_PLANNER", "1") != "0"
        )
        runtime_key = str(target_device) + (":membership" if membership_only else "")
        runtime = self.program._native_planner_runtimes.get(runtime_key)
        if runtime is None:
            with torch.cuda.device(target_device):
                runtime = create_native_planner_runtime(
                    self.program, membership_only=membership_only
                )
            self.program._native_planner_runtimes[runtime_key] = runtime
        if not isinstance(runtime, NativePlannerRuntime):
            raise RuntimeError("native planner runtime changed type")
        suffix_counts = {len(column) // 4 for column in registry_suffix}
        if (
            len(suffix_counts) != 1
            or any(len(column) % 4 for column in registry_suffix)
            or self._environment_id
            >= runtime.schema_registry_count + suffix_counts.pop()
        ):
            self._native_planner_registry_suffix = None
            raise BufferError(
                "native planner start environment lacks request-local provenance"
            )
        runtime.reclaim()
        planner_ticket = runtime.planner.reserve_schema_ticket(
            request_identity=request_identity,
            generation=self._revision + 1,
            start_core=self._state.local_core_id,
            start_continuation=self._state.continuation_id,
            start_environment=self._environment_id,
            horizon=length,
            registry_suffix=registry_suffix,
            terminal_coordinate=(
                (self._padding.local_core_id, self._padding.continuation_id, 0)
                if final_block
                else None
            ),
            require_semantic=require_semantic,
            require_sampling=require_sampling,
        )
        dma_ticket = runtime.dma.stage(planner_ticket)
        status = (
            dma_ticket.arm_on_next_graph_replay()
            if release_after_replay
            else dma_ticket.stage_for_serial()
        )
        if status is not PlannerDmaStatus.STAGED:
            runtime.retire(dma_ticket)
            raise RuntimeError(
                f"native planner DMA stage failed with status {int(status)}"
            )
        try:
            bridge = dma_ticket.native_boolean_bridge()
        except BaseException:
            runtime.retire(dma_ticket)
            raise
        publication = NativePlannerBlockPublication(
            key=key,
            runtime=runtime,
            ticket=dma_ticket,
            bridge=bridge,
            start_state=self._state,
            start_environment_id=self._environment_id,
            request_identity=request_identity,
            release_after_replay=release_after_replay,
            require_semantic=require_semantic,
            require_sampling=require_sampling,
        )
        self._native_planner_blocks[key] = publication
        return publication

    def release_native_planner_block(
        self,
        publication: NativePlannerBlockPublication,
    ) -> None:
        """Invalidate logical ownership and retire after the last CUDA use."""

        known = self._native_planner_blocks.get(publication.key)
        if known is None:
            return
        if known is not publication:
            raise RuntimeError("native planner publication was replaced")
        publication.runtime.retire(publication.ticket)
        self._native_planner_blocks.pop(publication.key)

    def _release_all_native_planner_blocks(self) -> None:
        for publication in tuple(self._native_planner_blocks.values()):
            self.release_native_planner_block(publication)

    @property
    def compiler(self):
        """Request-owned runtime protocol; never a shared dynamic registry."""
        runtime = self.request_cache.runtime_compiler
        return self.program.compiler if runtime is None else runtime

    def _is_prefix(self, state: ParametricKimiState) -> bool:
        if self._native_metadata_ready:
            return bool(self._native_schema.core_flags(state.local_core_id) & 1)
        return self.compiler.core(state).phase == "prefix"

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def complete(self) -> bool:
        return self._complete

    @property
    def can_defer_auto_constraint(self) -> bool:
        """Whether the request is still in optional ordinary Kimi text."""

        if self.program.key.require_tool_call or self._complete or self._environment_id:
            return False
        return self._is_prefix(self._state)

    def compile_block(
        self,
        length: int,
        *,
        final_block: bool,
    ) -> CompiledParametricKimiBlock:
        """Materialize authoritative state/H inside this sample, including H32."""

        if self._complete:
            raise RuntimeError("cannot compile after EOS/PAD completion")
        key = self._revision, length, final_block
        known = self._compiled.get(key)
        if known is not None:
            return known
        compiled = self.request_cache.compile_request_local_exact(
            horizon=length,
            start_state=self._state,
            start_environment_id=self._environment_id,
        )
        self._native_planner_registry_suffix = (
            None
            if self.request_cache.native_registry is None
            else self.request_cache.native_registry.suffix_buffers()
        )
        block = CompiledParametricKimiBlock(
            length=length,
            final_block=final_block,
            session_revision=self._revision,
            compiled=compiled,
            start_state=self._state,
            start_environment_id=self._environment_id,
            terminal_mode="complete" if final_block else "productive",
            _owner=self,
        )
        self._compiled[key] = block
        return block

    def adopt_native_authoritative_block(
        self,
        publication: NativePlannerBlockPublication,
    ) -> CompiledParametricKimiBlock:
        """Adopt the ticket's authoritative reroot without materializing twice."""

        if not isinstance(publication, NativePlannerBlockPublication):
            raise TypeError("publication must be NativePlannerBlockPublication")
        revision, length, final_block = publication.key
        key = revision, length, final_block
        if self._complete or revision != self._revision:
            raise ValueError("native planner publication is stale")
        if self._native_planner_blocks.get(key) is not publication:
            raise ValueError("native planner publication is foreign or retired")
        if (
            publication.start_state != self._state
            or publication.start_environment_id != self._environment_id
        ):
            raise RuntimeError("native planner publication changed session identity")
        known = self._compiled.get(key)
        if known is not None:
            return known

        if not publication.release_after_replay:
            if not publication.serial_armed:
                armed = publication.ticket.arm_now()
                if armed is not PlannerDmaStatus.ARMED:
                    raise RuntimeError(
                        "strict native serial planner failed to arm with "
                        f"status {int(armed)}"
                    )
                publication.serial_armed = True
        else:
            dma_status = publication.ticket.status()
            if dma_status is PlannerDmaStatus.STAGED:
                # Eager/no-Graph never reached the replay release hook. Retire
                # this ticket before running the exact synchronous path once.
                self.release_native_planner_block(publication)
                return self.compile_block(
                    length, final_block=final_block
                )
            if dma_status in {
                PlannerDmaStatus.CANCELED,
                PlannerDmaStatus.ERROR,
                PlannerDmaStatus.CLOSED,
                PlannerDmaStatus.STALE,
            }:
                raise RuntimeError(
                    "native planner publication failed before topology adoption "
                    f"with status {int(dma_status)}"
                )

        try:
            topology = publication.ticket.topology_result(_packed=True)
        except NativePlannerTopologyCapacityError:
            # Unlike executor/transfer oversize, topology oversize has no
            # authoritative rows to adopt. Retire before one request-local
            # exact compilation; malformed/stale publications still fail.
            self.release_native_planner_block(publication)
            return self.compile_block(
                length, final_block=final_block
            )
        expected_generation = self._revision + 1
        if (
            topology.status
            not in {PlannerTicketStatus.READY, PlannerTicketStatus.OVERSIZE}
            or topology.request_identity != publication.request_identity
            or topology.generation != expected_generation
            or topology.start_environment != self._environment_id
            or topology.horizon != length
        ):
            raise RuntimeError("native planner topology publication identity changed")
        try:
            compiled = self.request_cache.compile_request_local_from_native_topology(
                horizon=length,
                start_state=self._state,
                start_environment_id=self._environment_id,
                runtime=publication.runtime,
                topology=topology,
            )
        except NativePlannerRegistryConflictError:
            # Independently planned sessions may assign the same request-local
            # numeric ID to different semantic environments.  Retire this
            # publication before the exact request-local fallback and do not
            # permit later tickets to inherit either session's dynamic IDs.
            self._native_planner_registry_suffix = None
            self.release_native_planner_block(publication)
            return self.compile_block(
                length, final_block=final_block
            )
        self._native_planner_registry_suffix = (
            topology.appended_specs,
            topology.appended_masks,
            topology.appended_parents,
            topology.appended_depths,
        )
        block = CompiledParametricKimiBlock(
            length=length,
            final_block=final_block,
            session_revision=self._revision,
            compiled=compiled,
            start_state=self._state,
            start_environment_id=self._environment_id,
            terminal_mode="complete" if final_block else "productive",
            _owner=self,
        )
        self._compiled[key] = block
        return block

    def try_compile_cached_block(
        self,
        length: int,
        *,
        final_block: bool,
    ) -> CompiledParametricKimiBlock | None:
        """Return an exact cached block without starting topology compilation."""

        if self._complete:
            raise RuntimeError("cannot compile after EOS/PAD completion")
        key = self._revision, length, final_block
        known = self._compiled.get(key)
        if known is not None:
            return known
        return None

    def has_cached_executor_for_block(
        self,
        block: CompiledParametricKimiBlock,
        device: object,
        *,
        execution_plan: str = "full",
    ) -> bool:
        """Probe this sample's exact device residency without a build."""

        self._check_block(block)
        target_device = str(torch.device(device))
        key = block.length, block.final_block, target_device, execution_plan
        record = self._block_executor_records.get(key)
        if record is not None and shares_parametric_kernel_geometry(
            record[0].kernel,
            block.compiled.kernel,
        ):
            return True
        if record is not None:
            self._block_executor_records.pop(key, None)
        return False

    def executor_for_block(
        self,
        block: CompiledParametricKimiBlock,
        device: object,
        *,
        execution_plan: str = "full",
    ) -> object:
        """Build or reuse the active sample's executor until its BLOCK ends."""

        executor, _audit = self._executor_for_block_with_audit(
            block,
            device,
            execution_plan=execution_plan,
        )
        return executor

    def prepare_executor_host_plan_for_block(
        self,
        block: CompiledParametricKimiBlock,
        device: object,
        *,
        execution_plan: str = "full",
        prepare_classifier_block_plan: bool = False,
    ) -> KimiExecutorHostPreparation | None:
        """Prepare only missing CPU geometry before the first solve.

        This method is safe to run beside model forward because it performs no
        tensor creation or device transfer.  Exact session/request
        hits return ``None`` without rebuilding the host plan.
        """

        if self.has_cached_executor_for_block(
            block, device, execution_plan=execution_plan
        ):
            return None
        return self.cache.prepare_executor_host_plan(
            block.compiled,
            device,
            semiring_runtime=self.semiring_runtime,
            execution_plan=execution_plan,
            prepare_classifier_block_plan=prepare_classifier_block_plan,
        )

    def bind_prepared_executor_for_block(
        self,
        block: CompiledParametricKimiBlock,
        device: object,
        preparation: KimiExecutorHostPreparation | None,
        *,
        execution_plan: str = "full",
        device_completion_barrier: Callable[[], None] | None = None,
    ) -> KimiExecutorBindAudit:
        """Authoritatively look up or bind one prepared executor on the caller.

        A supplied completion barrier executes inside a cache miss builder,
        before that executor can become visible through the request cache.  Exact hits do not execute it.
        """

        _executor, audit = self._executor_for_block_with_audit(
            block,
            device,
            execution_plan=execution_plan,
            host_preparation=preparation,
            device_completion_barrier=device_completion_barrier,
        )
        return audit

    def build_transient_executor_for_block(
        self,
        block: CompiledParametricKimiBlock,
        device: object,
        preparation: KimiExecutorHostPreparation,
        device_bindings: ParametricExecutorDeviceBindings,
        *,
        execution_plan: str = "full",
    ) -> tuple[ParametricKernelExecutor, KimiExecutorBindAudit]:
        """Build, but do not publish, one request-scoped slab executor."""

        self._check_block(block)
        padding = (
            self._padding.local_core_id,
            self._padding.continuation_id,
            0,
        )
        return self.cache.build_transient_executor(
            block.compiled,
            device,
            host_preparation=preparation,
            device_bindings=device_bindings,
            terminal_coordinates=(padding,) if block.final_block else None,
            terminal_mode=block.terminal_mode,
            semiring_runtime=self.semiring_runtime,
            execution_plan=execution_plan,
        )

    def publish_transient_executor_for_block(
        self,
        block: CompiledParametricKimiBlock,
        device: object,
        executor: ParametricKernelExecutor,
        audit: KimiExecutorBindAudit,
        *,
        execution_plan: str = "full",
    ) -> TransientExecutorPublication:
        """Publish a completed active-block executor after its CUDA event."""

        self._check_block(block)
        target_device = str(torch.device(device))
        key = block.length, block.final_block, target_device, execution_plan
        if executor.device != torch.device(device):
            raise ValueError("transient executor changed device")
        if executor.execution_plan != execution_plan:
            raise ValueError("transient executor changed execution plan")
        if not shares_parametric_kernel_geometry(
            executor.kernel,
            block.compiled.kernel,
        ):
            raise RuntimeError("transient executor changed geometry generation")
        if audit.cache_scope != "active_block" or audit.cache_retained:
            raise ValueError("transient executor audit changed ownership")
        bindings = getattr(executor, "_device_bindings", None)
        if bindings is None:
            raise ValueError("transient executor has no active slab bindings")
        self._validate_transient_executor_ownership(
            key,
            executor,
            audit,
            bindings.owner,
        )
        known = self._block_executor_records.get(key)
        if known is not None and known[0] is not executor:
            raise RuntimeError("active block already published another executor")
        self._block_executor_records[key] = executor, audit
        return TransientExecutorPublication(
            session=self,
            key=key,
            executor=executor,
            audit=audit,
            owner=bindings.owner,
            compiled=block.compiled,
        )

    @staticmethod
    def _validate_transient_executor_ownership(
        key: tuple[int, bool, str, str],
        executor: ParametricKernelExecutor,
        audit: KimiExecutorBindAudit,
        owner: object,
    ) -> None:
        bindings = getattr(executor, "_device_bindings", None)
        if bindings is None or bindings.owner is not owner:
            raise RuntimeError("transient executor changed slab owner")
        if audit.cache_scope != "active_block":
            raise ValueError("transient executor audit changed ownership scope")
        if audit.cache_hit:
            raise ValueError("transient executor audit changed lookup status")
        if audit.cache_retained:
            raise ValueError("transient executor audit changed retention")
        if audit.cache_miss_reason != "transient_device_slab":
            raise ValueError("transient executor audit changed miss reason")
        if audit.active_slab_storage_id != bindings.storage_id:
            raise ValueError("transient executor audit changed slab storage")
        if audit.active_slab_logical_bytes != bindings.resident_bytes:
            raise ValueError("transient executor audit changed slab byte span")
        if audit.device != key[2] or executor.device != torch.device(key[2]):
            raise ValueError("transient executor audit changed device")
        if audit.execution_plan != key[3] or executor.execution_plan != key[3]:
            raise ValueError("transient executor audit changed execution plan")

    def discard_transient_executor_for_block(
        self,
        publication: TransientExecutorPublication,
    ) -> str:
        """Remove one active-block slab executor before its lease is released."""

        if publication.session is not self:
            raise RuntimeError("transient executor publication changed session")
        record = self._block_executor_records.get(publication.key)
        if record is None:
            return "already_absent"
        known, audit = record
        if known is not publication.executor:
            replacement_bindings = getattr(known, "_device_bindings", None)
            if (
                replacement_bindings is not None
                and replacement_bindings.owner is publication.owner
            ):
                raise RuntimeError(
                    "transient executor publication was replaced on the same slab"
                )
            return "replaced_by_other_owner"
        bindings = getattr(known, "_device_bindings", None)
        if bindings is None or bindings.owner is not publication.owner:
            raise RuntimeError("transient executor publication changed slab owner")
        if known.kernel is not publication.compiled.kernel:
            raise RuntimeError("transient executor changed geometry generation")
        if audit is not publication.audit:
            raise RuntimeError("transient executor publication changed exact audit")
        self._validate_transient_executor_ownership(
            publication.key,
            known,
            audit,
            publication.owner,
        )
        self._block_executor_records.pop(publication.key, None)
        return "removed"

    def _executor_for_block_with_audit(
        self,
        block: CompiledParametricKimiBlock,
        device: object,
        *,
        execution_plan: str = "full",
        host_preparation: KimiExecutorHostPreparation | None = None,
        device_completion_barrier: Callable[[], None] | None = None,
        prepare_native_semantic: bool = False,
    ) -> tuple[object, KimiExecutorBindAudit]:
        """Return an executor plus the exact cache/bind decision."""

        self._check_block(block)
        if prepare_native_semantic and execution_plan != "full":
            raise RuntimeError(
                "native semantic preparation requires weighted full ownership"
            )
        target_device = str(torch.device(device))
        key = block.length, block.final_block, target_device, execution_plan
        record = self._block_executor_records.get(key)
        known, original = (None, None) if record is None else record
        if known is not None and shares_parametric_kernel_geometry(
            known.kernel,
            block.compiled.kernel,
        ):
            has_active_bindings = (
                getattr(known, "_device_bindings", None) is not None
            )
            is_active_block = original.cache_scope == "active_block"
            if has_active_bindings != is_active_block:
                raise RuntimeError(
                    "executor slab ownership disagrees with its cache audit"
                )
            if prepare_native_semantic:
                known.prepare_native_semantic_prefix(block.length)
            return known, replace(
                original,
                cache_scope="active_block" if is_active_block else "session",
                cache_hit=True,
                cache_retained=not is_active_block,
                cache_miss_reason=None,
                evicted_count=0,
                coordinate_host_plan_seconds=0.0,
                coordinate_host_sort_seconds=0.0,
                coordinate_device_bind_seconds=0.0,
                compact_topology_host_index_seconds=0.0,
                reduction_bind_seconds=0.0,
                reduction_host_plan_seconds=0.0,
                reduction_device_bind_seconds=0.0,
                edge_program_bind_seconds=0.0,
                edge_program_host_plan_seconds=0.0,
                edge_program_device_bind_seconds=0.0,
                terminal_bind_seconds=0.0,
                other_device_bind_seconds=0.0,
            )
        if known is not None:
            self._block_executor_records.pop(key, None)
        padding = (
            self._padding.local_core_id,
            self._padding.continuation_id,
            0,
        )
        # A sufficient weighted plan can share its immutable preparation. The
        # Boolean certificate remains a topology-only source when no such plan
        # exists. Never retain views borrowed from a short-lived device slab.
        shared_geometry_executor = None
        if execution_plan != "boolean" and host_preparation is None:
            for source_plan in ("full", "semiring", "viterbi", "boolean"):
                if source_plan == execution_plan or (
                    source_plan != "boolean"
                    and not reduction_plan_covers(source_plan, execution_plan)
                ):
                    continue
                source = self._block_executor_records.get(
                    (block.length, block.final_block, target_device, source_plan)
                )
                if source is None:
                    continue
                candidate, candidate_audit = source
                if (
                    candidate_audit.cache_scope in {"request", "session"}
                    and getattr(candidate, "_device_bindings", None) is None
                    and shares_parametric_kernel_geometry(
                        candidate.kernel, block.compiled.kernel
                    )
                ):
                    shared_geometry_executor = candidate
                    break
        executor, audit = self.request_cache.executor_with_cache_audit(
            block.compiled,
            target_device,
            terminal_coordinates=(padding,) if block.final_block else None,
            terminal_mode=block.terminal_mode,
            semiring_runtime=self.semiring_runtime,
            execution_plan=execution_plan,
            host_preparation=host_preparation,
            shared_geometry_executor=shared_geometry_executor,
            device_completion_barrier=device_completion_barrier,
        )
        if prepare_native_semantic:
            executor.prepare_native_semantic_prefix(block.length)
        self._block_executor_records[key] = executor, audit
        return executor, audit

    @torch.no_grad()
    def _validated_cached_viterbi_executor(
        self,
        block: CompiledParametricKimiBlock,
        device: object,
        *,
        native_semantic: bool = False,
    ) -> ParametricKernelExecutor:
        """Return the exact request-local Viterbi executor without audit churn."""

        self._check_block(block)
        execution_plan = "full" if native_semantic else "viterbi"
        key = block.length, block.final_block, str(torch.device(device)), execution_plan
        record = self._block_executor_records.get(key)
        executor, audit = (None, None) if record is None else record
        if (
            executor is None
            or executor.execution_plan != execution_plan
            or executor.device != torch.device(device)
            or not shares_parametric_kernel_geometry(
                executor.kernel,
                block.compiled.kernel,
            )
        ):
            raise RuntimeError("request-local Viterbi executor changed exact identity")
        bindings = getattr(executor, "_device_bindings", None)
        if bindings is not None:
            if audit.cache_scope != "active_block":
                raise RuntimeError("Viterbi executor changed active BLOCK ownership")
            self._validate_transient_executor_ownership(
                key,
                executor,
                audit,
                bindings.owner,
            )
        elif audit.cache_scope == "active_block":
            raise RuntimeError("Viterbi executor lost its active BLOCK bindings")
        return executor

    @torch.no_grad()
    def _launch_nonstructural_viterbi_device(
        self,
        block: CompiledParametricKimiBlock,
        *,
        logits: Tensor,
        tokens: Tensor,
        status: Tensor,
        scores: Tensor | None = None,
        reserved_token_ids: Tensor | None = None,
        normalizers: Tensor | None = None,
        confidence_scores: Tensor | None = None,
        executor: ParametricKernelExecutor | None = None,
        workspace: NonstructuralViterbiDeviceWorkspace | None = None,
        native_semantic_prefix: object | None = None,
    ) -> tuple[object, Tensor, Tensor]:
        """Serving-owned BLOCK_VITERBI, without a host witness publication.

        Only the no-prior/no-commit/nonstructural controller calls this entry.
        Its status and selected tokens remain device-resident until the common
        TP boundary; structural and public solve_compact retain exact replay.
        """
        self._check_block(block)
        if native_semantic_prefix is not None:
            from ...runtime.torch.symbolic.native_semantic_prefix import (
                validate_native_prefix,
            )

            validate_native_prefix(native_semantic_prefix, block.compiled, logits)
            if (
                executor is None
                or workspace is None
                or scores is None
                or normalizers is None
                or logits.dtype
                not in {
                    torch.float16,
                    torch.bfloat16,
                    torch.float32,
                }
            ):
                raise ValueError(
                    "device semantic launch requires prepared compact BLOCK storage"
                )
        if (
            not logits.is_cuda
            or logits.ndim != 2
            or logits.shape != (block.length, self.profile.vocab_size)
            or not logits.is_floating_point()
            or not logits.is_contiguous()
        ):
            raise ValueError("device Viterbi logits do not match this BLOCK")
        compact_scores = logits.dtype in {
            torch.bfloat16,
            torch.float16,
            torch.float32,
        }
        if not compact_scores and logits.dtype != torch.float64:
            raise TypeError("device Viterbi logits use an unsupported dtype")
        if scores is None:
            scores = torch.empty(
                logits.shape,
                dtype=torch.float32 if compact_scores else logits.dtype,
                device=logits.device,
            )
        workspace_reserved_token_ids = (
            None if workspace is None else workspace.reserved_token_ids
        )
        if workspace_reserved_token_ids is not None:
            if (
                reserved_token_ids is not None
                and reserved_token_ids is not workspace_reserved_token_ids
            ):
                raise RuntimeError("reserved token ids changed workspace owner")
            reserved_token_ids = workspace_reserved_token_ids
        elif reserved_token_ids is None:
            reserved_token_ids = torch.tensor(
                (self.mask_token_id, self.delete_token_id, self.split_token_id),
                dtype=torch.long,
                device=logits.device,
            )
        if normalizers is None:
            normalizers = torch.empty(
                block.length,
                dtype=torch.float32,
                device=logits.device,
            )
        invalid_rows = (
            torch.empty(block.length, dtype=torch.int32, device=logits.device)
            if workspace is None
            else workspace.invalid_rows
        )
        # Public BLOCK_VITERBI keeps DP weights in their original precision,
        # but computes transfer confidence with float32 effective scores and
        # float32 row logsumexp. Do not let FP64 DP change edit thresholds/ties.
        if confidence_scores is None:
            confidence_scores = (
                scores
                if compact_scores
                else torch.empty(
                    logits.shape, dtype=torch.float32, device=logits.device
                )
            )
        if compact_scores and confidence_scores is not scores:
            raise ValueError("compact confidence scores must reuse effective scores")
        transfer_scores = confidence_scores
        expected = (
            (
                "scores",
                scores,
                torch.float32 if compact_scores else torch.float64,
                tuple(logits.shape),
            ),
            ("reserved_tokens", reserved_token_ids, torch.long, (3,)),
            (
                "normalizers",
                normalizers,
                torch.float32,
                (block.length,),
            ),
            ("tokens", tokens, torch.long, (block.length,)),
            ("status", status, torch.int32, ()),
        ) + (
            ()
            if compact_scores
            else (
                (
                    "confidence_scores",
                    transfer_scores,
                    torch.float32,
                    tuple(logits.shape),
                ),
            )
        )
        if any(
            tensor.dtype != dtype
            or tuple(tensor.shape) != shape
            or tensor.device != logits.device
            or not tensor.is_contiguous()
            for _name, tensor, dtype, shape in expected
        ):
            raise ValueError("device Viterbi request workspace is invalid")
        if executor is None:
            executor, _ = self._executor_for_block_with_audit(
                block,
                logits.device,
                execution_plan="viterbi",
            )
        elif executor is not self._validated_cached_viterbi_executor(
            block,
            logits.device,
            native_semantic=native_semantic_prefix is not None,
        ):
            raise RuntimeError("device Viterbi executor changed exact owner")
        named = (("logits", logits), ("invalid_rows", invalid_rows)) + tuple(
            (name, tensor) for name, tensor, _dtype, _shape in expected
        )
        if workspace is not None:
            executor.validate_log_score_viterbi_device_workspace(
                scores,
                status=status,
                tokens=tokens,
                workspace=workspace,
                additional_tensors=(
                    ("logits", logits),
                    ("normalizers", normalizers),
                )
                + (
                    ()
                    if workspace_reserved_token_ids is not None
                    else (("reserved_tokens", reserved_token_ids),)
                )
                + (() if compact_scores else (("confidence_scores", transfer_scores),)),
            )
        else:
            ranges = sorted(
                (
                    tensor.data_ptr(),
                    tensor.data_ptr() + tensor.numel() * tensor.element_size(),
                    name,
                )
                for name, tensor in named
            )
            for previous, current in zip(ranges, ranges[1:], strict=False):
                if previous[1] > current[0]:
                    raise ValueError(
                        "device Viterbi request workspace aliases "
                        f"{previous[2]} and {current[2]}"
                    )
        # Exact specialization of apply_logit_priors: all suffix rows are
        # uncommitted, zero T2T/flip priors, no constrained structural actions.
        if compact_scores:
            from ...native.cooperative_beta import prepare_compact_viterbi_scores

            prepare_compact_viterbi_scores(
                logits,
                scores,
                reserved_token_ids,
                invalid_rows,
            )
        else:
            scores.copy_(logits)
            scores.index_fill_(1, reserved_token_ids, -torch.inf)
            transfer_scores.copy_(scores)
        torch.logsumexp(transfer_scores, dim=-1, out=normalizers)
        if compact_scores:
            validation = (
                LogScoreValidationCertificate.issue_deferred_from_log_normalizers(
                    scores,
                    normalizers,
                    invalid_rows,
                )
            )
        else:
            validation = LogScoreValidationCertificate.issue_deferred(scores)
        if native_semantic_prefix is None:
            chain = executor.run_log_score_viterbi_device(
                scores,
                status=status,
                tokens=tokens,
                workspace=workspace,
                validation=validation,
            )
        else:
            chain = executor.run_native_semantic_prefix_device(
                scores,
                native_prefix=native_semantic_prefix,
                status=status,
                tokens=tokens,
                workspace=workspace,
                validation=validation,
            )
        return chain, transfer_scores, normalizers

    def solve_compact(self, problem: LLaDABlockProblem) -> _results.ParametricPosteriorResult:
        if not isinstance(problem, LLaDABlockProblem):
            raise TypeError("problem must be LLaDABlockProblem")
        override = getattr(type(self), "_solver_override", None)
        if override is not None:
            result = override(self, problem)
            if result is not NotImplemented:
                return result
        block = problem.compiled
        self._check_block(block)
        logits = problem.logits
        if not isinstance(logits, Tensor) or logits.ndim != 2:
            raise ValueError("logits must be a [length, vocabulary] tensor")
        if not logits.is_floating_point():
            raise TypeError("logits must be floating point")
        vocab_size = int(logits.shape[1])
        if vocab_size != self.profile.vocab_size:
            raise ValueError("logits vocabulary does not match the LLaDA profile")
        if tuple(logits.shape) != (block.length, vocab_size):
            raise ValueError("logits length differs from compiled block")
        current = token_vector(
            problem.current_tokens,
            name="current_tokens",
            length=block.length,
            vocab_size=vocab_size,
            device=logits.device,
        )
        if bool(
            ((current == self.delete_token_id) | (current == self.split_token_id)).any()
        ):
            raise ValueError("current_tokens cannot contain DELETE or SPLIT")
        previous = (
            None
            if problem.previous_tokens is None
            else token_vector(
                problem.previous_tokens,
                name="previous_tokens",
                length=block.length,
                vocab_size=vocab_size,
                device=logits.device,
            )
        )
        committed = canonical_committed_tokens(
            problem.committed_tokens, length=block.length, vocab_size=vocab_size
        )
        reserved = {self.mask_token_id, self.delete_token_id, self.split_token_id}
        if any(
            (token_id in reserved for token_id in committed if token_id is not None)
        ):
            raise ValueError("committed_tokens cannot lock a structural control")
        settings = problem.settings
        if settings.algorithm.is_viability_gate:
            raise ValueError(
                "viability-gated algorithms require gate_compact; they are not grammar-token posterior solvers"
            )
        structural_actions = problem.structural_actions
        if structural_actions is not None:
            raise ValueError("constrained solve requires a fixed canvas")
        effective = apply_logit_priors(
            problem,
            current_tokens=current,
            previous_tokens=previous,
            committed_tokens=committed,
            mask_token_id=self.mask_token_id,
            delete_token_id=self.delete_token_id,
            split_token_id=self.split_token_id,
        )
        semantic_row_argmax_certificate_status = "not_requested"
        semantic_row_argmax_seconds = 0.0
        probability_started = perf_counter()
        probability_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        if effective.device.type == "cuda":
            probability_events = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            probability_events[0].record(torch.cuda.current_stream(effective.device))
        map_only = settings.algorithm is ConstraintDecodingAlgorithm.BLOCK_VITERBI
        semantic_local_only = (
            problem.semantic_loss_viterbi and problem.local_confidence_only
        )
        if problem.local_confidence_only and (not problem.semantic_loss_viterbi):
            raise ValueError("local-confidence-only execution requires semantic loss")
        local_confidence_override = problem.local_confidence_override
        if local_confidence_override and settings.algorithm not in {
            ConstraintDecodingAlgorithm.CONSTRAINED_POSTERIOR_SAMPLE
        }:
            raise ValueError(
                "local confidence override requires a posterior or semantic-marginal target"
            )
        if local_confidence_override and semantic_local_only:
            raise ValueError(
                "local confidence override and local-confidence-only are exclusive"
            )
        viterbi_log_scores: Tensor | None = None
        local_log_normalizers: Tensor | None = None
        local_confidence_scores: Tensor | None = None
        if map_only:
            confidence_scores = effective.to(torch.float32)
            local_log_normalizers = torch.logsumexp(confidence_scores, dim=-1)
            viterbi_log_scores = effective
            if any((token_id is not None for token_id in committed)):
                viterbi_log_scores = effective.clone()
                for position, token_id in enumerate(committed):
                    if token_id is None:
                        continue
                    retained = viterbi_log_scores[position, token_id].clone()
                    viterbi_log_scores[position].fill_(float("-inf"))
                    viterbi_log_scores[position, token_id] = retained
            probabilities = None
            weight_device = viterbi_log_scores.device
            execution_plan = "viterbi"
        elif semantic_local_only:
            local_confidence_scores = effective.to(torch.float32)
            local_log_normalizers = torch.logsumexp(local_confidence_scores, dim=-1)
            viterbi_log_scores = effective
            if any((token_id is not None for token_id in committed)):
                viterbi_log_scores = effective.clone()
                for position, token_id in enumerate(committed):
                    if token_id is None:
                        continue
                    retained = viterbi_log_scores[position, token_id].clone()
                    viterbi_log_scores[position].fill_(float("-inf"))
                    viterbi_log_scores[position, token_id] = retained
            probabilities = None
            weight_device = viterbi_log_scores.device
            execution_plan = "full"
        else:
            if local_confidence_override:
                local_confidence_scores = effective.to(torch.float32)
                local_log_normalizers = torch.logsumexp(local_confidence_scores, dim=-1)
            probabilities = torch.log_softmax(
                effective, dim=-1, dtype=torch.float64
            ).exp_()
            for position, token_id in enumerate(committed):
                if token_id is None:
                    continue
                retained = probabilities[position, token_id].clone()
                probabilities[position].zero_()
                probabilities[position, token_id] = retained
            weight_device = probabilities.device
            execution_plan = (
                "full"
                if settings.algorithm
                in {ConstraintDecodingAlgorithm.CONSTRAINED_POSTERIOR_SAMPLE}
                else "semiring"
                if local_confidence_override
                else "full"
            )
        if probability_events is not None:
            probability_events[1].record(torch.cuda.current_stream(effective.device))
            probability_prepare_seconds = 0.0
        else:
            probability_prepare_seconds = perf_counter() - probability_started
        layout_started = perf_counter()
        if problem.native_semantic_prefix is not None:
            from ...runtime.torch.symbolic.native_semantic_prefix import (
                validate_native_prefix,
            )

            validate_native_prefix(
                problem.native_semantic_prefix, block.compiled, effective
            )
            if not problem.native_branch_witness:
                raise RuntimeError(
                    "native prefix requires explicit weighted branch ownership"
                )
        executor, layout_bind_audit = self._executor_for_block_with_audit(
            block,
            weight_device,
            execution_plan=execution_plan,
            prepare_native_semantic=problem.native_semantic_prefix is not None,
        )
        layout_seconds = perf_counter() - layout_started
        layout_bound = not layout_bind_audit.cache_hit
        selection = solve_parametric_block(
            executor,
            probabilities,
            viterbi_log_scores=viterbi_log_scores,
            local_log_normalizers=local_log_normalizers,
            local_confidence_scores=local_confidence_scores,
            local_confidence_only=semantic_local_only,
            local_confidence_override=local_confidence_override,
            current_tokens=current,
            algorithm=settings.algorithm,
            sample_greedily=problem.sample_greedily,
            generator=problem.generator,
            structural_actions=structural_actions,
            semantic_commitments=problem.semantic_commitments,
            semantic_value_spans=problem.semantic_value_spans,
            semantic_prefix_tokens=problem.semantic_prefix_tokens,
            semantic_loss_viterbi=problem.semantic_loss_viterbi,
            single_pass_semantic_loss_viterbi=problem.single_pass_semantic_loss_viterbi,
            native_branch_witness=problem.native_branch_witness,
            native_semantic_prefix=problem.native_semantic_prefix,
        )
        if probability_events is not None:
            probability_prepare_seconds = (
                probability_events[0].elapsed_time(probability_events[1]) / 1000.0
            )
        tokens = selection.tokens
        replay_started = perf_counter()
        replay = self._replay_actions(
            block,
            tuple(tokens.detach().cpu().tolist()),
            structural_token_ids=frozenset(),
        )
        if replay is None:
            raise RuntimeError("selected parametric path failed exact replay")
        replay_seconds = perf_counter() - replay_started
        accepted_action_positions: tuple[int, ...] = ()
        vetoed_action_positions: tuple[int, ...] = ()
        action_accept_posteriors: tuple[float, ...] = ()
        audit = build_solve_audit(
            block.compiled,
            settings,
            selection.chain,
            elapsed_seconds=selection.elapsed_seconds,
            phase_seconds=(
                ("constraint_probability_prepare_seconds", probability_prepare_seconds),
                ("constraint_runtime_layout_seconds", layout_seconds),
                (
                    "constraint_runtime_layout_bind_seconds",
                    layout_seconds if layout_bound else 0.0,
                ),
                *selection.phase_seconds,
                (
                    "constraint_semantic_row_argmax_certificate_seconds",
                    semantic_row_argmax_seconds,
                ),
                ("constraint_replay_seconds", replay_seconds),
            ),
        )
        audit["semantic_row_argmax_certificate_status"] = (
            semantic_row_argmax_certificate_status
        )
        audit["runtime_layout_bind_audit"] = asdict(layout_bind_audit)
        if map_only or semantic_local_only:
            semantic_probability_fallback = bool(
                getattr(
                    selection.chain, "semantic_probability_fallback_materialized", False
                )
            )
            audit.update(
                {
                    "viterbi_weight_domain": "raw_logits_semantic_lazy_probability_fallback_v1"
                    if semantic_local_only
                    else "raw_logits_row_shift_invariant_v1",
                    "viterbi_input_dtype": str(effective.dtype),
                    "viterbi_probability_matrix_materialized": semantic_probability_fallback,
                    "viterbi_additional_full_vocabulary_float64_materialized": semantic_probability_fallback,
                    "global_log_probability_matrix_materialized": False,
                    "local_confidence_normalization": "float32_row_logsumexp_v1",
                }
            )
        if local_confidence_override:
            audit.update(
                {
                    "local_confidence_normalization": "float32_row_logsumexp_v1",
                    "global_marginals_computed_but_not_used_for_witness_commit": False,
                    "computed_marginals": False,
                }
            )
        if settings.algorithm in {
            ConstraintDecodingAlgorithm.CONSTRAINED_POSTERIOR_SAMPLE
        }:
            posterior_local = bool(local_confidence_override)
            audit.update(
                {
                    "posterior_target_selection": "beta_conditional_constrained_posterior",
                    "posterior_target_temperature_mode": "greedy_conditionals"
                    if problem.sample_greedily
                    else "ancestral_sample",
                    "posterior_target_derivation_measure": "compiled_path_distribution",
                    "posterior_target_unique_string_measure_claimed": False,
                    "posterior_target_map_witness_computed": False,
                    "posterior_commit_confidence": "local_model_probability"
                    if posterior_local
                    else "global_constrained_token_marginal"
                    if settings.algorithm
                    is ConstraintDecodingAlgorithm.CONSTRAINED_POSTERIOR_SAMPLE
                    else "path_prefix_conditional_constrained_probability",
                }
            )
        return _results.ParametricPosteriorResult(
            tokens=tokens,
            selected_confidence=selection.selected_confidence,
            current_confidence=selection.current_confidence,
            log_z=selection.log_z,
            chain=selection.chain,
            audit=audit,
            accepted_action_positions=accepted_action_positions,
            vetoed_action_positions=vetoed_action_positions,
            action_accept_posteriors=action_accept_posteriors,
        )

    @torch.no_grad()
    def check_partial_compact(
        self,
        block: CompiledParametricKimiBlock,
        *,
        logits: Tensor,
        current_tokens: Tensor,
        mask_positions: Tensor,
        settings: LLaDADecodingSettings,
        mode: str,
    ) -> _results.ViabilityCheckResult | None:
        """Check exact post-edit viability without materializing a witness."""

        return self._check_partial_compact(
            block,
            logits=logits,
            current_tokens=current_tokens,
            mask_positions=mask_positions,
            settings=settings,
            mode=mode,
            authoritative_current_tokens=False,
        )

    @torch.no_grad()
    def _check_partial_compact_authoritative(
        self,
        block: CompiledParametricKimiBlock,
        *,
        logits: Tensor,
        current_tokens: Tensor,
        mask_positions: Tensor,
        settings: LLaDADecodingSettings,
        mode: str,
        collect_audit: bool = True,
    ) -> _results.ViabilityCheckResult | None:
        """Check a canvas produced by this request's exact transition code."""

        return self._check_partial_compact(
            block,
            logits=logits,
            current_tokens=current_tokens,
            mask_positions=mask_positions,
            settings=settings,
            mode=mode,
            authoritative_current_tokens=True,
            collect_audit=collect_audit,
        )

    @torch.no_grad()
    def _launch_partial_compact_authoritative_device(
        self,
        block: CompiledParametricKimiBlock,
        *,
        logits: Tensor,
        current_tokens: Tensor,
        mask_positions: Tensor,
        device_viability: Tensor,
        current_tokens_host: tuple[int, ...] | None = None,
        native_only: bool = False,
    ) -> bool:
        """Queue the direct native Boolean answer without exposing it to host.

        False means that neither a request-owned native publication nor the
        already-bound exact executor can publish the result on device; callers
        then use the unchanged exact synchronous path.  All service failures
        remain fail-closed.
        """

        self._check_block(block)
        if tuple(logits.shape) != (block.length, self.profile.vocab_size):
            raise ValueError("certificate logits differ from the compiled block")
        current = _authoritative_token_vector(
            current_tokens,
            name="current_tokens",
            length=block.length,
            device=logits.device,
        )
        if (
            tuple(mask_positions.shape) != (block.length,)
            or mask_positions.dtype != torch.bool
            or mask_positions.device != logits.device
        ):
            raise ValueError("mask_positions must be a bool block vector")
        if (
            device_viability.numel() != 1
            or device_viability.dtype != torch.int32
            or device_viability.device != logits.device
        ):
            raise ValueError(
                "device_viability must be one int32 value on the logits device"
            )
        native_key = block.session_revision, block.length, block.final_block
        native = self._native_planner_blocks.get(native_key)
        if native is None:
            if native_only:
                return False
            _layout_bound, _layout_seconds, executor, _layout_audit = (
                self._gate_executor(
                    block,
                    logits.device,
                    execution_plan="boolean",
                )
            )
            return launch_partial_assignment_device(
                executor,
                fixed_tokens=current,
                wildcard_positions=mask_positions,
                device_viability=device_viability,
                fixed_tokens_host=current_tokens_host,
            )
        if (
            native.start_state != block.start_state
            or native.start_environment_id != block.start_environment_id
        ):
            raise RuntimeError("native planner publication changed BLOCK identity")
        if not native.release_after_replay and not native.serial_armed:
            armed = native.ticket.arm_now()
            if armed is not PlannerDmaStatus.ARMED:
                raise RuntimeError(
                    "strict native serial planner failed to arm with "
                    f"status {int(armed)}"
                )
            native.serial_armed = True
        status = launch_native_planner_partial_assignment_device(
            native.bridge,
            fixed_tokens=current,
            wildcard_positions=mask_positions,
            device_viability=device_viability,
        )
        if status is PlannerDmaStatus.CONSUMED:
            return True
        if status in {
            PlannerDmaStatus.STAGED,
            PlannerDmaStatus.OVERSIZE,
            PlannerDmaStatus.BUSY,
        }:
            if status is PlannerDmaStatus.OVERSIZE:
                diagnostic = getattr(native.ticket, "failure_diagnostics", None)
                getLogger(__name__).warning(
                    "Native planner capacity exceeded; exact fallback: %s",
                    diagnostic() if callable(diagnostic) else {},
                )
            self.release_native_planner_block(native)
            return False
        diagnostic = getattr(native.ticket, "failure_diagnostics", None)
        failure = diagnostic() if callable(diagnostic) else {}
        self.release_native_planner_block(native)
        raise RuntimeError(
            "native planner direct device consumer failed closed with "
            f"status {status.name}; failure={failure}"
        )

    def _check_partial_compact(
        self,
        block: CompiledParametricKimiBlock,
        *,
        logits: Tensor,
        current_tokens: Tensor,
        mask_positions: Tensor,
        settings: LLaDADecodingSettings,
        mode: str,
        authoritative_current_tokens: bool,
        collect_audit: bool = True,
    ) -> _results.ViabilityCheckResult | None:
        self._check_block(block)
        if tuple(logits.shape) != (block.length, self.profile.vocab_size):
            raise ValueError("certificate logits differ from the compiled block")
        if authoritative_current_tokens:
            current = _authoritative_token_vector(
                current_tokens,
                name="current_tokens",
                length=block.length,
                device=logits.device,
            )
        else:
            current = token_vector(
                current_tokens,
                name="current_tokens",
                length=block.length,
                vocab_size=self.profile.vocab_size,
                device=logits.device,
            )
        if (
            tuple(mask_positions.shape) != (block.length,)
            or mask_positions.dtype != torch.bool
            or mask_positions.device != logits.device
        ):
            raise ValueError("mask_positions must be a bool block vector")
        native_key = block.session_revision, block.length, block.final_block
        native = self._native_planner_blocks.get(native_key)
        layout_started = perf_counter()
        if native is not None:
            if (
                native.start_state != block.start_state
                or native.start_environment_id != block.start_environment_id
            ):
                raise RuntimeError("native planner publication changed BLOCK identity")
            if not native.release_after_replay and not native.serial_armed:
                armed = native.ticket.arm_now()
                if armed is not PlannerDmaStatus.ARMED:
                    raise RuntimeError(
                        "strict native serial planner failed to arm with "
                        f"status {int(armed)}"
                    )
                native.serial_armed = True
            started = perf_counter()
            status, viability = check_native_planner_partial_assignment(
                native.bridge,
                fixed_tokens=current,
                wildcard_positions=mask_positions,
            )
            if status is PlannerDmaStatus.CONSUMED:
                if viability is None:
                    raise RuntimeError("native planner consumed without viability")
                layout_seconds = perf_counter() - layout_started
                layout_bound = True
                layout_bind_audit: object = {
                    "cache_scope": "active_block_native",
                    "cache_hit": False,
                    "cache_retained": False,
                    "cache_miss_reason": "native_planner_dma",
                    "execution_plan": "boolean",
                    "device": str(logits.device),
                }
            elif status in {
                PlannerDmaStatus.STAGED,
                PlannerDmaStatus.OVERSIZE,
                PlannerDmaStatus.BUSY,
            }:
                # STAGED proves eager/no-Graph never released the ticket;
                # OVERSIZE/BUSY are the two bounded service conditions. These
                # alone may retire ownership and use strict serial exact.
                if status is PlannerDmaStatus.OVERSIZE:
                    diagnostic = getattr(native.ticket, "failure_diagnostics", None)
                    getLogger(__name__).warning(
                        "Native planner capacity exceeded; exact fallback: %s",
                        diagnostic() if callable(diagnostic) else {},
                    )
                self.release_native_planner_block(native)
                native = None
            else:
                # Failure-only diagnostics are deliberately outside the
                # successful direct-consumer hot path.  Preserve the native
                # planner domain/code before retiring the request-owned slot.
                diagnostic = getattr(native.ticket, "failure_diagnostics", None)
                failure = diagnostic() if callable(diagnostic) else {}
                self.release_native_planner_block(native)
                raise RuntimeError(
                    "native planner direct consumer failed closed with "
                    f"status {status.name}; failure={failure}"
                )
        if native is None:
            (
                layout_bound,
                layout_seconds,
                executor,
                layout_bind_audit,
            ) = self._gate_executor(
                block,
                logits.device,
                execution_plan="boolean",
            )
            started = perf_counter()
            viability = check_partial_assignment(
                executor,
                fixed_tokens=current,
                wildcard_positions=mask_positions,
            )
        elapsed = perf_counter() - started
        if not viability.viable:
            return None
        if not collect_audit:
            return _results.ViabilityCheckResult(audit={})
        return _results.ViabilityCheckResult(
            audit={
                "compact_backend": settings.algorithm.value,
                "decoding_algorithm": settings.algorithm.value,
                "constraint_solve_seconds": elapsed,
                "constraint_runtime_layout_seconds": layout_seconds,
                "constraint_runtime_layout_bind_seconds": (
                    layout_seconds if layout_bound else 0.0
                ),
                "runtime_layout_bind_audit": (
                    layout_bind_audit
                    if isinstance(layout_bind_audit, dict)
                    else asdict(layout_bind_audit)
                ),
                "constraint_viability_feasibility_seconds": elapsed,
                "constraint_viability_subset_seconds": 0.0,
                "viability_gate_mode": mode,
                "viability_gate_full_batch_safe": True,
                "viability_gate_certificate_witness_committed": False,
                "viability_gate_certificate_witness_materialized": False,
                "viability_gate_computed_weighted_viterbi": False,
                "viability_gate_accepted_positions": (),
                "viability_gate_vetoed_positions": (),
                "viability_gate_m2t_accepted_actions": 0,
                "viability_gate_t2t_accepted_actions": 0,
                "viability_gate_m2t_vetoed_actions": 0,
                "viability_gate_t2t_vetoed_actions": 0,
                "viability_gate_label_support_elements": (
                    viability.label_support_elements
                ),
                "viability_gate_group_support_elements": (
                    viability.group_support_elements
                ),
                "viability_gate_workspace_elements": viability.viability_elements,
                "viability_gate_boolean_support_cache_resident_bytes": (
                    viability.support_cache_resident_bytes
                ),
                "constraint_viability_group_support_seconds": (
                    viability.group_support_seconds
                ),
                "constraint_viability_boolean_chain_seconds": (
                    viability.boolean_chain_seconds
                ),
                "viability_gate_boolean_cuda_graph_mode": (viability.cuda_graph_mode),
                "selection_uses_alpha": False,
                "selection_uses_beta": False,
                "selection_samples": False,
                "computed_alpha": False,
                "computed_beta": False,
                "computed_marginals": False,
                "computed_terminal_viability": True,
                "structural_constraint_mode": "serialized_native_safety_v1",
                "structural_edges_emit_bytes": False,
                "structural_edges_shadow_forwards": 0,
            }
        )

    def _gate_executor(
        self,
        block: CompiledParametricKimiBlock,
        device: object,
        *,
        execution_plan: str = "full",
    ) -> tuple[bool, float, object, KimiExecutorBindAudit]:
        started = perf_counter()
        executor, audit = self._executor_for_block_with_audit(
            block,
            device,
            execution_plan=execution_plan,
        )
        return not audit.cache_hit, perf_counter() - started, executor, audit

    def advance_block(
        self,
        block: CompiledParametricKimiBlock,
        token_ids: Sequence[int] | Tensor,
    ) -> None:
        self._check_block(block)
        raw = torch.as_tensor(token_ids)
        validated = token_vector(raw, name="token_ids", length=block.length,
                                 vocab_size=self.profile.vocab_size, device=raw.device)
        values = tuple(validated.detach().cpu().tolist())
        replay = self._replay(block, values)
        if replay is None:
            raise ValueError("committed block is rejected by the parametric grammar")
        self._advance_block_replay(replay)

    def advance_accepted_block(
        self,
        block: CompiledParametricKimiBlock,
        accepted: AcceptedParametricBlockReplay,
    ) -> None:
        """Commit a replay already proven for this exact live block."""

        self._check_block(block)
        if not isinstance(accepted, AcceptedParametricBlockReplay):
            raise TypeError("accepted must be AcceptedParametricBlockReplay")
        if accepted.block is not block:
            raise ValueError("accepted replay belongs to a different compiled block")
        self._advance_block_replay(accepted.replay)

    def _advance_block_replay(self, replay: ParametricReplay) -> None:
        self._release_all_native_planner_blocks()
        self._state = replay.state
        self._environment_id = replay.environment_id
        self._complete = replay.ended_in_padding
        if self._complete:
            self.request_cache.clear()
        self._revision += 1
        self._compiled.clear()
        self._block_executor_records.clear()

    def accepts_auto_prefix_block(self, token_ids: Sequence[int] | Tensor) -> bool:
        """Check an ordinary auto block without constructing horizon topology."""

        return self._auto_prefix_replay(token_ids) is not None

    def advance_auto_prefix_block(self, token_ids: Sequence[int] | Tensor) -> None:
        """Commit one verified ordinary block without compiling a block kernel."""

        replay = self._auto_prefix_replay(token_ids)
        if replay is None:
            raise ValueError("block is not an ordinary optional Kimi prefix")
        self._release_all_native_planner_blocks()
        self._state = replay.state
        self._environment_id = 0
        self._native_planner_registry_suffix = (b"", b"", b"", b"")
        self._revision += 1
        self._compiled.clear()
        self._block_executor_records.clear()

    def _auto_prefix_replay(
        self,
        token_ids: Sequence[int] | Tensor,
    ) -> ParametricReplay | None:
        if not self.can_defer_auto_constraint:
            return None
        values = tuple(
            int(token) for token in torch.as_tensor(token_ids).detach().cpu().tolist()
        )
        replay = self._replay_current(values)
        if (
            replay is None
            or replay.ended_in_padding
            or replay.environment_id != 0
            or not self._is_prefix(replay.state)
        ):
            return None
        return replay

    def _replay_current(self, token_ids: Sequence[int]) -> ParametricReplay | None:
        if self.request_cache.native_registry is not None:
            return self._replay_schema(
                token_ids, self._state, self._environment_id, final_block=False
            )
        return replay_parametric_tape(
            self.compiler,
            self._vocabulary,
            token_ids,
            start_state=self._state,
            start_environment_id=self._environment_id,
            length=len(token_ids),
            final_block=False,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
        )

    def _replay(
        self,
        block: CompiledParametricKimiBlock,
        token_ids: Sequence[int],
    ) -> ParametricReplay | None:
        self._check_block(block)
        native = self._native_planner_blocks.get(
            (block.session_revision, block.length, block.final_block)
        )
        if native is not None:
            return self._replay_native_block(block, native, token_ids)
        if self.request_cache.native_registry is not None:
            if len(token_ids) != block.length:
                return None
            return self._replay_schema(
                token_ids,
                block.start_state,
                block.start_environment_id,
                final_block=block.final_block,
            )
        return replay_parametric_tape(
            self.compiler,
            self._vocabulary,
            token_ids,
            start_state=block.start_state,
            start_environment_id=block.start_environment_id,
            length=block.length,
            final_block=block.final_block,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
        )

    def _replay_schema(
        self, tokens, state, environment, *, final_block, non_emitting_token_ids=()
    ):
        result = self.request_cache.native_registry.replay(
            tokens,
            start=state,
            environment=environment,
            final_block=final_block,
            pad_token_id=self.pad_token_id,
            eos_token_id=self.eos_token_id,
            non_emitting_token_ids=non_emitting_token_ids,
        )
        if result is None:
            return None
        core, continuation, environment, _consumed, ended, _reason, _trace = result
        return ParametricReplay(
            ParametricKimiState(core, continuation), environment, bool(ended)
        )

    def _replay_native_block(
        self,
        block: CompiledParametricKimiBlock,
        native: NativePlannerBlockPublication,
        token_ids: Sequence[int],
        *,
        non_emitting_token_ids: frozenset[int] = frozenset(),
    ) -> ParametricReplay | None:
        self._check_block(block)
        if (
            native.start_state != block.start_state
            or native.start_environment_id != block.start_environment_id
        ):
            raise RuntimeError("native replay publication changed BLOCK identity")
        padding = self._padding
        result = native.ticket.replay(
            token_ids,
            padding_coordinate=(padding.local_core_id, padding.continuation_id),
            pad_token_id=self.pad_token_id,
            non_emitting_token_ids=non_emitting_token_ids,
        )
        if result is None:
            return None
        core, continuation, environment, ended = result
        return ParametricReplay(
            ParametricKimiState(core, continuation), environment, ended
        )

    def _replay_actions(
        self,
        block: CompiledParametricKimiBlock,
        token_ids: Sequence[int],
        *,
        structural_token_ids: frozenset[int],
    ) -> ParametricReplay | None:
        """Replay a source-aligned tape while structural edges emit no bytes."""

        native = self._native_planner_blocks.get(
            (block.session_revision, block.length, block.final_block)
        )
        if native is not None:
            return self._replay_native_block(
                block,
                native,
                token_ids,
                non_emitting_token_ids=structural_token_ids,
            )
        if self.request_cache.native_registry is not None:
            if len(token_ids) != block.length:
                return None
            return self._replay_schema(
                token_ids,
                block.start_state,
                block.start_environment_id,
                final_block=block.final_block,
                non_emitting_token_ids=structural_token_ids,
            )
        return replay_parametric_tape(
            self.compiler,
            self._vocabulary,
            token_ids,
            start_state=block.start_state,
            start_environment_id=block.start_environment_id,
            length=block.length,
            final_block=block.final_block,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            non_emitting_token_ids=structural_token_ids,
        )

    def _semantic_prefix(
        self,
        block: CompiledParametricKimiBlock,
        token_ids: Sequence[int],
        *,
        hole_token_ids: frozenset[int],
    ) -> ParametricSemanticPrefix:
        self._check_block(block)
        if len(token_ids) != block.length:
            raise ValueError("semantic guide tape length differs from block")
        if self.request_cache.native_registry is not None:
            from .replay import replay_native_semantic_prefix

            return replay_native_semantic_prefix(
                self.request_cache.native_registry,
                self._vocabulary,
                token_ids,
                start_state=block.start_state,
                start_environment_id=block.start_environment_id,
                eos_token_id=self.eos_token_id,
                pad_token_id=self.pad_token_id,
                hole_token_ids=hole_token_ids,
            )
        return replay_parametric_semantic_prefix(
            self.compiler,
            self._vocabulary,
            token_ids,
            start_state=block.start_state,
            start_environment_id=block.start_environment_id,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            hole_token_ids=hole_token_ids,
        )

    def _check_block(self, block: object) -> None:
        if not isinstance(block, CompiledParametricKimiBlock):
            raise TypeError("block must be CompiledParametricKimiBlock")
        if block._owner is not self or block.session_revision != self._revision:
            raise ValueError("compiled parametric block is foreign or stale")


__all__ = [
    "AcceptedParametricBlockReplay",
    "CompiledParametricKimiBlock",
    "LegalLogPartitionResult",
    "ParametricKimiBlockSession",
    "ParametricReplay",
]
