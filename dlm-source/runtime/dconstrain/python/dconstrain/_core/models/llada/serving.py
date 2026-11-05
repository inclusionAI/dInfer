"""Request-owned LLaDA constrained decisions, preparation and device lifetime.

The host owns model execution, native proposal sampling and collectives. A request
owns its parser session and RNG; a block owns preparation, numeric workspaces and
single-use decision receipts. No host framework objects cross this boundary.
"""
from __future__ import annotations
import logging
import os
import sys
from concurrent.futures import Future
from dataclasses import dataclass, replace
from threading import Lock
from time import time_ns
from typing import Any, Callable
from ...algorithms import ConstraintDecodingAlgorithm
from ...compiler.native_work_pool import get_compile_prewarm_coordinator_pool
from .canvas import LLaDABlockCanvas, SlotKind
from .decoder import LLaDABlockDecodeState, _NativeProposalHandoff, decode_block_step, _repair_nonaccepting_complete_canvas
from .edits import NativeParallelProposals, DeviceAcceptedEditHistory, device_proposal_inputs_compatible, materialize_native_parallel_edit
from .profile import LLaDA22Profile
from .parametric_session import ParametricKimiBlockSession
from .serving_config import LLaDABlockPolicy
from ...native.cooperative_beta import (
 native_device_proposal_available, pack_tp_canvas_outcome, pack_tp_device_proposal_outcome,
 run_native_device_proposal_into, run_weighted_posterior_transfer_into,
 run_weighted_viterbi_transfer_into, unpack_tp_device_proposal_outcome,
 unpack_tp_legacy_canvas_outcome, weighted_posterior_device_available,
 weighted_viterbi_device_available,
)
from ...native.packed_rows import disarm_planner_dma_replay
from ...protocols.kimi.descriptor import ARGUMENT_BEGIN, KIMI_CONTROL_TOKEN_ID_BY_LITERAL
from ...runtime.torch.symbolic.solver_plan import SolverRequirements, solver_requirements
LOGGER = logging.getLogger(__name__)
_RUNTIME_LAYOUT_PREWARM_ENVIRONMENT_VARIABLE = "FA_DECODE_RUNTIME_LAYOUT_PREWARM"
_RUNTIME_DEVICE_PREWARM_ENVIRONMENT_VARIABLE = "FA_DECODE_RUNTIME_DEVICE_PREWARM"
_RUNTIME_ASYNC_SLAB_BIND_ENVIRONMENT_VARIABLE = "FA_DECODE_RUNTIME_ASYNC_SLAB_BIND"
_RUNTIME_ASYNC_SLAB_BYTES_ENVIRONMENT_VARIABLE = "FA_DECODE_RUNTIME_ASYNC_SLAB_BYTES"
_NATIVE_PLANNER_RELEASE_MODE_ENVIRONMENT_VARIABLE = "FA_DECODE_NATIVE_PLANNER_RELEASE_MODE"
_DEVICE_PREWARM_LOCK = Lock()

@dataclass(frozen=True, slots=True)
class _CachedBlockTopology:
    compiled: Any
    submitted_ns: int
    resolved_ns: int

def _runtime_layout_prewarm_enabled() -> bool:
    value = os.environ.get(
        _RUNTIME_LAYOUT_PREWARM_ENVIRONMENT_VARIABLE,
        "1",
    )
    if value not in {"0", "1"}:
        raise ValueError(
            f"{_RUNTIME_LAYOUT_PREWARM_ENVIRONMENT_VARIABLE} must be 0 or 1"
        )
    return value == "1"


def _runtime_device_prewarm_enabled() -> bool:
    value = os.environ.get(
        _RUNTIME_DEVICE_PREWARM_ENVIRONMENT_VARIABLE,
        "1",
    )
    if value not in {"0", "1"}:
        raise ValueError(
            f"{_RUNTIME_DEVICE_PREWARM_ENVIRONMENT_VARIABLE} must be 0 or 1"
        )
    return value == "1"


def _runtime_async_slab_bind_enabled() -> bool:
    value = os.environ.get(
        _RUNTIME_ASYNC_SLAB_BIND_ENVIRONMENT_VARIABLE,
        "0",
    )
    if value not in {"0", "1"}:
        raise ValueError(
            f"{_RUNTIME_ASYNC_SLAB_BIND_ENVIRONMENT_VARIABLE} must be 0 or 1"
        )
    return value == "1"


def _runtime_async_slab_bytes() -> int:
    value = os.environ.get(
        _RUNTIME_ASYNC_SLAB_BYTES_ENVIRONMENT_VARIABLE,
        str(4 * 1024 * 1024),
    )
    try:
        result = int(value)
    except ValueError as error:
        raise ValueError(
            f"{_RUNTIME_ASYNC_SLAB_BYTES_ENVIRONMENT_VARIABLE} must be an integer"
        ) from error
    if result <= 0:
        raise ValueError(
            f"{_RUNTIME_ASYNC_SLAB_BYTES_ENVIRONMENT_VARIABLE} must be positive"
        )
    return result


def _native_planner_release_mode() -> str:
    value = os.environ.get(
        _NATIVE_PLANNER_RELEASE_MODE_ENVIRONMENT_VARIABLE,
        "graph",
    )
    if value not in {"graph", "serial"}:
        raise ValueError(
            f"{_NATIVE_PLANNER_RELEASE_MODE_ENVIRONMENT_VARIABLE} must be "
            "'graph' or 'serial'"
        )
    return value


@dataclass(frozen=True, slots=True)
class _SamplingScalars:
    """Request sampling values copied off device once per constraint block."""

    temperature: float
    top_k: int | None
    top_p: float | None
    seed: int | None


def _runtime_execution_plan(settings: LLaDABlockPolicy) -> str:
    """Return the smallest executor plan required by the selected solver."""

    if settings.decoding.algorithm.is_viability_gate:
        return "boolean"
    if settings.decoding.algorithm is ConstraintDecodingAlgorithm.BLOCK_VITERBI:
        return "viterbi"
    return "full"


@dataclass(slots=True)
class _ExecutorSlabSlot:
    device: Any
    host: Any
    target: Any
    stream: Any
    generation: int = 0
    leased: bool = False
    release_event: Any | None = None
    logical_bytes: int = 0


@dataclass(frozen=True, slots=True)
class _ExecutorSlabPoolSnapshot:
    slot_count: int
    physical_bytes: int
    pinned_bytes: int
    leased_slots: int
    pending_slots: int
    active_logical_bytes: int
    storage_ids: tuple[int, ...]


class _ExecutorSlabLease:
    __slots__ = ("_generation", "_pool", "_released", "slot")

    def __init__(
        self,
        pool: _ExecutorSlabPool,
        slot: _ExecutorSlabSlot,
    ) -> None:
        self._pool = pool
        self.slot = slot
        self._generation = slot.generation
        self._released = False

    def release_after(self, event: Any) -> None:
        if self._released:
            return
        self._pool.release(self.slot, self._generation, event)
        self._released = True


class _ExecutorSlabPool:
    """Two fixed request slots per device; never waits or evicts."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._slots: dict[str, list[_ExecutorSlabSlot]] = {}

    def prewarm(self, device: object) -> None:
        """Allocate the fixed slots outside model-forward overlap."""

        import torch

        target = torch.device(device)
        if target.type != "cuda":
            return
        capacity = _runtime_async_slab_bytes()
        device_key = str(target)
        with self._lock, torch.cuda.device(target):
            slots = self._slots.get(device_key)
            if slots is not None:
                if len(slots) != 2 or any(
                    int(slot.host.numel()) != capacity
                    or int(slot.target.numel()) != capacity
                    for slot in slots
                ):
                    raise RuntimeError(
                        "executor slab pool configuration changed after prewarm"
                    )
                return
            # Publish the device entry only after both startup allocations
            # succeed. A partial pool must never look prewarmed to a hot path.
            prepared_slots = [
                _ExecutorSlabSlot(
                    device=target,
                    host=torch.empty(
                        capacity,
                        dtype=torch.uint8,
                        pin_memory=True,
                    ),
                    target=torch.empty(
                        capacity,
                        dtype=torch.uint8,
                        device=target,
                    ),
                    # Zero is CUDA's least-priority stream on the supported
                    # serving builds. The model stream never waits on it.
                    stream=torch.cuda.Stream(device=target, priority=0),
                )
                for _ in range(2)
            ]
            self._slots[device_key] = prepared_slots

    def acquire(
        self,
        device: object,
        required_bytes: int,
        *,
        require_prewarmed: bool = False,
    ) -> _ExecutorSlabLease | None:
        import torch

        target = torch.device(device)
        capacity = _runtime_async_slab_bytes()
        device_key = str(target)
        with self._lock:
            slots = self._slots.get(device_key)
            if slots is None:
                if target.type != "cuda":
                    return None
                if require_prewarmed:
                    raise RuntimeError(
                        "executor slab bind was enabled before startup prewarm"
                    )
                return None
            if target.type == "cuda" and (
                len(slots) != 2
                or any(
                    int(slot.host.numel()) != capacity
                    or int(slot.target.numel()) != capacity
                    for slot in slots
                )
            ):
                raise RuntimeError("executor slab pool prewarm is inconsistent")
            if target.type == "cuda" and required_bytes > capacity:
                return None
            for slot in slots:
                if slot.leased:
                    continue
                if (
                    int(slot.host.numel()) < required_bytes
                    or int(slot.target.numel()) < required_bytes
                ):
                    continue
                release_event = slot.release_event
                if release_event is not None and not release_event.query():
                    continue
                slot.release_event = None
                slot.leased = True
                slot.logical_bytes = required_bytes
                slot.generation += 1
                return _ExecutorSlabLease(self, slot)
            # Never allocate pinned or CUDA storage in the post-enqueue worker.
            # Busy slots and oversized exact views use the existing precise
            # bind path. Missing startup prewarm is rejected above.
            return None

    def release(
        self,
        slot: _ExecutorSlabSlot,
        generation: int,
        event: Any,
    ) -> None:
        with self._lock:
            if not slot.leased or slot.generation != generation:
                raise RuntimeError("executor slab lease generation changed")
            slot.release_event = event
            slot.leased = False

    def snapshot(self) -> _ExecutorSlabPoolSnapshot:
        with self._lock:
            slots = tuple(
                slot for device_slots in self._slots.values() for slot in device_slots
            )
            pending = 0
            for slot in slots:
                event = slot.release_event
                if event is None:
                    continue
                if event.query():
                    slot.release_event = None
                    slot.logical_bytes = 0
                else:
                    pending += 1
            storages = {
                int(slot.target.untyped_storage()._cdata): int(
                    slot.target.untyped_storage().nbytes()
                )
                for slot in slots
            }
            host_storages = {
                int(slot.host.untyped_storage()._cdata): int(
                    slot.host.untyped_storage().nbytes()
                )
                for slot in slots
            }
            return _ExecutorSlabPoolSnapshot(
                slot_count=len(slots),
                physical_bytes=sum(storages.values()),
                pinned_bytes=sum(host_storages.values()),
                leased_slots=sum(slot.leased for slot in slots),
                pending_slots=pending,
                active_logical_bytes=sum(
                    slot.logical_bytes
                    for slot in slots
                    if slot.leased or slot.release_event is not None
                ),
                storage_ids=tuple(sorted(storages)),
            )

    def clear(self) -> None:
        with self._lock:
            for slots in self._slots.values():
                for slot in slots:
                    if slot.leased:
                        raise RuntimeError("cannot clear a leased executor slab")
                    event = slot.release_event
                    if event is not None and not event.query():
                        raise RuntimeError("cannot clear an in-flight executor slab")
            self._slots.clear()


@dataclass(slots=True)
class _ConstraintBlock:
    grammar: LLaDARequest
    request_key: int
    prompt_tail_len: int
    state: LLaDABlockDecodeState | None
    compiled: Any
    preparation: Future[Any] | None = None
    native_topology_preparation: _CachedBlockTopology | None = None
    native_planner_publication: Any | None = None
    executor_slab_publication: Any | None = None
    execution_plan: str = "full"
    solver_requirements: SolverRequirements | None = None
    round_index: int = 0
    tp_canvas_outcome_wire: Any | None = None
    device_viability: Any | None = None
    sampling_scalars: _SamplingScalars | None = None
    accepted_replay: Any | None = None
    original_masks_present: bool | None = None
    device_edit_history: DeviceAcceptedEditHistory | None = None
    device_edit_disabled: bool = False
    device_proposal_transport: bool = False
    device_viterbi_status: Any | None = None
    device_planner_map_workspace: Any | None = None
    device_planner_map_unavailable: bool = False
    device_planner_full_workspace: Any | None = None
    device_planner_full_unavailable: bool = False
    device_planner_sampling_workspace: Any | None = None
    device_planner_sampling_unavailable: bool = False
    device_planner_score_backing: Any | None = None
    score_resource_leases: tuple[Any, ...] = ()
    device_semantic_workspace: Any | None = None
    terminal_history_shortcut: bool = False
    certification_enabled: bool = False
    structural_workspace: Any | None = None


@dataclass(frozen=True, slots=True)
class _DeviceProposalOutcome:
    accepted: bool
    reasons: int
    transfers: int
    remaining: int
    viable: bool = False
    weighted: bool = False
    structural: bool = False
    delegated: bool = False

    @classmethod
    def from_wire(cls, value: int) -> _DeviceProposalOutcome:
        reasons, transfers, remaining = (
            (value >> 8) & 255,
            (value >> 16) & 255,
            (value >> 24) & 255,
        )
        accepted = bool(value & (1 << 6))
        viable = bool(value & (1 << 32))
        weighted = bool(value & (1 << 33))
        structural, delegated = bool(value & (1 << 34)), bool(value & (1 << 35))
        if (
            value >> 36
            or (viable and weighted)
            or reasons & ~63
            or transfers > 128
            or remaining > 128
            or not value & (1 << 5)
            or value & 2
        ):
            raise RuntimeError("device proposal status is malformed")
        if (
            structural
            and delegated
            or (structural or delegated)
            and weighted
            or delegated
            and (viable or reasons or not accepted or not transfers)
        ):
            raise RuntimeError("native structural receipt is inconsistent")
        if reasons & 32 and (not weighted or accepted or viable):
            raise RuntimeError("semantic fallback has an invalid weighted status")
        if accepted and (
            reasons
            or (remaining == 0 and transfers == 0)
            or not (viable or weighted or delegated)
        ):
            raise RuntimeError("device proposal accepted an ineligible batch")
        if bool(value & 1) != (accepted and transfers > 0):
            raise RuntimeError("device proposal transfer status is inconsistent")
        return cls(
            accepted,
            reasons,
            transfers,
            remaining,
            viable,
            weighted,
            structural,
            delegated,
        )


HANDOFF_COUNTERS = dict(receipt_snapshots=0, terminal_snapshot_reuses=0,
                        prebroadcast_terminals=0, prebroadcast_misses=0,
                        stalled_map_repairs=0)

# This bit is used only by legacy (non-device-proposal) completion packets.
# It tells every TP rank to retain the original final cache-refresh forward.
_TP_STALLED_MAP_REPAIRED = 1 << 36


@dataclass(slots=True)
class _TerminalReceiptSnapshot:
    """The token payload and status from ONE real TP wire download.

    The native packer compares every current token with input_snapshot before
    setting the alignment bit. Only its error-free, unchanged weighted receipt
    can therefore substitute this payload for the later snapshot download.
    This is a one-use exact-BLOCK proof, never a request token cache.
    """
    block: Any
    step: Any
    wire_pointer: int
    value: int
    tokens: tuple[int, ...]
    snapshot: Any
    round_index: int
    consumed: bool = False

    def consume(self, step, session, state, compiled, outcome):
        if (self.consumed or step is not self.step
                or self.block.round_index != self.round_index
                or self.block.state is not state or self.block.compiled is not compiled
                or self.snapshot is not step.history.input_snapshot
                or step.state is not state or step.compiled is not compiled
                or step.source_canvas is not state.canvas
                or len(step.history.owner) != 4 or step.history.owner[2] is not session
                or self.value & (4 | 16 | 64) or not self.value & (1 << 7)
                or _DeviceProposalOutcome.from_wire(self.value) != outcome
                or len(self.tokens) != self.snapshot.numel()):
            raise RuntimeError("terminal receipt lost its exact BLOCK/snapshot owner")
        self.consumed = True
        HANDOFF_COUNTERS['terminal_snapshot_reuses'] += 1
        return self.tokens


@dataclass(slots=True)
class _DeviceProposalStep:
    state: LLaDABlockDecodeState
    compiled: Any
    history: DeviceAcceptedEditHistory
    candidate_canvas: LLaDABlockCanvas
    device_record: Any
    device_viability: Any
    require_nonempty: bool = False
    boolean_evaluated: bool = True
    outputs: tuple[Any, ...] | None = None
    source_canvas: LLaDABlockCanvas | None = None
    terminal_replay_attempted: bool = False
    resample: Any | None = None
    fallback_logits: Any | None = None
    weighted_result: bool = False
    sampling_workspace: Any | None = None
    native_proposals: Any | None = None
    sampling_generator: Any | None = None
    sampling_greedy: bool = False
    repeat_scores: Any | None = None
    repeat_round: int = 0
    repeat_handoff: bool = False
    raw_outputs: tuple | None = None
    native_control: Any | None = None

    def finish_terminal_noop(
        self,
        *,
        session,
        state,
        compiled,
        outcome,
        force_finish,
        native,
        proof,
    ):
        """Replay one unchanged, mask-free native batch at the real boundary.

        Use the existing record parser first: the wire's policy/fallback bit is
        ambiguous. Its owner-checked zero-transfer input key is the unchanged
        canvas. Boolean safety only admits this optimization; the original DFA
        must still accept the exact tape.
        """
        if (
            self.terminal_replay_attempted
            or outcome.accepted
            or state is not self.state
            or compiled is not self.compiled
            or state.canvas is not self.source_canvas
            or len(self.history.owner) != 4
            or self.history.owner[2] is not session
            or self.history.owner[0] is not state
            or self.history.owner[1] is not compiled
            or self.history.host is not state.edit_history
        ):
            raise RuntimeError("terminal device proposal lost its exact owner")
        session._check_block(compiled)
        if (
            force_finish
            or not self.require_nonempty
            or not self.boolean_evaluated
            or not outcome.viable
            or outcome.reasons != 9
            or outcome.transfers != 0
            or outcome.remaining != 0
            or native is None
            or proof is None
            or native.transfer_offsets
            or native.delete_offsets
            or native.split_offsets
            or native.anti_loop.position is not None
            or native.remaining_active_mask_count != 0
            or proof.candidate_canvas is None
            or proof.viable is not True
        ):
            return None
        proof.validate(state, session, compiled, native)
        if (
            not self.history.disabled
            or self.history.prompt_tail_len != state.canvas.prompt_tail_len
            or self.history.horizon != compiled.length
            or len(native.input_key) != state.canvas.tokens.numel()
            or native.prompt_tail_len != state.canvas.prompt_tail_len
        ):
            raise RuntimeError("terminal device proposal lost its drained snapshot")
        self.terminal_replay_attempted = True
        accepted = compiled.accepted_replay(
            native.input_key[self.history.prompt_tail_len :]
        )
        if accepted is None:
            return None
        proof.consume(state, session, compiled, native)
        state.remember_accepted_replay(compiled, accepted)
        state.viability_cycle_break_active = True
        state.viability_no_progress_rounds = 0
        return accepted

    def handoff(self, *, session, state, compiled, outcome, resample):
        if (
            outcome.accepted
            or state is not self.state
            or compiled is not self.compiled
            or (state.canvas is not self.source_canvas)
            or (len(self.history.owner) != 4)
            or (self.history.owner[2] is not session)
            or (self.outputs is None)
        ):
            raise RuntimeError("device proposal handoff lost its BLOCK owner")
        session._check_block(compiled)
        native = materialize_native_parallel_edit(
            outputs=self.raw_outputs
            if self.raw_outputs is not None
            and (outcome.structural or outcome.delegated)
            else self.outputs,
            canvas_size=int(self.history.input_snapshot.numel()),
            prompt_tail_len=self.history.prompt_tail_len,
            mask_id=session.profile.mask_token_id,
            delete_id=session.profile.delete_token_id,
            split_id=session.profile.split_token_id,
            history=state.edit_history,
            force_finish=False,
            resample=resample,
            terminal_noop=self.require_nonempty
            and self.boolean_evaluated
            and outcome.viable
            and (outcome.reasons == 9)
            and (outcome.transfers == 0)
            and (outcome.remaining == 0),
        )
        if native is None:
            return (None, None)
        self.repeat_handoff = native.anti_loop.position is not None
        unchanged = (
            native.anti_loop.position is None
            and (not native.delete_offsets)
            and (not native.split_offsets)
            and (native.nonstructural_slot_kinds is self.candidate_canvas.slot_kinds)
        )
        proof = _NativeProposalHandoff(
            state,
            session,
            compiled,
            self.source_canvas,
            native,
            self.candidate_canvas if unchanged else None,
            outcome.viable if unchanged and self.boolean_evaluated else None,
        )
        return (native, proof)

    def accept(self, outcome: _DeviceProposalOutcome) -> None:
        if (
            outcome.weighted != self.weighted_result
            or not outcome.accepted
            or (not 0 <= outcome.remaining <= self.history.horizon)
            or (outcome.remaining == 0 and outcome.transfers == 0)
        ):
            raise RuntimeError("device proposal lost its continue-round proof")
        if self.require_nonempty and outcome.transfers == 0:
            raise RuntimeError("block-viterbi device proposal accepted an empty batch")
        self.history.accepted(outcome.transfers)
        if outcome.delegated:
            self.state.canvas = self.candidate_canvas
            self.state._accepted_replay_cache = None
            return
        if self.require_nonempty:
            self.state.viability_cycle_break_active = True
        self.state.canvas = self.candidate_canvas
        if outcome.remaining:
            self.state.remember_incomplete(
                self.compiled, active_mask_count=outcome.remaining
            )
        else:
            self.state._accepted_replay_cache = None
        self.state.viability_no_progress_rounds = (
            0 if outcome.transfers else self.state.viability_no_progress_rounds + 1
        )


@dataclass(slots=True)
class _DeviceWeightedStep(_DeviceProposalStep):
    """Actual weighted selected tape; never a Boolean certificate/proposal."""

    chain: Any | None = None
    weighted_result: bool = True
    boolean_evaluated: bool = False
    native_proposal_step: Any | None = None
    native_proposal_outcome: Any | None = None
    semantic_workspace: Any | None = None
    nonaccepting_stall: bool = False

    def try_live_terminal_replay(self, *, session, state, compiled, outcome, force_finish,
                                 receipt_snapshot=None):
        """Prove the unchanged plain-MAP terminal before materializing history."""
        if (type(self) not in (_DeviceWeightedStep, _DeviceFusedCertifiedMapStep) or self.sampling_workspace is not None
                or self.semantic_workspace is not None or force_finish
                or not outcome.weighted or outcome.accepted
                or outcome.reasons != (8 | int(self.require_nonempty))
                or outcome.transfers or outcome.remaining or self.chain is None):
            return None
        if (self.terminal_replay_attempted or state is not self.state or compiled is not self.compiled
                or state.canvas is not self.source_canvas or len(self.history.owner) != 4
                or self.history.owner[0] is not state or self.history.owner[1] is not compiled
                or self.history.owner[2] is not session or self.history.host is not state.edit_history
                or self.history.disabled or self.history.drained
                or self.history.prompt_tail_len != state.canvas.prompt_tail_len
                or self.history.horizon != compiled.length
                or self.history.input_snapshot.ndim != 1
                or self.history.input_snapshot.numel() != state.canvas.tokens.numel()
                or self.history.prompt_tail_len + self.history.horizon != state.canvas.tokens.numel()):
            raise RuntimeError("live terminal lost its exact BLOCK/snapshot owner")
        session._check_block(compiled)
        self.history.validate(self.history.owner)
        # The original GPU receipt already proved aligned, unchanged, mask-free
        # output. Read its exact input snapshot and run the ORIGINAL DFA replay.
        tokens = (tuple(int(t) for t in self.history.input_snapshot.detach().cpu().tolist())
                  if receipt_snapshot is None else
                  receipt_snapshot.consume(self, session, state, compiled, outcome))
        accepted = compiled.accepted_replay(tokens[self.history.prompt_tail_len:])
        if accepted is None:
            self.nonaccepting_stall = True
            state._accepted_replay_cache = (state.canvas, compiled, None)
            return None  # No mutation: original full-history exact fallback remains.
        self.history.seal_accepted_terminal(self.history.owner, accepted)
        self.terminal_replay_attempted = True
        state.remember_accepted_replay(compiled, accepted)
        return accepted

    def handoff(self, *, session, state, compiled, outcome, resample):
        if (
            outcome.accepted
            or not outcome.weighted
            or state is not self.state
            or (compiled is not self.compiled)
            or (state.canvas is not self.source_canvas)
            or (len(self.history.owner) != 4)
            or (self.history.owner[2] is not session)
        ):
            raise RuntimeError("weighted handoff lost its exact BLOCK owner")
        session._check_block(compiled)
        if self.semantic_workspace is not None:
            if (
                self.native_proposal_step is None
                or self.native_proposal_outcome is None
            ):
                raise RuntimeError("semantic handoff lost its original native proposal")
            return self.native_proposal_step.handoff(
                session=session,
                state=state,
                compiled=compiled,
                outcome=self.native_proposal_outcome,
                resample=resample,
            )
        if self.sampling_workspace is not None:
            if (
                self.sampling_workspace.pending
                or self.sampling_workspace.consumption_pending
                or self.fallback_logits is None
            ):
                raise RuntimeError("sampling handoff lost its committed first draw")
            if self.native_proposal_step is not None:
                return self.native_proposal_step.handoff(
                    session=session,
                    state=state,
                    compiled=compiled,
                    outcome=self.native_proposal_outcome,
                    resample=resample,
                )
            return (None, None)
        return (None, None)

    def finish_terminal_noop(
        self,
        *,
        session,
        state,
        compiled,
        outcome,
        force_finish,
        native,
        proof,
    ):
        if self.semantic_workspace is not None:
            return None  # Reuse the first semantic result in the exact controller.
        if (
            self.terminal_replay_attempted
            or state is not self.state
            or compiled is not self.compiled
            or state.canvas is not self.source_canvas
            or len(self.history.owner) != 4
            or self.history.owner[2] is not session
            or self.history.owner[0] is not state
            or self.history.owner[1] is not compiled
            or self.history.host is not state.edit_history
        ):
            raise RuntimeError("weighted terminal lost its exact BLOCK owner")
        session._check_block(compiled)
        if (
            force_finish
            or not outcome.weighted
            or outcome.accepted
            or outcome.reasons != (8 | int(self.require_nonempty))
            or outcome.transfers
            or outcome.remaining
            or self.chain is None
            or not self.history.disabled
        ):
            return None
        if (
            not self.history.drained
            or self.history.prompt_tail_len != state.canvas.prompt_tail_len
            or self.history.horizon != compiled.length
            or self.history.input_snapshot.ndim != 1
            or self.history.input_snapshot.numel() != state.canvas.tokens.numel()
            or self.history.prompt_tail_len + self.history.horizon
            != state.canvas.tokens.numel()
        ):
            raise RuntimeError("weighted terminal lost its drained snapshot")
        # The weighted TP status has already validated the finite backtrace
        # and proved that its thresholded transfer set is empty. No mutation
        # occurred; only the original DFA acceptance of the current tape
        # remains, not another weighted DP. Reject complex fallback reasons.
        self.terminal_replay_attempted = True
        tokens = tuple(
            int(t) for t in self.history.input_snapshot.detach().cpu().tolist()
        )
        accepted = compiled.accepted_replay(tokens[self.history.prompt_tail_len :])
        if accepted is not None:
            state.remember_accepted_replay(compiled, accepted)
        return accepted


@dataclass(slots=True)
class _DeviceFusedCertifiedMapStep(_DeviceWeightedStep):
    """Explicit proposal-feasibility policy with the maintained MAP fallback."""
    weighted_result: bool = False
    boolean_evaluated: bool = True
    certification_control: Any | None = None
    certification_workspace: Any | None = None

    def validate_certificate_receipt(self):
        work = self.certification_workspace
        if (self.certification_control is None or work is None or work.context is None
                or work.context.closed or not work.score_backing.live
                or work.tokens is not self.history.witness_tokens
                or work.status is not self.history.witness_status
                or work.owner[1] is not self.compiled or work.owner[2] is not self.history):
            raise RuntimeError("fused certificate lost its live exact BLOCK owner")
        work.context.lease.pipeline_identity()

    def accept(self, outcome):
        self.validate_certificate_receipt()
        if (outcome.structural and (self.native_control is None or not outcome.viable)
                or outcome.delegated or (not outcome.weighted and not outcome.viable)):
            raise RuntimeError("fused certificate published an undeclared result")
        self.weighted_result = outcome.weighted
        _DeviceProposalStep.accept(self, outcome)
        if outcome.structural:
            from llada_runtime.structural_runtime import committed
            committed()


@dataclass(slots=True)
class _DeviceNativeUnsafeWeightedStep(_DeviceWeightedStep):
    """One native-fast unsafe round; the next round still checks native edits."""

    require_nonempty: bool = True


@dataclass(slots=True)
class _DevicePreparedWeightedStep(_DeviceProposalStep):
    """Two device branches, one existing TP receipt and one history commit."""

    round_guard: Any | None = None
    guarded_round: int = 0
    original_step: Any | None = None
    numeric_workspace: Any | None = None
    resolved: bool = False
    weighted_handoff: bool = False
    first_result_taken: bool = False
    verified_receipt: Any | None = None
    semantic_workspace: Any | None = None

    def validate_pending_receipt(self):
        if (
            self.resolved
            or self.verified_receipt is not None
            or self.round_guard is None
            or self.round_guard.round_index != self.guarded_round
        ):
            raise RuntimeError("prepared MAP round reused or stale")

    def _resolve_once(self, outcome):
        if (
            self.resolved
            or self.round_guard is None
            or self.round_guard.round_index != self.guarded_round
            or self.verified_receipt is None
            or outcome is not self.verified_receipt
        ):
            raise RuntimeError("prepared MAP round reused or stale")
        self.resolved = True

    def accept(self, outcome):
        self._resolve_once(outcome)
        self.weighted_result = outcome.weighted
        super(_DevicePreparedWeightedStep, self).accept(outcome)

    def handoff(self, *, session, state, compiled, outcome, resample):
        self._resolve_once(outcome)
        self.weighted_handoff = outcome.weighted
        if outcome.weighted:
            # The original native record was retained BEFORE weighted output
            # reuse. Its Boolean verdict was false; never parse weighted rows
            # as native actions or resample merely to reconstruct that tape.
            return self.original_step.handoff(
                session=session,
                state=state,
                compiled=compiled,
                outcome=replace(outcome, weighted=False, viable=False),
                resample=resample,
            )
        return self.original_step.handoff(
            session=session,
            state=state,
            compiled=compiled,
            outcome=outcome,
            resample=resample,
        )

    def first_solve_handoff(self, *, session, state, compiled, generator, greedy):
        from ...runtime.torch.symbolic.planner_viterbi import PreparedMapHandoff
        from ...runtime.torch.symbolic.solver_workspace import tensor_storage_spec

        if (
            not self.weighted_handoff
            or self.first_result_taken
            or self.fallback_logits is None
            or (self.numeric_workspace is None)
            or (self.round_guard.round_index != self.guarded_round)
        ):
            raise RuntimeError("prepared MAP handoff lost the current result")
        self.first_result_taken = True
        if self.repeat_scores is not None and self.original_step.repeat_handoff:
            return None
        if self.sampling_workspace is not None:
            return self.sampling_workspace.handoff(
                state=state,
                session=session,
                compiled=compiled,
                generator=generator,
                guarded=True,
                receipt_owner=self,
            )
        if self.semantic_workspace is not None:
            if self.verified_receipt.reasons & 32:
                return None
            return self.semantic_workspace.handoff(
                state=state,
                session=session,
                compiled=compiled,
                generator=generator,
                greedy=greedy,
                receipt_owner=self,
            )
        return PreparedMapHandoff(
            self.round_guard,
            self.guarded_round,
            state,
            session,
            compiled,
            self.source_canvas,
            tensor_storage_spec(
                self.fallback_logits[self.source_canvas.prompt_tail_len :]
            ),
            generator,
            greedy,
            self.numeric_workspace,
            self,
            self.verified_receipt,
        )


def _launch_request_owned_nonstructural_full(
    block, session, compiled, logits, canvas, *, native_semantic_prefix=None
):
    """Deterministic full posterior; never silently substitute MAP/host bind."""
    from ...runtime.torch.symbolic.planner_full import PlannerFullWorkspace

    history = block.device_edit_history
    if history is None or history.disabled:
        raise RuntimeError("native full lost its request history")
    session._check_block(compiled)
    publication = session._native_planner_blocks.get(
        (compiled.session_revision, compiled.length, compiled.final_block)
    )
    workspace = block.device_planner_full_workspace
    if publication is None:
        if workspace is not None:
            raise RuntimeError("native full publication lost exact BLOCK identity")
        return None
    if (
        publication.start_state != compiled.start_state
        or publication.start_environment_id != compiled.start_environment_id
    ):
        raise RuntimeError("native full publication changed exact BLOCK identity")
    owner = (session, compiled, history, publication, compiled.session_revision)
    if workspace is None:
        if block.device_planner_full_unavailable:
            return None
        workspace = PlannerFullWorkspace.prepare_logits(
            owner=owner,
            bridge=publication.bridge,
            logits=logits,
            prompt_tail=canvas.prompt_tail_len,
            reserved=(
                session.mask_token_id,
                session.delete_token_id,
                session.split_token_id,
            ),
            requirements=_block_weighted_requirements(block, "alpha_beta_viterbi"),
            backing=_adopt_block_score_backing(block, owner),
        )
        if workspace is not None:
            try:
                admitted = (
                    workspace.prepare_semantic(
                        owner=owner,
                        publication=publication,
                        kernel=compiled.compiled.kernel,
                        source=logits,
                        **{"include_scalar": True}
                        if native_semantic_prefix.include_scalar_values
                        else {},
                    )
                    if native_semantic_prefix is not None
                    else workspace.prepare_marginals(
                        owner=owner,
                        publication=publication,
                        kernel=compiled.compiled.kernel,
                    )
                )
            except BaseException:
                workspace.release()
                workspace.score_backing.discard_preparation()
                raise
            if not admitted:
                workspace.release()
                workspace.score_backing.discard_preparation()
                workspace = None
        block.device_planner_full_workspace = workspace
        block.device_planner_full_unavailable = workspace is None
    if workspace is None:
        return None
    result = (
        workspace.run_semantic_logits(
            owner=owner,
            logits=logits,
            canvas=canvas.tokens,
            prefix=native_semantic_prefix,
        )
        if native_semantic_prefix is not None
        else workspace.run_logits(owner=owner, logits=logits, canvas=canvas.tokens)
    )
    block.device_viterbi_status = workspace.status
    return result


def _launch_request_owned_nonstructural_sampling(
    block,
    session,
    compiled,
    logits,
    canvas,
    *,
    generator,
    greedy,
):
    """Ordered posterior sampler using the current BLOCK ticket and generator."""
    from ...runtime.torch.symbolic.planner_sampling import PlannerSamplingWorkspace

    if generator is None and not greedy:
        return None  # Preserve the legacy global-generator random semantics.
    history = block.device_edit_history
    if history is None or history.disabled:
        raise RuntimeError("native sampling lost its request history")
    session._check_block(compiled)
    publication = session._native_planner_blocks.get(
        (compiled.session_revision, compiled.length, compiled.final_block),
    )
    workspace = block.device_planner_sampling_workspace
    if publication is None:
        if workspace is not None:
            raise RuntimeError("native sampling publication lost exact BLOCK identity")
        return None
    if (
        publication.start_state != compiled.start_state
        or publication.start_environment_id != compiled.start_environment_id
    ):
        raise RuntimeError("native sampling publication changed exact BLOCK identity")
    owner = session, compiled, history, publication, compiled.session_revision
    if workspace is None:
        if block.device_planner_sampling_unavailable:
            return None
        workspace = PlannerSamplingWorkspace.prepare_logits(
            owner=owner,
            publication=publication,
            logits=logits,
            generator=generator,
            greedy=greedy,
            prompt_tail=canvas.prompt_tail_len,
            reserved=(
                session.mask_token_id,
                session.delete_token_id,
                session.split_token_id,
            ),
            requirements=_block_weighted_requirements(
                block,
                "constrained_posterior_sample",
            ),
            backing=_adopt_block_score_backing(block, owner),
        )
        block.device_planner_sampling_workspace = workspace
        block.device_planner_sampling_unavailable = workspace is None
    if workspace is None:
        return None
    if workspace.generator is not generator:
        raise RuntimeError("native sampling changed its BLOCK probability semantics")
    sampled = workspace.run_logits(
        owner=owner,
        logits=logits,
        canvas=canvas.tokens,
        greedy=greedy,
    )
    block.device_viterbi_status = workspace.status
    return sampled, workspace.confidence, workspace.buffers[0]


def _launch_request_owned_nonstructural_viterbi(
    block, session, compiled, logits, *, native_semantic_prefix=None, certification=None, prepare_only=False
):
    """Launch MAP from one BLOCK's lazy, exact request-owned storage."""

    history = block.device_edit_history
    if history is None or history.disabled:
        raise RuntimeError("device Viterbi launch lost its request history")
    session._check_block(compiled)
    publication = getattr(session, "_native_planner_blocks", {}).get(
        (compiled.session_revision, compiled.length, compiled.final_block),
    )
    native_workspace = getattr(block, "device_planner_map_workspace", None)
    if native_workspace is not None or (
        publication is not None
        and not getattr(block, "device_planner_map_unavailable", False)
    ):
        from ...runtime.torch.symbolic.planner_viterbi import PlannerMapWorkspace

        if (
            publication is None
            or publication.start_state != compiled.start_state
            or publication.start_environment_id != compiled.start_environment_id
        ):
            raise RuntimeError("native MAP publication changed exact BLOCK identity")
        native_owner = (
            session,
            compiled,
            history,
            publication,
            compiled.session_revision,
        )
        if native_workspace is None:
            native_workspace = PlannerMapWorkspace.prepare(
                owner=native_owner,
                bridge=publication.bridge,
                logits=logits,
                tokens=history.witness_tokens,
                status=history.witness_status,
                reserved=(
                    session.mask_token_id,
                    session.delete_token_id,
                    session.split_token_id,
                ),
                requirements=_block_weighted_requirements(
                    block,
                    "native_fast_semantic_loss_local_confidence_viterbi"
                    if native_semantic_prefix is not None
                    else "block_viterbi",
                ),
                backing=_adopt_block_score_backing(block, native_owner),
            )
            if native_workspace is not None and native_semantic_prefix is not None:
                try:
                    admitted = native_workspace.prepare_semantic(
                        owner=native_owner,
                        publication=publication,
                        kernel=compiled.compiled.kernel,
                        source=logits,
                        include_scalar=native_semantic_prefix.include_scalar_values,
                    )
                except BaseException:
                    native_workspace.release()
                    native_workspace.score_backing.discard_preparation()
                    raise
                if not admitted:
                    native_workspace.release()
                    native_workspace.score_backing.discard_preparation()
                    native_workspace = None
            block.device_planner_map_workspace = native_workspace
            block.device_planner_map_unavailable = native_workspace is None
        if native_workspace is not None:
            block.device_viterbi_status = history.witness_status
            if prepare_only:
                return native_workspace
            if certification is not None:
                if native_semantic_prefix is not None:
                    raise RuntimeError("certificate cannot substitute a semantic objective")
                control = native_workspace.run_certified(owner=native_owner, logits=logits,
                    candidate_tokens=certification[0], holes=certification[1], packet=certification[2])
                if control is not None:
                    return (native_workspace.result, native_workspace.confidence, native_workspace.normalizers, control)
                return (*native_workspace.run(owner=native_owner, logits=logits,
                    tokens=history.witness_tokens, status=history.witness_status), None)
            run = (
                native_workspace.run_semantic
                if native_semantic_prefix is not None
                else native_workspace.run
            )
            return run(
                owner=native_owner,
                logits=logits,
                tokens=history.witness_tokens,
                status=history.witness_status,
                **(
                    {"prefix": native_semantic_prefix}
                    if native_semantic_prefix is not None
                    else {}
                ),
            )
    # One numeric infrastructure only. A rejected native admission is handed
    # back without building a second legacy executor or launching a second
    # solver. Unsupported inputs remain the exact controller's responsibility.
    return None


def _try_native_unsafe_weighted_step(settings, block, step, outcome):
    """Lazy first-miss bridge after the existing Boolean TP verdict.

    The serving proposal gate already excludes external committed/frozen
    inputs and force/activation rounds. Native-fast MAP supplies zero priors;
    structural, repeated-state and unsupported semantic/prefix controllers
    remain on their exact original path. This does not retire/rebind the
    Boolean history owner. Each later round must still check native proposals:
    a previous nonstructural unsafe verdict cannot certify future InDel edits.
    """
    semantic = _guarded_semantic_algorithm(settings.decoding.algorithm)
    global_semantic = semantic and (
        not settings.decoding.algorithm.uses_local_confidence_semantic_loss
    )
    if (
        settings.decoding.algorithm
        is not ConstraintDecodingAlgorithm.NATIVE_FAST_BLOCK_VITERBI
        and (not semantic)
        or type(step) is not _DeviceProposalStep
        or outcome.accepted
        or outcome.viable
        or outcome.weighted
        or (outcome.reasons != 0)
        or (not step.require_nonempty)
        or (not step.boolean_evaluated)
        or (not settings.decoding.allow_t2t)
        or block.device_edit_disabled
        or (
            not (
                weighted_posterior_device_available(semantic_transport=True)
                if global_semantic
                else weighted_viterbi_device_available(semantic_transport=True)
                if semantic
                else weighted_viterbi_device_available()
            )
        )
    ):
        return None
    if semantic and (not _device_proposal_settings_supported(settings)):
        return None
    session = block.grammar._session
    state, compiled, history = (step.state, step.compiled, step.history)
    if (
        state is not block.state
        or compiled is not block.compiled
        or state.canvas is not step.source_canvas
        or (history is not block.device_edit_history)
        or (history.host is not state.edit_history)
        or history.disabled
        or (step.outputs is None)
        or (step.fallback_logits is None)
    ):
        raise RuntimeError("native unsafe weighted continuation lost its exact owner")
    key = (compiled.session_revision, compiled.length, compiled.final_block)
    publication = session._native_planner_blocks.get(key)
    native = publication
    history.validate((state, compiled, session, native))
    session._check_block(compiled)
    if history.count >= history.rows.shape[0]:
        return None
    canvas = step.source_canvas
    if not canvas.tokens.is_cuda:
        return None
    logits = step.fallback_logits[canvas.prompt_tail_len :]
    outputs, candidate, record = (
        step.outputs,
        step.candidate_canvas,
        step.device_record,
    )
    workspace = semantic_workspace = None
    if semantic:
        import torch
        from ...runtime.torch.symbolic.semantic_device import (
            NativeSemanticDeviceWorkspace,
        )

        if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return None
        semantic_workspace = block.device_semantic_workspace
        if semantic_workspace is None:
            semantic_workspace = NativeSemanticDeviceWorkspace(
                (state, compiled, session, history),
                (
                    session.mask_token_id,
                    session.delete_token_id,
                    session.split_token_id,
                ),
                KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ARGUMENT_BEGIN],
                settings.decoding.semantic_loss_include_scalar_values,
                global_confidence=global_semantic,
                algorithm=settings.decoding.algorithm.value,
            )
        elif (
            semantic_workspace.include_scalar_values
            != settings.decoding.semantic_loss_include_scalar_values
            or semantic_workspace.algorithm != settings.decoding.algorithm.value
            or (semantic_workspace.global_confidence != global_semantic)
        ):
            raise RuntimeError("semantic device policy changed within BLOCK")
        semantic_workspace.retain(step)
        if global_semantic:
            _block_weighted_requirements(block, settings.decoding.algorithm)
            numerical = _launch_request_owned_nonstructural_full(
                block,
                session,
                compiled,
                logits,
                canvas,
                native_semantic_prefix=semantic_workspace.prefix,
            )
        else:
            numerical = _launch_request_owned_nonstructural_viterbi(
                block,
                session,
                compiled,
                logits,
                native_semantic_prefix=semantic_workspace.prefix,
            )
        if numerical is None:
            semantic_workspace.release()
            return None
        chain, scores, normalizers = numerical
        if global_semantic:
            semantic_workspace.published_full(
                logits=logits,
                numerical=numerical,
                full=block.device_planner_full_workspace,
            )
        else:
            semantic_workspace.published_map(
                logits=logits,
                numerical=numerical,
                workspace=block.device_planner_map_workspace,
            )
        block.device_semantic_workspace = semantic_workspace
    else:
        numerical = _launch_request_owned_nonstructural_viterbi(
            block, session, compiled, logits
        )
        if numerical is None:
            return None
        chain, scores, normalizers = numerical
    profile = session.profile
    transfer = (
        run_weighted_posterior_transfer_into
        if global_semantic
        else run_weighted_viterbi_transfer_into
    )
    transfer(
        canvas.tokens,
        canvas.slot_kinds,
        canvas.origin_mask,
        chain.viterbi_tokens,
        scores,
        normalizers,
        block.device_viterbi_status,
        history.packet,
        *outputs,
        history.input_snapshot,
        history.rows,
        history.count,
        canvas.prompt_tail_len,
        profile.mask_token_id,
        profile.delete_token_id,
        profile.split_token_id,
        int(SlotKind.TOKEN_EDITABLE),
        int(SlotKind.MASK_ACTIVE),
        settings.m2t_threshold,
        settings.t2t_margin_threshold,
        **{"semantic_transport": True} if semantic else {},
    )
    prepared = (
        block.device_planner_full_workspace
        if global_semantic
        else block.device_planner_map_workspace
    )
    if prepared is not None and prepared.score_backing.can_prepare_guard:
        from ...runtime.torch.symbolic.solver_workspace import PreparedWeightedRound

        if prepared.round_guard is None:
            prepared.round_guard = PreparedWeightedRound.allocate(
                prepared.owner, prepared.module, step, retained=semantic_workspace
            )
    state.viability_cycle_break_active = True
    return _DeviceNativeUnsafeWeightedStep(
        state,
        compiled,
        history,
        candidate,
        record,
        block.device_viterbi_status,
        outputs=outputs,
        source_canvas=canvas,
        chain=chain,
        resample=step.resample,
        fallback_logits=step.fallback_logits,
        native_proposals=step.native_proposals,
        sampling_workspace=workspace,
        native_proposal_step=step if semantic else None,
        native_proposal_outcome=outcome if semantic else None,
        semantic_workspace=semantic_workspace,
    )


def _try_prepared_weighted_step(settings, block, step, logits):
    """Shared prepared control; numeric requirements retain their exact policy."""
    semantic = _guarded_semantic_algorithm(settings.decoding.algorithm)
    global_semantic = semantic and (
        not settings.decoding.algorithm.uses_local_confidence_semantic_loss
    )
    if (
        settings.decoding.algorithm
        is not ConstraintDecodingAlgorithm.NATIVE_FAST_BLOCK_VITERBI
        and (not semantic)
        or not settings.decoding.allow_t2t
        or (not step.boolean_evaluated)
        or (not step.require_nonempty)
        or block.device_edit_disabled
    ):
        return step
    workspace = (
        block.device_planner_full_workspace
        if global_semantic
        else block.device_planner_map_workspace
    )
    if workspace is None or workspace.round_guard is None:
        return step
    session, compiled, history = (block.grammar._session, step.compiled, step.history)
    publication = session._native_planner_blocks.get(
        (compiled.session_revision, compiled.length, compiled.final_block)
    )
    owner = (session, compiled, history, publication, compiled.session_revision)
    if (
        step.state is not block.state
        or compiled is not block.compiled
        or history is not block.device_edit_history
        or (step.state.canvas is not step.source_canvas)
        or (publication is None)
        or (publication.start_state != compiled.start_state)
        or (publication.start_environment_id != compiled.start_environment_id)
    ):
        raise RuntimeError("prepared MAP publication changed exact BLOCK identity")
    session._check_block(compiled)
    history.validate((step.state, compiled, session, publication))
    if history.disabled or history.count >= history.rows.shape[0]:
        return step
    canvas = step.source_canvas
    outputs, candidate, record = (
        step.outputs,
        step.candidate_canvas,
        step.device_record,
    )
    guard = workspace.round_guard
    guard.begin(owner, step)
    semantic_workspace = block.device_semantic_workspace if semantic else None
    if semantic and semantic_workspace is None:
        raise RuntimeError("prepared semantic lost its original BLOCK prefix")
    if semantic:
        if (
            semantic_workspace.global_confidence != global_semantic
            or semantic_workspace.algorithm != settings.decoding.algorithm.value
            or (
                semantic_workspace.include_scalar_values
                != settings.decoding.semantic_loss_include_scalar_values
            )
        ):
            raise RuntimeError("prepared semantic policy changed within BLOCK")
        semantic_workspace.retain(step, retained=guard)
    prefix = semantic_workspace.prefix if semantic else None
    local_logits = logits[canvas.prompt_tail_len :]
    if global_semantic:
        numerical = workspace.run_prepared(
            owner=owner,
            logits=local_logits,
            canvas=canvas.tokens,
            guard=guard,
            prefix=prefix,
        )
        semantic_workspace.published_full(
            logits=local_logits, numerical=numerical, full=workspace
        )
    else:
        numerical = workspace.run_prepared(
            owner=owner,
            logits=local_logits,
            tokens=history.witness_tokens,
            status=history.witness_status,
            guard=guard,
            prefix=prefix,
        )
        if semantic:
            semantic_workspace.published_map(
                logits=local_logits, numerical=numerical, workspace=workspace
            )
    chain, scores, normalizers = numerical
    profile = session.profile
    transfer = (
        run_weighted_posterior_transfer_into
        if global_semantic
        else run_weighted_viterbi_transfer_into
    )
    transfer(
        canvas.tokens,
        canvas.slot_kinds,
        canvas.origin_mask,
        chain.viterbi_tokens,
        scores,
        normalizers,
        workspace.status,
        history.packet,
        *outputs,
        history.input_snapshot,
        history.rows,
        history.count,
        canvas.prompt_tail_len,
        profile.mask_token_id,
        profile.delete_token_id,
        profile.split_token_id,
        int(SlotKind.TOKEN_EDITABLE),
        int(SlotKind.MASK_ACTIVE),
        settings.m2t_threshold,
        settings.t2t_margin_threshold,
        round_control=guard.control,
        **{"semantic_transport": True} if semantic else {},
    )
    return _DevicePreparedWeightedStep(
        step.state,
        compiled,
        history,
        candidate,
        record,
        workspace.status,
        require_nonempty=True,
        boolean_evaluated=True,
        outputs=outputs,
        source_canvas=canvas,
        native_proposals=step.native_proposals,
        original_step=step,
        round_guard=guard,
        guarded_round=guard.round_index,
        numeric_workspace=workspace,
        semantic_workspace=semantic_workspace,
        sampling_workspace=None,
        native_control=None,
    )


def _retire_device_edit_history(block: _ConstraintBlock) -> None:
    block.device_edit_disabled = True
    if block.device_edit_history is not None:
        block.device_edit_history.drain()
    # These tensors and executors are valid only for the exact live BLOCK.
    # Dropping every reference here prevents a fallback/cancelled transaction
    # from becoming a later reroot's accidental workspace or start cell.
    block.device_viterbi_status = None
    _release_device_planner_map_workspace(block)


def _release_device_planner_map_workspace(block):
    backing = getattr(block, "device_planner_score_backing", None)
    if backing is not None:
        backing.discard_preparation()
        block.device_planner_score_backing = None
    workspace = getattr(block, "device_planner_map_workspace", None)
    if workspace is not None:
        workspace.release()
        block.device_planner_map_workspace = None
    full = getattr(block, "device_planner_full_workspace", None)
    if full is not None:
        full.release()
        block.device_planner_full_workspace = None
    sampling = getattr(block, "device_planner_sampling_workspace", None)
    if sampling is not None:
        sampling.release()
        block.device_planner_sampling_workspace = None
    semantic = getattr(block, "device_semantic_workspace", None)
    if semantic is not None:
        semantic.release()
        block.device_semantic_workspace = None
    block.structural_workspace = None


def _block_weighted_requirements(
    block, compatibility_algorithm: str
) -> SolverRequirements:
    # Production attaches this immutable policy at BLOCK creation. Legacy
    # direct callers/tests resolve once on first use, never once per round.
    plan = getattr(block, "solver_requirements", None)
    if plan is None:
        plan = solver_requirements(compatibility_algorithm)
        block.solver_requirements = plan
    if not plan.weighted:
        if plan.unsafe is None:
            raise RuntimeError("Boolean plan has no declared weighted continuation")
        plan = plan.unsafe
    return plan


def _prepare_block_score_backing(block, settings, geometry):
    """Model-thread preparation only; STAGED tickets are never consumed here."""
    import torch
    from ...native import cooperative_beta
    from ...runtime.torch.symbolic.solver_plan import NumericDomain
    from ...runtime.torch.symbolic.solver_workspace import BlockScoreWorkspace

    if (
        block is None
        or geometry is None
        or block.device_planner_score_backing is not None
        or (not _direct_weighted_algorithm(settings.decoding.algorithm))
        or (not _device_proposal_settings_supported(settings))
        or (not block.device_proposal_transport)
        or (block.device_edit_history is None)
        or block.device_edit_history.disabled
        or (block.state is None)
        or (block.native_planner_publication is None)
    ):
        return
    plan = block.solver_requirements
    if (
        plan is None
        or not plan.weighted
        or plan.missing_primitives
        or plan.unsupported_features
    ):
        return
    scalars = block.sampling_scalars
    if (
        scalars is None
        or (
            _direct_sampling_algorithm(settings.decoding.algorithm)
            and (not _device_sampling_scalars_supported(scalars, geometry[0]))
        )
        or (
            not _direct_sampling_algorithm(settings.decoding.algorithm)
            and scalars.temperature != 0.0
        )
    ):
        return
    session, publication = (block.grammar._session, block.native_planner_publication)
    if (
        session is None
        or session._native_planner_blocks.get(publication.key) is not publication
    ):
        raise RuntimeError("BLOCK score preparation lost request publication")
    module = cooperative_beta._native_module()
    if module is None:
        return
    vocabulary, dtype = geometry
    canvas = block.state.canvas
    if (
        int(canvas.tokens.numel()) - canvas.prompt_tail_len != publication.key[1]
        or canvas.prompt_tail_len != block.prompt_tail_len
    ):
        raise RuntimeError("BLOCK score preparation changed authoritative horizon")
    owner = (
        session,
        block.state,
        block.device_edit_history,
        publication,
        publication.key,
    )
    try:
        block.device_planner_score_backing = BlockScoreWorkspace.allocate_geometry(
            owner=owner,
            requirements=plan,
            module=module,
            shape=(publication.key[1], vocabulary),
            dtype=dtype,
            device=canvas.tokens.device,
            prompt_tail=0
            if plan.domain is NumericDomain.LOG_SCORE
            else canvas.prompt_tail_len,
            reserved=(
                session.mask_token_id,
                session.delete_token_id,
                session.split_token_id,
            ),
        )
        if block.device_planner_score_backing is not None:
            lease = block.device_planner_score_backing.resource_lease
            if lease is not None:
                block.score_resource_leases += (lease,)
    except torch.OutOfMemoryError:
        block.device_planner_score_backing = None


def _adopt_block_score_backing(block, owner):
    """Once authoritative topology exists, bind pending geometry to that BLOCK."""
    from ...runtime.torch.symbolic.solver_workspace import validate_block_owner

    backing = getattr(block, "device_planner_score_backing", None)
    if backing is None:
        return None
    session, compiled, history, publication, revision = owner
    session._check_block(compiled)
    if (
        block.grammar._session is not session
        or block.device_edit_history is not history
        or block.native_planner_publication is not publication
        or session._native_planner_blocks.get(publication.key) is not publication
        or publication.key != (revision, compiled.length, compiled.final_block)
        or publication.start_state != compiled.start_state
        or publication.start_environment_id != compiled.start_environment_id
    ):
        raise RuntimeError("prepared BLOCK scores lost authoritative request identity")
    expected = (
        (session, block.state, history, publication, publication.key)
        if backing.owner[1] is block.state
        else owner
    )
    validate_block_owner(backing.owner, expected, backing if backing.live else None)
    backing.owner = owner
    block.device_planner_score_backing = None
    return backing


def _direct_sampling_algorithm(algorithm: ConstraintDecodingAlgorithm) -> bool:
    return algorithm in {ConstraintDecodingAlgorithm.CONSTRAINED_POSTERIOR_SAMPLE}


def _guarded_semantic_algorithm(algorithm: ConstraintDecodingAlgorithm) -> bool:
    return algorithm in {
        ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_LOCAL_CONFIDENCE_VITERBI,
        ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_GLOBAL_MARGINAL_VITERBI,
    }


def _validate_device_result_kind(algorithm, outcome, *, leader, step, certificate_enabled=False, structural_enabled=False):
    """The main TP loop accepts only a declared controller and its receipt."""
    if certificate_enabled and algorithm is ConstraintDecodingAlgorithm.BLOCK_VITERBI:
        if (outcome.structural and (not structural_enabled or not outcome.viable)
                or outcome.delegated or not (outcome.weighted or outcome.viable)):
            raise RuntimeError("certified MAP received an undeclared TP result")
        if leader:
            if type(step) is _DeviceWeightedStep and outcome.weighted:
                return  # Unsupported admission retained the ordinary MAP producer.
            if type(step) is not _DeviceFusedCertifiedMapStep:
                raise RuntimeError("certificate receipt lost its declared producer")
            if outcome.structural and step.native_control is None:
                raise RuntimeError("structural certificate lost its native producer")
            step.validate_certificate_receipt()
        return
    guarded = (
        algorithm is ConstraintDecodingAlgorithm.NATIVE_FAST_BLOCK_VITERBI
        or _guarded_semantic_algorithm(algorithm)
    )
    prepared = type(step) is _DevicePreparedWeightedStep
    if (outcome.structural or outcome.delegated) and (not guarded or leader):
        raise RuntimeError("TP native structural decision lost its declared producer")
    if (
        leader
        and prepared
        and (
            not guarded
            or step.resolved
            or step.verified_receipt is not outcome
            or (step.round_guard is None)
            or (step.round_guard.round_index != step.guarded_round)
        )
    ):
        raise RuntimeError("TP prepared decision lost its exact receipt")
    if outcome.weighted != _direct_weighted_algorithm(algorithm) and (
        not (outcome.weighted and guarded and (not leader or prepared))
    ):
        raise RuntimeError("TP decision result kind disagrees with the controller")


def _device_sampling_scalars_supported(
    scalars: _SamplingScalars, vocabulary_size: int
) -> bool:
    # Initial exact admission. Other score transforms retain the original
    # controller, before the native sampler can consume any RNG.
    # SGLang normalizes greedy's top_k to 1 and -1 to TOP_K_ALL. The old
    # controller ignores all filters at temperature zero; preserve that.
    return scalars.temperature == 0.0 or (
        scalars.temperature == 1.0
        and (
            scalars.top_k is None
            or scalars.top_k <= 0
            or scalars.top_k >= vocabulary_size
        )
        and (scalars.top_p is None or scalars.top_p == 1.0)
    )


def _device_proposal_sampling_supported(
    algorithm, scalars, vocabulary_size
):
    """Admit score consumers without resampling the model's native proposal.

    MAP/semantic guards consume the already sampled SGLang proposal and the
    same temperature/top-k/top-p transformed logits as the exact controller.
    They do not consume solver RNG. Ordered posterior samplers, in contrast,
    keep their narrower, independently validated sampling contract.
    """
    if _direct_sampling_algorithm(algorithm):
        return _device_sampling_scalars_supported(scalars, vocabulary_size)
    return scalars.temperature == 0.0 or (
        algorithm is ConstraintDecodingAlgorithm.NATIVE_FAST_BLOCK_VITERBI
        or _guarded_semantic_algorithm(algorithm)
    )


def _direct_weighted_algorithm(algorithm: ConstraintDecodingAlgorithm) -> bool:
    return algorithm in {
        ConstraintDecodingAlgorithm.BLOCK_VITERBI,
        ConstraintDecodingAlgorithm.ALPHA_BETA_VITERBI,
    } or _direct_sampling_algorithm(algorithm)


def _native_planner_plan_supported(settings: LLaDABlockPolicy) -> bool:
    return _runtime_execution_plan(settings) in {"boolean", "viterbi"} or (
        (
            settings.decoding.algorithm
            is ConstraintDecodingAlgorithm.ALPHA_BETA_VITERBI
            or _direct_sampling_algorithm(settings.decoding.algorithm)
        )
        and _device_proposal_settings_supported(settings)
    )


def _device_proposal_settings_supported(settings: LLaDABlockPolicy) -> bool:
    decoding = settings.decoding
    if (_guarded_semantic_algorithm(decoding.algorithm)
            or _direct_weighted_algorithm(decoding.algorithm)):
        return decoding.allow_t2t
    return True


@dataclass(frozen=True, slots=True)
class _PreparedConstraintBlock:
    compiled: Any
    submitted_ns: int
    worker_started_ns: int
    compile_started_ns: int
    compile_finished_ns: int
    layout_started_ns: int | None = None
    layout_finished_ns: int | None = None
    layout_host_preparation: Any | None = None
    layout_prepared: bool = False
    layout_device_prepared: bool = False
    layout_bind_started_ns: int | None = None
    layout_bind_finished_ns: int | None = None
    layout_audit: Any | None = None
    layout_executor: Any | None = None
    layout_completion_event: Any | None = None
    layout_slab_lease: _ExecutorSlabLease | None = None


def _discard_prepared_constraint_block(prepared: _PreparedConstraintBlock) -> None:
    lease = prepared.layout_slab_lease
    event = prepared.layout_completion_event
    if lease is not None:
        if event is None:
            raise RuntimeError("slab preparation lost its completion event")
        lease.release_after(event)


def _cancel_constraint_block_preparation(block: _ConstraintBlock) -> None:
    future = block.preparation
    block.preparation = None
    if future is None or future.cancel():
        return

    def discard(completed: Future[Any]) -> None:
        try:
            prepared = completed.result()
        except BaseException:  # noqa: BLE001 - completed cancellation has no slab result to retire
            return
        _discard_prepared_constraint_block(prepared)

    future.add_done_callback(discard)


def _release_native_planner_publication(block: _ConstraintBlock) -> None:
    _release_device_planner_map_workspace(block)
    publication = block.native_planner_publication
    if publication is None:
        block.native_topology_preparation = None
        return
    # A replay may never have occurred on an eager/error path. Consume the
    # one-shot thread-local arm before its generation can reach another BLOCK.
    disarm_planner_dma_replay()
    session = block.grammar._session
    if session is not None:
        session.release_native_planner_block(publication)
    block.native_planner_publication = None
    block.native_topology_preparation = None


def _release_constraint_block_slab(block: _ConstraintBlock) -> None:
    publication = block.executor_slab_publication
    if publication is None:
        return
    import torch

    lease = publication.owner
    session = getattr(publication, "session", None)
    cleanup_error: BaseException | None = None
    try:
        if session is None:
            raise RuntimeError("slab-backed constraint block lost its session")
        discard_status = session.discard_transient_executor_for_block(publication)
        if discard_status not in {
            "removed",
            "already_absent",
            "replaced_by_other_owner",
        }:
            raise RuntimeError("transient executor discard was not proven safe")
    except BaseException as exc:  # noqa: BLE001 - retain uncertain lease through unwinding
        cleanup_error = exc
    if cleanup_error is None:
        try:
            with torch.cuda.device(lease.slot.device):
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(lease.slot.device))
            lease.release_after(event)
            block.executor_slab_publication = None
        except BaseException as exc:  # noqa: BLE001 - preserve original failure and retain lease
            cleanup_error = exc
    if cleanup_error is not None:
        # An uncertain unpublish must never make the slot reusable.  During
        # exception unwinding preserve the original failure, but retain the
        # lease and report this fail-closed leak for diagnosis.
        if sys.exc_info()[0] is not None:
            LOGGER.error(
                "constraint slab cleanup failed while preserving an active error",
                exc_info=(
                    type(cleanup_error),
                    cleanup_error,
                    cleanup_error.__traceback__,
                ),
            )
            return
        raise cleanup_error


def _bind_prepared_executor_on_cuda_stream(
    *,
    session: Any,
    compiled: Any,
    device: object,
    host_preparation: Any | None,
    execution_plan: str,
) -> tuple[Any, int, int]:
    """Bind one executor on a private stream and publish it only when ready."""

    import torch

    target_device = torch.device(device)
    if target_device.type != "cuda":
        raise ValueError("device runtime prewarm requires a CUDA device")
    with _DEVICE_PREWARM_LOCK:
        stream = torch.cuda.Stream(device=target_device)
        with (
            torch.inference_mode(),
            torch.cuda.device(target_device),
            torch.cuda.stream(stream),
        ):
            bind_started_ns = time_ns()
            audit = session.bind_prepared_executor_for_block(
                compiled,
                target_device,
                host_preparation,
                execution_plan=execution_plan,
                # The cache builder invokes this after its final device
                # operation and before publishing the executor.  A post-bind
                # synchronize is too late: another request could observe
                # incomplete tensors.
                device_completion_barrier=stream.synchronize,
            )
            bind_finished_ns = time_ns()
    return audit, bind_started_ns, bind_finished_ns


def _prepare_constraint_block(
    *,
    session: Any,
    length: int,
    topology_preparation: _CachedBlockTopology | None = None,
    submitted_ns: int | None = None,
    device: object | None = None,
    execution_plan: str = "full",
    device_prewarm: bool = False,
) -> _PreparedConstraintBlock:
    """Prepare topology and its first executor alongside model forward."""

    effective_submitted_ns = (
        (time_ns() if submitted_ns is None else submitted_ns)
        if topology_preparation is None
        else topology_preparation.submitted_ns
    )
    if topology_preparation is None:
        worker_started_ns = time_ns()
        compile_started_ns = time_ns()
        compiled = session.compile_block(length, final_block=False)
        compile_finished_ns = time_ns()
    else:
        worker_started_ns = topology_preparation.resolved_ns
        compile_started_ns = topology_preparation.resolved_ns
        compile_finished_ns = topology_preparation.resolved_ns
        compiled = topology_preparation.compiled
    layout_started_ns = None
    layout_finished_ns = None
    layout_host_preparation = None
    layout_prepared = False
    layout_device_prepared = False
    layout_bind_started_ns = None
    layout_bind_finished_ns = None
    layout_audit = None
    layout_executor = None
    layout_completion_event = None
    layout_slab_lease = None
    if device is not None:
        layout_started_ns = time_ns()
        layout_host_preparation = session.prepare_executor_host_plan_for_block(
            compiled,
            device,
            execution_plan=execution_plan,
            prepare_classifier_block_plan=device_prewarm,
        )
        layout_finished_ns = time_ns()
        layout_prepared = True
        if device_prewarm:
            if (
                _runtime_async_slab_bind_enabled()
                and layout_host_preparation is not None
            ):
                import torch

                from ...runtime.torch.symbolic.parametric_chain import (
                    prepare_parametric_executor_device_transfer,
                )

                transfer = prepare_parametric_executor_device_transfer(
                    compiled.compiled.kernel,
                    session.compiler,
                    layout_host_preparation.host_plan,
                    terminal_coordinates=(
                        (
                            session.compiler.padding.local_core_id,
                            session.compiler.padding.continuation_id,
                            0,
                        ),
                    )
                    if compiled.final_block
                    else None,
                    terminal_mode=compiled.terminal_mode,
                )
                layout_slab_lease = _EXECUTOR_SLAB_POOL.acquire(
                    device,
                    transfer.nbytes,
                    require_prewarmed=True,
                )
                if layout_slab_lease is not None:
                    slot = layout_slab_lease.slot
                    try:
                        transfer.fill_pinned(slot.host)
                        layout_bind_started_ns = time_ns()
                        with (
                            torch.inference_mode(),
                            torch.cuda.device(slot.device),
                            torch.cuda.stream(slot.stream),
                        ):
                            slot.target[: transfer.nbytes].copy_(
                                slot.host[: transfer.nbytes],
                                non_blocking=True,
                            )
                            bindings = transfer.bindings(
                                slot.target,
                                owner=layout_slab_lease,
                            )
                            layout_executor, layout_audit = session.build_transient_executor_for_block(
                                compiled,
                                device,
                                layout_host_preparation,
                                bindings,
                                execution_plan=execution_plan,
                            )
                            layout_completion_event = torch.cuda.Event()
                            layout_completion_event.record(slot.stream)
                        layout_bind_finished_ns = time_ns()
                        layout_device_prepared = True
                    except BaseException:
                        with (
                            torch.cuda.device(slot.device),
                            torch.cuda.stream(slot.stream),
                        ):
                            failed_event = torch.cuda.Event()
                            failed_event.record(slot.stream)
                        layout_slab_lease.release_after(failed_event)
                        raise
            if not layout_device_prepared:
                (
                    layout_audit,
                    layout_bind_started_ns,
                    layout_bind_finished_ns,
                ) = _bind_prepared_executor_on_cuda_stream(
                    session=session,
                    compiled=compiled,
                    device=device,
                    host_preparation=layout_host_preparation,
                    execution_plan=execution_plan,
                )
                layout_device_prepared = True
    return _PreparedConstraintBlock(
        compiled=compiled,
        submitted_ns=effective_submitted_ns,
        worker_started_ns=worker_started_ns,
        compile_started_ns=compile_started_ns,
        compile_finished_ns=compile_finished_ns,
        layout_started_ns=layout_started_ns,
        layout_finished_ns=layout_finished_ns,
        layout_host_preparation=layout_host_preparation,
        layout_prepared=layout_prepared,
        layout_device_prepared=layout_device_prepared,
        layout_bind_started_ns=layout_bind_started_ns,
        layout_bind_finished_ns=layout_bind_finished_ns,
        layout_audit=layout_audit,
        layout_executor=layout_executor,
        layout_completion_event=layout_completion_event,
        layout_slab_lease=layout_slab_lease,
    )



_EXECUTOR_SLAB_POOL = _ExecutorSlabPool()

@dataclass(frozen=True, slots=True)
class BlockDecision:
    """Host-visible round result; retry means one more existing collective."""
    changed: bool
    done: bool
    original_masks_present: bool
    retry: bool = False
    previous_tokens: Any = None
    terminal_repaired: bool = False


class LLaDARequest:
    """Opaque parser checkpoint and RNG owner, reusable across decoding blocks."""
    def __init__(self, session, profile, *, metadata=None, require_tool_call=True):
        self._session = session
        self._profile = profile
        self._metadata = dict(metadata or {})
        self._require_tool_call = require_tool_call
        self._complete = False
        self._auto_prefix = not require_tool_call
        self._sampling_device = self._sampling_seed = self._sampling_generator = None
        self._blocks = []

    @classmethod
    def replica(cls, *, vocab_size, block_size, eos_token_ids=None, require_tool_call=True):
        profile = LLaDA22Profile(vocab_size=vocab_size, block_size=block_size)
        if eos_token_ids and set(eos_token_ids) != {profile.eos_token_id}:
            raise ValueError("EOS tokens do not match the LLaDA2.2 profile")
        return cls(None, profile, require_tool_call=require_tool_call)

    def fresh(self):
        session = self._session
        return type(self)(None if session is None else ParametricKimiBlockSession(
            session.program, session.cache, profile=self._profile), self._profile,
            metadata=self._metadata, require_tool_call=self._require_tool_call)

    @property
    def mask_token_id(self):
        return self._profile.mask_token_id

    @property
    def eos_token_id(self):
        return self._profile.eos_token_id

    @property
    def control_token_ids(self):
        return self._profile.delete_token_id, self._profile.split_token_id

    @property
    def complete(self):
        return self._complete or (self._session is not None and self._session.complete)

    @property
    def can_defer_auto_constraint(self):
        if self._complete or not self._auto_prefix:
            return False
        if self._session is None:
            return not self._require_tool_call
        eligible = self._session.can_defer_auto_constraint
        if not eligible:
            self._auto_prefix = False
        return eligible

    def synchronize_completion(self, complete, *, auto_prefix=False):
        self._complete, self._auto_prefix = complete, auto_prefix

    def diagnostics(self):
        """Optional immutable-value diagnostics; no compiler/cache owner escapes."""
        return dict(self._metadata)

    def cache_statistics(self):
        if self._session is None:
            return None
        from dataclasses import asdict
        return asdict(self._session.cache.snapshot())

    @property
    def needs_graph_enqueue_notification(self):
        return _runtime_async_slab_bind_enabled() and _native_planner_release_mode() == "graph"

    def prepare_device(self, device):
        import torch
        target = torch.device(device)
        if (self._session is not None and target.type == "cuda"
            and _runtime_layout_prewarm_enabled() and _runtime_device_prewarm_enabled()
            and _runtime_async_slab_bind_enabled()):
            _EXECUTOR_SLAB_POOL.prewarm(target)

    def _sampling_generator_for(self, *, device, seed):
        if seed is None:
            return None
        device_name = str(device)
        if self._sampling_generator is None:
            import torch
            self._sampling_seed, self._sampling_device = seed, device_name
            self._sampling_generator = torch.Generator(device=device).manual_seed(seed)
        elif self._sampling_seed != seed or self._sampling_device != device_name:
            raise RuntimeError("request sampling identity changed while decoding")
        return self._sampling_generator

    def create_block(self, *, policy, leader, collective_transport, trace=None):
        """Create the opaque cleanup owner before any asynchronous admission."""
        for previous in tuple(self._blocks):
            previous.close()
        block = LLaDABlock(self, policy, leader=leader,
                          collective_transport=collective_transport, trace=trace)
        self._blocks.append(block)
        return block


class LLaDABlock:
    """One exact block operation across preparation, decisions and retirement.

    Numeric workspaces, native receipts and parser coordinates remain private.
    The host supplies native proposal/score transforms lazily and transports a
    packet at its existing collective boundary; resolving it never resamples a
    proposal just to reconstruct an earlier decision.
    """
    def __init__(self, request, policy, *, leader, collective_transport, trace=None):
        self._request = request
        self._policy = policy
        self._leader = leader
        self._transport_enabled = collective_transport
        self._trace = trace
        self._trace_enabled = trace is not None
        self._data = None
        self._pending = None
        self._changed = self._done = False
        self._terminal_repaired = False
        self._aligned = None
        self._previous_tokens = None
        self._round_inputs = None
        self._exchange_index = 0
        self._resolution_error = None
        self._deferred_device_preparation = None
        self._deferred_score_geometry = None

        self._prebroadcast_terminal_miss = None

    def _emit(self, event, values):
        if self._trace is not None:
            self._trace(event, values)

    def _record_compile(self, key, **values):
        self._emit("compile", values)

    def _record_layout(self, key, **values):
        self._emit("layout", values)

    def _measure(self, key, phase, function):
        if not self._trace_enabled:
            return function()
        start = time_ns()
        try:
            return function()
        finally:
            self._emit("phase", dict(phase=phase, start=start, stop=time_ns()))

    def _record_step(self, step):
        if self._trace_enabled:
            self._emit("step", dict(viability_gate_round=step.viability_gate_round,
                viability_gate_full_batch_safe=step.viability_gate_full_batch_safe,
                viability_gate_viterbi_fallback=step.viability_gate_viterbi_fallback))

    def _record_solution(self, solution):
        if self._trace_enabled and solution is not None:
            self._emit("solution", dict(solution.audit))

    def _try_stage_native_planner_block(self, session, length, device, *, release_after_replay):
        try:
            return session.stage_native_planner_block(length, final_block=False,
                device=device, request_identity=id(session),
                release_after_replay=release_after_replay,
                require_semantic=_guarded_semantic_algorithm(self._policy.decoding.algorithm),
                require_sampling=self._policy.decoding.algorithm in {
                    ConstraintDecodingAlgorithm.ALPHA_BETA_VITERBI,
                    ConstraintDecodingAlgorithm.CONSTRAINED_POSTERIOR_SAMPLE,
                    ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_GLOBAL_MARGINAL_VITERBI})
        except (BlockingIOError, BufferError):
            return None

    def prepare(self, tokens, *, prompt_tail_len, graph_replay_supported, singleton,
                temperature=None, top_k=None, top_p=None, seed=None,
                terminal_history=False, defer_device=False, certification=False):
        """Start preparation after the host has registered this cleanup owner."""
        if self._data is not None:
            raise RuntimeError("constraint block preparation already started")
        try:
            self._start(tokens, prompt_tail_len=prompt_tail_len,
                        graph_replay_supported=graph_replay_supported,
                        singleton=singleton, temperature=temperature,
                        top_k=top_k, top_p=top_p, seed=seed,
                        terminal_history=terminal_history, defer_device=defer_device, certification=certification)
        except BaseException:
            self.close()
            raise

    def _start(self, tokens, *, prompt_tail_len, graph_replay_supported, singleton,
               temperature, top_k, top_p, seed, terminal_history=False, defer_device=False, certification=False):
        import torch
        request, session = self._request, self._request._session
        generated = int(tokens.numel()) - prompt_tail_len
        execution_plan = _runtime_execution_plan(self._policy)
        block = _ConstraintBlock(request, 0, prompt_tail_len, None, None,
            execution_plan=execution_plan, original_masks_present=bool(generated))
        self._data = block
        block.terminal_history_shortcut = bool(terminal_history)
        block.certification_enabled = bool(certification)
        defer_device = bool(defer_device and self._leader and tokens.is_cuda
            and not self._trace_enabled
            and self._policy.decoding.algorithm is ConstraintDecodingAlgorithm.BLOCK_VITERBI)
        if defer_device:
            from ...runtime.torch.symbolic.solver_workspace import tensor_storage_spec
            self._deferred_device_preparation = (block, tokens, tensor_storage_spec(tokens),
                torch.cuda.current_stream(tokens.device).cuda_stream)
        if self._leader:
            if session is None:
                raise RuntimeError("leader request has no compiler session")
            if not defer_device:
                block.state = LLaDABlockDecodeState.initialize(tokens,
                    prompt_tail_len=prompt_tail_len, mask_id=request.mask_token_id)
            layout = _runtime_layout_prewarm_enabled()
            device = layout and _runtime_device_prewarm_enabled() and tokens.device.type == "cuda"
            release_mode = _native_planner_release_mode()
            native_candidate = (device and _runtime_async_slab_bind_enabled()
                and (release_mode == "serial" or graph_replay_supported)
                and singleton and _native_planner_plan_supported(self._policy))
            submitted = time_ns()
            known = session.try_compile_cached_block(generated, final_block=False)
            topology = None if known is None else _CachedBlockTopology(known, submitted, time_ns())
            direct_hit = topology is not None and session.has_cached_executor_for_block(
                topology.compiled, tokens.device, execution_plan=execution_plan)
            if direct_hit:
                block.compiled = topology.compiled
            else:
                if native_candidate:
                    block.native_planner_publication = self._try_stage_native_planner_block(
                        session, generated, tokens.device,
                        release_after_replay=release_mode == "graph")
                    if block.native_planner_publication is not None:
                        block.native_topology_preparation = topology
                if block.native_planner_publication is None:
                    block.preparation = get_compile_prewarm_coordinator_pool().submit(
                        _prepare_constraint_block, session=session, length=generated,
                        topology_preparation=topology,
                        submitted_ns=time_ns() if topology is None else topology.submitted_ns,
                        device=tokens.device if layout else None,
                        execution_plan=execution_plan, device_prewarm=device)
            self._emit("prewarm", dict(topology_immediate_hit=topology is not None,
                direct_hit=direct_hit, future_submission_count=int(block.preparation is not None)))
        block.device_proposal_transport = (tokens.device.type == "cuda"
            and self._transport_enabled and not self._trace_enabled
            and 0 < generated <= 128 and _device_proposal_settings_supported(self._policy)
            and native_device_proposal_available())
        block.solver_requirements = solver_requirements(self._policy.decoding.algorithm)
        block.sampling_scalars = None if temperature is None else _SamplingScalars(
            temperature, top_k, top_p, seed)
        if not defer_device:
            self._allocate_device_block_inputs(block, tokens)

    def _allocate_device_block_inputs(self, block, tokens):
        import torch
        block.device_edit_history = (DeviceAcceptedEditHistory.allocate(canvas=tokens,
            prompt_tail_len=block.prompt_tail_len,
            capacity=self._request._profile.block_size + self._policy.max_post_edit_steps + 1)
            if block.device_proposal_transport and self._leader else None)
        if self._leader and tokens.device.type == "cuda" and block.execution_plan == "boolean":
            block.device_viability = torch.empty((), dtype=torch.int32, device=tokens.device)
        if block.device_edit_history is not None and _direct_weighted_algorithm(self._policy.decoding.algorithm):
            block.device_viterbi_status = block.device_edit_history.witness_status

    def finish_deferred_device_preparation(self):
        """Finish independent state/storage setup after first model enqueue.

        Planner/DMA was still staged and armed BEFORE that enqueue. Moving its
        arm here would wait for a future model replay and could deadlock.
        """
        pending = self._deferred_device_preparation
        if pending is None:
            return False
        import torch
        from ...runtime.torch.symbolic.solver_workspace import tensor_storage_spec
        block, tokens, spec, stream = pending
        if (self._data is not block or block.state is not None or block.device_edit_history is not None
                or tensor_storage_spec(tokens) != spec
                or torch.cuda.current_stream(tokens.device).cuda_stream != stream):
            raise RuntimeError("deferred preparation changed its exact BLOCK/storage/stream")
        self._deferred_device_preparation = None
        block.state = LLaDABlockDecodeState.initialize(tokens,
            prompt_tail_len=block.prompt_tail_len, mask_id=self._request.mask_token_id)
        self._allocate_device_block_inputs(block, tokens)
        geometry = self._deferred_score_geometry
        self._deferred_score_geometry = None
        if geometry is not None:
            self.prepare_score_geometry(geometry)
        return True

    @property
    def block_size(self):
        return self._request._profile.block_size

    @property
    def original_masks_present(self):
        return self._data.original_masks_present

    def prepare_score_geometry(self, geometry):
        if self._deferred_device_preparation is not None:
            self._deferred_score_geometry = geometry
            return
        _prepare_block_score_backing(self._data, self._policy, geometry)

    def decide(self, *, current_tokens, current_logits, origin_mask,
               seen_canvases, sampled_tokens, sample_proposals, filter_scores,
               anti_loop_confidence, force_finish, record_changes=False):
        self._terminal_receipt_snapshot = None
        self._prebroadcast_terminal_miss = None
        self._previous_tokens = None
        self._terminal_repaired = False
        self._exchange_index = 0
        self._resolution_error = None
        self._round_inputs = dict(current_tokens=current_tokens, current_logits=current_logits,
            origin_mask=origin_mask, seen_canvases=seen_canvases, sampled_tokens=sampled_tokens,
            sample_proposals=sample_proposals, filter_scores=filter_scores,
            anti_loop_confidence=anti_loop_confidence, force_finish=force_finish,
            record_changes=record_changes)
        self._changed, self._done, self._aligned, self._pending = self._constraint_step_on_leader(
            self._data, **self._round_inputs)

    def local_decision(self, current_tokens, origin_mask):
        if self._pending is not None:
            raise RuntimeError("device proposal requires the existing collective outcome gate")
        if self._aligned is None or not bool(self._aligned.item()):
            raise RuntimeError("host and constraint canvas diverged")
        original = bool((origin_mask & (current_tokens == self._request.mask_token_id)).any().item())
        self._data.original_masks_present = original
        return BlockDecision(self._changed, self._done, original, previous_tokens=self._previous_tokens,
                             terminal_repaired=self._terminal_repaired)

    def write_exchange(self, wire, current_tokens, origin_mask, *, error=False):
        """Encode a semantic decision into host-owned collective storage."""
        import torch
        step = self._pending
        error = error or self._resolution_error is not None
        packed = False
        if not error and step is not None:
            if not self._data.device_proposal_transport or self._aligned is None:
                raise RuntimeError("device proposal lost collective transport admission")
            history = step.history
            prefix = getattr(getattr(step, "semantic_workspace", None), "prefix_workspace", None)
            if isinstance(step, _DevicePreparedWeightedStep):
                step.validate_pending_receipt()
            elif type(step) is _DeviceFusedCertifiedMapStep:
                step.validate_certificate_receipt()
            pack_tp_device_proposal_outcome(current_tokens, origin_mask,
                step.candidate_canvas.tokens, step.candidate_canvas.origin_mask,
                self._aligned, step.device_viability, history.packet,
                history.input_snapshot, step.device_record, history.rows, history.count,
                wire, history.horizon, self._request.mask_token_id,
                require_nonempty=step.require_nonempty, weighted_result=step.weighted_result,
                boolean_evaluated=step.boolean_evaluated,
                **{"sampling_packet": step.sampling_workspace.packet} if step.sampling_workspace is not None else {},
                **{"semantic_control": prefix.output[5], "semantic_capacity": prefix.output[2].shape[0]} if prefix is not None else {},
                **{"scalar_control": prefix.scalar.status} if prefix is not None and prefix.scalar is not None else {},
                **({"round_control": step.round_guard.control} if isinstance(step, _DevicePreparedWeightedStep) else
                   {"round_control": step.certification_control} if type(step) is _DeviceFusedCertifiedMapStep else {}),
                **({"native_control":step.native_control} if type(step) is _DeviceFusedCertifiedMapStep and step.native_control is not None else {}))
            if step.sampling_workspace is not None:
                step.sampling_workspace.finish_consumption()
            packed = True
        elif not error:
            if self._aligned is None:
                raise RuntimeError("leader canvas alignment predicate is missing")
            packed = pack_tp_canvas_outcome(current_tokens=current_tokens,
                origin_mask=origin_mask, canvas_aligned=self._aligned, wire=wire,
                mask_id=self._request.mask_token_id, changed=self._changed, done=self._done)
        if not packed:
            status = torch.zeros(5, dtype=torch.uint8, device=current_tokens.device)
            status[0], status[1], status[2] = int(self._changed), int(self._done), int(error)
            if not error:
                status[3].copy_((origin_mask & (current_tokens == self._request.mask_token_id)).any())
                status[4].copy_(~self._aligned)
            wire[:-1].copy_(current_tokens)
            wire[:-1].bitwise_or_(origin_mask.to(dtype=current_tokens.dtype) * (1 << 32))
            wire[-1].copy_(status[0].to(current_tokens.dtype) | status[1].to(current_tokens.dtype) << 1
                | status[2].to(current_tokens.dtype) << 2 | status[3].to(current_tokens.dtype) << 3
                | status[4].to(current_tokens.dtype) << 4)
        if not error and self._terminal_repaired:
            wire[-1].bitwise_or_(_TP_STALLED_MAP_REPAIRED)

    def _try_finish_stalled_map(self, step):
        """Apply the existing round-cap repair at a proven greedy fixed point.

        An unchanged mask-free canvas failed the authoritative DFA replay.
        Repeating its deterministic forward cannot enable any thresholded
        transfer. Reuse this round's MAP witness, then perform the SAME final
        refresh forward and commit as the bounded fallback would perform.
        """
        block = self._data
        if (not self._policy.repair_stalled_canvas
                or self._policy.decoding.algorithm is not ConstraintDecodingAlgorithm.BLOCK_VITERBI
                or not isinstance(step, _DeviceWeightedStep) or not step.nonaccepting_stall
                or block.sampling_scalars is None or block.sampling_scalars.temperature != 0.
                or self._round_inputs['record_changes']):
            return False
        from types import SimpleNamespace
        changed = _repair_nonaccepting_complete_canvas(
            block.state, block.compiled, SimpleNamespace(tokens=step.chain.viterbi_tokens),
            mask_id=self._request.mask_token_id,
            delete_id=self._request._session.delete_token_id,
            split_id=self._request._session.split_token_id)
        if not changed:
            raise RuntimeError('stalled MAP repair lost its nonaccepting input')
        accepted = block.state.accepted_replay(block.compiled)
        step.history.seal_accepted_terminal(step.history.owner, accepted)
        self._round_inputs['current_tokens'].copy_(block.state.canvas.tokens)
        self._round_inputs['origin_mask'].copy_(block.state.canvas.origin_mask)
        self._publish_live_terminal(step, accepted)
        self._changed = self._terminal_repaired = True
        HANDOFF_COUNTERS['stalled_map_repairs'] += 1
        return True

    def read_exchange_receipt(self, wire, *, merged_commit):
        """Reuse the existing status D2H for terminal token payload on TP0.

        Only post-mask plain/certified MAP is eligible. Followers and ordinary
        rounds keep the small original status read; no new collective, pinned
        allocation, Event read, synchronization or device work is introduced.
        """
        step, block = self._pending, self._data
        self._terminal_receipt_snapshot = None
        eligible = (merged_commit and self._leader and block is not None
            and block.terminal_history_shortcut and not block.original_masks_present
            and type(step) in (_DeviceWeightedStep, _DeviceFusedCertifiedMapStep)
            and not self._trace_enabled and not self._round_inputs['record_changes']
            and not self._round_inputs['force_finish'] and step.chain is not None
            and step.sampling_workspace is None and step.semantic_workspace is None)
        if not eligible:
            values = wire[-2:].tolist() if merged_commit else [int(wire[-1].item()), -1]
            return int(values[0]), int(values[1])
        if (wire.ndim != 1 or not wire.is_contiguous()
                or wire.numel() != step.history.input_snapshot.numel() + 2):
            raise RuntimeError("terminal receipt wire geometry changed")
        values = wire.tolist()
        value, commit = int(values[-2]), int(values[-1])
        self._terminal_receipt_snapshot = _TerminalReceiptSnapshot(
            block, step, wire.data_ptr(), value,
            tuple(int(t) & 0xffffffff for t in values[:-2]),
            step.history.input_snapshot, block.round_index)
        HANDOFF_COUNTERS['receipt_snapshots'] += 1
        return value, commit

    def _publish_live_terminal(self, step, accepted):
        """The same terminal transition, before or after its TP publication."""
        block = self._data
        block.device_edit_disabled = True
        block.device_viterbi_status = None
        _release_device_planner_map_workspace(block)
        block.accepted_replay = accepted
        block.round_index += 1
        self._changed, self._done = False, True
        self._aligned, self._pending = step.history.aligned, None

    def try_prebroadcast_terminal(self, wire):
        """Prove an eligible TP0 terminal before broadcasting its final result.

        All ranks still consume the existing final legacy+commit packet. A
        successful proof saves the earlier provisional broadcast; a miss keeps
        the original transaction and reuses its already-read leader receipt.
        This never predicts a grammar state or skips the original DFA replay.
        """
        block, step = self._data, self._pending
        if (not self._leader or block.original_masks_present
                or type(step) not in (_DeviceWeightedStep, _DeviceFusedCertifiedMapStep)
                or not block.terminal_history_shortcut or self._trace_enabled
                or self._round_inputs['record_changes'] or self._round_inputs['force_finish']):
            return None, False
        loaded = self.read_exchange_receipt(wire, merged_commit=True)
        snapshot = self._terminal_receipt_snapshot
        value = loaded[0]
        if (snapshot is None or value & (4 | 16) or not value & (1 << 7)
                or self._exchange_index != 0):
            return loaded, False
        outcome = _DeviceProposalOutcome.from_wire(value)
        _validate_device_result_kind(self._policy.decoding.algorithm, outcome,
            leader=True, step=step, certificate_enabled=block.certification_enabled,
            structural_enabled=self._policy.decoding.structural.allow_delete or self._policy.decoding.structural.allow_insert)
        final_scrub = (block.round_index + 1
            == self.block_size + self._policy.max_post_edit_steps + 1)
        accepted = step.try_live_terminal_replay(session=self._request._session,
            state=block.state, compiled=block.compiled, outcome=outcome,
            force_finish=final_scrub, receipt_snapshot=snapshot)
        if accepted is None:
            # A failed DFA attempt leaves the original history intact. If it
            # consumed the ticket, ordinary resolution uses its original D2H.
            if snapshot.consumed:
                self._terminal_receipt_snapshot = None
                self._prebroadcast_terminal_miss = step
            HANDOFF_COUNTERS['prebroadcast_misses'] += 1
            return loaded, False
        self._terminal_receipt_snapshot = None
        self._publish_live_terminal(step, accepted)
        self._exchange_index += 1
        HANDOFF_COUNTERS['prebroadcast_terminals'] += 1
        return loaded, True

    def resolve_exchange(self, wire, current_tokens, origin_mask, *, receipt=None):
        """Consume one collective receipt and choose the exact continuation."""
        step, block = self._pending, self._data
        snapshot = getattr(self, '_terminal_receipt_snapshot', None)
        self._terminal_receipt_snapshot = None
        terminal_miss = getattr(self, '_prebroadcast_terminal_miss', None)
        self._prebroadcast_terminal_miss = None
        if not self._leader and block.device_proposal_transport:
            unpack_tp_device_proposal_outcome(wire, current_tokens, origin_mask)
        value = int(wire[-1].item()) if receipt is None else receipt
        if snapshot is not None and (snapshot.step is not step or snapshot.value != value
                or snapshot.wire_pointer != wire.data_ptr()):
            raise RuntimeError("terminal receipt was replaced before resolution")
        sampling_receipt = bool(value & (1 << 62)) or (step is not None and step.sampling_workspace is not None)
        if sampling_receipt:
            from ...runtime.torch.symbolic.planner_sampling import consume_sampling_wire
            value = consume_sampling_wire(value, rank=0 if self._leader else 1,
                workspace=step.sampling_workspace if step is not None else None)
        if value & 4:
            message = ("sampling failed on TP0; see the TP0 traceback" if sampling_receipt
                       else "constraint decision failed on leader; see the leader traceback")
            raise RuntimeError(message) from self._resolution_error
        if value & 16:
            raise RuntimeError("host and constraint canvas diverged")
        if not self._leader and not value & (1 << 7) and not unpack_tp_legacy_canvas_outcome(wire, current_tokens, origin_mask):
            current_tokens.copy_(wire[:-1] & ((1 << 32) - 1))
            origin_mask.copy_(wire[:-1] & (1 << 32) != 0)
        changed, done, original = bool(value & 1), bool(value & 2), bool(value & 8)
        repaired = bool(value & _TP_STALLED_MAP_REPAIRED) and not sampling_receipt
        if repaired and (value & (1 << 7) or not changed or not done or original):
            raise RuntimeError('stalled MAP completion has invalid TP flags')
        block.original_masks_present = original
        if not value & (1 << 7):
            if not self._leader:
                block.round_index += 1
            return BlockDecision(changed, done, original, previous_tokens=self._previous_tokens,
                                 terminal_repaired=repaired)
        if not block.device_proposal_transport:
            raise RuntimeError("unexpected device proposal collective protocol")
        outcome = _DeviceProposalOutcome.from_wire(value)
        if self._leader and isinstance(step, _DevicePreparedWeightedStep):
            step.verified_receipt = outcome
        if self._exchange_index == 0:
            _validate_device_result_kind(self._policy.decoding.algorithm, outcome,
                leader=self._leader, step=step, certificate_enabled=block.certification_enabled,
                structural_enabled=self._policy.decoding.structural.allow_delete or self._policy.decoding.structural.allow_insert)
        elif not outcome.weighted:
            raise RuntimeError("native unsafe continuation lost its weighted result kind")
        if outcome.accepted:
            if self._leader:
                if not isinstance(step, _DeviceProposalStep):
                    raise TypeError("device proposal lost its leader transaction")
                step.accept(outcome)
                block.accepted_replay = None
            block.round_index += 1
            return BlockDecision(changed, False, original)
        if self._exchange_index >= 2:
            raise RuntimeError("exact fallback deferred a third device transaction")
        if self._leader:
            try:
                retry = _try_native_unsafe_weighted_step(self._policy, block, step, outcome) if self._exchange_index == 0 else None
                if retry is not None:
                    self._pending = retry
                else:
                    accepted = None
                    if (getattr(block, "terminal_history_shortcut", False)
                            and terminal_miss is not step
                            and type(step) in (_DeviceWeightedStep, _DeviceFusedCertifiedMapStep)
                            and not self._trace_enabled and not self._round_inputs["record_changes"]):
                        final_scrub = (self._round_inputs["force_finish"] or block.round_index + 1
                            == self.block_size + self._policy.max_post_edit_steps + 1)
                        accepted = step.try_live_terminal_replay(session=self._request._session,
                            state=block.state, compiled=block.compiled, outcome=outcome, force_finish=final_scrub,
                            receipt_snapshot=snapshot)
                    if accepted is not None:
                        self._publish_live_terminal(step, accepted)
                    elif self._try_finish_stalled_map(step):
                        pass
                    else:
                        _retire_device_edit_history(block)
                        self._changed, self._done, self._aligned, self._pending = self._constraint_step_on_leader(
                            block, **self._round_inputs, legacy_only=True, device_handoff=(step, outcome))
                        if self._pending is not None:
                            raise RuntimeError("retired device BLOCK deferred a second time")
            except Exception as error:
                self._resolution_error = error
                self._pending = None
        self._exchange_index += 1
        return BlockDecision(changed, False, original, retry=True)

    def drain(self):
        if self._data.device_edit_history is not None:
            self._data.device_edit_history.drain()

    def commit(self):
        block, session = self._data, self._request._session
        if session is None or block.state is None or block.compiled is None:
            raise RuntimeError("leader constraint block is incomplete")
        if block.accepted_replay is None:
            raise RuntimeError("accepted constraint block lost its replay")
        session.advance_accepted_block(block.compiled, block.accepted_replay)
        return session.complete

    def terminal_commit_flags(self, complete, *, eos_token_id, role_end_token_id,
                              compact_role_end=False):
        """Use the exact accepted tape already read for the original DFA check.

        None preserves the original device-based packing for legacy proof
        producers without token metadata. Bits 0/2/3+ retain their existing
        meanings; bit 1 proves that the exposed prefix has no role-end token.
        Bit 61 selects three 16-bit fields (length/start/count at 3/19/35)
        for one contiguous role-end span. Other tapes keep the old filter.
        """
        if not complete:
            return 0
        accepted = self._data.accepted_replay
        if accepted is None or accepted.block is not self._data.compiled:
            raise RuntimeError('terminal metadata lost its exact accepted BLOCK')
        tokens = accepted.token_ids
        if tokens is None:
            return None
        try:
            length = tokens.index(eos_token_id) + 1
        except ValueError:
            raise RuntimeError('completed grammar block has no EOS token') from None
        no_role_end = role_end_token_id not in tokens[:length]
        if compact_role_end and not no_role_end and length <= 65535:
            first = tokens.index(role_end_token_id, 0, length)
            end = first + 1
            while end < length and tokens[end] == role_end_token_id:
                end += 1
            if role_end_token_id not in tokens[end:length]:
                return (1 << 61) | 5 | (length << 3) | (first << 19) | ((end-first) << 35)
        return 1 | (int(no_role_end) << 1) | 4 | (length << 3)

    def close(self):
        self._terminal_receipt_snapshot = None
        self._prebroadcast_terminal_miss = None
        self._deferred_device_preparation = None
        self._deferred_score_geometry = None
        block = self._data
        if block is None:
            if self in self._request._blocks:
                self._request._blocks.remove(self)
            return True
        active = sys.exc_info()[1]
        errors = []
        if block.device_edit_history is not None:
            try:
                block.device_edit_history.discard()
            except BaseException as error:
                errors.append(error)
        for release in (_release_native_planner_publication,
                        _cancel_constraint_block_preparation, _release_constraint_block_slab):
            try:
                release(block)
            except BaseException as error:
                errors.append(error)
        if not errors and block.executor_slab_publication is None:
            for lease in block.score_resource_leases:
                if not lease.released and lease.owner[1] is not block.state:
                    raise RuntimeError("score reuse lost its exact BLOCK cleanup owner")
                lease.release()
            block.score_resource_leases = ()
            self._data = None
            self._pending = self._round_inputs = None
            if self in self._request._blocks:
                self._request._blocks.remove(self)
        if errors:
            primary = active if active is not None else errors.pop(0)
            for error in errors:
                if hasattr(primary, "add_note"):
                    primary.add_note(f"Additional BLOCK cleanup failure: {error!r}")
            if active is None:
                raise primary

        return self._data is None

    def _ensure_constraint_block_on_leader(
        self,
        block: _ConstraintBlock,
    ) -> tuple[Any, Any, Any]:
        """Publish one asynchronous block compile exactly once on TP0."""

        state = block.state
        compiled = block.compiled
        preparation = block.preparation
        if compiled is None and block.native_planner_publication is not None:
            session = block.grammar._session
            if state is None or session is None:
                raise RuntimeError("TP0 native planner block is incomplete")
            topology_preparation = block.native_topology_preparation
            block.native_topology_preparation = None
            if topology_preparation is None:
                compiled = session.adopt_native_authoritative_block(
                    block.native_planner_publication
                )
            else:
                compiled = topology_preparation.compiled
            block.compiled = compiled
        if compiled is None and preparation is not None:
            wait_started_ns = time_ns()
            prepared = preparation.result()
            # The completed result is now owned by this frame.  A later
            # failure must not let run-finally's Future cancellation
            # callback release the same slab before exact unpublication.
            block.preparation = None
            session = block.grammar._session
            if state is None or session is None:
                _discard_prepared_constraint_block(prepared)
                raise RuntimeError("TP0 constraint block is incomplete")
            if prepared.layout_completion_event is not None:
                import torch

                try:
                    torch.cuda.current_stream(
                        state.canvas.tokens.device
                    ).wait_event(prepared.layout_completion_event)
                    if (
                        prepared.layout_executor is None
                        or prepared.layout_audit is None
                        or prepared.layout_slab_lease is None
                    ):
                        raise RuntimeError(
                            "async slab preparation lost its payload"
                        )
                    publication = session.publish_transient_executor_for_block(
                        prepared.compiled,
                        state.canvas.tokens.device,
                        prepared.layout_executor,
                        prepared.layout_audit,
                        execution_plan=_runtime_execution_plan(self._policy),
                    )
                except BaseException:
                    _discard_prepared_constraint_block(prepared)
                    raise
                # Publication is already session-visible.  Keep its exact
                # identity before telemetry can raise, so run-finally can
                # unpublish it without the later block.compiled assignment.
                block.executor_slab_publication = publication
            wait_finished_ns = time_ns()
            self._record_compile(
                block.request_key,
                submitted_ns=prepared.submitted_ns,
                worker_started_ns=prepared.worker_started_ns,
                compile_started_ns=prepared.compile_started_ns,
                compile_finished_ns=prepared.compile_finished_ns,
                wait_started_ns=wait_started_ns,
                wait_finished_ns=wait_finished_ns,
            )
            if prepared.layout_prepared:
                layout_started_ns = prepared.layout_started_ns
                layout_finished_ns = prepared.layout_finished_ns
                if layout_started_ns is None or layout_finished_ns is None:
                    raise RuntimeError(
                        "async runtime layout lost its timing interval"
                    )
                if prepared.layout_device_prepared:
                    bind_started_ns = prepared.layout_bind_started_ns
                    bind_finished_ns = prepared.layout_bind_finished_ns
                    layout_audit = prepared.layout_audit
                    if (
                        bind_started_ns is None
                        or bind_finished_ns is None
                        or layout_audit is None
                    ):
                        raise RuntimeError(
                            "async device runtime layout lost its result"
                        )
                else:
                    bind_started_ns = time_ns()
                    execution_plan = _runtime_execution_plan(self._policy)
                    layout_audit = session.bind_prepared_executor_for_block(
                        prepared.compiled,
                        state.canvas.tokens.device,
                        prepared.layout_host_preparation,
                        execution_plan=execution_plan,
                    )
                    bind_finished_ns = time_ns()
                self._record_layout(
                    block.request_key,
                    layout_started_ns=layout_started_ns,
                    layout_finished_ns=layout_finished_ns,
                    wait_started_ns=wait_started_ns,
                    wait_finished_ns=wait_finished_ns,
                    bind_started_ns=bind_started_ns,
                    bind_finished_ns=bind_finished_ns,
                )
            compiled = prepared.compiled
            block.compiled = compiled
        session = block.grammar._session
        if state is None or compiled is None or session is None:
            raise RuntimeError("TP0 constraint block is incomplete")
        return state, compiled, session


    def _try_device_proposal_on_leader(
        self,
        block: _ConstraintBlock,
        *,
        state: Any,
        compiled: Any,
        session: Any,
        proposals: Any,
        anti_loop_confidence: Any,
        logits: Any,
        eligible: bool,
        generator: Any | None = None,
        greedy: bool = True,
    ) -> _DeviceProposalStep | None:
        sampling = _direct_sampling_algorithm(self._policy.decoding.algorithm)
        weighted = (
            _direct_weighted_algorithm(self._policy.decoding.algorithm) or sampling
        )
        posterior = (
            sampling
            or self._policy.decoding.algorithm
            is ConstraintDecodingAlgorithm.ALPHA_BETA_VITERBI
        )
        transfer_available = (
            weighted_posterior_device_available
            if posterior
            else weighted_viterbi_device_available
        )
        settings_supported = _device_proposal_settings_supported(self._policy)
        if sampling:
            settings_supported = settings_supported and (
                generator is not None or greedy
            )
        if _guarded_semantic_algorithm(self._policy.decoding.algorithm) and (
            not settings_supported
        ):
            _retire_device_edit_history(block)
            return None
        if weighted and (
            not transfer_available()
            or (block.device_viterbi_status is None)
            or (not settings_supported)
        ):
            _retire_device_edit_history(block)
            return None
        if block.device_edit_disabled:
            return None
        if not eligible:
            _retire_device_edit_history(block)
            return None
        key = (compiled.session_revision, compiled.length, compiled.final_block)
        publication = session._native_planner_blocks.get(key)
        native = publication
        if weighted:
            native = session
        owner = (state, compiled, session, native)
        history = block.device_edit_history
        if (
            weighted
            and history is not None
            and (history.count >= history.rows.shape[0])
        ):
            _retire_device_edit_history(block)
            return None
        if history is not None and history.host is not None:
            history.validate(owner)
        canvas = state.canvas
        horizon = int(canvas.tokens.numel()) - canvas.prompt_tail_len
        if (
            not eligible
            or native is None
            or (not canvas.tokens.is_cuda)
            or (not 0 < horizon <= 128)
            or state.edit_history.seen_canvases
            or state.edit_history.sampled_tokens_by_position
            or state.constraint_rejection_history.seen_canvases
            or state.constraint_rejection_history.sampled_tokens_by_position
            or (history is None)
            or (
                not device_proposal_inputs_compatible(
                    canvas.tokens,
                    canvas.slot_kinds,
                    canvas.origin_mask,
                    proposals,
                    anti_loop_confidence,
                )
            )
        ):
            _retire_device_edit_history(block)
            return None
        if history.host is None:
            history.bind(owner, state.edit_history, canvas=canvas)
        profile = session.profile
        outputs, candidate = history.next_output()
        masks, record = outputs[2:]
        if weighted:
            certification_control = None
            if sampling:
                numerical = _launch_request_owned_nonstructural_sampling(
                    block,
                    session,
                    compiled,
                    logits[canvas.prompt_tail_len :],
                    canvas,
                    generator=generator,
                    greedy=greedy,
                )
                if numerical is None:
                    _retire_device_edit_history(block)
                    return None
                chain, scores, normalizers = numerical
            elif posterior:
                numerical = _launch_request_owned_nonstructural_full(
                    block,
                    session,
                    compiled,
                    logits[canvas.prompt_tail_len :],
                    canvas,
                )
                if numerical is None:
                    _retire_device_edit_history(block)
                    return None
                chain, scores, normalizers = numerical
            else:
                certification = None
                if block.certification_enabled and self._policy.decoding.algorithm is ConstraintDecodingAlgorithm.BLOCK_VITERBI:
                    # The existing proposal producer retains thresholds, T2T,
                    # anti-loop, finite checks and ambiguous-topk refusal.
                    run_native_device_proposal_into(canvas.tokens, canvas.slot_kinds, canvas.origin_mask,
                        canvas.prompt_tail_len, proposals.m2t_tokens, proposals.m2t_probabilities,
                        proposals.t2t_tokens, proposals.t2t_probabilities, anti_loop_confidence,
                        profile.mask_token_id, profile.delete_token_id, profile.split_token_id,
                        int(SlotKind.TOKEN_EDITABLE), int(SlotKind.MASK_ACTIVE),
                        self._policy.m2t_threshold, self._policy.native_edit_threshold,
                        history.input_snapshot, history.rows, history.packet, history.count, *outputs)
                    structural = self._policy.decoding.structural
                    if structural.allow_delete or structural.allow_insert:
                        from llada_runtime.structural_runtime import StructuralWorkspace
                        if block.structural_workspace is None:
                            block.structural_workspace = StructuralWorkspace(canvas)
                        candidate = block.structural_workspace.prepare(canvas,outputs,candidate,history,profile)
                    certification = (history.generated_views[history.output_index ^ 1], masks, history.packet)
                numerical = _launch_request_owned_nonstructural_viterbi(
                    block, session, compiled, logits[canvas.prompt_tail_len :], certification=certification
                )
                if numerical is None:
                    _retire_device_edit_history(block)
                    return None
                if certification is None:
                    chain, scores, normalizers = numerical
                else:
                    chain, scores, normalizers, certification_control = numerical
            transfer = (
                run_weighted_posterior_transfer_into
                if posterior
                else run_weighted_viterbi_transfer_into
            )
            transfer_control=certification_control
            if (certification_control is not None and
                    getattr(block.device_planner_map_workspace.posterior_confidence, 'weighted_delete', False)):
                transfer_control=block.structural_workspace.prepare_weighted(canvas,candidate,chain.viterbi_tokens,
                    history,outputs,block.device_viterbi_status,certification_control,profile)
            transfer(
                canvas.tokens,
                canvas.slot_kinds,
                canvas.origin_mask,
                chain.tokens if sampling else chain.viterbi_tokens,
                scores,
                normalizers,
                block.device_viterbi_status,
                history.packet,
                *outputs,
                history.input_snapshot,
                history.rows,
                history.count,
                canvas.prompt_tail_len,
                profile.mask_token_id,
                profile.delete_token_id,
                profile.split_token_id,
                int(SlotKind.TOKEN_EDITABLE),
                int(SlotKind.MASK_ACTIVE),
                self._policy.m2t_threshold,
                self._policy.t2t_margin_threshold,
                **({"round_control": transfer_control} if not posterior and transfer_control is not None else {}),
            )
            if block.structural_workspace is not None and certification_control is not None:
                block.structural_workspace.finish(canvas,candidate,certification_control)
            step_type = _DeviceFusedCertifiedMapStep if not posterior and certification_control is not None else _DeviceWeightedStep
            return step_type(
                state,
                compiled,
                history,
                candidate,
                record,
                block.device_viterbi_status,
                outputs=outputs,
                source_canvas=canvas,
                chain=chain,
                native_proposals=proposals,
                native_control=block.structural_workspace.native_control if block.structural_workspace is not None and certification_control is not None else None,
                sampling_workspace=block.device_planner_sampling_workspace
                if sampling
                else None,
                semantic_workspace=None,
                **({"certification_control": certification_control,
                    "certification_workspace": block.device_planner_map_workspace}
                   if step_type is _DeviceFusedCertifiedMapStep else {}),
            )
        run_native_device_proposal_into(
            canvas.tokens,
            canvas.slot_kinds,
            canvas.origin_mask,
            canvas.prompt_tail_len,
            proposals.m2t_tokens,
            proposals.m2t_probabilities,
            proposals.t2t_tokens,
            proposals.t2t_probabilities,
            anti_loop_confidence,
            profile.mask_token_id,
            profile.delete_token_id,
            profile.split_token_id,
            int(SlotKind.TOKEN_EDITABLE),
            int(SlotKind.MASK_ACTIVE),
            self._policy.m2t_threshold,
            self._policy.native_edit_threshold,
            history.input_snapshot,
            history.rows,
            history.packet,
            history.count,
            *outputs,
        )
        repeat_scores = None
        candidate_tokens = history.generated_views[history.output_index ^ 1]
        if publication is None:
            session._check_block(compiled)
            record = session._block_executor_records.get(
                (
                    compiled.length,
                    compiled.final_block,
                    str(canvas.tokens.device),
                    "boolean",
                )
            )
            if record is None or native.executor is not record[0]:
                raise RuntimeError(
                    "canonical device classifier lost its bound executor"
                )
            native.launch(candidate_tokens, masks, block.device_viability)
            boolean_evaluated = True
        else:
            boolean_evaluated = (
                session._launch_partial_compact_authoritative_device(
                    compiled,
                    logits=logits[canvas.prompt_tail_len :],
                    current_tokens=candidate_tokens,
                    mask_positions=masks,
                    device_viability=block.device_viability,
                    native_only=True,
                )
            )
        step = _DeviceProposalStep(
            state,
            compiled,
            history,
            candidate,
            record,
            block.device_viability,
            require_nonempty=self._policy.decoding.algorithm
            is ConstraintDecodingAlgorithm.NATIVE_FAST_BLOCK_VITERBI
            or _guarded_semantic_algorithm(self._policy.decoding.algorithm),
            boolean_evaluated=boolean_evaluated,
            outputs=outputs,
            source_canvas=canvas,
            native_proposals=proposals,
            sampling_generator=generator,
            sampling_greedy=greedy,
            repeat_scores=repeat_scores,
            repeat_round=history.repeat_round if repeat_scores is not None else 0,
            raw_outputs=None,
            native_control=None,
        )
        return _try_prepared_weighted_step(self._policy, block, step, logits)


    def _constraint_step_on_leader(
        self,
        block: _ConstraintBlock,
        *,
        current_tokens: Any,
        current_logits: Any,
        origin_mask: Any,
        seen_canvases: Any,
        sampled_tokens: Any,
        sample_proposals: Callable[[], tuple[Any, Any]],
        filter_scores: Callable[[Any], Any],
        anti_loop_confidence: Any,
        record_changes: bool,
        force_finish: bool,
        legacy_only: bool = False,
        device_handoff: tuple[_DeviceProposalStep, _DeviceProposalOutcome]
        | None = None,
    ) -> tuple[bool, bool, Any, _DeviceProposalStep | None]:
        import torch
        state, compiled, session = self._ensure_constraint_block_on_leader(block)
        state.edit_history.bind(
            seen_canvases, sampled_tokens
        )
        final_scrub = (
            force_finish
            or block.round_index + 1
            == self.block_size + self._policy.max_post_edit_steps + 1
        )
        prepared_handoff = None
        if device_handoff is not None:
            previous_step, previous_outcome = device_handoff
            if not legacy_only:
                raise RuntimeError(
                    "device proposal handoff is not an exact fallback"
                )
            if previous_step.resample is not None:
                prepared_handoff = previous_step.handoff(
                    session=session,
                    state=state,
                    compiled=compiled,
                    outcome=previous_outcome,
                    resample=previous_step.resample,
                )
                terminal = previous_step.finish_terminal_noop(
                    session=session,
                    state=state,
                    compiled=compiled,
                    outcome=previous_outcome,
                    force_finish=final_scrub,
                    native=prepared_handoff[0],
                    proof=prepared_handoff[1],
                )
                if terminal is not None:
                    block.accepted_replay = terminal
                    block.round_index += 1
                    return (False, True, previous_step.history.aligned, None)
        guarded_handoff = (
            device_handoff[0]
            if device_handoff is not None
            and (
                isinstance(device_handoff[0], _DevicePreparedWeightedStep)
                or (
                    isinstance(device_handoff[0], _DeviceWeightedStep)
                    and (
                        device_handoff[0].sampling_workspace is not None
                        or device_handoff[0].semantic_workspace is not None
                    )
                )
            )
            else None
        )
        if guarded_handoff is not None:
            if (
                guarded_handoff.native_proposals is None
                or guarded_handoff.resample is None
            ):
                raise RuntimeError(
                    "weighted barrier lost its sampled native proposal"
                )
            proposals, resample = (
                guarded_handoff.native_proposals,
                guarded_handoff.resample,
            )
        else:
            structural = self._policy.decoding.structural
            if structural.allow_delete or structural.allow_insert:
                allow_structural = (not legacy_only and not final_scrub and block.certification_enabled
                    and not block.device_edit_disabled and block.device_edit_history is not None
                    and not block.device_edit_history.disabled)
                allowed_delete = None
                if allow_structural and structural.allow_delete:
                    work = _launch_request_owned_nonstructural_viterbi(block,session,compiled,
                        current_logits[state.canvas.prompt_tail_len:],prepare_only=True)
                    if work is None:
                        allow_structural = False
                    else:
                        from llada_runtime.structural_runtime import delete_mask
                        allowed_delete = delete_mask(work,state.canvas,getattr(sample_proposals,'delete_candidates',None))
                proposal_arrays, resample = sample_proposals(allow_structural=allow_structural,delete_allowed=allowed_delete)
            else:
                proposal_arrays, resample = sample_proposals()
            proposals = NativeParallelProposals(*proposal_arrays)
        sampling_scalars = block.sampling_scalars
        if sampling_scalars is None:
            raise RuntimeError("constraint block has no sampling scalars")
        temperature = sampling_scalars.temperature
        constraint_logits = current_logits
        if isinstance(guarded_handoff, _DevicePreparedWeightedStep):
            if guarded_handoff.fallback_logits is None:
                raise RuntimeError("prepared MAP handoff lost the filtered scores")
            constraint_logits = guarded_handoff.fallback_logits
        elif temperature > 0.0:
            constraint_logits = filter_scores(constraint_logits)
        seed = sampling_scalars.seed
        generator = block.grammar._sampling_generator_for(
            device=current_logits.device, seed=seed
        )
        sampling_handoff = None
        if isinstance(guarded_handoff, _DevicePreparedWeightedStep):
            if device_handoff[1].weighted:
                sampling_handoff = guarded_handoff.first_solve_handoff(
                    state=state,
                    session=session,
                    compiled=compiled,
                    generator=generator,
                    greedy=temperature == 0.0,
                )
        elif (
            device_handoff is not None
            and device_handoff[0].sampling_workspace is not None
        ):
            sampled_step = device_handoff[0]
            if sampled_step.fallback_logits is None:
                raise RuntimeError(
                    "sampling handoff lost its original filtered logits"
                )
            constraint_logits = sampled_step.fallback_logits
            sampling_handoff = sampled_step.sampling_workspace.handoff(
                state=state,
                session=session,
                compiled=compiled,
                generator=generator,
                guarded=False,
            )
        elif (
            device_handoff is not None
            and getattr(device_handoff[0], "semantic_workspace", None) is not None
        ):
            semantic_step, semantic_outcome = device_handoff
            if semantic_step.fallback_logits is None:
                raise RuntimeError(
                    "semantic handoff lost its original filtered logits"
                )
            constraint_logits = semantic_step.fallback_logits
            if not semantic_outcome.reasons & 32:
                sampling_handoff = semantic_step.semantic_workspace.handoff(
                    state=state,
                    session=session,
                    compiled=compiled,
                    generator=generator,
                    greedy=temperature == 0.0,
                )
        native_decision = None
        device_step = self._try_device_proposal_on_leader(
            block,
            state=state,
            compiled=compiled,
            session=session,
            proposals=proposals,
            anti_loop_confidence=anti_loop_confidence,
            logits=constraint_logits,
            generator=generator,
            greedy=temperature == 0.0,
            eligible=not legacy_only
            and (not self._trace_enabled)
            and self._transport_enabled
            and (not record_changes)
            and (not final_scrub)
            and (native_decision is None)
            and (
                block.device_viterbi_status is not None
                if _direct_weighted_algorithm(self._policy.decoding.algorithm)
                else block.device_viability is not None
            )
            and _device_proposal_sampling_supported(
                self._policy.decoding.algorithm,
                sampling_scalars,
                current_logits.shape[-1],
            )
            and self._policy.decoding.allow_t2t,
        )
        if device_step is not None:
            device_step.resample = resample
            device_step.fallback_logits = constraint_logits
            return (False, False, device_step.history.aligned, device_step)
        if self._policy.decoding.structural.allow_delete or self._policy.decoding.structural.allow_insert:
            # No structural proposal reaches an unsupported/force-finish host
            # controller. Keep its existing nonstructural MAP completion rule.
            proposal_arrays,resample=sample_proposals(allow_structural=False)
            proposals=NativeParallelProposals(*proposal_arrays)
        native_handoff = None
        if device_handoff is not None:
            previous_step, previous_outcome = device_handoff
            if not legacy_only or native_decision is not None:
                raise RuntimeError(
                    "device proposal handoff is not an exact fallback"
                )
            if prepared_handoff is not None:
                native_decision, native_handoff = prepared_handoff
            else:
                native_decision, native_handoff = previous_step.handoff(
                    session=session,
                    state=state,
                    compiled=compiled,
                    outcome=previous_outcome,
                    resample=resample,
                )
                terminal = previous_step.finish_terminal_noop(
                    session=session,
                    state=state,
                    compiled=compiled,
                    outcome=previous_outcome,
                    force_finish=force_finish or final_scrub,
                    native=native_decision,
                    proof=native_handoff,
                )
                if terminal is not None:
                    block.accepted_replay = terminal
                    block.round_index += 1
                    return (False, True, previous_step.history.aligned, None)
        canvas_aligned = (
            torch.zeros((), dtype=torch.bool, device=current_tokens.device)
            if state.canvas.tokens.shape != current_tokens.shape
            else (state.canvas.tokens == current_tokens).all()
        )
        step = self._measure(
            block.request_key,
            "constraint_solve_envelope",
            lambda: decode_block_step(
                state,
                session=session,
                compiled=compiled,
                logits=constraint_logits,
                native_proposals=proposals,
                native_resample=resample,
                settings=self._policy.decoding,
                m2t_threshold=self._policy.m2t_threshold,
                native_edit_threshold=self._policy.native_edit_threshold,
                t2t_margin_threshold=self._policy.t2t_margin_threshold,
                sample_greedily=temperature == 0.0,
                generator=generator,
                force_witness=final_scrub,
                suppress_structural=final_scrub,
                anti_loop_force_finish=force_finish,
                anti_loop_t2t_confidence=anti_loop_confidence,
                native_decision=native_decision,
                _native_handoff=native_handoff,
                _sampling_handoff=sampling_handoff,
                device_viability=block.device_viability
                if not record_changes
                and (not final_scrub)
                and (not legacy_only)
                else None,
            ),
        )
        self._record_step(step)
        self._record_solution(step.solution)
        changed = step.changed
        accepted_replay = state.accepted_replay(compiled)
        block.accepted_replay = accepted_replay
        done = accepted_replay is not None
        if changed:
            before = current_tokens.clone() if record_changes else None
            current_tokens.copy_(state.canvas.tokens)
            origin_mask.copy_(state.canvas.origin_mask)
            if record_changes:
                if before is None:
                    raise RuntimeError("constraint step-map source is missing")
                self._previous_tokens = before
        block.round_index += 1
        return (changed, done, canvas_aligned, None)




__all__ = ["LLaDARequest", "LLaDABlock", "BlockDecision"]


def release_after_graph_replay():
    """Notify immediately after the host actually enqueues a captured graph."""
    from ...native.packed_rows import PlannerDmaStatus, notify_planner_dma_after_cuda_graph_replay
    status = notify_planner_dma_after_cuda_graph_replay()
    if status not in {PlannerDmaStatus.FREE, PlannerDmaStatus.ARMED}:
        raise RuntimeError(f"native planner DMA replay release failed with status {int(status)}")


def cancel_pending_graph_replay():
    """Cancel a one-shot notification when the host uses eager/error fallback."""
    disarm_planner_dma_replay()
