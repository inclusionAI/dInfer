"""BLOCK-owned ordered sampling, with RNG commit at the existing TP gate.

The fixed-canvas posterior sampler uses this owner. Original
membership order and Torch's actual generator offset are part of the contract;
neither a MAP witness nor a local confidence can substitute for this result.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ....native import cooperative_beta
from .path_sampling import SampledParametricPath
from .solver_plan import Confidence, NumericDomain, Selection, solver_requirements
from .solver_workspace import (
    BlockScoreWorkspace,
    consume_prepared_weighted_once,
    consume_score_preparation,
    retain_native_proposal,
    tensor_storage_spec,
    validate_block_owner,
    validate_prepared_receipt,
    validate_prepared_weighted_owner,
)

SAMPLING_WIRE_MARKER = 1 << 62
SAMPLING_WIRE_COUNT_MASK = (1 << 28) - 1


@dataclass(slots=True)
class PlannerSamplingWorkspace:
    owner: tuple[object, ...]
    context: object | None
    module: object
    outputs: tuple[torch.Tensor, ...]
    sampled: SampledParametricPath
    generator: torch.Generator | None
    abi_generator: torch.Generator
    pending: bool = False
    consumption_pending: bool = False
    round_index: int = 0
    round_logits: torch.Tensor | None = None
    round_greedy: bool = False
    score_backing: BlockScoreWorkspace | None = None
    native_outputs: tuple[torch.Tensor, ...] | None = None
    native_canvas: object | None = None
    round_guard: object | None = None
    guarded_pending: bool = False

    def retain_native_proposal(self, step):
        """Keep the original Boolean-tested tape across weighted overwrite.

        Allocation is first-unsafe/BLOCK only. Host parsing is deferred until
        a genuine controller handoff; successful rounds never materialize it.
        """
        retain_native_proposal(self, step)

    @classmethod
    @consume_score_preparation
    def prepare_logits(
        cls,
        *,
        owner,
        publication,
        logits,
        generator,
        greedy,
        prompt_tail,
        reserved,
        requirements=None,
        backing=None,
    ):
        if generator is None and not greedy:
            return None  # Do not substitute a seed for the original global RNG.
        module = cooperative_beta._native_module()
        if (
            module is None
            or not hasattr(module, "make_planner_sampling_numeric_291")
            or not logits.is_cuda
            or logits.ndim != 2
            or not logits.is_contiguous()
            or logits.dtype
            not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        ):
            return None
        requirements = requirements or solver_requirements(
            "constrained_posterior_sample",
        )
        if (
            requirements.selection is not Selection.ORDERED_SAMPLE
            or requirements.domain is not NumericDomain.PROBABILITY
            or requirements.confidence is not Confidence.GLOBAL_MARGINAL
        ):
            raise ValueError("sampling plan changed selection or numeric domain")
        if backing is None:
            backing = BlockScoreWorkspace.allocate(
                owner=owner,
                requirements=requirements,
                module=module,
                logits=logits,
                prompt_tail=prompt_tail,
                reserved=reserved,
            )
        else:
            backing.validate_preparation(
                owner=owner,
                requirements=requirements,
                module=module,
                logits=logits,
                prompt_tail=prompt_tail,
                reserved=reserved,
            )
        if backing is None:
            return None
        source = backing.buffers[0]
        schema = publication.runtime.sampling_schema(
            publication.ticket,
            publication.bridge,
            module,
            source,
        )
        # The ABI holds a generator even when greedy consumes zero draws.
        # This private BLOCK holder never replaces the external None identity
        # and is never permitted to run a random transaction.
        abi_generator = (
            generator
            if generator is not None
            else torch.Generator(device=logits.device).manual_seed(0)
        )
        prepared = module.make_planner_sampling_numeric_291(
            publication.bridge, schema, abi_generator, source, False,
        )
        if prepared is None:
            return None
        context, outputs = prepared
        from .planner_semantic import prepare_signed_marginal_recipe

        recipe = prepare_signed_marginal_recipe(
            owner[1].compiled.kernel,
            publication.runtime.program,
            logits.device,
            publication=publication,
            anchor=logits,
        )
        if recipe is None or not module.prepare_planner_sampling_signed_queries_291(
            context, recipe
        ):
            return None
        outputs = tuple(outputs)
        # Only BLOCK setup creates views/objects. No per-round publication.
        sampled = SampledParametricPath(outputs[0], outputs[8][:, 0], outputs[8][:, 1])
        return cls(
            owner,
            context,
            module,
            outputs,
            sampled,
            generator,
            abi_generator,
            score_backing=backing,
        )

    def validate_owner(self, owner):
        validate_block_owner(self.owner, owner, self.context)

    def run_logits(
        self, *, owner, logits, canvas, greedy, guard=None
    ):
        self.validate_owner(owner)
        if self.generator is None and not greedy:
            raise RuntimeError("private zero-RNG holder cannot run random sampling")
        if self.pending or self.consumption_pending:
            raise RuntimeError("prior sampling transaction has not reached final gate")
        if guard is not None:
            if (
                guard is not self.round_guard
                or not self.score_backing.can_prepare_guard
            ):
                raise RuntimeError("sampling lost its complete prepared guard")
            guard.validate(owner)
        source, current = self.score_backing.buffers
        control = None if guard is None else guard.control
        self.score_backing.prepare(
            owner=owner, logits=logits, canvas=canvas, round_control=control
        )
        self.module.run_planner_sampling_numeric_291(
            self.context,
            source,
            current,
            greedy,
            None,
            control,
        )
        self.round_index += 1
        self.round_logits = logits
        self.round_greedy = greedy
        self.pending = self.consumption_pending = True
        self.guarded_pending = guard is not None
        return self.sampled

    def finish_consumption(self):
        """Caller invokes AFTER transfer/history's final device enqueue."""
        if not self.consumption_pending:
            raise RuntimeError("sampling has no final consumption pending")
        self.module.finish_planner_ordered_sampling_consumption_291(self.context)
        self.consumption_pending = False

    def commit_wire(self, value):
        """Called immediately after the existing single TP scalar host read.

        Commit even if later parsing raises or chooses the legacy path. A late
        sampling error must retain preceding draws, not rewind its generator.
        """
        safe = self.guarded_pending and not value & (1 << 33)
        if (
            not self.pending
            or self.consumption_pending
            or value < 0
            or (safe and value & SAMPLING_WIRE_MARKER)
            or (
                not safe and (not value & SAMPLING_WIRE_MARKER or not value & (1 << 33))
            )
        ):
            raise RuntimeError("sampling final TP gate is missing or malformed")
        count = 0 if safe else (value >> 34) & SAMPLING_WIRE_COUNT_MASK
        if self.round_greedy and count != 0:
            raise RuntimeError("greedy sampling consumed nonzero RNG draws")
        self.module.commit_planner_ordered_sampling_rng_291(self.context, count)
        self.pending = False
        self.guarded_pending = False

    @property
    def status(self):
        return self.outputs[9]

    @property
    def packet(self):
        return self.outputs[2]

    @property
    def confidence(self):
        return self.outputs[8]

    def release(self):
        if self.consumption_pending:
            self.finish_consumption()
        if self.round_guard is not None:
            self.round_guard.release()
        # A canceled request may destroy its private generator; it must not
        # reenter the legacy sampler while this uncommitted owner is alive.
        if self.score_backing is not None:
            self.score_backing.release()
        self.context = None

    def handoff(
        self, *, state, session, compiled, generator, guarded=False, receipt_owner=None
    ):
        if (
            self.pending
            or self.consumption_pending
            or self.round_logits is None
            or self.owner[0] is not session
            or self.owner[1] is not compiled
            or self.generator is not generator
        ):
            raise RuntimeError("sampling handoff precedes its committed RNG/owner gate")
        return PreparedSamplingHandoff(
            self,
            self.round_index,
            state,
            session,
            compiled,
            state.canvas,
            generator,
            tensor_storage_spec(self.round_logits),
            self.round_greedy,
            guarded=guarded,
            receipt_owner=receipt_owner,
            receipt=None if receipt_owner is None else receipt_owner.verified_receipt,
            guarded_round=0 if receipt_owner is None else receipt_owner.guarded_round,
        )


@dataclass(slots=True)
class PreparedSamplingHandoff:
    """One exact first-solve substitution, never a cache or RNG rewind."""

    workspace: PlannerSamplingWorkspace
    round_index: int
    state: object
    session: object
    compiled: object
    canvas: object
    generator: torch.Generator | None
    logits_spec: tuple[object, ...]
    greedy: bool
    consumed: bool = False
    guarded: bool = False
    receipt_owner: object | None = None
    receipt: object | None = None
    guarded_round: int = 0

    def _validate_receipt(self):
        if self.receipt_owner is not None:
            validate_prepared_receipt(
                self.receipt_owner, self.receipt, self.guarded_round
            )

    def validate(
        self,
        *,
        state,
        session,
        compiled,
        logits,
        generator,
        greedy,
        settings,
        committed_tokens,
        frozen_positions,
    ):
        self._validate_receipt()
        validate_prepared_weighted_owner(
            self, state=state, session=session, compiled=compiled, logits=logits
        )
        plan = self.workspace.score_backing.requirements
        expected = plan.objective
        if (
            self.workspace.pending
            or self.workspace.consumption_pending
            or greedy is not self.greedy
            or self.workspace.round_greedy is not self.greedy
            or generator is not self.generator
            or settings.algorithm.value != expected
            or committed_tokens is not None
            or any(frozen_positions)
            or not settings.allow_t2t
        ):
            raise RuntimeError(
                "sampling first-solve handoff lost its exact round/owner/policy"
            )
        session._check_block(compiled)

    def consume(self, logits):
        from ..results import ParametricPosteriorResult

        self._validate_receipt()
        consume_prepared_weighted_once(self, logits)
        sample = self.workspace.sampled
        return ParametricPosteriorResult(
            sample.tokens,
            sample.selected_confidence,
            sample.current_confidence,
            self.workspace.outputs[7],
            {
                "native_ordered_sampling_reused": True,
                "posterior_target_map_witness_computed": False,
                "posterior_commit_confidence": "global_constrained_token_marginal",
            },
            chain=self.workspace,
        )


def consume_sampling_wire(value, *, rank, workspace):
    """Remove the extension only after TP0 has committed the actual RNG."""
    if value < 0:
        raise RuntimeError("sampling TP status has its reserved sign bit set")
    if value & SAMPLING_WIRE_MARKER:
        if not value & (1 << 33):
            raise RuntimeError("sampling TP packet is not a weighted result")
        count = (value >> 34) & SAMPLING_WIRE_COUNT_MASK
        if count % 4:
            raise RuntimeError("sampling TP draw count is malformed")
        if rank == 0:
            if workspace is None:
                raise RuntimeError("sampling TP0 lost its request generator")
            workspace.commit_wire(value)
        return value & ((1 << 34) - 1)
    if workspace is not None and workspace.pending:
        if not getattr(workspace, "guarded_pending", False) or value & (1 << 33):
            raise RuntimeError("sampling final TP gate lost the actual draw count")
        workspace.commit_wire(value)  # Device branch was safe: no old packet/RNG reads.
    return value
