"""Shared request/BLOCK score backing and numeric-domain dispatch.

This layer owns no algorithmic selector. Requested MAP confidence remains FP32;
probability and log-mass controllers share the same FP64 preparation without
silently exponentiating log-beta. Boolean plans cannot allocate this backing.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps

import torch

from .solver_plan import Confidence, NumericDomain, SolverRequirements


def tensor_storage_spec(tensor):
    return (
        tensor.shape,
        tensor.stride(),
        tensor.dtype,
        tensor.device,
        tensor.data_ptr(),
        tensor.storage_offset(),
        tensor.untyped_storage().nbytes(),
    )


def consume_score_preparation(prepare):
    """Move optional pending storage into exactly one first-admission factory.

    A capacity/unsupported result or exception drops the pending allocation
    before an exact fallback can allocate its own storage. No round uses this.
    """

    @wraps(prepare)
    def consume(*args, **kwargs):
        backing = kwargs.get("backing")
        if backing is not None:
            # Until this exact caller owns the one-shot pending allocation,
            # even an error must not retire another workspace's live storage.
            backing.claim_preparation(kwargs.get("owner"))
        try:
            result = prepare(*args, **kwargs)
            if backing is not None:
                if result is None:
                    backing.discard_preparation()
                elif result.score_backing is not backing:
                    raise RuntimeError(
                        "BLOCK preparation factory replaced admitted backing"
                    )
            return result
        except BaseException:
            if backing is not None:
                backing.discard_preparation()
            raise

    return consume


def validate_block_owner(expected, actual, context):
    if (
        context is None
        or len(actual) != len(expected)
        or any(a is not b for a, b in zip(actual[:4], expected[:4], strict=True))
        or actual[4:] != expected[4:]
    ):
        raise RuntimeError("native solver lost its exact BLOCK owner")


def retain_native_proposal(workspace, step):
    """Keep the original sampled tape for the shared exact handoff boundary."""
    from ....models.llada.canvas import LLaDABlockCanvas

    if workspace.native_outputs is None:
        workspace.native_outputs = tuple(torch.empty_like(t) for t in step.outputs)
        workspace.native_canvas = LLaDABlockCanvas(
            workspace.native_outputs[0],
            workspace.native_outputs[1],
            step.source_canvas.origin_mask,
            step.source_canvas.prompt_tail_len,
        )
    raw_outputs = getattr(step, "raw_outputs", None)
    for saved, actual in zip(
        workspace.native_outputs,
        raw_outputs if raw_outputs is not None else step.outputs,
        strict=True,
    ):
        if (
            saved.shape != actual.shape
            or saved.dtype != actual.dtype
            or saved.device != actual.device
        ):
            raise RuntimeError("retained native proposal changed BLOCK geometry")
        saved.copy_(actual)
    # The retained tape always belongs to this round's exact source canvas.
    if workspace.native_canvas.origin_mask is not step.source_canvas.origin_mask:
        workspace.native_canvas = LLaDABlockCanvas(
            workspace.native_outputs[0],
            workspace.native_outputs[1],
            step.source_canvas.origin_mask,
            step.source_canvas.prompt_tail_len,
        )
    step.outputs = workspace.native_outputs
    step.candidate_canvas = workspace.native_canvas
    step.device_record = workspace.native_outputs[-1]
    if raw_outputs is not None:
        step.raw_outputs = workspace.native_outputs


def validate_prepared_weighted_owner(handoff, *, state, session, compiled, logits):
    """Common first-solve substitution identity, not another solve controller."""
    if (
        handoff.consumed
        or handoff.workspace.round_index != handoff.round_index
        or state is not handoff.state
        or session is not handoff.session
        or compiled is not handoff.compiled
        or state.canvas is not handoff.canvas
        or tensor_storage_spec(logits) != handoff.logits_spec
    ):
        raise RuntimeError("prepared weighted handoff lost its exact round/owner")
    session._check_block(compiled)


def consume_prepared_weighted_once(handoff, logits):
    if (
        handoff.consumed
        or handoff.workspace.round_index != handoff.round_index
        or tensor_storage_spec(logits) != handoff.logits_spec
    ):
        raise RuntimeError("prepared weighted handoff was reused or changed")
    handoff.consumed = True


def claim_retired_weighted_outputs(numeric, *, enqueue_closed):
    """Transfer the final allocation only after every owning enqueue is closed.

    Callers must validate the exact first-result receipt/round before entering
    here. Live compatibility consumers still clone. Retirement is explicit
    native-context/score/guard invalidation, not Python reference liveness.
    Tensor references keep the request-owned allocations alive after native
    context/slot release; no pool or later controller solve can write them.
    """
    if numeric.result_transferred:
        raise RuntimeError("weighted first result ownership was already transferred")
    if enqueue_closed:
        numeric.result_transferred = True
    return enqueue_closed


def validate_prepared_receipt(owner, receipt, round_index):
    if (
        receipt is None
        or receipt is not owner.verified_receipt
        or not owner.weighted_handoff
        or not owner.first_result_taken
        or not receipt.weighted
        or receipt.accepted
        or receipt.viable
        or owner.guarded_round != round_index
        or owner.round_guard.round_index != round_index
    ):
        raise RuntimeError("prepared weighted first-solve has no verified TP receipt")


@dataclass(slots=True)
class PreparedWeightedRound:
    """Shared device branch and exact native-tape retention, not a selector.

    Constructed only after the first real unsafe solve has prepared numeric
    storage. A BLOCK may alternate safe/unsafe; no history or RNG is settled
    here. The existing final TP receipt is the only host branch decision.
    """

    owner: tuple[object, ...]
    module: object
    control: torch.Tensor
    native_outputs: tuple[torch.Tensor, ...] | None = None
    native_canvas: object | None = None
    live: bool = True
    round_index: int = 0

    @classmethod
    def allocate(cls, owner, module, step, *, retained=None):
        control = torch.empty(2, device=step.device_viability.device, dtype=torch.int64)
        result = cls(owner, module, control)
        # Allocate only: retain_native_proposal copies on an admitted round.
        result.native_outputs = (
            tuple(torch.empty_like(t) for t in step.outputs)
            if retained is None
            else retained.native_outputs
        )
        if result.native_outputs is None:
            raise RuntimeError("prepared weighted round lost its retained native tape")
        from ....models.llada.canvas import LLaDABlockCanvas

        result.native_canvas = (
            retained.native_canvas
            if retained is not None
            else LLaDABlockCanvas(
                result.native_outputs[0],
                result.native_outputs[1],
                step.source_canvas.origin_mask,
                step.source_canvas.prompt_tail_len,
            )
        )
        return result

    def validate(self, owner):
        validate_block_owner(self.owner, owner, self if self.live else None)

    def begin(self, owner, step):
        self.validate(owner)
        if not step.boolean_evaluated or step.weighted_result:
            raise RuntimeError(
                "prepared weighted round needs the current Boolean producer"
            )
        self.module.publish_weighted_round_control(
            step.device_viability,
            step.history.packet,
            self.control,
            step.history.horizon,
            **(
                {"native_control": step.native_control}
                if getattr(step, "native_control", None) is not None
                else {}
            ),
        )
        retain_native_proposal(self, step)
        self.round_index += 1

    def release(self):
        self.live = False


@dataclass(slots=True)
class BlockScoreWorkspace:
    owner: tuple[object, ...]
    requirements: SolverRequirements
    module: object
    # Private allocations; native/graph ingress checks external inputs.
    buffers: tuple[torch.Tensor, ...]
    logits_dtype: torch.dtype
    prompt_tail: int
    reserved: tuple[int, int, int]
    live: bool = True
    normalization_context: object | None = None
    normalization_workspace_bytes: int = 0
    mass_normalization_context: object | None = None
    preparation_pending: bool = False
    fixed_score_preparation: object | None = None
    resource_lease: object | None = None
    pipeline_context: object | None = None

    @property
    def can_prepare_guard(self):
        """Freeze capability at first unsafe admission, before a later round."""
        if self.requirements.domain is NumericDomain.LOG_SCORE:
            return self.normalization_context is not None
        return self.mass_normalization_context is not None

    @staticmethod
    def _score_layout(requirements):
        if not requirements.weighted:
            raise ValueError("Boolean plan must not allocate weighted score backing")
        if requirements.missing_primitives:
            raise ValueError("solver plan requires unimplemented primitives")
        if requirements.unsupported_features:
            raise ValueError("solver plan requires unsupported structural primitives")
        if requirements.needs_auxiliary_confidence:
            raise ValueError("auxiliary confidence backing is not implemented")

    @classmethod
    def allocate(cls, *, owner, requirements, module, logits, prompt_tail, reserved):
        if (
            not logits.is_cuda
            or logits.ndim != 2
            or not logits.is_contiguous()
            or logits.dtype
            not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        ):
            return None
        result = cls.allocate_geometry(
            owner=owner,
            requirements=requirements,
            module=module,
            shape=tuple(logits.shape),
            dtype=logits.dtype,
            device=logits.device,
            prompt_tail=prompt_tail,
            reserved=reserved,
        )
        if result is not None:
            result.preparation_pending = False  # Already owned by this legacy factory.
        return result

    @classmethod
    def allocate_geometry(
        cls, *, owner, requirements, module, shape, dtype, device, prompt_tail, reserved
    ):
        """Allocate real BLOCK outputs without logits values or a dummy input.

        Only a declared model-output ABI may use this before its first forward.
        This runs on the model thread, never on the CPU planner worker, and
        does not touch the planner ticket or wait for its device publication.
        """
        cls._score_layout(requirements)
        device = torch.device(device)
        if (
            len(shape) != 2
            or any(type(n) is not int or n <= 0 for n in shape)
            or type(prompt_tail) is not int
            or prompt_tail < 0
        ):
            raise ValueError("invalid BLOCK score geometry")
        if device.type != "cuda" or dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            return None
        if requirements.confidence is Confidence.MODEL_FLOAT32 and not hasattr(
            module, "make_model_float32_logsumexp_context"
        ):
            return None
        if requirements.domain is NumericDomain.LOG_SCORE:
            scores = torch.empty(
                shape,
                device=device,
                dtype=torch.float64 if dtype == torch.float64 else torch.float32,
            )
            invalid = torch.empty(shape[0], device=device, dtype=torch.int32)
            if requirements.confidence is Confidence.NONE:
                # A tokens-only MAP result needs neither model probabilities
                # nor FP64 -> FP32 confidence copies or logsumexp scratch.
                buffers = scores, invalid
            else:
                confidence = (
                    torch.empty(shape, device=device, dtype=torch.float32)
                    if dtype == torch.float64
                    else scores
                )
                normalizers = torch.empty(shape[0], device=device, dtype=torch.float32)
                buffers = scores, confidence, normalizers, invalid
        elif requirements.domain in (NumericDomain.LOG_MASS, NumericDomain.PROBABILITY):
            buffers = (
                torch.empty(shape, device=device, dtype=torch.float64),
                torch.empty(shape[0], device=device, dtype=torch.int64),
            )
        else:
            raise ValueError("unmapped score preparation domain")
        normalization_context, normalization_bytes = None, 0
        if requirements.confidence is Confidence.MODEL_FLOAT32:
            confidence, normalizers = buffers[1:3]
            normalization_context, normalization_bytes = (
                module.make_model_float32_logsumexp_context(confidence, normalizers)
            )
        mass_context = None
        if requirements.domain in (
            NumericDomain.LOG_MASS,
            NumericDomain.PROBABILITY,
        ) and hasattr(module, "make_guarded_mass_normalization_context"):
            mass_context = module.make_guarded_mass_normalization_context(buffers[0])
        return cls(
            owner,
            requirements,
            module,
            buffers,
            dtype,
            prompt_tail,
            reserved,
            normalization_context=normalization_context,
            normalization_workspace_bytes=normalization_bytes,
            mass_normalization_context=mass_context,
            preparation_pending=True,
        )

    def claim_preparation(self, owner):
        validate_block_owner(self.owner, owner, self if self.live else None)
        if not self.preparation_pending:
            raise RuntimeError("BLOCK score preparation was already consumed")
        self.preparation_pending = False

    def validate_preparation(
        self, *, owner, requirements, module, logits, prompt_tail, reserved
    ):
        """First binding consumes the same admitted geometry and real storage."""
        validate_block_owner(self.owner, owner, self if self.live else None)
        if (
            requirements != self.requirements
            or module is not self.module
            or prompt_tail != self.prompt_tail
            or reserved != self.reserved
            or logits.dtype != self.logits_dtype
            or logits.device != self.buffers[0].device
            or logits.shape != self.buffers[0].shape
            or not logits.is_contiguous()
        ):
            raise RuntimeError(
                "prepared BLOCK scores changed owner/geometry/requirements"
            )

    def discard_preparation(self):
        """Failed admission must not retain H×V storage alongside exact fallback."""
        self.release()
        if self.resource_lease is not None:
            self.resource_lease.release()
        self.buffers = ()

    def _normalize_model_confidence(self, confidence, normalizers, round_control=None):
        if self.normalization_context is not None:
            arguments = () if round_control is None else (round_control,)
            self.module.run_model_float32_logsumexp_into(
                self.normalization_context, *arguments
            )
        elif confidence.is_cuda:
            raise RuntimeError("model confidence lost its BLOCK normalization owner")
        else:  # CPU compatibility/oracle, never native serving.
            torch.logsumexp(confidence, dim=-1, out=normalizers)

    def prepare(self, *, owner, logits, canvas=None, round_control=None,
                fixed_tokens=None, fixed_mask=None):
        validate_block_owner(self.owner, owner, self if self.live else None)
        if (
            logits.dtype != self.logits_dtype
            or logits.shape != self.buffers[0].shape
            or logits.device != self.buffers[0].device
            or not logits.is_contiguous()
        ):
            raise RuntimeError("native solver score backing changed BLOCK geometry")
        has_fixed = fixed_tokens is not None or fixed_mask is not None
        if (self.pipeline_context is not None and round_control is None and not has_fixed
                and self.pipeline_context.prepare(self, logits)):
            return
        if has_fixed and (self.requirements.domain is not NumericDomain.LOG_SCORE
                          or self.requirements.confidence is not Confidence.NONE
                          or round_control is not None):
            raise ValueError("fused fixed rows require unguarded tokens-only MAP scores")
        if self.requirements.domain is NumericDomain.LOG_SCORE:
            if self.requirements.confidence is Confidence.NONE:
                scores, invalid = self.buffers
                confidence = normalizers = None
            else:
                scores, confidence, normalizers, invalid = self.buffers
            arguments = () if round_control is None else (round_control,)
            if has_fixed:
                from .fixed_scores_cuda import FixedScorePreparation
                if self.fixed_score_preparation is None:
                    self.fixed_score_preparation = FixedScorePreparation(logits)
                self.fixed_score_preparation.prepare(
                    logits, scores, invalid, fixed_tokens, fixed_mask, self.reserved)
            else:
                self.module.prepare_planner_map_scores(
                    logits, scores, confidence, invalid, *self.reserved, *arguments
                )
            if confidence is not None:
                self._normalize_model_confidence(confidence, normalizers, round_control)
        else:
            if round_control is not None and self.mass_normalization_context is None:
                raise ValueError(
                    "mass preparation has no exact guarded normalization for this runtime"
                )
            if canvas is None:
                raise ValueError("mass preparation requires the authoritative canvas")
            source, current = self.buffers[:2]
            arguments = () if round_control is None else (round_control,)
            self.module.prepare_planner_full_logits(
                logits,
                source,
                canvas,
                current,
                self.prompt_tail,
                *self.reserved,
                *arguments,
            )
            if round_control is not None:
                self.module.run_guarded_mass_normalization_into(
                    self.mass_normalization_context,
                    round_control,
                    self.requirements.domain is NumericDomain.PROBABILITY,
                )
            else:
                torch.log_softmax(source, dim=-1, out=source)
                if self.requirements.domain is NumericDomain.PROBABILITY:
                    source.exp_()

    def release(self):
        self.live = False
        self.preparation_pending = False
        self.normalization_context = None
        self.mass_normalization_context = None
        self.fixed_score_preparation = None
        self.pipeline_context = None
