"""BLOCK-owned MAP using the shared native planner/DMA dictionary.

Only topology/class membership is shared with Boolean. Scores stay in the
original log domain. Tokens-only consumers omit confidence; transfer consumers
keep the float32 effective-score and torch.logsumexp contract. No posterior/logZ
is computed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ....native import cooperative_beta
from .solver_plan import (
    Confidence,
    NumericDomain,
    Selection,
    SolverOperators,
    solver_requirements,
)
from .solver_workspace import (
    BlockScoreWorkspace,
    claim_retired_weighted_outputs,
    consume_prepared_weighted_once,
    consume_score_preparation,
    validate_block_owner,
    validate_prepared_receipt,
    validate_prepared_weighted_owner,
)


@dataclass(frozen=True, slots=True)
class PlannerMapResult:
    viterbi_tokens: torch.Tensor

    @property
    def log_z(self):
        return None


@dataclass(slots=True)
class PlannerMapWorkspace:
    owner: tuple[object, ...]
    context: object | None
    scores: torch.Tensor
    confidence: torch.Tensor | None
    normalizers: torch.Tensor | None
    invalid_rows: torch.Tensor
    tokens: torch.Tensor
    status: torch.Tensor
    result: PlannerMapResult
    reserved: tuple[int, int, int]
    module: object
    score_backing: BlockScoreWorkspace
    semantic_metadata: object | None = None
    round_guard: object | None = None
    result_transferred: bool = False
    posterior_confidence: object | None = None

    @property
    def logits_dtype(self):
        return self.score_backing.logits_dtype

    @classmethod
    @consume_score_preparation
    def prepare(cls, *, owner, bridge, logits, tokens, status, reserved, requirements=None, backing=None):
        module = cooperative_beta._native_module()
        if module is None or not hasattr(module, "make_planner_viterbi_context"):
            return None
        if (not logits.is_cuda or logits.ndim != 2 or not logits.is_contiguous()
                or logits.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64)):
            return None
        requirements = requirements or solver_requirements("block_viterbi")
        requirements.require_operators(SolverOperators.WITNESS)
        if (requirements.domain is not NumericDomain.LOG_SCORE
                or requirements.selection not in (Selection.STABLE_MAP, Selection.SEMANTIC_LEXICOGRAPHIC)
                or requirements.confidence not in (Confidence.MODEL_FLOAT32, Confidence.NONE)
                or (requirements.confidence is Confidence.NONE
                    and requirements.selection is not Selection.STABLE_MAP)):
            raise ValueError("MAP plan changed numerical or selection semantics")
        if backing is None:
            backing = BlockScoreWorkspace.allocate(
                owner=owner, requirements=requirements, module=module, logits=logits,
                prompt_tail=0, reserved=reserved,
            )
        else:
            backing.validate_preparation(owner=owner, requirements=requirements, module=module,
                                         logits=logits, prompt_tail=0, reserved=reserved)
        if backing is None:
            return None
        if requirements.confidence is Confidence.NONE:
            scores, invalid_rows = backing.buffers
            confidence = normalizers = None
        else:
            scores, confidence, normalizers, invalid_rows = backing.buffers
        context = module.make_planner_viterbi_context(bridge, scores, normalizers, invalid_rows, tokens, status)
        if context is None:
            return None  # Explicit native capacity/unsupported/staged fallback.
        return cls(owner, context, scores, confidence, normalizers, invalid_rows, tokens,
                   status, PlannerMapResult(tokens), reserved, module, backing)

    def _prepare_round(self, *, owner, logits, tokens, status, round_control=None,
                       fixed_tokens=None, fixed_mask=None):
        if tokens is not self.tokens or status is not self.status:
            raise RuntimeError("native MAP lost its exact BLOCK owner")
        fixed = ({"fixed_tokens": fixed_tokens, "fixed_mask": fixed_mask}
                 if fixed_tokens is not None or fixed_mask is not None else {})
        self.score_backing.prepare(owner=owner, logits=logits, round_control=round_control, **fixed)

    def run_prepared(self, *, owner, logits, tokens, status, guard, prefix=None):
        semantic = self.score_backing.requirements.selection is Selection.SEMANTIC_LEXICOGRAPHIC
        if guard is not self.round_guard or semantic != (prefix is not None):
            raise RuntimeError("prepared MAP lost its guarded BLOCK owner")
        if semantic and (self.semantic_metadata is None or prefix.owner is not self.semantic_metadata.kernel):
            raise RuntimeError("prepared semantic MAP prefix lost its exact BLOCK owner")
        guard.validate(owner)
        self._prepare_round(owner=owner, logits=logits, tokens=tokens, status=status, round_control=guard.control)
        if prefix is None:
            self.module.run_prepared_planner_viterbi_into(self.context, guard.control)
        else:
            self.module.run_prepared_planner_semantic_viterbi_into(
                self.context, prefix.tape, *prefix.hole_tokens,
                prefix.argument_begin, prefix.include_scalar_values, guard.control,
            )
        return self.result, self.confidence, self.normalizers

    def run(self, *, owner, logits, tokens, status, fixed_tokens=None, fixed_mask=None):
        if self.score_backing.requirements.selection is not Selection.STABLE_MAP:
            raise RuntimeError("semantic MAP requires its original prefix objective")
        self._prepare_round(owner=owner, logits=logits, tokens=tokens, status=status,
                            fixed_tokens=fixed_tokens, fixed_mask=fixed_mask)
        self.module.run_planner_viterbi_into(self.context)
        return self.result, self.confidence, self.normalizers

    def run_certified(self, *, owner, logits, candidate_tokens, holes, packet):
        """Opt-in feasibility policy; rejected proposals use THIS ordinary MAP.

        A successful Boolean query preserves the native proposal, not the
        maximum-score witness. Never called by the default ordinary run().
        """
        from llada_runtime.fused_certificate import run
        return run(self, owner=owner, logits=logits, candidate_tokens=candidate_tokens,
                   holes=holes, packet=packet)

    def prepare_semantic(self, *, owner, publication, kernel, source, include_scalar=False):
        """Bind metadata only; the MAP dictionary owns the sole numeric DP."""
        from .planner_semantic import (
            prepare_planner_semantic_metadata,
            prepare_planner_semantic_policy,
        )

        validate_block_owner(self.owner, owner, self.context)
        if self.score_backing.requirements.selection is not Selection.SEMANTIC_LEXICOGRAPHIC:
            raise RuntimeError("MAP BLOCK was not planned for semantic selection")
        if self.semantic_metadata is not None:
            if self.semantic_metadata.kernel is not kernel:
                raise RuntimeError("semantic MAP BLOCK kernel changed")
            if (self.semantic_metadata.prefix.scalar is not None) != include_scalar:
                raise RuntimeError("semantic MAP BLOCK scalar policy changed")
            return True
        metadata = prepare_planner_semantic_metadata(kernel, source.shape[0], source.device,
                                                    publication=publication, anchor=source)
        if metadata is None or not hasattr(self.module, "prepare_planner_viterbi_semantic"):
            return False
        schema = publication.runtime.sampling_schema(publication.ticket, publication.bridge, self.module, source)
        if not self.module.prepare_planner_viterbi_semantic(
            self.context, schema, metadata.columns, metadata.prefix.output,
            metadata.prefix.witness_output, metadata.cells, metadata.start,
            native_columns=metadata.native_columns,
        ):
            return False
        metadata = prepare_planner_semantic_policy(
            metadata, publication, self.module, self.context, full=False, source=source,
            include_scalar=include_scalar)
        if metadata is None:
            return False
        self.semantic_metadata = metadata
        return True

    def run_semantic(self, *, owner, logits, tokens, status, prefix):
        if self.semantic_metadata is None or prefix.owner is not self.semantic_metadata.kernel:
            raise RuntimeError("semantic MAP prefix lost its exact BLOCK owner")
        self._prepare_round(owner=owner, logits=logits, tokens=tokens, status=status)
        self.module.run_planner_semantic_viterbi_into(
            self.context, prefix.tape, *prefix.hole_tokens,
            prefix.argument_begin, prefix.include_scalar_values,
        )
        return self.result, self.confidence, self.normalizers

    def release(self):
        if self.semantic_metadata is not None and self.semantic_metadata.prefix.scalar is not None:
            self.semantic_metadata.prefix.scalar.release()
        if self.round_guard is not None:
            self.round_guard.release()
        self.score_backing.release()
        self.context = None


@dataclass(slots=True)
class PreparedMapHandoff:
    """Existing decoder FIRST-solve substitution after a refused device commit.

    Only this slow boundary materializes tokens/confidences. Later genuine
    exclusions keep the original controller and solve; no result caching.
    """

    workspace: object
    round_index: int
    state: object
    session: object
    compiled: object
    canvas: object
    logits_spec: tuple[object, ...]
    generator: object
    greedy: bool
    numeric: PlannerMapWorkspace
    receipt_owner: object
    receipt: object
    consumed: bool = False

    def _validate_receipt(self):
        validate_prepared_receipt(self.receipt_owner, self.receipt, self.round_index)

    def validate(self, *, state, session, compiled, logits, generator, greedy,
                 settings, committed_tokens, frozen_positions):
        self._validate_receipt()
        validate_prepared_weighted_owner(self, state=state, session=session, compiled=compiled, logits=logits)
        if (settings.algorithm.value != "native_fast_block_viterbi" or generator is not self.generator
                or greedy is not self.greedy or committed_tokens is not None
                or any(frozen_positions) or not settings.allow_t2t):
            raise RuntimeError("prepared MAP first-solve policy changed")

    def consume(self, logits, *, confidence_provider=None):
        from ..results import ParametricPosteriorResult

        self._validate_receipt()
        consume_prepared_weighted_once(self, logits)
        self.session._check_block(self.compiled)
        work = self.numeric
        # The final TP pack rejects weighted status != 1 as malformed before
        # issuing this receipt. Do not read the same status back a second time.
        retired = claim_retired_weighted_outputs(work, enqueue_closed=(
            work.context is None and not work.score_backing.live and not self.workspace.live))
        tokens = work.tokens if retired else work.tokens.clone()
        selected_host = tuple(int(token) for token in tokens.cpu().tolist())
        structural = frozenset({work.reserved[1]}) if getattr(work.posterior_confidence, 'weighted_delete', False) else frozenset()
        if self.session._replay_actions(self.compiled, selected_host, structural_token_ids=structural) is None:
            raise RuntimeError("selected parametric path failed exact replay")
        if confidence_provider is None:
            rows = torch.arange(tokens.numel(), device=tokens.device)
            selected = torch.exp(work.confidence[rows, tokens] - work.normalizers)
            current = torch.exp(work.confidence[rows, self.canvas.generated_tokens] - work.normalizers)
        else:
            # Algorithm-supplied query probabilities are consumed only AFTER
            # the same receipt, owner, one-use and exact replay checks.
            selected, current = confidence_provider(work, tokens, self.canvas)
        return ParametricPosteriorResult(
            tokens, selected, current, None,
            {"native_prepared_map_reused": True, "posterior_target_map_witness_computed": True,
             "posterior_commit_confidence": "local_model_probability", "weighted_delete": bool(structural)},
            chain=PlannerMapResult(tokens),
        )
