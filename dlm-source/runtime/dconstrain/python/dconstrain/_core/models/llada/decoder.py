"""Framework-neutral LLaDA block denoising over an exact grammar session."""

from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from torch import Tensor
from ...algorithms import ConstraintDecodingAlgorithm
from ...errors import NoAcceptingPathError
from ...protocols.kimi.descriptor import (
    ARGUMENT_BEGIN,
    KIMI_CONTROL_TOKEN_ID_BY_LITERAL,
)
from ...protocols.kimi.parametric import ParametricSemanticGuideEvent
from .canvas import LLaDABlockCanvas, SlotKind
from .config import LLaDADecodingSettings
from .edits import (
    NativeEditHistory,
    NativeParallelEditDecision,
    NativeParallelProposals,
    NativeResampler,
    apply_native_anti_loop_exclusions,
    merged_native_edit_history,
    native_anti_loop_directive,
    propose_native_parallel_edit,
    record_native_transfers,
)
from .parametric_session import (
    AcceptedParametricBlockReplay,
    CompiledParametricKimiBlock,
    ParametricKimiBlockSession,
)
from .problem import CommittedTokens, LLaDABlockProblem, canonical_committed_tokens
from .replay import ParametricSemanticPrefix, ParametricSemanticValueSpan
from ...runtime.torch.results import (
    ParametricPosteriorResult,
    ViabilityCheckResult,
    ViabilityGatedTransferResult,
)
import math
import torch


@dataclass(slots=True)
class LLaDABlockDecodeState:
    """Mutable request-local state for one physical diffusion block."""

    canvas: LLaDABlockCanvas
    edit_history: NativeEditHistory = field(default_factory=NativeEditHistory)
    constraint_rejection_history: NativeEditHistory = field(
        default_factory=NativeEditHistory
    )
    viability_no_progress_rounds: int = 0
    viability_cycle_break_active: bool = False
    # Optional policy storage belongs to this physical canvas, never a cache.
    projection_refresh_budget: Tensor | None = field(default=None, init=False, repr=False)
    _accepted_replay_cache: (
        tuple[
            LLaDABlockCanvas,
            CompiledParametricKimiBlock,
            AcceptedParametricBlockReplay | None,
        ]
        | None
    ) = field(default=None, init=False, repr=False)

    @classmethod
    def initialize(
        cls,
        tokens: Tensor,
        *,
        prompt_tail_len: int,
        mask_id: int,
        origin_mask: Tensor | None = None,
    ) -> LLaDABlockDecodeState:
        canvas = LLaDABlockCanvas.initialize(
            tokens,
            prompt_tail_len=prompt_tail_len,
            mask_id=mask_id,
            origin_mask=origin_mask,
        )
        return cls(canvas=canvas)

    def _accepted_token_ids(self) -> tuple[int, ...] | None:
        host_rows = (
            torch.stack(
                (
                    self.canvas.generated_tokens.to(dtype=torch.long),
                    self.canvas.generated_slot_kinds.to(dtype=torch.long),
                ),
                dim=1,
            )
            .detach()
            .cpu()
            .tolist()
        )
        if any(kind == int(SlotKind.MASK_ACTIVE) for _token, kind in host_rows):
            return None
        return tuple(int(token) for token, _kind in host_rows)

    def accepted(self, block: CompiledParametricKimiBlock) -> bool:
        return self.accepted_replay(block) is not None

    def accepted_replay(
        self,
        block: CompiledParametricKimiBlock,
    ) -> AcceptedParametricBlockReplay | None:
        """Return the authoritative accepted replay for one final commit."""

        cached = self._accepted_replay_cache
        if cached is not None and cached[0] is self.canvas and cached[1] is block:
            return cached[2]
        token_ids = self._accepted_token_ids()
        accepted = None if token_ids is None else block.accepted_replay(token_ids)
        self._accepted_replay_cache = (self.canvas, block, accepted)
        return accepted

    def remember_incomplete(
        self,
        block: CompiledParametricKimiBlock,
        *,
        active_mask_count: int,
    ) -> None:
        """Cache an authoritative active-MASK proof for the current canvas."""

        if type(active_mask_count) is not int or active_mask_count <= 0:
            raise ValueError("incomplete canvas proof requires a positive MASK count")
        self._accepted_replay_cache = (self.canvas, block, None)

    def remember_accepted_replay(
        self,
        block: CompiledParametricKimiBlock,
        accepted: AcceptedParametricBlockReplay,
    ) -> None:
        """Retain an exact replay already proven for the current canvas."""

        if accepted is None:
            raise ValueError("accepted replay cache requires an accepted tape")
        if accepted.block is not block:
            raise ValueError("accepted replay cache belongs to a different block")
        self._accepted_replay_cache = (self.canvas, block, accepted)


@dataclass(frozen=True, slots=True)
class LLaDABlockStep:
    state: LLaDABlockDecodeState
    changed: bool
    structural_edit: bool
    solution: (
        ParametricPosteriorResult
        | ViabilityCheckResult
        | ViabilityGatedTransferResult
        | None
    )
    native_delete_actions: int = 0
    native_insert_actions: int = 0
    constrained_delete_actions: int = 0
    constrained_insert_actions: int = 0
    viability_gate_round: bool = False
    viability_gate_full_batch_safe: bool | None = None
    viability_gate_native_actions: int = 0
    viability_gate_accepted_actions: int = 0
    viability_gate_vetoed_actions: int = 0
    viability_gate_m2t_vetoed_actions: int = 0
    viability_gate_t2t_vetoed_actions: int = 0
    viability_gate_structural_vetoed_actions: int = 0
    viability_gate_empty_subset: bool = False
    viability_gate_rescue_actions: int = 0
    viability_gate_hard_force_finish: bool = False
    viability_gate_precommit_viterbi: bool = False
    viability_gate_instability_activation: bool = False
    viability_gate_cumulative_unsafe_rounds: int = 0
    viability_gate_unsafe_round_budget: int = 0
    viability_gate_terminal_fallback: bool = False
    viability_gate_terminal_fallback_completed: bool = False
    native_prefix_draft_round: bool = False
    native_prefix_target_round: bool = False
    native_prefix_rejection_activation: bool = False


def _solve_with_soft_anti_loop(solve, logits, *, directive, prompt_tail_len):
    """Diversity exclusions are soft; never erase every grammar-legal path.

    Re-solve the original input on recovery: a failed GPU attempt may overwrite
    borrowed result buffers, so retaining the first result object is unsafe.
    All other failures propagate, including an originally empty language.
    """
    restricted = apply_native_anti_loop_exclusions(
        logits, directive=directive, prompt_tail_len=prompt_tail_len)
    try:
        return solve(restricted)
    except NoAcceptingPathError:
        result = solve(logits)
        return replace(result, audit={**result.audit, "anti_loop_exclusions_exhausted": True})


def propose_native_block_decision(
    state: LLaDABlockDecodeState,
    *,
    session: ParametricKimiBlockSession,
    native_proposals: NativeParallelProposals,
    native_resample: NativeResampler,
    m2t_threshold: float,
    native_edit_threshold: float,
    anti_loop_force_finish: bool = False,
    anti_loop_t2t_confidence: Tensor | None = None,
    frozen_positions: Sequence[bool] | None = None,
    allow_t2t: bool = True,
) -> NativeParallelEditDecision:
    """Sample the one authoritative native tape for a constrained round."""

    canvas = state.canvas
    if frozen_positions is None:
        frozen = (False,) * int(canvas.generated_tokens.numel())
    else:
        frozen = tuple(frozen_positions)
        if len(frozen) != canvas.generated_tokens.numel() or any(
            type(value) is not bool for value in frozen
        ):
            raise ValueError("frozen_positions must contain one bool per generated row")
    if type(allow_t2t) is not bool:
        raise TypeError("allow_t2t must be bool")
    if not allow_t2t:
        generated_kinds = canvas.generated_slot_kinds.tolist()
        frozen = tuple(
            frozen[position] or SlotKind(kind) is SlotKind.TOKEN_EDITABLE
            for position, kind in enumerate(generated_kinds)
        )
    profile = session.profile
    return propose_native_parallel_edit(
        canvas=canvas.tokens,
        slot_kinds=canvas.slot_kinds,
        original_mask_flags=canvas.origin_mask,
        prompt_tail_len=canvas.prompt_tail_len,
        proposals=native_proposals,
        resample=native_resample,
        mask_id=profile.mask_token_id,
        delete_id=profile.delete_token_id,
        split_id=profile.split_token_id,
        m2t_threshold=m2t_threshold,
        edit_threshold=native_edit_threshold,
        history=merged_native_edit_history(
            state.edit_history,
            state.constraint_rejection_history,
        ),
        force_finish=anti_loop_force_finish,
        anti_loop_t2t_confidence=anti_loop_t2t_confidence,
        # The overwhelmingly common native-safe round has no frozen rows.
        # Preserve ``None`` so the proposal path does not materialize an
        # all-false CUDA tensor merely to AND it into two masks.
        blocked_transfer_positions=frozen if any(frozen) else None,
    )


@dataclass(slots=True)
class _NativeProposalHandoff:
    """Single-use exact owner/proof from a completed device transaction."""

    state: LLaDABlockDecodeState
    session: ParametricKimiBlockSession
    compiled: CompiledParametricKimiBlock
    source_canvas: LLaDABlockCanvas
    native: NativeParallelEditDecision
    candidate_canvas: LLaDABlockCanvas | None = None
    viable: bool | None = None
    consumed: bool = False

    def validate(self, state, session, compiled, native) -> None:
        if (
            self.consumed
            or state is not self.state
            or session is not self.session
            or compiled is not self.compiled
            or state.canvas is not self.source_canvas
            or native is not self.native
        ):
            raise RuntimeError("native proposal handoff lost its exact owner")
        session._check_block(compiled)
        if self.candidate_canvas is not None and (
            self.candidate_canvas.tokens is not native.action_tape
            or native.anti_loop.position is not None
            or native.delete_offsets
            or native.split_offsets
            or self.candidate_canvas.slot_kinds is not native.nonstructural_slot_kinds
            or self.candidate_canvas.origin_mask is not state.canvas.origin_mask
        ):
            raise RuntimeError("native proposal handoff changed its certified tape")
        if self.viable is not None and (
            type(self.viable) is not bool or self.candidate_canvas is None
        ):
            raise RuntimeError("native proposal handoff has no Boolean tape owner")

    def consume(self, state, session, compiled, native) -> None:
        self.validate(state, session, compiled, native)
        self.consumed = True


def decode_block_step(
    state: LLaDABlockDecodeState,
    *,
    session: ParametricKimiBlockSession,
    compiled: CompiledParametricKimiBlock,
    logits: Tensor,
    native_proposals: NativeParallelProposals,
    native_resample: NativeResampler,
    settings: LLaDADecodingSettings,
    m2t_threshold: float,
    native_edit_threshold: float,
    t2t_margin_threshold: float,
    sample_greedily: bool = False,
    generator: object | None = None,
    force_witness: bool = False,
    suppress_structural: bool = False,
    anti_loop_force_finish: bool = False,
    anti_loop_t2t_confidence: Tensor | None = None,
    committed_tokens: CommittedTokens = None,
    frozen_positions: Sequence[bool] | None = None,
    native_decision: NativeParallelEditDecision | None = None,
    device_viability: Tensor | None = None,
    _native_handoff: _NativeProposalHandoff | None = None,
    _sampling_handoff: object | None = None,
) -> LLaDABlockStep:
    """Apply one fixed-canvas proposal, exact certificate or witness fallback."""
    canvas = state.canvas
    tail = canvas.prompt_tail_len
    generated_logits = logits[tail:]
    profile = session.profile
    if frozen_positions is None:
        frozen = (False,) * int(canvas.generated_tokens.numel())
    else:
        frozen = tuple(frozen_positions)
        if len(frozen) != canvas.generated_tokens.numel() or any(
            (type(value) is not bool for value in frozen)
        ):
            raise ValueError("frozen_positions must contain one bool per generated row")
    native = native_decision
    if _sampling_handoff is not None:
        _sampling_handoff.validate(
            state=state,
            session=session,
            compiled=compiled,
            logits=generated_logits,
            generator=generator,
            greedy=sample_greedily,
            settings=settings,
            committed_tokens=committed_tokens,
            frozen_positions=frozen,
        )
    if _native_handoff is not None:
        _native_handoff.consume(state, session, compiled, native)
        if (
            settings.algorithm
            not in {
                ConstraintDecodingAlgorithm.NATIVE_FAST_BLOCK_VITERBI,
                ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_LOCAL_CONFIDENCE_VITERBI,
                ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_GLOBAL_MARGINAL_VITERBI,
            }
            or force_witness
            or suppress_structural
            or (committed_tokens is not None)
            or any(frozen)
            or (not settings.allow_t2t)
        ):
            raise RuntimeError("native proposal handoff crossed its decoding policy")
    if native is None:
        externally_supplied_native = False
        native = propose_native_block_decision(
            state,
            session=session,
            native_proposals=native_proposals,
            native_resample=native_resample,
            m2t_threshold=m2t_threshold,
            native_edit_threshold=native_edit_threshold,
            anti_loop_force_finish=anti_loop_force_finish,
            anti_loop_t2t_confidence=anti_loop_t2t_confidence,
            frozen_positions=frozen,
            allow_t2t=settings.allow_t2t,
        )
    else:
        externally_supplied_native = _native_handoff is None
    if (
        native.prompt_tail_len != tail
        or native.action_tape.shape != canvas.tokens.shape
        or native.action_tape.device != canvas.tokens.device
        or (
            externally_supplied_native
            and native.input_key
            != tuple((int(token) for token in canvas.tokens.detach().cpu().tolist()))
        )
    ):
        raise ValueError("native_decision does not belong to the current canvas")
    if not settings.allow_t2t and native.t2t_offsets:
        raise ValueError("disabled T2T cannot appear in a native decision")
    if native.delete_offsets:
        raise ValueError("disabled DELETE cannot appear in a native decision")
    if native.split_offsets:
        raise ValueError("disabled INSERT cannot appear in a native decision")
    if not settings.allow_t2t:
        locked = list(
            canonical_committed_tokens(
                committed_tokens,
                length=int(canvas.generated_tokens.numel()),
                vocab_size=profile.vocab_size,
            )
        )
        for position, kind in enumerate(
            canvas.generated_slot_kinds.detach().cpu().tolist()
        ):
            if SlotKind(kind) is not SlotKind.TOKEN_EDITABLE:
                continue
            token_id = int(canvas.generated_tokens[position].item())
            if locked[position] is not None and locked[position] != token_id:
                raise ValueError("committed T2T row disagrees with the canvas")
            locked[position] = token_id
        committed_tokens = tuple(locked)
    if (
        settings.algorithm is ConstraintDecodingAlgorithm.NATIVE_FAST_BLOCK_VITERBI
        or settings.algorithm.uses_native_semantic_loss
    ):
        state.viability_cycle_break_active = True
        return _decode_viability_gated_viterbi(
            state,
            session=session,
            compiled=compiled,
            generated_logits=generated_logits,
            native=native,
            native_proposals=native_proposals,
            settings=settings,
            m2t_threshold=m2t_threshold,
            t2t_margin_threshold=t2t_margin_threshold,
            force_witness=force_witness,
            anti_loop_force_finish=anti_loop_force_finish,
            anti_loop_t2t_confidence=anti_loop_t2t_confidence,
            committed_tokens=committed_tokens,
            frozen_positions=frozen,
            known_native_batch=_native_handoff,
            sampling_handoff=_sampling_handoff,
        )
    action_plan = None
    def solve(candidate_logits: Tensor) -> ParametricPosteriorResult:
        if _sampling_handoff is not None and (not _sampling_handoff.consumed):
            return _sampling_handoff.consume(candidate_logits)
        return session.solve_compact(
            LLaDABlockProblem(
                compiled=compiled,
                logits=candidate_logits,
                current_tokens=canvas.generated_tokens,
                committed_tokens=committed_tokens,
                settings=settings,
                structural_actions=action_plan,
                sample_greedily=sample_greedily,
                generator=generator,
            )
        )

    def select_transfers(
        candidate_solution: ParametricPosteriorResult,
    ) -> tuple[int, ...]:
        return _ordinary_transfer_positions(
            state,
            candidate_solution,
            m2t_threshold=m2t_threshold,
            t2t_margin_threshold=t2t_margin_threshold,
            force_witness=force_witness,
        )

    solution = solve(generated_logits)
    transfer_positions = select_transfers(solution)
    changing = torch.zeros_like(canvas.generated_tokens, dtype=torch.bool)
    if transfer_positions:
        positions = torch.tensor(
            transfer_positions, dtype=torch.long, device=changing.device
        )
        selected_tokens = solution.tokens.index_select(0, positions)
        changing[positions] = selected_tokens != canvas.generated_tokens.index_select(
            0, positions
        )
    directive = native_anti_loop_directive(
        state.edit_history,
        input_key=native.input_key,
        prompt_tail_len=tail,
        changing=changing,
        t2t_confidence=native_proposals.t2t_probabilities
        if anti_loop_t2t_confidence is None
        else anti_loop_t2t_confidence,
        force_finish=anti_loop_force_finish,
    )
    if directive.position is not None:
        solution = _solve_with_soft_anti_loop(
            solve, generated_logits, directive=directive, prompt_tail_len=tail)
        transfer_positions = select_transfers(solution)
    changed = _commit_selected_transfers(
        state,
        solution,
        transfer_positions,
        mask_id=profile.mask_token_id,
        delete_id=profile.delete_token_id,
        split_id=profile.split_token_id,
    )
    if changed:
        record_native_transfers(
            state.edit_history,
            input_key=native.input_key,
            positions=(tail + position for position in transfer_positions),
            written_tokens=(
                int(solution.tokens[position].item()) for position in transfer_positions
            ),
        )
    if force_witness:
        changed = (
            _repair_nonaccepting_complete_canvas(
                state,
                compiled,
                solution,
                mask_id=profile.mask_token_id,
                delete_id=profile.delete_token_id,
                split_id=profile.split_token_id,
            )
            or changed
        )
    return LLaDABlockStep(state, changed, False, solution)


def _native_fast_semantic_loss_audit(
    algorithm: ConstraintDecodingAlgorithm,
    *,
    viterbi_pass_count: int,
) -> dict[str, object]:
    """Identify the native Boolean fast path and single-pass witness fallback."""
    if not algorithm.uses_native_semantic_loss:
        return {}
    if viterbi_pass_count not in {0, 1}:
        raise ValueError("native-fast semantic Viterbi pass count must be zero or one")
    return {
        "native_fast_safe_path": "exact_boolean_complete_native_batch_v1",
        "native_fast_safe_commit": "byte_identical_native_action_batch_v1",
        "native_insert_policy": "disabled_fixed_canvas",
        "unsafe_target": "single_lexicographic_semantic_subtree_cut_viterbi_v1",
        "unsafe_commit_confidence": (
            "local_model_probability" if algorithm.uses_local_confidence_semantic_loss
            else "global_constrained_token_marginal"
        ),
        "unsafe_viterbi_pass_limit": 1,
        "unsafe_viterbi_pass_count": viterbi_pass_count,
    }


def _gate_viterbi_fallback(
    session: ParametricKimiBlockSession,
    compiled: CompiledParametricKimiBlock,
    *,
    logits: Tensor,
    current_tokens: Tensor,
    committed_tokens: CommittedTokens,
    algorithm: ConstraintDecodingAlgorithm,
    structural_actions: object | None = None,
    semantic_commitments: tuple[ParametricSemanticGuideEvent, ...] = (),
    semantic_value_spans: tuple[ParametricSemanticValueSpan, ...] = (),
    semantic_prefix_tokens: tuple[int, ...] = (),
    native_semantic_prefix: object | None = None,
    sample_greedily: bool = False,
    generator: object | None = None,
    sampling_handoff: object | None = None,
) -> ParametricPosteriorResult:
    """Run the existing grammar witness only for explicit liveness fallback."""
    if algorithm in {ConstraintDecodingAlgorithm.NATIVE_FAST_BLOCK_VITERBI}:
        fallback_algorithm = ConstraintDecodingAlgorithm.BLOCK_VITERBI
    else:
        fallback_algorithm = ConstraintDecodingAlgorithm.ALPHA_BETA_VITERBI
    inner_settings = LLaDADecodingSettings(
        algorithm=fallback_algorithm
    )
    problem = LLaDABlockProblem(
        compiled=compiled,
        logits=logits,
        current_tokens=current_tokens,
        committed_tokens=committed_tokens,
        settings=inner_settings,
        structural_actions=structural_actions,
        semantic_commitments=semantic_commitments,
        semantic_value_spans=semantic_value_spans,
        semantic_prefix_tokens=semantic_prefix_tokens,
        native_semantic_prefix=native_semantic_prefix,
        semantic_loss_viterbi=algorithm.uses_native_semantic_loss,
        single_pass_semantic_loss_viterbi=algorithm.uses_native_semantic_loss,
        native_branch_witness=algorithm
        is ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_LOCAL_CONFIDENCE_VITERBI
        and structural_actions is None
        and (not semantic_value_spans),
        local_confidence_only=algorithm.uses_local_confidence_semantic_loss,
        local_confidence_override=False,
        sample_greedily=sample_greedily,
        generator=generator,
    )
    if (
        sampling_handoff is not None
        and native_semantic_prefix is not None
        and hasattr(sampling_handoff, "bind_prefix")
    ):
        sampling_handoff.bind_prefix(native_semantic_prefix)
    solution = (
        sampling_handoff.consume(logits)
        if sampling_handoff is not None and (not sampling_handoff.consumed)
        else session.solve_compact(problem)
    )
    if algorithm.uses_local_confidence_semantic_loss:
        audit = dict(solution.audit)
        audit.update(
            {
                "local_confidence_normalization": "float32_row_logsumexp_v1",
                "semantic_witness_confidence_override": True,
                "semantic_witness_confidence_source": "local_model_probability_on_semantic_loss_witness",
                "global_marginals_computed_but_not_used_for_witness_commit": False,
                "selection_uses_alpha": False,
                "selection_uses_beta": False,
                "computed_alpha": False,
                "computed_beta": False,
                "computed_marginals": False,
            }
        )
        solution = replace(solution, audit=audit)
    if isinstance(solution.audit, dict):
        audit_update: dict[str, object] = {
            "decoding_algorithm": algorithm.value,
            "posterior_confidence_source": algorithm.posterior_confidence_source,
            "viability_gate_certificate_witness_committed": True,
            "viability_gate_fallback_algorithm": fallback_algorithm.value,
            "viability_gate_native_fast_path": algorithm
            in {ConstraintDecodingAlgorithm.NATIVE_FAST_BLOCK_VITERBI}
            or algorithm.uses_native_semantic_loss,
        }
        if algorithm.uses_native_semantic_loss:
            pass_count = int(solution.audit.get("semantic_loss_viterbi_pass_count", -1))
            audit_update.update(
                _native_fast_semantic_loss_audit(
                    algorithm, viterbi_pass_count=pass_count
                )
            )
        solution.audit.update(audit_update)
    return solution


def _decode_viability_gated_viterbi(
    state: LLaDABlockDecodeState,
    *,
    session: ParametricKimiBlockSession,
    compiled: CompiledParametricKimiBlock,
    generated_logits: Tensor,
    native: NativeParallelEditDecision,
    native_proposals: NativeParallelProposals,
    settings: LLaDADecodingSettings,
    m2t_threshold: float,
    t2t_margin_threshold: float,
    force_witness: bool,
    anti_loop_force_finish: bool,
    anti_loop_t2t_confidence: Tensor | None,
    committed_tokens: CommittedTokens,
    frozen_positions: tuple[bool, ...],
    sample_greedily: bool = False,
    generator: object | None = None,
    known_native_batch: _NativeProposalHandoff | None = None,
    sampling_handoff: object | None = None,
) -> LLaDABlockStep:
    """Preserve every exactly viable native tape before a witness fallback.

    A safe simultaneous tape is always committed verbatim.  For an unsafe
    tape, viability_gated_viterbi waits for SGLang's repeated-canvas signal;
    native_fast_block_viterbi enters its max-plus fallback immediately.  Both
    policies are data-independent and run before any unsafe write is applied.
    """
    if force_witness:
        return _decode_precommit_viterbi(
            state,
            session=session,
            compiled=compiled,
            generated_logits=generated_logits,
            native=native,
            native_proposals=native_proposals,
            settings=settings,
            m2t_threshold=m2t_threshold,
            t2t_margin_threshold=t2t_margin_threshold,
            force_witness=True,
            anti_loop_force_finish=anti_loop_force_finish,
            anti_loop_t2t_confidence=anti_loop_t2t_confidence,
            committed_tokens=committed_tokens,
            frozen_positions=frozen_positions,
            sample_greedily=sample_greedily,
            generator=generator,
            sampling_handoff=sampling_handoff,
        )
    canvas = state.canvas
    tail = canvas.prompt_tail_len
    profile = session.profile
    # The public entry point has already rejected INSERT and DELETE.
    effective_positions = tuple(native.transfer_offsets)
    tape = native.action_tape
    if (
        known_native_batch is not None
        and known_native_batch.candidate_canvas is not None
    ):
        candidate_canvas = known_native_batch.candidate_canvas
    else:
        candidate_canvas = canvas.apply_known_nonstructural(
            tape, mask_id=profile.mask_token_id
        )
    committed = canonical_committed_tokens(
        committed_tokens,
        length=int(canvas.generated_tokens.numel()),
        vocab_size=profile.vocab_size,
    )
    preserves_committed = _generated_tokens_preserve_committed(
        candidate_canvas.generated_tokens, committed
    )
    certificate = None
    if (
        preserves_committed
        and known_native_batch is not None
        and (known_native_batch.viable is not None)
    ):
        certificate = (
            ViabilityCheckResult(audit={}) if known_native_batch.viable else None
        )
    elif preserves_committed:
        certificate_method = session._check_partial_compact_authoritative
        certificate = certificate_method(
            compiled,
            logits=generated_logits,
            current_tokens=candidate_canvas.generated_tokens,
            mask_positions=candidate_canvas.generated_slot_kinds
            == int(SlotKind.MASK_ACTIVE),
            settings=settings,
            mode="precommit_full_native_batch",
        )
    if certificate is None or (
        not effective_positions and (not state.accepted(compiled))
    ):
        cycle_activation = False
        state.viability_cycle_break_active = True
        step = _decode_precommit_viterbi(
            state,
            session=session,
            compiled=compiled,
            generated_logits=generated_logits,
            native=native,
            native_proposals=native_proposals,
            settings=settings,
            m2t_threshold=m2t_threshold,
            t2t_margin_threshold=t2t_margin_threshold,
            force_witness=False,
            anti_loop_force_finish=anti_loop_force_finish,
            anti_loop_t2t_confidence=anti_loop_t2t_confidence,
            committed_tokens=committed_tokens,
            frozen_positions=frozen_positions,
            sample_greedily=sample_greedily,
            generator=generator,
            sampling_handoff=sampling_handoff,
        )
        return replace(step, viability_gate_instability_activation=cycle_activation)
    audit = dict(certificate.audit)
    audit.update(
        {
            "compact_backend": "viability_gate_precommit_certificate",
            "decoding_algorithm": settings.algorithm.value,
            "viability_gate_mode": "precommit_full_native_batch",
            "viability_gate_full_batch_safe": True,
            "viability_gate_certificate_witness_committed": False,
        }
    )
    audit.update(
        _native_fast_semantic_loss_audit(
            settings.algorithm, viterbi_pass_count=0
        )
    )
    solution = ViabilityCheckResult(audit=audit)
    if effective_positions:
        state.canvas = candidate_canvas
        record_native_transfers(
            state.edit_history,
            input_key=native.input_key,
            positions=(tail + position for position in effective_positions),
            written_tokens=native.transfer_tokens
            if known_native_batch is not None
            else (
                int(tape[tail + position].item()) for position in effective_positions
            ),
        )
        state.viability_no_progress_rounds = 0
    elif not state.accepted(compiled):
        state.viability_no_progress_rounds += 1
    else:
        state.viability_no_progress_rounds = 0
    native_count = len(effective_positions)
    return LLaDABlockStep(
        state,
        bool(effective_positions),
        False,
        solution,
        viability_gate_round=True,
        viability_gate_full_batch_safe=True,
        viability_gate_native_actions=native_count,
        viability_gate_accepted_actions=native_count,
        viability_gate_vetoed_actions=0,
        viability_gate_empty_subset=not effective_positions,
    )


def _generated_tokens_preserve_committed(
    generated_tokens: Tensor,
    committed: tuple[int | None, ...],
    *,
    authoritative_host_tokens: tuple[int, ...] | None = None,
) -> bool:
    """Validate hard observations from one authoritative host snapshot."""

    if not any(token_id is not None for token_id in committed):
        return True
    host_tokens = (
        generated_tokens.detach().cpu().tolist()
        if authoritative_host_tokens is None
        else authoritative_host_tokens
    )
    if len(host_tokens) != len(committed):
        raise ValueError("authoritative generated-token snapshot has wrong length")
    return all(
        token_id is None or int(host_tokens[position]) == token_id
        for position, token_id in enumerate(committed)
    )


def _ordinary_transfer_positions(
    state: LLaDABlockDecodeState,
    solution: ParametricPosteriorResult,
    *,
    m2t_threshold: float,
    t2t_margin_threshold: float,
    force_witness: bool,
) -> tuple[int, ...]:
    """Return the exact M2T/T2T transfer set for an ordinary witness."""

    canvas = state.canvas
    current = canvas.generated_tokens.tolist()
    kinds = [SlotKind(value) for value in canvas.generated_slot_kinds.tolist()]
    proposals = solution.tokens.tolist()
    selected_confidence = solution.selected_confidence.tolist()
    current_confidence = solution.current_confidence.tolist()
    mask_positions = tuple(
        position for position, kind in enumerate(kinds) if kind is SlotKind.MASK_ACTIVE
    )
    origin = canvas.origin_mask[canvas.prompt_tail_len :].tolist()
    original_masks = sum(origin[position] for position in mask_positions)
    new_masks = len(mask_positions) - original_masks
    high_confidence = {
        position
        for position in mask_positions
        if selected_confidence[position] > m2t_threshold
    }
    minimum = (
        len(mask_positions)
        if mask_positions and original_masks == 0
        else min(len(mask_positions), 1 + new_masks)
    )
    if force_witness:
        selected_masks = set(mask_positions)
    elif len(high_confidence) >= minimum:
        selected_masks = high_confidence
    else:
        selected_masks = set(
            sorted(
                mask_positions,
                key=lambda position: (-selected_confidence[position], position),
            )[:minimum]
        )
    positions = set(selected_masks)
    for position, (kind, proposal) in enumerate(zip(kinds, proposals, strict=True)):
        if kind is not SlotKind.TOKEN_EDITABLE or proposal == current[position]:
            continue
        selected_log = math.log(max(selected_confidence[position], 1e-45))
        current_log = math.log(max(current_confidence[position], 1e-45))
        if selected_log - current_log >= t2t_margin_threshold:
            positions.add(position)
    return tuple(sorted(positions))


def _commit_selected_transfers(
    state: LLaDABlockDecodeState,
    solution: ParametricPosteriorResult | ViabilityGatedTransferResult,
    positions: tuple[int, ...],
    *,
    mask_id: int,
    delete_id: int,
    split_id: int,
) -> bool:
    """Write one previously selected exact transfer set to the canvas."""
    if not positions:
        return False
    canvas = state.canvas
    tail = canvas.prompt_tail_len
    tape = canvas.tokens.clone()
    selected = solution.tokens
    for position in positions:
        tape[tail + position] = selected[position]
    next_canvas, _ = canvas.apply(
        tape, mask_id=mask_id, delete_id=delete_id, split_id=split_id
    )
    state.canvas = next_canvas
    return True


def _repair_nonaccepting_complete_canvas(
    state: LLaDABlockDecodeState,
    compiled: CompiledParametricKimiBlock,
    solution: ParametricPosteriorResult,
    *,
    mask_id: int,
    delete_id: int,
    split_id: int,
) -> bool:
    """Use the exact witness only when round-cap M2T completion is insufficient."""

    canvas = state.canvas
    kinds = [SlotKind(value) for value in canvas.generated_slot_kinds.tolist()]
    if any(kind is SlotKind.MASK_ACTIVE for kind in kinds):
        raise RuntimeError("round-cap M2T completion left unresolved masks")
    if state.accepted(compiled):
        return False

    proposals = solution.tokens.tolist()
    current = canvas.generated_tokens.tolist()
    if len(proposals) != len(current):
        raise RuntimeError("accepting witness length differs from the canvas")
    tape = canvas.tokens.clone()
    tail = canvas.prompt_tail_len
    changed = False
    for position, (kind, proposal) in enumerate(zip(kinds, proposals, strict=True)):
        if kind is SlotKind.TOKEN_EDITABLE and proposal != current[position]:
            tape[tail + position] = proposal
            changed = True
    if not changed:
        raise RuntimeError("non-accepting canvas matches the selected witness")

    next_canvas, _ = canvas.apply(
        tape,
        mask_id=mask_id,
        delete_id=delete_id,
        split_id=split_id,
    )
    state.canvas = next_canvas
    if not state.accepted(compiled):
        raise RuntimeError("round-cap exact witness repair did not reach acceptance")
    return True


def _decode_precommit_viterbi(
    state: LLaDABlockDecodeState,
    *,
    session: ParametricKimiBlockSession,
    compiled: CompiledParametricKimiBlock,
    generated_logits: Tensor,
    native: NativeParallelEditDecision,
    native_proposals: NativeParallelProposals,
    settings: LLaDADecodingSettings,
    m2t_threshold: float,
    t2t_margin_threshold: float,
    force_witness: bool,
    anti_loop_force_finish: bool,
    anti_loop_t2t_confidence: Tensor | None,
    committed_tokens: CommittedTokens,
    frozen_positions: tuple[bool, ...],
    sample_greedily: bool = False,
    generator: object | None = None,
    sampling_handoff: object | None = None,
) -> LLaDABlockStep:
    """Select one exact witness before any unsafe native action is committed."""
    canvas = state.canvas
    tail = canvas.prompt_tail_len
    profile = session.profile
    action_plan = None
    semantic_prefix = None
    native_semantic_prefix = None
    semantic_commitments: tuple[ParametricSemanticGuideEvent, ...] = ()
    semantic_value_spans: tuple[ParametricSemanticValueSpan, ...] = ()
    semantic_prefix_tokens: tuple[int, ...] = ()
    if settings.algorithm.uses_native_semantic_loss:
        holes = (profile.mask_token_id, profile.delete_token_id, profile.split_token_id)

        def host_semantic_prefix() -> tuple[ParametricSemanticPrefix, tuple[int, ...]]:
            semantic_tape = tuple(
                int(token)
                for token in native.action_tape[tail:].detach().cpu().tolist()
            )
            prefix = compiled.semantic_prefix(
                semantic_tape, hole_token_ids=frozenset(holes)
            )
            return prefix, semantic_tape[: prefix.consumed_positions]

        if (
            (
                settings.algorithm
                is ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_LOCAL_CONFIDENCE_VITERBI
                or (
                    sampling_handoff is not None
                    and settings.algorithm
                    is ConstraintDecodingAlgorithm.NATIVE_FAST_SEMANTIC_LOSS_GLOBAL_MARGINAL_VITERBI
                )
            )
            and action_plan is None
            and native.action_tape.is_cuda
        ):
            from ...runtime.torch.symbolic.native_semantic_prefix import (
                NativeSemanticPrefixInput,
            )

            native_semantic_prefix = NativeSemanticPrefixInput(
                tape=native.action_tape[tail:],
                owner=compiled.compiled.kernel,
                hole_tokens=holes,
                argument_begin=KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ARGUMENT_BEGIN],
                include_scalar_values=settings.semantic_loss_include_scalar_values,
                host_producer=host_semantic_prefix,
            )
        else:
            semantic_prefix, prefix_tokens = host_semantic_prefix()
            semantic_commitments = semantic_prefix.events
            if settings.algorithm.uses_native_semantic_loss:
                semantic_prefix_tokens = prefix_tokens
            if settings.semantic_loss_include_scalar_values:
                semantic_value_spans = semantic_prefix.value_spans
    witness_solve_count = 0

    def solve(candidate_logits: Tensor) -> ParametricPosteriorResult:
        nonlocal witness_solve_count
        solution = _gate_viterbi_fallback(
            session,
            compiled,
            logits=candidate_logits,
            current_tokens=canvas.generated_tokens,
            committed_tokens=committed_tokens,
            algorithm=settings.algorithm,
            structural_actions=action_plan,
            semantic_commitments=semantic_commitments,
            semantic_value_spans=semantic_value_spans,
            semantic_prefix_tokens=semantic_prefix_tokens,
            native_semantic_prefix=native_semantic_prefix,
            sample_greedily=sample_greedily,
            generator=generator,
            sampling_handoff=sampling_handoff,
        )
        witness_solve_count += 1
        if isinstance(solution.audit, dict):
            prefix_evidence = (
                semantic_prefix
                if native_semantic_prefix is None
                else native_semantic_prefix.evidence
            )
            solution.audit.update(
                {
                    "compact_backend": "viability_gate_precommit_viterbi",
                    "viability_gate_mode": "precommit_viterbi",
                    "viability_gate_full_batch_safe": False,
                    "viability_gate_certificate_witness_committed": True,
                    "semantic_witness_solve_count": witness_solve_count,
                    "semantic_anti_loop_policy": "selected_witness_postsolve_v1"
                    if settings.algorithm.uses_native_semantic_loss
                    else "algorithm_specific",
                    **(
                        {"unsafe_viterbi_pass_count": witness_solve_count}
                        if settings.algorithm.uses_native_semantic_loss
                        else {}
                    ),
                    "viability_gate_structural_fallback_policy": "native_safe_tape_only_v1",
                    "native_semantic_commitment_policy": "none",
                    "native_semantic_loss_policy": "compiler_proven_prefix_subtree_cut_lexicographic_v1"
                    if prefix_evidence is not None
                    and settings.algorithm.uses_native_semantic_loss
                    else "none",
                    "native_semantic_loss_alignment": (
                        "dynamic_source_token_effect_branch_only_v2"
                        if not settings.semantic_loss_include_scalar_values
                        else "dynamic_source_token_effect_and_scalar_span_v1"
                    )
                    if prefix_evidence is not None
                    and settings.algorithm.uses_native_semantic_loss
                    else "none",
                    "native_semantic_loss_include_scalar_values": settings.semantic_loss_include_scalar_values
                    if settings.algorithm.uses_native_semantic_loss
                    else None,
                    "native_semantic_prefix_consumed_positions": prefix_evidence.consumed_positions
                    if prefix_evidence is not None
                    else 0,
                    "native_semantic_prefix_stopped_reason": prefix_evidence.stopped_reason
                    if prefix_evidence is not None
                    else "disabled",
                }
            )
        return solution

    solution = solve(generated_logits)
    transfer_positions = _ordinary_transfer_positions(
        state,
        solution,
        m2t_threshold=m2t_threshold,
        t2t_margin_threshold=t2t_margin_threshold,
        force_witness=force_witness,
    )
    changing = torch.zeros_like(canvas.generated_tokens, dtype=torch.bool)
    if transfer_positions:
        positions = torch.tensor(
            transfer_positions, dtype=torch.long, device=changing.device
        )
        changing[positions] = solution.tokens.index_select(
            0, positions
        ) != canvas.generated_tokens.index_select(0, positions)
    directive = native_anti_loop_directive(
        state.edit_history,
        input_key=native.input_key,
        prompt_tail_len=tail,
        changing=changing,
        t2t_confidence=native_proposals.t2t_probabilities
        if anti_loop_t2t_confidence is None
        else anti_loop_t2t_confidence,
        force_finish=anti_loop_force_finish,
    )
    if directive.position is not None:
        solution = solve(
            apply_native_anti_loop_exclusions(
                generated_logits, directive=directive, prompt_tail_len=tail
            )
        )
        transfer_positions = _ordinary_transfer_positions(
            state,
            solution,
            m2t_threshold=m2t_threshold,
            t2t_margin_threshold=t2t_margin_threshold,
            force_witness=force_witness,
        )
    native_count = len(native.transfer_offsets)
    native_structural_count = len(native.delete_offsets) + len(native.split_offsets)
    changed = _commit_selected_transfers(
        state,
        solution,
        transfer_positions,
        mask_id=profile.mask_token_id,
        delete_id=profile.delete_token_id,
        split_id=profile.split_token_id,
    )
    if changed:
        record_native_transfers(
            state.edit_history,
            input_key=native.input_key,
            positions=(tail + position for position in transfer_positions),
            written_tokens=(
                int(solution.tokens[position].item()) for position in transfer_positions
            ),
        )
        state.viability_no_progress_rounds = 0
    elif not state.accepted(compiled):
        state.viability_no_progress_rounds += 1
    else:
        state.viability_no_progress_rounds = 0
    if force_witness:
        changed = (
            _repair_nonaccepting_complete_canvas(
                state,
                compiled,
                solution,
                mask_id=profile.mask_token_id,
                delete_id=profile.delete_token_id,
                split_id=profile.split_token_id,
            )
            or changed
        )
    return LLaDABlockStep(
        state,
        changed,
        False,
        solution,
        viability_gate_round=True,
        viability_gate_full_batch_safe=False,
        viability_gate_native_actions=native_count,
        viability_gate_accepted_actions=0,
        viability_gate_vetoed_actions=native_count,
        viability_gate_m2t_vetoed_actions=len(native.m2t_offsets),
        viability_gate_t2t_vetoed_actions=len(native.t2t_offsets),
        viability_gate_structural_vetoed_actions=native_structural_count,
        viability_gate_empty_subset=not transfer_positions,
        viability_gate_rescue_actions=len(transfer_positions),
        viability_gate_precommit_viterbi=True,
    )


__all__ = [
    "LLaDABlockDecodeState",
    "LLaDABlockStep",
    "decode_block_step",
    "propose_native_block_decision",
]
