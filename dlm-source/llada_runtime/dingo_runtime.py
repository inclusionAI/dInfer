"""Weighted DELETE plugin on the maintained FP32 MAP/certificate runtime.

The epsilon edges alter the witness target. Local/global confidence shares the
same operator and transport. INSERT remains a native proposal, not a weighted edge.
"""

import functools
import os
import weakref
from contextvars import ContextVar
from dataclasses import replace

import torch
from dconstrain.runtime import DingoGraph, DingoGraphCache, DingoOperator, RetainedGraphCache

from llada_runtime.policy import confidence_label, enabled

HOST_CANVAS = ContextVar("dingo_host_canvas", default=None)
LEGACY = RetainedGraphCache(32, 8 << 30)
INSTALLED = False
COUNTERS = []


def register_counters(owner, context):
    COUNTERS.append([weakref.ref(owner), context.counters, [0, 0, 0]])


def collect():
    """Read after the response, together with the existing diagnostic receipt."""
    live = []
    total = [0, 0, 0]
    for owner, tensor, before in COUNTERS:
        current = tensor.cpu().tolist()
        total = [a + b - c for a, b, c in zip(total, current, before)]
        if owner() is not None:
            live.append([owner, tensor, current])
    COUNTERS[:] = live
    return dict(zip(("weighted_solves", "witnesses_with_delete", "selected_delete_positions"), total))


class DingoPair(DingoOperator):
    """LLaDA workspace/FP64 transport adapter over the shared FP32 operator."""

    def __init__(self, work, current, *, global_confidence):
        super().__init__(
            work.context.module.shortrow,
            work.context.lease,
            current,
            delete_token_id=work.reserved[1],
            global_confidence=global_confidence,
            pair_dtype=torch.float64,
            on_context=register_counters,
        )

    def stage_current(self, current, kinds=None, *, allowed_delete=None):
        super().stage_current(current, kinds, allowed_delete=allowed_delete)
        if enabled("progress_delete"):
            from llada_runtime.commit_runtime import native

            native().progress_delete(kinds, self.context.allowed)


class LegacyDingo(DingoGraph):
    """Keep the existing host-fallback constructor and allocation order."""

    def __init__(self, module, publication, logits, reserved, *, global_confidence, lease=None):
        super().__init__(
            module.shortrow,
            logits,
            reserved,
            global_confidence=global_confidence,
            lease=lease,
            budget=LEGACY.budget,
            acquire_lease=lambda source: module.pool.acquire_native(
                publication.bridge, source, reserved[0], "combined:prepared", 0, reserved
            ),
            on_context=register_counters,
        )


DINGO_GRAPHS = DingoGraphCache(on_context=register_counters)
RETAINED_LEGACY = DINGO_GRAPHS.cache
REUSE_COUNTERS = DINGO_GRAPHS.counters


def retained_legacy(lease, module, logits, reserved, *, global_confidence):
    return DINGO_GRAPHS.acquire(lease, module.shortrow, logits, reserved, global_confidence=global_confidence)


def solve_legacy(session, problem):
    from dconstrain._core.runtime.torch.results import ParametricPosteriorResult
    from dconstrain._core.runtime.torch.symbolic.planner_viterbi import PlannerMapResult

    from llada_runtime.instrumentation import MODULE

    observed = HOST_CANVAS.get()
    if observed is None:
        raise RuntimeError("weighted DELETE fallback lost canvas ownership")
    state, options = observed
    compiled = problem.compiled
    session._check_block(compiled)
    publication_key = (compiled.session_revision, compiled.length, compiled.final_block)
    publication = session._native_planner_blocks.get(publication_key)
    if publication is None:
        raise RuntimeError("weighted DELETE fallback has no live native planner publication")
    reserved = (session.mask_token_id, session.delete_token_id, session.split_token_id)
    global_confidence = enabled("posterior")
    key = (id(session), id(publication), global_confidence)
    entry = LEGACY.get(key)
    if entry is None:
        if (
            os.environ.get("DCONSTRAIN_DINGO_LEGACY_REUSE", "0") == "1"
            and problem.logits.dtype == torch.float32
        ):
            admission = {}
            if LEGACY.budget is not None:
                LEGACY.budget.trim(str(problem.logits.device))
                if MODULE.allocation_admission:
                    admission["before_allocate"] = functools.partial(
                        LEGACY.budget.admit, problem.logits.device, problem.logits.numel() * 12
                    )
                else:
                    LEGACY.budget.admit(problem.logits.device, problem.logits.numel() * 12)
            lease = MODULE.pool.acquire_native(
                publication.bridge, problem.logits, reserved[0], "combined:prepared", 0, reserved, **admission
            )
            entry = retained_legacy(
                lease, MODULE, problem.logits, reserved, global_confidence=global_confidence
            )
        else:
            entry = LegacyDingo(
                MODULE, publication, problem.logits, reserved, global_confidence=global_confidence
            )
        try:
            LEGACY.put(key, entry, entry.resources(), entry)
            session.__dict__.setdefault("_dingo_legacy_keys", {}).setdefault(publication_key, []).append(key)
        except BaseException:
            entry.close()
            if key in LEGACY:
                LEGACY._evict(key)
            RETAINED_LEGACY.trim()
            raise
    else:
        LEGACY.touch(key, entry)
    canvas = state.canvas
    entry.source.copy_(problem.logits)
    kinds = canvas.generated_slot_kinds
    allowed = (kinds == 1) | (kinds == 2)
    if enabled("progress_delete"):
        from llada_runtime.commit_runtime import native

        native().progress_delete(kinds, allowed)
    if options.get("force_witness", False) or options.get("suppress_structural", False):
        allowed.zero_()
    frozen = options.get("frozen_positions")
    if frozen is not None and any(frozen):
        allowed &= ~torch.tensor(frozen, dtype=torch.bool, device=allowed.device)
    entry.context.allowed.copy_(allowed)
    entry.context.current.copy_(problem.current_tokens)
    entry.graph.replay()
    status = int(entry.lease.status.item())
    if status != 1:
        from dconstrain import NoAcceptingPathError

        if status == -1:
            raise NoAcceptingPathError("weighted DELETE has no accepting path")
        raise ValueError("weighted DELETE rejected invalid scores: " + str(status))
    tokens = entry.tokens.clone()
    if (
        session._replay_actions(
            compiled, tuple(tokens.cpu().tolist()), structural_token_ids=frozenset({reserved[1]})
        )
        is None
    ):
        raise RuntimeError("weighted DELETE witness failed exact replay")
    posterior = entry.context.posterior
    return ParametricPosteriorResult(
        tokens,
        posterior.values.clone(),
        entry.context.other.clone(),
        posterior.log_partition.clone() if global_confidence else None,
        dict(
            weighted_delete=True,
            solver_backend="native_fp32_dingo",
            posterior_commit_confidence=confidence_label(),
            posterior_dtype="float32",
            tie_rule="lexicographic_token_prefix_then_source",
        ),
        chain=PlannerMapResult(tokens),
    )


def install():
    global INSTALLED
    if INSTALLED:
        return
    INSTALLED = True
    from dconstrain._core.models.llada import decoder, parametric_session, serving

    decode = serving.decode_block_step

    @functools.wraps(decode)
    def with_canvas(state, **kwargs):
        if not enabled("dingo"):
            return decode(state, **kwargs)
        token = HOST_CANVAS.set((state, dict(kwargs)))
        try:
            step = decode(state, **kwargs)
            n = HOST_CANVAS.get()[1].get("_selected_deletes", 0)
            return replace(step, structural_edit=True, constrained_delete_actions=n) if n else step
        finally:
            HOST_CANVAS.reset(token)

    decoder.decode_block_step = serving.decode_block_step = with_canvas
    select = decoder._ordinary_transfer_positions

    @functools.wraps(select)
    def select_structural(state, solution, **kwargs):
        if enabled("dingo") and solution.audit.get("weighted_delete"):
            profile = HOST_CANVAS.get()[1]["session"].profile
            positions = tuple(
                i for i, t in enumerate(solution.tokens.tolist()) if t == profile.delete_token_id
            )
            HOST_CANVAS.get()[1]["_selected_deletes"] = len(positions)
            if positions:
                return positions
        return select(state, solution, **kwargs)

    decoder._ordinary_transfer_positions = select_structural

    def solve_policy(self, problem):
        return solve_legacy(self, problem) if enabled("dingo") else NotImplemented

    # Register inside the existing audited solve entry, rather than bypassing
    # its timing, legacy-call counter or exception reporting wrappers.
    parametric_session.ParametricKimiBlockSession._solver_override = staticmethod(solve_policy)
    release = parametric_session.ParametricKimiBlockSession.release_native_planner_block

    @functools.wraps(release)
    def release_policy(self, publication):
        for key in self.__dict__.get("_dingo_legacy_keys", {}).pop(publication.key, ()):
            entry = LEGACY.get(key)
            if entry is not None:
                entry.close()
                LEGACY._evict(key)
        RETAINED_LEGACY.trim()
        return release(self, publication)

    parametric_session.ParametricKimiBlockSession.release_native_planner_block = release_policy
