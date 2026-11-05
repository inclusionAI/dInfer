"""Native shortrow FP32 integration for LLaDA2.2 ordinary MAP.

Default tie rule: stable original edge ordinal, matching the fast 8B path.
The original score preparation, model confidence and controller remain intact.
"""

import functools
import os
import types
from pathlib import Path

import torch

from integration.native_loader import load_extension


class ShortrowContext:
    def __init__(self, module, bridge, scores, normalizers, invalid, tokens, status, reserved):
        self.module = module
        self.bridge = bridge
        self.scores = scores
        self.normalizers = normalizers
        self.invalid = invalid
        self.tokens = tokens
        self.status = status
        self.reserved = reserved
        self.stream = torch.cuda.current_stream(scores.device)
        self.device = scores.device
        self.closed = False
        from llada_runtime.policy import enabled

        mode = "combined" if enabled("combined") else module.mode
        self.prepared_mode = enabled("graph") and normalizers is not None and scores.dtype == torch.float32
        if self.prepared_mode:
            mode += ":prepared"
        self.pipeline_plan = None
        from dconstrain.graph_cache import shared_graph_budget

        budget = shared_graph_budget()
        admission = {}
        if budget is not None:
            if module.allocation_admission:
                budget.trim(str(scores.device))
                admission["before_allocate"] = functools.partial(budget.admit, scores.device, scores.nbytes)
            else:
                budget.admit(scores.device, scores.nbytes)
        self.lease = module.pool.acquire_native(bridge, scores, reserved[0], mode, 0, reserved, **admission)
        if budget is not None:
            budget.changed()
        self.reference = None

    def close(self):
        if self.closed:
            return
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            self.lease.release()
        self.closed = True
        self.reference = None
        self.pipeline_plan = None
        # Retired owners can now be evicted without invalidating a live BLOCK.
        from llada_runtime import fused_certificate, solver_pipeline, structural_runtime

        fused_certificate.CACHE.trim()
        solver_pipeline.CACHE.trim()
        structural_runtime.DELETE_CACHE.trim()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class FastModule:
    def __init__(self, original):
        self.original = original
        shortrow_path = Path(os.environ["DCONSTRAIN_SHORTROW_EXTENSION"])
        self.shortrow = load_extension(shortrow_path.name.split(".")[0], shortrow_path)
        self.allocation_admission = (
            getattr(self.shortrow, "POOL_ALLOCATION_ADMISSION", False)
            and os.environ.get("DCONSTRAIN_WORKSPACE_MISS_ADMISSION", "1") != "0"
        )
        self.handoff = load_extension(
            "dconstrain_llada_handoff", Path(os.environ["DCONSTRAIN_HANDOFF_EXTENSION"])
        )
        self.legacy32 = load_extension(
            "dconstrain_planner_fp32", Path(os.environ["DCONSTRAIN_LLADA_LEGACY_FP32_EXTENSION"])
        )
        self.pool = self.shortrow.WorkspacePool(300, 16 << 30)
        self.mode = "trial:w32:g8:frozen"
        from dconstrain.graph_cache import shared_graph_budget

        budget = shared_graph_budget()
        if budget is not None:
            budget.register_pool(self)
        self.reserved = (156895, 156930, 156931)
        self.reference_only = False

    def __getattr__(self, key):
        return getattr(self.original, key)

    def backend(self, context):
        if isinstance(context, ShortrowContext):
            return "shortrow"
        return "persistent32" if self.legacy32.is_context(context) else "fp64"

    def make_planner_viterbi_context(self, bridge, scores, normalizers, invalid, tokens, status):
        if self.reference_only or scores.dtype != torch.float32:
            return self.original.make_planner_viterbi_context(
                bridge, scores, normalizers, invalid, tokens, status
            )
        return ShortrowContext(self, bridge, scores, normalizers, invalid, tokens, status, self.reserved)

    def run_planner_viterbi_into(self, context):
        if not isinstance(context, ShortrowContext):
            module = self.legacy32 if self.legacy32.is_context(context) else self.original
            return module.run_planner_viterbi_into(context)
        selected = context.pipeline_plan.consume() if context.pipeline_plan is not None else None
        if selected is None:
            selected = context.lease.run(context.scores)
        self.handoff.publish(
            selected,
            context.lease.status,
            context.invalid,
            context.normalizers,
            context.tokens,
            context.status,
        )

    def run_prepared_planner_viterbi_into(self, context, control):
        if isinstance(context, ShortrowContext):
            # Existing guarded path can skip an entire round on device. Keep
            # its original native FP32 implementation rather than CPU-read a
            # guard or run a useless unguarded graph on stale scores.
            if context.reference is None:
                context.reference = self.legacy32.make_planner_viterbi_context(
                    context.bridge,
                    context.scores,
                    context.normalizers,
                    context.invalid,
                    context.tokens,
                    context.status,
                )
                if context.reference is None:
                    raise RuntimeError("Guarded fallback cannot bind the admitted graph")
            return self.legacy32.run_prepared_planner_viterbi_into(context.reference, control)
        module = self.legacy32 if self.legacy32.is_context(context) else self.original
        return module.run_prepared_planner_viterbi_into(context, control)

    def info(self, context):
        if isinstance(context, ShortrowContext):
            info = dict(context.lease.info())
            info.update(
                dtype="float32",
                horizon=context.scores.shape[0],
                class_dtype="float32",
                group_dtype="float32",
                dp_dtype="float32",
                tie_rule="original edge ordinal; deterministic source/token backpointers",
                guarded_fallback=context.reference is not None,
            )
            return info
        if self.legacy32.is_context(context):
            return dict(self.legacy32.context_info(context))
        return dict(dtype="float64", tie_rule="original lexicographic prefix rank")


def install():
    from dconstrain._core.runtime.torch.symbolic import planner_viterbi as planner

    original = planner.cooperative_beta._native_module()
    if isinstance(original, FastModule):
        return original
    module = FastModule(original)
    planner.cooperative_beta = types.SimpleNamespace(_native_module=lambda: module)
    prepare = planner.PlannerMapWorkspace.prepare.__func__

    @classmethod
    @functools.wraps(prepare)
    def fast_prepare(cls, *args, **kwargs):
        backing = kwargs.get("backing")
        if backing is not None and backing.module is original:
            backing.module = module
        reserved = kwargs.get("reserved")
        if reserved is not None:
            module.reserved = tuple(reserved)
        requirements = kwargs.get("requirements")
        from dconstrain._core.runtime.torch.symbolic.solver_plan import Selection

        module.reference_only = (
            requirements is not None and requirements.selection is not Selection.STABLE_MAP
        )
        try:
            return prepare(cls, *args, **kwargs)
        finally:
            module.reference_only = False

    planner.PlannerMapWorkspace.prepare = fast_prepare
    release = planner.PlannerMapWorkspace.release

    @functools.wraps(release)
    def fast_release(self):
        context = self.context
        if isinstance(context, ShortrowContext):
            context.close()
        return release(self)

    planner.PlannerMapWorkspace.release = fast_release
    return module
