"""Reversible optimizations, selected per request for paired experiments.

All control decisions use the original request/BLOCK ownership validators.
No benchmark request IDs enter the numerical kernel or decode policy.
"""

import functools
import os
from pathlib import Path

import torch

from llada_runtime.policy import POLICIES, batch_policy, enabled, use_policy


def prebind(runtime):
    """CPU admission after model enqueue, before proposal's first host wait.

    All GPU topology work remains on its original owning stream. We claim CPU
    overlap only; no assertion of simultaneous model/solver GPU execution.
    """
    from dconstrain._core.models.llada import serving
    from dconstrain._core.runtime.torch.symbolic.planner_viterbi import PlannerMapWorkspace
    from dconstrain._core.runtime.torch.symbolic.solver_plan import Selection

    block = runtime._data
    if (
        not runtime._leader
        or block is None
        or block.device_planner_map_workspace is not None
        or block.device_planner_map_unavailable
        or block.device_planner_score_backing is None
        or block.device_edit_history is None
        or block.device_edit_history.disabled
        or block.solver_requirements.selection is not Selection.STABLE_MAP
    ):
        return
    state, compiled, session = runtime._ensure_constraint_block_on_leader(block)
    publication = session._native_planner_blocks.get(
        (compiled.session_revision, compiled.length, compiled.final_block)
    )
    if publication is None:
        return
    history = block.device_edit_history
    owner = (session, compiled, history, publication, compiled.session_revision)
    backing = serving._adopt_block_score_backing(block, owner)
    # prepare validates dtype/geometry, and never reads these placeholder values.
    # Actual round logits still pass unchanged through _prepare_round validation.
    workspace = PlannerMapWorkspace.prepare(
        owner=owner,
        bridge=publication.bridge,
        logits=backing.buffers[0],
        tokens=history.witness_tokens,
        status=history.witness_status,
        reserved=(session.mask_token_id, session.delete_token_id, session.split_token_id),
        requirements=block.solver_requirements,
        backing=backing,
    )
    block.device_planner_map_workspace = workspace
    block.device_planner_map_unavailable = workspace is None


class AfterForwardProxy:
    """Keep BLOCK ownership in the instance, without a per-canvas type cycle."""

    __slots__ = ("_runner", "_blocks", "first")

    def __init__(self, runner, blocks):
        self._runner = runner
        self._blocks = blocks
        self.first = True

    def __getattr__(self, name):
        return getattr(self._runner, name)

    def forward(self, *args, **kwargs):
        result = self._runner.forward(*args, **kwargs)
        if self.first:
            self.first = False
            for block in self._blocks:
                if block is not None:
                    if enabled("terminalpacket") and block.runtime._leader:
                        from llada_runtime.handoff_runtime import terminal_tail

                        terminal_tail(
                            block.runtime._deferred_device_preparation[1].device
                            if block.runtime._deferred_device_preparation is not None
                            else block.runtime._data.state.canvas.tokens.device
                        )
                    if enabled("deferprepare"):
                        block.runtime.finish_deferred_device_preparation()
                    prebind(block.runtime)
        return result


def wrap_after_forward(runner, blocks):
    if not enabled("bind"):
        return runner
    return AfterForwardProxy(runner, blocks)


INSTALLED = False


def install():
    global INSTALLED
    if INSTALLED:
        return
    INSTALLED = True
    from sglang.srt.dllm.algorithm import algo_name_to_cls

    from integration.native_loader import load_extension
    from llada_runtime.fast_runtime import FastModule

    module = load_extension("dconstrain_tiled_prepare", Path(os.environ["DCONSTRAIN_PREPARE_EXTENSION"]))
    original_prepare = FastModule.__getattr__

    def lookup(self, name):
        if name != "prepare_planner_map_scores":
            return original_prepare(self, name)

        def prepare(logits, scores, confidence, invalid, *args):
            if enabled("tile") and logits.dtype in (torch.float32, torch.float16, torch.bfloat16):
                return module.prepare(logits, scores, confidence, invalid, *args)
            return self.original.prepare_planner_map_scores(logits, scores, confidence, invalid, *args)

        return prepare

    FastModule.__getattr__ = lookup
    from llada_runtime.runtime_reuse import install as reuse_install

    reuse_install()
    from llada_runtime.confidence_runtime import install as confidence_install

    confidence_install()
    from llada_runtime.dingo_runtime import install as dingo_install

    dingo_install()
    refresh_installed = os.environ.get("DCONSTRAIN_COMMIT_POLICY", "original") != "original"
    if refresh_installed:
        from llada_runtime.commit_runtime import install as commit_install

        commit_install()
    cls = algo_name_to_cls["FaDecodeResearchV1"]
    original = cls.run

    @functools.wraps(original)
    def run(self, runner, batch):
        orch = getattr(batch.sampling_info, "penalizer_orchestrator", None)
        owners = tuple(orch.reqs()) if orch is not None and orch.batch is not None else ()
        # SamplingBatchInfo intentionally discards custom_params when the
        # custom-logit processor is disabled. Read the canonical host request;
        # it is scheduler-owned on every TP rank and requires no device read.
        params = [getattr(req.sampling_params, "custom_params", None) for req in owners]
        variant = batch_policy(params)
        features = POLICIES[variant]
        if "projection_refresh" in features and not refresh_installed:
            raise ValueError("refresh requires --commit-policy refresh or compare at server startup")
        if "dingo" in features and not self.settings.decoding.structural.allow_delete:
            raise ValueError("Weighted DINGO requires the certified InDel configuration with DELETE enabled")
        self._pipeline_variant = variant
        with use_policy(variant):
            return original(self, runner, batch)

    cls.run = run
