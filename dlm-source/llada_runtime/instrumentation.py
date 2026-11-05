"""Persistent device timeline; collected only by a later, untimed request.

No per-canvas synchronization, event creation, trace export or result writes.
Model markers surround actual eager model.forward / captured graph replay,
after ModelRunner metadata preparation, rather than its asynchronous return.
"""

import functools
import os
import threading
import time

import torch

from llada_runtime.worker_contract import write

ACTIVE = None
PENDING = None
CURRENT_FORWARD = None
MODULE = None
INSTALLED = False


class ForwardProxy:
    """One shared proxy type; per-canvas state dies by reference counting.

    A local class owns cyclic type descriptors and closure cells. Creating it
    per canvas retained each old request until cyclic GC scanned the heap.
    """

    __slots__ = ("_measured_runner", "_measured_state", "_measured_mark")

    def __init__(self, runner, state, mark):
        self._measured_runner = runner
        self._measured_state = state
        self._measured_mark = mark

    def __getattr__(self, key):
        return getattr(self._measured_runner, key)

    def forward(self, forward_batch, *args, **kwargs):
        global CURRENT_FORWARD
        state = self._measured_state
        mark = self._measured_mark
        row = dict(
            index=len(state["forwards"]),
            canvas=state["canvas"],
            shape=list(forward_batch.input_ids.shape),
            call_begin=mark(state),
            call_begin_ns=time.perf_counter_ns(),
        )
        state["forwards"].append(row)
        CURRENT_FORWARD = row
        try:
            return self._measured_runner.forward(forward_batch, *args, **kwargs)
        finally:
            row["call_end"] = mark(state)
            row["call_end_ns"] = time.perf_counter_ns()
            CURRENT_FORWARD = None
            assert "model_end" in row, ("unobserved model backend", row)


def mark(state, force=False):
    if not force:
        return None
    cursor = state["_owner"].cursor
    assert cursor < len(state["_owner"].events), "Event pool exhausted"
    state["_owner"].events[cursor].record()
    state["_owner"].cursor += 1
    return cursor


def wrap(owner, name, label):
    original = getattr(owner, name)

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        if ACTIVE is not None and label in ["tp_resolve", "canvas_commit"]:
            key = str(ACTIVE["canvas"]) + "/" + label
            ACTIVE["control_counts"][key] = ACTIVE["control_counts"].get(key, 0) + 1
        return original(*args, **kwargs)

    setattr(owner, name, wrapped)


def _install_solver_metrics(PlannerMapWorkspace):
    original = PlannerMapWorkspace.run

    @functools.wraps(original)
    def solve(self, *args, **kwargs):
        if ACTIVE is None:
            return original(self, *args, **kwargs)
        value = original(self, *args, **kwargs)
        call = dict(method="run", horizon=kwargs["logits"].shape[0], backend=MODULE.backend(self.context))
        ACTIVE["calls"].append(call)
        return value

    PlannerMapWorkspace.run = solve
    original_certified = PlannerMapWorkspace.run_certified

    @functools.wraps(original_certified)
    def certified(self, *args, **kwargs):
        if ACTIVE is None:
            return original_certified(self, *args, **kwargs)
        control = original_certified(self, *args, **kwargs)
        if control is not None:
            weighted_delete = getattr(self.posterior_confidence, "weighted_delete", False)
            call = dict(
                method="run_certified",
                horizon=kwargs["logits"].shape[0],
                backend="certificate_current_dingo" if weighted_delete else "certificate_current_map",
            )
            ACTIVE["calls"].append(call)
        return control

    PlannerMapWorkspace.run_certified = certified


def _install_control_metrics(serving):
    def record_certificate_receipt(receipt):
        outcome = serving._DeviceProposalOutcome.from_wire(receipt)
        counts = ACTIVE.setdefault("certificate_counts", dict(rounds=0, passed=0, fallback=0))
        counts["rounds"] += 1
        counts["passed"] += int(outcome.viable and not outcome.weighted)
        counts["fallback"] += int(outcome.weighted)
        decision = dict(
            canvas=ACTIVE["canvas"],
            passed=bool(outcome.viable and not outcome.weighted),
            weighted=outcome.weighted,
            transfers=outcome.transfers,
        )
        ACTIVE.setdefault("certificate_decisions", []).append(decision)

    resolve_certificate = serving.LLaDABlock.resolve_exchange

    @functools.wraps(resolve_certificate)
    def resolve_policy(self, wire, current_tokens, origin_mask, **kwargs):
        step = self._pending
        value = resolve_certificate(self, wire, current_tokens, origin_mask, **kwargs)
        if ACTIVE is not None and type(step) is serving._DeviceFusedCertifiedMapStep:
            # Reuse the existing TP host receipt. No extra GPU status download.
            receipt = kwargs.get("receipt")
            if receipt is not None:
                record_certificate_receipt(receipt)
        return value

    serving.LLaDABlock.resolve_exchange = resolve_policy
    prebroadcast = serving.LLaDABlock.try_prebroadcast_terminal

    @functools.wraps(prebroadcast)
    def prebroadcast_policy(self, *args, **kwargs):
        step = self._pending
        value = prebroadcast(self, *args, **kwargs)
        if ACTIVE is not None and value[1] and type(step) is serving._DeviceFusedCertifiedMapStep:
            record_certificate_receipt(value[0][0])
        return value

    serving.LLaDABlock.try_prebroadcast_terminal = prebroadcast_policy
    for name, label in [("resolve_exchange", "tp_resolve"), ("commit", "canvas_commit")]:
        wrap(serving.LLaDABlock, name, label)


def reuse_counters():
    from dconstrain._core.models.llada import serving

    from llada_runtime import (
        continuation,
        dingo_runtime,
        fused_certificate,
        handoff_runtime,
        runtime_reuse,
        solver_pipeline,
    )

    cpu_counters = (
        dict(MODULE.shortrow.cpu_certificate_counters())
        if MODULE is not None
        else dict.fromkeys(
            [
                "runs",
                "passed",
                "rebinds",
                "readback_ns",
                "build_ns",
                "core_ns",
                "publish_ns",
                "host_ns",
                "topology_bytes",
                "round_d2h_bytes",
                "edges",
                "layers",
                "elided_layers",
            ],
            0,
        )
    )
    return dict(
        runtime_reuse.COUNTERS,
        score_hits=runtime_reuse.SCORE_POOL.hits,
        score_misses=runtime_reuse.SCORE_POOL.misses,
        **{"graph_" + k: v for k, v in solver_pipeline.COUNTERS.items()},
        **{"continuation_" + k: v for k, v in continuation.COUNTERS.items()},
        **{"certificate_" + k: v for k, v in fused_certificate.COUNTERS.items()},
        **{"handoff_" + k: v for k, v in serving.HANDOFF_COUNTERS.items()},
        **{"handoff_" + k: v for k, v in handoff_runtime.COUNTERS.items()},
        **{"legacy_reuse_" + k: v for k, v in dingo_runtime.REUSE_COUNTERS.items()},
        **{"cpu_cert_" + k: v for k, v in cpu_counters.items()},
    )


def compute(function, backend):
    row = CURRENT_FORWARD
    if ACTIVE is None or row is None or row.get("_depth", 0):
        return function()
    assert "model_begin" not in row, ("multiple model envelopes", row)
    row["model_begin"] = mark(ACTIVE)
    row["_depth"] = 1
    row["backend"] = backend
    try:
        begin = time.perf_counter_ns()
        result = function()
        row["enqueue_ns"] = time.perf_counter_ns() - begin
        return result
    finally:
        row["model_end"] = mark(ACTIVE, force=row["canvas"] < 0)
        row["_depth"] = 0


def _install_model_metrics():
    replay = torch.cuda.CUDAGraph.replay

    @functools.wraps(replay)
    def replay_model(graph, *args, **kwargs):
        return compute(lambda: replay(graph, *args, **kwargs), "cuda_graph")

    torch.cuda.CUDAGraph.replay = replay_model


def _measured_algorithm(old, out):
    class Measured(old):
        def __init__(self, config):
            super().__init__(config)
            torch.set_num_threads(1)
            self.pending = None
            self.cursor = 0
            self.events = [torch.cuda.Event(enable_timing=True) for _ in range(4096)]
            for event in self.events:
                event.record()
            torch.cuda.synchronize()

        def collect(self):
            global PENDING
            state = self.pending
            if state is None:
                return
            # The client has received the previous response before submitting
            # this explicit collector request. Nothing here is in its gaps.
            torch.cuda.synchronize()
            anchor = self.events[state["anchor"]]
            for row in state["forwards"]:
                for name in ["call_begin", "model_begin", "model_end", "call_end"]:
                    if row[name] is not None:
                        row[name + "_ms"] = anchor.elapsed_time(self.events[row[name]])
            state["last_end_ms"] = anchor.elapsed_time(self.events[state["last_end"]])
            from llada_runtime import fused_certificate

            state["initial_proposal_counts"] = fused_certificate.collect_policy_counters()
            state["boolean_diagnostics"] = fused_certificate.collect_boolean_diagnostics()
            if "dingo" in state["pipeline_features"]:
                from llada_runtime import dingo_runtime

                state["dingo_counts"] = dingo_runtime.collect()
            if os.environ.get("DCONSTRAIN_LLADA_CERTIFIED_INDEL") == "1":
                from llada_runtime import structural_runtime

                state["structural_edits"] = structural_runtime.collect()
            state["certificate_cache"] = fused_certificate.info()
            state["cuda_memory"] = dict(
                allocated=torch.cuda.memory_allocated(),
                reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                scope="TP rank0 absolute PyTorch bytes, including resident model and cached workspaces",
            )
            state["workspace_pool"] = dict(MODULE.pool.info())
            if os.environ.get("DCONSTRAIN_COMPILER") == "stack":
                from integration.publication import take_canvas_records

                state["stack_canvases"] = take_canvas_records()
                from integration.lifetime_metrics import take as take_lifetime

                state["stack_lifecycle"] = take_lifetime()
                from integration.native_retirement import RECLAIMER

                state["stack_retirement"] = RECLAIMER.stats(take_events=True)
                if state["stack_retirement"]["failures"]:
                    raise RuntimeError("native retirement failed")
            from llada_runtime import runtime_reuse, solver_pipeline

            state["score_pool"] = runtime_reuse.SCORE_POOL.info()
            state["pipeline_graphs"] = solver_pipeline.info()
            current = reuse_counters()
            state["reuse_delta"] = {k: v - state["_reuse_start"][k] for k, v in current.items()}
            state["handoff_cpu"] = [r for r in state["handoff_cpu"] if "end_ns" in r]
            write(
                out / "requests" / (state["rid"] + ".json"),
                {k: v for k, v in state.items() if not k.startswith("_")},
            )
            self.pending = None
            self.cursor = 0
            PENDING = None

        def _record_initial_canvas(self, prompt_tail_lens):
            if ACTIVE is None:
                return
            tails = [int(value) for value in prompt_tail_lens]
            ACTIVE.setdefault("canvas_geometry", []).append(
                dict(
                    canvas=ACTIVE["canvas"],
                    prompt_tail_lens=tails,
                    initial_generated_positions=sum(self.block_size - tail for tail in tails),
                )
            )

        def run(self, runner, batch):
            global ACTIVE, CURRENT_FORWARD, PENDING
            if runner.tp_group.rank_in_group != 0:
                return super().run(runner, batch)
            orch = getattr(batch.sampling_info, "penalizer_orchestrator", None)
            owners = tuple(orch.reqs()) if orch is not None and orch.batch is not None else ()
            rid = str(owners[0].rid) if owners else "unidentified"
            if rid.startswith("collect-"):
                self.collect()
                if (
                    rid.startswith("collect-retirement-final-")
                    and os.environ.get("DCONSTRAIN_COMPILER") == "stack"
                ):
                    import gc

                    from integration.native_retirement import RECLAIMER

                    began = time.perf_counter()
                    gc.collect()
                    info = RECLAIMER.drain()
                    write(
                        out / "RETIREMENT_FINAL.json",
                        dict(info, final_drain_seconds=time.perf_counter() - began),
                    )
                return super().run(runner, batch)
            if self.pending is None:
                torch.cuda.reset_peak_memory_stats()
                from llada_runtime.policy import current_features

                state = dict(
                    rid=rid,
                    wall_only=True,
                    trace=False,
                    audit=False,
                    calls=[],
                    forwards=[],
                    spans=[],
                    blocks=0,
                    canvas=-1,
                    _owner=self,
                    pipeline_variant=getattr(self, "_pipeline_variant", None),
                    pipeline_features=sorted(current_features()),
                    control_counts={},
                    cpu_spans=[],
                    handoff_cpu=[],
                    owner_tid=threading.get_native_id(),
                    _reuse_start=reuse_counters(),
                )
                state["cpu_audit"] = False
                if os.environ.get("DCONSTRAIN_ENGINEERING_METRICS") == "1":
                    from llada_runtime.engineering_metrics import take_compile_records

                    state["compile_records"] = take_compile_records()
                state["anchor"] = mark(state, force=True)
                self.pending = state
                PENDING = state
            state = self.pending
            assert state["rid"] == rid, ("previous request must be explicitly collected", state["rid"], rid)
            state["canvas"] = state["blocks"] - 1
            if not getattr(runner.model, "_gap_instrumented", False):
                original_forward = runner.model.forward

                @functools.wraps(original_forward)
                def eager(*args, **kwargs):
                    return compute(lambda: original_forward(*args, **kwargs), "eager")

                runner.model.forward = eager
                runner.model._gap_instrumented = True
            if not getattr(runner.tp_group, "_gap_instrumented", False):
                broadcast = runner.tp_group.broadcast

                @functools.wraps(broadcast)
                def bcast(*args, **kwargs):
                    if ACTIVE is not None and CURRENT_FORWARD is None:
                        key = str(ACTIVE["canvas"]) + "/tp_broadcast"
                        ACTIVE["control_counts"][key] = ACTIVE["control_counts"].get(key, 0) + 1
                    return broadcast(*args, **kwargs)

                runner.tp_group.broadcast = bcast
                runner.tp_group._gap_instrumented = True
            ACTIVE = state
            try:
                return super().run(ForwardProxy(runner, state, mark), batch)
            finally:
                state["last_end"] = mark(state, force=True)
                state["blocks"] += 1
                ACTIVE = None

    return Measured


def install(out):
    """Install request accounting once, after the shared runtime is registered."""
    global MODULE, INSTALLED
    if INSTALLED:
        return
    from llada_runtime.sglang_option import install as install_sglang_option

    install_sglang_option()
    from dconstrain._core.models.llada import serving
    from dconstrain._core.runtime.torch.symbolic.planner_viterbi import PlannerMapWorkspace
    from sglang.srt.dllm.algorithm import algo_name_to_cls

    from llada_runtime.continuation import install as continuation_install
    from llada_runtime.fallback_metrics import install as fallback_metrics_install
    from llada_runtime.fast_runtime import install as fast_install

    MODULE = fast_install()
    _install_solver_metrics(PlannerMapWorkspace)
    _install_control_metrics(serving)
    continuation_install()
    _install_model_metrics()
    algo_name_to_cls["FaDecodeResearchV1"] = _measured_algorithm(algo_name_to_cls["FaDecodeResearchV1"], out)
    fallback_metrics_install()
    INSTALLED = True
