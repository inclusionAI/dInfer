"""One vLLM worker's request-owned native planner and Gemma sampler hooks.

The shared compiler and sequential CUDA Viterbi own grammar computation.
This module owns only the vLLM lifecycle, Gemma stopping, and token transport.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from dconstrain._core.tools.canonical import _canonical_json

from .sampler_hook import instrument
from .tokenizer import gemma_bpe_token_to_bytes, gemma_end_of_turn_token_id


@dataclass
class EventSpan:
    kind: str
    start: object
    end: object


class Block:
    """Gemma timing and EOS transport around the core's current canvas."""

    def __init__(self, session):
        self.session = session
        self.request = session.request
        self.request.prepare_block(session.settings["canvas_length"], session.is_last_block)
        self.armed = False
        self.graph_replays = 0
        self.spans = []
        self.overlap = None

    def begin(self, kind):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        return EventSpan(kind, start, end)

    def end(self, span):
        span.end.record()
        self.spans.append(span)

    def arm(self, end_event):
        if self.armed:
            return
        if end_event is None:
            end_event = torch.cuda.Event()
            end_event.record()
        pending = not end_event.query()
        start_ns = time.perf_counter_ns()
        self.request.arm()
        self.armed = True
        self.overlap = {"mode": "after_model_forward_enqueue", "gpu_pending_at_arm": pending,
                        "arm_host_ns": time.perf_counter_ns() - start_ns}

    def solve(self, scores):
        return self.request.solve(scores, self.session.settings["reserved_token_ids"])

    def normalize(self, tokens):
        ids = tokens.detach().cpu().tolist() if torch.is_tensor(tokens) else list(tokens)
        stopped = False
        eos_ids = self.session.eos_ids
        eos = self.session.eos
        for index, token in enumerate(ids):
            if stopped:
                if token not in eos_ids:
                    return None
                ids[index] = eos
            elif token in eos_ids:
                stopped = True
        return ids

    def accepts(self, tokens):
        ids = self.normalize(tokens)
        return ids is not None and self.request.accepts(ids)

    def commit(self, tokens):
        ids = self.normalize(tokens)
        if ids is None:
            raise RuntimeError("Committed canvas has invalid EOS padding")
        return self.request.commit(ids)

    def collect(self):
        totals = {}
        for span in self.spans:
            entry = totals.setdefault(span.kind, {"count": 0, "gpu_ms": 0.0})
            entry["count"] += 1
            entry["gpu_ms"] += span.start.elapsed_time(span.end)
        diagnostics = self.request.diagnostics()
        if "solve_gpu_count" in diagnostics:
            totals["solve"] = {"count": diagnostics.pop("solve_gpu_count"),
                               "gpu_ms": diagnostics.pop("solve_gpu_ms")}
        return dict(diagnostics, block_index=self.session.block_index,
                    actual_cuda_graph_replays=self.graph_replays, overlap=self.overlap,
                    gpu_timing=totals)


class Session:
    """Single-flight state isolated inside one vLLM worker; no module globals."""
    def __init__(self, worker, settings):
        self.worker = worker
        self.settings = dict(settings)
        self.runtime = self.compiled = self.request = None
        self.schema_identity = self.preparation = None
        self.block = self.policy = self.stop = None
        self.pending = False
        self.block_index = 0
        self.slot = None
        self.audits = []
        self.graph_replays_total = 0
        from transformers import AutoTokenizer
        from dconstrain._api.compiler import build_vocabulary
        tok = AutoTokenizer.from_pretrained(settings["model_path"], local_files_only=True)
        special = set(tok.all_special_ids)
        self.base_pieces = {i: gemma_bpe_token_to_bytes(tok.convert_ids_to_tokens(i))
                            for i in range(len(tok)) if i not in special}
        self.tokenizer = tok
        self.eos = gemma_end_of_turn_token_id(tok)
        self.eos_ids = tuple(dict.fromkeys((*settings["stop_token_ids"], self.eos)))
        self._vocabularies = {"json": build_vocabulary(self.base_pieces)}
        self.install_hooks()

    @property
    def is_last_block(self):
        return self.block_index + 1 >= self.settings["max_tokens"] // self.settings["canvas_length"]

    def prepare(self, row):
        from dconstrain._api.compiler import compile_schema
        from dconstrain._api.compiler import build_vocabulary
        if self.block is not None:
            raise RuntimeError("Collect the previous request before preparing a schema")
        form = row.get("output_format", "json")
        language = "json_calls" if form == "json" and row.get("dataset") in {"bfcl", "cfb"} else form
        # Preserve schema property order in the identity, including schema-order
        # mode. Cache only the current schema, not an unbounded dataset cache.
        identity = _canonical_json({
            "schema": row["schema"], "output_format": language,
            "property_order": self.settings["property_order"], "depth": self.settings["depth"],
        })
        if self.runtime is not None and identity == self.schema_identity:
            self.case_id = row["case_id"]
            return {"reused": True, "cold_seconds": 0.0, "runtime_setup_seconds": 0.0,
                    "raw_snapshot_bytes": self.preparation["raw_snapshot_bytes"],
                    "compiler": {"reused": True}}
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None
        if form not in self._vocabularies:
            if form != "tool_call":
                raise ValueError(f"Unsupported output format: {form}")
            pieces = dict(self.base_pieces)
            for marker in ("<|tool_call>", "<tool_call|>", '<|"|>'):
                ids = self.tokenizer.encode(marker, add_special_tokens=False)
                if len(ids) != 1:
                    raise ValueError(f"Tokenizer does not encode {marker!r} as one control token")
                pieces[ids[0]] = marker.encode()
            self._vocabularies[form] = build_vocabulary(pieces)
        start = time.perf_counter()
        self.compiled = compile_schema(
            row["schema"], self._vocabularies[form], self.settings,
            eos_token_id=self.eos, eos_token_ids=self.eos_ids, pad_token_ids=self.eos_ids,
            output_format=language,
        )
        stats = dict(self.compiled.stats)
        cold = time.perf_counter() - start
        start = time.perf_counter()
        self.runtime = self.compiled.new_runtime(
            horizon_capacity=self.settings["canvas_length"],
            environment_capacity=self.settings["environment_capacity"], device="cuda",
            timing=self.settings["timing"],
        )
        self.case_id = row["case_id"]
        self.schema_identity = identity
        self.preparation = {"reused": False, "cold_seconds": cold,
                            "runtime_setup_seconds": time.perf_counter() - start,
                            "raw_snapshot_bytes": stats["raw_snapshot_bytes"], "compiler": stats}
        return dict(self.preparation)

    def make_block(self):
        self.block = Block(self)
        from dconstrain._api.policies.registry import canvas_policy
        self.policy = canvas_policy(self.settings["policy"], self.block.solve, self.block.accepts)
        self.stop = None

    def filter(self, tokens, candidates, probabilities, entropy, slots, encoder, log_scores):
        if self.policy is None or self.stop is not None or bool(encoder[self.slot].item()):
            return tokens, candidates
        if tokens.shape[0] != 1:
            raise RuntimeError("This adapter requires max_num_seqs=1")
        extra = {"log_scores": log_scores[0]} if self.settings["policy"] == "map" else {}
        selected, retained = self.policy.select(tokens[0], candidates[0], probabilities[0], entropy[0], **extra)
        return selected.unsqueeze(0), retained.unsqueeze(0)

    def finalize(self, argmax, slots, newly_converged, probabilities, entropy, stable,
                 step_after, max_steps, confidence_threshold, log_scores):
        if self.policy is None or not bool(newly_converged[0].item()):
            return
        original = argmax[self.slot].clone()
        extra = {"log_scores": log_scores[0]} if self.settings["policy"] == "map" else {}
        completion = self.policy.finish(original, probabilities[0], **extra)
        argmax[self.slot].copy_(completion)
        self.stop = {"denoising_steps": len(self.policy.rounds),
                     "native_mean_entropy": float(entropy[0].mean().item()),
                     "native_stable": bool(stable[0].item()),
                     "forced_by_step_limit": bool((step_after[0] >= max_steps).item()),
                     "confidence_threshold": float(confidence_threshold),
                     "completed_token_ids": completion.tolist()}

    def finish_block(self):
        if self.policy is None:
            return None
        if self.stop is None:
            raise RuntimeError("Canvas ended before native convergence")
        complete = self.block.commit(self.stop["completed_token_ids"])
        audit = self.block.collect()
        audit.update(policy=self.settings["policy"], rounds=self.policy.rounds,
                     terminal=self.policy.terminal, stopping=self.stop)
        self.audits.append(audit)
        self.block = self.policy = self.stop = None
        return complete

    def install_hooks(self):
        from vllm.model_executor.models import diffusion_gemma as native
        patched, self.hook_info = instrument(native._compiled_sample_step, self.filter, self.finalize)
        def step(*args, **kwargs):
            committing = self.stop is not None
            result = patched(*args, **kwargs)
            if committing:
                self.pending = True
            return result
        native._compiled_sample_step = step
        state = self.worker.model_runner.model_state
        original_add, original_prepare = state.add_request, state.prepare_inputs
        def add(req_index, new_req):
            if self.runtime is None:
                raise RuntimeError("Prepare a schema before generation")
            if self.block is not None:
                raise RuntimeError("Previous request was not collected")
            original_add(req_index, new_req)
            self.slot = int(req_index)
            self.block_index = 0
            self.pending = False
            self.audits = []
            self.request = self.runtime.new_request()
            self.make_block()
        def prepare(*args, **kwargs):
            if self.pending and self.policy is not None:
                end = self.finish_block()
                self.pending = False
                if not end:
                    self.block_index += 1
                    if self.block_index >= self.settings["max_tokens"] // self.settings["canvas_length"]:
                        raise RuntimeError("Generation exceeded the configured canvas budget")
                    self.make_block()
            return original_prepare(*args, **kwargs)
        state.add_request, state.prepare_inputs = add, prepare
        model = self.worker.model_runner.model
        original_forward = model.forward
        def measured(call, *args, **kwargs):
            block = self.block
            span = block.begin("model_forward") if block and self.settings["timing"] else None
            result = call(*args, **kwargs)
            if block is not None:
                if span is not None:
                    block.end(span)
                block.arm(span.end if span else None)
            return result
        def forward(*args, **kwargs):
            return measured(original_forward, *args, **kwargs)
        model.forward = forward
        manager = getattr(self.worker.model_runner, "cudagraph_manager", None)
        if manager is None or not manager.graphs:
            raise RuntimeError("Gemma requires captured CUDA Graphs; eager fallback is disabled")
        session = self
        class ReplayCounter:
            def __init__(self, graph):
                self.graph = graph
            def replay(self):
                result = self.graph.replay()
                if session.block is not None:
                    session.block.graph_replays += 1
                return result
            def __getattr__(self, name):
                return getattr(self.graph, name)
        for descriptor, graph in list(manager.graphs.items()):
            manager.graphs[descriptor] = ReplayCounter(graph)
        original_replay = manager.run_fullgraph
        def replay(*args, **kwargs):
            return measured(original_replay, *args, **kwargs)
        manager.run_fullgraph = replay
        self.graph_info = {"enabled": True, "captured_graphs": len(manager.graphs),
                           "mode": manager.cudagraph_mode.name,
                           "captured_token_counts": manager.captured_token_counts()}

    def collect(self):
        if self.policy is not None:
            self.finish_block()
        if self.request is not None:
            self.request.close()
            self.request = None
        audits = self.audits
        result = {"case_id": self.case_id, "blocks": audits, "block_count": len(audits),
                  "solve_count": sum(x["solve_count"] for x in audits),
                  "actual_cuda_graph_replays": sum(x["actual_cuda_graph_replays"] for x in audits),
                  "warm_compile_cpu_ms": sum(x["warm_compile_cpu_ms"] for x in audits)}
        self.slot = None
        self.pending = False
        return result

    def close(self):
        if self.request is not None:
            self.request.close()
            self.request = None
            self.block = self.policy = self.stop = None
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None


def install(worker, settings):
    if hasattr(worker, "_dconstrain_gemma"):
        raise RuntimeError("Gemma adapter is already installed in this worker")
    session = worker._dconstrain_gemma = Session(worker, settings)
    return {"model": type(worker.model_runner.model).__name__, "sampler": session.hook_info,
            "cuda_graph": session.graph_info, "policy": settings["policy"],
            "solver": "sequential_viterbi", "cpu_threads": settings["cpu_threads"]}


def prepare_case(worker, row):
    return worker._dconstrain_gemma.prepare(row)


def collect_request(worker):
    return worker._dconstrain_gemma.collect()


def release(worker):
    worker._dconstrain_gemma.close()
    return True
