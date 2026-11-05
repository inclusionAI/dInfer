"""Pinned vLLM worker integration using only XGrammar's public DLM contract.

The model owns random draws, renoising, convergence and self-conditioning. This
module owns one public decoder and observations of the model's block boundaries.
"""

from __future__ import annotations

import json
import time

from .base import ModelOutput
from .gemma_hook import instrument
from .gemma_tokenizer import tokenizer_info

_HOOK_COUNTERS = ("boolean_queries", "boolean_passes", "boolean_misses", "witness_solves")


def _hook_observation(hook, before):
    """Read only hook-owned Python counters, never pending device timings."""
    after = hook.diagnostics()
    counts = {name: after[name] - before[name] for name in _HOOK_COUNTERS}
    route = (
        "witness"
        if counts["witness_solves"]
        else "native_boolean"
        if counts["boolean_passes"]
        else "no_candidates"
    )
    return {"route": route, "native_hook": counts}


class _Block:
    def __init__(self, session):
        self.session = session
        self.decoder = session.decoder
        started = time.perf_counter()
        self.decoder.prepare_block(session.settings["canvas_length"], session.is_last_block)
        self.prepare_host_seconds = time.perf_counter() - started
        self.armed = False
        self.graph_replays = 0
        self.spans = []
        self.overlap = None
        self.forward_host_seconds = 0.0
        self.forward_count = 0
        self.hook_host_seconds = 0.0
        self.rounds = []
        self.round_count = 0

    def begin(self, kind):
        if not self.session.settings.get("timing", False):
            return None
        import torch

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        return kind, start, end

    def end(self, span):
        if span is None:
            return
        span[2].record()
        self.spans.append(span)

    def arm(self, end_event):
        import torch

        if self.armed:
            return
        audit = self.session.audit_enabled
        pending = None
        if audit:
            if end_event is None:
                end_event = torch.cuda.Event()
                end_event.record()
            pending = not end_event.query()
        started = time.perf_counter_ns()
        self.decoder.arm()
        self.armed = True
        self.overlap = {
            "mode": "after_model_forward_enqueue",
            "gpu_pending_at_arm": pending,
            "arm_host_ns": time.perf_counter_ns() - started,
        }

    def collect(self):
        totals = (
            {kind: {"count": 0, "gpu_ms": 0.0} for kind in ("model_forward", "constraint")}
            if self.session.settings.get("timing", False)
            else {kind: {"count": None, "gpu_ms": None} for kind in ("model_forward", "constraint", "solve")}
        )
        for kind, start, end in self.spans:
            entry = totals.setdefault(kind, {"count": 0, "gpu_ms": 0.0})
            entry["count"] += 1
            entry["gpu_ms"] += start.elapsed_time(end)
        diagnostics = self.decoder.diagnostics()
        if "solve_gpu_count" in diagnostics:
            totals["solve"] = {
                "count": diagnostics.pop("solve_gpu_count"),
                "gpu_ms": diagnostics.pop("solve_gpu_ms"),
            }
        if not self.session.settings.get("timing", False):
            totals["solve"] = {"count": None, "gpu_ms": None}
        hook_counts = self.session.hook.diagnostics()
        diagnostics.update({name: hook_counts[name] for name in _HOOK_COUNTERS})
        return dict(
            diagnostics,
            block_index=self.session.block_index,
            native_hook=hook_counts,
            block_prepare_host_seconds=self.prepare_host_seconds,
            model_forward_host_seconds=self.forward_host_seconds,
            model_forward_count=self.forward_count,
            constraint_hook_host_seconds=self.hook_host_seconds,
            actual_cuda_graph_replays=self.graph_replays,
            overlap=self.overlap,
            gpu_timing=totals,
            round_count=self.round_count,
            rounds=self.rounds,
            timing_mode="events" if self.session.settings.get("timing", False) else "wall",
            audit_enabled=self.session.audit_enabled,
            timing_scope=(
                "CUDA events at model forward and constraint hook boundaries; block-end settlement; host spans overlap GPU spans"
                if self.session.settings.get("timing", False)
                else "Host observations only; no CUDA timing events or observation fences"
            ),
        )


class GemmaWorkerSession:
    """Single-flight worker adapter; all grammar operations use public handles."""

    def __init__(self, worker, settings):
        from transformers import AutoTokenizer

        from ..algorithm import MaxLegalCommitSampler

        self.worker, self.settings = worker, dict(settings)
        self.policy_name = self.settings.get("policy", "max_legal_commit")
        self.tokenizer = AutoTokenizer.from_pretrained(settings["model_path"], local_files_only=True)
        self.vocab_size = worker.model_runner.model_state.diffusion_states.vocab_size
        self._compilers = {}
        self.compiled = self.decoder = None
        self.identity = self.preparation = None
        self.block = self.hook = self.stop = None
        self.slot = None
        self.block_index = 0
        self.pending = False
        self.audits = []
        self._restores = []
        self._graph_restores = []
        # Only this round's candidates contribute retention rewards. Mutable
        # renoising positions are never promoted to persistent constraints.
        self.algorithm = MaxLegalCommitSampler()
        try:
            self.install_hooks()
        except BaseException:
            self._restore_hooks()
            raise

    @property
    def audit_enabled(self):
        return bool(self.settings.get("audit", False))

    @property
    def is_last_block(self):
        return self.block_index + 1 >= self.settings["max_tokens"] // self.settings["canvas_length"]

    def _compiler(self, tool_call):
        from .. import CompilerConfig, GrammarCompiler

        if tool_call not in self._compilers:
            info = tokenizer_info(
                self.tokenizer,
                vocab_size=self.vocab_size,
                stop_token_ids=self.settings["stop_token_ids"],
                tool_call=tool_call,
                allow_empty_thought_header=self.settings.get("allow_empty_thought_header", False),
            )
            self._compilers[tool_call] = GrammarCompiler(
                info,
                config=CompilerConfig(
                    property_order=self.settings["property_order"],
                    depth=self.settings["depth"],
                    cpu_threads=self.settings["cpu_threads"],
                    semantic_loss=False,
                ),
                control_token_ids=self.settings["reserved_token_ids"],
                cache_policy=self.settings.get("cache_policy", "B"),
                schema_cache_capacity=self.settings.get("schema_cache_capacity", 300),
                **(
                    dict(
                        numeric_backend=self.settings.get("numeric_backend", "native_fp32_graph"),
                        mask_token_id=self.settings.get(
                            "numeric_mask_token_id", self.settings["reserved_token_ids"][0]
                        ),
                    )
                    if self.policy_name in ("map", "fast_map")
                    else {}
                ),
            )
        return self._compilers[tool_call]

    def precompile(self, row):
        """Admit one schema through the bounded compiler without creating a decoder."""
        if self.block is not None or self.decoder is not None:
            raise RuntimeError("Cannot preload while a Gemma request owns a decoder")
        form = row.get("output_format", "json")
        language = "json_calls" if form == "json" and row.get("dataset") in {"bfcl", "cfb"} else form
        if language not in {"json", "json_calls", "tool_call"}:
            raise ValueError("unsupported Gemma output format")
        compiler = self._compiler(language == "tool_call")
        started = time.perf_counter()
        markers = None
        if language == "tool_call":
            spellings = ("<|tool_call>", "<tool_call|>", '<|"|>')
            if self.settings.get("allow_empty_thought_header", False):
                spellings += ("<|channel>", "<channel|>")
            markers = {text: self.tokenizer.encode(text, add_special_tokens=False)[0] for text in spellings}
        self.compiled = compiler.compile_schema(
            row["schema"], output_format=language, native_marker_ids=markers
        )
        elapsed = time.perf_counter() - started
        self.identity = json.dumps(
            {"schema": row["schema"], "output_format": language},
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        cache = compiler.cache_stats
        return {
            "reused": cache["last_cache_hit"],
            "cache_hit": cache["last_cache_hit"],
            "compile_call_seconds": elapsed,
            "cache_stats": cache,
            "cache_policy": cache["policy"],
            "schema_cache_capacity": cache["capacity"],
            "cold_seconds": 0.0
            if cache["last_cache_hit"]
            else (elapsed - cache["last_prepare_seconds"] - cache["last_cleanup_seconds"]),
            "compile_build_seconds": cache["last_compile_seconds"],
            "decoder_created": False,
            "semantic_loss": self.compiled.semantic_loss,
            "output_format": self.compiled.output_format,
        }

    def prepare(self, row):
        admission = self.precompile(row)
        empty = self.compiled.empty_language_evidence
        if empty is not None:
            return dict(
                admission,
                status="compiled_language_empty",
                empty_language=empty,
                model_request_started=False,
                decoder_created=False,
            )
        started = time.perf_counter()
        self.decoder = self.compiled.new_decoder(
            horizon_capacity=self.settings["canvas_length"],
            device="cuda",
            environment_capacity=self.settings["environment_capacity"],
            timing=self.settings["timing"],
        )
        self.case_id = row["case_id"]
        self.preparation = {
            **admission,
            "decoder_created": True,
            "policy": self.policy_name,
            "runtime_setup_seconds": time.perf_counter() - started,
            "compiler": dict(self.compiled.stats),
            "native_tool_names": list(self.compiled.native_tool_names),
            "runtime_reused": False,
        }
        return dict(self.preparation)

    def make_block(self):
        from ..native import NativeSamplerHook

        self.block = _Block(self)
        self.hook = NativeSamplerHook(
            self.decoder, algorithm=self.algorithm, reserved_token_ids=self.settings["reserved_token_ids"]
        )
        self.stop = None

    def filter(self, tape, candidates, log_scores, slots, encoder, valid_lengths):
        import torch

        if self.block is None or self.stop is not None or bool(encoder[self.slot].item()):
            return tape
        if (
            tape.shape[0] != 1
            or int(slots[0].item()) != self.slot
            or int(valid_lengths[0].item()) != self.settings["canvas_length"]
        ):
            raise RuntimeError("Gemma adapter requires one complete native H256 canvas")
        started = time.perf_counter()
        output = ModelOutput(
            log_scores[0], proposed_tokens=tape[0], candidate_mask=candidates[0], temperature_applied=True
        )
        # Gemma re-samples accepted positions in later rounds. None is permanent.
        frozen = torch.zeros_like(candidates[0])
        before = self.hook.diagnostics() if self.audit_enabled else None
        span = self.block.begin("constraint") if self.settings.get("timing", False) else None
        result = self.hook.filter(output, tape[0], frozen)
        if span is not None:
            self.block.end(span)
        self.block.round_count += 1
        if self.audit_enabled:
            if not torch.equal(result.accepted_mask, candidates[0]):
                raise RuntimeError("constraint hook changed the native acceptance schedule")
            if not torch.equal(torch.where(candidates[0], tape[0], result.tokens), tape[0]):
                raise RuntimeError("constraint hook changed native renoising positions")
            observation = _hook_observation(self.hook, before)
            self.block.rounds.append(
                {
                    "candidate_count": int(candidates[0].sum().item()),
                    "changed_candidates": int((result.tokens != tape[0]).sum().item()),
                    "native_batch_certified": observation["route"] == "native_boolean",
                    **observation,
                }
            )
        self.block.hook_host_seconds += time.perf_counter() - started
        # Project onto the native candidate mask even without audit comparisons:
        # renoising positions cannot be changed by a policy result.
        return torch.where(candidates, result.tokens.unsqueeze(0), tape)

    def finalize(
        self,
        argmax,
        slots,
        newly_converged,
        probabilities,
        entropy,
        stable,
        step_after,
        max_steps,
        confidence_threshold,
        log_scores,
    ):
        import torch

        if self.block is None or not bool(newly_converged[0].item()):
            return
        if int(slots[0].item()) != self.slot:
            raise RuntimeError("native convergence belongs to an unexpected request")
        original = argmax[self.slot].clone()
        started = time.perf_counter()
        output = ModelOutput(
            log_scores[0],
            proposed_tokens=original,
            candidate_mask=torch.ones_like(original, dtype=torch.bool),
            temperature_applied=True,
        )
        before = self.hook.diagnostics() if self.audit_enabled else None
        span = self.block.begin("constraint") if self.settings.get("timing", False) else None
        completion = self.hook.finish(output, original, torch.zeros_like(original, dtype=torch.bool))
        if span is not None:
            self.block.end(span)
        argmax[self.slot].copy_(completion)
        self.block.hook_host_seconds += time.perf_counter() - started
        self.stop = {"denoising_steps": self.block.round_count, "completed_token_ids": completion.tolist()}
        if self.audit_enabled or self.settings.get("timing", False):
            self.stop.update(
                native_mean_entropy=float(entropy[0].mean().item()),
                native_stable=bool(stable[0].item()),
                forced_by_step_limit=bool((step_after[0] >= max_steps).item()),
                native_step_count=int(step_after[0].item()),
                confidence_threshold=float(confidence_threshold),
            )
        if self.audit_enabled:
            self.stop.update(
                changed_final_tokens=int((completion != original).sum().item()),
                **_hook_observation(self.hook, before),
            )

    def finish_block(self):
        if self.block is None:
            return None
        if self.stop is None:
            raise RuntimeError("Gemma canvas ended before its native convergence boundary")
        started = time.perf_counter()
        complete = self.decoder.commit(self.stop["completed_token_ids"])
        commit_seconds = time.perf_counter() - started
        audit = self.block.collect()
        audit.update(
            policy=self.policy_name,
            stopping=self.stop,
            commit_host_seconds=commit_seconds,
            constraint_runtime_host_seconds=self.block.hook_host_seconds + commit_seconds,
        )
        self.audits.append(audit)
        self.block = self.hook = self.stop = None
        return complete

    def _replace(self, owner, name, replacement):
        original = getattr(owner, name)
        self._restores.append((owner, name, original, replacement))
        setattr(owner, name, replacement)

    def _restore_hooks(self):
        for mapping, key, original, replacement in reversed(self._graph_restores):
            if mapping.get(key) is replacement:
                mapping[key] = original
        self._graph_restores.clear()
        for owner, name, original, replacement in reversed(self._restores):
            if getattr(owner, name) is replacement:
                setattr(owner, name, original)
        self._restores.clear()

    def install_hooks(self):
        from vllm.model_executor.models import diffusion_gemma as native

        manager = getattr(self.worker.model_runner, "cudagraph_manager", None)
        if manager is None or not manager.graphs:
            raise RuntimeError("Gemma requires captured CUDA Graphs; eager forward fallback is disabled")
        patched, self.hook_info = instrument(
            native._compiled_sample_step,
            self.filter,
            self.finalize,
            expose_native_proposals=self.settings.get("confidence") == "posterior",
        )

        def step(*args, **kwargs):
            committing = self.stop is not None
            result = patched(*args, **kwargs)
            if committing:
                self.pending = True
            return result

        self._replace(native, "_compiled_sample_step", step)
        state = self.worker.model_runner.model_state
        original_add, original_prepare = state.add_request, state.prepare_inputs

        def add(req_index, new_req):
            if self.decoder is None:
                raise RuntimeError("Prepare a schema before Gemma generation")
            if self.block is not None:
                raise RuntimeError("Previous Gemma request was not collected")
            original_add(req_index, new_req)
            self.native_request_id = new_req.req_id
            self.slot, self.block_index = int(req_index), 0
            self.pending, self.audits = False, []
            self.make_block()

        def prepare(*args, **kwargs):
            if self.pending and self.block is not None:
                complete = self.finish_block()
                self.pending = False
                if not complete:
                    self.block_index += 1
                    if self.block_index >= self.settings["max_tokens"] // self.settings["canvas_length"]:
                        raise RuntimeError("Gemma exceeded its configured canvas budget")
                    self.make_block()
            return original_prepare(*args, **kwargs)

        self._replace(state, "add_request", add)
        self._replace(state, "prepare_inputs", prepare)
        model = self.worker.model_runner.model
        original_forward = model.forward

        def measured(call, *args, **kwargs):
            block = self.block
            span = block.begin("model_forward") if block and self.settings["timing"] else None
            started = time.perf_counter()
            result = call(*args, **kwargs)
            if block is not None:
                block.forward_host_seconds += time.perf_counter() - started
                block.forward_count += 1
                if span is not None:
                    block.end(span)
                block.arm(span[2] if span else None)
            return result

        def forward(*args, **kwargs):
            return measured(original_forward, *args, **kwargs)

        self._replace(model, "forward", forward)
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

        for key, graph in list(manager.graphs.items()):
            replacement = ReplayCounter(graph)
            self._graph_restores.append((manager.graphs, key, graph, replacement))
            manager.graphs[key] = replacement
        original_replay = manager.run_fullgraph

        def replay(*args, **kwargs):
            return measured(original_replay, *args, **kwargs)

        self._replace(manager, "run_fullgraph", replay)
        self.graph_info = {
            "enabled": True,
            "captured_graphs": len(manager.graphs),
            "mode": manager.cudagraph_mode.name,
            "captured_token_counts": manager.captured_token_counts(),
        }

    def collect(self):
        if self.block is not None:
            self.finish_block()
        if self.decoder is not None:
            self.decoder.close()
            self.decoder = None
        audits = self.audits
        result = {
            "case_id": self.case_id,
            "blocks": audits,
            "block_count": len(audits),
            "policy": self.policy_name,
            "solve_count": sum(x["solve_count"] for x in audits),
            "actual_cuda_graph_replays": sum(x["actual_cuda_graph_replays"] for x in audits),
            "warm_compile_cpu_ms": sum(x["warm_compile_cpu_ms"] for x in audits),
            "constraint_hook_host_seconds": sum(x["constraint_hook_host_seconds"] for x in audits),
            "model_forward_host_seconds": sum(x["model_forward_host_seconds"] for x in audits),
        }
        result.update({name: sum(block[name] for block in audits) for name in _HOOK_COUNTERS})
        result.update(
            timing_mode="events" if getattr(self, "settings", {}).get("timing", False) else "wall",
            audit_enabled=bool(getattr(self, "settings", {}).get("audit", False)),
        )
        from .sampling_profile import record as sampling_record

        result.update(sampling_record("gemma", "ours"))
        self.slot, self.pending = None, False
        return result

    def close(self):
        try:
            if self.decoder is not None:
                self.decoder.close()
                self.decoder = None
        finally:
            self._restore_hooks()
        self.block = self.hook = self.stop = self.compiled = None
        self._compilers.clear()


def _session_class(settings=None):
    import os

    mode = os.environ.get("DLM_EXECUTION_MODE", "direct_solve_v9")
    if settings is not None and settings.get("policy", "max_legal_commit") in ("map", "fast_map"):
        if mode not in ("legacy", "direct_solve_v8", "direct_solve_v9"):
            raise ValueError("Unknown Gemma execution mode: " + mode)
        from .gemma_templates import GemmaTemplateSession

        return GemmaTemplateSession
    if mode == "legacy":
        return GemmaWorkerSession
    if mode == "direct_solve_v8":
        from .gemma_direct import GemmaDirectSession

        return GemmaDirectSession
    if mode == "direct_solve_v9":
        from .gemma_optimized import GemmaOptimizedSession

        return GemmaOptimizedSession
    raise ValueError(f"Unsupported Gemma DLM_EXECUTION_MODE: {mode!r}")


def install(worker, settings):
    # This private comparison snapshot requires the same effective backbone
    # profile in our worker and each baseline worker.
    from .gemma_lifecycle import configure_worker_threads
    from .sampling_profile import record as sampling_record
    from .sampling_profile import require_gemma_state

    threads = configure_worker_threads()
    require_gemma_state(worker.model_runner.model_state)
    if hasattr(worker, "_xgrammar_dlm_gemma"):
        raise RuntimeError("XGrammar Gemma adapter is already installed in this worker")
    from .gemma_request_recovery import OursRequestRecovery

    class RecoverableSession(OursRequestRecovery, _session_class(settings)):
        request_failure = None

    session = RecoverableSession(worker, settings)
    worker._xgrammar_dlm_gemma = session
    from .gemma_forward_counter import install as install_counter

    install_counter(worker)
    result = {
        **sampling_record("gemma", "ours"),
        "thread_configuration": threads,
        "model": type(worker.model_runner.model).__name__,
        "sampler": session.hook_info,
        "cuda_graph": session.graph_info,
        "policy": session.policy_name,
        "solver": type(session.algorithm).__name__,
        "cpu_threads": settings["cpu_threads"],
        "semantic_loss": False,
        "cache_policy": settings.get("cache_policy", "B"),
        "schema_cache_capacity": settings.get("schema_cache_capacity", 300),
        "timing_mode": "events" if settings.get("timing", False) else "wall",
        "audit_enabled": bool(settings.get("audit", False)),
        "objective": (
            "max_retained_candidates_then_sum_model_probabilities"
            if session.policy_name == "max_legal_commit"
            else "map_log_score"
            if session.policy_name == "map"
            else "legal_native_proposal_else_current_map"
        ),
        "native_fast_path": (
            "disabled; ordinary MAP"
            if session.policy_name == "map"
            else "GPU Boolean certification, then current MAP"
            if session.policy_name == "fast_map"
            else "disabled; direct maximum-retention solve"
            if getattr(session, "execution_mode", None) in ("direct_solve_v8", "direct_solve_v9")
            else "Boolean feasibility of candidate batch, including final full canvas"
        ),
        "execution_mode": getattr(session, "execution_mode", "legacy"),
        "constraint_timing_scope": getattr(
            session, "constraint_timing_scope", "Existing V7/V8 hook boundaries"
        ),
        "constraint_gpu_admission_included": False
        if getattr(session, "execution_mode", None) == "direct_solve_v9"
        else None,
        "native_guide": "candidate proposals; final full argmax canvas",
        "persistent_frozen_positions": False,
    }
    if session.policy_name in ("map", "fast_map"):
        result["sampling_protocol"] = dict(
            result["sampling_protocol"],
            execution_mode=session.execution_mode,
            objective=result["objective"],
            certification=session.policy_name == "fast_map",
            numeric_dtype="float32",
        )
    return result


def prepare_case(worker, row):
    return worker._xgrammar_dlm_gemma.prepare(row)


def collect_request(worker):
    result = worker._xgrammar_dlm_gemma.collect()
    from .gemma_lifecycle import retire_worker_request, thread_configuration

    session = worker._xgrammar_dlm_gemma
    result.update(
        recovery=dict(
            action="reuse",
            decoder_closed=session.decoder is None,
            block_cleared=session.block is None,
            slot_cleared=session.slot is None,
            pending_cleared=session.pending is False,
            **retire_worker_request(worker, getattr(session, "native_request_id", None)),
        ),
        thread_configuration=thread_configuration(),
    )
    return result


def release(worker):
    session = getattr(worker, "_xgrammar_dlm_gemma", None)
    if session is not None:
        from .gemma_forward_counter import close as close_counter

        if hasattr(worker, "_task_physical_counter"):
            worker._task_physical_counter.active = False
            close_counter(worker)
        session.close()
        del worker._xgrammar_dlm_gemma
    return True
