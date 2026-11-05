"""Public XGrammar Boolean-fast MAP inside the supplied LLaDA SGLang loop.

This adapter emits raw JSON or native Kimi tool calls; JSON_calls is explicit.
Only tensor-parallel rank zero owns a public DLM decoder. Other ranks execute
the original model forwards and receive the resulting token/stop decisions.
No DConstrain private modules or autoregressive grammar objects are used.
"""

import json
import os
import sys
import weakref
from functools import cache
from pathlib import Path
from time import perf_counter

ALGORITHM_NAME = "XGrammarDlmFastViterbi"
POLICY_NAME = "native_fast_block_viterbi"
BACKEND_NAME = "xgrammar_dlm"
_ENVELOPE = "x-xgrammar-dlm"
KIMI_MARKERS = (
    "<|tool_calls_section_begin|>",
    "<|tool_calls_section_end|>",
    "<|tool_call_begin|>",
    "<|tool_call_argument_begin|>",
    "<|tool_call_end|>",
)


def _configure_planner_threads(threads):
    """Validate explicit admission configuration without changing the environment.

    The backend's process-wide team accepts 1–4 threads and is initialized once.
    This is the requested width, not an observation of active worker threads.
    Changing it requires a fresh serving process after native initialization.
    """
    if type(threads) is not int or not 1 <= threads <= 4:
        raise ValueError("DLM native planner CPU threads must be an integer from 1 to 4")
    if os.environ.get("FA_DECODE_PLANNER_CPU_THREADS") != str(threads):
        raise RuntimeError(
            "Configure FA_DECODE_PLANNER_CPU_THREADS="
            + str(threads)
            + " explicitly for the dedicated LLaDA model process before startup. "
            "No environment values have been changed."
        )
    return threads


def cache_settings(policy="B", capacity=300):
    if policy not in ("A", "B", "C"):
        raise ValueError("DLM cache policy must be A, B or C")
    if type(capacity) is not int or capacity < 1:
        raise ValueError("DLM schema cache capacity must be a positive integer")
    return {"policy": policy, "capacity": capacity}


def profile_settings(property_order="any", depth=8):
    if property_order not in ("schema", "any"):
        raise ValueError("DLM property order must be schema or any")
    if type(depth) is not int or depth < 1:
        raise ValueError("DLM depth must be a positive integer")
    return {"property_order": property_order, "depth": depth}


def request_constraint(
    schema,
    *,
    output_format="json",
    request_id=None,
    expected_cache=None,
    expected_profile=None,
    native_start_index=0,
):
    """Return the explicit schema envelope for SGLang's json_schema field.

    For /generate, JSON-encode this object into sampling_params.json_schema.
    For OpenAI requests, pass it as response_format.json_schema.schema.
    Tool schemas use output_format='kimi_tool_call' to retain independent $ref
    roots. The prompt must request the corresponding native wire or JSON representation.
    """
    if output_format not in {"json", "json_calls", "kimi_tool_call"}:
        raise ValueError("LLaDA public bridge supports json, json_calls or kimi_tool_call")
    if request_id is not None and (not isinstance(request_id, str) or not request_id):
        raise ValueError("request_id must be a nonempty string or None")
    if not isinstance(schema, (dict, bool)):
        raise TypeError("schema must be an object or boolean")
    snapshot = json.loads(json.dumps(schema, ensure_ascii=False, allow_nan=False))
    if type(native_start_index) is not int or native_start_index < 0:
        raise ValueError("native_start_index must be a nonnegative integer")
    data = {
        "output_format": output_format,
        "schema": snapshot,
        "request_id": request_id,
        "native_start_index": native_start_index,
    }
    if expected_cache is not None:
        if not isinstance(expected_cache, dict) or set(expected_cache) != {"policy", "capacity"}:
            raise ValueError("expected_cache must contain policy and capacity")
        data["expected_cache"] = cache_settings(**expected_cache)
    if expected_profile is not None:
        if not isinstance(expected_profile, dict) or set(expected_profile) != {"property_order", "depth"}:
            raise ValueError("expected_profile must contain property_order and depth")
        data["expected_profile"] = profile_settings(**expected_profile)
    return {_ENVELOPE: data}


def tokenizer_info(tokenizer, vocab_size, *, tool_call=False, stop_token_ids=None):
    """Public tokenizer byte mapping with every special control excluded.

    XGrammar performs its supported HuggingFace byte-level decoding. A new RAW
    TokenizerInfo blanks special pieces rather than interpreting their visible
    spellings as JSON bytes. Stop IDs remain explicit in the metadata.
    """
    from xgrammar import TokenizerInfo

    stops = [156892, 156900] if stop_token_ids is None else list(stop_token_ids)
    source = TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size, stop_token_ids=stops)
    special = set(source.special_token_ids) | set(tokenizer.all_special_ids)
    special.update(source.stop_token_ids)
    pieces = [b"" if token in special else piece for token, piece in enumerate(source.decoded_vocab)]
    if type(tool_call) is not bool:
        raise TypeError("tool_call must be bool")
    if tool_call:
        admitted = set()
        for marker in KIMI_MARKERS:
            ids = tokenizer.encode(marker, add_special_tokens=False)
            if (
                len(ids) != 1
                or not 0 <= ids[0] < len(pieces)
                or ids[0] in source.stop_token_ids
                or ids[0] in admitted
                or tokenizer.convert_ids_to_tokens(ids[0]) != marker
            ):
                raise ValueError(f"Kimi marker {marker!r} is not one exact distinct non-stop token")
            pieces[ids[0]] = marker.encode()
            admitted.add(ids[0])
    return TokenizerInfo(pieces, vocab_size=vocab_size, stop_token_ids=list(source.stop_token_ids))


def _trace(record):
    path = os.environ.get("XGRAMMAR_DLM_TRACE")
    if path:
        with Path(path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _timing(record):
    """Write one settled block record; enabling this never enables round audit."""
    path = os.environ.get("XGRAMMAR_DLM_TIMING")
    if path:
        with Path(path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _timing_enabled():
    return bool(os.environ.get("XGRAMMAR_DLM_TIMING") or os.environ.get("XGRAMMAR_DLM_TRACE"))


def _gpu_timing_enabled():
    # The formal baseline service observes wall time. The original default is
    # retained for unrelated legacy callers and the frozen historical tests.
    return os.environ.get("BASELINE_LLADA_TIMING_MODE") != "wall"


def _timing_mode():
    return "events" if _gpu_timing_enabled() else "wall"


def _request_owners(forward_batch):
    orchestrator = getattr(forward_batch.sampling_info, "penalizer_orchestrator", None)
    if orchestrator is None or orchestrator.batch is None:
        raise RuntimeError("The LLaDA bridge requires the non-overlap scheduler's request owners")
    owners = tuple(orchestrator.reqs())
    if len(owners) != int(forward_batch.batch_size):
        raise RuntimeError("LLaDA request owners do not match the model batch")
    return owners


def _failure_wire(frame, error, prefix):
    classifier = getattr(frame.get("hook"), "request_failure_payload", None)
    payload = classifier(error) if classifier is not None else None
    return dict(failure_wire_version=1, reason=prefix + repr(error), request_failure=payload)


def _abort_frame(frame, reason):
    payload = None
    if isinstance(reason, dict):
        if reason.get("failure_wire_version") != 1 or not isinstance(reason.get("reason"), str):
            raise RuntimeError("Unsupported LLaDA failure wire version")
        payload, reason = reason.get("request_failure"), reason["reason"]
    elif not isinstance(reason, str):
        raise RuntimeError("Malformed LLaDA failure wire")
    # A legacy string remains a hard/unclassified failure, never a soft request
    # failure guessed from its wording. Every rank receives the same metadata.
    frame["owner"]._shared_request_outcome = payload
    frame["error"] = reason
    frame["owner"].set_finish_with_abort(reason)
    frame["grammar"].close()
    if frame["leader"]:
        _trace({"event": "llada_public_error", "request_id": frame["owner"].rid, "error": reason})


class _ForwardTimer:
    """Observe original model forwards; neither clone nor replace model output."""

    def __init__(self, runner, device, timing):
        self.runner, self.device, self.timing = runner, device, timing and _gpu_timing_enabled()
        self.seconds, self.events, self.count = 0.0, [], 0

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def forward(self, *args, **kwargs):
        import torch

        span = None
        if self.timing and self.device.type == "cuda":
            span = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            span[0].record()
        started = perf_counter()
        result = self.runner.forward(*args, **kwargs)
        self.seconds += perf_counter() - started
        self.count += 1
        if span is not None:
            span[1].record()
            self.events.append(span)
        return result

    def gpu_ms(self):
        if not self.timing or self.device.type != "cuda":
            return None
        return sum(begin.elapsed_time(end) for begin, end in self.events)


@cache
def build_backend_class():
    from sglang.srt.constrained.base_grammar_backend import (
        INVALID_GRAMMAR_OBJ,
        BaseGrammarBackend,
        BaseGrammarObject,
        GrammarStats,
    )
    from sglang.srt.distributed.parallel_state import get_tp_group
    from xgrammar.dlm import CompilerConfig, GrammarCompiler

    class Grammar(BaseGrammarObject):
        def __init__(self, compiled, stops, compile_seconds, cache_hit, tokenizer_seconds=0.0):
            super().__init__()
            self.compiled = compiled
            self.stop_token_ids = tuple(stops)
            self.decoder = None
            self.complete = False
            self.compile_seconds = compile_seconds
            self.tokenizer_seconds = tokenizer_seconds
            self.compile_reported = False
            self.finalizer = None
            self.grammar_stats = GrammarStats(compilation_time=compile_seconds, is_cache_hit=cache_hit)

        def copy(self):
            return type(self)(self.compiled, self.stop_token_ids, 0.0, True)

        def close(self):
            if self.decoder is not None:
                result = self.decoder.close()
                if result is False:
                    raise RuntimeError("DLM decoder cleanup is incomplete; owner retained for retry")
                self.decoder = None

        def bind_owner(self, owner):
            # The DLLM output processor does not invoke grammar.finished.
            # The scheduler request is therefore the cancellation/GC owner.
            if self.finalizer is None:
                self.finalizer = weakref.finalize(owner, self.close)

        @property
        def finished(self):
            return self._finished

        @finished.setter
        def finished(self, value):
            if value:
                self.close()
            self._finished = value

        def is_terminated(self):
            return self.complete

        def accept_token(self, token):
            raise RuntimeError("DLM grammar advances only through committed blocks")

        def rollback(self, count):
            raise RuntimeError("DLM grammar does not expose AR rollback")

        def allocate_vocab_mask(self, *args):
            raise RuntimeError("DLM sampling does not use AR token masks")

        fill_vocab_mask = allocate_vocab_mask
        move_vocab_mask = allocate_vocab_mask
        apply_vocab_mask = allocate_vocab_mask

    class Backend(BaseGrammarBackend):
        grammar_type = Grammar

        def __init__(self, server_args, tokenizer, vocab_size, eos_token_ids=None):
            super().__init__()
            self.group = get_tp_group()
            self.compilers = {}
            path = getattr(server_args, "dllm_algorithm_config", None)
            algorithm_settings = json.loads(Path(path).read_text()) if path else {}
            declared = algorithm_settings.get("xgrammar_dlm_cache")
            self.cache_settings = cache_settings(**(declared or {}))
            declared_profile = algorithm_settings.get("xgrammar_dlm_profile")
            self.profile_settings = profile_settings(
                **(
                    declared_profile
                    if declared_profile is not None
                    else {
                        "property_order": os.environ.get("XGRAMMAR_DLM_ORDER", "any"),
                        "depth": int(os.environ.get("XGRAMMAR_DLM_DEPTH", "8")),
                    }
                )
            )
            self.tokenizer, self.vocab_size = tokenizer, vocab_size
            self.stops = ()
            if self.group.rank_in_group == 0:
                self.stops = tuple(sorted(set(eos_token_ids or (tokenizer.eos_token_id,)) | {156892, 156900}))
                threads = _configure_planner_threads(int(os.environ.get("XGRAMMAR_DLM_CPU_THREADS", "4")))
                self.config = CompilerConfig(
                    semantic_loss=False,
                    **self.profile_settings,
                    cpu_threads=threads,
                )

        def get_cached_or_future_value(self, key, require_reasoning):
            # Admission is synchronous on every TP rank, including rejection.
            grammar = self._init_value_dispatch(key, require_reasoning)
            if grammar is None:
                return INVALID_GRAMMAR_OBJ, True
            return grammar, True

        def dispatch_json(self, key_string):
            compiled, error, record = None, None, None
            request_id = None
            tokenizer_seconds = 0.0
            admission_started = perf_counter()
            if self.group.rank_in_group == 0:
                try:
                    envelope = json.loads(key_string)
                    if not isinstance(envelope, dict) or set(envelope) != {_ENVELOPE}:
                        raise ValueError("Use llada_sglang.request_constraint for explicit DLM transport")
                    data = envelope[_ENVELOPE]
                    if (
                        not isinstance(data, dict)
                        or set(data)
                        - {
                            "schema",
                            "output_format",
                            "request_id",
                            "expected_cache",
                            "expected_profile",
                            "native_start_index",
                        }
                        or not {"schema", "output_format"} <= set(data)
                    ):
                        raise ValueError("Malformed public DLM constraint envelope")
                    request_id = data.get("request_id")
                    if "expected_cache" in data and data["expected_cache"] != self.cache_settings:
                        raise ValueError("Requested DLM cache configuration differs from the running backend")
                    if "expected_profile" in data and data["expected_profile"] != self.profile_settings:
                        raise ValueError("Requested DLM compiler profile differs from the running backend")
                    if data["output_format"] not in {"json", "json_calls", "kimi_tool_call"}:
                        raise ValueError("Unsupported LLaDA DLM transport")
                    native = data["output_format"] == "kimi_tool_call"
                    if native not in self.compilers:
                        tokenizer_started = perf_counter()
                        info = tokenizer_info(
                            self.tokenizer, self.vocab_size, tool_call=native, stop_token_ids=self.stops
                        )
                        self.compilers[native] = GrammarCompiler(
                            info,
                            config=self.config,
                            cache_policy=self.cache_settings["policy"],
                            schema_cache_capacity=self.cache_settings["capacity"],
                        )
                        tokenizer_seconds = perf_counter() - tokenizer_started
                    compiler = self.compilers[native]
                    before = compiler.cache_stats["hits"]
                    started = perf_counter()
                    compiled = compiler.compile_schema(
                        data["schema"],
                        output_format=data["output_format"],
                        native_start_index=data.get("native_start_index", 0),
                    )
                    if compiled.empty_language_evidence is not None:
                        raise ValueError("compiled_language_empty")
                    record = (
                        self.stops,
                        perf_counter() - started,
                        compiler.cache_stats["hits"] > before,
                        tokenizer_seconds,
                    )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
            error, record = self.group.broadcast_object((error, record), src=0)
            if self.group.rank_in_group == 0:
                _trace(
                    {
                        "event": "llada_public_compile",
                        "request_id": request_id,
                        "algorithm": POLICY_NAME,
                        "solver": "map",
                        "semantic_loss": False,
                        "planner_cpu_threads_configured": self.config.cpu_threads,
                        "error": error,
                        "compile_seconds": None if record is None else record[1],
                        "cache_hit": None if record is None else record[2],
                        "cache_policy": self.cache_settings["policy"],
                        "schema_cache_capacity": self.cache_settings["capacity"],
                        "compiler_profile": self.profile_settings,
                        "cache_stats": None if record is None else compiler.cache_stats,
                        "compile_timing_scope": "public compile call including policy preparation/cleanup; "
                        "cache_stats separates build and policy times",
                        "tokenizer_setup_seconds": tokenizer_seconds,
                        "admission_seconds": perf_counter() - admission_started,
                    }
                )
            if error is not None:
                return INVALID_GRAMMAR_OBJ
            return Grammar(compiled, *record)

        def set_cache(self, key, value):
            # Public GrammarCompiler is the only compilation cache owner.
            pass

        def reset(self):
            self.cache.clear()
            for compiler in self.compilers.values():
                compiler.clear_cache()

    return Backend


def build_algorithm_class(hook_factory=None):
    mode = os.environ.get("DLM_EXECUTION_MODE", "direct_solve_v9")
    if mode == "direct_solve_v9":
        if hook_factory is not None:
            raise ValueError("Optimized direct solve mode does not route through native baseline hooks")
        from .llada_optimized import build_algorithm_class as optimized_class

        return optimized_class()
    if mode == "direct_solve_v8":
        if hook_factory is not None:
            raise ValueError("Direct solve mode does not route through native baseline hooks")
        from .llada_direct import build_algorithm_class as direct_class

        return direct_class()
    if mode != "legacy":
        raise ValueError("Unknown DLM_EXECUTION_MODE: " + mode)
    return _build_native_algorithm_class(hook_factory)


def _clear_algorithm_cache():
    _build_native_algorithm_class.cache_clear()
    from .llada_direct import build_algorithm_class as direct_class

    direct_class.cache_clear()
    from .llada_optimized import build_algorithm_class as optimized_class

    optimized_class.cache_clear()


build_algorithm_class.cache_clear = _clear_algorithm_cache


@cache
def _build_native_algorithm_class(hook_factory=None):
    import torch
    from sglang.srt.dllm.algorithm.joint_threshold_indel import JointThresholdInDel, StepResult
    from xgrammar.dlm.algorithm import FastViterbiSampler
    from xgrammar.dlm.models.base import ModelOutput
    from xgrammar.dlm.native import NativeSamplerHook

    from .llada_hook import instrument_step, tensor_fragments

    # Baselines use the identical native loop and tensor partitions. Only the
    # constraint hook is injectable; no alternate candidate/stop scheduler.
    make_hook = NativeSamplerHook if hook_factory is None else hook_factory
    from .sampling_profile import profile

    native_step = instrument_step(JointThresholdInDel._step_explicit)
    policy_inputs, policy_merge, _ = tensor_fragments()
    grammar_type = build_backend_class().grammar_type

    class Algorithm(JointThresholdInDel):
        sampler_execution = getattr(native_step, "_dlm_sampler_execution", {})

        def __init__(self, config):
            super().__init__(config)
            if (self.block_size, self.threshold, self.edit_threshold, self.max_post_edit_steps) != (
                32,
                0.5,
                0.0,
                16,
            ):
                raise ValueError("Shared native LLaDA2.5 inference profile changed")
            self._frames = ()
            self._group = None

        def _fused_eligible(self, index, post_edit_steps, return_step_maps):
            if index < len(self._frames) and self._frames[index] is not None:
                return False
            return super()._fused_eligible(index, post_edit_steps, return_step_maps)

        def _dlm_filter_step(self, index, tokens, logits, masks, x, e_x, m2t, t2t):
            frame = self._frames[index]
            tail = frame["tail"]
            # Freeze unchanged known positions; native T2T may revisit old accepts.
            canvas, candidates, proposals, frozen = policy_inputs(
                tokens, masks, x, e_x, m2t, t2t, tail, frame["remaining"], frame["grammar"].stop_token_ids[0]
            )
            output = ModelOutput(logits[tail:], proposed_tokens=proposals, candidate_mask=candidates)
            started = perf_counter()
            trace = bool(os.environ.get("XGRAMMAR_DLM_TRACE"))
            before = frame["hook"].diagnostics() if trace else None
            span = None
            if frame["gpu_timing"] and tokens.is_cuda:
                span = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                span[0].record()
            result = frame["hook"].filter(output, canvas, frozen)
            if span is not None:
                span[1].record()
                frame["filter_events"].append(span)
            frame["constraint_seconds"] += perf_counter() - started
            frame["rounds"] += 1
            if trace:
                after = frame["hook"].diagnostics()
                queried = after["boolean_queries"] > before["boolean_queries"]
                passed = after["boolean_passes"] > before["boolean_passes"]
                solved = after["witness_solves"] > before["witness_solves"]
                _trace(
                    {
                        "event": "llada_public_round",
                        "request_id": frame["owner"].rid,
                        "algorithm": POLICY_NAME,
                        "solver": "map",
                        "round": frame["rounds"],
                        "candidate_count": int(candidates.sum().item()),
                        "boolean_queried": queried,
                        "boolean_accepted": passed,
                        "witness_solved": solved,
                        "route": "map_witness" if solved else "native_boolean" if passed else "no_candidates",
                    }
                )
            return policy_merge(x, e_x, result.tokens, m2t, t2t, tail)

        def _step_explicit(
            self,
            index,
            curr_input_ids,
            curr_logits,
            curr_prompt_mask,
            cur_is_orig_mask,
            x,
            p,
            e_x,
            e_p,
            post_edit_steps,
            seen_input_keys_list,
            sampled_history_list,
            mask_index,
            forward_batch,
            device,
            return_step_maps,
            block_start,
            step_maps,
            prev_token_ids,
        ):
            if index >= len(self._frames) or self._frames[index] is None:
                return super()._step_explicit(
                    index,
                    curr_input_ids,
                    curr_logits,
                    curr_prompt_mask,
                    cur_is_orig_mask,
                    x,
                    p,
                    e_x,
                    e_p,
                    post_edit_steps,
                    seen_input_keys_list,
                    sampled_history_list,
                    mask_index,
                    forward_batch,
                    device,
                    return_step_maps,
                    block_start,
                    step_maps,
                    prev_token_ids,
                )
            frame = self._frames[index]
            if frame.get("error") is not None:
                curr_input_ids[frame["tail"] :] = frame["grammar"].stop_token_ids[0]
                return StepResult(True, False, True), None, None
            before = curr_input_ids.clone() if return_step_maps else None
            wire = torch.empty(curr_input_ids.numel() + 3, dtype=torch.long, device=device)
            error = None
            if self._group.rank_in_group == 0:
                try:
                    frame["proposal"] = torch.where(mask_index, x, e_x)[frame["tail"] :].clone()
                    result, _, _ = native_step(
                        self,
                        index,
                        curr_input_ids,
                        curr_logits,
                        curr_prompt_mask,
                        cur_is_orig_mask,
                        x,
                        p,
                        e_x,
                        e_p,
                        post_edit_steps,
                        seen_input_keys_list,
                        sampled_history_list,
                        mask_index,
                        forward_batch,
                        device,
                        return_step_maps,
                        block_start,
                        step_maps,
                        prev_token_ids,
                    )
                    if result.has_indel:
                        raise RuntimeError("Public fixed-canvas grammar emitted an edit control")
                    wire[0] = int(result.no_transfer) | (int(result.force_finish) << 1)
                    wire[1] = post_edit_steps[index]
                    wire[2] = 0
                    wire[3:].copy_(curr_input_ids)
                except Exception as exc:
                    error = exc
                    wire.zero_()
                    wire[2] = 1
            self._group.broadcast(wire, src=0)
            flags, post_steps, failed = wire[:3].tolist()
            if failed:
                reason = self._group.broadcast_object(
                    _failure_wire(frame, error, "Public XGrammar LLaDA constraint failed: ")
                    if self._group.rank_in_group == 0
                    else None,
                    src=0,
                )
                _abort_frame(frame, reason)
                curr_input_ids[frame["tail"] :] = frame["grammar"].stop_token_ids[0]
                return StepResult(True, False, True), None, None
            if self._group.rank_in_group != 0:
                if return_step_maps:
                    self._update_step_maps(
                        index,
                        block_start,
                        before != wire[3:],
                        before,
                        step_maps,
                        prev_token_ids,
                        forward_batch,
                    )
                curr_input_ids.copy_(wire[3:])
            post_edit_steps[index] = post_steps
            return StepResult(bool(flags & 1), False, bool(flags & 2)), None, None

        def run(self, model_runner, forward_batch):
            group = self._group = model_runner.tp_group
            size = int(forward_batch.batch_size)
            grammars = getattr(forward_batch.sampling_info, "grammars", None)
            grammars = (None,) * size if grammars is None else tuple(grammars)
            if len(grammars) != size or any(
                g is not None and not isinstance(g, grammar_type) for g in grammars
            ):
                raise ValueError("Public LLaDA algorithm received a foreign grammar batch")
            if not bool((forward_batch.input_ids == self.mask_id).any().item()):
                try:
                    if not _timing_enabled() or group.rank_in_group != 0:
                        return super().run(model_runner, forward_batch)
                    runner = _ForwardTimer(model_runner, forward_batch.input_ids.device, True)
                    result = super().run(runner, forward_batch)
                    if runner.events:
                        runner.events[-1][1].synchronize()
                    for owner, grammar in zip(_request_owners(forward_batch), grammars):
                        if grammar is None:
                            continue
                        record = {
                            "event": "llada_public_prefill",
                            "request_id": owner.rid,
                            "batch_size": size,
                            "timing_mode": _timing_mode(),
                            "audit_enabled": bool(os.environ.get("XGRAMMAR_DLM_TRACE")),
                            "batch_model_forward_seconds": runner.seconds,
                            "batch_model_forward_gpu_ms": runner.gpu_ms(),
                            "batch_model_forward_count": runner.count,
                            "timing_scope": "shared batch model forward, including pure prefill; do not sum across batch members",
                        }
                        _trace(record)
                        _timing(record)
                    return result
                finally:
                    self._group = None
            owners = _request_owners(forward_batch)
            frames, failures = [], []
            for index, grammar in enumerate(grammars):
                if grammar is None:
                    frames.append(None)
                    failures.append(None)
                    continue
                owner = owners[index]
                grammar.bind_owner(owner)
                tokens = forward_batch.input_ids[index * self.block_size : (index + 1) * self.block_size]
                tail = int((tokens != self.mask_id).sum().item())
                if not torch.equal(
                    tokens != self.mask_id, torch.arange(tokens.numel(), device=tokens.device) < tail
                ):
                    raise ValueError("LLaDA initial canvas must have a contiguous prompt prefix")
                if tail == tokens.numel():
                    # Mixed prefill/decode batches may contain an all-prompt
                    # row even when a different row has generation masks.
                    frames.append(None)
                    failures.append(None)
                    continue
                frame = {
                    "grammar": grammar,
                    "tail": tail,
                    "owner": owner,
                    "rounds": 0,
                    "constraint_seconds": 0.0,
                    "filter_events": [],
                    "remaining": owner.sampling_params.max_new_tokens - len(owner.output_ids),
                    "leader": group.rank_in_group == 0,
                    "timing": _timing_enabled() and group.rank_in_group == 0,
                    "gpu_timing": _timing_enabled() and _gpu_timing_enabled() and group.rank_in_group == 0,
                    "audit": bool(os.environ.get("XGRAMMAR_DLM_TRACE")),
                    "final_repairs": 0,
                }
                frames.append(frame)
                failure = None
                if frame["leader"]:
                    try:
                        if frame["remaining"] < 1:
                            raise ValueError("Request has no remaining generation budget")
                        temperature = float(forward_batch.sampling_info.temperatures[index].item())
                        if temperature != 0:
                            raise ValueError(
                                "The native LLaDA public bridge currently requires temperature=0"
                            )
                        started = perf_counter()
                        if grammar.decoder is None:
                            grammar.decoder = grammar.compiled.new_decoder(
                                horizon_capacity=self.block_size,
                                device=tokens.device,
                                timing=frame["gpu_timing"],
                            )
                            frame["setup_seconds"] = perf_counter() - started
                        else:
                            frame["setup_seconds"] = 0.0
                        prepared = perf_counter()
                        grammar.decoder.prepare_block(
                            tokens.numel() - tail,
                            require_complete=frame["remaining"] <= tokens.numel() - tail,
                        )
                        frame["prepare_seconds"] = perf_counter() - prepared
                        frame["hook"] = make_hook(
                            grammar.decoder,
                            reserved_token_ids=(self.mask_id, self.delete_token_id, self.split_token_id),
                            algorithm=FastViterbiSampler(),
                        )
                    except Exception as exc:
                        failure = repr(exc)
                failures.append(failure)
            failures = group.broadcast_object(failures, src=0)
            self._frames = tuple(frames)
            try:
                for frame, failure in zip(frames, failures):
                    if failure is not None:
                        _abort_frame(frame, "Public DLM block preparation failed: " + failure)
                runner = _ForwardTimer(
                    model_runner,
                    forward_batch.input_ids.device,
                    _timing_enabled() and group.rank_in_group == 0,
                )
                result = super().run(runner, forward_batch)
                logits, next_tokens, can_graph, *extras = result
                terminal, records = [], []
                if group.rank_in_group == 0:
                    for index, frame in enumerate(frames):
                        if frame is None:
                            terminal.append((False, None, None, False))
                            continue
                        if frame.get("error") is not None:
                            terminal.append((False, None, frame["error"], False))
                            continue
                        try:
                            grammar = frame["grammar"]
                            tape = next_tokens[index]
                            repaired = False
                            # A full-H tape may complete after max_new_tokens.
                            # The last request block must terminate inside its
                            # remaining budget, then use canonical EOS padding.
                            budget_ok = frame["remaining"] > tape.numel() or bool(
                                (tape[frame["remaining"] - 1 :] == grammar.stop_token_ids[0]).all().item()
                            )
                            final_repair_seconds = 0.0
                            if not budget_ok or not grammar.decoder.accepts(tape):
                                start = index * self.block_size + frame["tail"]
                                scores = logits.full_logits[start : start + tape.numel()]
                                proposal = frame.get("proposal")
                                proposal = scores.argmax(-1) if proposal is None else proposal.clone()
                                frozen = torch.zeros_like(tape, dtype=torch.bool)
                                fixed = tape.clone()
                                if frame["remaining"] <= tape.numel():
                                    fixed[frame["remaining"] - 1 :] = grammar.stop_token_ids[0]
                                    frozen[frame["remaining"] - 1 :] = True
                                output = ModelOutput(
                                    scores, proposed_tokens=proposal, candidate_mask=torch.ones_like(frozen)
                                )
                                before = frame["hook"].diagnostics() if frame["audit"] else None
                                started = perf_counter()
                                span = None
                                if frame["gpu_timing"] and tape.is_cuda:
                                    span = (
                                        torch.cuda.Event(enable_timing=True),
                                        torch.cuda.Event(enable_timing=True),
                                    )
                                    span[0].record()
                                tape.copy_(frame["hook"].finish(output, fixed, frozen))
                                if span is not None:
                                    span[1].record()
                                    frame["filter_events"].append(span)
                                final_repair_seconds = perf_counter() - started
                                frame["final_repairs"] += 1
                                repaired = True
                                if frame["audit"]:
                                    after = frame["hook"].diagnostics()
                                    _trace(
                                        {
                                            "event": "llada_public_final_repair",
                                            "request_id": frame["owner"].rid,
                                            "algorithm": POLICY_NAME,
                                            "solver": "map",
                                            "boolean_queried": after["boolean_queries"]
                                            > before["boolean_queries"],
                                            "boolean_accepted": after["boolean_passes"]
                                            > before["boolean_passes"],
                                            "witness_solved": after["witness_solves"]
                                            > before["witness_solves"],
                                        }
                                    )
                            started = perf_counter()
                            complete = grammar.decoder.commit(tape)
                            commit_seconds = perf_counter() - started
                            length = None
                            if complete:
                                stop = torch.zeros_like(tape, dtype=torch.bool)
                                for token in grammar.stop_token_ids:
                                    stop |= tape == token
                                positions = stop.nonzero(as_tuple=False)
                                if not positions.numel():
                                    raise RuntimeError("Completed grammar has no stop token")
                                length = int(positions[0, 0].item()) + 1
                            if frame["timing"]:
                                counters = frame["hook"].diagnostics()
                                records.append(
                                    {
                                        "event": "llada_public_block",
                                        "request_id": frame["owner"].rid,
                                        "algorithm": POLICY_NAME
                                        if hook_factory is None
                                        else "shared_native_baseline",
                                        "constraint_method": getattr(
                                            grammar.compiled, "constraint_method", "ours"
                                        ),
                                        "sampling_protocol": profile("llada"),
                                        "solver": "map"
                                        if hook_factory is None
                                        else "baseline_constraint_core",
                                        "semantic_loss": False,
                                        "sampler_execution": self.sampler_execution,
                                        "wire_format": grammar.compiled.output_format,
                                        "horizon": int(tape.numel()),
                                        "complete": complete,
                                        "runtime_setup_seconds": frame["setup_seconds"],
                                        "prepare_seconds": frame["prepare_seconds"],
                                        "prepare_timing_scope": "host_prepare_block",
                                        "commit_seconds": commit_seconds,
                                        "constraint_seconds": frame["constraint_seconds"]
                                        + final_repair_seconds,
                                        "constraint_runtime_host_seconds": frame["constraint_seconds"]
                                        + final_repair_seconds
                                        + commit_seconds,
                                        "constraint_timing_scope": "hook filter/final repair; host runtime also includes commit; excludes native model sampling and block setup",
                                        "timing_mode": _timing_mode(),
                                        "audit_enabled": frame["audit"],
                                        "batch_size": size,
                                        "final_repair_seconds": final_repair_seconds,
                                        "rounds": frame["rounds"],
                                        "boolean_queries": counters["boolean_queries"],
                                        "boolean_successes": counters["boolean_passes"],
                                        "boolean_misses": counters["boolean_misses"],
                                        "witness_rounds": counters["witness_solves"],
                                        "final_repairs": frame["final_repairs"],
                                        "_filter_events": frame["filter_events"],
                                        "tokenizer_setup_seconds": 0.0
                                        if grammar.compile_reported
                                        else grammar.tokenizer_seconds,
                                        "compile_seconds": 0.0
                                        if grammar.compile_reported
                                        else grammar.compile_seconds,
                                        "compile_cache_hit": grammar.grammar_stats.is_cache_hit,
                                        "diagnostics": grammar.decoder.diagnostics(),
                                    }
                                )
                                grammar.compile_reported = True
                            terminal.append((complete, length, None, repaired))
                        except Exception as exc:
                            terminal.append(
                                (
                                    False,
                                    None,
                                    _failure_wire(frame, exc, "Public DLM completion failed: "),
                                    False,
                                )
                            )
                terminal = group.broadcast_object(terminal, src=0)
                refresh = False
                for index, frame in enumerate(frames):
                    if frame is not None:
                        complete, length, failure, repaired = terminal[index]
                        if failure is not None:
                            if frame.get("error") is None:
                                _abort_frame(frame, failure)
                            next_tokens[index].fill_(frame["grammar"].stop_token_ids[0])
                            continue
                        if repaired:
                            group.broadcast(next_tokens[index], src=0)
                            refresh = True
                        frame["grammar"].complete = complete
                        if complete:
                            frame["grammar"].close()
                if refresh:
                    # A repaired final tape needs the same KV refresh as a
                    # native last-step scatter, on every tensor-parallel rank.
                    out = runner.forward(forward_batch, pp_proxy_tensors=None)
                    if forward_batch.return_step_maps:
                        out.logits_output.dllm_steps = logits.dllm_steps
                        out.logits_output.step_maps = logits.step_maps
                    logits, can_graph = out.logits_output, out.can_run_graph
                if runner.events:
                    # commit already retires each block; a final KV refresh may
                    # enqueue a later model event. Settle once at this boundary.
                    runner.events[-1][1].synchronize()
                for record in records:
                    spans = record.pop("_filter_events")
                    if not _gpu_timing_enabled():
                        record["diagnostics"]["solve_gpu_ms"] = None
                        record["diagnostics"]["solve_gpu_count"] = None
                        record["diagnostics"]["gpu_timing_measured"] = False
                    record["constraint_gpu_ms"] = (
                        sum(a.elapsed_time(b) for a, b in spans)
                        if _gpu_timing_enabled() and forward_batch.input_ids.is_cuda
                        else None
                    )
                    record.update(
                        batch_model_forward_seconds=runner.seconds,
                        batch_model_forward_gpu_ms=runner.gpu_ms(),
                        batch_model_forward_count=runner.count,
                    )
                    _trace(record)
                    _timing(record)
                for index, frame in enumerate(frames):
                    if frame is not None:
                        complete, length, _, _ = terminal[index]
                        if complete:
                            next_tokens[index] = next_tokens[index][:length]
                return (logits, next_tokens, can_graph, *extras)
            except BaseException as primary:
                for frame in frames:
                    if frame is not None:
                        try:
                            frame["grammar"].close()
                        except Exception as cleanup:
                            if hasattr(primary, "add_note"):
                                primary.add_note(f"DLM cleanup failed: {cleanup!r}")
                raise
            finally:
                self._frames = ()
                self._group = None

    Algorithm.__name__ = ALGORITHM_NAME
    return Algorithm


def register():
    # isort: off
    import pyarrow  # noqa: F401 -- Required native-library initialization before SGLang.
    from sglang.srt.constrained.base_grammar_backend import register_grammar_backend
    from sglang.srt.server_args import GRAMMAR_BACKEND_CHOICES, add_grammar_backend_choices
    from sglang.srt.dllm.algorithm import algo_name_to_cls
    # isort: on

    if BACKEND_NAME not in GRAMMAR_BACKEND_CHOICES:
        add_grammar_backend_choices([BACKEND_NAME])
    register_grammar_backend(BACKEND_NAME, build_backend_class())
    algo_name_to_cls[ALGORITHM_NAME] = build_algorithm_class()


def run_scheduler_process(*args, **kwargs):
    register()
    from sglang.srt.managers.scheduler import run_scheduler_process as run

    return run(*args, **kwargs)


def main(argv=None):
    import argparse
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--dlm-order", choices=("schema", "any"), default="any")
    parser.add_argument("--dlm-depth", type=int, default=8)
    parser.add_argument("--dlm-cpu-threads", type=int, default=4)
    parser.add_argument("--dlm-trace")
    parser.add_argument("--dlm-timing-file", help="Block-level CUDA event timing without per-round audit")
    parser.add_argument("--dlm-cache-policy", choices=("A", "B", "C"), default="B")
    parser.add_argument("--dlm-schema-cache-capacity", type=int, default=300)
    options, arguments = parser.parse_known_args(argv)
    selected_profile = profile_settings(options.dlm_order, options.dlm_depth)
    selected_cache = cache_settings(options.dlm_cache_policy, options.dlm_schema_cache_capacity)
    _configure_planner_threads(options.dlm_cpu_threads)
    reserved = {"--dllm-algorithm", "--dllm-algorithm-config", "--grammar-backend"}
    if any(arg.split("=", 1)[0] in reserved for arg in arguments):
        raise ValueError("The public DLM launcher owns its algorithm and grammar registry selection")
    os.environ.update(
        XGRAMMAR_DLM_ORDER=options.dlm_order,
        XGRAMMAR_DLM_DEPTH=str(options.dlm_depth),
        XGRAMMAR_DLM_CPU_THREADS=str(options.dlm_cpu_threads),
        FA_DECODE_COOPERATIVE_BETA_JIT="1",
    )
    if options.dlm_trace:
        os.environ["XGRAMMAR_DLM_TRACE"] = options.dlm_trace
    if options.dlm_timing_file:
        os.environ["XGRAMMAR_DLM_TIMING"] = options.dlm_timing_file
    register()
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    with tempfile.TemporaryDirectory(prefix="xgrammar-dlm-llada-") as folder:
        config = Path(folder) / "algorithm.json"
        config.write_text(
            json.dumps(
                {
                    "threshold": 0.5,
                    "edit_threshold": 0.0,
                    "max_post_edit_steps": 16,
                    "xgrammar_dlm_cache": selected_cache,
                    "xgrammar_dlm_profile": selected_profile,
                }
            )
        )
        defaults = {
            "--dtype": "bfloat16",
            "--max-running-requests": "1",
            "--context-length": "131072",
            "--mem-fraction-static": "0.8",
        }
        present = {arg.split("=", 1)[0] for arg in arguments}
        for option, value in defaults.items():
            if option not in present:
                arguments.extend((option, value))
        for option in ("--trust-remote-code", "--disable-overlap-schedule", "--skip-server-warmup"):
            if option not in present:
                arguments.append(option)
        arguments.extend(
            (
                "--dllm-algorithm",
                ALGORITHM_NAME,
                "--grammar-backend",
                BACKEND_NAME,
                "--dllm-algorithm-config",
                str(config),
            )
        )
        try:
            launch_server(prepare_server_args(arguments), run_scheduler_process_func=run_scheduler_process)
        finally:
            kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main(sys.argv[1:])
