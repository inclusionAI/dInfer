"""V9 preserves V8 MAP/reveal semantics and fuses H32 control publication.

The full-vocabulary FP32 gather/logsumexp/exp remain PyTorch operations, exactly
as in V8. CUDA fuses only the resulting short-vector selection, validation,
projection and wire publication. The previous V8 module stays untouched.
"""

from functools import cache
from time import perf_counter_ns

from .llada_telemetry import CpuTimeline, HostForwardTimer, timing_mode

MODE = "direct_solve_v9"


def _check_geometry(scores, witness, physical, frozen, wire, tail, horizon):
    import torch

    if (
        scores.ndim != 2
        or scores.shape[0] != horizon
        or scores.shape[1] < 1
        or not scores.is_floating_point()
        or physical.ndim != 1
        or physical.numel() != 32
        or physical.dtype != torch.long
        or not physical.is_contiguous()
        or horizon < 1
        or tail < 0
        or tail + horizon > 32
        or witness.shape != (horizon,)
        or witness.dtype != torch.long
        or not witness.is_contiguous()
        or witness.device != physical.device
        or frozen.shape != (horizon,)
        or frozen.dtype != torch.bool
        or not frozen.is_contiguous()
        or frozen.device != physical.device
        or wire.shape != (35,)
        or wire.dtype != torch.long
        or not wire.is_contiguous()
        or wire.device != physical.device
        or scores.device != physical.device
    ):
        raise RuntimeError("Malformed V9 MAP witness/control geometry")


def select_into_wire_reference(
    confidence,
    witness,
    physical,
    frozen,
    wire,
    *,
    tail,
    horizon,
    vocab_size,
    mask_id,
    threshold,
    stop_token_ids,
    reserved_token_ids,
):
    """Readable CPU oracle for the fused H32 control kernel, including errors."""
    import torch

    canvas = physical[tail : tail + horizon]
    status = (
        int(bool(((witness < 0) | (witness >= vocab_size)).any()))
        | (int(bool((frozen & (witness != canvas)).any())) * 2)
        | (int(bool(((canvas == mask_id) & (~torch.isfinite(confidence) | (confidence < 0))).any())) * 4)
        | (int(any(bool((witness == t).any()) for t in reserved_token_ids)) * 8)
        | (int(bool((frozen != (canvas != mask_id)).any())) * 16)
    )
    if status:
        wire[:3] = torch.tensor([status, 0, 0], dtype=wire.dtype, device=wire.device)
        wire[3:].copy_(physical)
        return
    unknown = canvas == mask_id
    selected = unknown & (confidence > threshold)
    best = confidence.masked_fill(~unknown, -torch.inf).argmax().reshape(1)
    fallback = torch.zeros_like(unknown).scatter_(0, best, True) & unknown
    selected |= fallback & ~selected.any()
    updated = torch.where(selected, witness, canvas)
    remaining = updated == mask_id
    stop = torch.zeros_like(remaining)
    witness_stop = torch.zeros_like(remaining)
    for token in stop_token_ids:
        stop |= updated == token
        witness_stop |= witness == token
    done = ~remaining.any() | (stop & (remaining.to(torch.int64).cumsum(0) == 0)).any()
    canvas.copy_(torch.where(done, witness, updated))
    frozen.copy_(canvas != mask_id)
    positions = torch.nonzero(witness_stop).flatten()
    length = int(positions[0]) + 1 if positions.numel() else 0
    wire[:3] = torch.tensor([0, int(done), length], dtype=wire.dtype, device=wire.device)
    wire[3:].copy_(physical)


def solve_into_wire(
    decoder,
    scores,
    physical,
    frozen,
    wire,
    *,
    tail,
    horizon,
    mask_id,
    reserved_token_ids,
    threshold,
    stop_token_ids,
):
    """No borrowed witness is retained beyond this round's wire synchronization."""
    import torch

    canvas = physical[tail : tail + horizon]
    decoder.arm()
    witness = decoder.solve(
        scores, reserved_token_ids, algorithm="map", fixed_tokens=canvas, fixed_mask=frozen
    )
    _check_geometry(scores, witness, physical, frozen, wire, tail, horizon)
    # Valid witnesses use the same FP32 arithmetic as V8. Clamping is solely to
    # avoid a CUDA gather assert on corrupt IDs; the fused kernel publishes the
    # original invalid-ID error without accepting any token.
    values = scores.float()
    safe_witness = witness.clamp(0, values.shape[1] - 1)
    chosen = values.gather(1, safe_witness[:, None]).squeeze(1)
    confidence = (chosen - torch.logsumexp(values, dim=-1)).exp()
    kwargs = dict(
        tail=tail,
        horizon=horizon,
        vocab_size=values.shape[1],
        mask_id=mask_id,
        threshold=threshold,
        stop_token_ids=stop_token_ids,
        reserved_token_ids=reserved_token_ids,
    )
    if physical.is_cuda:
        from .llada_select_cuda import select_into_wire

        select_into_wire(confidence, witness, physical, frozen, wire, **kwargs)
    else:
        select_into_wire_reference(confidence, witness, physical, frozen, wire, **kwargs)
    return confidence


def _host_header(wire, status, first=0, second=0):
    import torch

    wire[:3].copy_(torch.tensor([status, first, second], dtype=wire.dtype, device=wire.device))


def _control(group, wire, error=None, *, phase):
    """One small tensor broadcast on success; object transport only on failure."""
    group.broadcast(wire[:3], src=0)
    status, first, second = wire[:3].tolist()
    if status:
        detail = (
            group.broadcast_object(error, src=0) if status < 0 else "device validation code " + str(status)
        )
        raise RuntimeError("V9 " + phase + " failed: " + str(detail))
    return first, second


def _record_model(bridge, timer, owner, *, event, enabled, mode, timeline, extra=None, filter_events=None):
    if not enabled:
        return
    with timeline.span("record_build"):
        record = dict(
            event=event,
            request_id=owner.rid,
            batch_size=1,
            timing_mode=mode,
            audit_enabled=False,
            execution_mode=MODE,
            gpu_timing_measured=bool(mode == "diagnostic" and timer.device.type == "cuda"),
            gpu_timing_scope="diagnostic events; deferred until existing request completion fence",
            batch_model_forward_seconds=timer.seconds,
            batch_model_forward_gpu_ms=None,
            batch_model_forward_count=timer.count,
        )
        if extra:
            record.update(extra)
        if mode == "diagnostic" and timer.device.type == "cuda":
            record["_gpu_event_fields"] = {"batch_model_forward_gpu_ms": timer.events}
            if filter_events is not None:
                record["_gpu_event_fields"]["constraint_gpu_ms"] = filter_events
        timeline.attach(record)
    with timeline.span("record_emit"):
        bridge._timing(record)
    timeline.emitted = True


def _close_grammar(grammar, timeline, lifecycle):
    # Keep the original close location and all native fences/resource release.
    # These two clock reads also let the wall run prove cleanup precedes finish.
    lifecycle["close_called"] = True
    lifecycle["close_start_ns"] = perf_counter_ns()
    try:
        with timeline.span("grammar_close"):
            grammar.close()
        lifecycle["close_completed"] = True
    finally:
        lifecycle["close_end_ns"] = perf_counter_ns()


@cache
def build_algorithm_class():
    import torch
    from sglang.srt.dllm.algorithm.joint_threshold_indel import JointThresholdInDel

    from . import llada_sglang as bridge
    from .sampling_profile import profile

    grammar_type = bridge.build_backend_class().grammar_type

    class OptimizedDirectSolve(JointThresholdInDel):
        execution_mode = MODE
        sampler_execution = dict(
            execution_mode=MODE,
            full_step_fused=False,
            proposal="conditioned MAP Viterbi before position selection",
            confidence="original full-vocabulary probability of each Viterbi token",
            accepted_positions="persistent fixed tokens within the block",
            reveal="probability strictly above0.5; one top1 fallback",
            native_sampling=False,
            native_t2t=False,
            native_anti_loop=False,
            short_vector_execution="one CUDA selector/validation/projection/wire kernel",
            confidence_arithmetic="unchanged PyTorch FP32 gather/logsumexp/exp",
            native_post_edit=False,
            native_policy_fragments=False,
            stop="complete legal EOS prefix, or full productive block",
            rng_execution="deterministic MAP and position selection; no random draws",
        )

        def __init__(self, config):
            super().__init__(config)
            if (self.block_size, self.threshold, self.edit_threshold, self.max_post_edit_steps) != (
                32,
                0.5,
                0.0,
                16,
            ):
                raise ValueError(
                    "Direct LLaDA requires declared H32/.5 profile and unchanged legacy parameter values"
                )
            self._frames = ()
            self._group = None

        def run(self, model_runner, batch):
            entered_ns = perf_counter_ns()
            mode = timing_mode()
            if mode == "diagnostic" and not getattr(bridge._timing, "_deferred_timing_capture", False):
                raise RuntimeError("Diagnostic timing requires deferred service capture")
            enabled = model_runner.tp_group.rank_in_group == 0 and bridge._timing_enabled()
            timeline = CpuTimeline(enabled and mode == "diagnostic", started_ns=entered_ns)
            failed = False
            try:
                return self._run(model_runner, batch, mode, enabled, timeline)
            except BaseException as primary:
                failed = True
                if enabled and timeline.request_id is not None and not timeline.emitted:
                    try:
                        with timeline.span("record_emit"):
                            bridge._timing(
                                timeline.attach(
                                    dict(
                                        event="llada_public_run_error",
                                        request_id=timeline.request_id,
                                        execution_mode=MODE,
                                        timing_mode=mode,
                                        audit_enabled=False,
                                    )
                                )
                            )
                    except BaseException as timing_error:
                        if hasattr(primary, "add_note"):
                            primary.add_note("Error timing capture failed: " + repr(timing_error))
                raise
            finally:
                timeline.finish(failed=failed)

        def _run(self, model_runner, batch, mode, enabled, timeline):
            group = model_runner.tp_group
            leader = group.rank_in_group == 0
            diagnostic = enabled and mode == "diagnostic"
            with timeline.span("run_admission"):
                if int(batch.batch_size) != 1 or batch.return_step_maps:
                    raise ValueError("Direct LLaDA supports batch1 without native step maps")
                owners = bridge._request_owners(batch)
                owner = owners[0]
                timeline.request_id = owner.rid
                grammars = getattr(batch.sampling_info, "grammars", None)
                grammar = grammars[0] if grammars else None
                if grammar is not None and not isinstance(grammar, grammar_type):
                    raise ValueError("Direct LLaDA received a foreign grammar")
                runner = HostForwardTimer(model_runner, batch.input_ids.device, diagnostic, timeline)
                prefill = not bool((batch.input_ids == self.mask_id).any().item())
            if prefill:
                timeline.run["kind"] = "prefill"
                out = runner.forward(batch, pp_proxy_tensors=None)
                if grammar is not None:
                    _record_model(
                        bridge,
                        runner,
                        owner,
                        event="llada_public_prefill",
                        enabled=enabled,
                        mode=mode,
                        timeline=timeline,
                        extra=dict(timing_scope="direct mode pure prefill; shared model forward"),
                    )
                return out.logits_output, [], out.can_run_graph
            timeline.run["kind"] = "decode"
            with timeline.span("block", category="container"):
                return self._decode_block(
                    model_runner,
                    batch,
                    mode,
                    enabled,
                    timeline,
                    group,
                    leader,
                    owner,
                    grammar,
                    runner,
                    diagnostic,
                )

        def _decode_block(
            self,
            model_runner,
            batch,
            mode,
            enabled,
            timeline,
            group,
            leader,
            owner,
            grammar,
            runner,
            diagnostic,
        ):
            with timeline.span("block_admission"):
                if grammar is None:
                    raise ValueError("Direct masked generation requires an admitted saved grammar")
                if batch.input_ids.ndim != 1 or batch.input_ids.numel() != self.block_size:
                    raise ValueError("Direct LLaDA requires one physical H32 canvas")
                grammar.bind_owner(owner)
                self._group = group
                physical = batch.input_ids
                tail = int((physical != self.mask_id).sum().item())
                if not torch.equal(
                    physical != self.mask_id, torch.arange(self.block_size, device=physical.device) < tail
                ):
                    raise ValueError("Direct initial canvas must have a contiguous prompt prefix")
                remaining = int(owner.sampling_params.max_new_tokens) - len(owner.output_ids)
                horizon = min(self.block_size - tail, remaining)
                require_complete = remaining <= self.block_size - tail
                setup_seconds = prepare_seconds = constraint_seconds = commit_seconds = 0.0
                filter_events, rounds = [], 0
                error = None
                wire = torch.empty(self.block_size + 3, dtype=torch.long, device=physical.device)
                frozen = (
                    torch.zeros(horizon, dtype=torch.bool, device=physical.device) if horizon > 0 else None
                )
                lifecycle = dict(
                    owner_created=False,
                    commit_called=False,
                    close_called=False,
                    close_completed=False,
                    close_start_ns=None,
                    close_end_ns=None,
                )
            try:
                if leader:
                    try:
                        with timeline.span("prepare_validation"):
                            if horizon < 1:
                                raise ValueError("Direct request has no remaining generation budget")
                            if float(batch.sampling_info.temperatures[0].item()) != 0.0:
                                raise ValueError("Direct MAP mode currently requires temperature0")
                        if grammar.decoder is None:
                            with timeline.span("block_setup"):
                                started = perf_counter_ns()
                                grammar.decoder = grammar.compiled.new_decoder(
                                    horizon_capacity=self.block_size,
                                    device=physical.device,
                                    timing=diagnostic,
                                )
                                setup_seconds = (perf_counter_ns() - started) / 1e9
                                lifecycle["owner_created"] = True
                        with timeline.span("prepare"):
                            started = perf_counter_ns()
                            grammar.decoder.prepare_block(horizon, require_complete=require_complete)
                            prepare_seconds = (perf_counter_ns() - started) / 1e9
                    except Exception as exc:
                        error = repr(exc)
                with timeline.span("tp_prepare_control"):
                    if leader:
                        _host_header(wire, -1 if error is not None else 0)
                    _control(group, wire, error, phase="block preparation")
                # Suffix beyond the remaining request budget is never emitted.
                with timeline.span("budget_suffix_write"):
                    physical[tail + horizon :] = grammar.stop_token_ids[0]
                for unused in range(horizon):
                    out = runner.forward(batch, pp_proxy_tensors=None)
                    step_error = None
                    if leader:
                        try:
                            with timeline.span("solve_selection_host"):
                                scores = out.logits_output.full_logits[tail : tail + horizon]
                                started = perf_counter_ns()
                                pair = None
                                if diagnostic and physical.is_cuda:
                                    pair = (
                                        torch.cuda.Event(enable_timing=True),
                                        torch.cuda.Event(enable_timing=True),
                                    )
                                    pair[0].record()
                                solve_into_wire(
                                    grammar.decoder,
                                    scores,
                                    physical,
                                    frozen,
                                    wire,
                                    tail=tail,
                                    horizon=horizon,
                                    mask_id=self.mask_id,
                                    reserved_token_ids=(
                                        self.mask_id,
                                        self.delete_token_id,
                                        self.split_token_id,
                                    ),
                                    threshold=self.threshold,
                                    stop_token_ids=grammar.stop_token_ids,
                                )
                                if pair is not None:
                                    pair[1].record()
                                    filter_events.append(pair)
                                constraint_seconds += (perf_counter_ns() - started) / 1e9
                                rounds += 1
                        except Exception as exc:
                            step_error = repr(exc)
                            wire.zero_()
                            wire[0] = -1
                    with timeline.span("tp_round_wire"):
                        group.broadcast(wire, src=0)
                        failed, done_flag, stop_length = wire[:3].tolist()
                        if failed:
                            detail = (
                                group.broadcast_object(step_error, src=0)
                                if failed < 0
                                else "device validation code " + str(failed)
                            )
                            raise RuntimeError("V9 MAP/selection failed: " + str(detail))
                        if not leader:
                            physical.copy_(wire[3:])
                    if done_flag:
                        break
                else:
                    raise RuntimeError("Direct top1 progress invariant exhausted the block horizon")
                # All ranks refresh the model KV after the final token mutation.
                out = runner.forward(batch, pp_proxy_tensors=None)
                complete = False
                length = horizon
                diagnostics = None
                terminal_error = None
                if leader:
                    try:
                        with timeline.span("commit"):
                            started = perf_counter_ns()
                            tape = physical[tail : tail + horizon]
                            lifecycle["commit_called"] = True
                            complete = grammar.decoder.commit(tape)
                            commit_seconds = (perf_counter_ns() - started) / 1e9
                        with timeline.span("commit_validation"):
                            if complete:
                                if stop_length == 0:
                                    raise RuntimeError("Direct complete block has no real EOS")
                                length = stop_length
                            elif stop_length != 0 or require_complete:
                                raise RuntimeError("Direct budget/EOS boundary did not complete the grammar")
                        with timeline.span("diagnostics"):
                            diagnostics = grammar.decoder.diagnostics()
                            if not diagnostic or not physical.is_cuda:
                                diagnostics["solve_gpu_ms"] = None
                                diagnostics["solve_gpu_count"] = None
                            diagnostics["gpu_timing_measured"] = bool(diagnostic and physical.is_cuda)
                            diagnostics["gpu_timing_scope"] = (
                                "backend solve events read after existing commit fence; absent in wall mode"
                            )
                        if complete:
                            _close_grammar(grammar, timeline, lifecycle)
                    except Exception as exc:
                        terminal_error = repr(exc)
                with timeline.span("tp_terminal_control"):
                    if leader:
                        _host_header(wire, -1 if terminal_error is not None else 0, int(complete), length)
                    complete, length = _control(group, wire, terminal_error, phase="commit/cleanup")
                    complete = bool(complete)
                    grammar.complete = complete
                if enabled:
                    with timeline.span("record_extra_build"):
                        extra = dict(
                            algorithm=MODE,
                            constraint_method="ours",
                            sampling_protocol=profile("llada"),
                            solver="map",
                            semantic_loss=False,
                            sampler_execution=self.sampler_execution,
                            wire_format=grammar.compiled.output_format,
                            horizon=horizon,
                            complete=complete,
                            runtime_setup_seconds=setup_seconds,
                            prepare_seconds=prepare_seconds,
                            prepare_timing_scope="direct decoder prepare block",
                            commit_seconds=commit_seconds,
                            constraint_seconds=constraint_seconds,
                            constraint_runtime_host_seconds=constraint_seconds + commit_seconds,
                            constraint_timing_scope="MAP solve and legal-token confidence/reveal; commit host separate",
                            constraint_gpu_ms=None,
                            rounds=rounds,
                            boolean_queries=0,
                            boolean_successes=0,
                            boolean_misses=0,
                            witness_rounds=rounds,
                            final_repairs=0,
                            final_repair_seconds=0.0,
                            tokenizer_setup_seconds=0.0
                            if grammar.compile_reported
                            else grammar.tokenizer_seconds,
                            compile_seconds=0.0 if grammar.compile_reported else grammar.compile_seconds,
                            compile_cache_hit=grammar.grammar_stats.is_cache_hit,
                            diagnostics=diagnostics,
                            lifecycle=lifecycle,
                            direct_native_edit_policy="disabled; accepted generation tokens remain frozen",
                            direct_round_bound=horizon,
                            direct_require_complete=require_complete,
                        )
                    _record_model(
                        bridge,
                        runner,
                        owner,
                        event="llada_public_block",
                        enabled=True,
                        mode=mode,
                        timeline=timeline,
                        extra=extra,
                        filter_events=filter_events,
                    )
                    grammar.compile_reported = True
                with timeline.span("output_clone"):
                    returned = physical[tail : tail + length].clone()
                return out.logits_output, [returned], out.can_run_graph
            except BaseException as primary:
                owner.set_finish_with_abort("Direct LLaDA failed: " + str(primary))
                try:
                    _close_grammar(grammar, timeline, lifecycle)
                except BaseException as cleanup:
                    if hasattr(primary, "add_note"):
                        primary.add_note("Direct decoder cleanup failed: " + repr(cleanup))
                if leader:
                    bridge._trace(
                        dict(
                            event="llada_public_error",
                            request_id=owner.rid,
                            execution_mode=MODE,
                            error=str(primary),
                        )
                    )
                raise
            finally:
                with timeline.span("algorithm_state_reset"):
                    self._group = None
                    self._frames = ()

    OptimizedDirectSolve.__name__ = bridge.ALGORITHM_NAME
    return OptimizedDirectSolve
