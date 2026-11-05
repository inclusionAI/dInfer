"""Opt-in V8 LLaDA: legal MAP tape first, then confidence-based reveal.

Accepted generation positions are immutable within the block. The old native
M2T/T2T, anti-loop and post-edit schedule belongs to llada_sglang's default mode;
this controller deliberately does not execute that schedule or sample_logits.
"""

from functools import cache
from time import perf_counter

MODE = "direct_solve_v8"


def select_legal_positions(scores, witness, canvas, *, mask_id, threshold):
    """Use *witness-token* probability under the original full model logits.

    No grammar-normalized one-hot confidence or original argmax confidence is
    substituted. The MAP proposal itself is deterministic; sampling here means
    choosing which still-masked positions to reveal. One top-scoring legal
    position is revealed when no position exceeds the threshold.
    """
    import torch

    if scores.ndim != 2 or witness.shape != canvas.shape or scores.shape[0] != canvas.numel():
        raise ValueError("Direct legal proposal geometry differs from its canvas")
    values = scores.float()
    chosen = values.gather(1, witness[:, None]).squeeze(1)
    confidence = (chosen - torch.logsumexp(values, dim=-1)).exp()
    unknown = canvas == mask_id
    selected = unknown & (confidence > threshold)
    best = confidence.masked_fill(~unknown, -torch.inf).argmax().reshape(1)
    fallback = torch.zeros_like(unknown).scatter_(0, best, True) & unknown
    selected = selected | (fallback & ~selected.any())
    return torch.where(selected, witness, canvas), selected, confidence


def solve_round(decoder, scores, canvas, *, mask_id, reserved_token_ids, threshold, stop_token_ids=()):
    """Condition accepted tokens, solve a complete MAP witness, then reveal."""
    import torch

    frozen = canvas != mask_id
    decoder.arm()
    witness = decoder.solve(
        scores, reserved_token_ids, algorithm="map", fixed_tokens=canvas, fixed_mask=frozen
    ).clone()
    if witness.dtype != torch.long or witness.device != canvas.device or witness.shape != canvas.shape:
        raise RuntimeError("Direct MAP solver returned malformed witness")
    updated, selected, confidence = select_legal_positions(
        scores, witness, canvas, mask_id=mask_id, threshold=threshold
    )
    remaining = updated == mask_id
    stop = torch.zeros_like(remaining)
    for token in stop_token_ids:
        stop |= updated == token
    # Once an actual legal EOS has been revealed after a complete prefix, the
    # same witness supplies only its canonical suffix padding. No synthetic EOS.
    legal_eos_prefix = (stop & (remaining.to(torch.int64).cumsum(0) == 0)).any()
    done = ~remaining.any() | legal_eos_prefix
    updated = torch.where(done, witness, updated)
    return updated, done, selected, confidence


def _record_model(bridge, timer, owner, *, event, timing, extra=None):
    if not timing:
        return
    if timer.events:
        timer.events[-1][1].synchronize()
    record = dict(
        event=event,
        request_id=owner.rid,
        batch_size=1,
        timing_mode="events",
        audit_enabled=False,
        execution_mode=MODE,
        batch_model_forward_seconds=timer.seconds,
        batch_model_forward_gpu_ms=timer.gpu_ms(),
        batch_model_forward_count=timer.count,
    )
    if extra:
        record.update(extra)
    bridge._timing(record)


@cache
def build_algorithm_class():
    import torch
    from sglang.srt.dllm.algorithm.joint_threshold_indel import JointThresholdInDel

    from . import llada_sglang as bridge
    from .sampling_profile import profile

    grammar_type = bridge.build_backend_class().grammar_type

    class DirectSolve(JointThresholdInDel):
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
            group = model_runner.tp_group
            leader = group.rank_in_group == 0
            if int(batch.batch_size) != 1 or batch.return_step_maps:
                raise ValueError("Direct LLaDA supports batch1 without native step maps")
            owners = bridge._request_owners(batch)
            owner = owners[0]
            grammars = getattr(batch.sampling_info, "grammars", None)
            grammar = grammars[0] if grammars else None
            if grammar is not None and not isinstance(grammar, grammar_type):
                raise ValueError("Direct LLaDA received a foreign grammar")
            timing = leader and bridge._timing_enabled()
            runner = bridge._ForwardTimer(model_runner, batch.input_ids.device, timing)
            if not bool((batch.input_ids == self.mask_id).any().item()):
                out = runner.forward(batch, pp_proxy_tensors=None)
                if grammar is not None:
                    _record_model(
                        bridge,
                        runner,
                        owner,
                        event="llada_public_prefill",
                        timing=timing,
                        extra=dict(timing_scope="direct mode pure prefill; shared model forward"),
                    )
                return out.logits_output, [], out.can_run_graph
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
            try:
                if leader:
                    try:
                        if horizon < 1:
                            raise ValueError("Direct request has no remaining generation budget")
                        if float(batch.sampling_info.temperatures[0].item()) != 0.0:
                            raise ValueError("Direct MAP mode currently requires temperature0")
                        if grammar.decoder is None:
                            started = perf_counter()
                            grammar.decoder = grammar.compiled.new_decoder(
                                horizon_capacity=self.block_size, device=physical.device, timing=timing
                            )
                            setup_seconds = perf_counter() - started
                        started = perf_counter()
                        grammar.decoder.prepare_block(horizon, require_complete=require_complete)
                        prepare_seconds = perf_counter() - started
                    except Exception as exc:
                        error = repr(exc)
                error = group.broadcast_object(error, src=0)
                if error is not None:
                    raise RuntimeError("Direct block preparation failed: " + error)
                # Suffix beyond the remaining request budget is never emitted.
                physical[tail + horizon :] = grammar.stop_token_ids[0]
                wire = torch.empty(self.block_size + 2, dtype=torch.long, device=physical.device)
                for unused in range(horizon):
                    out = runner.forward(batch, pp_proxy_tensors=None)
                    step_error = None
                    if leader:
                        try:
                            scores = out.logits_output.full_logits[tail : tail + horizon]
                            started = perf_counter()
                            span = None
                            if timing and physical.is_cuda:
                                span = (
                                    torch.cuda.Event(enable_timing=True),
                                    torch.cuda.Event(enable_timing=True),
                                )
                                span[0].record()
                            updated, done, _, _ = solve_round(
                                grammar.decoder,
                                scores,
                                physical[tail : tail + horizon],
                                mask_id=self.mask_id,
                                reserved_token_ids=(self.mask_id, self.delete_token_id, self.split_token_id),
                                threshold=self.threshold,
                                stop_token_ids=grammar.stop_token_ids,
                            )
                            physical[tail : tail + horizon].copy_(updated)
                            if span is not None:
                                span[1].record()
                                filter_events.append(span)
                            constraint_seconds += perf_counter() - started
                            wire[0] = 0
                            wire[1] = done
                            wire[2:].copy_(physical)
                            rounds += 1
                        except Exception as exc:
                            step_error = repr(exc)
                            wire.zero_()
                            wire[0] = 1
                    group.broadcast(wire, src=0)
                    failed, done_flag = wire[:2].tolist()
                    if failed:
                        detail = group.broadcast_object(step_error, src=0)
                        raise RuntimeError("Direct MAP/selection failed: " + str(detail))
                    if not leader:
                        physical.copy_(wire[2:])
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
                        started = perf_counter()
                        tape = physical[tail : tail + horizon]
                        complete = grammar.decoder.commit(tape)
                        commit_seconds = perf_counter() - started
                        tokens = tape.tolist()
                        stop_at = next((i for i, t in enumerate(tokens) if t in grammar.stop_token_ids), None)
                        if complete:
                            if stop_at is None:
                                raise RuntimeError("Direct complete block has no real EOS")
                            length = stop_at + 1
                        elif stop_at is not None or require_complete:
                            raise RuntimeError("Direct budget/EOS boundary did not complete the grammar")
                        diagnostics = grammar.decoder.diagnostics()
                        if complete:
                            grammar.close()
                    except Exception as exc:
                        terminal_error = repr(exc)
                complete, length, terminal_error = group.broadcast_object(
                    (complete, length, terminal_error), src=0
                )
                if terminal_error is not None:
                    raise RuntimeError("Direct commit/cleanup failed: " + terminal_error)
                grammar.complete = complete
                if timing:
                    if runner.events:
                        runner.events[-1][1].synchronize()
                    _record_model(
                        bridge,
                        runner,
                        owner,
                        event="llada_public_block",
                        timing=True,
                        extra=dict(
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
                            constraint_gpu_ms=sum(a.elapsed_time(b) for a, b in filter_events)
                            if physical.is_cuda
                            else None,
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
                            direct_native_edit_policy="disabled; accepted generation tokens remain frozen",
                            direct_round_bound=horizon,
                            direct_require_complete=require_complete,
                        ),
                    )
                    grammar.compile_reported = True
                return out.logits_output, [physical[tail : tail + length].clone()], out.can_run_graph
            except BaseException as primary:
                owner.set_finish_with_abort("Direct LLaDA failed: " + str(primary))
                try:
                    grammar.close()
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
                self._group = None
                self._frames = ()

    DirectSolve.__name__ = bridge.ALGORITHM_NAME
    return DirectSolve
