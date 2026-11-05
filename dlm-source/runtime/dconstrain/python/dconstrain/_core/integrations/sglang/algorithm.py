"""SGLang scheduling, model tensor translation and collective transport.

All compiler, graph, workspace, RNG and receipt state belongs to the LLaDA
request/block subsystem. The host retains model forwards and enqueue timing.
"""
from __future__ import annotations
import logging
import os
import sys
from dataclasses import dataclass
from functools import cache
from typing import Any
from ...protocols.kimi.descriptor import KIMI_CONTROL_TOKEN_ID_BY_LITERAL, ROLE_END
from .backend import KimiGrammarHandle
from .config import LLaDABlockPolicy
from .sampling import sample_native_parallel_proposals
from llada_runtime.policy import enabled
from llada_runtime.pipeline import wrap_after_forward
from llada_runtime.policy import enabled as _pipeline_enabled
from .telemetry import SGLangExperimentTelemetry
LOGGER = logging.getLogger(__name__)
_SAMPLING_SEED_PARAMETER = "fa_decode_sampling_seed"
_TP_BLOCK_COMMIT_COMPLETE_BIT = 1 << 0
_TP_BLOCK_COMMIT_NO_ROLE_END_BIT = 1 << 1
_TP_BLOCK_COMMIT_TERMINAL_PRESENT_BIT = 1 << 2
_TP_BLOCK_COMMIT_TERMINAL_LENGTH_SHIFT = 3
_TP_BLOCK_COMMIT_ROLE_SPAN_BIT = 1 << 61

def _install_native_planner_graph_release(model_runner: Any) -> bool:
    """Install the one-shot native notify on an already captured runner."""

    from .cuda_graph_release import install_cuda_graph_replay_release

    candidates = [model_runner]
    for owner_name in ("cuda_graph_runner", "graph_runner"):
        candidate = getattr(model_runner, owner_name, None)
        if candidate is not None:
            candidates.append(candidate)
    nested = getattr(model_runner, "model_runner", None)
    if nested is not None:
        candidates.append(nested)
        for owner_name in ("cuda_graph_runner", "graph_runner"):
            candidate = getattr(nested, owner_name, None)
            if candidate is not None:
                candidates.append(candidate)
    seen: set[int] = set()
    for candidate in candidates:
        identity = id(candidate)
        if identity in seen:
            continue
        seen.add(identity)
        graphs = getattr(candidate, "graphs", None)
        if isinstance(graphs, dict) and graphs:
            install_cuda_graph_replay_release(candidate)
            return True
    return False


def _native_planner_singleton_batch(grammars: tuple[Any, ...]) -> bool:
    """A one-slot replay notification may serve exactly one live grammar."""

    return sum(grammar is not None and grammar.enabled for grammar in grammars) == 1


def _tokens_through_first_eos(
    tokens: Any,
    *,
    complete: bool,
    eos_token_id: int,
    role_end_token_id: int,
) -> Any:
    """Expose a completed Kimi block through its actual EOS."""

    if not complete:
        return tokens
    positions = (tokens == eos_token_id).nonzero(as_tuple=False)
    if positions.numel() == 0:
        raise RuntimeError("completed grammar block has no EOS token")
    terminal = tokens[: int(positions[0, 0].item()) + 1]
    return terminal[terminal != role_end_token_id]


def _pack_tp_block_commit_flags(
    flags: int,
    tokens: Any,
    *,
    eos_token_id: int,
) -> Any:
    """Pack completed-block terminal length without observing CUDA on host."""

    if not flags & _TP_BLOCK_COMMIT_COMPLETE_BIT:
        return tokens.new_tensor(flags, dtype=tokens.dtype)
    terminal_mask = tokens == eos_token_id
    terminal_length = terminal_mask.to(dtype=tokens.dtype).argmax() + 1
    return (
        tokens.new_tensor(flags, dtype=tokens.dtype)
        | (
            terminal_mask.any().to(dtype=tokens.dtype)
            * _TP_BLOCK_COMMIT_TERMINAL_PRESENT_BIT
        )
        | (terminal_length << _TP_BLOCK_COMMIT_TERMINAL_LENGTH_SHIFT)
    )


def _tokens_through_packed_terminal(
    tokens: Any,
    *,
    packed_flags: int,
    role_end_token_id: int,
) -> Any:
    """Expose a completed block using the terminal length carried by TP0."""

    if not packed_flags & _TP_BLOCK_COMMIT_COMPLETE_BIT:
        return tokens
    if not packed_flags & _TP_BLOCK_COMMIT_TERMINAL_PRESENT_BIT:
        raise RuntimeError("completed grammar block has no EOS token")
    terminal_length = packed_flags >> _TP_BLOCK_COMMIT_TERMINAL_LENGTH_SHIFT
    if packed_flags & _TP_BLOCK_COMMIT_ROLE_SPAN_BIT:
        terminal_length &= 65535
        first = (packed_flags >> 19) & 65535
        count = (packed_flags >> 35) & 65535
        terminal = tokens[:terminal_length]
        if first == 0:
            return terminal[count:]
        if first + count == terminal_length:
            return terminal[:first]
        import torch
        return torch.cat((terminal[:first], terminal[first + count:]))
    terminal = tokens[:terminal_length]
    if packed_flags & _TP_BLOCK_COMMIT_NO_ROLE_END_BIT:
        return terminal
    return terminal[terminal != role_end_token_id]


def _native_terminal(tokens: Any, *, eos_token_id: int, role_end_token_id: int) -> bool:
    return bool(
        (tokens == eos_token_id).any().item()
        or (tokens == role_end_token_id).any().item()
    )


def _request_sampling_seed(sampling: Any, index: int) -> int | None:
    seeds = getattr(sampling, "sampling_seed", None)
    if seeds is not None:
        return int(seeds[index].item())
    params = getattr(sampling, "custom_params", None)
    if params is None or params[index] is None:
        return None
    value = params[index].get(_SAMPLING_SEED_PARAMETER)
    return None if value is None else int(value)


@dataclass(frozen=True, slots=True)
class _SamplingScalars:
    """Request sampling values copied off device once per constraint block."""

    temperature: float
    top_k: int | None
    top_p: float | None
    seed: int | None


def _sampling_scalars(sampling: Any, index: int) -> _SamplingScalars:
    top_k = sampling.top_ks[index] if sampling.top_ks is not None else None
    top_p = sampling.top_ps[index] if sampling.top_ps is not None else None
    return _SamplingScalars(
        temperature=float(sampling.temperatures[index].reshape(-1)[0].item()),
        top_k=None if top_k is None else int(top_k.item()),
        top_p=None if top_p is None else float(top_p.item()),
        seed=_request_sampling_seed(sampling, index),
    )


def _block_sampling_scalars(
    sampling: Any,
    index: int,
    *,
    leader: bool,
) -> _SamplingScalars | None:
    """Read leader sampling values; followers consume its decision packet."""
    if leader:
        return _sampling_scalars(sampling, index)
    return None


def _standard_sglang_logits_geometry(model_runner):
    """The standard LogitsProcessor ABI returns full FP32 vocabulary rows.

    _get_logits either copies to a float32 logits buffer or ends in .float().
    Unknown/custom processors keep the original actual-logits lazy path.
    Model parameter dtype is deliberately not used as an output declaration.
    """
    import torch

    try:
        from sglang.srt.layers.logits_processor import LogitsProcessor
    except ImportError:
        return None
    processor = getattr(getattr(model_runner, "model", None), "logits_processor", None)
    if type(processor) is not LogitsProcessor or not processor.return_full_logits:
        return None
    vocabulary = processor.config.vocab_size
    if type(vocabulary) is not int or vocabulary <= 0:
        return None
    return vocabulary, torch.float32


def _dllm_generation(forward_batch: Any, *, mask_id: int) -> bool:
    """Use the scheduler mode for decode; scan only prefill/unknown inputs."""

    forward_mode = getattr(forward_batch, "forward_mode", None)
    is_prefill = getattr(forward_mode, "is_dllm_prefill", None)
    if callable(is_prefill) and is_prefill() is False:
        # A mask-free decode refresh is still a generation round. SGLang's
        # ForwardMode is authoritative here and avoids a CUDA scalar sync.
        return True
    return bool((forward_batch.input_ids == mask_id).any().item())


def _scheduler_prompt_tail_lens(
    forward_batch: Any,
    *,
    batch_size: int,
    block_size: int,
) -> tuple[int, ...] | None:
    """Return scheduler-owned prompt tails, or None for exact tensor fallback."""

    values = getattr(forward_batch, "dllm_block_prompt_tail_lens", None)
    if not isinstance(values, (list, tuple)) or len(values) != batch_size:
        return None
    extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if extend_lens is not None and len(extend_lens) != batch_size:
        return None
    result: list[int] = []
    for index, value in enumerate(values):
        if type(value) is not int or not 0 <= value <= block_size:
            return None
        tail = value
        if extend_lens is not None:
            extend = extend_lens[index]
            if type(extend) is not int or extend < 0:
                return None
            if extend > block_size:
                tail = 0
        result.append(tail)
    return tuple(result)


def _prompt_tail_len(
    tokens: Any,
    *,
    index: int,
    scheduler_tail_lens: tuple[int, ...] | None,
    mask_id: int,
) -> int:
    if scheduler_tail_lens is not None:
        return scheduler_tail_lens[index]
    return int((tokens != mask_id).sum().item())


class _ForwardTelemetryProxy:
    """Time native SGLang forwards without taking ownership of inference."""

    __slots__ = ("_generation", "_keys", "_runner", "_telemetry")

    def __init__(
        self,
        runner: Any,
        telemetry: SGLangExperimentTelemetry,
        keys: tuple[int, ...],
        *,
        generation: bool,
    ) -> None:
        self._runner = runner
        self._telemetry = telemetry
        self._keys = keys
        self._generation = generation

    def __getattr__(self, name: str) -> Any:
        return getattr(self._runner, name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self._telemetry.call_forward(
            self._keys,
            lambda: self._runner.forward(*args, **kwargs),
            generation=self._generation,
        )


def _broadcast_tp_block_commit_outcome(
    tp_group: Any,
    wire: Any,
    *,
    leader_error: Exception | None,
) -> tuple[int, ...]:
    """Broadcast all per-request block-commit flags in one collective.

    Each request scalar packs ``complete`` in bit 0, ``auto_prefix`` in bit 1,
    terminal presence in bit 2, and the terminal length in the remaining high
    bits.  The final scalar is the TP0 error sentinel.  Reading the complete
    wire once also avoids a separate per-rank EOS scan synchronization after
    every completed block.
    """

    if wire.ndim != 1 or int(wire.numel()) < 1:
        raise ValueError("block-commit outcome wire must be a non-empty vector")
    if tp_group.world_size > 1:
        tp_group.broadcast(wire, src=0)
    values = tuple(int(value) for value in wire.tolist())
    if values[-1]:
        raise RuntimeError(
            "constraint block commit failed on TP0; see the TP0 traceback"
        ) from leader_error
    return values[:-1]


@cache
def build_native_algorithm_class(base_algorithm=None) -> type:
    """Add measurement only; all decode policy remains native SGLang."""

    from sglang.srt.dllm.algorithm.joint_threshold_indel import JointThresholdInDel

    class FaDecodeNativeSGLang(base_algorithm or JointThresholdInDel):
        def __init__(self, config: Any) -> None:
            super().__init__(config)
            self.telemetry = SGLangExperimentTelemetry.from_environment()

        def run(self, model_runner: Any, forward_batch: Any) -> Any:
            telemetry = (
                self.telemetry
                if model_runner.tp_group.rank_in_group == 0
                else SGLangExperimentTelemetry(None)
            )
            request_keys = telemetry.request_keys(forward_batch)
            batch_size = int(forward_batch.batch_size)
            generation = _dllm_generation(forward_batch, mask_id=self.mask_id)
            prompt_tail_lens = _scheduler_prompt_tail_lens(
                forward_batch,
                batch_size=batch_size,
                block_size=self.block_size,
            )
            grammars = getattr(forward_batch.sampling_info, "grammars", None)
            if grammars is None:
                grammars = (None,) * batch_size
            try:
                request_owners = (
                    telemetry.request_owners(forward_batch) if telemetry.enabled else ()
                )
                for index, grammar in enumerate(grammars):
                    telemetry.begin_request(
                        request_keys[index],
                        grammar=None,
                        algorithm="native",
                        structural_mode="native",
                        delete_action_allowed=True,
                        insert_action_allowed=True,
                        t2t_action_allowed=True,
                        auto_prefix_mode="native",
                        reset=not generation,
                        owner=request_owners[index] if telemetry.enabled else None,
                        trace_scope=(
                            "request" if telemetry.enabled and request_owners[index] is not None
                            else "block"
                        ),
                    )
                    if generation:
                        start = index * self.block_size
                        block = forward_batch.input_ids[start : start + self.block_size]
                        prompt_tail_len = _prompt_tail_len(
                            block,
                            index=index,
                            scheduler_tail_lens=prompt_tail_lens,
                            mask_id=self.mask_id,
                        )
                        telemetry.begin_block(
                            request_keys[index],
                            self.block_size - prompt_tail_len,
                        )
                result = super().run(
                    _ForwardTelemetryProxy(
                        model_runner,
                        telemetry,
                        request_keys,
                        generation=generation,
                    ),
                    forward_batch,
                )
                if not generation:
                    return result
                next_token_ids = result[1]
                for index, tokens in enumerate(next_token_ids):
                    grammar = grammars[index]
                    eos_token_id = (
                        grammar.eos_token_id if grammar is not None else None
                    )
                    if eos_token_id is None:
                        terminal = False
                    else:
                        terminal = _native_terminal(
                            tokens,
                            eos_token_id=eos_token_id,
                            role_end_token_id=KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ROLE_END],
                        )
                        grammar.mark_complete(terminal)
                    telemetry.finish_block(
                        request_keys[index],
                        semantic_tokens=int(tokens.numel()),
                        terminal=terminal,
                    )
                return result
            finally:
                if telemetry.enabled:
                    telemetry.end_run(request_keys, error=sys.exc_info()[1])

    FaDecodeNativeSGLang.__name__ = "FaDecodeNativeSGLang"
    return FaDecodeNativeSGLang


@dataclass(slots=True)
class _ScheduledConstraintBlock:
    grammar: KimiGrammarHandle
    request_key: int
    prompt_tail_len: int
    runtime: Any
    sampling_scalars: Any
    wire: Any = None


@cache
def build_algorithm_class(base_algorithm=None) -> type:
    import torch
    from sglang.srt.dllm.algorithm.joint_threshold_indel import JointThresholdInDel, StepResult
    from sglang.srt.dllm.algorithm.sampling import sample_logits, top_k_logits, top_p_logits

    class FaDecodeResearchV1(base_algorithm or JointThresholdInDel):
        """Schedule opaque constrained blocks inside the native InDel loop."""
        def __init__(self, config):
            super().__init__(config)
            self.settings = LLaDABlockPolicy.from_mapping(config.algorithm_config)
            self.telemetry = SGLangExperimentTelemetry.from_environment()
            self._disabled_telemetry = SGLangExperimentTelemetry(None)
            self._constraint_blocks = ()
            self._tp_group = None
            self._tp_leader = True
            self._native_graph_release_installed = False
            self._native_graph_release_runner_id = None

        def _release_constraint_blocks(self, blocks):
            active = sys.exc_info()[1]
            errors, retained = [], []
            for block in blocks:
                if block is None:
                    continue
                try:
                    if not block.runtime.close():
                        retained.append(block)
                except BaseException as error:
                    errors.append(error)
                    retained.append(block)
            self._constraint_blocks = tuple(retained)
            self._tp_group = None
            if errors:
                primary = active if active is not None else errors.pop(0)
                for error in errors:
                    if hasattr(primary, "add_note"):
                        primary.add_note(f"Additional BLOCK cleanup failure: {error!r}")
                if active is None:
                    raise primary

        def run(self, model_runner, forward_batch):
            if self._constraint_blocks:
                self._release_constraint_blocks(self._constraint_blocks)
            batch_size = int(forward_batch.batch_size)
            grammars = getattr(forward_batch.sampling_info, "grammars", None)
            if grammars is None:
                grammars = (None,) * batch_size
            if len(grammars) != batch_size:
                raise RuntimeError("SGLang grammar batch does not match request batch")
            if any(g is not None and not isinstance(g, KimiGrammarHandle) for g in grammars):
                raise RuntimeError("research InDel hook received a foreign grammar")
            self._tp_group = model_runner.tp_group
            self._tp_leader = self._tp_group.rank_in_group == 0
            telemetry = self.telemetry if self._tp_leader else self._disabled_telemetry
            keys = telemetry.request_keys(forward_batch)
            generation = _dllm_generation(forward_batch, mask_id=self.mask_id)
            prompt_tails = _scheduler_prompt_tail_lens(forward_batch,
                batch_size=batch_size, block_size=self.block_size)
            active = tuple(g for g in grammars if g is not None and g.enabled)
            if self._tp_leader:
                for grammar in active:
                    grammar.request.prepare_device(forward_batch.input_ids.device)
            graph_ready = False
            if any(g.request.needs_graph_enqueue_notification for g in active):
                identity = id(model_runner)
                if self._native_graph_release_installed and self._native_graph_release_runner_id == identity:
                    graph_ready = True
                else:
                    graph_ready = _install_native_planner_graph_release(model_runner)
                    if graph_ready:
                        self._native_graph_release_runner_id = identity
            self._native_graph_release_installed = graph_ready
            blocks = []
            try:
                owners = telemetry.request_owners(forward_batch) if telemetry.enabled else ()
                for index, grammar in enumerate(grammars):
                    enabled = grammar is not None and grammar.enabled
                    decoding = self.settings.decoding
                    telemetry.begin_request(keys[index], grammar=grammar if enabled else None,
                        algorithm=decoding.algorithm.value if enabled else "native",
                        structural_mode=decoding.structural.mode_id if enabled else "native",
                        delete_action_allowed=decoding.structural.allow_delete if enabled else True,
                        insert_action_allowed=decoding.structural.allow_insert if enabled else True,
                        t2t_action_allowed=decoding.allow_t2t if enabled else True,
                        auto_prefix_mode="disabled_exact" if enabled else "native",
                        posterior_commit_policy="posterior_threshold" if enabled else "native_threshold",
                        posterior_confidence_source=decoding.algorithm.posterior_confidence_source if enabled else "model_row_probability",
                        semantic_loss_include_scalar_values=decoding.semantic_loss_include_scalar_values if enabled else True,
                        reset=not generation, owner=owners[index] if telemetry.enabled else None,
                        trace_scope="request" if telemetry.enabled and owners[index] is not None else "block")
                    if not generation or (not enabled and not telemetry.enabled):
                        blocks.append(None)
                        continue
                    start = index * self.block_size
                    tokens = forward_batch.input_ids[start:start + self.block_size]
                    tail = _prompt_tail_len(tokens, index=index,
                        scheduler_tail_lens=prompt_tails, mask_id=self.mask_id)
                    telemetry.begin_block(keys[index], self.block_size - tail)
                    if not enabled:
                        blocks.append(None)
                        continue
                    scalars = _block_sampling_scalars(forward_batch.sampling_info, index,
                        leader=self._tp_leader)
                    runtime = grammar.request.create_block(policy=self.settings,
                        leader=self._tp_leader,
                        collective_transport=int(self._tp_group.world_size) > 1
                            and not telemetry.enabled and not forward_batch.return_step_maps,
                        trace=(lambda event, values, key=keys[index]:
                            telemetry.record_runtime_event(key, event, values)) if telemetry.enabled else None)
                    # Register the cleanup owner before preparation can launch
                    # workers, stage DMA or fail partway through admission.
                    blocks.append(_ScheduledConstraintBlock(grammar, keys[index], tail, runtime, scalars))
                    runtime.prepare(tokens, prompt_tail_len=tail,
                        graph_replay_supported=graph_ready, singleton=len(active) == 1,
                        temperature=None if scalars is None else scalars.temperature,
                        top_k=None if scalars is None else scalars.top_k,
                        top_p=None if scalars is None else scalars.top_p,
                        seed=None if scalars is None else scalars.seed,
                        terminal_history=_pipeline_enabled('lazyhistory'), defer_device=_pipeline_enabled('deferprepare'),
                        certification=_pipeline_enabled('certificate'))
                self._constraint_blocks = tuple(blocks)
                geometry = _standard_sglang_logits_geometry(model_runner) if self._tp_leader else None
                for block in blocks:
                    if block is not None:
                        block.runtime.prepare_score_geometry(geometry)
                runner = _ForwardTelemetryProxy(model_runner, telemetry, keys, generation=generation)
                runner=wrap_after_forward(runner,blocks)
                result = super().run(runner, forward_batch)
                for block in blocks:
                    if block is not None:
                        block.runtime.drain()
                result = self._finish_constraint_blocks(result, transport_grammars=tuple(grammars), telemetry=telemetry)
                if generation and telemetry.enabled:
                    for index, block in enumerate(self._constraint_blocks):
                        if block is None:
                            telemetry.finish_block(keys[index], semantic_tokens=int(result[1][index].numel()), terminal=False)
                return result
            finally:
                try:
                    self._release_constraint_blocks(blocks)
                finally:
                    if telemetry.enabled:
                        telemetry.end_run(keys, error=sys.exc_info()[1])

        def _known_constraint_layout(self):
            blocks=self._constraint_blocks
            if enabled('layout') and blocks and all(b is not None for b in blocks):
                return tuple(b.prompt_tail_len for b in blocks)
            return None

        def _outer_proposals(self,index,logits,batch):
            block=self._constraint_blocks[index]
            if (enabled('dedup') and block is not None and block.sampling_scalars is not None
                    and block.sampling_scalars.temperature==0.):
                # x/p/ex are unconsumed by the constrained explicit override.
                # Preserve ep on the UNFILTERED model distribution for anti-loop.
                ex,ep=sample_logits(logits=logits,temperature=0.,top_k=None,top_p=None)
                return None,None,ex,ep
            if enabled('nativegreedy') and block is None:
                from llada_runtime.runtime_reuse import host_sampling, COUNTERS
                scalars=host_sampling(batch.sampling_info,index,_sampling_scalars)
                if scalars.temperature==0.:
                    x,p=sample_logits(logits=logits,temperature=0.,top_k=None,top_p=None)
                    COUNTERS['native_greedy_shared']+=1
                    return x,p,x,p
            return super()._outer_proposals(index,logits,batch)

        def _fused_eligible(self, index, post_edit_steps, return_step_maps):
            if self._constraint_blocks[index] is not None:
                return False
            return super()._fused_eligible(index, post_edit_steps, return_step_maps)

        def _step_explicit(self, index, curr_input_ids, curr_logits, curr_prompt_mask,
                           cur_is_orig_mask, x, p, e_x, e_p, post_edit_steps,
                           seen_input_keys_list, sampled_history_list, mask_index,
                           forward_batch, device, return_step_maps, block_start,
                           step_maps, prev_token_ids):
            block = self._constraint_blocks[index]
            if block is None:
                return super()._step_explicit(index, curr_input_ids, curr_logits,
                    curr_prompt_mask, cur_is_orig_mask, x, p, e_x, e_p, post_edit_steps,
                    seen_input_keys_list, sampled_history_list, mask_index,
                    forward_batch, device, return_step_maps, block_start, step_maps, prev_token_ids)
            runtime = block.runtime
            original = runtime.original_masks_present
            if original is None:
                original = bool((cur_is_orig_mask & mask_index).any().item())
            if not original:
                post_edit_steps[index] += 1
            force_finish = post_edit_steps[index] > self.settings.max_post_edit_steps
            telemetry = self.telemetry if self._tp_leader else self._disabled_telemetry
            sampling = forward_batch.sampling_info
            tail = block.prompt_tail_len
            # These callbacks preserve SGLang's sampler/filters. Core invokes
            # them only if no authoritative proposal/result is already retained.
            def proposals(*,allow_structural=True,delete_allowed=None):
                temperature=(0. if enabled('dedup') and block.sampling_scalars is not None
                    and block.sampling_scalars.temperature==0. else sampling.temperatures[index])
                return sample_native_parallel_proposals(sample_logits, curr_logits[tail:],
                    temperature=temperature,
                    top_k=None if sampling.top_ks is None else sampling.top_ks[index],
                    top_p=None if sampling.top_ps is None else sampling.top_ps[index],
                    control_token_ids=block.grammar.request.control_token_ids,
                    delete_allowed=delete_allowed,
                    allow_delete=allow_structural and self.settings.decoding.structural.allow_delete,
                    allow_insert=allow_structural and self.settings.decoding.structural.allow_insert)
            # Greedy proposals need an automaton query only where DELETE wins.
            # Other tokens retain native confidence. Eager renormalized masking
            # remains explicit; nonzero temperature always evaluates every row.
            if (self.settings.decoding.structural.allow_delete
                    and os.environ.get('DCONSTRAIN_DELETE_PROPOSAL_ONLY','1')=='1'
                    and block.sampling_scalars is not None and block.sampling_scalars.temperature==0.
                    and self.settings.decoding.structural.allow_insert):
                proposals.delete_candidates=e_x[tail:]
            def filtered(scores):
                temperature = block.sampling_scalars.temperature
                top_k = block.sampling_scalars.top_k
                top_p = block.sampling_scalars.top_p
                if temperature != 1.0:
                    scores = scores / temperature
                return top_p_logits(top_k_logits(scores, top_k), top_p)
            leader_error = None
            if self._tp_leader:
                try:
                    telemetry.call_phase(block.request_key, "constraint_step_total",
                        lambda: runtime.decide(current_tokens=curr_input_ids,
                            current_logits=curr_logits, origin_mask=cur_is_orig_mask,
                            seen_canvases=seen_input_keys_list[index], sampled_tokens=sampled_history_list[index],
                            sample_proposals=proposals, filter_scores=filtered,
                            anti_loop_confidence=e_p[tail:], force_finish=force_finish,
                            record_changes=return_step_maps))
                except Exception as error:
                    leader_error = error
                    LOGGER.exception("constraint decode step failed on leader")
            if self._tp_group.world_size <= 1:
                if leader_error is not None:
                    raise RuntimeError("constraint decode step failed on leader") from leader_error
                decision = runtime.local_decision(curr_input_ids, cur_is_orig_mask)
            else:
                merge_commit=(enabled('control') and len(self._constraint_blocks)==1
                    and not telemetry.enabled and not return_step_maps)
                required = int(curr_input_ids.numel()) + 1 + int(merge_commit)
                if block.wire is None or block.wire.numel() != required or block.wire.device != curr_input_ids.device:
                    block.wire = torch.empty(required, dtype=torch.int64, device=curr_input_ids.device)
                    if merge_commit:block.wire[-1].fill_(-1)
                packet=block.wire[:-1] if merge_commit else block.wire
                first = True
                while True:
                    leader_receipt = None
                    terminal = False
                    if self._tp_leader:
                        runtime.write_exchange(packet, curr_input_ids, cur_is_orig_mask, error=leader_error is not None)
                        if (merge_commit and enabled('terminalmerge') and first
                                and leader_error is None and runtime._resolution_error is None):
                            try:
                                leader_receipt,terminal = runtime.try_prebroadcast_terminal(block.wire)
                                if terminal:
                                    if not enabled('terminalpacket'):
                                        runtime.write_exchange(packet,curr_input_ids,cur_is_orig_mask)
                                    leader_receipt=None
                            except Exception as error:
                                runtime._resolution_error=error
                                runtime.write_exchange(packet,curr_input_ids,cur_is_orig_mask,error=True)
                                leader_receipt=None
                        if (merge_commit and leader_error is None and runtime._resolution_error is None
                                and runtime._pending is None and runtime._done and not runtime._changed):
                            try:
                                # The exact original DFA continuation already produced
                                # accepted_replay. Commit BEFORE the final receipt, so
                                # all TP ranks learn both outcomes in one broadcast.
                                complete=runtime.commit()
                                if terminal and enabled('terminalpacket') and not complete:
                                    # The first native pack already proved and
                                    # published these exact unchanged tokens.
                                    # Replace only its status + commit tail.
                                    from llada_runtime.handoff_runtime import terminal_tail, COUNTERS
                                    block.wire[-2:].copy_(terminal_tail(curr_input_ids.device))
                                    COUNTERS['terminal_packets']+=1
                                else:
                                    if terminal and enabled('terminalpacket'):
                                        runtime.write_exchange(packet,curr_input_ids,cur_is_orig_mask)
                                    host_flags=(runtime.terminal_commit_flags(complete,eos_token_id=block.grammar.eos_token_id,
                                        role_end_token_id=KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ROLE_END],
                                        compact_role_end=enabled('terminalspan')) if enabled('hostterminal') else None)
                                    if host_flags is not None:block.wire[-1].fill_(host_flags)
                                    else:block.wire[-1].copy_(_pack_tp_block_commit_flags(int(complete),
                                        curr_input_ids[tail:],eos_token_id=block.grammar.eos_token_id))
                            except Exception as error:
                                runtime._resolution_error=error
                                runtime.write_exchange(packet,curr_input_ids,cur_is_orig_mask,error=True)
                    def exchange():
                        self._tp_group.broadcast(block.wire, src=0)
                        if merge_commit:
                            # One D2H receipt read, not separate .item() calls.
                            receipt,commit_flags=(leader_receipt if leader_receipt is not None else
                                runtime.read_exchange_receipt(block.wire, merged_commit=True)
                                if enabled('receipt') else block.wire[-2:].tolist())
                            decision=runtime.resolve_exchange(packet,curr_input_ids,cur_is_orig_mask,receipt=int(receipt))
                            if commit_flags>=0:runtime._pipeline_commit_flags=int(commit_flags)
                            return decision
                        return runtime.resolve_exchange(packet, curr_input_ids, cur_is_orig_mask)
                    try:
                        decision = telemetry.call_phase(block.request_key, "constraint_step_broadcast", exchange) if first else exchange()
                    except Exception:
                        if leader_error is not None:
                            raise RuntimeError("constraint decode step failed on leader") from leader_error
                        raise
                    if not decision.retry:
                        break
                    first = False
            if return_step_maps and decision.changed:
                before = decision.previous_tokens
                if before is not None:
                    self._update_step_maps(index, block_start, before != curr_input_ids,
                        before, step_maps, prev_token_ids, forward_batch)
            return (StepResult(no_transfer=decision.done and not decision.changed,
                               has_indel=False, force_finish=force_finish or decision.terminal_repaired), None, None)

        def _finish_constraint_blocks(self, result, *, transport_grammars, telemetry):
            logits_output, next_token_ids, can_run_graph, *tail = result
            if not any(self._constraint_blocks):
                return result
            precommitted=(enabled('control') and len(self._constraint_blocks)==1
                and self._constraint_blocks[0] is not None
                and hasattr(self._constraint_blocks[0].runtime,'_pipeline_commit_flags'))
            wire = None if precommitted else torch.zeros(len(self._constraint_blocks) + 1, dtype=torch.int64,
                               device=next_token_ids[0].device)
            leader_error = None
            if self._tp_leader and not precommitted:
                try:
                    for index, block in enumerate(self._constraint_blocks):
                        if block is None:
                            continue
                        complete = telemetry.call_commit(block.request_key, block.runtime.commit)
                        host_flags=(block.runtime.terminal_commit_flags(complete,eos_token_id=block.grammar.eos_token_id,
                            role_end_token_id=KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ROLE_END],
                            compact_role_end=enabled('terminalspan')) if enabled('hostterminal') else None)
                        if host_flags is not None:wire[index].fill_(host_flags)
                        else:wire[index].copy_(_pack_tp_block_commit_flags(int(complete),
                            next_token_ids[index], eos_token_id=block.grammar.eos_token_id))
                except Exception as error:
                    leader_error, wire[-1] = error, 1
                    LOGGER.exception("constraint block commit failed on leader")
            keys = tuple(b.request_key for b in self._constraint_blocks if b is not None)
            flags=((self._constraint_blocks[0].runtime._pipeline_commit_flags,) if precommitted else
                telemetry.call_shared_phase(keys, "constraint_commit_broadcast",
                    lambda: _broadcast_tp_block_commit_outcome(self._tp_group, wire, leader_error=leader_error)))
            for index, block in enumerate(self._constraint_blocks):
                if block is None:
                    grammar = transport_grammars[index]
                    if grammar is not None and not grammar.enabled:
                        grammar.mark_complete(bool((next_token_ids[index] == grammar.eos_token_id).any().item()))
                    continue
                complete = bool(flags[index] & _TP_BLOCK_COMMIT_COMPLETE_BIT)
                block.grammar.mark_complete(complete)
                tokens = _tokens_through_packed_terminal(next_token_ids[index],
                    packed_flags=flags[index], role_end_token_id=KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ROLE_END])
                next_token_ids[index] = tokens
                telemetry.finish_block(block.request_key, semantic_tokens=int(tokens.numel()),
                    terminal=complete, cache_snapshot=block.grammar.request.cache_statistics() if telemetry.enabled else None)
            return (logits_output, next_token_ids, can_run_graph, *tail)

    FaDecodeResearchV1.__name__ = "FaDecodeResearchV1"
    return FaDecodeResearchV1


__all__ = ["build_algorithm_class", "build_native_algorithm_class"]
