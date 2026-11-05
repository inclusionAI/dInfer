"""Request-owned LLaDA-8B and Dream generation without benchmark dependencies.

Models and prompts are caller-owned. No checkpoint loading, model patching,
global seeding, file staging, or dataset scoring occurs here.
"""

import math
import os
from dataclasses import dataclass
from functools import lru_cache

import torch

from ..contracts import ModelOutput


@dataclass(frozen=True, slots=True)
class NativeGenerationConfig:
    max_new_tokens: int = 256
    steps: int = 32
    block_length: int = 32
    temperature: float = 0.2
    algorithm: object = "native_fast_block_viterbi"
    reuse_native_schedule: bool = False
    prebind_numeric: bool = False
    defer_native_receipt: bool = True
    device_control: bool = True

    def __post_init__(self):
        if type(self.reuse_native_schedule) is not bool:
            raise TypeError("reuse_native_schedule must be bool")
        if type(self.prebind_numeric) is not bool:
            raise TypeError("prebind_numeric must be bool")
        if type(self.defer_native_receipt) is not bool:
            raise TypeError("defer_native_receipt must be bool")
        if type(self.device_control) is not bool:
            raise TypeError("device_control must be bool")
        for name in ("max_new_tokens", "steps", "block_length"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(name + " must be a positive integer")
        if self.max_new_tokens % self.block_length:
            raise ValueError("max_new_tokens must be divisible by block_length")
        blocks = self.max_new_tokens // self.block_length
        if self.steps % blocks or not 1 <= self.steps // blocks <= self.block_length:
            raise ValueError("steps must allocate 1..block_length rounds to every block")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError("temperature must be finite and non-negative")
        if isinstance(self.algorithm, str):
            if self.algorithm not in ("map", "fast_map", "native_fast_block_viterbi", "alpha_beta_viterbi"):
                raise ValueError(
                    "HF native loops support map, fast_map, native_fast_block_viterbi or alpha_beta_viterbi"
                )
        else:
            from ..algorithm import resolve_sampler

            resolve_sampler(self.algorithm)


@dataclass(frozen=True, slots=True)
class NativeGenerationResult:
    token_ids: tuple[int, ...]
    completed: bool
    forwards: int
    blocks: int
    decoder_diagnostics: dict


def _logits(output, tape):
    value = output.logits if hasattr(output, "logits") else output
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim != 3
        or value.shape[:2] != tape.shape
        or value.device != tape.device
        or not value.is_floating_point()
    ):
        raise ValueError("Model must return floating (1, prompt+generation, vocab) logits")
    return value


def _tape(prompt_token_ids, config, mask_token_id, stop_token_ids, device):
    if type(mask_token_id) is not int or mask_token_id < 0:
        raise ValueError("mask_token_id must be a non-negative integer")
    stops = tuple(stop_token_ids)
    if (
        not stops
        or any(type(t) is not int or t < 0 for t in stops)
        or len(set(stops)) != len(stops)
        or mask_token_id in stops
    ):
        raise ValueError("stop_token_ids must be distinct controls excluding the mask")
    prompt = torch.as_tensor(prompt_token_ids, dtype=torch.long, device=device)
    if prompt.ndim == 2 and prompt.shape[0] == 1:
        prompt = prompt[0]
    if prompt.ndim != 1 or not prompt.numel() or bool((prompt < 0).any()):
        raise ValueError("prompt_token_ids must contain one nonempty token sequence")
    if bool((prompt == mask_token_id).any()):
        raise ValueError("The native HF loop requires a fully observed prompt")
    tape = torch.full(
        (1, prompt.numel() + config.max_new_tokens), mask_token_id, dtype=torch.long, device=prompt.device
    )
    tape[0, : prompt.numel()] = prompt
    return tape, prompt.numel(), stops


def _gumbel_proposal(scores, temperature, generator):
    scores = scores.float()
    if temperature == 0:
        return scores.argmax(-1)
    uniform = torch.rand(scores.shape, dtype=torch.float32, device=scores.device, generator=generator)
    noise = torch.log(-torch.log(uniform.clamp_min(torch.finfo(torch.float32).tiny)))
    return (scores - temperature * noise).argmax(-1)


def _dream_sample(logits, temperature, generator):
    scores = logits.float() / temperature if temperature > 0 else logits.float()
    probs = torch.softmax(scores, dim=-1)
    proposal = (
        torch.multinomial(probs, 1, replacement=True, generator=generator).squeeze(-1)
        if temperature > 0
        else probs.argmax(-1)
    )
    confidence = (probs * torch.log(probs + 1e-10)).sum(-1)
    return confidence, proposal


@lru_cache(maxsize=64)
def _dream_schedule_table(length, rounds, device):
    """Cache the exact native FP32 arithmetic, evaluated on the target device.

    The small table is computed once per geometry/device. This avoids assuming
    CPU linspace or division rounding matches every CUDA/PyTorch build, while
    retaining no per-round CUDA scalar readback.
    """
    schedule = torch.linspace(1, 0.001, rounds + 1, dtype=torch.float32, device=device)
    rates = 1 - schedule[1:] / schedule[:-1]
    ns = torch.arange(length + 1, dtype=torch.float32, device=device)
    return (ns[:, None] * rates[None, :]).to(torch.int64).cpu()


def _dream_counts(length, rounds, device):
    table = _dream_schedule_table(length, rounds, device)
    counts, remaining = [], length
    for step in range(rounds):
        k = max(1, int(table[remaining, step])) if step < rounds - 1 else remaining
        counts.append((remaining, k))
        remaining -= k
    return tuple(counts)


@torch.inference_mode()
def _generate(
    family,
    model,
    prompt_token_ids,
    compiled_grammar,
    config,
    mask_token_id,
    stop_token_ids,
    device,
    generator,
    model_forward,
    sample_tokens,
):
    from ..algorithm import native_execution_plan
    from ..runtime import NativeSamplerHook

    semantic_ranking = native_execution_plan(config.algorithm).semantic_confidence
    if semantic_ranking and compiled_grammar is None:
        raise ValueError("alpha_beta_viterbi requires a compiled grammar")
    tape, prompt_length, stops = _tape(prompt_token_ids, config, mask_token_id, stop_token_ids, device)
    if compiled_grammar is not None:
        if tuple(compiled_grammar.stop_token_ids) != stops:
            raise ValueError("Generation stop controls must match the compiled grammar in order")
        if mask_token_id not in compiled_grammar.control_token_ids:
            raise ValueError("The compiled grammar must exclude the model mask control")
    decoder = hook = None
    rounds = config.steps // (config.max_new_tokens // config.block_length)
    dream_counts = (
        _dream_schedule_table(config.block_length, rounds, str(tape.device))
        if family == "dream" and config.reuse_native_schedule
        else None
    )
    schedule = (
        torch.linspace(1, 0.001, rounds + 1, device=tape.device, dtype=torch.float32)
        if family == "dream" and dream_counts is None
        else None
    )
    flat_positions = torch.arange(tape.numel(), device=tape.device) if dream_counts is not None else None
    generated, forwards, blocks, completed = [], 0, 0, False
    device_control = config.device_control and tape.is_cuda
    remaining_cpu = config.block_length
    compact_boundary = device_control and os.environ.get("DCONSTRAIN_BOUNDARY_REUSE", "0") == "1"
    local_shift = (
        family == "dream"
        and dream_counts is not None
        and os.environ.get("DCONSTRAIN_LOCAL_DREAM_SHIFT", "0") == "1"
    )
    boundary = (
        torch.empty(config.block_length + 1, dtype=torch.int64, device=tape.device)
        if compact_boundary
        else None
    )
    fuse_cast = tape.is_cuda and os.environ.get("DCONSTRAIN_PREPARED_MODEL_SCORES", "0") == "1"
    # Native Dream samples active_logits directly. It never consumes the dense
    # per-canvas scores needed by the constraint solver.
    prune_native_scores = (
        family == "dream"
        and compiled_grammar is None
        and os.environ.get("DCONSTRAIN_PRUNE_NATIVE_SCORES", "1") == "1"
    )
    score_workspace = None
    input_score_dtype = None
    try:
        if compiled_grammar is not None:
            decoder = compiled_grammar.new_decoder(horizon_capacity=config.block_length, device=tape.device)
            hook = NativeSamplerHook(decoder, reserved_token_ids=(mask_token_id,), algorithm=config.algorithm)
        filter_step = (
            (hook.submit if config.defer_native_receipt else hook.filter) if hook is not None else None
        )
        for block in range(config.max_new_tokens // config.block_length):
            start = prompt_length + block * config.block_length
            end = start + config.block_length
            canvas = tape[0, start:end]
            control_error = (
                boundary[:1].zero_()
                if compact_boundary
                else torch.zeros((), dtype=torch.bool, device=tape.device)
                if device_control
                else None
            )
            remaining_cpu = config.block_length
            if decoder is not None:
                decoder.prepare_block(config.block_length, require_complete=end == tape.shape[1])
            for step in range(rounds):
                if model_forward is not None:
                    output = model_forward(tape)
                elif family == "llada":
                    output = model(input_ids=tape, use_cache=False, return_dict=True)
                else:
                    output = model(tape, "full", None)
                # Arm immediately after the first forward is enqueued. Do not
                # insert a synchronize/item/proposal between forward and arm.
                if decoder is not None and step == 0:
                    decoder.arm()
                logits = _logits(output, tape)
                forwards += 1
                if family == "dream" and not local_shift:
                    logits = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
                # Shift the selected rows, not the entire prompt+canvas matrix.
                raw_scores = logits[0, start - 1 : end - 1] if local_shift else logits[0, start:end]
                input_score_dtype = str(raw_scores.dtype)
                score_receipt = None
                if prune_native_scores:
                    scores = None
                elif fuse_cast and raw_scores.dtype != torch.float32:
                    from ..runtime import NativeScoreWorkspace

                    if score_workspace is None:
                        score_workspace = NativeScoreWorkspace(raw_scores)
                    score_receipt = score_workspace.prepare(raw_scores)
                    scores = score_receipt.values
                else:
                    scores = raw_scores.float()
                if decoder is not None and step == 0 and config.prebind_numeric:
                    hook.prepare(scores)
                frozen = canvas != mask_token_id
                if family == "llada":
                    # Full model input is retained. RNG and softmax operate
                    # only on the active block, never on discarded positions.
                    proposals = _gumbel_proposal(scores, config.temperature, generator)
                    confidence = torch.softmax(scores, dim=-1).gather(1, proposals[:, None]).squeeze(1)
                    confidence.masked_fill_(frozen, -torch.inf)
                    k = config.block_length // rounds + (step < config.block_length % rounds)
                    positions = torch.topk(confidence, k).indices
                else:
                    active = tape == mask_token_id
                    if dream_counts is not None:
                        n = remaining_cpu
                        k = max(1, int(dream_counts[n, step])) if step < rounds - 1 else n
                        # Stable ascending active positions preserve both the
                        # original categorical draw width and RNG-to-row order.
                        indices = (
                            torch.where(active.reshape(-1), flat_positions, tape.numel()).sort().values[:n]
                        )
                        active_logits = logits.reshape(-1, logits.shape[-1]).index_select(
                            0, (indices - 1).clamp_min(0) if local_shift else indices
                        )
                    else:
                        active_logits = logits[active]
                    if sample_tokens is None:
                        confidence, draws = _dream_sample(active_logits, config.temperature, generator)
                    else:
                        if generator is not None:
                            raise ValueError("A caller-owned Dream sampler also owns its RNG; omit generator")
                        confidence, draws = sample_tokens(
                            active_logits.float(), config.temperature, neg_entropy=True
                        )
                    full_conf = torch.full(tape.shape, -torch.inf, device=tape.device, dtype=torch.float32)
                    full_proposal = torch.full_like(tape, mask_token_id)
                    if dream_counts is not None:
                        full_conf.view(-1).index_copy_(0, indices, confidence)
                        full_proposal.view(-1).index_copy_(0, indices, draws)
                    else:
                        full_conf[active], full_proposal[active] = confidence, draws
                    full_conf[:, :start] = -torch.inf
                    full_conf[:, end:] = -torch.inf
                    if dream_counts is None:
                        n = int((~frozen).sum())
                        k = (
                            max(1, int(n * (1 - schedule[step + 1] / schedule[step])))
                            if step < rounds - 1
                            else n
                        )
                    # Preserve Dream's prompt+generation top-k tie behavior.
                    positions = torch.topk(full_conf, k, dim=-1).indices[0] - start
                    proposals = full_proposal[0, start:end]
                positions_bad = ((positions < 0) | (positions >= config.block_length)).any()
                if device_control:
                    # Preserve validation without a host fence. Clamp only to
                    # keep invalid inputs safe until their error is consumed.
                    control_error.logical_or_(positions_bad)
                    positions = positions.clamp(0, config.block_length - 1)
                elif bool(positions_bad):
                    raise RuntimeError("Native sampling selected a position outside the active block")
                candidates = torch.zeros(config.block_length, dtype=torch.bool, device=tape.device)
                candidates[positions] = True
                frozen_bad = (candidates & frozen).any()
                if dream_counts is not None and hook is None:
                    # Native may sample MASK again. Carry the ACTUAL next
                    # active count through the existing frozen-position check,
                    # rather than assuming every selected token was unmasked.
                    future = ((~frozen) & ~(candidates & (proposals != mask_token_id))).sum()
                    flags = (future << 2) | frozen_bad.to(torch.int64) | (positions_bad.to(torch.int64) << 1)
                    state = int(flags.item())
                    if state & 1:
                        raise RuntimeError("Native sampling selected an already frozen position")
                    if state & 2:
                        raise RuntimeError("Native sampling selected a position outside the active block")
                    remaining_cpu = state >> 2
                else:
                    if device_control:
                        control_error.logical_or_(frozen_bad)
                    elif bool(frozen_bad):
                        raise RuntimeError("Native sampling selected an already frozen position")
                    if dream_counts is not None:
                        # A grammar-compatible accepted token cannot be the
                        # excluded mask control. This is the hook's contract.
                        remaining_cpu -= k
                if hook is not None:
                    filtered = filter_step(
                        ModelOutput(
                            scores,
                            proposed_tokens=proposals,
                            candidate_mask=candidates,
                            prepared_scores=score_receipt,
                        ),
                        canvas,
                        frozen,
                    )
                    if semantic_ranking:
                        # Same native quota/round schedule; positions are an
                        # explicit policy change, ranked by posterior mass.
                        canvas.copy_(torch.where(filtered.accepted_mask, filtered.tokens, canvas))
                    else:
                        if not (
                            config.reuse_native_schedule and decoder.native_graph_enabled
                        ) and not torch.equal(filtered.accepted_mask, candidates):
                            raise RuntimeError("Constraint hook changed native acceptance positions")
                        if config.reuse_native_schedule:
                            canvas.index_copy_(0, positions, filtered.tokens.index_select(0, positions))
                        else:
                            canvas[candidates] = filtered.tokens[candidates]
                else:
                    if config.reuse_native_schedule:
                        canvas.index_copy_(0, positions, proposals.index_select(0, positions))
                    else:
                        canvas[candidates] = proposals[candidates]
                del output, logits, scores
            if hook is not None:
                hook.synchronize()
            if compact_boundary:
                boundary[1:].copy_(canvas)
                values = boundary.tolist()
                if values[0]:
                    raise RuntimeError("Native sampling selected an invalid or already frozen position")
                block_tokens = values[1:]
                if mask_token_id in block_tokens:
                    raise RuntimeError("Native sampler left masks in a completed block")
            else:
                if device_control and bool(control_error):
                    raise RuntimeError("Native sampling selected an invalid or already frozen position")
                if bool((canvas == mask_token_id).any()):
                    raise RuntimeError("Native sampler left masks in a completed block")
                block_tokens = canvas.tolist()
            generated.extend(block_tokens)
            blocks += 1
            completed = (
                decoder.commit(block_tokens)
                if decoder is not None
                else any(token in stops for token in generated)
            )
            if completed:
                break
        if decoder is not None and not completed:
            raise RuntimeError("Generation budget exhausted without grammar completion")
        diagnostics = decoder.diagnostics() if decoder is not None else {}
        diagnostics["input_score_dtype"] = input_score_dtype
        diagnostics["prepared_model_scores"] = score_workspace is not None
        return NativeGenerationResult(tuple(generated), completed, forwards, blocks, diagnostics)
    finally:
        if decoder is not None:
            decoder.close()


def generate_llada(
    model,
    prompt_token_ids,
    *,
    compiled_grammar=None,
    config=None,
    mask_token_id,
    stop_token_ids,
    device="cuda:0",
    generator=None,
    model_forward=None,
):
    """Original LLaDA-8B full canvas, block32, low-confidence Gumbel proposals."""
    config = config or NativeGenerationConfig()
    return _generate(
        "llada",
        model,
        prompt_token_ids,
        compiled_grammar,
        config,
        mask_token_id,
        stop_token_ids,
        device,
        generator,
        model_forward,
        None,
    )


def generate_dream(
    model,
    prompt_token_ids,
    *,
    compiled_grammar=None,
    config=None,
    mask_token_id,
    stop_token_ids,
    device="cuda:0",
    generator=None,
    model_forward=None,
    sample_tokens=None,
):
    """Dream shifted logits, full block256, native categorical/entropy scheduling."""
    config = config or NativeGenerationConfig(block_length=256)
    if config.max_new_tokens != config.block_length:
        raise ValueError("This Dream integration uses one full generation block")
    return _generate(
        "dream",
        model,
        prompt_token_ids,
        compiled_grammar,
        config,
        mask_token_id,
        stop_token_ids,
        device,
        generator,
        model_forward,
        sample_tokens,
    )


__all__ = ["NativeGenerationConfig", "NativeGenerationResult", "generate_llada", "generate_dream"]
