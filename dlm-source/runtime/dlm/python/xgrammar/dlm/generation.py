"""Generic denoising control over an opaque, request-owned grammar decoder.

This module owns model canvases and acceptance order, not native grammar state.
It imports Torch only when generation is used. The generic acceptance schedule
does not promise native Gemma sampler output or RNG equivalence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """Bounded generation; max_steps applies independently to each block.

    Only the final permitted block requires grammar completion by default.
    Earlier blocks may commit productive prefixes. Setting require_complete to
    False permits an incomplete result at the max_blocks boundary. The final
    denoising step accepts every remaining position of a legal witness, even
    under the native position policy. No invalid-path repair is performed.
    """

    block_size: int
    max_blocks: int
    max_steps: int
    mask_token_id: int
    algorithm: object = "map"
    commit_policy: str = "confidence"
    temperature: float = 1.0
    require_complete: bool = True

    def __post_init__(self):
        for name in ("block_size", "max_blocks", "max_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.mask_token_id) is not int or self.mask_token_id < 0:
            raise ValueError("mask_token_id must be a nonnegative integer")
        from .algorithm import resolve_sampler

        resolve_sampler(self.algorithm)
        if self.commit_policy not in ("confidence", "native"):
            raise ValueError("commit_policy must be confidence or native")
        from .algorithm import native_execution_plan

        if native_execution_plan(self.algorithm).semantic_confidence and self.commit_policy != "confidence":
            raise ValueError("alpha_beta_viterbi requires posterior confidence commitment")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, Real)
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("temperature must be finite and positive")
        if type(self.require_complete) is not bool:
            raise TypeError("require_complete must be bool")


@dataclass(frozen=True, slots=True)
class StepEvent:
    """Caller-owned snapshots after a denoising step; indices are zero based."""

    block_index: int
    step: int
    canvas: Tensor
    frozen_mask: Tensor
    accepted_mask: Tensor
    witness: Tensor
    proposed_tokens: Tensor | None
    block_committed: bool
    complete: bool


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Committed grammar tapes are separate from an unfinished model canvas.

    committed_tokens excludes the caller's model prompt and includes canonical
    stop/padding tokens in committed tapes. Unfinished positions retain the mask
    token. A cancelled canvas is not a committed grammar prefix or resumable
    decoder state. Tensor storage belongs to the result, never to a decoder.
    """

    committed_tokens: Tensor
    complete: bool
    reason: str
    steps: int
    blocks: int
    unfinished_canvas: Tensor | None = None
    unfinished_frozen_mask: Tensor | None = None

    @property
    def tokens(self):
        """Alias for committed_tokens; never includes uncommitted positions."""
        return self.committed_tokens


class GenerationCleanupError(RuntimeError):
    """Cleanup failed; retry ``error.decoder.close()`` on the retained owner.

    If model work already raised, its original exception is preserved and this
    object is attached as ``error.generation_cleanup``. No completed result is
    returned while cleanup is known to have failed.
    """

    def __init__(self, decoder, result, cause):
        super().__init__("generation cleanup failed; retry decoder.close() on this exception")
        self.decoder = decoder
        self.result = result
        self.__cause__ = cause


def _prefix_tensor(prefix, device, vocab_size):
    import torch

    if prefix is None:
        return torch.empty(0, dtype=torch.long, device=device)
    if isinstance(prefix, torch.Tensor):
        if (
            prefix.ndim != 1
            or prefix.dtype != torch.long
            or prefix.device != device
            or prefix.layout != torch.strided
        ):
            raise ValueError("prefix must be a one-dimensional int64 tensor on the generation device")
        result = prefix.detach().clone()
    else:
        values = tuple(prefix)
        if any(type(token) is not int for token in values):
            raise TypeError("prefix must contain integer token IDs")
        result = torch.tensor(values, dtype=torch.long, device=device)
    if bool(((result < 0) | (result >= vocab_size)).any().item()):
        raise ValueError("prefix token is outside the model vocabulary")
    return result


def _check_witness(witness, canvas, frozen, vocab_size, controls):
    import torch

    if (
        not isinstance(witness, torch.Tensor)
        or witness.dtype != torch.long
        or witness.shape != canvas.shape
        or witness.device != canvas.device
    ):
        raise RuntimeError("decoder returned an invalid witness shape, dtype or device")
    if bool(((witness < 0) | (witness >= vocab_size)).any().item()):
        raise RuntimeError("decoder witness contains an out-of-vocabulary token")
    if any(bool((witness == token).any().item()) for token in controls):
        raise RuntimeError("decoder witness contains an excluded control token")
    if not torch.equal(witness[frozen], canvas[frozen]):
        raise RuntimeError("decoder witness rewrote a frozen token")


def generate(
    compiled_grammar,
    model,
    config,
    *,
    prefix=None,
    device="cpu",
    generator=None,
    should_stop=None,
    on_step=None,
):
    """Generate legal blocks using model snapshots and an opaque decoder.

    prefix is model context, not a grammar prefix; it is never replayed into
    the decoder. Cancellation returns only committed blocks in result.tokens.
    Callbacks receive owned snapshots and may not change the driver's canvas.
    The supplied RNG is forwarded to the algorithm, never sampled by this loop.
    Model adapters return unscaled scores, or explicitly mark a native sampler's
    temperature as already applied (then config.temperature must equal one).
    """
    import torch

    if not isinstance(config, GenerationConfig):
        raise TypeError("config must be GenerationConfig")
    if not callable(getattr(model, "forward", None)):
        raise TypeError("model must provide forward(canvas, prefix, step, block_index)")
    for name, callback in (("should_stop", should_stop), ("on_step", on_step)):
        if callback is not None and not callable(callback):
            raise TypeError(f"{name} must be callable")
    if generator is not None and not isinstance(generator, torch.Generator):
        raise TypeError("generator must be torch.Generator or None")
    from .algorithm import resolve_sampler

    sampler = resolve_sampler(config.algorithm)
    available = compiled_grammar.supported_algorithms(device)
    builtins = ("map", "posterior_sample", "local_sample", "max_legal_commit")
    if (
        torch.device(device).type not in sampler.info.devices
        or not available
        or (sampler.info.name in builtins and sampler.info.name not in available)
    ):
        raise ValueError(f"algorithm {sampler.info.name!r} is unavailable on {device}")
    vocab_size = compiled_grammar.vocab_size
    controls = tuple(compiled_grammar.control_token_ids)
    stops = tuple(compiled_grammar.stop_token_ids)
    if config.mask_token_id >= vocab_size or config.mask_token_id not in controls:
        raise ValueError("mask_token_id must be an in-vocabulary excluded control token")
    if not stops or set(stops).intersection(controls):
        raise ValueError("stop tokens must be present and disjoint from control tokens")
    empty = torch.empty(0, dtype=torch.long, device=device)
    prompt = _prefix_tensor(prefix, empty.device, vocab_size)
    if generator is not None and generator.device != empty.device:
        raise ValueError("generator and generation device must match")

    def stopped():
        if should_stop is None:
            return False
        decision = should_stop()
        if type(decision) is not bool:
            raise TypeError("should_stop must return bool")
        return decision

    if stopped():
        return GenerationResult(empty, False, "cancelled", 0, 0)
    decoder = compiled_grammar.new_decoder(horizon_capacity=config.block_size, device=device)
    result = None
    try:
        with torch.no_grad():
            result = _drive(
                decoder,
                model,
                config,
                prompt,
                empty,
                vocab_size,
                controls,
                stops,
                generator,
                stopped,
                on_step,
            )
    except BaseException as error:
        try:
            decoder.close()
        except BaseException as cleanup_error:
            error.generation_cleanup = GenerationCleanupError(decoder, result, cleanup_error)
            if hasattr(error, "add_note"):
                error.add_note(
                    "generation cleanup also failed; retry error.generation_cleanup.decoder.close()"
                )
        raise
    try:
        decoder.close()
    except BaseException as cleanup_error:
        raise GenerationCleanupError(decoder, result, cleanup_error) from cleanup_error
    return result


def _drive(
    decoder, model, config, prompt, committed, vocab_size, controls, stops, generator, stopped, on_step
):
    import torch

    from .algorithm import resolve_sampler
    from .models.base import validate_model_output
    from .policies import select_commit

    sampler = resolve_sampler(config.algorithm)

    steps = blocks = 0
    canvas = frozen = None

    def result(reason, complete=False):
        return GenerationResult(
            committed.detach().clone(),
            complete,
            reason,
            steps,
            blocks,
            None if canvas is None else canvas.detach().clone(),
            None if frozen is None else frozen.detach().clone(),
        )

    for block_index in range(config.max_blocks):
        if stopped():
            return result("cancelled")
        canvas = torch.full(
            (config.block_size,), config.mask_token_id, dtype=torch.long, device=committed.device
        )
        frozen = torch.zeros_like(canvas, dtype=torch.bool)
        final_block = config.require_complete and block_index == config.max_blocks - 1
        decoder.prepare_block(config.block_size, require_complete=final_block)
        for step in range(config.max_steps):
            if stopped():
                return result("cancelled")
            output = model.forward(
                canvas.clone(), torch.cat((prompt, committed)), step=step, block_index=block_index
            )
            output = validate_model_output(
                output, horizon=config.block_size, vocab_size=vocab_size, device=canvas.device
            )
            if stopped():
                return result("cancelled")
            if output.temperature_applied and config.temperature != 1:
                raise ValueError("native model scores already have temperature applied")
            scores = output.log_scores.detach().clone()
            if not output.temperature_applied and config.temperature != 1:
                scores.div_(float(config.temperature))
            if bool((torch.isnan(scores) | torch.isposinf(scores)).any().item()):
                raise ValueError("temperature produced invalid log scores")
            candidate = None if output.candidate_mask is None else output.candidate_mask.detach().clone()
            confidence = None if output.confidence is None else output.confidence.detach().clone()
            proposals = None if output.proposed_tokens is None else output.proposed_tokens.detach().clone()
            algorithm_inputs = {}
            if sampler.info.requires_proposals:
                algorithm_inputs = {"proposed_tokens": proposals, "candidate_mask": candidate}
            decoder.arm()
            selection = decoder.select(
                scores,
                reserved_token_ids=(config.mask_token_id,),
                fixed_tokens=canvas.clone(),
                fixed_mask=frozen.clone(),
                algorithm=config.algorithm,
                generator=generator,
                **algorithm_inputs,
            )
            if selection.confidence is not None:
                from .algorithm import ConfidenceSource

                if selection.confidence.source is not ConfidenceSource.SEMANTIC_MARGINAL:
                    raise ValueError("confidence commit requires semantic marginal confidence")
                confidence = selection.confidence.values
            _check_witness(selection.tokens, canvas, frozen, vocab_size, controls)
            # select() already transfers ownership; callbacks receive their own
            # copies below. Do not clone the same full tape a second time.
            witness = selection.tokens.detach()
            if step == config.max_steps - 1:
                accepted = ~frozen
            else:
                accepted = select_commit(
                    witness.clone(),
                    scores,
                    frozen.clone(),
                    step=step,
                    max_steps=config.max_steps,
                    policy=config.commit_policy,
                    candidate_mask=candidate,
                    confidence=confidence,
                )
            if (
                not isinstance(accepted, torch.Tensor)
                or accepted.dtype != torch.bool
                or accepted.shape != frozen.shape
                or accepted.device != frozen.device
            ):
                raise RuntimeError("commit policy returned an invalid acceptance mask")
            if bool((accepted & frozen).any().item()) or not bool(accepted.any().item()):
                raise RuntimeError("commit policy must accept new positions without rewriting frozen tokens")
            canvas[accepted] = witness[accepted]
            frozen |= accepted
            steps += 1
            block_committed = bool(frozen.all().item())
            complete = False
            if block_committed:
                if not decoder.accepts(canvas.clone()):
                    raise RuntimeError("decoder rejected its fully frozen witness")
                complete = decoder.commit(canvas.clone())
                if type(complete) is not bool:
                    raise RuntimeError("decoder commit must return bool")
                if complete and not any(bool((canvas == token).any().item()) for token in stops):
                    raise RuntimeError("decoder reported completion without a stop token")
                if final_block and not complete:
                    raise RuntimeError("decoder did not complete the required final block")
                committed = torch.cat((committed, canvas))
                blocks += 1
            if on_step is not None:
                on_step(
                    StepEvent(
                        block_index,
                        step,
                        canvas.clone(),
                        frozen.clone(),
                        accepted.clone(),
                        witness.clone(),
                        proposals,
                        block_committed,
                        complete,
                    )
                )
            if block_committed:
                canvas = frozen = None
                if complete:
                    return result("complete", True)
                break
    return result("max_blocks")


__all__ = ["GenerationConfig", "StepEvent", "GenerationResult", "GenerationCleanupError", "generate"]
