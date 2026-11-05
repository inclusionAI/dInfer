"""Constraint hooks for an existing model's native denoising loop.

These hooks leave scheduling, convergence, re-noising, self-conditioning and
native random draws with the caller. They consume native scores and candidate
positions, changing only tokens accepted from a grammar-compatible witness.
No framework method is patched and no model state is retained here.
"""

import os

from .contracts import ModelOutput, NativeStepResult, NativeStepSubmission, _tensor, _validate_model_output


def _validate(output, canvas, frozen_mask):
    import torch

    if not isinstance(canvas, torch.Tensor) or canvas.ndim != 1:
        raise TypeError("canvas must be a one-dimensional tensor")
    if canvas.dtype != torch.long or canvas.layout != torch.strided:
        raise TypeError("canvas must be a dense int64 token tensor")
    if (
        not isinstance(frozen_mask, torch.Tensor)
        or frozen_mask.dtype != torch.bool
        or frozen_mask.shape != canvas.shape
        or frozen_mask.device != canvas.device
    ):
        raise ValueError("frozen_mask must be a boolean canvas vector on the same device")
    # Native certification consumes only tokens and metadata. Score values
    # remain borrowed and unread unless this step actually needs a witness.
    _validate_model_output(output, horizon=canvas.numel(), device=canvas.device, score_values=False)
    if bool(((canvas < 0) | (canvas >= output.log_scores.shape[1])).any().item()):
        raise ValueError("canvas token is outside the model vocabulary")


def _witness(decoder, output, canvas, frozen_mask, reserved_token_ids, algorithm, generator, stats):
    import torch

    from .algorithm import native_execution_plan, resolve_sampler

    sampler = resolve_sampler(algorithm)
    # These built-ins validate consumed values while preparing the actual
    # objective/scores. Avoid a second whole-vocabulary scan and bool tensor.
    if native_execution_plan(sampler).validate_witness_scores and bool(
        (torch.isnan(output.log_scores) | torch.isposinf(output.log_scores)).any().item()
    ):
        raise ValueError("log_scores must not contain NaN or positive infinity")
    inputs = {}
    if sampler.info.requires_proposals:
        inputs = {"proposed_tokens": output.proposed_tokens, "candidate_mask": output.candidate_mask}
    decoder.arm()
    if stats is not None:
        stats["witness_solves"] += 1
    tokens = decoder.solve(
        output.log_scores,
        reserved_token_ids,
        fixed_tokens=canvas,
        fixed_mask=frozen_mask,
        algorithm=algorithm,
        generator=generator,
        **inputs,
    ).clone()
    if tokens.shape != canvas.shape or tokens.device != canvas.device or tokens.dtype != torch.long:
        raise RuntimeError("decoder returned an invalid native witness")
    if not torch.equal(tokens[frozen_mask], canvas[frozen_mask]):
        raise RuntimeError("decoder rewrote an accepted native token")
    return tokens


def native_certification_enabled():
    """Explicit experiment ablation; retain native proposals and witness policy."""
    value = os.environ.get("OURS_DISABLE_NATIVE_CERTIFICATION", "1")
    if value not in ("0", "1"):
        raise ValueError("OURS_DISABLE_NATIVE_CERTIFICATION must be 0 or 1")
    return value == "0"


def _certify(decoder, output, canvas, frozen_mask, candidate_mask, reserved_token_ids, algorithm, stats):
    from .algorithm import native_execution_plan, resolve_sampler

    if not native_execution_plan(algorithm).always_certify and not native_certification_enabled():
        return False

    certify = getattr(resolve_sampler(algorithm), "certify_native", None)
    if certify is None or output.proposed_tokens is None:
        return False
    decoder.arm()
    if stats is not None:
        stats["boolean_queries"] += 1
    certified = certify(
        decoder,
        output.log_scores,
        reserved_token_ids,
        fixed_tokens=canvas,
        fixed_mask=frozen_mask,
        proposed_tokens=output.proposed_tokens,
        candidate_mask=candidate_mask,
    )
    if type(certified) is not bool:
        raise TypeError("native certification must return bool")
    if stats is not None:
        stats["boolean_passes" if certified else "boolean_misses"] += 1
    return certified


def constrain_native_step(
    decoder, output, canvas, frozen_mask, *, reserved_token_ids=(), algorithm="map", generator=None
):
    """Constrain one already-proposed native sampling step without committing.

    The model first performs its ordinary forward and stochastic proposal. Pass
    that result as ModelOutput with proposed_tokens and candidate_mask. The
    returned acceptance positions are exactly the native candidates excluding
    positions already frozen. A legal witness fixes previously accepted tokens.

    An empty new-candidate mask leaves the grammar solver and its RNG untouched.
    Boolean fast paths do not read score values. Scores are checked only when
    a witness objective consumes them; bad values in unused scores cannot
    invalidate a token-only proof. Tensor geometry and token IDs are always
    checked. The standalone model-output validator remains strict.
    MAP never consumes additional random draws. Posterior sampling consumes its
    supplied generator; it does not promise native RNG equivalence. No seed is
    changed. Input tensors and borrowed model outputs are never modified.

    The caller uses accepted_mask to update its own canvas, and retains its
    existing stopping rule. At its final boundary it may call
    complete_native_block, then explicitly commit the resulting full tape.
    """
    from .algorithm import native_execution_plan

    if native_execution_plan(algorithm).semantic_confidence:
        return _posterior_native_step(
            decoder, output, canvas, frozen_mask, reserved_token_ids, algorithm, generator, None
        )
    return _constrain_native_step(
        decoder, output, canvas, frozen_mask, reserved_token_ids, algorithm, generator, None
    )


def _constrain_native_step(
    decoder, output, canvas, frozen_mask, reserved_token_ids, algorithm, generator, stats
):
    import torch

    optimized = _graph_native_step(
        decoder, output, canvas, frozen_mask, reserved_token_ids, algorithm, generator, stats
    )
    if optimized is not None:
        return optimized
    _validate(output, canvas, frozen_mask)
    if output.proposed_tokens is None or output.candidate_mask is None:
        raise ValueError("native step requires proposed_tokens and candidate_mask")
    with torch.no_grad():
        accepted = output.candidate_mask & ~frozen_mask
        tokens = torch.where(frozen_mask, canvas, output.proposed_tokens)
        if not bool(accepted.any().item()):
            return NativeStepResult(tokens, accepted)
        if _certify(decoder, output, canvas, frozen_mask, accepted, reserved_token_ids, algorithm, stats):
            return NativeStepResult(tokens, accepted)
        witness = _witness(
            decoder, output, canvas, frozen_mask, reserved_token_ids, algorithm, generator, stats
        )
        tokens = torch.where(accepted, witness, tokens)
        return NativeStepResult(tokens, accepted, witness)


def _posterior_native_step(decoder, output, canvas, frozen_mask, reserved, algorithm, generator, stats):
    """Keep the model's write quota, rank it by queried semantic confidence.

    All accepted tokens come from one current MAP witness. Ranking is device
    resident and stable by position; no independent marginal token sampling.
    """
    import torch

    from .algorithm import ConfidenceSource, ConfidenceValues

    optimized = _graph_native_step(
        decoder, output, canvas, frozen_mask, reserved, algorithm, generator, stats
    )
    if optimized is not None:
        return optimized
    _validate(output, canvas, frozen_mask)
    if output.proposed_tokens is None or output.candidate_mask is None:
        raise ValueError("posterior native step requires native proposal and quota mask")
    candidates = output.candidate_mask & ~frozen_mask
    base = torch.where(frozen_mask, canvas, output.proposed_tokens)
    if not bool(candidates.any()):
        return NativeStepResult(base, candidates)
    from .algorithm import native_execution_plan

    if native_execution_plan(algorithm).always_certify and _certify(
        decoder, output, canvas, frozen_mask, candidates, reserved, algorithm, stats
    ):
        return NativeStepResult(base, candidates)
    decoder.arm()
    selection = decoder.select(
        output.log_scores,
        reserved,
        fixed_tokens=canvas,
        fixed_mask=frozen_mask,
        algorithm=algorithm,
        generator=generator,
    )
    confidence = selection.confidence
    if (
        not isinstance(confidence, ConfidenceValues)
        or confidence.source is not ConfidenceSource.SEMANTIC_MARGINAL
    ):
        raise RuntimeError("posterior strategy did not return semantic marginal confidence")
    values = confidence.values.masked_fill(frozen_mask, -torch.inf)
    order = torch.argsort(values, descending=True, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(0, order, torch.arange(order.numel(), device=order.device))
    accepted = (rank < candidates.sum()) & ~frozen_mask
    if stats is not None:
        stats["witness_solves"] += 1
    return NativeStepResult(torch.where(accepted, selection.tokens, base), accepted, selection.tokens)


def _graph_native_step(
    decoder,
    output,
    canvas,
    frozen_mask,
    reserved,
    algorithm,
    generator,
    stats,
    *,
    defer=False,
    execution=None,
):
    """Metadata on CPU; token/score validation and conditional solve on GPU."""
    import torch

    from .algorithm import native_execution_plan, resolve_sampler
    from .algorithm.base import validate_call

    if not getattr(decoder, "native_graph_enabled", False):
        return None
    if execution is None:
        sampler = resolve_sampler(algorithm)
        plan = native_execution_plan(sampler)
    else:
        sampler, plan = execution
    strategy = plan.graph_strategy
    if strategy is None:
        return None  # Custom algorithms retain their own solve implementation.
    method = getattr(decoder, "constrain_native", None)
    if strategy not in ("map", "fast_map") or method is None:
        return None
    if not isinstance(output, ModelOutput) or output.confidence is not None:
        return None
    if type(output.temperature_applied) is not bool:
        raise TypeError("temperature_applied must be bool")
    validate_call(sampler.info, output.log_scores, generator, None, None)
    h, v = output.log_scores.shape
    _tensor(canvas, name="canvas", shape=(h,), device=output.log_scores.device, dtype=torch.long)
    _tensor(frozen_mask, name="frozen_mask", shape=(h,), device=canvas.device, dtype=torch.bool)
    _tensor(
        output.proposed_tokens, name="proposed_tokens", shape=(h,), device=canvas.device, dtype=torch.long
    )
    _tensor(output.candidate_mask, name="candidate_mask", shape=(h,), device=canvas.device, dtype=torch.bool)
    decoder.arm()
    extra = {"prepared_scores": output.prepared_scores} if output.prepared_scores is not None else {}
    result = method(
        output.log_scores,
        canvas,
        frozen_mask,
        output.proposed_tokens,
        output.candidate_mask,
        reserved,
        strategy=strategy,
        confidence=plan.confidence,
        defer=defer,
        **extra,
    )
    if result is None:
        return None
    tokens, accepted, witness, counts = result
    if defer:
        return NativeStepSubmission(tokens, accepted)
    if stats is not None:
        stats["witness_solves"] += counts["fallback"]
        if strategy == "fast_map":
            stats["boolean_queries"] += counts["eligible"]
            stats["boolean_passes"] += counts["passed"]
            stats["boolean_misses"] += counts["fallback"]
    return NativeStepResult(tokens, accepted, witness)


def complete_native_block(
    decoder, output, canvas, frozen_mask, *, reserved_token_ids=(), algorithm="map", generator=None
):
    """Complete a block at the native model's chosen stopping boundary.

    Previously frozen positions are preserved. An impossible completion raises;
    the hook never silently unfreezes earlier accepted tokens. The returned tape
    is owned by the caller, checked against the active grammar block, and still
    uncommitted. Call decoder.commit(tape) only when the model accepts it.

    No stopping threshold, step count, native argmax history or RNG seed is
    changed. All remaining mutable positions may change to make a legal tape.
    EOS and its canonical padding are supplied by the grammar solver itself.
    """
    return _complete_native_block(
        decoder, output, canvas, frozen_mask, reserved_token_ids, algorithm, generator, None
    )


def _complete_native_block(
    decoder, output, canvas, frozen_mask, reserved_token_ids, algorithm, generator, stats
):
    import torch

    _validate(output, canvas, frozen_mask)
    if output.proposed_tokens is not None:
        import torch

        full = ModelOutput(
            output.log_scores,
            proposed_tokens=output.proposed_tokens,
            candidate_mask=torch.ones_like(frozen_mask),
            temperature_applied=output.temperature_applied,
        )
        optimized = _graph_native_step(
            decoder, full, canvas, frozen_mask, reserved_token_ids, algorithm, generator, stats
        )
        if optimized is not None:
            return optimized.tokens
    with torch.no_grad():
        # A complete proposal is a full witness when every mutable token passes
        # the Boolean proof. Do not use the caller's partial candidate mask at
        # this final boundary, or unproved positions could escape validation.
        if _certify(decoder, output, canvas, frozen_mask, ~frozen_mask, reserved_token_ids, algorithm, stats):
            return torch.where(frozen_mask, canvas, output.proposed_tokens)
        witness = _witness(
            decoder, output, canvas, frozen_mask, reserved_token_ids, algorithm, generator, stats
        )
        if not decoder.accepts(witness):
            raise RuntimeError("native completion has no grammar continuation")
        return witness


class NativeSamplerHook:
    """Bind hook options to a caller-owned decoder for framework callbacks.

    This convenience object owns no grammar lifetime, canvas, accepted mask,
    step count or convergence state. The framework closes the decoder on normal
    completion and on cancellation. The same hook can be reused across blocks
    after the caller commits and prepares its decoder for the next block.

    Use separate generator objects for independent stochastic requests. The
    hook does not copy, restore, or silently replace a provided generator.
    """

    def __init__(self, decoder, *, reserved_token_ids=(), algorithm="map", generator=None):
        from .algorithm import native_execution_plan, resolve_sampler

        sampler = resolve_sampler(algorithm)
        self.decoder = decoder
        self.reserved_token_ids = tuple(reserved_token_ids)
        self.algorithm = algorithm
        self.generator = generator
        self._plan = native_execution_plan(algorithm)
        self._execution = (
            (sampler, self._plan) if os.environ.get("DCONSTRAIN_FUSED_SUBMIT", "0") == "1" else None
        )
        self._filter_step = (
            _posterior_native_step if self._plan.semantic_confidence else _constrain_native_step
        )
        self._diagnostics = dict(boolean_queries=0, boolean_passes=0, boolean_misses=0, witness_solves=0)

    def prepare(self, log_scores):
        """Optional shape-only prebind while forward runs; never reads scores.

        Unsupported/custom algorithms use their regular solve path. Adapters
        do not need to know graph types, native workspaces or strategy strings.
        """

        plan = self._plan
        if plan.graph_strategy is None:
            return False
        return self.decoder.prepare_numeric(
            log_scores, self.reserved_token_ids, strategy=plan.graph_strategy, confidence=plan.confidence
        )

    def prepare_shape(self, *, horizon, vocab_size, device, dtype=None):
        """Prebind for engines that expose only metadata before logits arrive."""
        import torch

        from .algorithm import native_execution_plan

        if native_execution_plan(self.algorithm).graph_strategy is None:
            return False
        if type(horizon) is not int or horizon < 1 or type(vocab_size) is not int or vocab_size < 1:
            raise ValueError("horizon and vocab_size must be positive integers")
        dtype = torch.float32 if dtype is None else dtype
        anchor = getattr(self, "_shape_anchor", None)
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if anchor is None or anchor.device != device or anchor.dtype != dtype:
            anchor = torch.empty(1, device=device, dtype=dtype)
            self._shape_anchor = anchor
        # Only metadata is admitted; the numerical engine owns dense storage.
        return self.prepare(anchor.expand(horizon, vocab_size))

    def diagnostics(self):
        """Return CPU counters without synchronizing the device or decoder."""
        return dict(self._diagnostics)

    def filter(self, output, canvas, frozen_mask):
        """Return constrained accepted tokens for one native proposal."""
        return self._filter_step(
            self.decoder,
            output,
            canvas,
            frozen_mask,
            self.reserved_token_ids,
            self.algorithm,
            self.generator,
            self._diagnostics,
        )

    def submit(self, output, canvas, frozen_mask):
        """Enqueue the same native step without waiting for its host receipt.

        Consume tokens/mask on the current stream and call synchronize before
        committing a block. CPU/custom/reference implementations stay checked.
        """
        result = _graph_native_step(
            self.decoder,
            output,
            canvas,
            frozen_mask,
            self.reserved_token_ids,
            self.algorithm,
            self.generator,
            self._diagnostics,
            defer=True,
            execution=self._execution,
        )
        return self.filter(output, canvas, frozen_mask) if result is None else result

    def synchronize(self):
        counts = self.decoder.synchronize_native()
        if counts is not None:
            self._diagnostics["witness_solves"] += counts["fallback"]
            if self._plan.graph_strategy == "fast_map":
                self._diagnostics["boolean_queries"] += counts["eligible"]
                self._diagnostics["boolean_passes"] += counts["passed"]
                self._diagnostics["boolean_misses"] += counts["fallback"]

    def finish(self, output, canvas, frozen_mask):
        """Return a checked final tape without changing the native stop rule."""
        return _complete_native_block(
            self.decoder,
            output,
            canvas,
            frozen_mask,
            self.reserved_token_ids,
            self.algorithm,
            self.generator,
            self._diagnostics,
        )


__all__ = ["NativeStepResult", "NativeSamplerHook", "constrain_native_step", "complete_native_block"]
