"""XGrammar DLM block operations with a single backend request owner.

This interface owns the public lifecycle contract. It deliberately keeps no
second copy of grammar coordinates, completion flags, tickets or device state.
Generation canvases and accepted positions live in the higher-level controller.
"""


class BlockDecoder:
    """A sequential grammar request supporting repeated conditioned solves.

    Prepare one block, perform model forward, arm the grammar consumer, then
    solve as many denoising rounds as needed. Commit only a full legal tape.
    ``solve`` can return borrowed storage; copy any witness retained across
    another solve, commit or close. The generation controller does this.
    """

    __slots__ = ("_handle",)

    def __init__(
        self, compiled_grammar, *, horizon_capacity, device="cpu", environment_capacity=65536, timing=False
    ):
        from .compiler import CompiledGrammar

        if not isinstance(compiled_grammar, CompiledGrammar):
            raise TypeError("compiled_grammar must be xgrammar.dlm.CompiledGrammar")
        self._handle = compiled_grammar._handle.new_decoder(
            horizon_capacity=horizon_capacity,
            device=device,
            environment_capacity=environment_capacity,
            timing=timing,
        )

    def prepare_block(self, horizon, require_complete=True):
        """Prepare a complete grammar or productive prefix within capacity.

        The previous block must first be committed. Preparing is not a grammar
        transition and does not accept any model token.
        """
        return self._handle.prepare_block(horizon, require_complete)

    def arm(self):
        """Admit grammar consumption after the model forward; idempotent."""
        return self._handle.arm()

    def solve(
        self,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        algorithm="map",
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ):
        """Compute a legal witness with an XGrammar algorithm over backend primitives.

        Scores have shape ``(horizon, vocab_size)``. Frozen positions are
        conditioned with ``fixed_tokens`` and a boolean ``fixed_mask``; the
        backend never modifies caller scores. Impossible conditions fail.
        algorithm is a registered name or a sampler instance with info/solve.
        Maximum-retention sampling also requires native proposal and candidate
        tensors; it returns a full witness, not a position commitment mask.
        Algorithms are never silently substituted for unsupported devices.
        Deterministic algorithms do not consume the supplied RNG generator.
        """
        from .algorithm import resolve_sampler
        from .algorithm.base import validate_scores

        validate_scores(log_scores)
        sampler = resolve_sampler(algorithm)
        return sampler.solve(
            self._handle,
            log_scores,
            reserved_token_ids,
            fixed_tokens=fixed_tokens,
            fixed_mask=fixed_mask,
            generator=generator,
            proposed_tokens=proposed_tokens,
            candidate_mask=candidate_mask,
        )

    def accepts(self, tokens):
        """Check one full tape without advancing the grammar request."""
        return self._handle.accepts(tokens)

    def select(
        self,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        algorithm="map",
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ):
        """Return an owned witness with labelled optional algorithm confidence."""
        from .algorithm import SamplerSelection, resolve_sampler
        from .algorithm.base import validate_scores

        validate_scores(log_scores)
        sampler = resolve_sampler(algorithm)
        method = getattr(sampler, "select", None)
        result = (sampler.solve if method is None else method)(
            self._handle,
            log_scores,
            reserved_token_ids,
            fixed_tokens=fixed_tokens,
            fixed_mask=fixed_mask,
            generator=generator,
            proposed_tokens=proposed_tokens,
            candidate_mask=candidate_mask,
        )
        return SamplerSelection(result.clone()) if method is None else result

    def prepare_posterior(self, log_scores):
        """Prebind the optional existing alpha/beta owner without reading scores."""
        method = getattr(self._handle, "prepare_posterior", None)
        return False if method is None else method(log_scores)

    @property
    def native_graph_enabled(self):
        return getattr(self._handle, "native_graph_enabled", False)

    def prepare_numeric(self, log_scores, reserved_token_ids=(), *, strategy="map", confidence="model"):
        """Optional forward-overlapped numeric preparation; no score values read."""
        method = getattr(self._handle, "prepare_numeric", None)
        return (
            False
            if method is None
            else method(log_scores, reserved_token_ids, strategy=strategy, confidence=confidence)
        )

    def constrain_native(
        self,
        log_scores,
        canvas,
        frozen_mask,
        proposed_tokens,
        candidate_mask,
        reserved_token_ids=(),
        *,
        strategy="map",
        confidence="model",
        defer=False,
        prepared_scores=None,
    ):
        """Optional fused native-round primitive; None means unavailable."""
        method = getattr(self._handle, "constrain_native", None)
        if method is None:
            return None
        extra = {"prepared_scores": prepared_scores} if prepared_scores is not None else {}
        return method(
            log_scores,
            canvas,
            frozen_mask,
            proposed_tokens,
            candidate_mask,
            reserved_token_ids,
            strategy=strategy,
            confidence=confidence,
            defer=defer,
            **extra,
        )

    def synchronize_native(self):
        method = getattr(self._handle, "synchronize_native", None)
        return None if method is None else method()

    def certify_partial(self, tokens, reserved_token_ids=(), *, hole_token_ids=()):
        """Check completion of a partial tape without solving a score objective."""
        return self._handle.certify_partial(tokens, reserved_token_ids, hole_token_ids=hole_token_ids)

    def commit(self, tokens):
        """Accept a full block and return whether the grammar is complete.

        Failed validation leaves the current block retryable. Padding after
        the first stop must use the grammar's canonical padding control.
        """
        return self._handle.commit(tokens)

    def diagnostics(self):
        """Get backend diagnostics without exposing native implementation types."""
        return self._handle.diagnostics()

    def close(self):
        """Release owned native resources, preserving backend retry semantics."""
        return self._handle.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, traceback):
        try:
            self.close()
        except BaseException as cleanup_error:
            if error is None:
                raise
            if hasattr(error, "add_note"):
                error.add_note(f"DLM decoder cleanup failed: {cleanup_error!r}")
        return False


__all__ = ["BlockDecoder"]
