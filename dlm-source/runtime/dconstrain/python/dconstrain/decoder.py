"""Request-owned conditioned block decoding over an immutable DLM grammar."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import Generator, Tensor, device as TorchDevice

    from .compiler import CompiledGrammar


def _validate_fixed_tensors(scores, fixed_tokens, fixed_mask):
    """Check geometry without reading device values or materializing row IDs."""
    import torch

    if fixed_tokens is None and fixed_mask is None:
        return
    if fixed_tokens is None or fixed_mask is None:
        raise ValueError("fixed_tokens and fixed_mask must be supplied together")
    if not isinstance(fixed_tokens, torch.Tensor) or not isinstance(fixed_mask, torch.Tensor):
        raise TypeError("fixed_tokens and fixed_mask must be tensors")
    shape = (scores.shape[0],)
    if fixed_tokens.shape != shape or fixed_mask.shape != shape:
        raise ValueError("fixed_tokens and fixed_mask must have shape (horizon,)")
    if fixed_tokens.device != scores.device or fixed_mask.device != scores.device:
        raise ValueError("fixed tensors and log_scores must share a device")
    if fixed_mask.dtype != torch.bool:
        raise TypeError("fixed_mask must have bool dtype")
    if fixed_tokens.dtype not in {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}:
        raise TypeError("fixed_tokens must have integer dtype")


def _condition_scores(scores, fixed_tokens, fixed_mask):
    """Clamp observed rows to deltas without multiplying zero by infinity."""
    import torch

    _validate_fixed_tensors(scores, fixed_tokens, fixed_mask)
    if fixed_tokens is None:
        return scores
    rows = fixed_mask.nonzero(as_tuple=False).flatten()
    if rows.numel() == 0:
        return scores
    tokens = fixed_tokens[rows].to(torch.long)
    if bool(((tokens < 0) | (tokens >= scores.shape[1])).any()):
        raise ValueError("fixed token ID is outside the score vocabulary")
    conditioned = scores.clone()
    conditioned[rows] = -torch.inf
    conditioned[rows, tokens] = 0.0
    return conditioned


class BlockDecoder:
    """Decode consecutive token blocks with existing MAP or posterior recurrences.

    A decoder owns one request and its CPU or CUDA resources. Prepare a block,
    arm it after model forward, solve its log scores, then commit a complete
    token tape before preparing the next block. MAP is the default; CPU also
    supports exact grammar-conditioned posterior sampling. Consult the public
    algorithm catalog for implemented device paths. Other private algorithms
    are retained but are not implicitly selected by this interface.

    ``solve`` returns borrowed token storage. Clone a result before another
    solve, commit, or close if it must survive that operation. ``close`` abandons
    an uncommitted block and releases its resources using the runtime's existing
    cancellation and device synchronization rules. Use a context manager or
    call ``close`` explicitly.
    """

    __slots__ = ("_runtime", "_request", "_vocab_size")

    def __init__(
        self,
        compiled_grammar: CompiledGrammar,
        *,
        horizon_capacity: int,
        device: str | TorchDevice = "cpu",
        environment_capacity: int = 65536,
        timing: bool = False,
    ) -> None:
        from .compiler import CompiledGrammar

        if not isinstance(compiled_grammar, CompiledGrammar):
            raise TypeError("compiled_grammar must be a DLM CompiledGrammar")
        self._vocab_size = compiled_grammar.vocab_size
        runtime = compiled_grammar._asset.new_runtime(
            horizon_capacity=horizon_capacity,
            environment_capacity=environment_capacity,
            device=device,
            timing=timing,
        )
        try:
            request = runtime.new_request()
        except BaseException as error:
            try:
                runtime.close()
            except BaseException as cleanup_error:
                if hasattr(error, "add_note"):
                    error.add_note(f"DLM decoder construction cleanup failed: {cleanup_error!r}")
            raise
        self._runtime = runtime
        self._request = request

    def _validate_scores(self, log_scores):
        from torch import Tensor

        if not isinstance(log_scores, Tensor):
            raise TypeError("log_scores must be a torch.Tensor")
        if log_scores.ndim != 2:
            raise ValueError("log_scores must be a two-dimensional block")
        if log_scores.shape[1] != self._vocab_size:
            raise ValueError(f"log_scores vocabulary width must equal {self._vocab_size}")
        if not log_scores.is_floating_point():
            raise TypeError("scores must be floating point")

    def prepare_block(self, horizon: int, require_complete: bool = True) -> None:
        """Prepare one block, optionally permitting a productive partial prefix.

        ``horizon`` must fit the capacity supplied at construction. A previous
        block must be committed first. With ``require_complete=True`` the tape
        must finish the grammar and include its stop/padding control tokens.
        """
        self._request.prepare_block(horizon, require_complete)

    def arm(self) -> None:
        """Arm the prepared block after model forward; repeated calls are safe."""
        self._request.arm()

    def solve(self, log_scores: Tensor, reserved_token_ids: Iterable[int] = (), *,
              fixed_tokens: Tensor | None = None, fixed_mask: Tensor | None = None,
              algorithm: str = "map", generator: Generator | None = None) -> Tensor:
        """Return a borrowed conditioned token tape without changing input scores.

        Scores must be a floating tensor of shape ``(horizon, vocab_size)`` on
        this decoder's device. They are log scores, not probabilities. Up to
        three distinct in-vocabulary reserved IDs may be excluded by the
        existing solver. CUDA reservations must stay fixed within a block.
        ``fixed_tokens`` and bool ``fixed_mask`` must both have shape (horizon,)
        on the score device. Masked IDs become delta rows: their model scores
        are discarded, including nonfinite scores. Unmasked IDs are ignored.
        Conditioning applies to this solve only; it does not commit a prefix.
        In direct_solve_v9, native CUDA MAP writes conditioned rows directly
        into its numeric workspace; other modes retain the original copy path.

        MAP does not consume RNG. ``posterior_sample`` uses the supplied CPU
        generator, or the global generator if omitted. Unsupported algorithm
        or device combinations raise; there is no fallback. A failed solve
        does not commit or close the block.
        """
        self._validate_scores(log_scores)
        import os
        if (os.environ.get("DLM_EXECUTION_MODE") == "direct_solve_v9"
                and log_scores.is_cuda and algorithm == "map"
                and (fixed_tokens is not None or fixed_mask is not None)):
            _validate_fixed_tensors(log_scores, fixed_tokens, fixed_mask)
            return self._request.solve(log_scores, reserved_token_ids, algorithm=algorithm,
                                       generator=generator, fixed_tokens=fixed_tokens,
                                       fixed_mask=fixed_mask)
        scores = _condition_scores(log_scores, fixed_tokens, fixed_mask)
        return self._request.solve(scores, reserved_token_ids, algorithm=algorithm,
                                   generator=generator)

    def maximize(self, log_scores: Tensor, reserved_token_ids: Iterable[int] = (), *,
                 fixed_tokens: Tensor | None = None, fixed_mask: Tensor | None = None) -> Tensor:
        """Maximize the legal block's score with the existing deterministic DP.

        This primitive consumes no RNG and retains solve's borrowed result and
        score-conditioning contracts. Its CPU and CUDA paths are unchanged MAP.
        """
        return self.solve(log_scores, reserved_token_ids, fixed_tokens=fixed_tokens,
                          fixed_mask=fixed_mask, algorithm="map")

    def prepare_sampling(self, log_scores: Tensor, reserved_token_ids: Iterable[int] = (), *,
                         fixed_tokens: Tensor | None = None, fixed_mask: Tensor | None = None,
                         use_beta: bool = True):
        """Prepare deterministic CPU choices for a caller-owned sampling loop.

        Scores are owned snapshots. Beta mode includes suffix probability mass;
        otherwise suffix viability only is imposed. Neither mode draws RNG.
        The returned SamplingProblem expires with the active block and adds no
        native owner. CUDA sampling primitives raise NotImplementedError.
        """
        self._validate_scores(log_scores)
        scores = _condition_scores(log_scores, fixed_tokens, fixed_mask)
        return self._request.prepare_sampling(scores, reserved_token_ids, use_beta=use_beta)

    def accepts(self, tokens: Iterable[int] | Tensor) -> bool:
        """Replay a full tape against the active block without advancing it."""
        return self._request.accepts(tokens)

    def certify_partial(self, tokens, reserved_token_ids=(), *, hole_token_ids=()):
        """Prove that a partial tape has a legal completion using Boolean DP.

        -1 and explicit hole IDs are wildcards. Every other position is fixed.
        Reserved IDs are excluded even on wildcard positions. This operation
        produces no witness and consumes no RNG; it does not commit the tape.
        Available for both membership-only and semantic-loss grammars.
        At most three distinct reserved IDs are supported, as in MAP solving.
        """
        return self._request.certify_partial(tokens, reserved_token_ids,
            hole_token_ids=hole_token_ids, vocab_size=self._vocab_size)

    def minimize_semantic_loss(self, log_scores, native_tokens, reserved_token_ids=(), *,
                               fixed_tokens=None, fixed_mask=None, hole_token_ids=()):
        """Return an owned deterministic subtree-loss/log-score witness.

        The native tape supplies soft branch and completed scalar observations
        up to its first hole or grammar error. -1 is a hole; model mask IDs may
        also be declared. Fixed rows are hard constraints, independent of this
        guide. Only one lexicographic DP runs; no alpha/beta or marginal tensor
        is evaluated. Incomplete semantic mapping raises rather than returning
        an ordinary MAP fallback. See SemanticResult for ownership and evidence.
        """
        self._validate_scores(log_scores)
        scores = _condition_scores(log_scores, fixed_tokens, fixed_mask)
        return self._request.minimize_semantic_loss(scores, native_tokens, reserved_token_ids,
            hole_token_ids=hole_token_ids)

    def diagnostics(self) -> dict:
        """Return an independent diagnostics snapshot for this or the last block."""
        from copy import deepcopy

        return deepcopy(self._request.diagnostics())

    def commit(self, tokens: Iterable[int] | Tensor) -> bool:
        """Commit a complete block tape and return whether the grammar finished.

        Invalid tapes raise without advancing the request. The tape must use
        the compiled grammar's canonical padding after its first stop token.
        """
        return self._request.commit(tokens)

    def close(self) -> None:
        """Release the request and runtime; successful repeated closes are safe.

        Cleanup failures propagate. The runtime retains its existing retry
        behavior instead of this facade marking a failed close as successful.
        """
        self._runtime.close()

    def __enter__(self) -> BlockDecoder:
        return self

    def __exit__(self, exc_type, error, traceback) -> bool:
        try:
            self.close()
        except BaseException as cleanup_error:
            if error is None:
                raise
            if hasattr(error, "add_note"):
                error.add_note(f"DLM decoder cleanup failed: {cleanup_error!r}")
        return False


__all__ = ["BlockDecoder"]
