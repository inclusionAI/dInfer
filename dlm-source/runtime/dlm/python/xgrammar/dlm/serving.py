"""Request and batch integration for serving frameworks.

Frameworks own model canvases, acceptance masks and scheduling. This registry
owns one opaque BlockDecoder per request, never a second grammar state. It
provides explicit failure isolation when a model forward yields a batch of
independent requests with different schemas or denoising strategies.
"""

from dataclasses import dataclass
from threading import RLock

from .decoder import BlockDecoder


@dataclass(frozen=True, slots=True)
class SolveItem:
    """One model-forward slot submitted to a request's current block.

    Scores and optional fixed tensors are borrowed only for this call. The
    returned witness is copied before another slot can reuse solver storage.
    A generator belongs to its caller; distinct generators isolate stochastic
    requests from batch reordering and from unrelated requests' RNG draws.
    """

    request_id: str | int
    log_scores: object
    fixed_tokens: object = None
    fixed_mask: object = None
    algorithm: object = "map"
    generator: object = None
    reserved_token_ids: tuple[int, ...] = ()
    proposed_tokens: object = None
    candidate_mask: object = None


@dataclass(frozen=True, slots=True)
class SolveResult:
    """A copied witness or the original per-request exception."""

    request_id: str | int
    tokens: object = None
    error: Exception | None = None

    def unwrap(self):
        if self.error is not None:
            raise self.error
        return self.tokens


@dataclass(frozen=True, slots=True)
class CommitResult:
    """Completion or failure of one request, independent of other commits."""

    request_id: str | int
    complete: bool | None = None
    error: Exception | None = None

    def unwrap(self):
        if self.error is not None:
            raise self.error
        return self.complete


class BatchCleanupError(RuntimeError):
    """Some requests could not be released and remain in the registry.

    ``failures`` preserves each original exception. Retry ``registry.close()``
    or remove the individual failed requests after the underlying issue is
    resolved. Successfully released requests have already been removed.
    """

    def __init__(self, registry, failures):
        self.registry = registry
        self.failures = tuple(failures)
        super().__init__(f"Failed to close {len(failures)} DLM request(s)")


class BatchDecoder:
    """Own independent constrained requests behind framework request IDs.

    This class is a serialized integration surface, not a fused batch kernel.
    A caller performs its model forward once and submits per-slot score views.
    The backend chooses each request's existing CPU/CUDA execution path.
    Requests can use different compiled grammars and horizon capacities.

    ``solve_many`` and ``commit_many`` isolate ordinary per-request failures;
    they are not atomic transactions across requests. Cancellation exceptions
    such as KeyboardInterrupt propagate immediately. Closing never hides a
    resource retirement failure or discards the failed handle.
    """

    def __init__(self):
        self._requests = {}
        self._lock = RLock()
        self._closed = False

    @property
    def request_ids(self):
        """A snapshot in insertion order, including any failed-close requests."""
        with self._lock:
            return tuple(self._requests)

    def add(
        self,
        request_id,
        compiled_grammar,
        *,
        horizon_capacity,
        device="cpu",
        environment_capacity=65536,
        timing=False,
    ):
        """Create a request. Duplicate IDs fail without disturbing the original."""
        _validate_id(request_id)
        with self._lock:
            self._require_open()
            if request_id in self._requests:
                raise ValueError(f"DLM request {request_id!r} already exists")
            decoder = BlockDecoder(
                compiled_grammar,
                horizon_capacity=horizon_capacity,
                device=device,
                environment_capacity=environment_capacity,
                timing=timing,
            )
            self._requests[request_id] = decoder

    def prepare(self, request_id, horizon, *, require_complete=True):
        """Prepare the next block before model forward for one request."""
        with self._lock:
            return self._get(request_id).prepare_block(horizon, require_complete)

    def solve_many(self, items):
        """Arm and solve model-forward slots, returning results in input order.

        Duplicate request IDs and malformed items are rejected before any
        solver or RNG runs. Unknown requests and individual solve failures are
        returned for their own slots. No tape is committed by this method.
        Caller scores and fixed positions use the same contracts as solve().
        """
        items = tuple(items)
        for item in items:
            if not isinstance(item, SolveItem):
                raise TypeError("solve_many requires SolveItem entries")
        _unique_ids(item.request_id for item in items)
        results = []
        with self._lock:
            self._require_open()
            for item in items:
                try:
                    decoder = self._get(item.request_id)
                    decoder.arm()
                    witness = decoder.solve(
                        item.log_scores,
                        item.reserved_token_ids,
                        fixed_tokens=item.fixed_tokens,
                        fixed_mask=item.fixed_mask,
                        algorithm=item.algorithm,
                        generator=item.generator,
                        proposed_tokens=item.proposed_tokens,
                        candidate_mask=item.candidate_mask,
                    ).clone()
                except Exception as error:
                    results.append(SolveResult(item.request_id, error=error))
                else:
                    results.append(SolveResult(item.request_id, tokens=witness))
        return tuple(results)

    def accepts(self, request_id, tokens):
        """Check a complete proposed tape without advancing its request."""
        with self._lock:
            return self._get(request_id).accepts(tokens)

    def commit(self, request_id, tokens):
        """Advance exactly one request. The caller chooses when it is retired."""
        with self._lock:
            return self._get(request_id).commit(tokens)

    def commit_many(self, tapes):
        """Commit ``(request_id, tokens)`` pairs with per-request results.

        A successful earlier commit is not rolled back if another request's
        tape fails. A failed tape leaves its own block retryable. Completed
        requests remain registered until explicitly removed or closed.
        """
        tapes = tuple(tapes)
        for pair in tapes:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise TypeError("commit_many requires (request_id, tokens) pairs")
        _unique_ids(pair[0] for pair in tapes)
        results = []
        with self._lock:
            self._require_open()
            for request_id, tokens in tapes:
                try:
                    complete = self._get(request_id).commit(tokens)
                except Exception as error:
                    results.append(CommitResult(request_id, error=error))
                else:
                    results.append(CommitResult(request_id, complete=complete))
        return tuple(results)

    def diagnostics(self, request_id):
        """Obtain diagnostics directly from the single backend request owner."""
        with self._lock:
            return self._get(request_id).diagnostics()

    def remove(self, request_id):
        """Retire a completed or cancelled request; failed closes stay retryable."""
        with self._lock:
            decoder = self._get(request_id)
            decoder.close()
            del self._requests[request_id]

    def close(self):
        """Retire all requests, attempting independent cleanup after failures."""
        with self._lock:
            if self._closed:
                return
            failures = []
            for request_id, decoder in tuple(self._requests.items()):
                try:
                    decoder.close()
                except Exception as error:
                    failures.append((request_id, error))
                else:
                    del self._requests[request_id]
            if failures:
                raise BatchCleanupError(self, failures) from failures[0][1]
            self._closed = True

    def _require_open(self):
        if self._closed:
            raise RuntimeError("DLM batch decoder is closed")

    def _get(self, request_id):
        self._require_open()
        _validate_id(request_id)
        try:
            return self._requests[request_id]
        except KeyError:
            raise KeyError(f"Unknown DLM request {request_id!r}") from None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, traceback):
        try:
            self.close()
        except BaseException as cleanup_error:
            if error is None:
                raise
            error.dlm_batch_cleanup = cleanup_error
            if hasattr(error, "add_note"):
                error.add_note(f"DLM batch cleanup failed: {cleanup_error!r}")
        return False


def _validate_id(request_id):
    if type(request_id) not in (str, int) or request_id == "":
        raise ValueError("request_id must be a non-empty string or an integer")


def _unique_ids(values):
    seen = set()
    for request_id in values:
        _validate_id(request_id)
        if request_id in seen:
            raise ValueError(f"Duplicate request in batch: {request_id!r}")
        seen.add(request_id)


__all__ = ["BatchDecoder", "SolveItem", "SolveResult", "CommitResult", "BatchCleanupError"]
