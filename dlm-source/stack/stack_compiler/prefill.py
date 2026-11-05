"""Prepare one private request/first canvas while the host runs model prefill.

This module owns no executor or GPU stream. The serving host supplies its
bounded worker pool and joins only when grammar-dependent decoding starts.
The same request, concrete stacks and cached rows survive that handoff.
"""
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns

from .runtime import StackRequest


@dataclass(frozen=True)
class PreparationTiming:
    submitted_ns: int
    started_ns: int
    schema_ready_ns: int
    request_ready_ns: int
    prefix_ready_ns: int
    canvas_ready_ns: int

    def milliseconds(self):
        scale = 1_000_000
        return dict(queue_ms=(self.started_ns-self.submitted_ns)/scale,
                    compile_ms=(self.schema_ready_ns-self.started_ns)/scale,
                    request_ms=(self.request_ready_ns-self.schema_ready_ns)/scale,
                    prefix_ms=(self.prefix_ready_ns-self.request_ready_ns)/scale,
                    canvas_ms=(self.canvas_ready_ns-self.prefix_ready_ns)/scale,
                    worker_ms=(self.canvas_ready_ns-self.started_ns)/scale,
                    total_ms=(self.canvas_ready_ns-self.submitted_ns)/scale)


class PreparedStackRequest:
    """Exclusive ownership transferred to the decoding thread exactly once."""
    def __init__(self, request, canvas, horizon, final, timing):
        self.request = request
        self._canvas = canvas
        self._horizon, self._final = horizon, final
        self.timing = timing
        self.closed = False

    def take_canvas(self, horizon, *, final=False):
        """Consume the exact prebuilt canvas or build a view over retained rows.

        Scheduler prompt tails may shorten the first canvas. Changed horizon,
        terminal mode or authoritative prefix never reuses a mismatched view.
        """
        if self.closed:
            raise RuntimeError('prepared request is closed')
        if type(horizon) is not int or not 1 <= horizon <= 1024:
            raise ValueError('H must be in [1, 1024]')
        if type(final) is not bool:
            raise TypeError('final must be bool')
        self.request._check()
        canvas = self._canvas
        self._canvas = None
        if canvas is not None:
            if (horizon == self._horizon and final == self._final
                    and canvas.revision == self.request.revision):
                canvas.check()
                return canvas
            canvas.close()
        return self.request.prepare_cpu(horizon, final=final)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self._canvas is not None:
                self._canvas.close()
                self._canvas = None
        finally:
            self.request.close()

    def __enter__(self):
        if self.closed:
            raise RuntimeError('prepared request is closed')
        return self

    def __exit__(self, *exc):
        self.close()


def _prepare(schema, compile_factory, prefix, horizon, final, submitted_ns, schema_ready):
    started = perf_counter_ns()
    if not schema_ready.set_running_or_notify_cancel():
        raise CancelledError('prefill preparation closed before schema compilation')
    if compile_factory is not None:
        schema = compile_factory()
    schema_ready_ns = perf_counter_ns()
    # Admission may wait for schema validity without waiting for graph build.
    # Keep compilation and native graph allocations on the same worker.
    schema_ready.set_result(schema)
    request = StackRequest(schema)
    request_ready = perf_counter_ns()
    try:
        request.advance(prefix)
        prefix_ready = perf_counter_ns()
        canvas = request.prepare_cpu(horizon, final=final)
        timing = PreparationTiming(submitted_ns, started, schema_ready_ns, request_ready,
                                   prefix_ready, perf_counter_ns())
        return PreparedStackRequest(request, canvas, horizon, final, timing)
    except BaseException:
        request.close()
        raise


class _PreparationOwnership:
    """Future callback state with no back-reference to the Future or ticket."""
    def __init__(self, schema_ready):
        self.lock = Lock()
        self.closed = self.claimed = self.disposed = False
        self.schema_ready = schema_ready

    def discard_if_closed(self, future):
        if not future.done():
            return
        # Compilation exceptions and queued cancellation must also resolve
        # the admission phase; otherwise wait_schema could wait forever.
        ready = None
        with self.lock:
            if not self.schema_ready.done():
                if future.cancelled():
                    self.schema_ready.cancel()
                elif future.exception() is not None:
                    self.schema_ready.set_exception(future.exception())
            if not self.closed or self.claimed or self.disposed:
                return
            self.disposed = True
            if not future.cancelled() and future.exception() is None:
                ready = future.result()
        if ready is not None:
            ready.close()


class PrefillPreparation:
    """A one-shot handoff with cancellation-safe request ownership.

    Use this as a context manager. Cancelling cannot interrupt a running native
    call; its completed private request is discarded, never published. Once
    claim() succeeds, the consumer owns and must close PreparedStackRequest.
    """
    def __init__(self, future, schema_ready):
        self._future = future
        self._schema_ready = schema_ready
        self._ownership = _PreparationOwnership(schema_ready)
        # Future retains callbacks after completion. A bound ticket method
        # would form a cycle and retain completed requests until cyclic GC.
        future.add_done_callback(self._ownership.discard_if_closed)

    @classmethod
    def submit(cls, executor, *, schema=None, compile_factory=None, prefix=(),
               horizon=32, final=False):
        if (schema is None) == (compile_factory is None):
            raise ValueError('provide exactly one schema or compile_factory')
        if compile_factory is not None and not callable(compile_factory):
            raise TypeError('compile_factory must be callable')
        if type(horizon) is not int or not 1 <= horizon <= 1024:
            raise ValueError('H must be in [1, 1024]')
        if type(final) is not bool:
            raise TypeError('final must be bool')
        prefix = tuple(prefix)
        if any(type(token) is not int or token < 0 for token in prefix):
            raise ValueError('prefix must contain nonnegative model token IDs')
        submitted = perf_counter_ns()
        schema_ready = Future()
        future = executor.submit(_prepare, schema, compile_factory, prefix,
                                 horizon, final, submitted, schema_ready)
        return cls(future, schema_ready)

    @property
    def done(self):
        return self._future.done()

    def wait_schema(self, timeout=None):
        """Optional existing admission gate; first-canvas work continues.

        The host can keep schema-error/TP admission ordering, then enqueue
        model prefill while the same worker binds stacks and prepares H32.
        This returns the schema, never the concurrently mutating request.
        """
        with self._ownership.lock:
            if self._ownership.closed:
                raise CancelledError('prefill preparation closed')
        schema = self._schema_ready.result(timeout=timeout)
        with self._ownership.lock:
            if self._ownership.closed:
                raise CancelledError('prefill preparation closed')
        return schema

    def claim(self, timeout=None):
        ownership = self._ownership
        with ownership.lock:
            if ownership.closed:
                raise CancelledError('prefill preparation closed')
            if ownership.claimed:
                raise RuntimeError('prefill preparation already claimed')
        ready = self._future.result(timeout=timeout)
        with ownership.lock:
            if ownership.closed:
                raise CancelledError('prefill preparation closed')
            if ownership.claimed:
                raise RuntimeError('prefill preparation already claimed')
            ownership.claimed = True
        return ready

    def close(self):
        with self._ownership.lock:
            self._ownership.closed = True
        # Future.cancel may execute its callback synchronously. Hold no lock.
        self._future.cancel()
        self._ownership.discard_if_closed(self._future)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
