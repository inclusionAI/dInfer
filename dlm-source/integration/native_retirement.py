"""Bounded native teardown off the admission thread; no GC disabling.

Only C ownership handles cross this queue. No Python owner is resurrected or
retained; C++ shared_ptr ownership still decides the exact final destruction.
"""

import atexit
from queue import SimpleQueue
from threading import BoundedSemaphore, Condition, Thread, local
from time import monotonic, perf_counter_ns


class NativeReclaimer:
    def __init__(self, max_pending=16):
        if max_pending < 1:
            raise ValueError("positive retirement capacity required")
        self.local = local()
        self.condition = Condition()
        self.slots = BoundedSemaphore(max_pending)
        self.clock = perf_counter_ns
        self.now = monotonic
        self.closed = False
        self.pending = self.high_water = self.completed = self.inline = 0
        self.work_ms = self.foreground_ms = self.wait_ms = 0.0
        self.failures = []
        self.events = []
        self.queue = SimpleQueue()
        self.thread = Thread(target=self._run, name="stack-retire", daemon=True)
        self.thread.start()

    def _run(self):
        self.local.worker = True
        while True:
            task = self.queue.get()
            if task is None:
                return
            self._destroy(*task, True)

    def _destroy(self, delete, handle, kind, states, background):
        begin = self.clock()
        try:
            delete(handle)
        except BaseException as error:
            with self.condition:
                self.failures.append(repr(error))
        finally:
            elapsed = (self.clock() - begin) / 1e6
            with self.condition:
                self.completed += 1
                self.work_ms += elapsed
                on_worker = getattr(self.local, "worker", False)
                if not on_worker:
                    self.foreground_ms += elapsed
                if not background:
                    self.inline += 1
                if elapsed >= 0.1:
                    self.events.append(
                        dict(kind=kind, states=states, ms=elapsed, background=on_worker, queued=background)
                    )
                if background:
                    self.pending -= 1
                    self.slots.release()
                    self.condition.notify_all()

    def retire(self, delete, handle, kind, states=None):
        # GC can run on this worker too. It must not enqueue behind itself and
        # block on a full queue. The same rule makes late shutdown deterministic.
        if getattr(self.local, "worker", False) or self.closed:
            self._destroy(delete, handle, kind, states, False)
            return
        begin = self.clock()
        if not self.slots.acquire(blocking=False):
            self._destroy(delete, handle, kind, states, False)
            return
        elapsed = (self.clock() - begin) / 1e6
        with self.condition:
            stopped = self.closed
            if stopped:
                self.slots.release()
            else:
                self.wait_ms += elapsed
                self.pending += 1
                self.high_water = max(self.high_water, self.pending)
        if stopped:
            self._destroy(delete, handle, kind, states, False)
            return
        try:
            self.queue.put((delete, handle, kind, states))
        except BaseException:
            with self.condition:
                self.pending -= 1
                self.slots.release()
                self.condition.notify_all()
            self._destroy(delete, handle, kind, states, False)

    def stats(self, *, take_events=False):
        with self.condition:
            result = dict(
                pending=self.pending,
                high_water=self.high_water,
                completed=self.completed,
                inline=self.inline,
                work_ms=self.work_ms,
                foreground_work_ms=self.foreground_ms,
                enqueue_ms=self.wait_ms,
                failures=list(self.failures),
            )
            if take_events:
                result["events"] = self.events[:]
                self.events.clear()
            return result

    def drain(self, timeout=120.0):
        deadline = self.now() + timeout
        with self.condition:
            while self.pending:
                remaining = deadline - self.now()
                if remaining <= 0:
                    raise TimeoutError("native retirement did not drain")
                self.condition.wait(remaining)
            if self.failures:
                raise RuntimeError("native retirement failed: " + str(self.failures))
        return self.stats()

    def close(self):
        if getattr(self.local, "worker", False):
            raise RuntimeError("cannot close retirement worker from itself")
        with self.condition:
            self.closed = True
        try:
            return self.drain()
        finally:
            self.queue.put(None)
            self.thread.join()


RECLAIMER = NativeReclaimer()
atexit.register(RECLAIMER.close)
INSTALLED = False


def install(native_api=None, pool=None):
    global INSTALLED
    if native_api is None:
        if INSTALLED:
            return
        INSTALLED = True
        from stack_compiler.native_v3 import native_api
    pool = pool or RECLAIMER
    for name, symbol in [
        ("Session", "ns_session_delete"),
        ("Window", "ns_window_delete"),
        ("CachedHead", "ns_head_delete"),
        ("TokenProgram", "ns_token_delete"),
        ("Program", "ns_program_delete"),
    ]:
        cls = getattr(native_api, name)
        delete = getattr(native_api.LIB, symbol)

        def destructor(self, _delete=delete, _name=name, _pool=pool):
            handle = getattr(self, "handle", None)
            if not handle:
                return
            states = None
            if _name == "Session":
                try:
                    states = self.stats()["configuration_count"]
                except Exception:
                    pass
            self.handle = None
            _pool.retire(_delete, handle, _name, states)

        cls.__del__ = destructor
