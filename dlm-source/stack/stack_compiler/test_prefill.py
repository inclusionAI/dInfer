"""Real native stack ownership across an asynchronous prefill handoff."""
from concurrent.futures import CancelledError, ThreadPoolExecutor, TimeoutError
from threading import Barrier, Event, get_ident
import gc
import weakref

import pytest

from .kimi import compile_json_runtime
from .prefill import PrefillPreparation
from .runtime import StackRequest

PIECES = {i: bytes([i]) for i in range(256)}
SCHEMA = {'type': 'object', 'properties': {'a': {'type': 'array', 'items': {'type': 'boolean'}}},
          'required': ['a'], 'additionalProperties': False}


def compile_lazy(schema=SCHEMA):
    return compile_json_runtime(schema, PIECES, eos_token_id=256,
                                share_schema_graph=False, lazy_windows=True)


def test_submit_does_not_wait_for_cold_compile_and_handoff_keeps_exact_request():
    started, release = Event(), Event()
    host = get_ident()
    workers = []
    def factory():
        workers.append(get_ident());started.set()
        assert release.wait(3)
        return compile_lazy()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with PrefillPreparation.submit(pool, compile_factory=factory) as ticket:
            assert started.wait(3) and not ticket.done
            # Model prefill can be enqueued here; submission did not wait.
            with pytest.raises(TimeoutError):ticket.claim(timeout=.001)
            release.set()
            with ticket.claim(timeout=3) as prepared:
                assert workers == [workers[0]] and workers[0] != host
                request = prepared.request
                first = prepared.take_canvas(32)
                assert first.request is request and first.revision == request.revision
                before = request.session.stats()
                request.advance(b'{"a":[')
                with pytest.raises(RuntimeError, match='stale'):first.check()
                first.close()
                again = prepared.take_canvas(32)
                assert again.request is request
                # This schema's complete H32 closure was already covered.
                assert request.session.stats()['token_row_miss'] == before['token_row_miss']
                assert prepared.timing.milliseconds()['total_ms'] >= 0
                again.close()
            assert request.closed


@pytest.mark.parametrize('h,final,prefix', [
    (1,False,b''), (8,False,b''), (32,True,b''),
    (8,True,b'{"a":['), (32,False,b'{"a":['), (64,False,b''),
])
def test_changed_scheduler_geometry_terminal_mode_and_prefix_match_direct_graph(h, final, prefix):
    schema = compile_lazy()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with PrefillPreparation.submit(pool, schema=schema) as ticket:
            with ticket.claim(timeout=3) as prepared:
                prepared.request.advance(prefix)
                before = prepared.request.session.stats()
                canvas = prepared.take_canvas(h, final=final)
                direct = StackRequest(schema);direct.advance(prefix)
                oracle = direct.prepare_cpu(h, final=final)
                # Different sessions can intern state IDs differently; GPU
                # layout uses window-local IDs and immutable token members.
                assert canvas.window.gpu_layout() == oracle.window.gpu_layout()
                assert canvas.request is prepared.request
                if h <= 32:
                    assert prepared.request.session.stats()['token_row_miss'] == before['token_row_miss']
                oracle.close();direct.close();canvas.close()


def test_exact_first_canvas_is_consumed_once_without_rebuilding(monkeypatch):
    schema = compile_lazy()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with PrefillPreparation.submit(pool, schema=schema) as ticket:
            with ticket.claim(timeout=3) as prepared:
                original = prepared._canvas
                def forbidden(*args, **kw):raise AssertionError('first canvas rebuilt')
                monkeypatch.setattr(prepared.request, 'prepare_cpu', forbidden)
                assert prepared.take_canvas(32) is original
                assert prepared._canvas is None
                original.close()
                with pytest.raises(RuntimeError, match='already claimed'):ticket.claim()


def test_schema_admission_returns_while_first_graph_is_still_preparing(monkeypatch):
    import stack_compiler.prefill as module
    entered,release=Event(),Event()
    class PausedRequest(StackRequest):
        def prepare_cpu(self,*args,**kwargs):
            entered.set();assert release.wait(3)
            return super().prepare_cpu(*args,**kwargs)
    monkeypatch.setattr(module,'StackRequest',PausedRequest)
    schema=compile_lazy()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with PrefillPreparation.submit(pool,compile_factory=lambda:schema) as ticket:
            assert ticket.wait_schema(timeout=3) is schema
            assert entered.wait(3) and not ticket.done
            release.set()
            with ticket.claim(timeout=3) as ready:
                assert ready.request.schema is schema


def test_schema_phase_failure_and_cancellation_never_leave_admission_pending():
    def fail():raise ValueError('schema rejected')
    with ThreadPoolExecutor(max_workers=1) as pool:
        with PrefillPreparation.submit(pool,compile_factory=fail) as ticket:
            with pytest.raises(ValueError,match='schema rejected'):ticket.wait_schema(timeout=3)
            with pytest.raises(ValueError,match='schema rejected'):ticket.claim(timeout=3)
        gate=Event()
        blocker=pool.submit(lambda:gate.wait(3))
        queued=PrefillPreparation.submit(pool,compile_factory=fail)
        queued.close()
        assert queued._schema_ready.cancelled()
        with pytest.raises(CancelledError):queued.wait_schema(timeout=3)
        gate.set();blocker.result(timeout=3)


def test_same_schema_never_shares_mutable_request_or_stack_cursor():
    schema = compile_lazy()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = PrefillPreparation.submit(pool, schema=schema, prefix=b'{"a":[')
        b = PrefillPreparation.submit(pool, schema=schema)
        try:
            with a.claim(timeout=3) as left, b.claim(timeout=3) as right:
                assert left.request.session.handle != right.request.session.handle
                assert left.request.state != right.request.state
                assert left.request.schema is right.request.schema
                assert right.request.revision == 0
                assert left.take_canvas(32).request is left.request
                assert right.take_canvas(32).request is right.request
        finally:a.close();b.close()


def test_queued_cancellation_does_not_compile_and_running_cancellation_disposes(monkeypatch):
    import stack_compiler.prefill as module
    entered, release = Event(), Event()
    made = []
    class TrackedRequest(StackRequest):
        def __init__(self, schema):
            super().__init__(schema);made.append(self)
    monkeypatch.setattr(module, 'StackRequest', TrackedRequest)
    schema = compile_lazy()
    with ThreadPoolExecutor(max_workers=1) as pool:
        blocker = pool.submit(lambda: release.wait(3))
        queued = PrefillPreparation.submit(pool, compile_factory=lambda: pytest.fail('cancelled factory ran'))
        queued.close()
        with pytest.raises(CancelledError):queued.claim()
        release.set();blocker.result(timeout=3)
        release.clear()
        def running_factory():
            entered.set();assert release.wait(3);return schema
        running = PrefillPreparation.submit(pool, compile_factory=running_factory)
        assert entered.wait(3)
        running.close();release.set()
        # Executor barrier also waits until the completion callback ran.
        pool.submit(lambda: None).result(timeout=3)
        assert len(made)==1 and made[0].closed
        with pytest.raises(CancelledError):running.claim()
        running.close()


def test_completed_but_unclaimed_cancellation_closes_canvas_and_request():
    with ThreadPoolExecutor(max_workers=1) as pool:
        ticket = PrefillPreparation.submit(pool, schema=compile_lazy())
        ready = ticket._future.result(timeout=3)
        canvas = ready._canvas
        ticket.close();ticket.close()
        assert ready.closed and ready.request.closed and canvas._closed
        with pytest.raises(CancelledError):ticket.claim()


def test_cancelled_ticket_drops_without_gc_but_cleanup_survives_until_worker_finishes(monkeypatch):
    import stack_compiler.prefill as module
    entered, release = Event(), Event();made=[]
    class TrackedRequest(StackRequest):
        def __init__(self,schema):super().__init__(schema);made.append(self)
    monkeypatch.setattr(module,'StackRequest',TrackedRequest)
    schema=compile_lazy()
    def factory():entered.set();assert release.wait(3);return schema
    was_enabled=gc.isenabled();gc.disable()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            ticket=PrefillPreparation.submit(pool,compile_factory=factory)
            assert entered.wait(3)
            reference=weakref.ref(ticket)
            ticket.close();del ticket
            assert reference() is None,'Future callback retained its ticket'
            release.set();pool.submit(lambda:None).result(timeout=3)
            assert len(made)==1 and made[0].closed
    finally:
        release.set()
        if was_enabled:gc.enable()


def test_claimed_request_outlives_ticket_and_close_is_idempotent():
    with ThreadPoolExecutor(max_workers=1) as pool:
        with PrefillPreparation.submit(pool, schema=compile_lazy()) as ticket:
            ready = ticket.claim(timeout=3)
        assert not ready.closed and not ready.request.closed
        canvas = ready.take_canvas(32);canvas.check();canvas.close()
        ready.close();ready.close()
        with pytest.raises(RuntimeError, match='closed'):ready.take_canvas(32)


def test_concurrent_claim_has_exactly_one_owner():
    with ThreadPoolExecutor(max_workers=3) as pool:
        with PrefillPreparation.submit(pool, schema=compile_lazy()) as ticket:
            ticket._future.result(timeout=3)
            barrier = Barrier(2)
            def claim():
                barrier.wait(timeout=3)
                try:return ticket.claim()
                except RuntimeError:return None
            a,b=pool.submit(claim),pool.submit(claim)
            values=[x for x in (a.result(timeout=3),b.result(timeout=3)) if x is not None]
            assert len(values)==1
            values[0].close()


def test_prepare_failure_propagates_and_closes_private_session(monkeypatch):
    import stack_compiler.prefill as module
    made=[]
    class FailingRequest(StackRequest):
        def __init__(self,schema):super().__init__(schema);made.append(self)
        def prepare_cpu(self,*args,**kwargs):raise RuntimeError('injected preparation failure')
    monkeypatch.setattr(module,'StackRequest',FailingRequest)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with PrefillPreparation.submit(pool,schema=compile_lazy()) as ticket:
            with pytest.raises(RuntimeError,match='injected'):ticket.claim(timeout=3)
        assert len(made)==1 and made[0].closed


def test_prefix_is_snapshotted_and_long_horizon_only_extends_needed_rows():
    schema=compile_lazy({'const':'x'*400});prefix=[ord('"')]
    with ThreadPoolExecutor(max_workers=1) as pool:
        with PrefillPreparation.submit(pool,schema=schema,prefix=prefix,horizon=8) as ticket:
            prefix.append(ord('!'))
            with ticket.claim(timeout=3) as ready:
                assert ready.request.revision==1
                first=ready.take_canvas(8);first.close()
                before=ready.request.session.stats()['token_row_miss']
                assert before==9
                ready.request.advance([ord('x')]*4)
                next_canvas=ready.take_canvas(8)
                assert ready.request.session.stats()['token_row_miss']==before+4
                next_canvas.close()


@pytest.mark.parametrize('kwargs', [dict(),dict(schema=object(),compile_factory=lambda:None),
    dict(schema=object(),horizon=0),dict(schema=object(),horizon=True),
    dict(schema=object(),final=1),dict(schema=object(),prefix=[-1]),
    dict(compile_factory=3)])
def test_invalid_submission_is_rejected_before_work(kwargs):
    class NoSubmit:
        def submit(self,*args):raise AssertionError('invalid submission reached executor')
    with pytest.raises((TypeError,ValueError)):PrefillPreparation.submit(NoSubmit(),**kwargs)
