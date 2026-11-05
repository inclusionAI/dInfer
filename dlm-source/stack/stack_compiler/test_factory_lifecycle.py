"""Request identity, lease, replay and cancellation gates for service reuse."""
from types import SimpleNamespace
import pytest

from .factory import StackBackendFactory
from .runtime import StackRequest


def context(**changes):
    args = dict(backend_config={'schema': {'type': 'boolean'}}, vocabulary_size=10,
                canvas_length=32, device='cpu', committed_prefix=(),
                request_id='one', request_slot=0, admission_generation=1, block_index=0)
    args.update(changes)
    return SimpleNamespace(**args)


def factory(**changes):
    return StackBackendFactory({2: b'true', 3: b'false'}, vocabulary_size=10,
                               eos_token_id=9, **changes)


def test_reuse_only_committed_suffix_and_idempotent_release(monkeypatch):
    f = factory()
    a = f.prepare_cpu(context())
    request, session = a.request, a.request.session
    with pytest.raises(RuntimeError, match='leased'):
        f.prepare_cpu(context())
    a.close(); a.close()
    seen = []
    original = StackRequest.advance
    def record(self, ids):
        seen.append(tuple(ids))
        return original(self, ids)
    monkeypatch.setattr(StackRequest, 'advance', record)
    b = f.prepare_cpu(context(block_index=1, committed_prefix=(2,)))
    assert b.request is request and b.request.session is session
    assert seen == [(2,)]
    b.close()
    c = f.prepare_cpu(context(block_index=1, committed_prefix=(2,)))
    assert seen == [(2,), ()]
    assert c.request.session is session
    with pytest.raises(RuntimeError, match='closed'):
        a.check()
    c.close(); f.close()


@pytest.mark.parametrize('changes', [
    {'block_index': 0, 'committed_prefix': (2,)},
    {'block_index': 2, 'committed_prefix': ()},
    {'block_index': 2, 'committed_prefix': (3,)},
    {'block_index': 1, 'committed_prefix': (2, 9)},
    {'device': 'cuda:0', 'block_index': 2, 'committed_prefix': (2,)},
    {'backend_config': {'schema': {'const': True}}, 'block_index': 2, 'committed_prefix': (2,)},
])
def test_reject_changed_admission_state(changes):
    f = factory()
    a = f.prepare_cpu(context(block_index=1, committed_prefix=(2,)))
    state = a.request.state
    a.close()
    with pytest.raises(ValueError):
        f.prepare_cpu(context(**changes))
    assert a.request.state == state
    f.close()


def test_new_identity_generation_and_legacy_context_isolate_sessions():
    f = factory()
    a = f.prepare_cpu(context())
    b = f.prepare_cpu(context(admission_generation=2))
    c = f.prepare_cpu(context(request_id='two'))
    old = context()
    del old.request_id
    d, e = f.prepare_cpu(old), f.prepare_cpu(old)
    assert len({id(x.request.session) for x in (a,b,c,d,e)}) == 5
    assert len({id(x.request.schema) for x in (a,b,c,d,e)}) == 1
    for x in (a,b,c,d,e): x.close()
    assert d.request.closed and e.request.closed
    f.close()


def test_active_fallback_not_evicted_and_factory_close_invalidates_all():
    f = factory(request_capacity=1)
    a = f.prepare_cpu(context())
    b = f.prepare_cpu(context(request_id='two'))
    assert len(f._requests) == 1
    with pytest.raises(RuntimeError, match='leased'):
        f.prepare_cpu(context(request_id='two'))
    a.check(); b.check()
    f.close()
    for x in (a,b):
        with pytest.raises(RuntimeError, match='closed'): x.check()
        x.close()
    assert not f._active
    with pytest.raises(RuntimeError, match='closed'): f.prepare_cpu(context())


def test_idle_eviction_explicit_release_and_schema_pinning():
    f = factory(schema_capacity=1, request_capacity=2)
    a = f.prepare_cpu(context()); session = a.request.session; a.close()
    b = f.prepare_cpu(context(request_id='two', backend_config={'schema': {'const': True}}))
    b.close()
    c = f.prepare_cpu(context(block_index=1, committed_prefix=(2,)))
    assert c.request.session is session
    assert c.request.schema is a.request.schema
    c.close()
    d = f.prepare_cpu(context(request_id='three'))
    assert b.request.closed
    f.release_request(request_id='three', request_slot=0, admission_generation=1)
    with pytest.raises(RuntimeError, match='closed'): d.check()
    d.close(); f.close()


def test_failed_replay_is_atomic_and_failed_bind_retry_does_not_double_replay():
    f = factory()
    a = f.prepare_cpu(context()); a.close()
    with pytest.raises(ValueError):
        f.prepare_cpu(context(block_index=1, committed_prefix=(2,3)))
    assert a.request.revision == 0
    with pytest.raises(ValueError):
        f.prepare_cpu(context(block_index=1, committed_prefix=(2,), canvas_length=0))
    assert a.request.revision == 1
    b = f.prepare_cpu(context(block_index=1, committed_prefix=(2,)))
    assert b.request.revision == 1
    b.close(); f.close()


def test_gpu_binding_close_drives_same_request_reuse_on_cpu():
    import torch
    f = factory()
    a = f(context(canvas_length=2))
    assert a.accepts(torch.tensor([2,9]))
    session = a.request.session
    a.close()
    b = f(context(canvas_length=2, block_index=1, committed_prefix=(2,)))
    assert b.request.session is session
    assert b.accepts(torch.tensor([9,9]))
    b.close(); f.close()


def test_factory_close_also_invalidates_legacy_unretained_canvases():
    f = factory()
    old = context()
    del old.request_id
    canvas = f.prepare_cpu(old)
    f.close()
    with pytest.raises(RuntimeError, match='closed'):
        canvas.check()
    canvas.close()
