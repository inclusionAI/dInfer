"""Full-closure, language, cap fallback and immutable ownership regression gates."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc

import pytest

from .kimi import compile_json_runtime
from .native_v3.native_api import FrozenGraph, NativeError, Program
from .runtime import StackRequest
from .test_packed_assets import assert_columns
from dconstrain._core.protocols.kimi.descriptor import ADAPTIVE_KIMI_SCHEMA_PROFILE

PIECES = {i: bytes([i]) for i in range(256)}
SCHEMA = {'type': 'object', 'properties': {'a': {'type': 'array', 'items': {'type': 'boolean'}}},
          'required': ['a'], 'additionalProperties': False}


def compile_shared(schema=SCHEMA, **kw):
    return compile_json_runtime(schema, PIECES, eos_token_id=256, **kw)


@pytest.mark.parametrize('h', [1, 32, 256])
@pytest.mark.parametrize('final', [False, True])
def test_closed_graph_matches_private_rows_after_real_prefix_changes(h, final):
    shared = compile_shared()
    assert shared.shared_graph_metrics['status'] == 'ready'
    before = shared.shared_graph.stats()
    request = StackRequest(shared)
    private = shared.program.session(tokens=shared.token_program)
    state = private.start
    for suffix in (b'', b'{"a":[', b'true,', b'false]}'):
        request.advance(suffix)
        for token in suffix:
            state = private.token_target(shared.vocabulary, state, shared.mapping.local_ids[token])
        assert request.session.canonical(request.state) == private.canonical(state)
        canvas = request.prepare_cpu(h, final=final)
        if final:
            reference = private.window(shared.vocabulary, h, start=state, final=True)
        else:
            from .native_v3.native_api import LIB, Window, check
            reference = Window(check(LIB.ns_productive_window(private.handle, shared.vocabulary.handle,
                None, state, 0, h, 100_000, 5_000_000)), shared.vocabulary.count)
        assert canvas.window.gpu_layout() == reference.gpu_layout()
        assert_columns(canvas, shared.token_ids)
        canvas.close()
    stats = request.session.stats()
    assert stats['shared_schema_graph'] and stats['token_row_hit'] > 0
    assert all(stats[key] == 0 for key in ('token_row_miss', 'token_program_applications',
        'residual_dispatches', 'return_stack_nodes', 'configuration_count', 'byte_miss'))
    assert shared.shared_graph.stats() == before


def test_precompile_is_full_closure_beyond_h256_and_handles_dead_schema():
    shared = compile_shared({'const': 'x' * 320})
    assert shared.shared_graph.stats()['reachable_rows'] > 256
    request = StackRequest(shared)
    request.advance(b'"' + b'x' * 300)
    canvas = request.prepare_cpu(32)
    assert canvas.graph.terminal.size > 0
    request.advance(b'x' * 20 + b'"')
    request.advance([256])
    assert request.session.stats()['token_row_miss'] == 0
    empty = compile_shared(False)
    a = StackRequest(empty).prepare_cpu(32, final=False)
    assert a.graph.terminal.size == 0


@pytest.mark.parametrize('limit', [dict(state_cap=2), dict(edge_cap=1), dict(byte_cap=1), dict(work_cap=1)])
def test_caps_publish_nothing_and_keep_exact_private_fallback(limit):
    shared = compile_shared(shared_graph_limits=limit)
    assert shared.shared_graph is None
    assert shared.shared_graph_metrics['status'] == 'fallback'
    assert shared.shared_graph_metrics['reason'].startswith('schema graph unavailable: ')
    assert not shared.cpu_assets._memberships
    request = StackRequest(shared)
    request.advance(b'{"a":[true,false]}')
    request.advance([256])
    canvas = request.prepare_cpu(4)
    assert canvas.graph.terminal.size > 0
    assert request.session.stats()['token_row_miss'] > 0


def test_anyorder_and_guarded_protocol_stay_private_and_unexpected_errors_propagate(monkeypatch):
    shared = compile_shared(profile=replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order='any'))
    assert shared.shared_graph is None and shared.shared_graph_metrics['status'] == 'private'
    from .test_kimi_runtime import fixture
    guarded, _, _, _ = fixture()
    assert guarded.prepare_shared_graph()['status'] == 'private'
    assert guarded.shared_graph is None
    frozen = compile_shared()
    with pytest.raises(ValueError, match='private mutable session'):
        guarded.guard.window(frozen.new_session(), frozen.vocabulary,
                             frozen.shared_graph.start, guarded.guard.start, 32)
    def broken(*args, **kwargs):
        raise NativeError('invalid graph rather than a budget limit')
    monkeypatch.setattr(FrozenGraph, 'prepare', broken)
    with pytest.raises(NativeError, match='invalid graph'):
        compile_shared()


@pytest.mark.parametrize('limits', [dict(state_cap=0), dict(work_cap=-1), dict(byte_cap=True), dict(unknown_cap=2)])
def test_invalid_limits_are_not_silent_runtime_fallback(limits):
    with pytest.raises((ValueError, TypeError)):
        compile_shared(shared_graph_limits=limits)


def test_concurrent_requests_share_no_mutable_cursor_or_counters_and_cold_never_repeats(monkeypatch):
    shared = compile_shared()
    before = shared.shared_graph.stats()
    requests = [StackRequest(shared) for _ in range(16)]
    assert len({r.session.handle for r in requests}) == len(requests)
    assert all(r.session.graph is shared.shared_graph for r in requests)
    def forbidden(*args, **kwargs):
        raise AssertionError('cold compiler reached from request')
    monkeypatch.setattr(FrozenGraph, 'prepare', forbidden)
    monkeypatch.setattr(Program, 'prepare_tokens', forbidden)
    def work(item):
        i, request = item
        if i % 2:
            request.advance(b'{"a":[')
        canvas = request.prepare_cpu(32, final=bool(i % 3))
        assert_columns(canvas, shared.token_ids)
        canvas.close()
        return request.state, request.session.stats()['token_row_miss']
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(work, enumerate(requests)))
    assert all(misses == 0 for state, misses in results)
    assert all(state == shared.shared_graph.start for state, _ in results[::2])
    assert all(state != shared.shared_graph.start for state, _ in results[1::2])
    assert shared.shared_graph.stats() == before
    first = requests[0]
    saved = (first.state, first.revision)
    with pytest.raises(ValueError):
        first.advance([ord('{'), ord('!')])
    assert (first.state, first.revision) == saved
    for request in requests:
        request.close()


def test_window_keeps_frozen_owner_alive_after_all_requests_and_schema_are_gone():
    shared = compile_shared()
    request = StackRequest(shared)
    window = request.window(32)
    expected = window.gpu_layout()
    request.close()
    del request, shared
    gc.collect()
    assert window.gpu_layout() == expected
