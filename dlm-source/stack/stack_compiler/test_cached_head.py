"""Cold bounded graph sharing with isolated incremental request extensions."""
from concurrent.futures import ThreadPoolExecutor
import gc
import random

import pytest

from .kimi import compile_json_runtime
from .native_v3.native_api import NativeError, Vocabulary
from .runtime import StackRequest
from .test_lazy_h32 import PIECES, SCHEMA
from .test_template_graph import canonical_graph


def compiled(schema=SCHEMA, *, template=False, horizon=8, final=False):
    pieces = dict(PIECES)
    pieces.update({300: b'"x"],"b":[', 301: b'"a",', 302: b']]', 304: b'"a"'})
    return compile_json_runtime(schema, pieces, eos_token_id=400,
        share_schema_graph=False, lazy_windows=True, template_graph=template,
        cache_first_canvas=True, first_canvas_horizon=horizon, first_canvas_final=final)


@pytest.mark.parametrize('template', [False, True])
def test_first_graph_is_shared_without_cloning_mutable_request_state(template):
    schema = compiled(template=template)
    before = schema.cached_head.stats()
    a, b = StackRequest(schema), StackRequest(schema)
    x, y = a.prepare_cpu(8, final=False), b.prepare_cpu(8, final=False)
    assert x is not y and a.session is not b.session
    assert x.graph is y.graph is schema.cached_head_graph
    assert x.memberships is y.memberships is schema.cached_head_members
    assert x.window is y.window is schema.cached_head.window
    for request in (a, b):
        assert request.cached_head_hits == 1
        stats = request.session.head_stats()
        assert stats['private_states'] == stats['private_stacks'] == 0
        assert request.session.stats()['token_row_miss'] == 0
        assert request.session.stats()['token_program_applications'] == 0
    a.advance(b'{"a":[')
    with pytest.raises(RuntimeError, match='stale'): x.check()
    y.check(); a.close(); y.check(); x.close(); y.close()
    assert schema.cached_head.stats() == before
    assert b.state == schema.cached_head.start


@pytest.mark.parametrize('template', [False, True])
@pytest.mark.parametrize('final', [False, True])
@pytest.mark.parametrize('h', [1, 8, 32, 128])
def test_mismatched_window_and_prefix_use_exact_shared_rows_plus_private_extensions(template, final, h):
    schema = compiled(template=template)
    snapshot = schema.cached_head.stats()
    for prefix in (b'', b'{"a":["x"],"b":['):
        request = StackRequest(schema); request.advance(prefix)
        original = schema.program.session(tokens=schema.token_program)
        start = original.start
        for token in prefix: start = original.token_target(schema.vocabulary, start, schema.mapping.local_ids[token])
        actual = request.prepare_cpu(h, final=final)
        expected = original.lazy_window(schema.vocabulary, h, start=start, final=final)
        assert canonical_graph(request.session, actual.window) == canonical_graph(original, expected)
        assert schema.cached_head.stats() == snapshot
        actual.close(); request.close()


@pytest.mark.parametrize('template', [False, True])
def test_long_schema_extends_only_missing_rows_and_does_not_defer_full_copy(template):
    schema = compiled({'const': 'x'*400}, template=template)
    assert schema.cached_head.stats()['prepared_rows'] == 8
    request = StackRequest(schema)
    request.prepare_cpu(8, final=False).close()
    assert request.session.head_stats()['private_states'] == 0
    assert request.session.stats()['token_row_miss'] == 0
    request.advance(b'"xxx')
    request.prepare_cpu(8, final=False).close()
    assert request.session.stats()['token_row_miss'] == 4
    assert request.session.head_stats()['private_states'] == 4
    request.advance(b'xxxx')
    request.prepare_cpu(8, final=False).close()
    assert request.session.stats()['token_row_miss'] == 8
    assert request.session.head_stats()['private_states'] == 8
    fresh = StackRequest(schema)
    assert fresh.session.head_stats()['private_states'] == fresh.session.stats()['token_row_miss'] == 0
    assert schema.cached_head.stats()['prepared_rows'] == 8


@pytest.mark.parametrize('template', [False, True])
def test_concurrent_requests_and_rejected_prefix_cannot_mutate_shared_head(template):
    schema = compiled(template=template, horizon=1)
    baseline = schema.cached_head.stats()
    def run(index):
        request = StackRequest(schema)
        prefix = b'{"a":["x"],"b":[' if index%2 else b'{"a":['
        request.advance(prefix)
        previous = request.state
        with pytest.raises(ValueError): request.advance([400, 999999])
        assert request.state == previous
        actual = request.prepare_cpu(16, final=False)
        result = canonical_graph(request.session, actual.window)
        assert request.session.head_stats()['private_states'] > 0
        actual.close(); request.close(); return result
    with ThreadPoolExecutor(max_workers=4) as pool: results = list(pool.map(run, range(12)))
    assert all(results[i] == results[i%2] for i in range(12))
    assert schema.cached_head.stats() == baseline


def test_shared_prefix_lifetime_and_equivalent_vocabulary_identity():
    schema = compiled({'type': 'boolean'}, horizon=1)
    request = StackRequest(schema)
    native = request.session
    expected = native.canonical(native.start)
    # Same fingerprint with a distinct Vocabulary handle must remain valid.
    from .kimi import encode_ordinary
    pieces = dict(PIECES);pieces.update({300: b'"x"],"b":[',301:b'"a",',302:b']]',304:b'"a"'})
    same = Vocabulary([encode_ordinary(pieces[t]) for t in sorted(pieces)] + [bytes((1,0))])
    value = native.token_target(same, native.start, schema.mapping.local_ids[ord('t')])
    assert value
    request.close();del schema,request;gc.collect()
    assert native.canonical(native.start) == expected
    native.lazy_window(same, 8, start=value, final=False)


@pytest.mark.parametrize('final', [False, True])
def test_cached_and_extended_numeric_semantics(final):
    schema = compiled({'type':'array','items':{'type':'boolean'}},template=True,horizon=1)
    request = StackRequest(schema);request.advance(b'[')
    original = schema.program.session(tokens=schema.token_program)
    start = original.token_target(schema.vocabulary,original.start,schema.mapping.local_ids[ord('[')])
    a = request.prepare_cpu(7, final=final).window
    b = original.lazy_window(schema.vocabulary,7,start=start,final=final)
    rng=random.Random(51);weights=[[rng.random()+.01 for _ in range(schema.vocabulary.count)] for _ in range(7)]
    x,y=a.solve(weights),b.solve(weights)
    assert x['z'] > 0
    assert x['z'] == pytest.approx(y['z'],rel=1e-12,abs=1e-14)
    assert x['winner'][1] == y['winner'][1]
    for left,right in zip(x['marginals'],y['marginals']): assert left == pytest.approx(right,rel=1e-12,abs=1e-14)


def test_budget_failure_does_not_publish_partial_head():
    schema=compile_json_runtime(SCHEMA,PIECES,eos_token_id=400,share_schema_graph=False,lazy_windows=True)
    with pytest.raises(NativeError): schema.prepare_cached_head(state_cap=2)
    assert schema.cached_head is None
    request=StackRequest(schema);request.prepare_cpu(8,final=False).close()
    schema.prepare_cached_head(horizon=8)
    with pytest.raises(ValueError,match='already published'):schema.prepare_cached_head(horizon=16)


def test_preexisting_session_does_not_use_other_registry_ids_and_frozen_stats_are_safe():
    schema=compile_json_runtime(SCHEMA,PIECES,eos_token_id=400,share_schema_graph=False,lazy_windows=True)
    old=StackRequest(schema)
    # Populate private IDs in a different traversal order before publishing.
    old.advance(b'{"a":["z"],"b":[')
    old.state=old.session.start
    schema.prepare_cached_head(horizon=8)
    actual=old.prepare_cpu(8,final=False)
    assert old.cached_head_hits == 0
    reference=schema.program.session(tokens=schema.token_program)
    assert canonical_graph(old.session,actual.window) == canonical_graph(reference,reference.lazy_window(schema.vocabulary,8,final=False))
    full=compile_json_runtime({'type':'boolean'},PIECES,eos_token_id=400)
    session=full.new_session()
    assert not any(session.head_stats().values())
    assert not any(session.template_stats().values())
