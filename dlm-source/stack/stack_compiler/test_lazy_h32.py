"""Bounded topology against full token-graph productivity, including dead paths."""
from collections import deque
from dataclasses import replace
import random
import struct

import pytest

from .kimi import compile_json_runtime
from .native_v3.native_api import LIB, NativeError, Program, TokenProgram, Vocabulary, Window, check
from .runtime import StackRequest
from dconstrain._core.protocols.kimi.descriptor import ADAPTIVE_KIMI_SCHEMA_PROFILE

PIECES = {i: bytes([i]) for i in range(256)}
SCHEMA = {'type': 'object', 'properties': {
    'a': {'type': 'array', 'items': {'type': 'string'}},
    'b': {'type': 'array', 'items': {'type': 'string'}}},
    'required': ['a', 'b'], 'additionalProperties': False}


def full_window(session, vocabulary, start, h):
    return Window(check(LIB.ns_productive_window(session.handle, vocabulary.handle,
        None, start, 0, h, 100_000, 5_000_000)), vocabulary.count)


def assert_bounded_equivalent(bounded, full):
    """Compare every retained row/terminal to the exact full-closure oracle."""
    a, b = bounded.compact_copy(), full.compact_copy()
    rows = {state: [] for state in b['states']}
    for src, group, dst in b['edges']:
        rows[b['states'][src]].append((group, b['states'][dst]))
    distance = {b['states'][0]: 0}
    queue = deque(distance)
    expected = set()
    while queue:
        state = queue.popleft()
        if distance[state] == a['horizon']:
            continue
        for group, dst in rows[state]:
            expected.add((state, group, dst))
            if dst not in distance:
                distance[dst] = distance[state] + 1
                queue.append(dst)
    assert set(a['states']) == set(distance)
    assert {(a['states'][src], group, a['states'][dst]) for src, group, dst in a['edges']} == expected
    reference_terminal = {b['states'][i] for i in b['terminal']}
    assert {a['states'][i] for i in a['terminal']} == reference_terminal.intersection(distance)


@pytest.mark.parametrize('schema,prefix', [
    (SCHEMA, b''), (SCHEMA, b'{"a":["x"],"b":['),
    ({'type': 'string'}, b'"a'), ({'type': 'integer'}, b'-'),
    ({'const': 'x' * 320}, b'"' + b'x' * 290), (False, b''),
    ({'anyOf': [{'const': 'x'}, {'enum': ['x', 'yz']}]}, b''),
    ({'type': 'array', 'items': {'type': 'array', 'items': {'type': 'string'}}}, b'[['),
])
@pytest.mark.parametrize('h', [1, 8, 32])
def test_real_prefix_and_boundary_language_matches_full_graph(schema, prefix, h):
    pieces = dict(PIECES)
    pieces.update({300: b'"x"],"b":[', 301: b'"a",', 302: b']]', 304: b'"a"'})
    compiled = compile_json_runtime(schema, pieces, eos_token_id=400,
        share_schema_graph=False, lazy_windows=True)
    request = StackRequest(compiled)
    request.advance(prefix)
    bounded = request.window(h, final=False)
    assert compiled.shared_graph is None
    full = full_window(request.session, compiled.vocabulary, request.state, h)
    assert_bounded_equivalent(bounded, full)


def test_long_completion_does_not_materialize_future_rows_and_reuses_request_rows():
    compiled = compile_json_runtime({'const': 'x' * 400}, PIECES, eos_token_id=256,
        share_schema_graph=False, lazy_windows=True)
    request = StackRequest(compiled)
    a = request.window(8, final=False)
    assert request.session.stats()['token_row_miss'] == 8
    assert a.stats()['unique_cells'] == 9
    assert len(a.compact_copy()['terminal']) == 9
    request.window(8, final=False)
    assert request.session.stats()['token_row_miss'] == 8
    request.advance(b'"xxx')
    b = request.window(8, final=False)
    assert request.session.stats()['token_row_miss'] == 12
    full = full_window(request.session, compiled.vocabulary, request.state, 8)
    assert request.session.stats()['token_row_miss'] > 390
    assert_bounded_equivalent(b, full)


@pytest.mark.parametrize('final', [True, False])
def test_numerical_semantics_with_cycles_padding_and_multiple_token_spellings(final):
    pieces = dict(PIECES)
    pieces.update({300: b'true', 301: b'false', 302: b'true', 304: b'[true]'})
    # Atomic coverage plus longer/duplicate token spellings and EOS padding.
    compiled = compile_json_runtime({'type': 'array', 'items': {'type': 'boolean'}},
        pieces, eos_token_id=400, share_schema_graph=False, lazy_windows=True)
    request = StackRequest(compiled)
    request.advance(b'[')
    a = request.window(5, final=final)
    b = (request.session.window(compiled.vocabulary, 5, start=request.state, final=True) if final
         else full_window(request.session, compiled.vocabulary, request.state, 5))
    rng = random.Random(941)
    weights = [[rng.random() + .01 for _ in range(compiled.vocabulary.count)] for _ in range(5)]
    x, y = a.solve(weights), b.solve(weights)
    assert x['z'] == pytest.approx(y['z'], rel=1e-12)
    assert x['beta_z'] == pytest.approx(y['beta_z'], rel=1e-12)
    assert x['winner'][0] == pytest.approx(y['winner'][0], rel=1e-12)
    assert x['winner'][1] == y['winner'][1]
    for left, right in zip(x['marginals'], y['marginals']):
        assert left == pytest.approx(right, rel=1e-12, abs=1e-14)


def raw(nodes):
    data = bytearray(b'NSRAW001')
    def u(value):
        data.extend(struct.pack('<I', value))
    u(0); u(len(nodes)); u(0)
    for node in nodes:
        u(node.get('accept', 0))
        eps = node.get('eps', ())
        u(len(eps))
        for x in eps: u(x)
        calls = node.get('calls', ())
        u(len(calls))
        for x, ret in calls: u(x); u(ret)
        u(0)
        edges = node.get('bytes', {})
        u(len(edges))
        for byte, row in edges.items():
            u(byte); u(len(row))
            for x, delta in row: u(x); data.extend(struct.pack('<i', delta))
    return Program(bytes(data), raw=True)


def test_depth_underflow_and_live_alternative_are_exact():
    # abc has net depth zero but requires incoming depth one. z is feasible.
    p = raw([{'eps': [1, 4]}, {'bytes': {97: [(2, -1)]}},
             {'bytes': {98: [(3, 1)]}}, {'accept': True},
             {'bytes': {122: [(3, 0)]}}])
    v = Vocabulary([b'a', b'b', b'z', None])
    tokens = p.prepare_tokens(v)
    assert tokens.productivity_stats()['valid']
    s = p.session(tokens=tokens)
    a = s.lazy_window(v, 2, final=False)
    b = full_window(s, v, s.start, 2)
    assert_bounded_equivalent(a, b)
    p2 = raw([{'bytes': {97: [(1, 0)]}}, {'bytes': {98: [(2, -1)]}},
              {'bytes': {99: [(3, 1)]}}, {'accept': True}])
    v2 = Vocabulary([b'a', b'b', b'c', None]); t2 = p2.prepare_tokens(v2); s2 = p2.session(tokens=t2)
    a2 = s2.lazy_window(v2, 1, final=False)
    assert not a2.compact_copy()['terminal']
    assert_bounded_equivalent(a2, full_window(s2, v2, s2.start, 1))


@pytest.mark.parametrize('nodes,vocab,reason', [
    ([{'bytes': {97: [(1, 0), (1, 1)]}}, {'accept': True}], [b'a'], 'nonuniform'),
    ([{'bytes': {97: [(1, 0)]}}, {'bytes': {98: [(2, 0)]}}, {'accept': True}], [b'a', b'ab'], 'atomic'),
    ([{'bytes': {0: [(1, 0)]}}, {'accept': True}], [b'\x00a'], 'unaligned'),
])
def test_unsupported_proofs_fail_closed(nodes, vocab, reason):
    p = raw(nodes); v = Vocabulary(vocab); t = p.prepare_tokens(v)
    stats = t.productivity_stats()
    assert not stats['valid'] and reason in stats['reason']
    with pytest.raises(NativeError, match='certificate unavailable'):
        p.session(tokens=t).lazy_window(v, 1, final=False)


def test_environment_certificate_and_hydration_rebuilds_only_derived_summary():
    profile = replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order='any')
    many = {'type': 'object', 'properties': {f'k{i}': {'type': 'boolean'} for i in range(20)},
            'additionalProperties': False}
    guarded = compile_json_runtime(many, PIECES, eos_token_id=256, profile=profile,
        share_schema_graph=False, lazy_windows=True)
    assert guarded.token_program.productivity_stats()['valid']
    assert 'guarded env witness' in guarded.token_program.productivity_stats()['reason']
    compiled = compile_json_runtime(SCHEMA, PIECES, eos_token_id=256,
                                    share_schema_graph=False, lazy_windows=True)
    data = compiled.token_program.dump()
    tokens = TokenProgram.hydrate(compiled.program, compiled.vocabulary, data)
    assert tokens.dump() == data
    assert tokens.productivity_stats()['valid']
    session = compiled.program.session(tokens=tokens)
    a = session.lazy_window(compiled.vocabulary, 8, final=False)
    assert_bounded_equivalent(a, full_window(session, compiled.vocabulary, session.start, 8))


def test_explicit_route_cannot_silently_enable_eager_or_guard_bypass():
    with pytest.raises(ValueError, match='share_schema_graph=False'):
        compile_json_runtime(SCHEMA, PIECES, eos_token_id=256, lazy_windows=True)
    compiled = compile_json_runtime(SCHEMA, PIECES, eos_token_id=256,
                                    share_schema_graph=False, lazy_windows=True)
    with pytest.raises(ValueError, match='full schema graph'):
        compiled.prepare_shared_graph()
