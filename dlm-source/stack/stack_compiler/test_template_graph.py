"""Templates are checked against the original private interpreter, not themselves."""
from dataclasses import replace
import random

import pytest

from .kimi import compile_json_runtime
from .native_v3.native_api import NativeError, TemplateGraph, Vocabulary
from .runtime import StackRequest
from .test_lazy_h32 import PIECES, SCHEMA, raw
from dconstrain._core.protocols.kimi.descriptor import ADAPTIVE_KIMI_SCHEMA_PROFILE


def canonical_graph(session, window):
    view = window.compact_copy()
    states = [repr(sorted(session.canonical(s))) for s in view['states']]
    return (set(states), {(states[s], group, states[t]) for s, group, t in view['edges']},
            {states[i] for i in view['terminal']}, states[0])


@pytest.mark.parametrize('schema,prefix', [
    (SCHEMA, b''), (SCHEMA, b'{"a":["x"],"b":['),
    ({'type': 'string'}, b'"a'), ({'type': 'integer'}, b'-'),
    ({'const': 'x' * 120}, b'"' + b'x' * 100), (False, b''),
    ({'anyOf': [{'const': 'x'}, {'enum': ['x', 'yz']}]}, b''),
    ({'type': 'array', 'items': {'type': 'array', 'items': {'type': 'string'}}}, b'[['),
])
@pytest.mark.parametrize('h', [1, 8, 32])
@pytest.mark.parametrize('final', [True, False])
def test_schema_windows_match_original_interpreter(schema, prefix, h, final):
    pieces = dict(PIECES)
    pieces.update({300: b'"x"],"b":[', 301: b'"a",', 302: b']]', 304: b'"a"'})
    shared = compile_json_runtime(schema, pieces, eos_token_id=400,
        share_schema_graph=False, lazy_windows=True, template_graph=True)
    program, tokens = shared.program.dump(), shared.token_program.dump()
    template_stats = shared.template_graph.stats()
    for _ in range(2):
        request = StackRequest(shared)
        reference = shared.program.session(tokens=shared.token_program)
        # Byte replay is independent of template row binding.
        request.state = request.session.advance(request.state, b''.join(bytes((0, b)) for b in prefix))
        start = reference.advance(reference.start, b''.join(bytes((0, b)) for b in prefix))
        actual = request.window(h, final=final)
        expected = reference.lazy_window(shared.vocabulary, h, start=start, final=final)
        assert canonical_graph(request.session, actual) == canonical_graph(reference, expected)
        assert shared.template_graph.stats() == template_stats
        request.close()
    assert shared.shared_graph is None
    assert shared.program.dump() == program and shared.token_program.dump() == tokens


def test_return_holes_bind_different_actual_callers_and_cross_token_boundaries():
    p = raw([{'bytes': {97: [(1, 0)], 98: [(2, 0)]}},
             {'calls': [(3, 5)]}, {'calls': [(3, 7)]},
             {'bytes': {120: [(4, 0)]}}, {'accept': True},
             {'bytes': {121: [(6, 0)]}}, {'accept': True},
             {'bytes': {122: [(6, 0)]}}])
    v = Vocabulary([b'a', b'b', b'x', b'y', b'z', b'xy', b'xz', b'axy', b'bxz', b'', None])
    t = p.prepare_tokens(v); g = TemplateGraph(t)
    assert g.stats()['return_holes'] > 0
    for prefix, allowed, rejected in [(0, 5, 6), (1, 6, 5)]:
        bound = p.session(tokens=t); bound.bind_templates(g)
        original = p.session(tokens=t)
        a = bound.token_target(v, bound.start, prefix)
        b = original.token_target(v, original.start, prefix)
        assert bound.token_target(v, a, allowed)
        assert not bound.token_target(v, a, rejected)
        assert canonical_graph(bound, bound.lazy_window(v, 4, start=a, final=False)) == \
            canonical_graph(original, original.lazy_window(v, 4, start=b, final=False))
        stats = bound.template_stats()
        assert stats['return_holes'] + stats['return_dispatches'] > 0


def test_depth_guard_filters_invalid_path_and_keeps_live_alternative():
    p = raw([{'eps': [1, 4]}, {'bytes': {97: [(2, -1)]}},
             {'bytes': {98: [(3, 1)]}}, {'accept': True}, {'bytes': {122: [(3, 0)]}}])
    v = Vocabulary([b'a', b'b', b'z', b'ab', b'', None]); t = p.prepare_tokens(v); g = TemplateGraph(t)
    bound = p.session(tokens=t); bound.bind_templates(g); original = p.session(tokens=t)
    for final in (False, True):
        a = bound.lazy_window(v, 3, final=final); b = original.lazy_window(v, 3, final=final)
        assert canonical_graph(bound, a) == canonical_graph(original, b)
    assert not bound.token_target(v, bound.start, 3)
    assert bound.token_target(v, bound.start, 2)


@pytest.mark.parametrize('final', [True, False])
def test_weights_paths_and_marginals_match(final):
    pieces = dict(PIECES); pieces.update({300: b'true', 301: b'false', 302: b'true', 303: b'[true]'})
    shared = compile_json_runtime({'type': 'array', 'items': {'type': 'boolean'}},
        pieces, eos_token_id=400, share_schema_graph=False, lazy_windows=True, template_graph=True)
    request = StackRequest(shared); original = shared.program.session(tokens=shared.token_program)
    a = request.window(4, final=final); b = original.lazy_window(shared.vocabulary, 4, final=final)
    rng = random.Random(301)
    weights = [[rng.random() + .01 for _ in range(shared.vocabulary.count)] for _ in range(4)]
    x, y = a.solve(weights), b.solve(weights)
    for key in ('z', 'beta_z'): assert x[key] == pytest.approx(y[key], rel=1e-12, abs=1e-14)
    assert x['winner'][0] == pytest.approx(y['winner'][0], rel=1e-12, abs=1e-14)
    assert x['winner'][1] == y['winner'][1]
    for l, r in zip(x['marginals'], y['marginals']): assert l == pytest.approx(r, rel=1e-12, abs=1e-14)


def test_budget_failure_does_not_publish_graph_and_binding_checks_identity():
    shared = compile_json_runtime(SCHEMA, PIECES, eos_token_id=400, share_schema_graph=False, lazy_windows=True)
    with pytest.raises(NativeError, match='template budget'):
        shared.prepare_template_graph(node_cap=1)
    assert shared.template_graph is None
    shared.prepare_template_graph()
    other = compile_json_runtime({'type': 'boolean'}, PIECES, eos_token_id=400, share_schema_graph=False)
    with pytest.raises(NativeError, match='identity/lifecycle'):
        other.new_session().bind_templates(shared.template_graph)


def test_environment_template_is_supported_and_shared_full_graph_is_rejected():
    profile = replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order='any')
    many = {'type': 'object', 'properties': {f'k{i}': {'type': 'boolean'} for i in range(20)},
            'additionalProperties': False}
    shared = compile_json_runtime(many, PIECES, eos_token_id=400, profile=profile,
        share_schema_graph=False, template_graph=True)
    assert shared.template_graph.stats()['nodes'] > 0
    with pytest.raises(ValueError, match='share_schema_graph=False'):
        compile_json_runtime(SCHEMA, PIECES, eos_token_id=400, template_graph=True)


@pytest.mark.parametrize('seed', range(32))
def test_random_shared_calls_ambiguous_callers_and_multiframe_tokens(seed):
    rng = random.Random(seed)
    nodes = [{}]
    def add(node):
        index = len(nodes); nodes.append(node); return index
    child = add({'bytes': {120: [(add({'accept': True}), 0)]}})
    for _ in range(3):
        accept = add({'accept': True})
        suffix_a = add({'bytes': {121: [(accept, 0)]}})
        suffix_b = add({'bytes': {120: [(accept, 0)]}})
        close_a = add({'bytes': {125: [(suffix_a, -1)]}})
        close_b = add({'bytes': {125: [(suffix_b, -1)]}})
        call_a = add({'calls': [(child, close_a)]})
        call_b = add({'calls': [(child, close_b)]})
        # Two actual callers can share the same consumed opening byte.
        child = add({'bytes': {123: [(call_a, 1), (call_b, 1)]}})
    nodes[0] = {'eps': [child]}
    p = raw(nodes)
    alphabet = b'{}xy'
    pieces = [bytes([b]) for b in alphabet]
    pieces += [bytes(rng.choice(alphabet) for _ in range(rng.randrange(2, 8))) for _ in range(40)]
    pieces += [b'x}y', b'x}x}y', b'{{{x}x}y}x', b'', None]
    v = Vocabulary(pieces); t = p.prepare_tokens(v); graph = TemplateGraph(t)
    bound = p.session(tokens=t); bound.bind_templates(graph); original = p.session(tokens=t)
    for final in (False, True):
        a = bound.lazy_window(v, 12, final=final); b = original.lazy_window(v, 12, final=final)
        assert canonical_graph(bound, a) == canonical_graph(original, b)
