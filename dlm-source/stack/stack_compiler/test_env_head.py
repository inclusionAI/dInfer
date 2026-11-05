"""Env-aware templates/head against full closure and an independent JSON parser."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
import json
import random
import struct

import pytest

from .kimi import compile_json_runtime, encode_ordinary
from .native_v3.native_api import CachedHead, NativeError, Program, TemplateGraph, TokenProgram, Vocabulary
from .runtime import StackRequest
from .test_lazy_h32 import PIECES, full_window
from .test_template_graph import canonical_graph
from dconstrain._core.grammars.json import compile_schema_pda
from dconstrain._core.protocols.kimi.descriptor import ADAPTIVE_KIMI_SCHEMA_PROFILE

OBJECT = {'type': 'object', 'properties': {k: {'const': i} for i, k in enumerate('abcd')},
          'required': ['a', 'b'], 'additionalProperties': False}
NESTED = {'type': 'object', 'properties': {k: OBJECT for k in 'wxyz'},
          'required': ['w'], 'additionalProperties': False}


def compile_case(schema=OBJECT, *, order='any', template=True, horizon=1, cache=True):
    profile = replace(ADAPTIVE_KIMI_SCHEMA_PROFILE, property_order=order, whitespace='none')
    pieces = dict(PIECES)
    pieces.update({300: b'"a":0,', 301: b'"b":1}', 302: b'},"x":{', 303: b'"d":3,'})
    return compile_json_runtime(schema, pieces, eos_token_id=400, profile=profile,
        share_schema_graph=False, lazy_windows=True, template_graph=template,
        cache_first_canvas=cache, first_canvas_horizon=horizon, first_canvas_final=False)


def restricted_reference(session, window, horizon):
    """Restrict an independently completed graph to the requested BFS horizon."""
    view = window.compact_copy()
    labels = [repr(sorted(session.canonical(s))) for s in view['states']]
    rows = [[] for _ in labels]
    for src, group, dst in view['edges']: rows[src].append((group, dst))
    distance = {0: 0}; queue = deque([0]); edges = set()
    while queue:
        src = queue.popleft()
        if distance[src] == horizon: continue
        for group, dst in rows[src]:
            edges.add((labels[src], group, labels[dst]))
            if dst not in distance:
                distance[dst] = distance[src] + 1; queue.append(dst)
    return ({labels[x] for x in distance}, edges,
            {labels[x] for x in view['terminal'] if x in distance}, labels[0])


@pytest.mark.parametrize('order', ['schema', 'any'])
@pytest.mark.parametrize('template', [False, True])
@pytest.mark.parametrize('horizon', [1, 8, 32])
@pytest.mark.parametrize('prefix', [b'', b'{', b'{"a":0,'])
def test_both_orders_env_windows_match_exact_full_closure(order, template, horizon, prefix):
    shared = compile_case(order=order, template=template)
    request = StackRequest(shared); request.advance(prefix)
    expected = shared.program.session(tokens=shared.token_program)
    start = expected.advance(expected.start, encode_ordinary(prefix))
    actual = request.prepare_cpu(horizon, final=False)
    complete = full_window(expected, shared.vocabulary, start, horizon)
    assert canonical_graph(request.session, actual.window) == restricted_reference(expected, complete, horizon)
    assert shared.shared_graph is None
    if order == 'any':
        assert request.session.stats()['environment_nodes'] > 1
        assert shared.cached_head.stats()['env_completion_queries'] > 0


@pytest.mark.parametrize('order', ['schema', 'any'])
def test_acceptance_matches_independent_enumerated_parser(order):
    shared = compile_case(order=order)
    oracle = compile_schema_pda(OBJECT, profile=shared.profile, parameterized_any_order=False)
    for payload in (b'{"a":0,"b":1}', b'{"b":1,"a":0}', b'{"a":0}', b'{}',
                    b'{"a":0,"a":0,"b":1}', b'{"a":0,"b":2}', b'{"a":0,"b":1,"d":3}'):
        ref = oracle.transition_bytes(oracle.start_configuration(), payload)
        accepted = ref is not None and oracle.is_complete(ref)
        request = StackRequest(shared)
        try:
            request.advance(payload)
            request.advance([400]); actual = True
        except ValueError: actual = False
        assert actual == accepted, (order, payload)


def test_env_values_split_legal_edges_and_requests_remain_isolated():
    shared = compile_case(horizon=1)
    frozen = shared.cached_head.stats()
    a, b = StackRequest(shared), StackRequest(shared)
    assert a.session.head_stats()['private_envs'] == b.session.head_stats()['private_envs'] == 0
    assert a.prepare_cpu(1, final=False).graph is b.prepare_cpu(1, final=False).graph
    a.advance(b'{"a":0,'); b.advance(b'{"b":1,')
    assert a.session.canonical(a.state) != b.session.canonical(b.state)
    before_a = a.state
    with pytest.raises(ValueError): a.advance(b'"a":0')
    assert a.state == before_a
    a.advance(b'"b":1}'); b.advance(b'"a":0}')
    a.advance([400]); b.advance([400])
    assert a.session.head_stats()['private_envs'] > 0
    assert b.session.head_stats()['private_envs'] > 0
    assert shared.cached_head.stats() == frozen
    fresh = StackRequest(shared)
    assert fresh.session.head_stats()['private_envs'] == fresh.session.head_stats()['private_states'] == 0


def test_nested_env_cross_token_return_and_concurrent_private_extensions():
    shared = compile_case(NESTED, horizon=1); frozen = shared.cached_head.stats()
    def run(index):
        request = StackRequest(shared)
        request.advance(b'{"w":{')
        if index % 2: request.advance([300]); request.advance([301])
        else: request.advance(b'"b":1,"a":0}')
        # Close one env and bind a different child env across one token.
        request.advance(b',"x":{')
        request.advance([303]); request.advance(b'"b":1,"a":0}}'); request.advance([400])
        actual = request.prepare_cpu(8, final=False)
        stats = request.session.head_stats()
        assert stats['private_envs'] > 0
        assert request.session.template_stats()['bound_targets'] > 0
        assert shared.cached_head.stats() == frozen
        return canonical_graph(request.session, actual.window)
    with ThreadPoolExecutor(max_workers=4) as pool: results = list(pool.map(run, range(8)))
    assert all(x == results[0] for x in results)


def env_raw(nodes, specs):
    data = bytearray(b'NSRAW001')
    def u(*values): data.extend(struct.pack('<'+'I'*len(values), *values))
    u(0, len(nodes), len(specs))
    for fields, required in specs:
        words = (fields + 63)//64; u(fields, words)
        for i in range(words): data.extend(struct.pack('<Q', (required >> (64*i)) & ((1 << 64)-1)))
    for node in nodes:
        u(node.get('accept', 0)); eps=node.get('eps', ()); u(len(eps))
        for target in eps: u(target)
        calls=node.get('calls', ());u(len(calls))
        for child, ret in calls: u(child, ret)
        ops=node.get('choices', ());u(len(ops))
        for target, kind, spec, field in ops: u(target, kind, spec);data.extend(struct.pack('<i', field))
        edges=node.get('bytes', {});u(len(edges))
        for byte, row in edges.items():
            u(byte, len(row))
            for target, delta in row: u(target);data.extend(struct.pack('<i', delta))
    return Program(bytes(data), raw=True)


@pytest.mark.parametrize('required,selected,live', [(1,0,True), (2,0,False), (1 << 129,129,True), (1 << 129,0,False)])
def test_guarded_productivity_is_exact_including_cycles_and_multiword_masks(required, selected, live):
    program = env_raw([
        {'choices': [(1,0,0,-1)]}, {'bytes': {97: [(2,0)]}},
        {'eps': [2], 'choices': [(3,1,0,selected)]},
        {'bytes': {98: [(4,0)]}}, {'choices': [(5,3,0,-1)]}, {'accept': True},
    ], [(130,required)])
    vocab = Vocabulary([b'a', b'b', b'ab', None]); tokens = program.prepare_tokens(vocab)
    template = TemplateGraph(tokens); head = CachedHead(program,tokens,vocab,templates=template,horizon=1)
    request = head.session(); actual = request.lazy_window(vocab, 1, final=False)
    reference = program.session(tokens=tokens); full = full_window(reference,vocab,reference.start,1)
    assert canonical_graph(request,actual) == restricted_reference(reference,full,1)
    assert (0 in actual.compact_copy()['terminal']) == live
    assert request.head_stats()['private_envs'] == 0


def test_env_completion_witness_does_not_construct_future_token_rows():
    schema = {'type':'object','properties':{k:{'const':'x'*160} for k in 'abcd'},
              'required':['a','b'],'additionalProperties':False}
    shared = compile_case(schema,horizon=1)
    head = shared.cached_head.stats()
    assert head['prepared_rows'] == 1
    assert head['env_completion_queries'] > 0
    request = StackRequest(shared)
    request.advance(b'{"a":"xx')
    request.prepare_cpu(4,final=False).close()
    assert 0 < request.session.stats()['token_row_miss'] < 20
    # The root window already covers first-field environments. Only a later
    # field combination requires an additional request-private env node.
    assert request.session.head_stats()['shared_envs'] > 1
    request.advance(b'x'*158+b'","b":"')
    assert request.session.head_stats()['private_envs'] > 0
    assert shared.cached_head.stats() == head


def test_env_templates_survive_serialization_and_lifetime():
    shared = compile_case(horizon=1)
    program = Program(shared.program.dump())
    tokens = TokenProgram.hydrate(program,shared.vocabulary,shared.token_program.dump())
    templates = TemplateGraph(tokens)
    head = CachedHead(program,tokens,shared.vocabulary,templates=templates,horizon=1)
    native = head.session(); vocab = shared.vocabulary
    before = native.canonical(native.start)
    del head,templates,tokens,program,shared;gc.collect()
    assert native.canonical(native.start) == before
    start = native.advance(native.start,encode_ordinary(b'{"b":1,'))
    assert native.lazy_window(vocab,8,start=start,final=False).stats()['unique_cells'] > 1


@pytest.mark.parametrize('order',['schema','any'])
def test_factory_accepts_both_orders_for_selected_main_method(order):
    from .factory import StackBackendFactory
    from .test_factory_lifecycle import context
    profile=replace(ADAPTIVE_KIMI_SCHEMA_PROFILE,property_order=order)
    factory=StackBackendFactory(PIECES,vocabulary_size=401,eos_token_id=400,profile=profile,
        compile_options={'share_schema_graph':False,'lazy_windows':True,'template_graph':True,
                         'cache_first_canvas':True,'first_canvas_horizon':1})
    c=context(backend_config={'schema':OBJECT},vocabulary_size=401,canvas_length=1)
    a=factory.prepare_cpu(c,final=False)
    assert a.request.schema.profile.property_order==order
    assert a.request.schema.template_graph is not None and a.request.schema.cached_head is not None
    a.close();factory.close()


def test_larger_head_budget_is_carried_into_later_windows_and_explicit_limits_win():
    shared=compile_case(cache=False)
    shared.prepare_cached_head(horizon=1,state_cap=250000,edge_cap=8000000)
    request=StackRequest(shared)
    assert request.session._window_limits(None,None)==(250000,8000000)
    request.advance(b'{"a":0,')
    request.prepare_cpu(8,final=False).close()
    with pytest.raises(NativeError,match='cell cap'):
        request.session.lazy_window(shared.vocabulary,8,start=request.state,final=False,cell_cap=1)
    for limit in (True,8000001):
        with pytest.raises(ValueError,match='state cap'):
            CachedHead(shared.program,shared.token_program,shared.vocabulary,state_cap=limit)


@pytest.mark.parametrize('head_final',[False,True])
def test_request_cache_storage_grows_with_private_suffix_not_entire_head(head_final):
    schema=compile_case({'const':'x'*2500},cache=False)
    schema.prepare_cached_head(horizon=1024,final=head_final)
    request=StackRequest(schema)
    assert request.session.head_stats()['shared_states']>1000
    request.advance(b'"'+b'x'*1023)
    request.prepare_cpu(8,final=False).close()
    stats=request.session.head_stats()
    assert 0<stats['private_states']<=8
    assert stats['private_binding_slots']<=stats['private_states']
    assert stats['private_productivity_slots']<=stats['private_states']
    assert stats['shared_productivity_memos']<=1
    fresh=StackRequest(schema)
    assert fresh.session.head_stats()['private_binding_slots']==fresh.session.head_stats()['private_productivity_slots']==0
