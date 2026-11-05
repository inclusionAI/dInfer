"""All-token graph bisimulation against the original concrete-state builder."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import random
import pytest
from stack_compiler.test_env_head import compile_case, OBJECT, NESTED, env_raw
from stack_compiler.runtime import StackRequest
from stack_compiler.native_v3.native_api import Vocabulary, NativeError


def assert_same_graph(a, b):
    def read(w):
        g=w.gpu_layout();rows=[{} for _ in range(g['cells'])]
        for source,group,target in g['edges']:
            for token in g['groups'][group]:
                assert token not in rows[source] or rows[source][token]==target
                rows[source][token]=target
        return rows,set(g['terminal'])
    aa,at=read(a);bb,bt=read(b)
    horizon=a.gpu_layout()['horizon'];assert b.gpu_layout()['horizon']==horizon
    work=deque([(0,0,0)]);seen={(0,0)}
    while work:
        x,y,depth=work.popleft();assert (x in at)==(y in bt),(x,y,depth,'terminal')
        # Equivalent symbolic/concrete states may have different sharing and
        # shortest distances. Edges beyond this canvas's H are not its language.
        if depth==horizon:continue
        assert aa[x].keys()==bb[y].keys(),(x,y,'token domain',aa[x].keys()-bb[y].keys(),bb[y].keys()-aa[x].keys())
        for token in aa[x]:
            pair=aa[x][token],bb[y][token]
            if pair not in seen:seen.add(pair);work.append((*pair,depth+1))
    assert {x for x,y in seen}==set(range(len(aa)))
    assert {y for x,y in seen}==set(range(len(bb)))


@pytest.mark.parametrize('order',['schema','any'])
@pytest.mark.parametrize('final',[False,True])
@pytest.mark.parametrize('horizon',[1,8,32])
@pytest.mark.parametrize('schema,prefix',[(OBJECT,b''),(OBJECT,b'{"a":0,'),(OBJECT,b'{"b":1,'),(OBJECT,b'{"d":3,'),
    (NESTED,b'{"w":{"a":0,'),({'anyOf':[{'const':'x'},{'enum':['x','y']}]},b'')])
def test_all_token_rows(order,final,horizon,schema,prefix):
    if order=='schema' and prefix in [b'{"b":1,',b'{"d":3,']:pytest.skip('prefix violates schema order')
    shared=compile_case(schema,order=order)
    a,b=StackRequest(shared),StackRequest(shared);a.advance(prefix);b.advance(prefix)
    expected=a.session.lazy_window(shared.vocabulary,horizon,start=a.state,final=final)
    actual=b.session.factored_window(shared.vocabulary,horizon,start=b.state,final=final)
    assert_same_graph(expected,actual)


def test_different_samples_share_only_schema_and_keep_prefix_state_private():
    shared=compile_case();head=shared.cached_head.stats()
    prefixes=[b'{"a":0,',b'{"b":1,',b'{"a":0,"c":2,',b'{"d":3,"b":1,']
    def run(prefix):
        a,b=StackRequest(shared),StackRequest(shared);a.advance(prefix);b.advance(prefix)
        before=b.session.canonical(b.state)
        aa=a.session.lazy_window(shared.vocabulary,12,start=a.state,final=False)
        bb=b.session.factored_window(shared.vocabulary,12,start=b.state,final=False)
        assert_same_graph(aa,bb);assert b.session.canonical(b.state)==before
        return bb.factored_stats()
    with ThreadPoolExecutor(max_workers=4) as pool:
        stats=list(pool.map(run,prefixes))
    assert all(s['enabled']==1 for s in stats)
    assert shared.cached_head.stats()==head


@pytest.mark.parametrize('final',[False,True])
def test_posterior_and_map_are_unchanged(final):
    shared=compile_case({'type':'object','properties':{'a':{'type':'boolean'},'b':{'type':'boolean'}},
                         'additionalProperties':False})
    a,b=StackRequest(shared),StackRequest(shared);a.advance(b'{');b.advance(b'{')
    aa=a.session.lazy_window(shared.vocabulary,8,start=a.state,final=final)
    bb=b.session.factored_window(shared.vocabulary,8,start=b.state,final=final)
    rng=random.Random(728);weights=[[rng.random()+.1 for _ in range(shared.vocabulary.count)] for _ in range(8)]
    x,y=aa.solve(weights),bb.solve(weights)
    for k in ['z','beta_z']:assert x[k]==pytest.approx(y[k],rel=1e-12,abs=1e-14)
    assert x['winner'][0]==pytest.approx(y['winner'][0],rel=1e-12)
    assert x['winner'][1]==y['winner'][1]
    for left,right in zip(x['marginals'],y['marginals']):assert left==pytest.approx(right,rel=1e-12,abs=1e-14)


def test_mixed_environment_alternatives_keep_exact_union():
    p=env_raw([{'eps':[1,2]}, {'choices':[(3,0,0,-1)]}, {'choices':[(4,0,1,-1)]},
               {'bytes':{97:[(5,0)]}}, {'bytes':{97:[(6,0)]}},
               {'choices':[(7,3,0,-1)]}, {'choices':[(7,3,1,-1)]}, {'accept':True}],[(0,0),(0,0)])
    v=Vocabulary([b'a',None]);tokens=p.prepare_tokens(v)
    a,b=p.session(tokens=tokens),p.session(tokens=tokens)
    aa=a.lazy_window(v,3,final=False);bb=b.factored_window(v,3,final=False)
    assert_same_graph(aa,bb);assert bb.factored_stats()['enabled']==1


def test_limits_raise_without_changing_authoritative_prefix():
    shared=compile_case();r=StackRequest(shared);before=r.session.canonical(r.state)
    with pytest.raises(NativeError,match='cell cap'):
        r.session.factored_window(shared.vocabulary,32,start=r.state,final=False,cell_cap=2)
    assert r.session.canonical(r.state)==before
    good=r.session.factored_window(shared.vocabulary,8,start=r.state,final=False)
    assert_same_graph(good,r.session.lazy_window(shared.vocabulary,8,start=r.state,final=False))


@pytest.mark.parametrize('horizon',[8,32])
@pytest.mark.parametrize('cut',[0,4,12,18,25])
def test_counter_decimal_return_and_new_canvas_prefix(horizon,cut):
    from stack_compiler.test_kimi_counter import shared,SB,CB,AB,CE,SE
    schema=shared(start=9,budget=64)
    tokens=[SB,CB,*b'functions.f:9',AB,*b'{"a":0,"b":1}',CE,CB,*b'functions.g:10',AB,*b'"x"',CE,SE]
    a,b=StackRequest(schema),StackRequest(schema);a.advance(tokens[:cut]);b.advance(tokens[:cut])
    aa=a.session.lazy_window(schema.vocabulary,horizon,start=a.state,final=False)
    bb=b.session.factored_window(schema.vocabulary,horizon,start=b.state,final=False)
    assert_same_graph(aa,bb)


def test_native_preferred_export_matches_existing_member_remapping():
    import numpy as np
    from stack_compiler.assets import PackedGraph
    schema=compile_case();r=StackRequest(schema)
    wide=r.session.factored_window(schema.vocabulary,32,start=r.state,final=False)
    full=PackedGraph.read(wide.packed_graph(schema.token_program))
    narrow=r.session.factored_window(schema.vocabulary,1,start=r.state,final=False)
    original=PackedGraph.read(narrow.packed_graph(schema.token_program))
    mapped=PackedGraph.read(narrow.packed_graph_preferred(schema.token_program,full.group_ids))
    expected=original.edges.copy();expected[:,1]=np.searchsorted(full.group_ids,original.group_ids)[expected[:,1]]
    assert np.array_equal(mapped.group_ids,full.group_ids)
    assert np.array_equal(mapped.edges,expected)
    assert np.array_equal(mapped.terminal,original.terminal)
    with pytest.raises(NativeError,match='preferred group'):
        narrow.packed_graph_preferred(schema.token_program,np.array([2**32-1],dtype='<u4'))


@pytest.mark.parametrize('prefix',[b'',b'{"b":1,',b'{"d":3,"b":1,'])
def test_adaptive_small_path_preserves_prefix_and_language(prefix):
    shared=compile_case();a,b=StackRequest(shared),StackRequest(shared)
    a.advance(prefix);b.advance(prefix);before=b.session.canonical(b.state)
    expected=a.session.lazy_window(shared.vocabulary,32,start=a.state,final=False)
    actual=b.session.adaptive_window(shared.vocabulary,32,start=b.state,final=False)
    assert_same_graph(expected,actual)
    assert b.session.canonical(b.state)==before
    assert actual.factored_stats()['enabled']==0


def test_range_blob_preserves_exact_expanded_applications():
    import struct
    import numpy as np
    from stack_compiler.assets import PackedGraph,RangedGraph
    ranges=np.array([[0,3,0,1,1],[3,2,1,0,0]],dtype='<u4')
    payload=b'NSRNG003'+struct.pack('<8I',8,4,5,1,2,1,2,0)+ranges.tobytes()+struct.pack('<3I',3,9,17)
    graph=PackedGraph.read(payload);assert isinstance(graph,RangedGraph)
    assert graph.edge_count==5
    assert graph.edges.tolist()==[[0,1,1],[1,1,2],[2,1,3],[1,0,0],[2,0,1]]
    assert graph.group_ids.tolist()==[9,17] and graph.terminal.tolist()==[3]
    with pytest.raises(ValueError):PackedGraph.read(payload[:-1])
