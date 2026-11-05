"""Counter protocol and any-order envs against an independent envelope oracle."""
from dataclasses import replace
import random

import pytest

from .kimi_counter import compile_kimi_counter, prepare_counter_vocabulary
from .runtime import StackRequest
from .test_env_head import OBJECT
from .test_lazy_h32 import PIECES
from dconstrain._core.grammars.json import compile_schema_pda
from dconstrain._core.protocols.kimi.descriptor import (
    ADAPTIVE_KIMI_SCHEMA_PROFILE, SECTION_BEGIN, SECTION_END, CALL_BEGIN, ARGUMENT_BEGIN, CALL_END,
    KIMI_CONTROL_TOKEN_ID_BY_LITERAL)

CONTROL={name:KIMI_CONTROL_TOKEN_ID_BY_LITERAL[name] for name in (SECTION_BEGIN,SECTION_END,CALL_BEGIN,ARGUMENT_BEGIN,CALL_END)}
PAD=156910
SB,SE,CB,AB,CE=(CONTROL[name] for name in (SECTION_BEGIN,SECTION_END,CALL_BEGIN,ARGUMENT_BEGIN,CALL_END))
TOOLS=(('f',OBJECT),('g',{'const':'x'}))
PIECES2=dict(PIECES)
PIECES2.update({300:b'functions.f:0',301:b'{"a":0,"b":1}',302:b'functions.g:1',303:b'"x"',
               304:b'{"b":1,"a":0}',305:b'functions.f:1',306:b'functions.g:0'})


def shared(order='any',start=0,budget=32):
    profile=replace(ADAPTIVE_KIMI_SCHEMA_PROFILE,property_order=order)
    return compile_kimi_counter(TOOLS,PIECES2,pad_token_id=PAD,profile=profile,
        start_index=start,max_new_tokens=budget,first_canvas_horizon=1)


def oracle_accepts(seq,profile,start=0,budget=32):
    """Parse controls/header independently; parameter grammar is old core."""
    parsers={name:compile_schema_pda(schema,profile=profile,parameterized_any_order=False) for name,schema in TOOLS}
    seq=list(seq);pos=0;count=0
    if not seq or seq[pos]!=SB:return False
    pos+=1
    while pos<len(seq) and seq[pos]==CB:
        if count>=(budget-2)//5:return False
        pos+=1;header=bytearray()
        while pos<len(seq) and seq[pos] in PIECES2:header.extend(PIECES2[seq[pos]]);pos+=1
        if pos>=len(seq) or seq[pos]!=AB:return False
        expected={('functions.'+name+':'+str(start+count)).encode():name for name,_ in TOOLS}
        name=expected.get(bytes(header))
        if name is None:return False
        pos+=1;parameter=bytearray()
        while pos<len(seq) and seq[pos] in PIECES2:parameter.extend(PIECES2[seq[pos]]);pos+=1
        if pos>=len(seq) or seq[pos]!=CE:return False
        parser=parsers[name];state=parser.transition_bytes(parser.start_configuration(),bytes(parameter))
        if state is None or not parser.is_complete(state):return False
        count+=1;pos+=1
    if not count or pos>=len(seq) or seq[pos]!=SE:return False
    return all(t==PAD for t in seq[pos+1:])


def accepts(schema,seq):
    request=StackRequest(schema)
    try:request.advance(seq);request.advance([PAD]);return True
    except ValueError:return False


@pytest.mark.parametrize('order',['schema','any'])
def test_global_counter_and_argument_order_match_independent_oracle(order):
    schema=shared(order);one=[SB,CB,300,AB,301,CE,SE]
    two=[SB,CB,300,AB,301,CE,CB,302,AB,303,CE,SE]
    variants=[one,two,one[:-1]+[CB,306,AB,303,CE,SE],two[:7]+[306]+two[8:],
              [SB,CB,305,AB,301,CE,SE],one[:4]+[304]+one[5:],one+[PAD,PAD],
              one[:4]+list(b'{"a":0,"a":0,"b":1}')+one[5:],one[:4]+list(b'{"a":0}')+one[5:]]
    rng=random.Random(84);alphabet=list(PIECES2)+list(CONTROL.values())+[PAD]
    for seq in variants:
        assert accepts(schema,seq)==oracle_accepts(seq,schema.profile),(order,seq)
        for cut in range(len(seq)+1):assert accepts(schema,seq[:cut])==oracle_accepts(seq[:cut],schema.profile)
        for _ in range(8):
            mutated=seq.copy();mutated[rng.randrange(len(mutated))]=rng.choice(alphabet)
            assert accepts(schema,mutated)==oracle_accepts(mutated,schema.profile)


def test_counter_binds_after_head_and_persists_across_canvases_and_tool_change():
    schema=shared();baseline=schema.cached_head.stats();a,b=StackRequest(schema),StackRequest(schema)
    assert a.prepare_cpu(1,final=False).graph is b.prepare_cpu(1,final=False).graph
    a.advance([SB,CB,300,AB,301,CE]);a.prepare_cpu(2,final=False).close()
    state=a.state
    with pytest.raises(ValueError):a.advance([CB,306,AB])
    assert a.state==state
    a.advance([CB,302,AB,303,CE,SE]);a.advance([PAD])
    assert a.session.head_stats()['private_envs']>0
    assert b.session.head_stats()['private_envs']==0
    assert schema.cached_head.stats()==baseline
    b.advance([SB,CB,300,AB,301,CE,SE]);b.advance([PAD])


def test_counter_offset_decimal_prefix_and_budget_are_environment_guards():
    schema=shared(start=9,budget=12)
    seq=[SB,CB,*b'functions.f:9',AB,301,CE,CB,*b'functions.g:10',AB,303,CE,SE]
    assert accepts(schema,seq)
    assert oracle_accepts(seq,schema.profile,start=9,budget=12)
    third=seq[:-1]+[CB,*b'functions.g:11',AB,303,CE,SE]
    assert not accepts(schema,third)
    request=StackRequest(schema)
    try:request.advance([SB,CB,*b'functions.f:1'])
    except ValueError:return
    window=request.prepare_cpu(1,final=False)
    assert 0 not in window.window.compact_copy()['terminal']


def test_counter_compiler_reuses_model_vocabulary_and_validates_offsets():
    vocabulary=prepare_counter_vocabulary(PIECES2,pad_token_id=PAD)
    a=compile_kimi_counter(TOOLS,prepared_vocabulary=vocabulary,max_new_tokens=12,first_canvas_horizon=1)
    b=compile_kimi_counter(TOOLS,prepared_vocabulary=vocabulary,start_index=8,max_new_tokens=12,first_canvas_horizon=1)
    assert a.vocabulary is b.vocabulary
    assert a.mapping is b.mapping is vocabulary.vocabulary.model_mapping
    assert not a.mapping.model_ids.flags.writeable
    with pytest.raises(TypeError):a.mapping.local_ids[1234567]=0
    assert a.program.dump()!=b.program.dump()
    for bad in (-1,True):
        with pytest.raises(ValueError):compile_kimi_counter(TOOLS,prepared_vocabulary=vocabulary,start_index=bad)
    for bad in (0,6,True):
        with pytest.raises(ValueError):compile_kimi_counter(TOOLS,prepared_vocabulary=vocabulary,max_new_tokens=bad)


@pytest.mark.parametrize('order',['schema','any'])
def test_optional_physical_role_end_preserves_counter_and_rejects_suffix_spoofing(order):
    role_end=156900
    vocabulary=prepare_counter_vocabulary(PIECES2,pad_token_id=PAD,role_end_token_id=role_end)
    schema=compile_kimi_counter(TOOLS,prepared_vocabulary=vocabulary,max_new_tokens=32,
        profile=replace(ADAPTIVE_KIMI_SCHEMA_PROFILE,property_order=order),first_canvas_horizon=1)
    one=[SB,CB,300,AB,301,CE,SE]
    two=[SB,CB,300,AB,301,CE,CB,302,AB,303,CE,SE]
    for seq in (one,two):
        assert accepts(schema,seq+[role_end,PAD,PAD])
        assert accepts(schema,seq+[PAD])
        request=StackRequest(schema)
        request.advance(seq);request.prepare_cpu(1,final=False).close()
        request.advance([role_end]);request.prepare_cpu(1,final=False).close()
        request.advance([PAD]);request.close()
        for invalid in (seq+[role_end,role_end],seq+[role_end,CB],seq+list(b'<|role_end|>'),
                        seq+[PAD,role_end],seq[:4]+[role_end]+seq[4:]):
            assert not accepts(schema,invalid)
    assert not accepts(schema,[SB,CB,300,AB,301,CE,CB,306,AB,303,CE,SE,role_end])
    assert not accepts(shared(order),one+[role_end])


def test_factory_counter_reuses_request_env_across_blocks_and_separates_new_requests():
    from .factory import StackBackendFactory
    from .test_factory_lifecycle import context
    profile=replace(ADAPTIVE_KIMI_SCHEMA_PROFILE,property_order='any')
    factory=StackBackendFactory(PIECES2,vocabulary_size=PAD+1,eos_token_id=PAD,
        protocol='kimi-counter',profile=profile,compile_options={'max_new_tokens':12,'first_canvas_horizon':1})
    config={'tools':[{'type':'function','function':{'name':name,'parameters':schema}} for name,schema in TOOLS],
            'require_tool_call':True}
    def ctx(**changes):
        return context(backend_config=config,vocabulary_size=PAD+1,canvas_length=1,**changes)
    a=factory.prepare_cpu(ctx(),final=False);request=a.request;a.close()
    prefix=(SB,CB,300,AB,301,CE)
    b=factory.prepare_cpu(ctx(block_index=1,committed_prefix=prefix),final=False)
    assert b.request is request;b.close()
    c=factory.prepare_cpu(ctx(request_id='fresh'),final=False)
    assert c.request.schema is request.schema
    assert c.request.session.head_stats()['private_envs']==0;c.close()
    end=prefix+(CB,302,AB,303,CE,SE)
    d=factory.prepare_cpu(ctx(block_index=2,committed_prefix=end),final=True)
    assert d.request is request;d.close();factory.close()
