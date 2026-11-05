"""Atomic LLaDA/Kimi counter RTN using the existing zero-field env-tag program.

Matches the 11/02 counter contract: global decimal indices, no reset on tool
change or canvas boundaries, max calls bounded by 5*calls+2 <= output budget.
Ordinary bytes use (0,byte), physical controls (1,code), so ordinary token text
cannot impersonate a control. This is separate from the legacy marker guard.
"""
from dataclasses import dataclass, replace
import re
from time import perf_counter

from .kimi import KimiStackSchema, _node, _read_raw, _write_raw, encode_ordinary
from .native_v3.native_api import Program, Vocabulary, export_rtn


@dataclass(frozen=True)
class PreparedCounterVocabulary:
    vocabulary: object
    token_ids: tuple
    pad_token_id: int
    control_token_ids: tuple
    role_end_token_id: int | None = None


def prepare_counter_vocabulary(pieces, *, pad_token_id, control_token_ids=None, role_end_token_id=None):
    from dconstrain._core.protocols.kimi.descriptor import (
        SECTION_BEGIN, SECTION_END, CALL_BEGIN, ARGUMENT_BEGIN, CALL_END, KIMI_CONTROL_TOKEN_ID_BY_LITERAL)
    literals=(SECTION_BEGIN,SECTION_END,CALL_BEGIN,ARGUMENT_BEGIN,CALL_END)
    mapping=({name:KIMI_CONTROL_TOKEN_ID_BY_LITERAL[name] for name in literals}
             if control_token_ids is None else dict(control_token_ids))
    if set(mapping)!=set(literals):raise ValueError('counter protocol needs exactly five physical controls')
    controls=tuple(mapping[name] for name in literals)
    if role_end_token_id is not None:
        if type(role_end_token_id) is not int or role_end_token_id < 0 or role_end_token_id in (*controls,pad_token_id):
            raise ValueError('role-end must have a distinct nonnegative physical ID')
        controls=(*controls,role_end_token_id)
    if (any(type(x) is not int or x<0 for x in (*controls,pad_token_id))
            or len(set(controls))!=len(controls) or pad_token_id in controls):
        raise ValueError('counter controls/padding must be distinct nonnegative IDs')
    if any(type(t) is not int or t<0 or not isinstance(p,bytes) or not p for t,p in pieces.items()):
        raise ValueError('ordinary tokens require nonempty byte pieces')
    if set(pieces).intersection((*controls,pad_token_id)):
        raise ValueError('ordinary/control/padding vocabularies must be disjoint')
    # Match the authoritative atomic counter's ordinary-vocabulary admission.
    ordinary={t:p for t,p in pieces.items() if b'\0' not in p}
    ids=tuple(sorted((*ordinary,*controls,pad_token_id)))
    codes={token:code for code,token in enumerate(controls,1)}
    encoded=[None if t==pad_token_id else bytes((1,codes[t])) if t in codes else encode_ordinary(ordinary[t]) for t in ids]
    from .assets import TokenMapping
    vocabulary=Vocabulary(encoded)
    vocabulary.model_mapping=TokenMapping(ids)
    return PreparedCounterVocabulary(vocabulary,ids,pad_token_id,controls,role_end_token_id)


def _counter_raw(tools, profile, start_index, maximum_calls, *, role_end=False):
    nodes=[];specs=[(0,()) for _ in range(maximum_calls+1)]
    def new(accept=False):nodes.append(_node(accept));return len(nodes)-1
    def edge(src,byte,dst,delta=0):nodes[src]['bytes'].setdefault(byte,[]).append((dst,delta))
    def literal(src,data,dst):
        for i,byte in enumerate(data):
            target=dst if i==len(data)-1 else new();edge(src,byte,target);src=target
    def loop(src,data):
        mid=new();edge(src,0,mid)
        for byte in data:edge(mid,byte,src)
    def choice(src,dst,kind,spec):nodes[src]['choices'].append((dst,kind,spec,-1))

    root,pushed,call_start,function,after_call,end_section,done=[new() for _ in range(7)]
    nodes[done]['accept']=1
    literal(root,bytes((1,1)),pushed);choice(pushed,call_start,0,0)
    literal(call_start,bytes((1,3)),function)
    nodes[after_call]['eps'].append(call_start)
    for spec in range(1,maximum_calls+1):choice(after_call,end_section,3,spec)
    literal(end_section,bytes((1,2)),done)
    if role_end:
        # LLaDA's native answer may terminate the assistant role explicitly.
        # This is one optional physical control, never arbitrary suffix text.
        literal(done,bytes((1,6)),new(True))

    # One shared number rule, with instruction operands naming env tags. No
    # actual env frame or parameter-schema copy is made per counter value.
    number,number_done=new(),new(True);trie={b'':number};mids={}
    for offset in range(maximum_calls):
        spelling=str(start_index+offset).encode('ascii')
        for length in range(1,len(spelling)+1):
            prefix=spelling[:length]
            if prefix not in trie:
                parent=trie[prefix[:-1]]
                if parent not in mids:mids[parent]=new();edge(parent,0,mids[parent])
                trie[prefix]=new();edge(mids[parent],prefix[-1],trie[prefix])
        checked=new();choice(trie[spelling],checked,3,offset);choice(checked,number_done,0,offset+1)

    for name,schema in tools:
        entry,child_specs,child_nodes=_read_raw(export_rtn(schema,profile=profile)[0])
        offset,spec_offset=len(nodes),len(specs);specs.extend(child_specs)
        for old in child_nodes:
            node=_node(bool(old['accept']));node['eps']=[pc+offset for pc in old['eps']]
            node['calls']=[(pc+offset,ret+offset) for pc,ret in old['calls']]
            node['choices']=[(pc+offset,kind,spec+spec_offset,field) for pc,kind,spec,field in old['choices']]
            nodes.append(node)
        for i,old in enumerate(child_nodes):
            if old['bytes']:
                mid=new();edge(i+offset,0,mid)
                for byte,row in old['bytes'].items():
                    for target,delta in row:edge(mid,byte,target+offset,delta)
        index,index_done,args,after_args=[new() for _ in range(4)]
        literal(function,encode_ordinary(('functions.'+name+':').encode()),index)
        nodes[index]['calls'].append((number,index_done))
        literal(index_done,bytes((1,4)),args)
        loop(args,b' \t\r\n');loop(after_args,b' \t\r\n')
        nodes[args]['calls'].append((entry+offset,after_args))
        literal(after_args,bytes((1,5)),after_call)
    return _write_raw(root,specs,nodes)


def compile_kimi_counter(tools,pieces=None,*,pad_token_id=None,control_token_ids=None,profile=None,
                         prepared_vocabulary=None,start_index=0,max_new_tokens=2048,
                         lazy_windows=True,template_graph=True,cache_first_canvas=True,
                         first_canvas_horizon=32,first_canvas_final=False,first_canvas_limits=None):
    from dconstrain._core.protocols.kimi.descriptor import ADAPTIVE_KIMI_SCHEMA_PROFILE
    if type(start_index) is not int or start_index<0:raise ValueError('start_index must be nonnegative')
    if type(max_new_tokens) is not int or not 7<=max_new_tokens<=16384:
        raise ValueError('counter output budget must be in [7,16384]')
    if any(type(x) is not bool for x in (lazy_windows,template_graph,cache_first_canvas)):
        raise TypeError('counter compile switches must be bool')
    if cache_first_canvas and not lazy_windows:raise ValueError('cached counter head requires lazy_windows')
    tools=tuple(tools)
    if not tools or len({name for name,_ in tools})!=len(tools):raise ValueError('tools must be nonempty and unique')
    if any(not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_.-]+',name) for name,_ in tools):
        raise ValueError('invalid function name')
    if prepared_vocabulary is None:
        if pieces is None or pad_token_id is None:raise ValueError('counter vocabulary/padding required')
        prepared_vocabulary=prepare_counter_vocabulary(pieces,pad_token_id=pad_token_id,control_token_ids=control_token_ids)
    elif (not isinstance(prepared_vocabulary,PreparedCounterVocabulary) or pieces is not None
          or control_token_ids is not None or pad_token_id not in (None,prepared_vocabulary.pad_token_id)):
        raise ValueError('prepared counter vocabulary must not be mixed with another mapping')
    profile=profile or replace(ADAPTIVE_KIMI_SCHEMA_PROFILE,property_order='schema');profile.validate()
    maximum=(max_new_tokens-2)//5
    started=perf_counter();raw=_counter_raw(tools,profile,start_index,maximum,
        role_end=prepared_vocabulary.role_end_token_id is not None);frontend=perf_counter()
    program=Program(raw,raw=True);native=perf_counter()
    vocabulary=prepared_vocabulary.vocabulary;tokens=program.prepare_tokens(vocabulary);projected=perf_counter()
    shared=KimiStackSchema(program,vocabulary,tokens,prepared_vocabulary.token_ids,profile,
        {'frontend_ms':(frontend-started)*1000,'native_program_ms':(native-frontend)*1000,
         'token_projection_ms':(projected-native)*1000,'token_program':tokens.stats(),'counter':{'start_index':start_index,'maximum_calls':maximum,
          'max_new_tokens':max_new_tokens,'minimum_tokens_per_call':5,'minimum_section_tokens':2}},
        None,prepared_vocabulary.control_token_ids)
    if lazy_windows:shared.enable_lazy_windows()
    if template_graph:shared.prepare_template_graph()
    if cache_first_canvas:shared.prepare_cached_head(horizon=first_canvas_horizon,final=first_canvas_final,
        **(first_canvas_limits or {}))
    return shared
