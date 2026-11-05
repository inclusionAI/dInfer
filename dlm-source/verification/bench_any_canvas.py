"""Actual LLaDA vocabulary and the verified case2324 H28/H32 prefix replay."""
from pathlib import Path
from dataclasses import replace
import argparse, hashlib, json, os, resource, sys, time
from dconstrain._core.compiler.tokenizer import bytelevel_token_to_bytes
from dconstrain._core.protocols.kimi.descriptor import ADAPTIVE_KIMI_SCHEMA_PROFILE,KIMI_CONTROL_TOKEN_ID_BY_LITERAL
from stack_compiler.kimi_counter import prepare_counter_vocabulary,compile_kimi_counter
from stack_compiler.runtime import StackRequest

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT.parent
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--dump-dir',type=Path)
parser.add_argument('--all-windows',action='store_true');parser.add_argument('--case',type=int,default=2324)
parser.add_argument('--tokenizer',type=Path,required=True)
parser.add_argument('--corpus',type=Path,required=True)
parser.add_argument('--reference',type=Path,required=True)
args=parser.parse_args();tokenizer=args.tokenizer
v=json.loads(tokenizer.read_text());assert v['decoder']['type']=='ByteLevel'
special={x['id'] for x in v['added_tokens'] if x['special']}
special.update([156895,156892,156930,156931,156900,*KIMI_CONTROL_TOKEN_ID_BY_LITERAL.values()])
pieces={tid:bytelevel_token_to_bytes(text) for text,tid in v['model']['vocab'].items() if tid not in special}
pieces.update({x['id']:x['content'].encode() for x in v['added_tokens'] if x['id'] not in special})
raw=args.corpus
case=next(x for i,x in enumerate(map(json.loads,raw.open())) if i==args.case)
tools=[(b['properties']['name']['enum'][0],b['properties']['parameters']) for b in case['schema']['items']['anyOf']]
vocabulary=prepare_counter_vocabulary(pieces,pad_token_id=156892,role_end_token_id=156900)
profile=replace(ADAPTIVE_KIMI_SCHEMA_PROFILE,property_order='any',max_nesting_depth=4,max_generic_nesting_depth=4)
started=time.perf_counter();schema=compile_kimi_counter(tools,prepared_vocabulary=vocabulary,profile=profile,max_new_tokens=256,
    first_canvas_limits={'state_cap':8000000,'edge_cap':80000000});cold_ms=(time.perf_counter()-started)*1000
request=StackRequest(schema)
reference=args.reference
row=next(x for x in map(json.loads,reference.open()) if x['phase']=='timed' and x['index']==args.case)
assert row['stats'].get('structural_edits',{}).get('tp_committed_structural_rounds',0)==0, 'prefix slicing requires no committed INSERT/DELETE'
horizons=[g['initial_generated_positions'] for g in row['stats']['canvas_geometry']]
assert all(h==32 for h in horizons[1:])

def digest(graph,members):
    h=hashlib.sha256(str((graph.horizon,graph.cells,members.groups)).encode())
    for array in [graph.ranges if hasattr(graph,'ranges') else graph.edges,graph.terminal,graph.group_ids,members.tokens,members.owners]:h.update(array)
    return h.hexdigest()

result=dict(pid=os.getpid(),case_id=case['case_id'],cold_ms=cold_ms,tokenizer_sha256=hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
    library=os.environ['NS_NATIVE_LIBRARY'],library_sha256=hashlib.sha256(Path(os.environ['NS_NATIVE_LIBRARY']).read_bytes()).hexdigest(),
    head_hash=digest(schema.cached_head_graph,schema.cached_head_members),cold=schema.cold_metrics,records=[])
print(json.dumps(dict(stage='head-ready',pid=os.getpid(),cold_ms=cold_ms,head_hash=result['head_hash'])),flush=True)
offset=0
for horizon in (horizons if args.all_windows else horizons[:2]):
    print(json.dumps(dict(stage='window-start',offset=offset,horizon=horizon)),flush=True)
    started=time.perf_counter();canvas=request.prepare_cpu(horizon,final=False);elapsed=(time.perf_counter()-started)*1000
    record=dict(offset=offset,horizon=horizon,ms=elapsed,cells=canvas.graph.cells,edges=canvas.graph.edge_count,ranges=len(canvas.graph.ranges) if hasattr(canvas.graph,'ranges') else None,
        terminal=len(canvas.graph.terminal),hash=digest(canvas.graph,canvas.memberships),
        template=request.session.template_stats(),completion=request.session.env_completion_stats(),head=request.session.head_stats(),
        completion_memo=request.session.completion_memo_stats())
    record['factored']=canvas.window.factored_stats()
    record['native_build_ms']=canvas.window.stats()['native_build_ms']
    from stack_compiler.native_v3.native_api import LIB, P, blob
    import struct
    summary=getattr(LIB,'ns_completion_summary_stats',None)
    if summary is not None:
        summary.restype=P;summary.argtypes=[P]
        record['completion_summary']=dict(zip(['next_loops','first_loops','cold_work','cold_passes'],struct.unpack('<4Q',blob(summary(request.session.handle)))))
    pf=getattr(LIB,'ns_profile_stats',None)
    if pf is not None:
        pf.restype=P;pf.argtypes=[P]
        values=struct.unpack('<20Q',blob(pf(request.session.handle)))
        names=['row','intern','push','productivity','env_apply','shared_state','template_binding','template_instance','env_productivity','template_row']
        record['profile']={name:dict(calls=values[2*i],ms=values[2*i+1]/1e6) for i,name in enumerate(names)}
    result['records'].append(record);print(json.dumps(record),flush=True)
    if args.dump_dir is not None:
        # Diagnostics run separately from timed comparisons. Preserve group
        # memberships and every application; the verifier permits only a
        # bijective cell renumbering, not a weaker count/hash check.
        import numpy as np
        args.dump_dir.mkdir(parents=True,exist_ok=True)
        graph,members=canvas.graph,canvas.memberships
        if hasattr(graph,'ranges'):ranges=graph.ranges
        else:
            ranges=np.empty((graph.edge_count,5),dtype='<u4');ranges[:,0]=np.arange(graph.edge_count,dtype='<u4');ranges[:,1]=1
            ranges[:,2]=graph.edges[:,0];ranges[:,3]=graph.edges[:,2];ranges[:,4]=graph.edges[:,1]
        with (args.dump_dir/f'{offset}.bin').open('wb') as f:
            f.write(b'NSISO001'+struct.pack('<6I',graph.horizon,graph.cells,graph.edge_count,len(graph.terminal),members.groups,len(ranges)))
            f.write(ranges.tobytes());f.write(graph.terminal.tobytes())
            for group in range(members.groups):f.write(hashlib.sha256(np.sort(members.tokens[members.owners==group]).tobytes()).digest())
    canvas.close();take=min(horizon,len(row['output_ids'])-offset)
    request.advance(row['output_ids'][offset:offset+take]);offset+=take
    if offset==len(row['output_ids']):break
result['max_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
args.output.write_text(json.dumps(result,indent=2)+'\n')
