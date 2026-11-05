"""Serial paired replay: fixed five worst BFCL300 cases, all actual canvases."""
from pathlib import Path
import argparse, hashlib, json, os, statistics, subprocess, sys, time

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True)
p.add_argument('--out',type=Path,required=True);p.add_argument('--repeats',type=int,default=2)
p.add_argument('--cases',default='2369,2324,2310,2371,2318')
p.add_argument('--verifier',type=Path)
p.add_argument('--tokenizer',type=Path);p.add_argument('--corpus',type=Path);p.add_argument('--reference',type=Path)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
cases=[int(x) for x in a.cases.split(',')];assert cases and len(cases)==len(set(cases))
libraries={k:getattr(a,k).resolve(strict=True) for k in ['baseline','candidate']}
locks={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in libraries.items()}
(a.out/'CONFIG.json').write_text(json.dumps(dict(cases=cases,repeats=a.repeats,libraries={k:str(v) for k,v in libraries.items()},sha256=locks),indent=2)+'\n')
records=[];equivalence=[]
for cycle in range(a.repeats):
    for case in cases:
        pair={}
        for method in (['baseline','candidate'] if cycle%2==0 else ['candidate','baseline']):
            name=f'{cycle}-{case}-{method}'
            (a.out/'STATUS.json').write_text(json.dumps(dict(cycle=cycle,case=case,method=method,completed=len(records),at=time.time())))
            command=[sys.executable,'-u',str(ROOT/'verification/bench_any_canvas.py'),'--case',str(case),'--all-windows','--output',str(a.out/(name+'.json'))]
            for key in ['tokenizer','corpus','reference']:
                if getattr(a,key):command.extend(['--'+key,str(getattr(a,key))])
            with (a.out/(name+'.log')).open('x') as log:
                subprocess.run(command,cwd=ROOT,env=dict(os.environ,NS_NATIVE_LIBRARY=str(libraries[method])),
                    stdout=log,stderr=log,timeout=240,check=True)
            result=json.loads((a.out/(name+'.json')).read_text());pair[method]=result
            records.append(dict(cycle=cycle,case=case,method=method,file=name+'.json',cold_ms=result['cold_ms'],
                later_ms=sum(r['ms'] for r in result['records'][1:]),rss=result['max_rss_bytes']))
        left,right=pair['baseline'],pair['candidate']
        assert left['head_hash']==right['head_hash'],('head mismatch',case)
        signature=lambda x:[(r['offset'],r['horizon'],r['cells'],r['edges'],r['terminal'],r['hash']) for r in x['records']]
        identical=signature(left)==signature(right)
        if not identical:
            assert a.verifier,('window mismatch; exact graph verifier required',case)
            diagnostic=a.out/f'graph-{cycle}-{case}';diagnostic.mkdir()
            for method in ['baseline','candidate']:
                cmd=[sys.executable,'-u',str(ROOT/'verification/bench_any_canvas.py'),'--case',str(case),'--all-windows',
                     '--output',str(diagnostic/(method+'.json')),'--dump-dir',str(diagnostic/method)]
                for key in ['tokenizer','corpus','reference']:
                    if getattr(a,key):cmd.extend(['--'+key,str(getattr(a,key))])
                with (diagnostic/(method+'.log')).open('x') as log:
                    subprocess.run(cmd,cwd=ROOT,env=dict(os.environ,NS_NATIVE_LIBRARY=str(libraries[method])),stdout=log,stderr=log,timeout=240,check=True)
                replay=json.loads((diagnostic/(method+'.json')).read_text())
                assert signature(replay)==signature(pair[method]),('nondeterministic graph',case,method)
            checks=[]
            for before,after in zip(left['records'],right['records']):
                assert before['offset']==after['offset']
                offset=before['offset']
                report=subprocess.check_output([str(a.verifier.resolve()),str(diagnostic/'baseline'/f'{offset}.bin'),str(diagnostic/'candidate'/f'{offset}.bin')],text=True)
                checks.append(dict(offset=offset,**json.loads(report)))
            (diagnostic/'EQUIVALENT.json').write_text(json.dumps(checks,indent=2)+'\n')
        equivalence.append(dict(cycle=cycle,case=case,byte_identical=identical,exact_isomorphism=not identical))
        print(json.dumps(dict(cycle=cycle,case=case,baseline_later_ms=records[-2 if cycle%2==0 else -1]['later_ms'],
                              candidate_later_ms=records[-1 if cycle%2==0 else -2]['later_ms'],exact=True,byte_identical=identical)),flush=True)
assert all(hashlib.sha256(v.read_bytes()).hexdigest()==locks[k] for k,v in libraries.items())
summary=[]
for case in cases:
    row=dict(case=case)
    for method in libraries:
        rr=[x for x in records if x['case']==case and x['method']==method]
        row[method]={key:statistics.mean(x[key] for x in rr) for key in ['cold_ms','later_ms','rss']}
    row['later_speedup']=row['baseline']['later_ms']/row['candidate']['later_ms'];summary.append(row)
(a.out/'RESULT.json').write_text(json.dumps(dict(passed=True,records=records,summary=summary,equivalence=equivalence,scope='CPU prepare_cpu only; frozen prefixes; no model/GPU execution'),indent=2)+'\n')
(a.out/'STATUS.json').write_text(json.dumps(dict(stage='complete',at=time.time())))
print(json.dumps(summary,indent=2),flush=True)
