"""Real CUDA certificate: unused model LSE may be NaN, raw scores may not."""
import argparse,importlib.util,json,sys
from pathlib import Path
import torch

OUT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--extension',required=True)
parser.add_argument('--out',required=True)
args=parser.parse_args();binary=args.extension
s=importlib.util.spec_from_file_location('dconstrain_strategy',binary)
n=importlib.util.module_from_spec(s);s.loader.exec_module(n)
torch.set_num_threads(1)
def t(x,dtype=torch.int32):return torch.tensor(x,dtype=dtype,device='cuda')
h=8;pool=n.WorkspacePool(1,1<<28)
lease=n.testing_grouped(pool,t([0,0,0]),t([0,0,0]),t([0,1,2]),t([True],torch.bool),
 t([0,1,2]),t([0,1,2]),t([[1],[2],[4]],torch.uint8),t([0,1,2]),h,6,0,4,[4,3,5],
 'trial:g8:frozen:prepared')
context=n.DingoContext(lease,3,True)
context.allowed.fill_(True);context.current.zero_()
raw=torch.zeros((h,6),device='cuda');scores=torch.empty_like(raw)
invalid=torch.empty(h,dtype=torch.int32,device='cuda')
normalizers=torch.full((h,),float('nan'),device='cuda')
stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
graph=torch.cuda.CUDAGraph(keep_graph=True)
with torch.cuda.graph(graph,stream=stream):
 lease.capture_prepare(raw,scores,invalid,[4,3,5]);context.capture(lease,raw)
torch.cuda.current_stream().wait_stream(stream)
certificate=n.CertificateGraph(lease,graph.raw_cuda_graph(),'auto:admission',False,False,context.posterior)
known=torch.full((h,),4,dtype=torch.int64,device='cuda');holes=torch.ones(h,dtype=torch.bool,device='cuda')
packet=t([1,0,h],torch.int64);output=torch.empty(h,dtype=torch.int64,device='cuda');status=torch.empty((),dtype=torch.int32,device='cuda')
def replay():
 certificate.run(lease,raw,known,holes,packet,invalid,normalizers,output,status)
 return status.item()
assert certificate.model_normalizers_required and replay()==-3
certificate.use_posterior_confidence()
assert not certificate.model_normalizers_required and replay()==1
assert output.tolist()==[0]*h and torch.isnan(normalizers).all().item()
raw[0,0]=float('nan');assert replay()==-3
raw[0,0]=0;raw[0,3]=float('nan');assert replay()==-3
raw.zero_();assert replay()==1 and output.tolist()==[0]*h
ordinary=n.CertificateGraph(lease,graph.raw_cuda_graph(),'auto:admission')
try:ordinary.use_posterior_confidence()
except RuntimeError:pass
else:raise AssertionError('posterior contract accepted without posterior owner')
torch.cuda.synchronize();del ordinary,certificate,graph,context;lease.release()
result=dict(passed=True,checks=['ordinary contract still rejects NaN normalizer',
 'paired posterior succeeds with unread NaN model normalizer','ordinary raw NaN rejected',
 'weighted DELETE NaN rejected','replay recovers','posterior owner required'],binary=binary)
Path(args.out).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
