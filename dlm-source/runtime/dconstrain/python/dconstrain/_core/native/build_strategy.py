"""Explicit build for the shared, maintained FP32 MAP/certificate engine."""
from pathlib import Path
import argparse,hashlib,json,os,time

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build-dir',required=True);a=p.parse_args()
 import torch
 if torch.version.cuda is None:raise RuntimeError('CUDA Torch and toolkit required')
 from torch.utils.cpp_extension import load
 root=Path(__file__).resolve().parent;source=root/'cuda/strategy';build=Path(a.build_dir).resolve();build.mkdir(parents=True,exist_ok=True)
 os.environ.setdefault('MAX_JOBS','2');start=time.perf_counter()
 m=load(name='dconstrain_strategy',sources=[str(source/'solver.cu')],extra_include_paths=[str(root/'cpp'),str(root/'cuda')],extra_cflags=['-O3','-std=c++17'],extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr'],build_directory=str(build),with_cuda=True,verbose=True)
 files=list(source.glob('*.cu'))+list(source.glob('*.cuh'))+[root/'cpp/planner_dma_bridge.h',root/'cpp/planner_host_snapshot.h',root/'cuda/stable_application_csr.cuh',Path(__file__)]
 result=dict(passed=True,extension=m.__file__,seconds=time.perf_counter()-start,torch=torch.__version__,cuda=torch.version.cuda,sources={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
 (build/'BUILD.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
