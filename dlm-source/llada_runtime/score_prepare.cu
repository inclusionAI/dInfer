// Exact tiled alternative to prepare_planner_map_scores. No allocation or
// reduction-order changes: MODEL_FLOAT32 normalization stays in its owner.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

using torch::Tensor;
__device__ inline bool enabled(const int64_t* control) {
  return !control || control[0] == 1;
}
__global__ void reset_invalid(int* invalid, int rows, const int64_t* control) {
  if (!enabled(control)) return;
  int row=blockIdx.x*blockDim.x+threadIdx.x;
  if(row<rows) invalid[row]=0;
}
template<class T>
__global__ void prepare_tiles(const T* logits,float* scores,int* invalid,
    int64_t vocab,int64_t mask,int64_t del,int64_t split,int tile,
    const int64_t* control) {
  if(!enabled(control)) return;
  int row=blockIdx.y;
  int64_t begin=int64_t(blockIdx.x)*tile,end=min(begin+tile,vocab);
  bool bad=false;
  for(int64_t token=begin+threadIdx.x;token<end;token+=blockDim.x) {
    float x=static_cast<float>(logits[int64_t(row)*vocab+token]);
    bool reserved=token==mask||token==del||token==split;
    bool invalid_value=!reserved&&(isnan(x)||x==INFINITY);
    bad|=invalid_value;
    scores[int64_t(row)*vocab+token]=(reserved||invalid_value)?-INFINITY:x;
  }
  if(__syncthreads_or(bad)&&threadIdx.x==0) atomicExch(invalid+row,1);
}
static bool overlaps(const Tensor& a,const Tensor& b) {
  if(!a.defined()||!b.defined()) return false;
  uintptr_t p=reinterpret_cast<uintptr_t>(a.data_ptr()),q=reinterpret_cast<uintptr_t>(b.data_ptr());
  return p<q+b.nbytes()&&q<p+a.nbytes();
}
void prepare(Tensor logits,Tensor scores,c10::optional<Tensor> confidence,
    Tensor invalid,int64_t mask,int64_t del,int64_t split,
    c10::optional<Tensor> control=c10::nullopt,int tile=4096) {
  TORCH_CHECK(logits.is_cuda()&&logits.is_contiguous()&&logits.dim()==2&&
    logits.size(0)>0&&logits.size(0)<=65535&&logits.size(1)>0,"tiled MAP logits geometry");
  TORCH_CHECK(logits.scalar_type()==torch::kFloat32||logits.scalar_type()==torch::kHalf||
    logits.scalar_type()==torch::kBFloat16,"tiled MAP supports FP32/FP16/BF16 logits");
  TORCH_CHECK(scores.is_cuda()&&scores.is_contiguous()&&scores.device()==logits.device()&&
    scores.sizes()==logits.sizes()&&scores.scalar_type()==torch::kFloat32,"tiled MAP score owner");
  TORCH_CHECK(invalid.is_cuda()&&invalid.is_contiguous()&&invalid.device()==logits.device()&&
    invalid.scalar_type()==torch::kInt32&&invalid.dim()==1&&invalid.numel()==logits.size(0),"tiled MAP invalid owner");
  TORCH_CHECK(!overlaps(logits,scores)&&!overlaps(logits,invalid)&&!overlaps(scores,invalid),"tiled MAP alias");
  if(confidence.has_value()) {
    const auto& c=*confidence;
    TORCH_CHECK(c.is_cuda()&&c.is_contiguous()&&c.device()==scores.device()&&c.sizes()==scores.sizes()&&
      c.scalar_type()==torch::kFloat32&&c.data_ptr()==scores.data_ptr(),"tiled MAP confidence must alias FP32 scores");
  }
  int64_t ids[]={mask,del,split};
  for(int i=0;i<3;++i) {
    TORCH_CHECK(ids[i]==-1||(ids[i]>=0&&ids[i]<logits.size(1)),"reserved ID out of range");
    for(int j=0;j<i;++j) TORCH_CHECK(ids[i]==-1||ids[j]==-1||ids[i]!=ids[j],"duplicate reserved ID");
  }
  const int64_t* ptr=nullptr;
  if(control.has_value()) {
    const auto& c=*control;
    TORCH_CHECK(c.is_cuda()&&c.is_contiguous()&&c.device()==logits.device()&&c.scalar_type()==torch::kInt64&&
      c.dim()==1&&c.numel()==2,"tiled MAP round control owner");
    TORCH_CHECK(!overlaps(c,logits)&&!overlaps(c,scores)&&!overlaps(c,invalid),"tiled MAP control alias");
    ptr=c.data_ptr<int64_t>();
  }
  TORCH_CHECK(tile>=256&&tile<=16384&&tile%256==0,"invalid vocabulary tile");
  const c10::cuda::CUDAGuard guard(logits.device());
  auto stream=at::cuda::getCurrentCUDAStream(logits.get_device()).stream();
  reset_invalid<<<(logits.size(0)+255)/256,256,0,stream>>>(invalid.data_ptr<int>(),logits.size(0),ptr);
  dim3 grid((logits.size(1)+tile-1)/tile,logits.size(0));
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half,at::ScalarType::BFloat16,logits.scalar_type(),"tiled_map_prepare",[&]{
    prepare_tiles<scalar_t><<<grid,256,0,stream>>>(logits.data_ptr<scalar_t>(),scores.data_ptr<float>(),
      invalid.data_ptr<int>(),logits.size(1),mask,del,split,tile,ptr);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("prepare",&prepare,pybind11::arg("logits"),pybind11::arg("scores"),pybind11::arg("confidence"),
    pybind11::arg("invalid"),pybind11::arg("mask"),pybind11::arg("delete"),pybind11::arg("split"),
    pybind11::arg("control")=c10::nullopt,pybind11::arg("tile")=4096);
}
