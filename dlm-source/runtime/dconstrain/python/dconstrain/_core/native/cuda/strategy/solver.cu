// Tiled FP32 max-plus over DConstrain's native BLOCK view.
// No host topology export, per-position Python loop, prefix ranks, or FP64 DP.
#ifndef CUB_WRAPPED_NAMESPACE
#define CUB_WRAPPED_NAMESPACE at_cuda_detail
#endif
#include <ATen/cuda/cub.cuh>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <chrono>
#include <exception>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>
namespace cub = at_cuda_detail::cub;
#include "planner_dma_bridge.h"
#include "planner_host_snapshot.h"
#include <cstring>
#include "stable_application_csr.cuh"
namespace py = pybind11;
using Tensor = torch::Tensor;
namespace cg = cooperative_groups;

namespace {
constexpr int Threads = 256;
bool applications_within(const FaDecodePlannerDeviceViewV1& v) {
  const uint64_t limit=v.application_range_count?v.logical_bytes:v.input_bytes;
  for(auto o:{v.application_sources_offset,v.application_targets_offset,v.application_groups_offset})
    if(o%4 || o>limit || uint64_t(v.application_count)*4>limit-o) return false;
  return true;
}
__global__ void expand_ranges(const FaDecodeApplicationRangeV1* ranges,unsigned n,int* src,int* dst,int* grp) {
  for(unsigned i=(blockIdx.x*blockDim.x+threadIdx.x)/32;i<n;i+=gridDim.x*(blockDim.x/32)) {
    auto r=ranges[i];for(unsigned j=threadIdx.x%32;j<r.count;j+=32) {
      src[r.first+j]=r.source+j;dst[r.first+j]=r.target+j;grp[r.first+j]=r.group;
    }
  }
}
int bind_ranges(const FaDecodePlannerDeviceViewV1* v,uintptr_t stream) {
  if(!v || !v->device_address || !applications_within(*v) ||
     v->application_ranges_offset%alignof(FaDecodeApplicationRangeV1) ||
     v->application_ranges_offset>v->input_bytes ||
     uint64_t(v->application_range_count)*sizeof(FaDecodeApplicationRangeV1)>v->input_bytes-v->application_ranges_offset)
    return int(cudaErrorInvalidValue);
  if(!v->application_range_count)return 0;
  auto b=reinterpret_cast<uint8_t*>(v->device_address);
  expand_ranges<<<std::min<unsigned>(32768,(v->application_range_count+7)/8),256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
    reinterpret_cast<const FaDecodeApplicationRangeV1*>(b+v->application_ranges_offset),v->application_range_count,
    reinterpret_cast<int*>(b+v->application_sources_offset),reinterpret_cast<int*>(b+v->application_targets_offset),
    reinterpret_cast<int*>(b+v->application_groups_offset));
  return int(cudaGetLastError());
}
struct Lease {
  FaDecodePlannerDmaBridgeV1* bridge;cudaStream_t stream;bool active=true;
  Lease(FaDecodePlannerDmaBridgeV1* b,cudaStream_t s):bridge(b),stream(s){}
  Lease(const Lease&)=delete;
  ~Lease(){if(active && bridge->record_consumption(bridge->context,reinterpret_cast<uintptr_t>(stream))!=5)
      bridge->abort_consumption(bridge->context,reinterpret_cast<uintptr_t>(stream));}
  void finish(){active=false;int s=bridge->record_consumption(bridge->context,reinterpret_cast<uintptr_t>(stream));
    if(s!=5)bridge->abort_consumption(bridge->context,reinterpret_cast<uintptr_t>(stream));
    TORCH_CHECK(s==5,"native DINGO consumption failed: ",s);}
};

__device__ void better(float score,int id,float& best,int& winner) {
  if(score>best || (score==best && id<winner)){best=score;winner=id;}
}
__device__ void warp_best(float& score,int& id) {
  for(int offset=16;offset;offset>>=1){float s=__shfl_down_sync(0xffffffff,score,offset);
    int j=__shfl_down_sync(0xffffffff,id,offset);better(s,j,score,id);}
}
__global__ void initialize(float* costs,int* valid,int cells,int start) {
  int c=blockIdx.x*blockDim.x+threadIdx.x;
  if(c<cells)costs[c]=c==start?0.f:-INFINITY;
  if(!c)valid[0]=1;
}
// Validate the complete known vocabulary, including padding/control IDs which
// are absent from grammar classes. The launch is captured with the recurrence.
__global__ void validate_scores(const float* scores,const bool* holes,int* valid,
    int64_t count,int vocab){
  for(int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=int64_t(gridDim.x)*blockDim.x){
    if(holes[i/vocab])continue;
    float score=scores[i];
    if(isnan(score)||score==INFINITY)atomicExch(valid,-3);
  }
}
__global__ void class_maximum(const float* scores,const bool* holes,const uint32_t* token_ids,
    const int* offsets,const int* permutation,float* maxima,int* tokens,int* valid,
    int vocab,int classes,int mask) {
  int k=(blockIdx.x*blockDim.x+threadIdx.x)/32,p=blockIdx.y,lane=threadIdx.x%32;
  if(k>=classes)return;
  float best=-INFINITY;int token=INT_MAX;
  if(holes[p]) {if(offsets[k]<offsets[k+1]){best=0;token=mask;}}
  else for(int j=offsets[k]+lane;j<offsets[k+1];j+=32) {
    int t=token_ids[permutation[j]];
    if(t<0 || t>=vocab){atomicExch(valid,-3);continue;}
    float s=scores[int64_t(p)*vocab+t];
    if(isnan(s)||s==INFINITY){atomicExch(valid,-3);continue;}
    better(s,t,best,token);
  }
  warp_best(best,token);
  if(!lane){maxima[int64_t(p)*classes+k]=best;tokens[int64_t(p)*classes+k]=token;}
}

// Preserve every token read, validation and tie, while splitting very large
// classes across warps. The original prototype gave one warp an entire class.
__global__ void class_tile_maximum(const float* scores,const bool* holes,const uint32_t* token_ids,
    const int* permutation,const int* begin,const int* end,float* maxima,int* tokens,int* valid,
    int vocab,int tiles,int mask){
  int tile=(blockIdx.x*blockDim.x+threadIdx.x)/32,p=blockIdx.y,lane=threadIdx.x%32;
  if(tile>=tiles)return;
  float best=-INFINITY;int token=INT_MAX;
  if(holes[p]){if(begin[tile]<end[tile]){best=0;token=mask;}}
  else for(int j=begin[tile]+lane;j<end[tile];j+=32){int t=token_ids[permutation[j]];
    if(t<0||t>=vocab){atomicExch(valid,-3);continue;}
    float score=scores[int64_t(p)*vocab+t];
    if(isnan(score)||score==INFINITY){atomicExch(valid,-3);continue;}
    better(score,t,best,token);}
  warp_best(best,token);
  if(!lane){maxima[int64_t(p)*tiles+tile]=best;tokens[int64_t(p)*tiles+tile]=token;}
}
__global__ void merge_class_tiles(const int* offsets,const float* partial,const int* partial_tokens,
    float* maxima,int* tokens,int classes,int tiles){
  int cl=(blockIdx.x*blockDim.x+threadIdx.x)/32,p=blockIdx.y,lane=threadIdx.x%32;
  if(cl>=classes)return;float best=-INFINITY;int token=INT_MAX;
  for(int tile=offsets[cl]+lane;tile<offsets[cl+1];tile+=32)
    better(partial[int64_t(p)*tiles+tile],partial_tokens[int64_t(p)*tiles+tile],best,token);
  warp_best(best,token);
  if(!lane){maxima[int64_t(p)*classes+cl]=best;tokens[int64_t(p)*classes+cl]=token;}
}

__global__ void group_maximum(const uint8_t* rows,const uint32_t* predicates,
    const float* class_values,const int* class_tokens,float* maxima,int* tokens,
    int classes,int groups,int row_bytes) {
  int g=(blockIdx.x*blockDim.x+threadIdx.x)/32,p=blockIdx.y,lane=threadIdx.x%32;
  if(g>=groups)return;
  unsigned pred=predicates?predicates[g]:g;float best=-INFINITY;int tok=INT_MAX;
  for(int k=lane;k<classes;k+=32) if(rows[int64_t(k)*row_bytes+pred/8]&(1<<(pred%8)))
    better(class_values[int64_t(p)*classes+k],class_tokens[int64_t(p)*classes+k],best,tok);
  warp_best(best,tok);
  if(!lane){maxima[int64_t(p)*groups+g]=best;tokens[int64_t(p)*groups+g]=tok;}
}

template<bool Direct>
__global__ void dp_step(const int* source,const int* group_or_token,const int* offsets,const int* permutation,
    const float* weights,const int* group_tokens,const bool* holes,float* costs,int* back_src,int* back_tok,
    int* valid,int cells,int width,int position,int mask) {
  int target=blockIdx.x;float best=-INFINITY;int winner=INT_MAX;
  for(int a=offsets[target]+threadIdx.x;a<offsets[target+1];a+=blockDim.x) {
    int original=permutation[a],src=source[original],g=group_or_token[original];
    float w;
    if constexpr(Direct)w=holes[position]?(g==mask?0.f:-INFINITY):weights[int64_t(position)*width+g];
    else w=weights[int64_t(position)*width+g];
    float score=__fadd_rn(costs[int64_t(position)*cells+src],w);
    if(isnan(score)||score==INFINITY) {atomicExch(valid,-3);continue;}
    better(score,original,best,winner);
  }
  warp_best(best,winner);
  __shared__ float warp_scores[8];__shared__ int warp_ids[8];
  if(threadIdx.x%32==0){warp_scores[threadIdx.x/32]=best;warp_ids[threadIdx.x/32]=winner;}
  __syncthreads();
  if(threadIdx.x<32){best=threadIdx.x<8?warp_scores[threadIdx.x]:-INFINITY;
    winner=threadIdx.x<8?warp_ids[threadIdx.x]:INT_MAX;warp_best(best,winner);
    if(!threadIdx.x){int64_t slot=int64_t(position)*cells+target;
      costs[int64_t(position+1)*cells+target]=best;
      bool okay=isfinite(best)&&winner!=INT_MAX;
      back_src[slot]=okay?source[winner]:-1;
      if constexpr(Direct)back_tok[slot]=okay?group_or_token[winner]:-1;
      else back_tok[slot]=okay?group_tokens[int64_t(position)*width+group_or_token[winner]]:-1;
    }
  }
}

// The same row recurrence, arithmetic and tie rule as dp_step. All threads
// process the same target. The caller fences shared reduction scratch before
// another target; the layer-wide barrier supplies the last row's fence.
template<bool Direct>
__device__ __forceinline__ void persistent_dp_row(
    const int* source,const int* group_or_token,const int* offsets,const int* permutation,
    const float* weights,const int* group_tokens,const bool* holes,float* costs,
    int* back_src,int* back_tok,int* valid,int cells,int width,int position,int mask,
    int target,float* warp_scores,int* warp_ids) {
  float best=-INFINITY;int winner=INT_MAX;
  for(int a=offsets[target]+threadIdx.x;a<offsets[target+1];a+=blockDim.x) {
    int original=permutation[a],src=source[original],g=group_or_token[original];
    float w;
    if constexpr(Direct)w=holes[position]?(g==mask?0.f:-INFINITY):weights[int64_t(position)*width+g];
    else w=weights[int64_t(position)*width+g];
    float score=__fadd_rn(costs[int64_t(position)*cells+src],w);
    if(isnan(score)||score==INFINITY) {atomicExch(valid,-3);continue;}
    better(score,original,best,winner);
  }
  warp_best(best,winner);
  if(threadIdx.x%32==0){warp_scores[threadIdx.x/32]=best;warp_ids[threadIdx.x/32]=winner;}
  __syncthreads();
  if(threadIdx.x<32){best=threadIdx.x<8?warp_scores[threadIdx.x]:-INFINITY;
    winner=threadIdx.x<8?warp_ids[threadIdx.x]:INT_MAX;warp_best(best,winner);
    if(!threadIdx.x){int64_t slot=int64_t(position)*cells+target;
      costs[int64_t(position+1)*cells+target]=best;
      bool okay=isfinite(best)&&winner!=INT_MAX;
      back_src[slot]=okay?source[winner]:-1;
      if constexpr(Direct)back_tok[slot]=okay?group_or_token[winner]:-1;
      else back_tok[slot]=okay?group_tokens[int64_t(position)*width+group_or_token[winner]]:-1;
    }
  }
}

// One finite H-layer DP invocation, not a canvas-lifetime polling kernel.
// Every CTA, including one with no remaining row work, reaches every layer
// barrier. The multi-CTA specialization requires a cooperative launch.
template<bool Direct,bool MultiCta>
__global__ void dp_persistent(
    const int* source,const int* group_or_token,const int* offsets,const int* permutation,
    const float* weights,const int* group_tokens,const bool* holes,float* costs,
    int* back_src,int* back_tok,int* valid,int cells,int width,int horizon,int mask) {
  __shared__ float warp_scores[8];
  __shared__ int warp_ids[8];
  for(int position=0;position<horizon;++position) {
    for(int target=blockIdx.x;target<cells;target+=gridDim.x) {
      persistent_dp_row<Direct>(source,group_or_token,offsets,permutation,weights,
          group_tokens,holes,costs,back_src,back_tok,valid,cells,width,position,mask,
          target,warp_scores,warp_ids);
      if(target+gridDim.x<cells) __syncthreads();
    }
    if constexpr(MultiCta) cg::this_grid().sync();
    else __syncthreads();
  }
}

__global__ void trace(const float* costs,const bool* terminal,const int* back_src,const int* back_tok,
    int64_t* output,int* valid,int* accumulated,int* end_out,float* score_out,int horizon,int cells,int mask) {
  if(threadIdx.x || blockIdx.x)return;
  float best=-INFINITY;int state=INT_MAX;
  for(int c=0;c<cells;++c)if(terminal[c])better(costs[int64_t(horizon)*cells+c],c,best,state);
  bool invalid=valid[0]<0;
  bool okay=valid[0]==1&&isfinite(best)&&state!=INT_MAX;score_out[0]=best;end_out[0]=okay?state:-1;
  for(int p=horizon-1;p>=0;--p){int64_t slot=int64_t(p)*cells+(okay?state:0);
    int token=okay?back_tok[slot]:-1,next=okay?back_src[slot]:-1;
    if(token<0||next<0){okay=false;token=mask;}output[p]=token;state=next;}
  valid[0]=invalid?-3:int(okay); if(!okay)accumulated[0]=0;
}
}

class NativeSolver {
 public:
  py::object bridge_owner=py::none();FaDecodePlannerDmaBridgeV1* bridge=nullptr;
  FaDecodePlannerDeviceViewV1 view{};
  Tensor input,holes,costs,bs,bt,out,valid,accumulated,end,final_score;
  Tensor offsets,permutation,csr_columns,csr_temp,classes_offsets,classes_perm,class_columns,class_temp;
  Tensor class_values,class_tokens,group_values,group_tokens;
  Tensor tile_offsets,tile_begin,tile_end,tile_values,tile_tokens;int tiles=0;bool tiled_classes=false;
  std::vector<Tensor> keep;
  const int* sources=nullptr;const int* labels=nullptr;const bool* terminal=nullptr;
  const uint32_t* token_ids=nullptr;const uint8_t* rows=nullptr;const uint32_t* predicates=nullptr;
  int h=0,c=0,a=0,g=0,k=0,t=0,vocab=0,start=0,mask=0,row_bytes=0;bool direct=false,closed=false;
  std::string execution_mode="persistent";
  int grid_cap=0,persistent_blocks=0,resident_block_limit=0;
  cudaGraph_t graph=nullptr;cudaGraphExec_t executable=nullptr;cudaStream_t last_stream=nullptr;

  virtual ~NativeSolver(){if(!closed)close_no_throw();}
  // CUDA's default stream is a valid nullptr and must also be fenced.
  void close_no_throw(){if(executable||graph)cudaStreamSynchronize(last_stream);
    if(executable)cudaGraphExecDestroy(executable);if(graph)cudaGraphDestroy(graph);
    executable=nullptr;graph=nullptr;closed=true;}
  void close(){if(closed)return;c10::cuda::CUDAGuard guard(input.device());
    if(executable||graph)C10_CUDA_CHECK(cudaStreamSynchronize(last_stream));
    if(executable)C10_CUDA_CHECK(cudaGraphExecDestroy(executable));if(graph)C10_CUDA_CHECK(cudaGraphDestroy(graph));
    executable=nullptr;graph=nullptr;closed=true;}
  Tensor empty(std::initializer_list<int64_t> shape,torch::ScalarType dtype){return torch::empty(shape,input.options().dtype(dtype));}
  void csr(const int* keys,int count,int cells,Tensor& off,Tensor& perm,Tensor& columns,Tensor& tmp,cudaStream_t stream){
    size_t bytes=0;C10_CUDA_CHECK(fa_decode::solver::StableCsrTemporaryBytes(count,&bytes));
    off=empty({int64_t(cells)+1},torch::kInt32);perm=empty({count},torch::kInt32);
    columns=empty({3,count},torch::kInt32);tmp=empty({int64_t(bytes)},torch::kUInt8);
    int* data=columns.data_ptr<int>();
    fa_decode::solver::StableCsrWorkspace scratch{data,data+count,data+2*count,tmp.data_ptr(),bytes,count};
    C10_CUDA_CHECK(fa_decode::solver::BuildStableApplicationCsr(keys,count,cells,off.data_ptr<int>(),perm.data_ptr<int>(),valid.data_ptr<int>(),scratch,stream));
  }
  void allocate(){
    input=empty({h,vocab},torch::kFloat32);holes=empty({h},torch::kBool);
    costs=empty({int64_t(h)+1,c},torch::kFloat32);bs=empty({h,c},torch::kInt32);bt=empty({h,c},torch::kInt32);
    out=empty({h},torch::kInt64);valid=torch::ones({},input.options().dtype(torch::kInt32));
    accumulated=torch::ones({},input.options().dtype(torch::kInt32));end=empty({},torch::kInt32);final_score=empty({},torch::kFloat32);
    if(!direct){class_values=empty({h,k},torch::kFloat32);class_tokens=empty({h,k},torch::kInt32);
      group_values=empty({h,g},torch::kFloat32);group_tokens=empty({h,g},torch::kInt32);}
  }
  void configure_execution(const std::string& mode,int cap) {
    TORCH_CHECK(mode=="layered"||mode=="persistent"||mode=="persistent_single"||mode=="persistent_multi",
        "execution_mode must be layered, persistent, persistent_single or persistent_multi");
    TORCH_CHECK(cap>=0,"grid_cap must be nonnegative");
    execution_mode=mode;grid_cap=cap;
    if(mode=="layered") {persistent_blocks=0;return;}
    if(mode=="persistent_single"||c==1||cap==1) {
      TORCH_CHECK(mode!="persistent_multi","persistent_multi requires at least two resident CTAs");
      persistent_blocks=1;return;
    }
    int device=input.get_device(),cooperative=0,sms=0,blocks_per_sm=0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&cooperative,cudaDevAttrCooperativeLaunch,device));
    TORCH_CHECK(cooperative,"multi-CTA persistent execution requires cooperative launch support; select persistent_single explicitly");
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
    if(direct) {
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm,dp_persistent<true,true>,Threads,0));
    } else {
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm,dp_persistent<false,true>,Threads,0));
    }
    TORCH_CHECK(sms>0&&blocks_per_sm>0,"persistent kernel has no resident CTA capacity");
    resident_block_limit=sms*blocks_per_sm;
    persistent_blocks=std::min(c,resident_block_limit);
    if(cap)persistent_blocks=std::min(persistent_blocks,cap);
    TORCH_CHECK(mode!="persistent_multi"||persistent_blocks>1,
        "persistent_multi requires at least two resident CTAs");
  }
  template<bool Direct>
  void launch_persistent(cudaStream_t stream) {
    const float* weights=Direct?input.data_ptr<float>():group_values.data_ptr<float>();
    const int* group_token=Direct?nullptr:group_tokens.data_ptr<int>();
    const int* off=offsets.data_ptr<int>();const int* perm=permutation.data_ptr<int>();
    const bool* unknown=holes.data_ptr<bool>();float* scores=costs.data_ptr<float>();
    int* src=bs.data_ptr<int>();int* tok=bt.data_ptr<int>();int* status=valid.data_ptr<int>();
    int width=Direct?vocab:g;
    TORCH_CHECK(persistent_blocks>0,"persistent execution was not configured");
    if(persistent_blocks==1) {
      dp_persistent<Direct,false><<<1,Threads,0,stream>>>(sources,labels,off,perm,
          weights,group_token,unknown,scores,src,tok,status,c,width,h,mask);
    } else {
      TORCH_CHECK(persistent_blocks<=resident_block_limit,"cooperative grid exceeds resident capacity");
      void* arguments[]={&sources,&labels,&off,&perm,&weights,&group_token,&unknown,
          &scores,&src,&tok,&status,&c,&width,&h,&mask};
      C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
          reinterpret_cast<const void*>(dp_persistent<Direct,true>),
          dim3(persistent_blocks),dim3(Threads),arguments,0,stream));
    }
  }
  virtual void launch(cudaStream_t stream){
    initialize<<<(c+255)/256,256,0,stream>>>(costs.data_ptr<float>(),valid.data_ptr<int>(),c,start);
    validate_scores<<<std::min<int64_t>(32768,(int64_t(h)*vocab+255)/256),256,0,stream>>>(
      input.data_ptr<float>(),holes.data_ptr<bool>(),valid.data_ptr<int>(),int64_t(h)*vocab,vocab);
    if(!direct){
      if(tiled_classes){
        class_tile_maximum<<<dim3((tiles+7)/8,h),256,0,stream>>>(input.data_ptr<float>(),holes.data_ptr<bool>(),token_ids,
          classes_perm.data_ptr<int>(),tile_begin.data_ptr<int>(),tile_end.data_ptr<int>(),tile_values.data_ptr<float>(),tile_tokens.data_ptr<int>(),valid.data_ptr<int>(),vocab,tiles,mask);
        merge_class_tiles<<<dim3((k+7)/8,h),256,0,stream>>>(tile_offsets.data_ptr<int>(),tile_values.data_ptr<float>(),tile_tokens.data_ptr<int>(),class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),k,tiles);
      }else{
      class_maximum<<<dim3((k+7)/8,h),256,0,stream>>>(input.data_ptr<float>(),holes.data_ptr<bool>(),token_ids,
        classes_offsets.data_ptr<int>(),classes_perm.data_ptr<int>(),class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),valid.data_ptr<int>(),vocab,k,mask);
      }
      group_maximum<<<dim3((g+7)/8,h),256,0,stream>>>(rows,predicates,class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),
        group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),k,g,row_bytes);
    }
    if(execution_mode!="layered") {
      if(direct)launch_persistent<true>(stream);
      else launch_persistent<false>(stream);
    } else for(int p=0;p<h;++p){
      if(direct)dp_step<true><<<c,256,0,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),input.data_ptr<float>(),nullptr,
          holes.data_ptr<bool>(),costs.data_ptr<float>(),bs.data_ptr<int>(),bt.data_ptr<int>(),valid.data_ptr<int>(),c,vocab,p,mask);
      else dp_step<false><<<c,256,0,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),
          holes.data_ptr<bool>(),costs.data_ptr<float>(),bs.data_ptr<int>(),bt.data_ptr<int>(),valid.data_ptr<int>(),c,g,p,mask);
    }
    trace<<<1,1,0,stream>>>(costs.data_ptr<float>(),terminal,bs.data_ptr<int>(),bt.data_ptr<int>(),out.data_ptr<int64_t>(),valid.data_ptr<int>(),
      accumulated.data_ptr<int>(),end.data_ptr<int>(),final_score.data_ptr<float>(),h,c,mask);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  void capture(cudaStream_t stream){
    cudaStream_t capture_stream;cudaEvent_t ready;
    C10_CUDA_CHECK(cudaStreamCreateWithFlags(&capture_stream,cudaStreamNonBlocking));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventRecord(ready,stream));C10_CUDA_CHECK(cudaStreamWaitEvent(capture_stream,ready,0));
    C10_CUDA_CHECK(cudaStreamBeginCapture(capture_stream,cudaStreamCaptureModeThreadLocal));
    launch(capture_stream);C10_CUDA_CHECK(cudaStreamEndCapture(capture_stream,&graph));
    C10_CUDA_CHECK(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
    C10_CUDA_CHECK(cudaEventDestroy(ready));C10_CUDA_CHECK(cudaStreamDestroy(capture_stream));last_stream=stream;
  }
  Tensor run(Tensor scores,Tensor unknown){
    TORCH_CHECK(!closed,"native solver is closed");
    TORCH_CHECK(scores.device()==input.device()&&scores.scalar_type()==torch::kFloat32&&scores.is_contiguous()&&scores.sizes()==input.sizes(),"native scores must be contiguous FP32 HxV");
    TORCH_CHECK(unknown.device()==input.device()&&unknown.scalar_type()==torch::kBool&&unknown.is_contiguous()&&unknown.numel()==h,"native holes must be bool H");
    c10::cuda::CUDAGuard guard(input.device());auto stream=at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    TORCH_CHECK(stream==last_stream,"native solver stream changed; use one sequential stream per owner");
    if(bridge){FaDecodePlannerDeviceViewV1 now{};TORCH_CHECK(bridge->wait_on_stream(bridge->context,reinterpret_cast<uintptr_t>(stream),&now,bind_ranges)==5,"native planner stale");
      TORCH_CHECK(now.device_address==view.device_address&&now.horizon==view.horizon&&now.cell_count==view.cell_count&&now.application_count==view.application_count&&now.group_count==view.group_count&&now.start_cell==view.start_cell,"native planner descriptor changed");}
    std::unique_ptr<Lease> lease=bridge?std::make_unique<Lease>(bridge,stream):nullptr;
    input.copy_(scores);holes.copy_(unknown);C10_CUDA_CHECK(cudaGraphLaunch(executable,stream));last_stream=stream;
    if(lease)lease->finish();return out;
  }

  // Diagnostic preparation only: exactly expand this admitted RTN into token
  // edges. DP remains in the existing native CUDA kernels on both sides.
  py::dict expanded(int64_t edge_limit){
    TORCH_CHECK(!closed&&!direct&&edge_limit>0,"expanded requires a live grouped owner");
    c10::cuda::CUDAGuard guard(input.device());
    C10_CUDA_CHECK(cudaStreamSynchronize(last_stream));
    auto ci=torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
    auto host_int=[&](const void* ptr,int64_t count){
      return torch::from_blob(const_cast<void*>(ptr),{count},input.options().dtype(torch::kInt32)).cpu();};
    auto as=host_int(sources,a), ag=host_int(labels,a);
    const auto* base=reinterpret_cast<const uint8_t*>(view.device_address);
    auto ad=host_int(base+view.application_targets_offset,a);
    auto ti=host_int(token_ids,t),tc=host_int(base+view.token_class_ids_offset,t);
    auto packed=torch::from_blob(const_cast<uint8_t*>(rows),{int64_t(k)*row_bytes},input.options().dtype(torch::kUInt8)).cpu();
    Tensor pred;if(predicates)pred=host_int(predicates,g);
    std::vector<std::vector<int>> by_class(k),by_group(g);
    for(int j=0;j<t;++j){int c=tc.data_ptr<int>()[j],token=ti.data_ptr<int>()[j];
      TORCH_CHECK(c>=0&&c<k&&token>=0&&token<vocab,"invalid expansion class");
      if(token!=mask)by_class[c].push_back(token);}
    const auto* bits=packed.data_ptr<uint8_t>();
    for(int j=0;j<g;++j){unsigned p=predicates?pred.data_ptr<int>()[j]:j;
      for(int cl=0;cl<k;++cl)if(bits[int64_t(cl)*row_bytes+p/8]&(1<<(p%8)))
        by_group[j].insert(by_group[j].end(),by_class[cl].begin(),by_class[cl].end());
      std::sort(by_group[j].begin(),by_group[j].end());
      by_group[j].erase(std::unique(by_group[j].begin(),by_group[j].end()),by_group[j].end());}
    int64_t count=0,live=0;
    for(int i=0;i<a;++i)if(ad.data_ptr<int>()[i]>=0){int group=ag.data_ptr<int>()[i];
      TORCH_CHECK(group>=0&&group<g,"expansion group out of range");
      if(!by_group[group].empty()){count+=by_group[group].size()+1;++live;}}
    py::dict d;d["expanded_edges"]=count;d["non_mask_token_edges"]=count-live;d["grouped_applications"]=a;
    d["cells"]=c;d["start"]=start;d["budget"]=edge_limit;d["budget_exceeded"]=count>edge_limit;
    if(count>edge_limit)return d;
    std::vector<int> ss,dd,tt;ss.reserve(count);dd.reserve(count);tt.reserve(count);
    for(int i=0;i<a;++i)if(ad.data_ptr<int>()[i]>=0){int group=ag.data_ptr<int>()[i];
      if(by_group[group].empty())continue;
      for(int token:by_group[group]){ss.push_back(as.data_ptr<int>()[i]);dd.push_back(ad.data_ptr<int>()[i]);tt.push_back(token);}
      // Each wildcard consumes the same grammar transition as the grouped
      // neutral-MASK objective. MASK is a control only, never ordinary text.
      ss.push_back(as.data_ptr<int>()[i]);dd.push_back(ad.data_ptr<int>()[i]);tt.push_back(mask);}
    auto column=[&](std::vector<int>&v){return torch::from_blob(v.data(),{int64_t(v.size())},ci).to(input.device(),false,true);};
    d["source"]=column(ss);d["target"]=column(dd);d["token"]=column(tt);
    d["terminal"]=torch::from_blob(const_cast<bool*>(terminal),{c},input.options().dtype(torch::kBool)).clone();
    return d;
  }

  void prepare_class_tiles(){
    auto off=classes_offsets.cpu();std::vector<int> offsets{0},begins,ends;
    for(int cl=0;cl<k;++cl){for(int pos=off.data_ptr<int>()[cl];pos<off.data_ptr<int>()[cl+1];pos+=512){
      begins.push_back(pos);ends.push_back(std::min(pos+512,off.data_ptr<int>()[cl+1]));}
      offsets.push_back(begins.size());}
    tiles=begins.size();TORCH_CHECK(tiles>0,"empty class tiles");
    auto cpu=torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
    auto upload=[&](std::vector<int>&v){return torch::from_blob(v.data(),{int64_t(v.size())},cpu).to(input.device(),false,true);};
    tile_offsets=upload(offsets);tile_begin=upload(begins);tile_end=upload(ends);
    tile_values=empty({h,tiles},torch::kFloat32);tile_tokens=empty({h,tiles},torch::kInt32);
  }
  py::dict inspect_state(){
    TORCH_CHECK(!closed,"closed diagnostic owner");c10::cuda::CUDAGuard guard(input.device());
    C10_CUDA_CHECK(cudaStreamSynchronize(last_stream));py::dict d;
    d["costs"]=costs.cpu();d["back_source"]=bs.cpu();d["back_token"]=bt.cpu();return d;
  }
  py::dict info(){py::dict d;d["horizon"]=h;d["cells"]=c;d["applications"]=a;d["groups"]=g;d["classes"]=k;
    d["execution_mode"]=execution_mode;d["persistent_blocks"]=persistent_blocks;
    d["resident_block_limit"]=resident_block_limit;d["requested_grid_cap"]=grid_cap;
    d["dp_kernel_nodes"]=execution_mode=="layered"?h:1;
    d["layer_barrier"]=execution_mode=="layered"?"kernel boundary":persistent_blocks==1?"__syncthreads":"cooperative_groups::grid.sync";
    d["class_tiling"]=tiled_classes;d["class_tiles"]=tiles;d["token_ids_scanned"]=t;d["native_cuda_graph"]=true;d["precision"]="float32";d["tie_policy"]="minimum original application ordinal";
    std::unordered_set<const void*> seen;int64_t bytes=0;
    for(const auto& tensor:std::vector<Tensor>{input,holes,costs,bs,bt,out,valid,accumulated,end,final_score,
        offsets,permutation,csr_columns,csr_temp,classes_offsets,classes_perm,class_columns,class_temp,
        class_values,class_tokens,group_values,group_tokens,tile_offsets,tile_begin,tile_end,tile_values,tile_tokens}){
      if(tensor.defined()&&seen.insert(tensor.data_ptr()).second)bytes+=tensor.nbytes();}
    d["direct_dfa"]=direct;d["workspace_bytes"]=bytes;d["score_validation"]="all known vocabulary entries";return d;}
};

#include "workspace.cuh"

std::shared_ptr<NativeSolver> prepare_native(py::capsule capsule,Tensor anchor,int mask,bool tiled_classes,
    const std::string& execution_mode,int grid_cap){
  TORCH_CHECK(anchor.is_cuda()&&anchor.dim()==2&&anchor.scalar_type()==torch::kFloat32,"native anchor FP32 CUDA HxV required");
  auto* bridge=static_cast<FaDecodePlannerDmaBridgeV1*>(PyCapsule_GetPointer(capsule.ptr(),FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE));
  TORCH_CHECK(bridge&&bridge->abi_version==FA_DECODE_PLANNER_DMA_BRIDGE_ABI,"native planner bridge ABI mismatch");
  c10::cuda::CUDAGuard guard(anchor.device());auto stream=at::cuda::getCurrentCUDAStream(anchor.get_device()).stream();
  FaDecodePlannerDeviceViewV1 v{};TORCH_CHECK(bridge->wait_on_stream(bridge->context,reinterpret_cast<uintptr_t>(stream),&v,bind_ranges)==5,"native planner admission failed");Lease lease{bridge,stream};
  TORCH_CHECK(v.horizon==anchor.size(0)&&v.cell_count&&v.group_count&&v.packed_class_count&&v.token_id_count&&v.start_cell<v.cell_count&&applications_within(v),"native planner geometry invalid");
  auto within=[&](uint64_t off,uint64_t bytes,int align){return off%align==0&&off<=v.input_bytes&&bytes<=v.input_bytes-off;};
  TORCH_CHECK(within(v.token_ids_offset,uint64_t(v.token_id_count)*4,4)&&within(v.token_class_ids_offset,uint64_t(v.token_id_count)*4,4)&&
    within(v.packed_rows_offset,v.packed_row_byte_count,1)&&within(v.terminal_offset,v.cell_count,1)&&
    (!v.predicate_count||within(v.group_predicate_ids_offset,uint64_t(v.group_count)*4,4)),"native descriptor bounds");
  auto s=std::make_shared<NativeSolver>();s->bridge_owner=capsule;s->bridge=bridge;s->view=v;s->input=anchor;
  s->h=v.horizon;s->vocab=anchor.size(1);s->c=v.cell_count;s->a=v.application_count;s->g=v.group_count;s->k=v.packed_class_count;s->t=v.token_id_count;s->start=v.start_cell;s->mask=mask;
  auto* base=reinterpret_cast<const uint8_t*>(v.device_address);
  s->sources=reinterpret_cast<const int*>(base+v.application_sources_offset);s->labels=reinterpret_cast<const int*>(base+v.application_groups_offset);
  s->terminal=reinterpret_cast<const bool*>(base+v.terminal_offset);s->token_ids=reinterpret_cast<const uint32_t*>(base+v.token_ids_offset);
  s->rows=base+v.packed_rows_offset;s->predicates=v.predicate_count?reinterpret_cast<const uint32_t*>(base+v.group_predicate_ids_offset):nullptr;
  s->row_bytes=((v.predicate_count?v.predicate_count:v.group_count)+7)/8;
  TORCH_CHECK(uint64_t(s->row_bytes)*s->k==v.packed_row_byte_count,"native packed rows mismatch");
  s->allocate();
  s->csr(reinterpret_cast<const int*>(base+v.application_targets_offset),s->a,s->c,s->offsets,s->permutation,s->csr_columns,s->csr_temp,stream);
  s->csr(reinterpret_cast<const int*>(base+v.token_class_ids_offset),s->t,s->k,s->classes_offsets,s->classes_perm,s->class_columns,s->class_temp,stream);
  TORCH_CHECK(s->valid.item<int>()==1,"native planner CSR invalid");
  s->tiled_classes=tiled_classes;if(tiled_classes)s->prepare_class_tiles();
  s->configure_execution(execution_mode,grid_cap);
  s->capture(stream);lease.finish();return s;
}
std::shared_ptr<NativeSolver> prepare_dfa(Tensor src,Tensor dst,Tensor token,Tensor terminal,int h,int vocab,int start,int mask,
    const std::string& execution_mode,int grid_cap){
  TORCH_CHECK(src.is_cuda()&&src.scalar_type()==torch::kInt32&&dst.scalar_type()==torch::kInt32&&token.scalar_type()==torch::kInt32&&
    src.is_contiguous()&&dst.is_contiguous()&&token.is_contiguous()&&src.numel()==dst.numel()&&src.numel()==token.numel(),"DFA int32 edge columns required");
  TORCH_CHECK(terminal.is_cuda()&&terminal.scalar_type()==torch::kBool&&terminal.is_contiguous()&&src.device()==dst.device()&&src.device()==token.device()&&src.device()==terminal.device(),"DFA device mismatch");
  TORCH_CHECK(h>0&&h<=256&&vocab>0&&terminal.numel()>0&&terminal.numel()<INT_MAX&&src.numel()<INT_MAX&&start>=0&&start<terminal.numel(),"DFA geometry bounds");
  c10::cuda::CUDAGuard guard(src.device());auto stream=at::cuda::getCurrentCUDAStream(src.get_device()).stream();
  auto s=std::make_shared<NativeSolver>();s->direct=true;s->input=torch::empty({0},src.options().dtype(torch::kFloat32));
  s->keep={src,dst,token,terminal};s->sources=src.data_ptr<int>();s->labels=token.data_ptr<int>();s->terminal=terminal.data_ptr<bool>();
  s->h=h;s->c=terminal.numel();s->a=src.numel();s->vocab=vocab;s->start=start;s->mask=mask;
  if(src.numel()){TORCH_CHECK(src.min().item<int>()>=0&&src.max().item<int>()<s->c&&token.min().item<int>()>=0&&token.max().item<int>()<vocab,"DFA edge values invalid");}
  s->allocate();s->csr(dst.data_ptr<int>(),s->a,s->c,s->offsets,s->permutation,s->csr_columns,s->csr_temp,stream);
  TORCH_CHECK(s->valid.item<int>()==1,"DFA target values invalid");
  s->configure_execution(execution_mode,grid_cap);s->capture(stream);return s;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
  bind_workspace(m);
  py::class_<NativeSolver,std::shared_ptr<NativeSolver>>(m,"NativeSolver",py::module_local())
    .def("expanded",&NativeSolver::expanded).def("run",&NativeSolver::run).def("close",&NativeSolver::close).def("info",&NativeSolver::info).def("inspect_state",&NativeSolver::inspect_state)
    .def_readonly("status",&NativeSolver::valid).def_readonly("accumulated_status",&NativeSolver::accumulated)
    .def_readonly("end_state",&NativeSolver::end).def_readonly("score",&NativeSolver::final_score);
  m.def("prepare_native",&prepare_native,py::arg("capsule"),py::arg("anchor"),py::arg("mask"),
      py::arg("tiled_classes")=true,py::arg("execution_mode")="persistent",py::arg("grid_cap")=0);
  m.def("prepare_dfa",&prepare_dfa,py::arg("source"),py::arg("destination"),py::arg("token"),
      py::arg("terminal"),py::arg("horizon"),py::arg("vocab_size"),py::arg("start"),py::arg("mask"),
      py::arg("execution_mode")="persistent",py::arg("grid_cap")=0);
}
