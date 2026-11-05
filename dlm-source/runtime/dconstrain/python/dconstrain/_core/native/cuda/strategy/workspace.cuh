#pragma once
#include <sstream>
#include <chrono>
#include <limits>
#include <pybind11/stl.h>
#include <c10/cuda/CUDACachingAllocator.h>

namespace shortrow_detail {
__global__ void metadata(int* meta,int* okay,bool* holes,int start,int cells,int edges,
                         int groups,int classes,int tokens,int horizon,int r0,int r1,int r2,bool skip_dead) {
  if(!threadIdx.x){meta[0]=start;meta[1]=cells;meta[2]=edges;meta[3]=groups;
    meta[4]=classes;meta[5]=tokens;meta[6]=r0;meta[7]=r1;meta[8]=r2;meta[9]=skip_dead;okay[0]=1;}
  if(threadIdx.x<horizon)holes[threadIdx.x]=false;
}
// Semantics of _condition_scores + native_tape validation + reserved masking.
// Validation is after conditioning, so NaNs in observed rows are overwritten
// exactly as before. Invalid known token IDs poison status without a host read.
__global__ void condition_validate(float* scores,const bool* holes,const int64_t* fixed,
    const bool* fixed_mask,const int64_t* proposals,const bool* candidates,
    const int* meta,int* valid,int64_t count,int vocab) {
  int p=blockIdx.y;
  for(int t=blockIdx.x*blockDim.x+threadIdx.x;t<vocab;t+=gridDim.x*blockDim.x) {
    int64_t i=int64_t(p)*vocab+t;bool observed=fixed_mask[p];int64_t known=observed?fixed[p]:(candidates[p]?proposals[p]:0);
    bool known_bad=(observed||candidates[p])&&(known<0||known>=vocab);
    if(!t&&known_bad)atomicExch(valid,-3);
    bool reserved=t==meta[6]||t==meta[7]||t==meta[8];
    float score=observed?(t==fixed[p]?0.f:-INFINITY):scores[i];
    if(reserved)score=-INFINITY;
    if(observed||reserved)scores[i]=score;
    if(!holes[p]&&(isnan(score)||score==INFINITY))atomicExch(valid,-3);
  }
}
__global__ void initialize_dynamic(float* cost,int* valid,const int* prepared,
                                   const int* meta,int cells) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<cells)cost[i]=i==meta[0]?0.f:-INFINITY;
  if(!i)valid[0]=prepared[0]==1?1:-3;
}
__global__ void validate_edges(int* src,int* dst,int* label,int n,int cells,int labels,int* okay) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  if(src[i]<0||src[i]>=cells){atomicExch(okay,-3);src[i]=0;}
  if(dst[i]<0||dst[i]>=cells){atomicExch(okay,-3);dst[i]=0;}
  if(label[i]<0||label[i]>=labels){atomicExch(okay,-3);label[i]=0;}
}
__global__ void predicates(uint32_t* dst,int groups,int bound,bool identity,int* okay) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=groups)return;
  if(identity)dst[i]=i;
  else if(dst[i]>=unsigned(bound)){atomicExch(okay,-3);dst[i]=0;}
}
__global__ void pad_offsets(int* offsets,int actual,int capacity,int count) {
  int i=actual+1+blockIdx.x*blockDim.x+threadIdx.x;
  if(i<=capacity)offsets[i]=count;
}
// BLOCK-dependent class tiling is prepared on device: no .cpu(), .item(),
// pinned-host mutation or host download of class offsets on a cache hit.
__global__ void class_tiles(const int* offsets,int* tile_offsets,int* begin,int* end,
                            int classes,int capacity,int* okay,const uint32_t* live_words) {
  if(threadIdx.x||blockIdx.x)return;int n=0;
  for(int cl=0;cl<classes;++cl){tile_offsets[cl]=n;
    if(!(live_words[cl/32]&(1u<<(cl%32))))continue;
    for(int j=offsets[cl];j<offsets[cl+1];j+=512){
      if(n>=capacity){atomicExch(okay,-3);return;}
      begin[n]=j;end[n]=min(j+512,offsets[cl+1]);++n;
    }}
  tile_offsets[classes]=n;
  for(int i=n;i<capacity;++i){begin[i]=end[i]=0;}
}

// Binding only: keep class order and the original 512-token tile boundaries.
// A single block scans integer counts; tile payload and padding are then filled
// in parallel. Both kernels borrow existing storage, with no host readback.
__global__ void class_tile_offsets(const int* offsets,int* tile_offsets,
    int classes,int capacity,int* okay,const uint32_t* live_words) {
  using Scan=cub::BlockScan<int,256>;
  __shared__ typename Scan::TempStorage scratch;
  int carry=0;
  for(int base=0;base<classes;base+=256){
    int cl=base+threadIdx.x,count=0,prefix,total;
    if(cl<classes&&(live_words[cl/32]&(1u<<(cl%32))))
      count=(offsets[cl+1]-offsets[cl]+511)/512;
    Scan(scratch).ExclusiveSum(count,prefix,total);
    if(cl<classes)tile_offsets[cl]=carry+prefix;
    carry+=total;
    __syncthreads();
  }
  if(!threadIdx.x){tile_offsets[classes]=carry;if(carry>capacity)atomicExch(okay,-3);}
}
__global__ void class_tile_payload(const int* offsets,const int* tile_offsets,
    int* begin,int* end,int classes,int capacity) {
  int tile=blockIdx.x*blockDim.x+threadIdx.x;
  if(tile>=capacity)return;
  if(tile>=tile_offsets[classes]){begin[tile]=end[tile]=0;return;}
  // upper_bound handles empty/dead classes with repeated offsets exactly.
  int lo=0,hi=classes;
  while(lo<hi){int mid=lo+(hi-lo)/2;
    if(tile_offsets[mid+1]<=tile)lo=mid+1;else hi=mid;}
  int first=offsets[lo]+(tile-tile_offsets[lo])*512;
  begin[tile]=first;end[tile]=min(first+512,offsets[lo+1]);
}

template<bool Direct>
__global__ void dp_capacity(const int* source,const int* labels,const int* offsets,
    const int* permutation,const float* weights,const int* group_tokens,const bool* holes,
    float* costs,int* back_src,int* back_tok,int* valid,int cells,int width,int position,int mask,const int* meta) {
  int target=blockIdx.x;if(target>=meta[1])return;
  __shared__ float scratch[8];__shared__ int ids[8];
  persistent_dp_row<Direct>(source,labels,offsets,permutation,weights,group_tokens,holes,
      costs,back_src,back_tok,valid,cells,width,position,mask,target,scratch,ids);
}
// Transpose packed class predicates to group-major nonzero 32-class words.
// Constructed once at bind, never in the per-round Graph, without a host read.
__global__ void support_words(const uint8_t* rows,const uint32_t* predicates,
    uint32_t* words,uint32_t* live_words,int groups,int classes,int row_bytes,const int* meta) {
  int lane=threadIdx.x%32;int width=(classes+31)/32;
  int64_t word=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
  if(word>=int64_t(groups)*width)return;
  int g=word/width,cl=(word%width)*32+lane;
  bool live=false;
  if(g<meta[3]&&cl<meta[4]){unsigned p=predicates[g];live=rows[int64_t(cl)*row_bytes+p/8]&(1<<(p%8));}
  unsigned bits=__ballot_sync(0xffffffff,live);if(!lane){words[word]=bits;if(bits)atomicOr(live_words+word%width,bits);}
}
__global__ void validate_token_ids(int* tokens,int count,int vocab,int* okay) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<count&&(tokens[i]<0||tokens[i]>=vocab)){atomicExch(okay,-3);tokens[i]=0;}
}
__global__ void support_counts(const uint32_t* words,int* counts,int groups,int width) {
  int lane=threadIdx.x%32,g=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if(g>=groups)return;int n=0;
  for(int w=lane;w<width;w+=32)n+=words[int64_t(g)*width+w]!=0;
  for(int d=16;d;d/=2)n+=__shfl_down_sync(0xffffffff,n,d);
  if(!lane){counts[g]=n;if(!g)counts[groups]=0;}
}
__global__ void support_scatter(const uint32_t* words,const int* offsets,
    int* ids,uint32_t* bits,int groups,int width) {
  int lane=threadIdx.x%32,g=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if(g>=groups)return;int seen=0;
  for(int base=0;base<width;base+=32){int w=base+lane;
    unsigned value=w<width?words[int64_t(g)*width+w]:0;
    unsigned live=__ballot_sync(0xffffffff,value!=0);
    if(value){int slot=offsets[g]+seen+__popc(live&((1u<<lane)-1));ids[slot]=w;bits[slot]=value;}
    seen+=__popc(live);
  }
}
__device__ void sparse_group_best(const int* support_offsets,const int* support_ids,
    const uint32_t* support_bits,const float* class_values,const int* class_tokens,
    int classes,int g,int position,float& best,int& tok) {
  int lane=threadIdx.x%32;
  for(int j=support_offsets[g];j<support_offsets[g+1];++j)if(support_bits[j]&(1u<<lane)){
    int cl=32*support_ids[j]+lane;
    better(class_values[int64_t(position)*classes+cl],class_tokens[int64_t(position)*classes+cl],best,tok);
  }
  warp_best(best,tok);
}
__global__ void group_capacity(const int* support_offsets,const int* support_ids,const uint32_t* support_bits,
    const float* class_values,const int* class_tokens,float* maxima,int* tokens,
    int classes,int groups,const int* meta) {
  int g=(blockIdx.x*blockDim.x+threadIdx.x)/32,p=blockIdx.y,lane=threadIdx.x%32;
  if(g>=meta[3])return;
  float best=-INFINITY;int tok=INT_MAX;
  sparse_group_best(support_offsets,support_ids,support_bits,class_values,class_tokens,classes,g,p,best,tok);
  if(!lane){maxima[int64_t(p)*groups+g]=best;tokens[int64_t(p)*groups+g]=tok;}
}

// One warp per frontier row. Only the two adjacent DP layers and the current
// position's group maxima live in shared memory. Backpointers remain global;
// group maxima, H intermediate cost layers and the separate trace kernel do not.
template<int Width> __device__ __forceinline__ void subgroup_best(float&,int&);
template<bool Direct,bool FuseGroups,int Width=32>
__global__ void fused_small(const int* source,const int* labels,const int* offsets,
    const int* permutation,const bool* terminal,const float* input,const bool* holes,
    const int* support_offsets,const int* support_ids,const uint32_t* support_bits,const float* class_values,
    const int* class_tokens,int* back_src,int* back_tok,int64_t* output,int* valid,
    int* accumulated,int* end_out,float* score_out,const int* meta,
    int cells,int groups,int classes,int row_bytes,int vocab,int horizon,int mask) {
  extern __shared__ unsigned char memory[];
  float* previous=reinterpret_cast<float*>(memory);float* next=previous+cells;
  float* group_values=next+cells;int* group_tokens=reinterpret_cast<int*>(group_values+groups);
  int lane=threadIdx.x%32,warp=threadIdx.x/32;int active_cells=meta[1],active_groups=meta[3],active_classes=meta[4];
  for(int i=threadIdx.x;i<cells;i+=blockDim.x)previous[i]=i==meta[0]?0.f:-INFINITY;
  __syncthreads();
  for(int position=0;position<horizon;++position) {
    if constexpr(!Direct&&FuseGroups) {
      for(int g=warp;g<active_groups;g+=blockDim.x/32) {
        float best=-INFINITY;int tok=INT_MAX;
        sparse_group_best(support_offsets,support_ids,support_bits,class_values,class_tokens,classes,g,position,best,tok);
        if(!lane){group_values[g]=best;group_tokens[g]=tok;}
      }
      __syncthreads();
    }
    for(int target=threadIdx.x/Width;target<active_cells;target+=blockDim.x/Width) {
      int row_lane=threadIdx.x%Width;float best=-INFINITY;int winner=INT_MAX;
      for(int j=offsets[target]+row_lane;j<offsets[target+1];j+=Width) {
        int original=permutation[j],src=source[original],g=labels[original];
        float w;
        if constexpr(Direct)w=holes[position]?(g==mask?0.f:-INFINITY):input[int64_t(position)*vocab+g];
        else if constexpr(FuseGroups)w=group_values[g];
        else w=class_values[int64_t(position)*groups+g];
        float score=__fadd_rn(previous[src],w);
        if(isnan(score)||score==INFINITY){atomicExch(valid,-3);continue;}
        better(score,original,best,winner);
      }
      subgroup_best<Width>(best,winner);
      if(!row_lane){bool okay=isfinite(best)&&winner!=INT_MAX;int64_t slot=int64_t(position)*cells+target;
        next[target]=best;back_src[slot]=okay?source[winner]:-1;
        if constexpr(Direct)back_tok[slot]=okay?labels[winner]:-1;
        else if constexpr(FuseGroups)back_tok[slot]=okay?group_tokens[labels[winner]]:-1;
        else back_tok[slot]=okay?class_tokens[int64_t(position)*groups+labels[winner]]:-1;
      }
    }
    __syncthreads();float* swap=previous;previous=next;next=swap;
  }
  if(!threadIdx.x) {
    float best=-INFINITY;int state=INT_MAX;
    for(int i=0;i<active_cells;++i)if(terminal[i])better(previous[i],i,best,state);
    bool invalid=valid[0]<0,okay=valid[0]==1&&isfinite(best)&&state!=INT_MAX;
    score_out[0]=best;end_out[0]=okay?state:-1;
    for(int p=horizon-1;p>=0;--p){int64_t slot=int64_t(p)*cells+(okay?state:0);
      int token=okay?back_tok[slot]:-1,next_state=okay?back_src[slot]:-1;
      if(token<0||next_state<0){okay=false;token=mask;}
      output[p]=token;state=next_state;
    }
    valid[0]=invalid?-3:int(okay);if(!okay)accumulated[0]=0;
  }
}

template<bool Direct> auto fused_kernel(int width){
  return width==4?fused_small<Direct,false,4>:width==8?fused_small<Direct,false,8>:
         width==16?fused_small<Direct,false,16>:fused_small<Direct,false,32>;
}

struct Capacity {
  int cells,edges,groups,classes,tokens,row_bytes;
};
#include "load_balance.cuh"
#include "score_kernels.cuh"
#include "group_schedule.cuh"
#include "tiny_groups.cuh"
#include "certificate_kernels.cuh"
#include "prepared_scores.cuh"
int bucket(int64_t value) {
  TORCH_CHECK(value>=0&&value<=(1LL<<28),"workspace capacity out of bounds");
  int out=1;while(out<value)out*=2;return out;
}

class Workspace:public NativeSolver {
 public:
  Capacity capacity{};
  Tensor owned_sources,owned_targets,owned_labels,owned_terminal,owned_tokens,owned_classes,owned_rows,owned_predicates;
  Tensor meta,prepared,host_status,fixed,fixed_mask,proposals,candidates,source_pointer;
  Tensor word_masks,live_class_words,support_count,support_offset,support_id,support_bits,support_scan_temp;
  Tensor job_counts,job_offsets,job_targets,job_begins,job_ends,job_heavy,job_heavy_rows,job_meta,job_temp;
  Tensor job_values,job_ids,job_completion,terminal_values,terminal_ids,trace_jumps;
  Tensor token_class,frozen_safe,tile_min,class_min,group_min,sorted_source,sorted_label;
  Tensor short_group_ids,long_group_ids,group_bucket_counts;
  int group_support_threshold=0;
  Tensor tiny_group_size,tiny_group_classes;
  bool tiny_groups=false;
  bool trial=false,frozen_fast=false,merged_scores=false,physical_payload=false,skip_dead=false,checkpoint_trace=false;
  bool prepared_pipeline=false,prepared_fixed=false,prepared_strict_native=false;
  bool parallel_class_tiles=false;
  uintptr_t source_bridge_context=0;uint64_t source_device_address=0;
  std::vector<int64_t> prepared_reserved;
  int dp_width=32,group_width=32;
  int job_capacity=0,heavy_capacity=0;
  bool busy=false;uint64_t epoch=0,binds=0,runs=0,status_syncs=0,captures=0;
  int actual_c=0,actual_a=0,actual_g=0,actual_k=0,actual_t=0;
  cudaEvent_t done=nullptr;
  std::string requested_mode;
  bool edge_mode()const{return execution_mode=="edge32"||execution_mode=="edge8";}
  bool multi_end()const{return execution_mode=="warp32_multi"||(edge_mode()&&c>=4096);}
  void configure_subpersistent(int cap) {
    execution_mode="subpersistent";grid_cap=cap;
    int cooperative=0,sms=0,per_sm=0,device=input.get_device();
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&cooperative,cudaDevAttrCooperativeLaunch,device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
    if(direct)C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm,subpersistent_kernel<true,true>(dp_width),128,0));
    else C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm,subpersistent_kernel<false,true>(dp_width),128,0));
    resident_block_limit=sms*per_sm;
    TORCH_CHECK(resident_block_limit>0,"subpersistent has no resident capacity");
    persistent_blocks=std::min((c+(128/dp_width)-1)/(128/dp_width),resident_block_limit);
    if(cap)persistent_blocks=std::min(persistent_blocks,cap);
    TORCH_CHECK(cooperative||persistent_blocks==1,"multi-CTA subgroup persistent requires cooperative launch");
  }
  template<bool Direct> void launch_subpersistent(cudaStream_t stream) {
    const float* weights=Direct?input.data_ptr<float>():group_values.data_ptr<float>();
    const int* tokens=Direct?nullptr:group_tokens.data_ptr<int>();
    const int* off=offsets.data_ptr<int>();const int* perm=permutation.data_ptr<int>();
    const bool* unknown=holes.data_ptr<bool>();float* values=costs.data_ptr<float>();
    int* src=bs.data_ptr<int>();int* tok=bt.data_ptr<int>();int* code=valid.data_ptr<int>();
    const int* metadata=meta.data_ptr<int>();int width=Direct?vocab:g;
    void* arguments[]={&sources,&labels,&off,&perm,&weights,&tokens,&unknown,
        &values,&src,&tok,&code,&c,&width,&h,&mask,&metadata};
    if(persistent_blocks==1) {
      C10_CUDA_CHECK(cudaLaunchKernel(reinterpret_cast<const void*>(subpersistent_kernel<Direct,false>(dp_width)),
          dim3(1),dim3(128),arguments,0,stream));
    } else {
      TORCH_CHECK(persistent_blocks<=resident_block_limit,"subpersistent exceeds resident grid");
      C10_CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(subpersistent_kernel<Direct,true>(dp_width)),
          dim3(persistent_blocks),dim3(128),arguments,0,stream));
    }
  }
  ~Workspace(){try{c10::cuda::CUDAGuard guard(input.device());if(!closed)close_no_throw();if(done)cudaEventDestroy(done);}catch(...){}}

  void reserve_csr(int count,int cells,Tensor& off,Tensor& perm,Tensor& columns,Tensor& temp) {
    size_t bytes=0;C10_CUDA_CHECK(fa_decode::solver::StableCsrTemporaryBytes(count,&bytes));
    off=empty({int64_t(cells)+1},torch::kInt32);perm=empty({count},torch::kInt32);
    columns=empty({3,count},torch::kInt32);temp=empty({int64_t(bytes)+4096},torch::kUInt8);
  }
  void build_csr(const int* keys,int count,int actual,int limit,Tensor& off,Tensor& perm,
                 Tensor& columns,Tensor& temp,cudaStream_t stream) {
    size_t need=0;C10_CUDA_CHECK(fa_decode::solver::StableCsrTemporaryBytes(count,&need));
    TORCH_CHECK(need<=size_t(temp.numel()),"CSR temporary capacity policy changed");
    int cap=columns.size(1);auto ptr=columns.data_ptr<int>();
    fa_decode::solver::StableCsrWorkspace scratch{ptr,ptr+cap,ptr+2*cap,temp.data_ptr(),size_t(temp.numel()),cap};
    C10_CUDA_CHECK(fa_decode::solver::BuildStableApplicationCsr(keys,count,actual,off.data_ptr<int>(),
      perm.data_ptr<int>(),prepared.data_ptr<int>(),scratch,stream));
    if(actual<limit)pad_offsets<<<(limit-actual+255)/256,256,0,stream>>>(off.data_ptr<int>(),actual,limit,count);
  }
  void reserve(Tensor anchor,int horizon,int vocabulary,int mask_id,Capacity cap,bool is_direct,
               const std::string& mode,int grid) {
    TORCH_CHECK(grid>=0,"grid_cap must be nonnegative");
    capacity=cap;h=horizon;vocab=vocabulary;mask=mask_id;direct=is_direct;
    c=cap.cells;a=cap.edges;g=cap.groups;k=cap.classes;t=cap.tokens;row_bytes=cap.row_bytes;
    const char* parallel_tiles=std::getenv("DCONSTRAIN_PARALLEL_CLASS_TILES");
    parallel_class_tiles=parallel_tiles&&std::string(parallel_tiles)=="1";
    std::string base_mode=mode;
    if(mode.rfind("trial:",0)==0){
      trial=true;std::istringstream parts(mode.substr(6));std::string p;
      base_mode="warp32_trace";
      while(std::getline(parts,p,':')){
        if(p=="w4"||p=="w8"||p=="w16"||p=="w32"){dp_width=std::stoi(p.substr(1));base_mode="warp"+p.substr(1)+"_trace";}
        else if(p=="g4"||p=="g8"||p=="g16"||p=="g32")group_width=std::stoi(p.substr(1));
        else if(p=="frozen")frozen_fast=true;
        else if(p=="merged")merged_scores=true;
        else if(p=="payload")physical_payload=true;
        else if(p=="skip")skip_dead=true;
        else if(p=="trace16")checkpoint_trace=true;
        else if(p=="prepared")prepared_pipeline=true;
        else if(p=="support8"||p=="support16"||p=="support32")group_support_threshold=std::stoi(p.substr(7));
        else if(p=="tiny4")tiny_groups=true;
        else if(p=="auto"||p=="layered"||p=="trace_only"||p=="edge8"||p=="edge32"||p=="persistent"||p=="persistent_single"||p=="persistent_multi"||p=="fused_dp"||p=="subpersistent")base_mode=p;
        else TORCH_CHECK(false,"unknown trial feature: ",p);
      }
      TORCH_CHECK(!direct||(!frozen_fast&&!merged_scores),"score trials require native grouped graph");
      TORCH_CHECK(!merged_scores||k<=4096,"shared class-score trial capacity limit");
      TORCH_CHECK(!group_support_threshold||!merged_scores,"support scheduling requires the original shared class-score array");
      TORCH_CHECK(!tiny_groups||(!group_support_threshold&&!merged_scores),"tiny groups require the original class-score array");
      TORCH_CHECK(!physical_payload||base_mode.rfind("warp",0)==0,"payload trial requires layered subwarp DP");
    }
    input=anchor;allocate();
    if(group_support_threshold&&(direct||k<512||g<64))group_support_threshold=0;
    if(tiny_groups&&(direct||g<512))tiny_groups=false;
    if(group_support_threshold||tiny_groups){short_group_ids=empty({g},torch::kInt32);long_group_ids=empty({g},torch::kInt32);group_bucket_counts=empty({2},torch::kInt32);}
    if(tiny_groups){tiny_group_size=empty({g},torch::kInt32);tiny_group_classes=empty({g,4},torch::kInt32);}
    if(physical_payload){sorted_source=empty({a},torch::kInt32);sorted_label=empty({a},torch::kInt32);}
    if(frozen_fast){token_class=empty({vocab},torch::kInt32);frozen_safe=empty({1},torch::kInt32);tile_min=empty({k+(t+511)/512},torch::kInt32);class_min=empty({k},torch::kInt32);group_min=empty({g},torch::kInt32);}
    owned_sources=empty({a},torch::kInt32);owned_targets=empty({a},torch::kInt32);owned_labels=empty({a},torch::kInt32);
    owned_terminal=empty({c},torch::kBool);sources=owned_sources.data_ptr<int>();labels=owned_labels.data_ptr<int>();terminal=owned_terminal.data_ptr<bool>();
    meta=empty({10},torch::kInt32);prepared=empty({},torch::kInt32);
    fixed=empty({h},torch::kInt64);fixed_mask=empty({h},torch::kBool);source_pointer=empty({2},torch::kInt64);
    proposals=empty({h},torch::kInt64);candidates=empty({h},torch::kBool);
    host_status=torch::empty({},torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true));
    reserve_csr(a,c,offsets,permutation,csr_columns,csr_temp);
    if(!direct) {
      owned_tokens=empty({t},torch::kInt32);owned_classes=empty({t},torch::kInt32);
      owned_rows=empty({k,row_bytes},torch::kUInt8);owned_predicates=empty({g},torch::kInt32);
      token_ids=reinterpret_cast<const uint32_t*>(owned_tokens.data_ptr<int>());rows=owned_rows.data_ptr<uint8_t>();
      predicates=reinterpret_cast<const uint32_t*>(owned_predicates.data_ptr<int>());
      reserve_csr(t,k,classes_offsets,classes_perm,class_columns,class_temp);
      tiled_classes=true;tiles=k+(t+511)/512;
      tile_offsets=empty({int64_t(k)+1},torch::kInt32);tile_begin=empty({tiles},torch::kInt32);tile_end=empty({tiles},torch::kInt32);
      tile_values=empty({h,tiles},torch::kFloat32);tile_tokens=empty({h,tiles},torch::kInt32);
      int width=(k+31)/32;
      live_class_words=empty({width},torch::kInt32);
      word_masks=empty({g,width},torch::kInt32);support_count=empty({int64_t(g)+1},torch::kInt32);
      support_offset=empty({int64_t(g)+1},torch::kInt32);
      support_id=empty({g,width},torch::kInt32);support_bits=empty({g,width},torch::kInt32);
      size_t scan_bytes=0;
      C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr,scan_bytes,support_count.data_ptr<int>(),support_offset.data_ptr<int>(),g+1));
      support_scan_temp=empty({int64_t(scan_bytes)},torch::kUInt8);
    }
    requested_mode=mode;
    const std::string& selected_mode=base_mode;
    bool small=c<=128&&a<=8192&&(direct||(g<=256&&k<=256));
    if(selected_mode=="auto") {
      // H20 measurements: 9/16-cell graphs benefit, 35/54-cell graphs do not.
      // Group reduction stays parallel by default; full fusion is experimental.
      execution_mode=c<=16&&a<=256?"fused_dp":"layered";
    } else if(selected_mode=="fused_small"||selected_mode=="fused_dp") {
      TORCH_CHECK(selected_mode!="fused_small"||small,"fused_small capacity exceeds admitted bounds");
      TORCH_CHECK(2*size_t(c)*sizeof(float)<=size_t(at::cuda::getDeviceProperties(input.get_device())->sharedMemPerBlockOptin),"fused DP exceeds device shared memory");
      if(selected_mode=="fused_dp"){auto fn=direct?fused_kernel<true>(dp_width):fused_kernel<false>(dp_width);
        // This limit belongs to the CUDA function, not to one workspace.
        // A smaller allocation must not lower it underneath a cached graph.
        cudaFuncAttributes attributes{};C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes,fn));
        size_t limit=size_t(at::cuda::getDeviceProperties(input.get_device())->sharedMemPerBlockOptin)-attributes.sharedSizeBytes;
        TORCH_CHECK(2*size_t(c)*sizeof(float)<=limit,"fused DP exceeds available dynamic shared memory");
        C10_CUDA_CHECK(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,int(limit)));}
      execution_mode=selected_mode;
    } else if(selected_mode=="warp4_trace"||selected_mode=="warp16_trace"||selected_mode=="warp32"||selected_mode=="warp8"||selected_mode=="warp32_trace"||selected_mode=="warp8_trace"||selected_mode=="trace_only"||selected_mode=="warp32_multi"||selected_mode=="edge32"||selected_mode=="edge8")execution_mode=selected_mode;
    else if(selected_mode=="subpersistent")configure_subpersistent(grid);
    else configure_execution(selected_mode,grid);
    if(edge_mode()){
      job_capacity=c+a/EdgeTile;heavy_capacity=std::max(1,std::min(c,a/(EdgeTile+1)));
      job_counts=empty({int64_t(c)+1},torch::kInt32);job_offsets=empty({int64_t(c)+1},torch::kInt32);
      job_targets=empty({job_capacity},torch::kInt32);job_begins=empty({job_capacity},torch::kInt32);job_ends=empty({job_capacity},torch::kInt32);
      job_heavy=empty({c},torch::kInt32);job_meta=empty({2},torch::kInt32);
      job_heavy_rows=empty({heavy_capacity},torch::kInt32);
      job_values=empty({job_capacity},torch::kFloat32);job_ids=empty({job_capacity},torch::kInt32);job_completion=empty({heavy_capacity},torch::kInt32);
      size_t bytes=0;C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr,bytes,job_counts.data_ptr<int>(),job_offsets.data_ptr<int>(),c+1));
      job_temp=empty({int64_t(bytes)},torch::kUInt8);
    }
    if(checkpoint_trace)trace_jumps=empty({(h+15)/16,c},torch::kInt32);
    if(multi_end()){terminal_values=empty({(c+255)/256},torch::kFloat32);terminal_ids=empty({(c+255)/256},torch::kInt32);}
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
  }
  void copy(void* dst,const void* src,size_t bytes,cudaStream_t stream) {
    if(bytes)C10_CUDA_CHECK(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,stream));
  }
  void begin(int cells,int edges,int groups,int classes,int tokens,int start_cell,cudaStream_t stream,
             const std::vector<int64_t>& reserved={}) {
    TORCH_CHECK(!closed&&!busy,"workspace is busy or closed");
    TORCH_CHECK(reserved.size()<=3,"at most three reserved IDs supported");
    prepared_reserved=reserved;prepared_fixed=false;source_bridge_context=0;source_device_address=0;
    for(auto token:reserved)TORCH_CHECK(token>=0&&token<vocab,"reserved token out of vocabulary");
    busy=true;++epoch;++binds;
    actual_c=cells;actual_a=edges;actual_g=groups;actual_k=classes;actual_t=tokens;start=start_cell;
    metadata<<<1,256,0,stream>>>(meta.data_ptr<int>(),prepared.data_ptr<int>(),holes.data_ptr<bool>(),start_cell,cells,edges,groups,classes,tokens,h,
      reserved.size()>0?reserved[0]:-1,reserved.size()>1?reserved[1]:-1,reserved.size()>2?reserved[2]:-1,skip_dead);
    C10_CUDA_CHECK(cudaMemsetAsync(owned_terminal.data_ptr(),0,owned_terminal.nbytes(),stream));
  }
  void finish_bind(cudaStream_t stream) {
    if(actual_a)validate_edges<<<(actual_a+255)/256,256,0,stream>>>(owned_sources.data_ptr<int>(),owned_targets.data_ptr<int>(),owned_labels.data_ptr<int>(),actual_a,actual_c,direct?vocab:actual_g,prepared.data_ptr<int>());
    build_csr(owned_targets.data_ptr<int>(),actual_a,actual_c,c,offsets,permutation,csr_columns,csr_temp,stream);
    if(physical_payload&&actual_a)reorder_payload<<<(actual_a+255)/256,256,0,stream>>>(permutation.data_ptr<int>(),sources,labels,sorted_source.data_ptr<int>(),sorted_label.data_ptr<int>(),actual_a);
    if(edge_mode()){
      C10_CUDA_CHECK(cudaMemsetAsync(job_meta.data_ptr(),0,job_meta.nbytes(),stream));
      count_row_jobs<<<(c+256)/256,256,0,stream>>>(offsets.data_ptr<int>(),job_counts.data_ptr<int>(),job_heavy.data_ptr<int>(),job_meta.data_ptr<int>(),c,meta.data_ptr<int>());
      size_t bytes=job_temp.numel();C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(job_temp.data_ptr(),bytes,job_counts.data_ptr<int>(),job_offsets.data_ptr<int>(),c+1,stream));
      scatter_row_jobs<<<(actual_c+255)/256,256,0,stream>>>(offsets.data_ptr<int>(),job_offsets.data_ptr<int>(),job_targets.data_ptr<int>(),job_begins.data_ptr<int>(),job_ends.data_ptr<int>(),job_meta.data_ptr<int>(),meta.data_ptr<int>(),job_heavy.data_ptr<int>(),job_heavy_rows.data_ptr<int>());
    }
    if(!direct) {
      build_csr(owned_classes.data_ptr<int>(),actual_t,actual_k,k,classes_offsets,classes_perm,class_columns,class_temp,stream);
      int width=(k+31)/32;int64_t words=int64_t(g)*width;
      C10_CUDA_CHECK(cudaMemsetAsync(live_class_words.data_ptr(),0,live_class_words.nbytes(),stream));
      support_words<<<(words+7)/8,256,0,stream>>>(rows,predicates,reinterpret_cast<uint32_t*>(word_masks.data_ptr<int>()),reinterpret_cast<uint32_t*>(live_class_words.data_ptr<int>()),g,k,row_bytes,meta.data_ptr<int>());
      // A class with no group support can never affect an application score.
      // Token IDs are still checked at bind; full score validation stays in Graph.
      validate_token_ids<<<(actual_t+255)/256,256,0,stream>>>(owned_tokens.data_ptr<int>(),actual_t,vocab,prepared.data_ptr<int>());
      if(parallel_class_tiles){
        class_tile_offsets<<<1,256,0,stream>>>(classes_offsets.data_ptr<int>(),tile_offsets.data_ptr<int>(),k,tiles,prepared.data_ptr<int>(),reinterpret_cast<uint32_t*>(live_class_words.data_ptr<int>()));
        class_tile_payload<<<(tiles+255)/256,256,0,stream>>>(classes_offsets.data_ptr<int>(),tile_offsets.data_ptr<int>(),tile_begin.data_ptr<int>(),tile_end.data_ptr<int>(),k,tiles);
      }else class_tiles<<<1,1,0,stream>>>(classes_offsets.data_ptr<int>(),tile_offsets.data_ptr<int>(),tile_begin.data_ptr<int>(),tile_end.data_ptr<int>(),k,tiles,prepared.data_ptr<int>(),reinterpret_cast<uint32_t*>(live_class_words.data_ptr<int>()));
      support_counts<<<(g+7)/8,256,0,stream>>>(reinterpret_cast<uint32_t*>(word_masks.data_ptr<int>()),support_count.data_ptr<int>(),g,width);
      size_t scan_bytes=support_scan_temp.numel();
      C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(support_scan_temp.data_ptr(),scan_bytes,support_count.data_ptr<int>(),support_offset.data_ptr<int>(),g+1,stream));
      support_scatter<<<(g+7)/8,256,0,stream>>>(reinterpret_cast<uint32_t*>(word_masks.data_ptr<int>()),support_offset.data_ptr<int>(),support_id.data_ptr<int>(),reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),g,width);
      if(group_support_threshold){
        C10_CUDA_CHECK(cudaMemsetAsync(group_bucket_counts.data_ptr(),0,2*sizeof(int),stream));
        partition_group_support<<<(actual_g+255)/256,256,0,stream>>>(support_offset.data_ptr<int>(),short_group_ids.data_ptr<int>(),long_group_ids.data_ptr<int>(),group_bucket_counts.data_ptr<int>(),meta.data_ptr<int>(),group_support_threshold);
      }
      if(tiny_groups){
        C10_CUDA_CHECK(cudaMemsetAsync(group_bucket_counts.data_ptr(),0,2*sizeof(int),stream));
        partition_tiny_groups<<<(actual_g+255)/256,256,0,stream>>>(support_offset.data_ptr<int>(),support_id.data_ptr<int>(),reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),short_group_ids.data_ptr<int>(),long_group_ids.data_ptr<int>(),group_bucket_counts.data_ptr<int>(),tiny_group_size.data_ptr<int>(),tiny_group_classes.data_ptr<int>(),meta.data_ptr<int>());
      }
      if(frozen_fast){
        C10_CUDA_CHECK(cudaMemsetAsync(token_class.data_ptr(),0xff,token_class.nbytes(),stream));
        C10_CUDA_CHECK(cudaMemsetAsync(frozen_safe.data_ptr(),0,frozen_safe.nbytes(),stream));
        scatter_token_classes<<<(actual_t+255)/256,256,0,stream>>>(owned_tokens.data_ptr<int>(),owned_classes.data_ptr<int>(),token_class.data_ptr<int>(),actual_t,vocab,k,frozen_safe.data_ptr<int>());
        tile_token_minimum<<<(tiles+7)/8,256,0,stream>>>(token_ids,classes_perm.data_ptr<int>(),tile_begin.data_ptr<int>(),tile_end.data_ptr<int>(),tile_min.data_ptr<int>(),tiles);
        class_token_minimum<<<(k+7)/8,256,0,stream>>>(tile_offsets.data_ptr<int>(),tile_min.data_ptr<int>(),class_min.data_ptr<int>(),k);
        group_token_minimum<<<(g+7)/8,256,0,stream>>>(support_offset.data_ptr<int>(),support_id.data_ptr<int>(),reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),class_min.data_ptr<int>(),group_min.data_ptr<int>(),g,meta.data_ptr<int>());
      }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if(!executable){capture(stream);++captures;}else last_stream=stream;
  }
  void launch_score_inputs(cudaStream_t stream) {
    initialize_dynamic<<<(c+255)/256,256,0,stream>>>(costs.data_ptr<float>(),valid.data_ptr<int>(),prepared.data_ptr<int>(),meta.data_ptr<int>(),c);
    if(prepared_pipeline&&!prepared_fixed)clear_prepared_tapes<<<1,256,0,stream>>>(holes.data_ptr<bool>(),fixed_mask.data_ptr<bool>(),candidates.data_ptr<bool>(),h);
    else if(!prepared_pipeline&&frozen_fast)condition_frozen<<<dim3(std::min(32768,(vocab+255)/256),h),256,0,stream>>>(input.data_ptr<float>(),holes.data_ptr<bool>(),fixed.data_ptr<int64_t>(),fixed_mask.data_ptr<bool>(),proposals.data_ptr<int64_t>(),candidates.data_ptr<bool>(),meta.data_ptr<int>(),valid.data_ptr<int>(),vocab,frozen_safe.data_ptr<int>());
    else if(!prepared_pipeline)condition_validate<<<dim3(std::min(32768,(vocab+255)/256),h),256,0,stream>>>(input.data_ptr<float>(),holes.data_ptr<bool>(),fixed.data_ptr<int64_t>(),fixed_mask.data_ptr<bool>(),proposals.data_ptr<int64_t>(),candidates.data_ptr<bool>(),meta.data_ptr<int>(),valid.data_ptr<int>(),int64_t(h)*vocab,vocab);
  }
  void launch_scores(cudaStream_t stream,bool materialize_groups=false) {
    launch_score_inputs(stream);
    if(!direct){
      if(frozen_fast)class_tiles_frozen<<<dim3((tiles+7)/8,h),256,0,stream>>>(input.data_ptr<float>(),holes.data_ptr<bool>(),fixed_mask.data_ptr<bool>(),token_ids,classes_perm.data_ptr<int>(),tile_begin.data_ptr<int>(),tile_end.data_ptr<int>(),tile_values.data_ptr<float>(),tile_tokens.data_ptr<int>(),valid.data_ptr<int>(),vocab,tiles,mask,frozen_safe.data_ptr<int>());
      else class_tile_maximum<<<dim3((tiles+7)/8,h),256,0,stream>>>(input.data_ptr<float>(),holes.data_ptr<bool>(),token_ids,classes_perm.data_ptr<int>(),tile_begin.data_ptr<int>(),tile_end.data_ptr<int>(),tile_values.data_ptr<float>(),tile_tokens.data_ptr<int>(),valid.data_ptr<int>(),vocab,tiles,mask);
      if(!merged_scores){
        if(frozen_fast)merge_frozen<<<dim3((k+7)/8,h),256,0,stream>>>(tile_offsets.data_ptr<int>(),tile_values.data_ptr<float>(),tile_tokens.data_ptr<int>(),class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),k,tiles,holes.data_ptr<bool>(),fixed_mask.data_ptr<bool>(),fixed.data_ptr<int64_t>(),token_class.data_ptr<int>(),class_min.data_ptr<int>(),vocab,meta.data_ptr<int>(),frozen_safe.data_ptr<int>());
        else merge_class_tiles<<<dim3((k+7)/8,h),256,0,stream>>>(tile_offsets.data_ptr<int>(),tile_values.data_ptr<float>(),tile_tokens.data_ptr<int>(),class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),k,tiles);
      }
      if(execution_mode!="fused_small"||materialize_groups){
        if(!trial)group_capacity<<<dim3((g+7)/8,h),256,0,stream>>>(support_offset.data_ptr<int>(),support_id.data_ptr<int>(),reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),k,g,meta.data_ptr<int>());
        else if(tiny_groups)launch_tiny_group(stream);
        else if(group_support_threshold)launch_scheduled_group(stream);
        else if(group_width==4)launch_group<4>(stream);
        else if(group_width==8)launch_group<8>(stream);
        else if(group_width==16)launch_group<16>(stream);
        else launch_group<32>(stream);
      }
    }
  }
  void launch(cudaStream_t stream) override {
    launch_scores(stream);
    if(edge_mode())C10_CUDA_CHECK(cudaMemsetAsync(job_completion.data_ptr(),0,job_completion.nbytes(),stream));
    if(execution_mode=="fused_small"||execution_mode=="fused_dp") {
      auto shared=size_t(2*c+(execution_mode=="fused_small"&&!direct?2*g:0))*sizeof(float);
      if(execution_mode=="fused_dp") {if(direct)launch_fused_dp<true>(stream);else launch_fused_dp<false>(stream);}
      else if(direct)fused_small<true,false><<<1,256,shared,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),terminal,input.data_ptr<float>(),holes.data_ptr<bool>(),nullptr,nullptr,nullptr,nullptr,nullptr,bs.data_ptr<int>(),bt.data_ptr<int>(),out.data_ptr<int64_t>(),valid.data_ptr<int>(),accumulated.data_ptr<int>(),end.data_ptr<int>(),final_score.data_ptr<float>(),meta.data_ptr<int>(),c,g,k,row_bytes,vocab,h,mask);
      else if(execution_mode=="fused_small")fused_small<false,true><<<1,256,shared,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),terminal,input.data_ptr<float>(),holes.data_ptr<bool>(),support_offset.data_ptr<int>(),support_id.data_ptr<int>(),reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),bs.data_ptr<int>(),bt.data_ptr<int>(),out.data_ptr<int64_t>(),valid.data_ptr<int>(),accumulated.data_ptr<int>(),end.data_ptr<int>(),final_score.data_ptr<float>(),meta.data_ptr<int>(),c,g,k,row_bytes,vocab,h,mask);
      else fused_small<false,false><<<1,256,shared,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),terminal,input.data_ptr<float>(),holes.data_ptr<bool>(),nullptr,nullptr,nullptr,group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),bs.data_ptr<int>(),bt.data_ptr<int>(),out.data_ptr<int64_t>(),valid.data_ptr<int>(),accumulated.data_ptr<int>(),end.data_ptr<int>(),final_score.data_ptr<float>(),meta.data_ptr<int>(),c,g,k,row_bytes,vocab,h,mask);
    } else {
      bool subgroup=execution_mode=="warp4_trace"||execution_mode=="warp16_trace"||execution_mode=="warp32"||execution_mode=="warp8"||execution_mode=="warp32_trace"||execution_mode=="warp8_trace"||execution_mode=="warp32_multi";
      if(edge_mode()){
        for(int p=0;p<h;++p){if(execution_mode=="edge8"){if(direct)launch_edge<true,8>(p,stream);else launch_edge<false,8>(p,stream);}
          else {if(direct)launch_edge<true,32>(p,stream);else launch_edge<false,32>(p,stream);}}
      }else if(trial&&subgroup){
        for(int p=0;p<h;++p){
          if(dp_width==4){if(direct)launch_trial_dp<true,4>(p,stream);else launch_trial_dp<false,4>(p,stream);}
          else if(dp_width==8){if(direct)launch_trial_dp<true,8>(p,stream);else launch_trial_dp<false,8>(p,stream);}
          else if(dp_width==16){if(direct)launch_trial_dp<true,16>(p,stream);else launch_trial_dp<false,16>(p,stream);}
          else {if(direct)launch_trial_dp<true,32>(p,stream);else launch_trial_dp<false,32>(p,stream);}
        }
      }else if(subgroup){
        bool narrow=execution_mode=="warp8"||execution_mode=="warp8_trace";
        for(int p=0;p<h;++p){
          if(execution_mode=="warp4_trace"){
            if(direct)launch_subgroup<true,4>(p,stream);else launch_subgroup<false,4>(p,stream);
          }else if(execution_mode=="warp16_trace"){
            if(direct)launch_subgroup<true,16>(p,stream);else launch_subgroup<false,16>(p,stream);
          }else if(narrow){
            if(direct)dp_subgroup<true,8><<<(c+15)/16,128,0,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),input.data_ptr<float>(),nullptr,holes.data_ptr<bool>(),costs.data_ptr<float>(),bs.data_ptr<int>(),bt.data_ptr<int>(),valid.data_ptr<int>(),c,vocab,p,mask,meta.data_ptr<int>());
            else dp_subgroup<false,8><<<(c+15)/16,128,0,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),holes.data_ptr<bool>(),costs.data_ptr<float>(),bs.data_ptr<int>(),bt.data_ptr<int>(),valid.data_ptr<int>(),c,g,p,mask,meta.data_ptr<int>());
          }else{
            if(direct)dp_subgroup<true,32><<<(c+3)/4,128,0,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),input.data_ptr<float>(),nullptr,holes.data_ptr<bool>(),costs.data_ptr<float>(),bs.data_ptr<int>(),bt.data_ptr<int>(),valid.data_ptr<int>(),c,vocab,p,mask,meta.data_ptr<int>());
            else dp_subgroup<false,32><<<(c+3)/4,128,0,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),holes.data_ptr<bool>(),costs.data_ptr<float>(),bs.data_ptr<int>(),bt.data_ptr<int>(),valid.data_ptr<int>(),c,g,p,mask,meta.data_ptr<int>());
          }
        }
      } else if(execution_mode=="subpersistent") {
        if(direct)launch_subpersistent<true>(stream);else launch_subpersistent<false>(stream);
      } else if(execution_mode!="layered"&&execution_mode!="trace_only") {
        if(direct)launch_persistent<true>(stream);else launch_persistent<false>(stream);
      } else for(int p=0;p<h;++p) {
        if(direct)dp_capacity<true><<<c,256,0,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),input.data_ptr<float>(),nullptr,holes.data_ptr<bool>(),costs.data_ptr<float>(),bs.data_ptr<int>(),bt.data_ptr<int>(),valid.data_ptr<int>(),c,vocab,p,mask,meta.data_ptr<int>());
        else dp_capacity<false><<<c,256,0,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),holes.data_ptr<bool>(),costs.data_ptr<float>(),bs.data_ptr<int>(),bt.data_ptr<int>(),valid.data_ptr<int>(),c,g,p,mask,meta.data_ptr<int>());
      }
      if(checkpoint_trace){
        build_trace_jumps<<<(int64_t((h+15)/16)*c+255)/256,256,0,stream>>>(bs.data_ptr<int>(),trace_jumps.data_ptr<int>(),h,c,meta.data_ptr<int>());
        trace_checkpointed<<<1,256,0,stream>>>(costs.data_ptr<float>(),terminal,bs.data_ptr<int>(),bt.data_ptr<int>(),trace_jumps.data_ptr<int>(),out.data_ptr<int64_t>(),valid.data_ptr<int>(),accumulated.data_ptr<int>(),end.data_ptr<int>(),final_score.data_ptr<float>(),h,c,mask,meta.data_ptr<int>());
      }else if(multi_end()){
        terminal_tiles<<<(c+255)/256,256,0,stream>>>(costs.data_ptr<float>(),terminal,terminal_values.data_ptr<float>(),terminal_ids.data_ptr<int>(),h,c,meta.data_ptr<int>());
        trace_from_partials<<<1,256,0,stream>>>(terminal_values.data_ptr<float>(),terminal_ids.data_ptr<int>(),bs.data_ptr<int>(),bt.data_ptr<int>(),out.data_ptr<int64_t>(),valid.data_ptr<int>(),accumulated.data_ptr<int>(),end.data_ptr<int>(),final_score.data_ptr<float>(),h,c,mask,meta.data_ptr<int>());
      }else if(trial||execution_mode=="trace_only"||execution_mode=="warp4_trace"||execution_mode=="warp16_trace"||execution_mode=="warp32_trace"||execution_mode=="warp8_trace"||edge_mode())
        trace_parallel<<<1,256,0,stream>>>(costs.data_ptr<float>(),terminal,bs.data_ptr<int>(),bt.data_ptr<int>(),out.data_ptr<int64_t>(),valid.data_ptr<int>(),accumulated.data_ptr<int>(),end.data_ptr<int>(),final_score.data_ptr<float>(),h,c,mask,meta.data_ptr<int>());
      else trace<<<1,1,0,stream>>>(costs.data_ptr<float>(),terminal,bs.data_ptr<int>(),bt.data_ptr<int>(),out.data_ptr<int64_t>(),valid.data_ptr<int>(),accumulated.data_ptr<int>(),end.data_ptr<int>(),final_score.data_ptr<float>(),h,c,mask);
    }
    if(!prepared_pipeline)C10_CUDA_CHECK(cudaMemcpyAsync(host_status.data_ptr<int>(),valid.data_ptr<int>(),sizeof(int),cudaMemcpyDeviceToHost,stream));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  template<bool Direct> void launch_fused_dp(cudaStream_t stream){
    const int *off=offsets.data_ptr<int>(),*perm=permutation.data_ptr<int>();
    const float *in=input.data_ptr<float>(),*values=Direct?nullptr:group_values.data_ptr<float>();
    const bool* unknown=holes.data_ptr<bool>();const int* tokens=Direct?nullptr:group_tokens.data_ptr<int>();
    const int *none=nullptr;const uint32_t* bits=nullptr;
    int *src=bs.data_ptr<int>(),*tok=bt.data_ptr<int>(),*code=valid.data_ptr<int>(),*acc=accumulated.data_ptr<int>(),*ending=end.data_ptr<int>();
    int64_t* output=out.data_ptr<int64_t>();float* score=final_score.data_ptr<float>();const int* metadata=meta.data_ptr<int>();
    void* args[]={&sources,&labels,&off,&perm,&terminal,&in,&unknown,&none,&none,&bits,&values,&tokens,
      &src,&tok,&output,&code,&acc,&ending,&score,&metadata,&c,&g,&k,&row_bytes,&vocab,&h,&mask};
    C10_CUDA_CHECK(cudaLaunchKernel(reinterpret_cast<const void*>(fused_kernel<Direct>(dp_width)),dim3(1),dim3(256),args,2*size_t(c)*sizeof(float),stream));
  }
  template<bool Direct,int Width>void launch_trial_dp(int p,cudaStream_t stream){
    if(physical_payload)dp_sorted<Direct,Width><<<(c+(128/Width)-1)/(128/Width),128,0,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),sorted_source.data_ptr<int>(),sorted_label.data_ptr<int>(),Direct?input.data_ptr<float>():group_values.data_ptr<float>(),Direct?nullptr:group_tokens.data_ptr<int>(),holes.data_ptr<bool>(),costs.data_ptr<float>(),bs.data_ptr<int>(),bt.data_ptr<int>(),valid.data_ptr<int>(),c,Direct?vocab:g,p,mask,meta.data_ptr<int>());
    else launch_subgroup<Direct,Width>(p,stream);
  }
  template<int Width,bool Frozen>void launch_score_path(cudaStream_t stream){
    auto ptr=[](Tensor& t)->int*{return t.defined()?t.data_ptr<int>():nullptr;};
    if(merged_scores)merged_group_shared<Width,Frozen><<<h,256,size_t(k)*8,stream>>>(tile_offsets.data_ptr<int>(),tile_values.data_ptr<float>(),tile_tokens.data_ptr<int>(),support_offset.data_ptr<int>(),support_id.data_ptr<int>(),reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),k,g,tiles,meta.data_ptr<int>(),holes.data_ptr<bool>(),fixed_mask.data_ptr<bool>(),fixed.data_ptr<int64_t>(),ptr(token_class),ptr(group_min),rows,predicates,row_bytes,vocab,ptr(frozen_safe));
    else if(Width==32&&!Frozen)group_capacity<<<dim3((g+7)/8,h),256,0,stream>>>(support_offset.data_ptr<int>(),support_id.data_ptr<int>(),reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),k,g,meta.data_ptr<int>());
    else group_subwarp<Width,Frozen><<<dim3((g+(256/Width)-1)/(256/Width),h),256,0,stream>>>(support_offset.data_ptr<int>(),support_id.data_ptr<int>(),reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),k,g,meta.data_ptr<int>(),holes.data_ptr<bool>(),fixed.data_ptr<int64_t>(),fixed_mask.data_ptr<bool>(),ptr(token_class),ptr(group_min),rows,predicates,row_bytes,vocab,ptr(frozen_safe));
  }
  template<int Width>void launch_group(cudaStream_t stream){if(frozen_fast)launch_score_path<Width,true>(stream);else launch_score_path<Width,false>(stream);}
  template<bool Frozen>void launch_scheduled_impl(cudaStream_t stream){
    auto ptr=[](Tensor& t)->int*{return t.defined()?t.data_ptr<int>():nullptr;};
    group_scheduled_short<Frozen><<<dim3((g+31)/32,h),256,0,stream>>>(short_group_ids.data_ptr<int>(),group_bucket_counts.data_ptr<int>(),support_offset.data_ptr<int>(),support_id.data_ptr<int>(),reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),k,g,meta.data_ptr<int>(),holes.data_ptr<bool>(),fixed.data_ptr<int64_t>(),fixed_mask.data_ptr<bool>(),ptr(token_class),ptr(group_min),rows,predicates,row_bytes,vocab,ptr(frozen_safe));
    group_scheduled_long<Frozen><<<dim3(g,h),128,0,stream>>>(long_group_ids.data_ptr<int>(),group_bucket_counts.data_ptr<int>(),support_offset.data_ptr<int>(),support_id.data_ptr<int>(),reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),k,g,meta.data_ptr<int>(),holes.data_ptr<bool>(),fixed.data_ptr<int64_t>(),fixed_mask.data_ptr<bool>(),ptr(token_class),ptr(group_min),rows,predicates,row_bytes,vocab,ptr(frozen_safe));
  }
  void launch_scheduled_group(cudaStream_t stream){if(frozen_fast)launch_scheduled_impl<true>(stream);else launch_scheduled_impl<false>(stream);}
  template<bool Frozen>void launch_tiny_impl(cudaStream_t stream){
    auto ptr=[](Tensor& t)->int*{return t.defined()?t.data_ptr<int>():nullptr;};
    group_tiny_direct<Frozen><<<dim3(std::min(128,(g+255)/256),h),256,0,stream>>>(short_group_ids.data_ptr<int>(),group_bucket_counts.data_ptr<int>(),tiny_group_size.data_ptr<int>(),tiny_group_classes.data_ptr<int>(),class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),k,g,meta.data_ptr<int>(),holes.data_ptr<bool>(),fixed.data_ptr<int64_t>(),fixed_mask.data_ptr<bool>(),ptr(token_class),ptr(group_min),rows,predicates,row_bytes,vocab,ptr(frozen_safe));
    group_tiny_regular<Frozen><<<dim3(std::min(128,(g+31)/32),h),256,0,stream>>>(long_group_ids.data_ptr<int>(),group_bucket_counts.data_ptr<int>(),support_offset.data_ptr<int>(),support_id.data_ptr<int>(),reinterpret_cast<uint32_t*>(support_bits.data_ptr<int>()),class_values.data_ptr<float>(),class_tokens.data_ptr<int>(),group_values.data_ptr<float>(),group_tokens.data_ptr<int>(),k,g,meta.data_ptr<int>(),holes.data_ptr<bool>(),fixed.data_ptr<int64_t>(),fixed_mask.data_ptr<bool>(),ptr(token_class),ptr(group_min),rows,predicates,row_bytes,vocab,ptr(frozen_safe));
  }
  void launch_tiny_group(cudaStream_t stream){if(frozen_fast)launch_tiny_impl<true>(stream);else launch_tiny_impl<false>(stream);}
  template<bool Direct,int Width>void launch_subgroup(int position,cudaStream_t stream){
    if(skip_dead)dp_subgroup_frozen<Direct,Width><<<(c+(128/Width)-1)/(128/Width),128,0,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),Direct?input.data_ptr<float>():group_values.data_ptr<float>(),Direct?nullptr:group_tokens.data_ptr<int>(),holes.data_ptr<bool>(),costs.data_ptr<float>(),bs.data_ptr<int>(),bt.data_ptr<int>(),valid.data_ptr<int>(),c,Direct?vocab:g,position,mask,meta.data_ptr<int>(),fixed_mask.data_ptr<bool>());
    else dp_subgroup<Direct,Width><<<(c+(128/Width)-1)/(128/Width),128,0,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),Direct?input.data_ptr<float>():group_values.data_ptr<float>(),Direct?nullptr:group_tokens.data_ptr<int>(),holes.data_ptr<bool>(),costs.data_ptr<float>(),bs.data_ptr<int>(),bt.data_ptr<int>(),valid.data_ptr<int>(),c,Direct?vocab:g,position,mask,meta.data_ptr<int>());
  }
  template<bool Direct,int Width>void launch_edge(int position,cudaStream_t stream){
    dp_edge_tiles<Direct,Width><<<(job_capacity+(128/Width)-1)/(128/Width),128,0,stream>>>(sources,labels,offsets.data_ptr<int>(),permutation.data_ptr<int>(),Direct?input.data_ptr<float>():group_values.data_ptr<float>(),Direct?nullptr:group_tokens.data_ptr<int>(),holes.data_ptr<bool>(),costs.data_ptr<float>(),bs.data_ptr<int>(),bt.data_ptr<int>(),valid.data_ptr<int>(),c,Direct?vocab:g,position,mask,meta.data_ptr<int>(),job_meta.data_ptr<int>(),job_offsets.data_ptr<int>(),job_targets.data_ptr<int>(),job_begins.data_ptr<int>(),job_ends.data_ptr<int>(),job_heavy.data_ptr<int>(),job_values.data_ptr<float>(),job_ids.data_ptr<int>(),job_completion.data_ptr<int>());
  }
  Tensor replay(Tensor scores,Tensor unknown,Tensor ft,Tensor fm,Tensor pt,Tensor cm) {
    TORCH_CHECK(!closed&&busy,"workspace lease is not active");
    TORCH_CHECK(scores.device()==input.device()&&scores.scalar_type()==torch::kFloat32&&scores.sizes()==input.sizes(),"workspace scores require FP32 HxV");
    c10::cuda::CUDAGuard guard(input.device());auto stream=at::cuda::getCurrentCUDAStream(input.get_device()).stream();
    TORCH_CHECK(stream==last_stream,"workspace stream changed");
    cudaStreamCaptureStatus capture_status;C10_CUDA_CHECK(cudaStreamIsCapturing(stream,&capture_status));TORCH_CHECK(capture_status==cudaStreamCaptureStatusNone,"replay solver separately from model-forward capture");
    auto vector=[&](Tensor x,torch::ScalarType type){TORCH_CHECK(x.device()==input.device()&&x.dim()==1&&x.numel()==h&&x.scalar_type()==type,"workspace tape dtype/device/shape mismatch");};
    TORCH_CHECK(ft.defined()==fm.defined()&&pt.defined()==cm.defined(),"fixed and proposal tapes require paired masks");
    if(ft.defined()){TORCH_CHECK(ft.device()==input.device()&&ft.dim()==1&&ft.numel()==h&&c10::isIntegralType(ft.scalar_type(),false),"fixed tokens require integer H");vector(fm,torch::kBool);fixed.copy_(ft);fixed_mask.copy_(fm);}else C10_CUDA_CHECK(cudaMemsetAsync(fixed_mask.data_ptr(),0,h,stream));
    if(pt.defined()){vector(pt,torch::kInt64);vector(cm,torch::kBool);proposals.copy_(pt);candidates.copy_(cm);}else C10_CUDA_CHECK(cudaMemsetAsync(candidates.data_ptr(),0,h,stream));
    input.copy_(scores);
    if(unknown.defined()){TORCH_CHECK(unknown.device()==input.device()&&unknown.scalar_type()==torch::kBool&&unknown.is_contiguous()&&unknown.numel()==h,"holes require bool H");holes.copy_(unknown);}
    else C10_CUDA_CHECK(cudaMemsetAsync(holes.data_ptr(),0,h,stream));
    if(prepared_pipeline) {
      // Untrusted/public replay never uses the unchecked captured pipeline.
      // The original checked operations remain available as a rare fallback.
      prepared_pipeline=false;
      try { launch(stream); } catch(...) {prepared_pipeline=true;throw;}
      prepared_pipeline=true;
    } else C10_CUDA_CHECK(cudaGraphLaunch(executable,stream));
    C10_CUDA_CHECK(cudaEventRecord(done,stream));++runs;return out;
  }
  void release() {
    TORCH_CHECK(busy&&!closed,"workspace already released");c10::cuda::CUDAGuard guard(input.device());
    TORCH_CHECK(at::cuda::getCurrentCUDAStream(input.get_device()).stream()==last_stream,"release must use the workspace stream");
    C10_CUDA_CHECK(cudaEventRecord(done,last_stream));keep.clear();busy=false;
  }
  int64_t storage_bytes() {
    int64_t n=0;
    for(const auto& x:std::vector<Tensor>{input,holes,costs,bs,bt,out,valid,accumulated,end,final_score,offsets,permutation,csr_columns,csr_temp,classes_offsets,classes_perm,class_columns,class_temp,class_values,class_tokens,group_values,group_tokens,tile_offsets,tile_begin,tile_end,tile_values,tile_tokens,owned_sources,owned_targets,owned_labels,owned_terminal,owned_tokens,owned_classes,owned_rows,owned_predicates,meta,prepared,fixed,fixed_mask,proposals,candidates,source_pointer})if(x.defined())n+=x.nbytes();
    for(const auto& x:std::vector<Tensor>{word_masks,live_class_words,support_count,support_offset,support_id,support_bits,support_scan_temp})if(x.defined())n+=x.nbytes();
    for(const auto& x:std::vector<Tensor>{job_counts,job_offsets,job_targets,job_begins,job_ends,job_heavy,job_heavy_rows,job_meta,job_temp,job_values,job_ids,job_completion,terminal_values,terminal_ids,trace_jumps})if(x.defined())n+=x.nbytes();
    for(const auto& x:std::vector<Tensor>{token_class,frozen_safe,tile_min,class_min,group_min,sorted_source,sorted_label})if(x.defined())n+=x.nbytes();
    for(const auto& x:std::vector<Tensor>{short_group_ids,long_group_ids,group_bucket_counts})if(x.defined())n+=x.nbytes();
    for(const auto& x:std::vector<Tensor>{tiny_group_size,tiny_group_classes})if(x.defined())n+=x.nbytes();
    return n;
  }
  py::dict describe() {
    auto d=NativeSolver::info();d["cells"]=actual_c;d["applications"]=actual_a;d["groups"]=actual_g;d["classes"]=actual_k;
    d["start_cell"]=start;d["capacity_cells"]=c;d["capacity_applications"]=a;d["capacity_groups"]=g;d["capacity_classes"]=k;d["capacity_tokens"]=t;
    d["capacity_row_bytes"]=row_bytes;d["workspace_bytes"]=storage_bytes();d["requested_mode"]=requested_mode;
    d["captures"]=captures;d["binds"]=binds;d["runs"]=runs;d["status_syncs"]=status_syncs;d["epoch"]=epoch;
    d["owns_topology"]=true;d["retains_ticket"]=false;d["host_csr_downloads"]=0;
    d["graph_exec"]=reinterpret_cast<uintptr_t>(executable);d["input_address"]=reinterpret_cast<uintptr_t>(input.data_ptr());
    d["csr_address"]=reinterpret_cast<uintptr_t>(offsets.data_ptr());d["dp_address"]=reinterpret_cast<uintptr_t>(costs.data_ptr());
    d["backpointer_address"]=reinterpret_cast<uintptr_t>(bs.data_ptr());
    if(execution_mode=="fused_small"||execution_mode=="fused_dp"){d["dp_kernel_nodes"]=1;d["layer_barrier"]="__syncthreads";d["shared_dp_layers"]=2;d["fused_group_reduction"]=!direct&&execution_mode=="fused_small";d["fused_traceback"]=true;}
    if(execution_mode=="subpersistent") {d["dp_kernel_nodes"]=1;d["dp_threads_per_state"]=dp_width;d["dp_threads_per_cta"]=128;
      d["layer_barrier"]=persistent_blocks>1?"cooperative_groups::this_grid().sync()":"__syncthreads()";}
    d["prepared_pipeline"]=prepared_pipeline;d["prepared_fixed"]=prepared_fixed;
    d["group_support_threshold"]=group_support_threshold;
    d["tiny_group_limit"]=tiny_groups?4:0;
    d["score_group_width"]=group_width;d["frozen_fast_path"]=frozen_fast;d["merged_class_group"]=merged_scores;d["physical_payload"]=physical_payload;d["skip_dead_scores"]=skip_dead;
    d["parallel_class_tiles"]=parallel_class_tiles;
    d["group_support_format"]="nonzero-class-word CSR";
    if(execution_mode=="warp4_trace"||execution_mode=="warp16_trace"||execution_mode=="warp32"||execution_mode=="warp8"||execution_mode=="warp32_trace"||execution_mode=="warp8_trace"||execution_mode=="trace_only"||execution_mode=="warp32_multi"||edge_mode()){d["dp_kernel_nodes"]=h;d["layer_barrier"]="kernel_boundary";}
    d["parallel_terminal_argmax"]=trial||execution_mode=="trace_only"||execution_mode=="warp4_trace"||execution_mode=="warp16_trace"||execution_mode=="warp32_trace"||execution_mode=="warp8_trace"||multi_end()||edge_mode();
    d["multi_cta_terminal_argmax"]=multi_end();d["edge_balanced"]=edge_mode();d["edge_tile_size"]=edge_mode()?EdgeTile:0;
    size_t nodes=0;if(graph)C10_CUDA_CHECK(cudaGraphGetNodes(graph,nullptr,&nodes));d["captured_nodes"]=nodes;
    return d;
  }
  py::dict inspect_graph() {
    // Explicit offline diagnostic; never called by bind, replay or generation.
    c10::cuda::CUDAGuard guard(input.device());
    TORCH_CHECK(at::cuda::getCurrentCUDAStream(input.get_device()).stream()==last_stream,"inspection stream changed");
    C10_CUDA_CHECK(cudaStreamSynchronize(last_stream));
    auto d=describe();d["inspection_scope"]="offline CSR snapshot; synchronizes and downloads; excluded from timings";
    d["offsets"]=offsets.slice(0,0,actual_c+1).cpu();
    d["permutation"]=permutation.slice(0,0,actual_a).cpu();
    d["sources"]=owned_sources.slice(0,0,actual_a).cpu();
    d["targets"]=owned_targets.slice(0,0,actual_a).cpu();d["terminal"]=owned_terminal.slice(0,0,actual_c).cpu();
    if(!direct){d["token_ids"]=owned_tokens.slice(0,0,actual_t).cpu();d["token_classes"]=owned_classes.slice(0,0,actual_t).cpu();}
    d["labels"]=owned_labels.slice(0,0,actual_a).cpu();
    if(!direct){d["class_offsets"]=classes_offsets.slice(0,0,actual_k+1).cpu();d["support_offsets"]=support_offset.slice(0,0,actual_g+1).cpu();
      d["class_tile_offsets"]=tile_offsets.cpu();d["class_tile_begin"]=tile_begin.cpu();d["class_tile_end"]=tile_end.cpu();
      int n=support_offset[actual_g].item<int>();TORCH_CHECK(n>=0&&n<=support_id.numel(),"support diagnostic bounds");
      d["support_ids"]=support_id.view({-1}).slice(0,0,n).cpu();d["support_bits"]=support_bits.view({-1}).slice(0,0,n).cpu();
      if(group_support_threshold||tiny_groups)d["group_bucket_counts"]=group_bucket_counts.cpu();}
    return d;
  }
};

#include "measure.cuh"

class LeaseOwner {
 public:
  std::shared_ptr<Workspace> owner;uint64_t epoch;bool released=false;
  bool capture_pending=false;cudaStream_t preparation_stream=nullptr;
  explicit LeaseOwner(std::shared_ptr<Workspace> w):owner(w),epoch(w->epoch){}
  void check(){TORCH_CHECK(!released&&owner->busy&&!owner->closed&&owner->epoch==epoch,"stale or released workspace lease");}
  ~LeaseOwner(){if(!released&&owner->busy&&owner->epoch==epoch){try{owner->release();}catch(...){}}}
  Tensor run(Tensor scores,c10::optional<Tensor> holes,c10::optional<Tensor> fixed,c10::optional<Tensor> fixed_mask,c10::optional<Tensor> proposals,c10::optional<Tensor> candidates){check();return owner->replay(scores,holes.value_or(Tensor()),fixed.value_or(Tensor()),fixed_mask.value_or(Tensor()),proposals.value_or(Tensor()),candidates.value_or(Tensor()));}
  py::tuple checked_run(Tensor scores,c10::optional<Tensor> holes,c10::optional<Tensor> fixed,c10::optional<Tensor> fixed_mask,c10::optional<Tensor> proposals,c10::optional<Tensor> candidates){auto tokens=run(scores,holes,fixed,fixed_mask,proposals,candidates);C10_CUDA_CHECK(cudaEventSynchronize(owner->done));++owner->status_syncs;return py::make_tuple(tokens,*owner->host_status.data_ptr<int>());}
  void release(){check();owner->release();released=true;owner.reset();}
  py::dict info(){check();return owner->describe();}
  py::tuple pipeline_identity() {
    check();TORCH_CHECK(at::cuda::getCurrentCUDAStream(owner->input.get_device()).stream()==owner->last_stream,"pipeline replay stream changed");
    return py::make_tuple(reinterpret_cast<uintptr_t>(owner.get()),reinterpret_cast<uintptr_t>(owner->input.data_ptr()),
        reinterpret_cast<uintptr_t>(owner->meta.data_ptr()),owner->h,owner->vocab,owner->prepared_pipeline);
  }
  py::capsule retain_pipeline_owner() {
    check();return py::capsule(new std::shared_ptr<Workspace>(owner),[](void* ptr){delete static_cast<std::shared_ptr<Workspace>*>(ptr);});
  }
  void capture_prepare(Tensor logits,Tensor scores,Tensor invalid,const std::vector<int64_t>& reserved) {
    check();TORCH_CHECK(owner->prepared_pipeline&&!capture_pending,"prepared capture lost its single-use owner");
    c10::cuda::CUDAGuard guard(owner->input.device());auto stream=at::cuda::getCurrentCUDAStream(owner->input.get_device()).stream();
    cudaStreamCaptureStatus capture;C10_CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
    TORCH_CHECK(capture==cudaStreamCaptureStatusActive,"prepare_pair is capture-only; use checked run for ordinary inputs");
    for(const auto& t:{logits,scores,invalid})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.device()==owner->input.device(),"prepared pipeline device/contiguity changed");
    TORCH_CHECK(logits.scalar_type()==torch::kFloat32&&scores.scalar_type()==torch::kFloat32&&logits.sizes()==owner->input.sizes()&&scores.sizes()==logits.sizes(),"prepared FP32 HxV geometry changed");
    TORCH_CHECK(invalid.scalar_type()==torch::kInt32&&invalid.dim()==1&&invalid.numel()==owner->h,"prepared invalid rows changed");
    TORCH_CHECK(reserved==owner->prepared_reserved&&reserved.size()<=3,"prepared reserved IDs changed");
    auto overlap=[](const Tensor&a,const Tensor&b){auto p=reinterpret_cast<uintptr_t>(a.data_ptr()),q=reinterpret_cast<uintptr_t>(b.data_ptr());return p<q+b.nbytes()&&q<p+a.nbytes();};
    TORCH_CHECK(!overlap(logits,scores)&&!overlap(logits,owner->input)&&!overlap(scores,owner->input)&&!overlap(logits,invalid)&&!overlap(scores,invalid)&&!overlap(owner->input,invalid),"prepared pipeline alias");
    int ids[3]={-1,-1,-1};for(size_t i=0;i<reserved.size();++i)ids[i]=reserved[i];
    reset_prepared_invalid<<<1,256,0,stream>>>(invalid.data_ptr<int>(),owner->h);
    prepare_score_pair<<<dim3((owner->vocab+4095)/4096,owner->h),256,0,stream>>>(logits.data_ptr<float>(),scores.data_ptr<float>(),owner->input.data_ptr<float>(),invalid.data_ptr<int>(),owner->vocab,ids[0],ids[1],ids[2]);
    C10_CUDA_KERNEL_LAUNCH_CHECK();owner->prepared_fixed=false;capture_pending=true;preparation_stream=stream;
  }
  void stage_fixed(Tensor tokens,Tensor observed) {
    check();auto& w=*owner;c10::cuda::CUDAGuard guard(w.input.device());
    auto stream=at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();
    TORCH_CHECK(stream==w.last_stream,"fixed preparation stream changed");
    cudaStreamCaptureStatus capture;C10_CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
    TORCH_CHECK(capture==cudaStreamCaptureStatusNone,"stage fixed inputs outside model or solver capture");
    TORCH_CHECK(tokens.device()==w.input.device()&&observed.device()==w.input.device()&&tokens.is_contiguous()&&observed.is_contiguous()&&tokens.dim()==1&&observed.dim()==1&&tokens.numel()==w.h&&observed.numel()==w.h&&tokens.scalar_type()==torch::kInt64&&observed.scalar_type()==torch::kBool,"fixed preparation requires dense int64/bool H tapes");
    w.prepared_fixed=true;w.fixed.copy_(tokens);w.fixed_mask.copy_(observed);
    C10_CUDA_CHECK(cudaMemsetAsync(w.holes.data_ptr(),0,w.h,stream));
    C10_CUDA_CHECK(cudaMemsetAsync(w.candidates.data_ptr(),0,w.h,stream));
  }
  void stage_native(Tensor canvas,Tensor frozen,Tensor proposals,Tensor candidates,Tensor known,Tensor holes,Tensor packet,c10::optional<Tensor> source=c10::nullopt,c10::optional<Tensor> validation=c10::nullopt) {
    check();auto& w=*owner;c10::cuda::CUDAGuard guard(w.input.device());
    auto stream=at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();
    TORCH_CHECK(stream==w.last_stream,"native preparation stream changed");
    cudaStreamCaptureStatus capture;C10_CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
    TORCH_CHECK(capture==cudaStreamCaptureStatusNone,"stage native inputs outside capture");
    auto vector=[&](const Tensor& t,torch::ScalarType type,int n){TORCH_CHECK(t.device()==w.input.device()&&t.is_contiguous()&&t.dim()==1&&t.numel()==n&&t.scalar_type()==type,"native tape dtype/device/shape mismatch");};
    vector(canvas,torch::kInt64,w.h);vector(frozen,torch::kBool,w.h);vector(proposals,torch::kInt64,w.h);vector(candidates,torch::kBool,w.h);vector(known,torch::kInt64,w.h);vector(holes,torch::kBool,w.h);vector(packet,torch::kInt64,3);
    if(source)TORCH_CHECK(source->device()==w.input.device()&&source->scalar_type()==torch::kFloat32&&source->is_contiguous()&&source->sizes()==w.input.sizes(),"borrowed source geometry changed");
    if(validation)vector(*validation,torch::kInt32,w.h);
    w.prepared_fixed=true;
    stage_native_round<<<1,256,0,stream>>>(canvas.data_ptr<int64_t>(),frozen.data_ptr<bool>(),proposals.data_ptr<int64_t>(),candidates.data_ptr<bool>(),w.fixed.data_ptr<int64_t>(),w.fixed_mask.data_ptr<bool>(),w.holes.data_ptr<bool>(),w.candidates.data_ptr<bool>(),known.data_ptr<int64_t>(),holes.data_ptr<bool>(),packet.data_ptr<int64_t>(),w.h,w.vocab,source?source->data_ptr<float>():nullptr,w.source_pointer.data_ptr<int64_t>(),validation?validation->data_ptr<int>():nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  void capture_fixed_prepare(Tensor logits,Tensor scores,Tensor invalid,const std::vector<int64_t>& reserved,bool strict_native=false,bool borrowed_source=false) {
    // Reuse the exact checked geometry/alias/owner receipt. The second kernel
    // replaces its score preparation; do not enqueue the unconditioned pair.
    check();TORCH_CHECK(owner->prepared_pipeline&&!capture_pending,"fixed capture lost its owner");
    c10::cuda::CUDAGuard guard(owner->input.device());auto stream=at::cuda::getCurrentCUDAStream(owner->input.get_device()).stream();
    cudaStreamCaptureStatus capture;C10_CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
    TORCH_CHECK(capture==cudaStreamCaptureStatusActive,"fixed preparation is capture-only");
    for(const auto& t:{logits,scores,invalid})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.device()==owner->input.device(),"fixed prepared device/contiguity changed");
    TORCH_CHECK(logits.scalar_type()==torch::kFloat32&&scores.scalar_type()==torch::kFloat32&&logits.sizes()==owner->input.sizes()&&(scores.numel()==0||scores.sizes()==logits.sizes()),"fixed prepared FP32 HxV geometry changed");
    TORCH_CHECK(invalid.scalar_type()==torch::kInt32&&invalid.dim()==1&&invalid.numel()==owner->h,"fixed prepared invalid rows changed");
    TORCH_CHECK(reserved==owner->prepared_reserved&&reserved.size()<=3,"fixed prepared reserved IDs changed");
    auto overlap=[](const Tensor&a,const Tensor&b){auto p=reinterpret_cast<uintptr_t>(a.data_ptr()),q=reinterpret_cast<uintptr_t>(b.data_ptr());return p<q+b.nbytes()&&q<p+a.nbytes();};
    TORCH_CHECK(!overlap(logits,scores)&&!overlap(logits,owner->input)&&!overlap(scores,owner->input)&&!overlap(logits,invalid)&&!overlap(scores,invalid)&&!overlap(owner->input,invalid),"fixed prepared pipeline alias");
    int ids[3]={-1,-1,-1};for(size_t i=0;i<reserved.size();++i)ids[i]=reserved[i];
    reset_prepared_invalid<<<1,256,0,stream>>>(invalid.data_ptr<int>(),owner->h);
    prepare_fixed_score_pair<<<dim3((owner->vocab+4095)/4096,owner->h),256,0,stream>>>(logits.data_ptr<float>(),scores.numel()?scores.data_ptr<float>():nullptr,owner->input.data_ptr<float>(),invalid.data_ptr<int>(),owner->fixed.data_ptr<int64_t>(),owner->fixed_mask.data_ptr<bool>(),owner->vocab,ids[0],ids[1],ids[2],strict_native,borrowed_source?owner->source_pointer.data_ptr<int64_t>():nullptr,owner->frozen_fast?owner->frozen_safe.data_ptr<int>():nullptr,strict_native?owner->source_pointer.data_ptr<int64_t>()+1:nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();owner->prepared_strict_native=strict_native;owner->prepared_fixed=true;capture_pending=true;preparation_stream=stream;
  }
  void publish_map(Tensor invalid,Tensor status) {
    check();auto& w=*owner;
    TORCH_CHECK(at::cuda::getCurrentCUDAStream(w.input.get_device()).stream()==w.last_stream,"MAP publication stream changed");
    TORCH_CHECK(invalid.device()==w.input.device()&&invalid.scalar_type()==torch::kInt32&&invalid.is_contiguous()&&invalid.numel()==w.h&&status.device()==w.input.device()&&status.scalar_type()==torch::kInt32&&status.is_contiguous()&&status.numel()==1,"MAP publication geometry changed");
    publish_prepared_map<<<1,256,0,w.last_stream>>>(invalid.data_ptr<int>(),w.valid.data_ptr<int>(),status.data_ptr<int>(),w.h);
    C10_CUDA_KERNEL_LAUNCH_CHECK();C10_CUDA_CHECK(cudaEventRecord(w.done,w.last_stream));
  }
  Tensor capture_numeric() {
    check();auto stream=at::cuda::getCurrentCUDAStream(owner->input.get_device()).stream();cudaStreamCaptureStatus capture;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
    TORCH_CHECK(capture==cudaStreamCaptureStatusActive&&capture_pending&&stream==preparation_stream,"numeric capture lost its exact preparation receipt");
    owner->launch(stream);capture_pending=false;return owner->out;
  }
  py::dict inspect_graph(){check();return owner->inspect_graph();}
  py::dict inspect_state(){
    check();c10::cuda::CUDAGuard guard(owner->input.device());C10_CUDA_CHECK(cudaStreamSynchronize(owner->last_stream));
    py::dict d;d["costs"]=owner->costs.slice(1,0,owner->actual_c).cpu();
    d["back_source"]=owner->bs.slice(1,0,owner->actual_c).cpu();d["back_token"]=owner->bt.slice(1,0,owner->actual_c).cpu();return d;
  }
  py::dict benchmark(int repeats,bool include_status) {
    check();TORCH_CHECK(repeats>0&&repeats<=1000,"invalid timing repeat count");
    c10::cuda::CUDAGuard guard(owner->input.device());auto stream=at::cuda::getCurrentCUDAStream(owner->input.get_device()).stream();
    TORCH_CHECK(stream==owner->last_stream,"benchmark stream changed");
    // The caller must stage a valid run first. Conditioning is idempotent for
    // this unchanged input. These timings include the captured status DMA but
    // exclude external score/tape copies, topology binding and CPU fence cost.
    cudaGraph_t measurement_graph=nullptr;cudaGraphExec_t measurement_exec=nullptr;
    cudaGraphExec_t executable=owner->executable;
    if(!include_status){
      // Diagnostic device-only scope. The production executable always keeps
      // the checked status transfer. No tensor pointers or topology are changed.
      C10_CUDA_CHECK(cudaGraphClone(&measurement_graph,owner->graph));
      size_t n=0;C10_CUDA_CHECK(cudaGraphGetNodes(measurement_graph,nullptr,&n));
      std::vector<cudaGraphNode_t> nodes(n);C10_CUDA_CHECK(cudaGraphGetNodes(measurement_graph,nodes.data(),&n));int removed=0;
      for(auto node:nodes){cudaGraphNodeType type;C10_CUDA_CHECK(cudaGraphNodeGetType(node,&type));
        if(type==cudaGraphNodeTypeMemcpy){cudaMemcpy3DParms params;C10_CUDA_CHECK(cudaGraphMemcpyNodeGetParams(node,&params));
          TORCH_CHECK(params.kind==cudaMemcpyDeviceToHost,"unexpected graph memcpy in numeric measurement");
          C10_CUDA_CHECK(cudaGraphDestroyNode(node));++removed;
        }}
      TORCH_CHECK(removed==1,"numeric Graph must contain one checked status transfer");
      C10_CUDA_CHECK(cudaGraphInstantiate(&measurement_exec,measurement_graph,nullptr,nullptr,0));executable=measurement_exec;
    }
    std::vector<cudaEvent_t> starts(repeats),ends(repeats);
    for(int i=0;i<repeats;++i){C10_CUDA_CHECK(cudaEventCreate(&starts[i]));C10_CUDA_CHECK(cudaEventCreate(&ends[i]));}
    for(int i=0;i<3;++i)C10_CUDA_CHECK(cudaGraphLaunch(executable,stream));
    for(int i=0;i<repeats;++i){C10_CUDA_CHECK(cudaEventRecord(starts[i],stream));C10_CUDA_CHECK(cudaGraphLaunch(executable,stream));C10_CUDA_CHECK(cudaEventRecord(ends[i],stream));}
    C10_CUDA_CHECK(cudaEventRecord(owner->done,stream));C10_CUDA_CHECK(cudaEventSynchronize(owner->done));
    std::vector<float> times;for(int i=0;i<repeats;++i){float ms;C10_CUDA_CHECK(cudaEventElapsedTime(&ms,starts[i],ends[i]));times.push_back(ms*1000);cudaEventDestroy(starts[i]);cudaEventDestroy(ends[i]);}
    std::sort(times.begin(),times.end());owner->runs+=repeats+3;
    if(measurement_exec)C10_CUDA_CHECK(cudaGraphExecDestroy(measurement_exec));
    if(measurement_graph)C10_CUDA_CHECK(cudaGraphDestroy(measurement_graph));
    py::dict d;d["numeric_graph_gpu_us_median"]=times[times.size()/2];d["numeric_graph_gpu_us_min"]=times.front();d["repeats"]=repeats;d["includes_status_dma"]=include_status;
    d["scope"]=include_status?"numeric graph incl conditioning/validation/reductions/DP/trace and 4-byte status DMA; excludes external staging, bind/capture and host fence":"device-only cloned graph incl conditioning/validation/reductions/DP/trace; excludes status DMA, staging, bind/capture and host fence; diagnostic only";return d;
  }
};

#include "posterior.cuh"
#include "dingo.cuh"
#include "certificate_graph.cuh"
#include "delete_mask.cuh"
#include "cpu_certificate.cuh"

class Pool {
 public:
  struct Entry{std::string key;std::shared_ptr<Workspace> workspace;uint64_t stamp;};
  std::vector<Entry> entries;size_t max_entries;int64_t max_bytes;
  uint64_t hits=0,misses=0,evictions=0,ephemeral=0,clock=0;
  Pool(size_t count,int64_t bytes):max_entries(count),max_bytes(bytes){TORCH_CHECK(count>0&&bytes>0,"positive workspace cache limits required");}
  std::string policy(const std::string& mode,int64_t cells,int64_t edges){
    const auto separator=mode.find(':');
    const auto name=mode.substr(0,separator);
    const auto features=separator==std::string::npos?std::string{}:mode.substr(separator);
    if(name=="pipeline") {
      if(cells<=16&&edges<=256)return "trial:g8:frozen:fused_dp"+features;
      if(cells<=128&&edges<=8192)return "trial:g8:frozen:subpersistent"+features;
      return "trial:w32:g8:frozen"+features;
    }
    if(name!="optimized"&&name!="combined")return mode;
    // Retain the measured historical graph dispatch. Selection uses the
    // already admitted host descriptor; no device scalar read or new planner.
    std::string dp=cells>=65536?"edge8":
      edges>4096&&edges>128*cells?"edge32":
      cells>=1024?"warp32_trace":cells>=128?"trace_only":"auto";
    if(name=="optimized")return dp+features;
    // Layer the maintained score/frozen-row optimizations over those SAME
    // DP kernels, including edge-balanced any-order graphs. Keep 'optimized'
    // and fixed trial modes unchanged as independent comparison/fallbacks.
    // The earlier geometry-only mid-size CTA mapping did not improve paired
    // schema-order E2E. Retain the maintained w32 path there; only select the
    // historical routes with confirmed small-graph/heavy-row benefits.
    if(dp=="edge8"||dp=="edge32")return "trial:g8:frozen:tiny4:"+dp+features;
    if(cells<=16&&edges<=256)return "trial:g8:frozen:tiny4:fused_dp"+features;
    return "trial:w32:g8:frozen:tiny4"+features;
  }
  std::string key(Tensor anchor,int h,int vocab,int mask,Capacity cap,bool direct,const std::string& mode,int grid) {
    std::ostringstream o;o<<anchor.get_device()<<':'<<reinterpret_cast<uintptr_t>(at::cuda::getCurrentCUDAStream(anchor.get_device()).stream())<<':'<<h<<':'<<vocab<<':'<<mask<<':'<<cap.cells<<':'<<cap.edges<<':'<<cap.groups<<':'<<cap.classes<<':'<<cap.tokens<<':'<<cap.row_bytes<<':'<<direct<<':'<<mode<<':'<<grid;return o.str();
  }
  std::shared_ptr<Workspace> acquire(Tensor anchor,int h,int vocab,int mask,Capacity cap,bool direct,const std::string& mode,int grid,py::object before_allocate=py::none()) {
    auto code=key(anchor,h,vocab,mask,cap,direct,mode,grid);
    for(auto& e:entries)if(e.key==code&&!e.workspace->busy){++hits;e.stamp=++clock;return e.workspace;}
    // A cache hit reuses fully reserved storage. Driver free-memory queries
    // can block behind unrelated device work, so admit only actual misses.
    // The callback may reclaim idle pool entries; no entry iterator survives.
    if(!before_allocate.is_none())before_allocate();
    ++misses;auto w=std::make_shared<Workspace>();w->reserve(anchor,h,vocab,mask,cap,direct,mode,grid);
    int64_t bytes=w->storage_bytes();
    while(entries.size()>=max_entries||resident_bytes()+bytes>max_bytes) {
      auto chosen=entries.end();for(auto it=entries.begin();it!=entries.end();++it)
        if(!it->workspace->busy&&(chosen==entries.end()||it->stamp<chosen->stamp))chosen=it;
      if(chosen==entries.end())break;
      chosen->workspace->close();entries.erase(chosen);++evictions;
    }
    if(entries.size()<max_entries&&resident_bytes()+bytes<=max_bytes)entries.push_back({code,w,++clock});else ++ephemeral;
    return w;
  }
  int64_t resident_bytes(){int64_t bytes=0;for(auto& e:entries)bytes+=e.workspace->storage_bytes();return bytes;}
  py::list memory_resources(){
    py::list result;
    for(auto& e:entries)result.append(py::make_tuple(reinterpret_cast<uintptr_t>(e.workspace.get()),
        e.workspace->input.get_device(),e.workspace->storage_bytes()));
    return result;
  }
  int64_t trim_idle(int device,int64_t wanted,const std::vector<uintptr_t>& protected_owners){
    int64_t released=0;
    while(released<wanted){
      auto chosen=entries.end();
      for(auto it=entries.begin();it!=entries.end();++it){
        auto& w=it->workspace;auto id=reinterpret_cast<uintptr_t>(w.get());
        if(w->busy||w->input.get_device()!=device||
           std::find(protected_owners.begin(),protected_owners.end(),id)!=protected_owners.end())continue;
        if(chosen==entries.end()||it->stamp<chosen->stamp)chosen=it;
      }
      if(chosen==entries.end())break;
      released+=chosen->workspace->storage_bytes();
      c10::cuda::CUDAGuard guard(chosen->workspace->input.device());
      chosen->workspace->close();entries.erase(chosen);++evictions;
    }
    return released;
  }
  void clear(){for(auto& e:entries)TORCH_CHECK(!e.workspace->busy,"cannot clear a busy workspace cache");for(auto& e:entries)e.workspace->close();entries.clear();}
  py::dict info(){py::dict d;d["hits"]=hits;d["misses"]=misses;d["evictions"]=evictions;d["entries"]=entries.size();d["resident_bytes"]=resident_bytes();d["ephemeral_allocations"]=ephemeral;d["budget_scope"]="owned tensor payload; excludes allocator rounding and CUDA Graph driver state";d["max_entries"]=max_entries;d["max_bytes"]=max_bytes;int busy=0;for(auto& e:entries)busy+=e.workspace->busy;d["busy"]=busy;return d;}
  void stream_gate(Tensor anchor){TORCH_CHECK(anchor.is_cuda(),"CUDA anchor required");cudaStreamCaptureStatus s;C10_CUDA_CHECK(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(anchor.get_device()).stream(),&s));TORCH_CHECK(s==cudaStreamCaptureStatusNone,"prepare workspace outside model-forward capture");}
  std::shared_ptr<LeaseOwner> native(py::capsule capsule,Tensor anchor,int mask,const std::string& mode,int grid,const std::vector<int64_t>& reserved,py::object before_allocate) {
    TORCH_CHECK(anchor.is_cuda()&&anchor.dim()==2&&anchor.scalar_type()==torch::kFloat32&&anchor.size(0)>0&&anchor.size(0)<=256&&mask>=0&&mask<anchor.size(1),"native anchor/mask geometry invalid");
    c10::cuda::CUDAGuard guard(anchor.device());stream_gate(anchor);auto stream=at::cuda::getCurrentCUDAStream(anchor.get_device()).stream();
    auto* bridge=static_cast<FaDecodePlannerDmaBridgeV1*>(PyCapsule_GetPointer(capsule.ptr(),FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE));
    TORCH_CHECK(bridge&&bridge->abi_version==FA_DECODE_PLANNER_DMA_BRIDGE_ABI,"native planner ABI mismatch");
    FaDecodePlannerDeviceViewV1 v{};TORCH_CHECK(bridge->wait_on_stream(bridge->context,reinterpret_cast<uintptr_t>(stream),&v,bind_ranges)==5,"native planner admission failed");
    Lease lease{bridge,stream};
    TORCH_CHECK(v.horizon==anchor.size(0)&&v.cell_count&&v.group_count&&v.packed_class_count&&v.token_id_count&&v.start_cell<v.cell_count&&applications_within(v),"native planner geometry invalid");
    auto within=[&](uint64_t o,uint64_t bytes,int align){return o%align==0&&o<=v.input_bytes&&bytes<=v.input_bytes-o;};
    TORCH_CHECK(within(v.token_ids_offset,uint64_t(v.token_id_count)*4,4)&&within(v.token_class_ids_offset,uint64_t(v.token_id_count)*4,4)&&within(v.packed_rows_offset,v.packed_row_byte_count,1)&&within(v.terminal_offset,v.cell_count,1)&&(!v.predicate_count||within(v.group_predicate_ids_offset,uint64_t(v.group_count)*4,4)),"native planner descriptor bounds");
    int row=(int64_t(v.predicate_count?v.predicate_count:v.group_count)+7)/8;
    TORCH_CHECK(uint64_t(row)*v.packed_class_count==v.packed_row_byte_count,"packed row geometry invalid");
    Capacity cap{bucket(v.cell_count),bucket(v.application_count),bucket(v.group_count),bucket(v.packed_class_count),bucket(v.token_id_count),bucket(row)};
    // Tiny-group partitioning adds a second replay kernel and bind metadata.
    // Real-graph paired measurements show these costs can outweigh reduction
    // savings on small graphs. Use the already validated host descriptor,
    // before pool lookup, so padded capacity cannot defeat this fallback.
    // This also reuses the original g8 Graph/storage on a small-graph cache hit;
    // it adds no device read, per-round branch, capture, or synchronization.
    std::string selected_mode=policy(mode,v.cell_count,v.application_count);
    auto tiny_tag=selected_mode.find(":tiny4");
    const int tiny_min=mode.rfind("combined",0)==0&&v.horizon>=128?2048:4096;
    if(tiny_tag!=std::string::npos&&v.group_count<uint32_t(tiny_min))
      selected_mode.erase(tiny_tag,6);
    auto w=acquire(anchor,v.horizon,anchor.size(1),mask,cap,false,selected_mode,grid,before_allocate);auto base=reinterpret_cast<const uint8_t*>(v.device_address);
    w->begin(v.cell_count,v.application_count,v.group_count,v.packed_class_count,v.token_id_count,v.start_cell,stream,reserved);
    w->source_bridge_context=reinterpret_cast<uintptr_t>(bridge->context);w->source_device_address=v.device_address;
    try {
      w->copy(w->owned_sources.data_ptr(),base+v.application_sources_offset,uint64_t(v.application_count)*4,stream);
      w->copy(w->owned_targets.data_ptr(),base+v.application_targets_offset,uint64_t(v.application_count)*4,stream);
      w->copy(w->owned_labels.data_ptr(),base+v.application_groups_offset,uint64_t(v.application_count)*4,stream);
      w->copy(w->owned_terminal.data_ptr(),base+v.terminal_offset,v.cell_count,stream);
      w->copy(w->owned_tokens.data_ptr(),base+v.token_ids_offset,uint64_t(v.token_id_count)*4,stream);
      w->copy(w->owned_classes.data_ptr(),base+v.token_class_ids_offset,uint64_t(v.token_id_count)*4,stream);
      C10_CUDA_CHECK(cudaMemsetAsync(w->owned_rows.data_ptr(),0,w->owned_rows.nbytes(),stream));
      C10_CUDA_CHECK(cudaMemcpy2DAsync(w->owned_rows.data_ptr(),cap.row_bytes,base+v.packed_rows_offset,row,row,v.packed_class_count,cudaMemcpyDeviceToDevice,stream));
      C10_CUDA_CHECK(cudaMemsetAsync(w->owned_predicates.data_ptr(),0,w->owned_predicates.nbytes(),stream));
      if(v.predicate_count)w->copy(w->owned_predicates.data_ptr(),base+v.group_predicate_ids_offset,uint64_t(v.group_count)*4,stream);
      shortrow_detail::predicates<<<(v.group_count+255)/256,256,0,stream>>>(reinterpret_cast<uint32_t*>(w->owned_predicates.data_ptr<int>()),v.group_count,v.predicate_count?v.predicate_count:v.group_count,!v.predicate_count,w->prepared.data_ptr<int>());
      w->finish_bind(stream);lease.finish();return std::make_shared<LeaseOwner>(w);
    }catch(...){w->release();throw;}
  }
  std::shared_ptr<LeaseOwner> dfa(Tensor src,Tensor dst,Tensor token,Tensor terminal,int horizon,int vocab,int start,int mask,const std::string& mode,int grid,py::object before_allocate=py::none()) {
    TORCH_CHECK(src.is_cuda()&&src.scalar_type()==torch::kInt32&&dst.scalar_type()==torch::kInt32&&token.scalar_type()==torch::kInt32&&src.is_contiguous()&&dst.is_contiguous()&&token.is_contiguous()&&src.numel()==dst.numel()&&src.numel()==token.numel(),"DFA contiguous int32 edges required");
    TORCH_CHECK(terminal.is_cuda()&&terminal.scalar_type()==torch::kBool&&terminal.is_contiguous()&&src.device()==dst.device()&&src.device()==token.device()&&src.device()==terminal.device(),"DFA devices differ");
    TORCH_CHECK(horizon>0&&horizon<=256&&vocab>0&&mask>=0&&mask<vocab&&terminal.numel()>0&&start>=0&&start<terminal.numel(),"DFA geometry bounds");
    c10::cuda::CUDAGuard guard(src.device());auto stream=at::cuda::getCurrentCUDAStream(src.get_device()).stream();stream_gate(src);
    auto anchor=torch::empty({0},src.options().dtype(torch::kFloat32));
    Capacity cap{bucket(terminal.numel()),bucket(src.numel()),1,1,1,1};auto w=acquire(anchor,horizon,vocab,mask,cap,true,policy(mode,terminal.numel(),src.numel()),grid,before_allocate);
    w->begin(terminal.numel(),src.numel(),0,0,0,start,stream);
    try{w->keep={src,dst,token,terminal};for(const auto& x:w->keep)c10::cuda::CUDACachingAllocator::recordStream(x.storage().data_ptr(),at::cuda::getCurrentCUDAStream(src.get_device()));w->copy(w->owned_sources.data_ptr(),src.data_ptr(),src.nbytes(),stream);w->copy(w->owned_targets.data_ptr(),dst.data_ptr(),dst.nbytes(),stream);w->copy(w->owned_labels.data_ptr(),token.data_ptr(),token.nbytes(),stream);w->copy(w->owned_terminal.data_ptr(),terminal.data_ptr(),terminal.nbytes(),stream);w->finish_bind(stream);return std::make_shared<LeaseOwner>(w);}catch(...){w->release();throw;}
  }
};

#include "certificate_fixture.cuh"

py::dict inspect_native_geometry(py::capsule capsule,Tensor anchor){
  TORCH_CHECK(anchor.is_cuda()&&anchor.dim()==2,"CUDA HxV anchor required");
  c10::cuda::CUDAGuard guard(anchor.device());auto stream=at::cuda::getCurrentCUDAStream(anchor.get_device()).stream();
  auto* bridge=static_cast<FaDecodePlannerDmaBridgeV1*>(PyCapsule_GetPointer(capsule.ptr(),FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE));
  TORCH_CHECK(bridge&&bridge->abi_version==FA_DECODE_PLANNER_DMA_BRIDGE_ABI,"native planner ABI mismatch");
  FaDecodePlannerDeviceViewV1 v{};TORCH_CHECK(bridge->wait_on_stream(bridge->context,reinterpret_cast<uintptr_t>(stream),&v,bind_ranges)==5,"native geometry admission failed");
  Lease lease{bridge,stream};py::dict d;
  d["cells"]=v.cell_count;d["applications"]=v.application_count;d["groups"]=v.group_count;
  d["classes"]=v.packed_class_count;d["tokens"]=v.token_id_count;d["horizon"]=v.horizon;
  d["input_bytes"]=v.input_bytes;d["logical_bytes"]=v.logical_bytes;
  d["minimum_dp_backpointer_bytes"]=int64_t(v.cell_count)*(12*int64_t(v.horizon)+4);
  d["capacity_supported"]=v.cell_count<=(1u<<28)&&v.application_count<=(1u<<28)&&v.group_count<=(1u<<28);
  d["scope"]="descriptor only, before numeric workspace allocation; no topology download";
  lease.finish();return d;
}
} // namespace shortrow_detail

void bind_workspace(py::module_& m) {
  m.attr("POOL_ALLOCATION_ADMISSION")=true;
  m.attr("GROUP_WITNESS")=true;
  m.attr("CERTIFICATE_SPARSE_PREFIX")=true;
  m.def("prepare_native_scores",&shortrow_detail::prepare_native_scores);
  using shortrow_detail::LeaseOwner;using shortrow_detail::Pool;using shortrow_detail::CertificateGraph;
  py::class_<shortrow_detail::DingoContext,std::shared_ptr<shortrow_detail::DingoContext>>(m,"DingoContext")
    .def(py::init<std::shared_ptr<LeaseOwner>,int,bool>())
    .def("bind",&shortrow_detail::DingoContext::bind)
    .def("stage_current",&shortrow_detail::DingoContext::stage_current)
    .def("capture",&shortrow_detail::DingoContext::capture)
    .def("info",&shortrow_detail::DingoContext::info)
    .def_readonly("allowed",&shortrow_detail::DingoContext::allowed)
    .def_readonly("current",&shortrow_detail::DingoContext::current)
    .def_readonly("other",&shortrow_detail::DingoContext::other)
    .def_readonly("counters",&shortrow_detail::DingoContext::counters)
    .def_readonly("posterior",&shortrow_detail::DingoContext::posterior);
  py::class_<shortrow_detail::DeleteMaskContext,std::shared_ptr<shortrow_detail::DeleteMaskContext>>(m,"DeleteMaskContext")
    .def(py::init<std::shared_ptr<LeaseOwner>,int64_t,int64_t>(),py::arg("lease"),py::arg("editable")=1,py::arg("active")=2)
    .def("run",&shortrow_detail::DeleteMaskContext::run,py::arg("lease"),py::arg("current"),py::arg("kinds"),py::arg("requested")=py::none()).def("info",&shortrow_detail::DeleteMaskContext::info);
  py::class_<shortrow_detail::PosteriorContext,std::shared_ptr<shortrow_detail::PosteriorContext>>(m,"PosteriorContext")
    .def(py::init<std::shared_ptr<LeaseOwner>,bool>(),py::arg("lease"),py::arg("frozen_fast")=true)
    .def("bind",&shortrow_detail::PosteriorContext::bind)
    .def("launch",&shortrow_detail::PosteriorContext::launch,py::arg("lease"),py::arg("input"),py::arg("map_query")=false,py::arg("invalid")=py::none(),py::arg("borrowed_source")=false)
    .def("query",&shortrow_detail::PosteriorContext::query)
    .def("launch_paired",&shortrow_detail::PosteriorContext::launch_paired)
    .def("info",&shortrow_detail::PosteriorContext::info)
    .def_readonly("queries",&shortrow_detail::PosteriorContext::queries)
    .def_readonly("values",&shortrow_detail::PosteriorContext::values)
    .def_readonly("log_partition",&shortrow_detail::PosteriorContext::log_partition)
    .def_readonly("status",&shortrow_detail::PosteriorContext::status);
  py::class_<CertificateGraph,std::shared_ptr<CertificateGraph>>(m,"CertificateGraph")
    .def(py::init<std::shared_ptr<LeaseOwner>,uintptr_t,const std::string&,bool,bool,std::shared_ptr<shortrow_detail::PosteriorContext>>(),py::arg("lease"),py::arg("fallback_graph"),py::arg("mode")="auto",py::arg("witness")=false,py::arg("group_witness")=false,py::arg("posterior_csr")=nullptr)
    .def("use_posterior_confidence",&CertificateGraph::use_posterior_confidence)
    .def_readonly("model_normalizers_required",&CertificateGraph::model_normalizers_required)
    .def("replay",&CertificateGraph::replay,py::arg("lease"),py::arg("logits"),py::arg("tokens"),py::arg("holes"),py::arg("packet"),py::arg("checked")=py::none()).def("run",&CertificateGraph::run)
    .def("run_native",&CertificateGraph::run_native,py::arg("lease"),py::arg("logits"),py::arg("known"),py::arg("holes"),py::arg("packet"),py::arg("canvas"),py::arg("frozen"),py::arg("proposals"),py::arg("candidates"),py::arg("invalid"),py::arg("output"),py::arg("accepted"),py::arg("receipt"),py::arg("counters"),py::arg("confidence")=py::none(),py::arg("stage_status")=py::none(),py::arg("checked")=py::none(),py::arg("stage_inputs")=false)
    .def("prepare_native",&CertificateGraph::prepare_native,py::arg("lease"),py::arg("tokens"),py::arg("holes"),py::arg("invalid"),py::arg("output"),py::arg("accepted"),py::arg("receipt"),py::arg("counters"),py::arg("confidence")=py::none(),py::arg("stage_status")=py::none())
    .def("info",&CertificateGraph::info)
    .def_readonly("witness_counters",&CertificateGraph::witness_counters)
    .def_readonly("layer_counts",&CertificateGraph::layer_counts)
    .def_readonly("policy_counters",&CertificateGraph::policy_counters)
    .def_readonly("native_packet",&CertificateGraph::native_packet)
    .def_readonly("control",&CertificateGraph::control).def_readonly("verdict",&CertificateGraph::verdict);
  py::class_<shortrow_detail::CpuCertificate,std::shared_ptr<shortrow_detail::CpuCertificate>>(m,"CpuCertificate")
    .def(py::init<std::shared_ptr<LeaseOwner>,uintptr_t,bool,bool>(),py::arg("lease"),py::arg("fallback_graph")=0,py::arg("suffix")=false,py::arg("shortest_seed")=false)
    .def("replay",&shortrow_detail::CpuCertificate::replay).def("run",&shortrow_detail::CpuCertificate::run)
    .def("pure",&shortrow_detail::CpuCertificate::pure).def("info",&shortrow_detail::CpuCertificate::info).def("known_snapshot",&shortrow_detail::CpuCertificate::known_snapshot)
    .def("prepare_snapshot",&shortrow_detail::CpuCertificate::prepare_snapshot)
    .def("seed_gpu",&shortrow_detail::CpuCertificate::seed_gpu)
    .def_readonly("initial_witness",&shortrow_detail::CpuCertificate::initial_witness)
    .def("attach_map_graph",&shortrow_detail::CpuCertificate::attach_map_graph)
    .def_readonly("control",&shortrow_detail::CpuCertificate::control);
  m.def("cpu_certificate_counters",&shortrow_detail::cpu_certificate_counters);
  m.def("testing_grouped",&shortrow_detail::testing_grouped,
    py::arg("pool"),py::arg("source"),py::arg("destination"),py::arg("groups"),
    py::arg("terminal"),py::arg("tokens"),py::arg("classes"),py::arg("rows"),
    py::arg("predicates"),py::arg("horizon"),py::arg("vocab"),py::arg("start"),
    py::arg("mask"),py::arg("reserved"),py::arg("mode")="trial:w32:g8:frozen:prepared");
  m.def("benchmark_boundaries",&shortrow_detail::benchmark_boundaries,py::arg("anchor"),py::arg("layers"),py::arg("blocks"),py::arg("repeats")=50,py::arg("dependent")=false);
  m.def("inspect_native_geometry",&shortrow_detail::inspect_native_geometry,py::arg("capsule"),py::arg("anchor"));
  py::class_<LeaseOwner,std::shared_ptr<LeaseOwner>>(m,"WorkspaceLease")
    .def_readonly("epoch",&LeaseOwner::epoch)
    .def("pipeline_identity",&LeaseOwner::pipeline_identity)
    .def("retain_pipeline_owner",&LeaseOwner::retain_pipeline_owner)
    .def("capture_prepare",&LeaseOwner::capture_prepare)
    .def("capture_numeric",&LeaseOwner::capture_numeric)
    .def("stage_fixed",&LeaseOwner::stage_fixed)
    .def("stage_native",&LeaseOwner::stage_native,py::arg("canvas"),py::arg("frozen"),py::arg("proposals"),py::arg("candidates"),py::arg("known"),py::arg("holes"),py::arg("packet"),py::arg("source")=py::none(),py::arg("validation")=py::none())
    .def("publish_map",&LeaseOwner::publish_map)
    .def("capture_fixed_prepare",&LeaseOwner::capture_fixed_prepare,py::arg("logits"),py::arg("scores"),py::arg("invalid"),py::arg("reserved"),py::arg("strict_native")=false,py::arg("borrowed_source")=false)
    .def("run",&LeaseOwner::run,py::arg("scores"),py::arg("holes")=py::none(),py::arg("fixed_tokens")=py::none(),py::arg("fixed_mask")=py::none(),py::arg("proposed_tokens")=py::none(),py::arg("candidate_mask")=py::none())
    .def("checked_run",&LeaseOwner::checked_run,py::arg("scores"),py::arg("holes")=py::none(),py::arg("fixed_tokens")=py::none(),py::arg("fixed_mask")=py::none(),py::arg("proposed_tokens")=py::none(),py::arg("candidate_mask")=py::none())
    .def("benchmark_stage",[](LeaseOwner& l,const std::string& part,int repeats){l.check();return shortrow_detail::benchmark_stage(*l.owner,part,repeats);},py::arg("part"),py::arg("repeats")=50)
    .def("release",&LeaseOwner::release).def("close",&LeaseOwner::release).def("info",&LeaseOwner::info).def("inspect_graph",&LeaseOwner::inspect_graph).def("inspect_state",&LeaseOwner::inspect_state).def("benchmark",&LeaseOwner::benchmark,py::arg("repeats")=30,py::arg("include_status")=true)
    .def_property_readonly("status",[](LeaseOwner& l){l.check();return l.owner->valid;})
    .def_property_readonly("end_state",[](LeaseOwner& l){l.check();return l.owner->end;})
    .def_property_readonly("score",[](LeaseOwner& l){l.check();return l.owner->final_score;});
  py::class_<Pool,std::shared_ptr<Pool>>(m,"WorkspacePool")
    .def(py::init<size_t,int64_t>(),py::arg("max_entries")=8,py::arg("max_bytes")=int64_t(1)<<30)
    .def("acquire_native",&Pool::native,py::arg("capsule"),py::arg("anchor"),py::arg("mask"),py::arg("mode")="auto",py::arg("grid_cap")=0,py::arg("reserved_token_ids")=std::vector<int64_t>{},py::arg("before_allocate")=py::none())
    .def("acquire_dfa",&Pool::dfa,py::arg("source"),py::arg("destination"),py::arg("token"),py::arg("terminal"),py::arg("horizon"),py::arg("vocab_size"),py::arg("start"),py::arg("mask"),py::arg("mode")="auto",py::arg("grid_cap")=0,py::arg("before_allocate")=py::none())
    .def("info",&Pool::info).def("clear",&Pool::clear)
    .def("memory_resources",&Pool::memory_resources)
    .def("trim_idle",&Pool::trim_idle,py::arg("device"),py::arg("wanted_bytes"),py::arg("protected_owners")=std::vector<uintptr_t>{})
    .def("resolve_policy",&Pool::policy);
}
