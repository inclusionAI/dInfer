#pragma once
// Fuse the already-required dtype conversion with a raw-score validity receipt.
// Negative infinity remains legal; NaN and positive infinity set the row flag.
template<class T> __global__ void cast_validate_scores(const T* input,float* output,int* invalid,int vocab){
  int p=blockIdx.y,begin=blockIdx.x*4096,end=min(vocab,begin+4096);bool bad=false;
  for(int t=begin+threadIdx.x;t<end;t+=blockDim.x){float value=float(input[int64_t(p)*vocab+t]);
    output[int64_t(p)*vocab+t]=value;bad|=isnan(value)||value==INFINITY;}
  if(__syncthreads_or(bad)&&!threadIdx.x)atomicExch(invalid+p,1);
}
inline void prepare_native_scores(Tensor input,Tensor output,Tensor invalid){
  TORCH_CHECK(input.is_cuda()&&input.dim()==2&&input.is_contiguous()&&input.is_floating_point(),"raw scores require contiguous CUDA HxV");
  TORCH_CHECK(output.device()==input.device()&&output.is_contiguous()&&output.scalar_type()==torch::kFloat32&&output.sizes()==input.sizes(),"score output geometry changed");
  TORCH_CHECK(invalid.device()==input.device()&&invalid.is_contiguous()&&invalid.scalar_type()==torch::kInt32&&invalid.numel()==input.size(0),"validity receipt geometry changed");
  c10::cuda::CUDAGuard guard(input.device());auto stream=at::cuda::getCurrentCUDAStream(input.get_device()).stream();
  C10_CUDA_CHECK(cudaMemsetAsync(invalid.data_ptr(),0,invalid.nbytes(),stream));
  AT_DISPATCH_FLOATING_TYPES_AND2(torch::kHalf,torch::kBFloat16,input.scalar_type(),"cast_validate_scores",[&]{
    cast_validate_scores<<<dim3((input.size(1)+4095)/4096,input.size(0)),256,0,stream>>>(input.data_ptr<scalar_t>(),output.data_ptr<float>(),invalid.data_ptr<int>(),int(input.size(1)));
  });C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// Capture-only preparation for the internal ordinary-MAP pipeline. Both
// public confidence scores and private DP input are written once from logits.
// Public checked replay and all other policies keep full validation.
__global__ void reset_prepared_invalid(int* invalid,int h) {
  for(int i=threadIdx.x;i<h;i+=blockDim.x)invalid[i]=0;
}
__global__ void prepare_score_pair(const float* logits,float* scores,float* numeric,
    int* invalid,int vocab,int r0,int r1,int r2) {
  int row=blockIdx.y,begin=blockIdx.x*4096,end=min(begin+4096,vocab);bool bad=false;
  for(int t=begin+threadIdx.x;t<end;t+=blockDim.x) {
    float x=logits[int64_t(row)*vocab+t];bool reserved=t==r0||t==r1||t==r2;
    bool fail=!reserved&&(isnan(x)||x==INFINITY);bad|=fail;
    float value=(reserved||fail)?-INFINITY:x;
    scores[int64_t(row)*vocab+t]=value;numeric[int64_t(row)*vocab+t]=value;
  }
  if(__syncthreads_or(bad)&&!threadIdx.x)atomicExch(invalid+row,1);
}
__global__ void clear_prepared_tapes(bool* holes,bool* fixed,bool* candidates,int h) {
  for(int i=threadIdx.x;i<h;i+=blockDim.x)holes[i]=fixed[i]=candidates[i]=false;
}

// Native frozen rows discard their model scores (even NaN/+Inf), exactly as
// conditioned_solve. Mutable rows retain the same reserved-ID exclusions.
__global__ void prepare_fixed_score_pair(const float* logits,float* public_scores,
    float* numeric,int* invalid,const int64_t* fixed,const bool* observed,
    int vocab,int r0,int r1,int r2,bool strict_native,
    const int64_t* source_pointer=nullptr,const int* ambiguous=nullptr,const int64_t* validity_pointer=nullptr) {
  if(source_pointer)logits=reinterpret_cast<const float*>(source_pointer[0]);
  const int* checked=validity_pointer?reinterpret_cast<const int*>(validity_pointer[0]):nullptr;
  int p=blockIdx.y,begin=blockIdx.x*4096,end=min(begin+4096,vocab);
  bool frozen=observed[p],bad=frozen&&(fixed[p]<0||fixed[p]>=vocab);
  bool compact_frozen=frozen&&!public_scores&&ambiguous&&!ambiguous[0];
  if(strict_native&&checked)bad|=checked[p]!=0;
  if(compact_frozen&&(!strict_native||checked)){
    if(bad&&!threadIdx.x)atomicExch(invalid+p,1);return;
  }
  for(int t=begin+threadIdx.x;t<end;t+=blockDim.x){
    bool reserved=t==r0||t==r1||t==r2;
    float x=frozen?(t==fixed[p]?0.f:-INFINITY):logits[int64_t(p)*vocab+t];
    bool fail=!reserved&&(isnan(x)||x==INFINITY);bad|=fail;
    if(strict_native&&!checked){float original=logits[int64_t(p)*vocab+t];bad|=isnan(original)||original==INFINITY;}
    float value=reserved||fail?-INFINITY:x;
    if(public_scores)public_scores[int64_t(p)*vocab+t]=value;
    if(!compact_frozen)numeric[int64_t(p)*vocab+t]=value;
  }
  if(__syncthreads_or(bad)&&!threadIdx.x)atomicExch(invalid+p,1);
}

// H <= 256: one CTA stages every native tape, validates all token IDs and
// forms the existing certificate packet without scalar readback or nonzero.
__global__ void stage_native_round(const int64_t* canvas,const bool* frozen,
    const int64_t* proposals,const bool* candidates,int64_t* fixed,bool* fixed_mask,
    bool* map_holes,bool* map_candidates,int64_t* known,bool* holes,
    int64_t* packet,int h,int vocab,const float* source=nullptr,int64_t* source_pointer=nullptr,const int* validation=nullptr) {
  int p=threadIdx.x;bool accepted=false,bad=false,hole=false;
  if(p<h){accepted=candidates[p]&&!frozen[p];
    bad=canvas[p]<0||canvas[p]>=vocab||proposals[p]<0||proposals[p]>=vocab;
    fixed[p]=canvas[p];fixed_mask[p]=frozen[p];map_holes[p]=map_candidates[p]=false;
    known[p]=frozen[p]?canvas[p]:proposals[p];holes[p]=hole=!(frozen[p]||accepted);}
  int count=__syncthreads_count(accepted),invalid=__syncthreads_or(bad),empty=__syncthreads_count(hole);
  if(!p){packet[0]=invalid;packet[1]=count;packet[2]=empty;
    if(source_pointer){source_pointer[0]=reinterpret_cast<int64_t>(source);source_pointer[1]=reinterpret_cast<int64_t>(validation);}}
}

__global__ void publish_prepared_map(const int* invalid,const int* source_status,int* status,int h) {
  bool bad=false;for(int i=threadIdx.x;i<h;i+=blockDim.x)bad|=invalid[i]!=0;
  bool any=__syncthreads_or(bad);
  if(!threadIdx.x){int s=source_status[0];status[0]=any||s<0?-3:s==1?1:-1;}
}
