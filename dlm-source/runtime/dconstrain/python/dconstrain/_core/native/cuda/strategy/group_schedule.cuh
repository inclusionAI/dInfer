#pragma once
// Bind-only partitioning. Group IDs may be scheduled in any order: every
// output has a single writer and argmax retains the original (score, token).
__global__ void partition_group_support(const int* offsets,int* short_ids,int* long_ids,
    int* counts,const int* meta,int threshold) {
  int g=blockIdx.x*blockDim.x+threadIdx.x;if(g>=meta[3])return;
  int length=offsets[g+1]-offsets[g];
  if(length<=threshold)short_ids[atomicAdd(counts,1)]=g;
  else long_ids[atomicAdd(counts+1,1)]=g;
}
template<bool Frozen>
__global__ void group_scheduled_short(const int* ids,const int* counts,
    const int* off,const int* support_ids,const uint32_t* bits,const float* values,const int* tokens,
    float* maxima,int* output_tokens,int classes,int groups,const int* meta,const bool* holes,
    const int64_t* fixed,const bool* observed,const int* token_class,const int* min_tokens,
    const uint8_t* rows,const uint32_t* predicates,int row_bytes,int vocab,const int* ambiguous) {
  int index=(blockIdx.x*blockDim.x+threadIdx.x)/8,p=blockIdx.y,lane=threadIdx.x%8;
  if(index>=counts[0])return;int g=ids[index];float best=-INFINITY;int token=INT_MAX;
  if constexpr(Frozen){if(observed[p]&&!holes[p]&&!ambiguous[0]){
    if(!lane){int cl=fixed_class(fixed[p],token_class,vocab,meta);bool accepts=class_supports(cl,g,rows,predicates,row_bytes);
      maxima[int64_t(p)*groups+g]=accepts?0.f:-INFINITY;
      output_tokens[int64_t(p)*groups+g]=accepts?int(fixed[p]):min_tokens[g];}
    return;
  }}
  group_best_width<8>(off,support_ids,bits,values,tokens,classes,g,p,best,token);
  if(!lane){maxima[int64_t(p)*groups+g]=best;output_tokens[int64_t(p)*groups+g]=token;}
}
template<bool Frozen>
__global__ void group_scheduled_long(const int* ids,const int* counts,
    const int* off,const int* support_ids,const uint32_t* bits,const float* values,const int* tokens,
    float* maxima,int* output_tokens,int classes,int groups,const int* meta,const bool* holes,
    const int64_t* fixed,const bool* observed,const int* token_class,const int* min_tokens,
    const uint8_t* rows,const uint32_t* predicates,int row_bytes,int vocab,const int* ambiguous) {
  int index=blockIdx.x,p=blockIdx.y;if(index>=counts[1])return;
  int g=ids[index],lane=threadIdx.x%32,warp=threadIdx.x/32;
  if constexpr(Frozen){if(observed[p]&&!holes[p]&&!ambiguous[0]){
    if(!threadIdx.x){int cl=fixed_class(fixed[p],token_class,vocab,meta);bool accepts=class_supports(cl,g,rows,predicates,row_bytes);
      maxima[int64_t(p)*groups+g]=accepts?0.f:-INFINITY;
      output_tokens[int64_t(p)*groups+g]=accepts?int(fixed[p]):min_tokens[g];}
    return;
  }}
  float best=-INFINITY;int token=INT_MAX;
  // Four warps split the support words of one long group. Every word's
  // contiguous class-score span is read by a complete warp.
  for(int j=off[g]+warp;j<off[g+1];j+=4)if(bits[j]&(1u<<lane)){
    int cl=32*support_ids[j]+lane;int64_t slot=int64_t(p)*classes+cl;
    better(values[slot],tokens[slot],best,token);
  }
  warp_best(best,token);
  __shared__ float partial[4];__shared__ int partial_token[4];
  if(!lane){partial[warp]=best;partial_token[warp]=token;}__syncthreads();
  if(!warp){best=lane<4?partial[lane]:-INFINITY;token=lane<4?partial_token[lane]:INT_MAX;
    warp_best(best,token);if(!lane){maxima[int64_t(p)*groups+g]=best;output_tokens[int64_t(p)*groups+g]=token;}}
}
