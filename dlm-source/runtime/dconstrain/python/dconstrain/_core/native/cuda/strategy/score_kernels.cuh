#pragma once
// Candidate stage3/4/5 kernels. Promoted only after stage1 is frozen.
template<int Width>
__device__ __forceinline__ void group_best_width(const int* off,const int* ids,const uint32_t* bits,
    const float* values,const int* tokens,int classes,int group,int position,float& best,int& token){
  int lane=threadIdx.x%Width;
  for(int j=off[group];j<off[group+1];++j){
    unsigned word=bits[j];int base=32*ids[j];
    for(int bit=lane;bit<32;bit+=Width)if(word&(1u<<bit)){
      int64_t slot=int64_t(position)*classes+base+bit;better(values[slot],tokens[slot],best,token);
    }
  }
  subgroup_best<Width>(best,token);
}
__device__ __forceinline__ int fixed_class(int64_t token,const int* token_class,int vocab,const int* meta){
  if(token<0||token>=vocab||token==meta[6]||token==meta[7]||token==meta[8])return -1;
  return token_class[token];
}
__device__ __forceinline__ bool class_supports(int cl,int group,const uint8_t* rows,
    const uint32_t* predicates,int row_bytes){
  if(cl<0)return false;unsigned pred=predicates[group];return rows[int64_t(cl)*row_bytes+pred/8]&(1u<<(pred%8));
}
template<int Width,bool Frozen>
__global__ void group_subwarp(const int* off,const int* ids,const uint32_t* bits,
    const float* values,const int* tokens,float* maxima,int* output_tokens,
    int classes,int groups,const int* meta,const bool* holes,const int64_t* fixed,const bool* observed,
    const int* token_class,const int* min_tokens,const uint8_t* rows,const uint32_t* predicates,int row_bytes,int vocab,const int* ambiguous){
  int group=(blockIdx.x*blockDim.x+threadIdx.x)/Width,p=blockIdx.y,lane=threadIdx.x%Width;
  if(group>=meta[3])return;float best=-INFINITY;int token=INT_MAX;
  if constexpr(Frozen){if(observed[p]&&!holes[p]&&!ambiguous[0]){
    if(!lane){int cl=fixed_class(fixed[p],token_class,vocab,meta);bool accepts=class_supports(cl,group,rows,predicates,row_bytes);
      maxima[int64_t(p)*groups+group]=accepts?0.f:-INFINITY;
      output_tokens[int64_t(p)*groups+group]=accepts?int(fixed[p]):min_tokens[group];}
    return;
  }}
  group_best_width<Width>(off,ids,bits,values,tokens,classes,group,p,best,token);
  if(!lane){maxima[int64_t(p)*groups+group]=best;output_tokens[int64_t(p)*groups+group]=token;}
}

// Metadata below is bind-only. Minima retain even -inf tie token semantics.
__global__ void scatter_token_classes(const int* tokens,const int* classes,int* lookup,int count,int vocab,int bound,int* ambiguous){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<count&&tokens[i]>=0&&tokens[i]<vocab&&classes[i]>=0&&classes[i]<bound){int prior=atomicCAS(lookup+tokens[i],-1,classes[i]);if(prior!=-1&&prior!=classes[i])atomicExch(ambiguous,1);}
}
__global__ void tile_token_minimum(const uint32_t* tokens,const int* permutation,const int* begin,
    const int* end,int* minima,int tiles){
  int tile=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;if(tile>=tiles)return;int v=INT_MAX;
  for(int j=begin[tile]+lane;j<end[tile];j+=32)v=min(v,int(tokens[permutation[j]]));
  for(int d=16;d;d/=2)v=min(v,__shfl_down_sync(0xffffffff,v,d));
  if(!lane)minima[tile]=v;
}
__global__ void class_token_minimum(const int* off,const int* partial,int* minima,int classes){
  int cl=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;if(cl>=classes)return;int v=INT_MAX;
  for(int j=off[cl]+lane;j<off[cl+1];j+=32)v=min(v,partial[j]);
  for(int d=16;d;d/=2)v=min(v,__shfl_down_sync(0xffffffff,v,d));
  if(!lane)minima[cl]=v;
}
__global__ void group_token_minimum(const int* off,const int* ids,const uint32_t* bits,
    const int* class_min,int* group_min,int groups,const int* meta){
  int group=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;if(group>=meta[3])return;int v=INT_MAX;
  for(int j=off[group];j<off[group+1];++j)if(bits[j]&(1u<<lane))v=min(v,class_min[32*ids[j]+lane]);
  for(int d=16;d;d/=2)v=min(v,__shfl_down_sync(0xffffffff,v,d));
  if(!lane)group_min[group]=v;
}
__global__ void condition_frozen(float* scores,const bool* holes,const int64_t* fixed,
    const bool* observed,const int64_t* proposals,const bool* candidates,const int* meta,int* valid,int vocab,const int* ambiguous){
  int p=blockIdx.y;
  bool is_fixed=observed[p];
  if(is_fixed&&!ambiguous[0]){
    if(!blockIdx.x&&!threadIdx.x&&(fixed[p]<0||fixed[p]>=vocab))atomicExch(valid,-3);
    return;
  }
  for(int t=blockIdx.x*blockDim.x+threadIdx.x;t<vocab;t+=gridDim.x*blockDim.x){
    int64_t i=int64_t(p)*vocab+t;int64_t known=is_fixed?fixed[p]:(candidates[p]?proposals[p]:0);
    if(!t&&(is_fixed||candidates[p])&&(known<0||known>=vocab))atomicExch(valid,-3);
    bool reserved=t==meta[6]||t==meta[7]||t==meta[8];float value=is_fixed?(t==fixed[p]?0.f:-INFINITY):scores[i];
    if(reserved)value=-INFINITY;
    if(reserved||is_fixed)scores[i]=value;
    if(!holes[p]&&(isnan(value)||value==INFINITY))atomicExch(valid,-3);
  }
}
__global__ void class_tiles_frozen(const float* scores,const bool* holes,const bool* observed,
    const uint32_t* token_ids,const int* permutation,const int* begin,const int* end,
    float* maxima,int* output_tokens,int* valid,int vocab,int tiles,int mask,const int* ambiguous){
  int tile=(blockIdx.x*blockDim.x+threadIdx.x)/32,p=blockIdx.y,lane=threadIdx.x%32;
  if(tile>=tiles|| (observed[p]&&!holes[p]&&!ambiguous[0]))return;float best=-INFINITY;int token=INT_MAX;
  if(holes[p]){if(begin[tile]<end[tile]){best=0;token=mask;}}
  else for(int j=begin[tile]+lane;j<end[tile];j+=32){int t=token_ids[permutation[j]];
    if(t<0||t>=vocab){atomicExch(valid,-3);continue;}float value=scores[int64_t(p)*vocab+t];
    if(isnan(value)||value==INFINITY){atomicExch(valid,-3);continue;}better(value,t,best,token);
  }
  warp_best(best,token);if(!lane){maxima[int64_t(p)*tiles+tile]=best;output_tokens[int64_t(p)*tiles+tile]=token;}
}
__global__ void merge_frozen(const int* off,const float* partial,const int* partial_tokens,
    float* maxima,int* output_tokens,int classes,int tiles,const bool* holes,const bool* observed,
    const int64_t* fixed,const int* lookup,const int* min_tokens,int vocab,const int* meta,const int* ambiguous){
  int cl=(blockIdx.x*blockDim.x+threadIdx.x)/32,p=blockIdx.y,lane=threadIdx.x%32;
  if(cl>=classes)return;float best=-INFINITY;int token=INT_MAX;
  if(observed[p]&&!holes[p]&&!ambiguous[0]){
    if(!lane){int known=fixed_class(fixed[p],lookup,vocab,meta);bool live=off[cl]<off[cl+1],hit=live&&known==cl;
      maxima[int64_t(p)*classes+cl]=hit?0.f:-INFINITY;
      output_tokens[int64_t(p)*classes+cl]=hit?int(fixed[p]):min_tokens[cl];}
    return;
  }
  for(int j=off[cl]+lane;j<off[cl+1];j+=32)better(partial[int64_t(p)*tiles+j],partial_tokens[int64_t(p)*tiles+j],best,token);
  warp_best(best,token);if(!lane){maxima[int64_t(p)*classes+cl]=best;output_tokens[int64_t(p)*classes+cl]=token;}
}

// One CTA per position: merge every live class exactly once into shared memory,
// then reuse those values for all groups. Full logits are not recomputed per group.
template<int GroupWidth,bool Frozen>
__global__ void merged_group_shared(const int* tile_off,const float* partial,const int* partial_tokens,
    const int* support_off,const int* support_ids,const uint32_t* support_bits,
    float* output,int* output_tokens,int classes,int groups,int tiles,const int* meta,
    const bool* holes,const bool* observed,const int64_t* fixed,const int* lookup,
    const int* group_min,const uint8_t* rows,const uint32_t* predicates,int row_bytes,int vocab,const int* ambiguous){
  int p=blockIdx.x;
  if constexpr(Frozen){if(observed[p]&&!holes[p]&&!ambiguous[0]){
    int cl=fixed_class(fixed[p],lookup,vocab,meta);
    for(int g=threadIdx.x;g<meta[3];g+=blockDim.x){bool accepts=class_supports(cl,g,rows,predicates,row_bytes);
      output[int64_t(p)*groups+g]=accepts?0.f:-INFINITY;output_tokens[int64_t(p)*groups+g]=accepts?int(fixed[p]):group_min[g];}
    return;
  }}
  extern __shared__ unsigned char shared[];float* values=reinterpret_cast<float*>(shared);int* tokens=reinterpret_cast<int*>(values+classes);
  int lane=threadIdx.x%8,sub=threadIdx.x/8;
  for(int cl=sub;cl<meta[4];cl+=blockDim.x/8){float best=-INFINITY;int token=INT_MAX;
    for(int j=tile_off[cl]+lane;j<tile_off[cl+1];j+=8)better(partial[int64_t(p)*tiles+j],partial_tokens[int64_t(p)*tiles+j],best,token);
    subgroup_best<8>(best,token);if(!lane){values[cl]=best;tokens[cl]=token;}
  }
  __syncthreads();
  for(int g=threadIdx.x/GroupWidth;g<meta[3];g+=blockDim.x/GroupWidth){float best=-INFINITY;int token=INT_MAX;
    group_best_width<GroupWidth>(support_off,support_ids,support_bits,values,tokens,classes,g,0,best,token);
    if(threadIdx.x%GroupWidth==0){output[int64_t(p)*groups+g]=best;output_tokens[int64_t(p)*groups+g]=token;}
  }
}

__global__ void reorder_payload(const int* permutation,const int* source,const int* label,
    int* sorted_source,int* sorted_label,int edges){
  int j=blockIdx.x*blockDim.x+threadIdx.x;if(j<edges){int original=permutation[j];sorted_source[j]=source[original];sorted_label[j]=label[original];}
}
template<bool Direct,int Width>
__global__ void dp_sorted(const int* original_source,const int* original_label,const int* csr,
    const int* original_ordinal,const int* source,const int* label,const float* weights,const int* group_tokens,
    const bool* holes,float* costs,int* back_source,int* back_token,int* valid,int cells,int groups,
    int position,int mask,const int* meta){
  int target=(blockIdx.x*blockDim.x+threadIdx.x)/Width,lane=threadIdx.x%Width;if(target>=meta[1])return;
  float best=-INFINITY;int winner=INT_MAX;
  for(int j=csr[target]+lane;j<csr[target+1];j+=Width){int src=source[j],g=label[j],ordinal=original_ordinal[j];
    float w;
    if constexpr(Direct)w=holes[position]?(g==mask?0.f:-INFINITY):weights[int64_t(position)*groups+g];
    else w=weights[int64_t(position)*groups+g];
    float value=__fadd_rn(costs[int64_t(position)*cells+src],w);
    if(isnan(value)||value==INFINITY){atomicExch(valid,-3);continue;}better(value,ordinal,best,winner);
  }
  subgroup_best<Width>(best,winner);
  if(!lane){bool okay=isfinite(best)&&winner!=INT_MAX;int64_t slot=int64_t(position)*cells+target;
    costs[int64_t(position+1)*cells+target]=best;back_source[slot]=okay?original_source[winner]:-1;
    if constexpr(Direct)back_token[slot]=okay?original_label[winner]:-1;
    else back_token[slot]=okay?group_tokens[int64_t(position)*groups+original_label[winner]]:-1;
  }
}
