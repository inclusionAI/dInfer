#pragma once
// Boolean feasibility over the CURRENT MAP CSR. No score, BP, path, or HxG tape.
struct CertificateView {
  const int *meta,*offsets,*permutation,*source,*label,*lookup,*ambiguous,*prepared;
  const uint8_t *rows; const uint32_t *predicates; const bool *terminal;
  const int *class_offsets,*class_permutation,*token_ids;
  int *class_legal,*group_legal,*known,*tile_invalid,*verdict;
  int64_t *control; uint8_t *frontiers;
  int *witness_classes,*witness_valid,*round_eligible; int64_t *witness_counters,*policy_counters;
  int* witness_groups;const int *map_back_source,*map_end;
  const int *ordered_source,*ordered_label,*out_offsets,*out_target,*out_label;
  int* frontier_ids;
  const bool* observed; bool strict_native;
  const int64_t* native_packet;
  int cells,groups,classes,row_bytes,horizon,vocab,tiles,mask; bool direct,skip_ineligible;
  const int *jobs_meta,*job_offsets,*job_targets,*job_begins,*job_ends,*heavy_rows;
  uint8_t* tile_reachable;
  int* layer_counts;
  const int *out_perm,*target;int *prefix_resume;
};
__global__ void certificate_class_legal(CertificateView v) {
  int cl=blockIdx.x*blockDim.x+threadIdx.x;if(cl>=v.meta[4])return;
  bool live=false;
  for(int j=v.class_offsets[cl];j<v.class_offsets[cl+1]&&!live;++j){
    int t=v.token_ids[v.class_permutation[j]];
    live=t>=0&&t<v.vocab&&t!=v.meta[6]&&t!=v.meta[7]&&t!=v.meta[8];
  }
  v.class_legal[cl]=live;
}
__global__ void certificate_group_legal(CertificateView v,const int* offsets,const int* ids,const uint32_t* bits) {
  int g=blockIdx.x*blockDim.x+threadIdx.x;if(g>=v.meta[3])return;bool live=false;
  for(int j=offsets[g];j<offsets[g+1]&&!live;++j){unsigned word=bits[j];
    while(word&&!live){int bit=__ffs(word)-1;live=v.class_legal[32*ids[j]+bit];word&=word-1;}
  }
  v.group_legal[g]=live;
}
// This tiled pass preserves the ordinary MAP invalid-score checks. Token
// classification is done only once/position, alongside the first vocab tile.
__global__ void certificate_classify_validate(CertificateView v,const float* logits,
    const int64_t* tokens,const bool* holes,const int64_t* packet) {
  int p=blockIdx.y,tile=blockIdx.x;bool bad=false;
  if(!p&&!tile&&!threadIdx.x){bool eligible=packet[0]==0&&packet[1]>0;
    v.round_eligible[0]=eligible;
    atomicAdd(reinterpret_cast<unsigned long long*>(v.policy_counters),1ull);
    if(eligible)atomicAdd(reinterpret_cast<unsigned long long*>(v.policy_counters+1),1ull);
    if(packet[1]==0)atomicAdd(reinterpret_cast<unsigned long long*>(v.policy_counters+4),1ull);
    if(packet[0]!=0)atomicAdd(reinterpret_cast<unsigned long long*>(v.policy_counters+5),1ull);
  }
  // This round must fall back regardless of logits. MAP's existing score
  // preparation still validates NaN/+Inf; do not scan HxV twice on this path.
  if(v.skip_ineligible&&(packet[0]!=0||packet[1]<=0||packet[1]>v.horizon||packet[2]<0||packet[2]>v.horizon)){
    if(!threadIdx.x){v.tile_invalid[p*v.tiles+tile]=1;if(!tile)v.known[p]=-3;}
    return;
  }
  for(int t=tile*4096+threadIdx.x;t<min(v.vocab,(tile+1)*4096);t+=blockDim.x){
    if(v.observed&&!v.strict_native&&(v.observed[p]||t==v.meta[6]||t==v.meta[7]||t==v.meta[8]))continue;
    float x=logits[int64_t(p)*v.vocab+t];bad|=isnan(x)||x==INFINITY;
  }
  int invalid=__syncthreads_or(bad);
  if(!threadIdx.x){
    if(!tile){
      int64_t t=tokens[p];bool reserved=t==v.mask||t==v.meta[6]||t==v.meta[7]||t==v.meta[8];
      v.known[p]=holes[p]?-1:(t<0||t>=v.vocab||reserved?-3:(v.direct?int(t):v.lookup[t]));
      invalid|=v.known[p]==-3||(!holes[p]&&v.known[p]<0);
      invalid|=packet[0]!=0||packet[1]<=0||packet[1]>v.horizon||packet[2]<0||packet[2]>v.horizon;
      invalid|=v.prepared[0]!=1||(!v.direct&&v.ambiguous[0]!=0);
    }
    v.tile_invalid[p*v.tiles+tile]=invalid;
  }
}
__device__ __forceinline__ bool certificate_edge(CertificateView v,int known,int group) {
  if(v.direct)return group>=0&&group<v.vocab&&group!=v.mask&&group!=v.meta[6]&&group!=v.meta[7]&&group!=v.meta[8]&&(known==-1||known==group);
  if(known==-1)return v.group_legal[group];
  unsigned p=v.predicates[group];return v.rows[int64_t(known)*v.row_bytes+p/8]&(1u<<(p%8));
}
__global__ void certificate_classify_checked(CertificateView v,const int* checked,
    const int64_t* tokens,const bool* holes,const int64_t* packet){
  for(int i=threadIdx.x;i<v.horizon*v.tiles;i+=blockDim.x)v.tile_invalid[i]=0;
  __syncthreads();int p=threadIdx.x;
  if(!p){bool eligible=packet[0]==0&&packet[1]>0;v.round_eligible[0]=eligible;
    atomicAdd(reinterpret_cast<unsigned long long*>(v.policy_counters),1ull);
    if(eligible)atomicAdd(reinterpret_cast<unsigned long long*>(v.policy_counters+1),1ull);
    if(packet[1]==0)atomicAdd(reinterpret_cast<unsigned long long*>(v.policy_counters+4),1ull);
    if(packet[0]!=0)atomicAdd(reinterpret_cast<unsigned long long*>(v.policy_counters+5),1ull);
  }
  if(p<v.horizon){int64_t t=tokens[p];bool reserved=t==v.mask||t==v.meta[6]||t==v.meta[7]||t==v.meta[8];
    v.known[p]=holes[p]?-1:(t<0||t>=v.vocab||reserved?-3:(v.direct?int(t):v.lookup[t]));
    bool invalid=checked[p]!=0||v.known[p]==-3||(!holes[p]&&v.known[p]<0);
    invalid|=packet[0]!=0||packet[1]<=0||packet[1]>v.horizon||packet[2]<0||packet[2]>v.horizon;
    invalid|=v.prepared[0]!=1||(!v.direct&&v.ambiguous[0]!=0);v.tile_invalid[p*v.tiles]=invalid;
  }
}
__device__ __forceinline__ bool certificate_valid(CertificateView v) {
  bool bad=false;for(int i=threadIdx.x;i<v.horizon*v.tiles;i+=blockDim.x)bad|=v.tile_invalid[i]!=0;
  return !__syncthreads_or(bad);
}
__device__ __forceinline__ void certificate_finish(CertificateView v,cudaGraphConditionalHandle handle,bool pass) {
  v.verdict[0]=pass;v.control[0]=pass?0:1;v.control[1]=pass?1:0;
  if(v.round_eligible[0])atomicAdd(reinterpret_cast<unsigned long long*>(v.policy_counters+(pass?2:3)),1ull);
  if(handle)cudaGraphSetConditional(handle,pass?0:1);
}
// A cached complete legal path is sufficient, never necessary, evidence.
// Equality of unambiguous compiler classes preserves every edge membership.
// Misses continue EXACT Boolean DP; invalid inputs never reach this check.
__device__ __forceinline__ bool certificate_witness_hit(CertificateView v) {
  if(!v.witness_valid)return false;
  bool mismatch=!v.witness_valid[0];
  for(int p=threadIdx.x;p<v.horizon;p+=blockDim.x)if(v.known[p]!=-1){
    int group=v.witness_groups?v.witness_groups[p]:-1;
    mismatch|=group>=0?!certificate_edge(v,v.known[p],group):v.known[p]!=v.witness_classes[p];
  }
  bool hit=!__syncthreads_or(mismatch);
  if(!blockIdx.x&&!threadIdx.x){atomicAdd(reinterpret_cast<unsigned long long*>(v.witness_counters),1ull);
    if(hit)atomicAdd(reinterpret_cast<unsigned long long*>(v.witness_counters+1),1ull);}
  return hit;
}
__global__ void certificate_fused_small(CertificateView v,cudaGraphConditionalHandle handle) {
  extern __shared__ uint8_t memory[];uint8_t* previous=memory;uint8_t* next=memory+v.cells;
  if(v.native_packet&&v.native_packet[0]==0&&v.native_packet[1]==0){if(!blockIdx.x&&!threadIdx.x)certificate_finish(v,handle,true);return;}
  if(!certificate_valid(v)){if(!threadIdx.x)certificate_finish(v,handle,false);return;}
  if(certificate_witness_hit(v)){if(!threadIdx.x)certificate_finish(v,handle,true);return;}
  for(int s=threadIdx.x;s<v.meta[1];s+=blockDim.x)previous[s]=s==v.meta[0];
  __syncthreads();
  for(int p=0;p<v.horizon;++p){bool live=false;int known=v.known[p];
    for(int dst=threadIdx.x;dst<v.meta[1];dst+=blockDim.x){bool hit=false;
      for(int j=v.offsets[dst];j<v.offsets[dst+1]&&!hit;++j){int edge=v.permutation[j];
        hit=previous[v.source[edge]]&&certificate_edge(v,known,v.label[edge]);
      }
      next[dst]=hit;live|=hit;
    }
    if(!__syncthreads_or(live)){if(!threadIdx.x)certificate_finish(v,handle,false);return;}
    auto swap=previous;previous=next;next=swap;
  }
  bool hit=false;for(int s=threadIdx.x;s<v.meta[1];s+=blockDim.x)hit|=previous[s]&&v.terminal[s];
  int pass=__syncthreads_or(hit);if(!threadIdx.x)certificate_finish(v,handle,pass);
}
__global__ void certificate_fused_multi(CertificateView v,cudaGraphConditionalHandle handle) {
  auto grid=cooperative_groups::this_grid();int tid=blockIdx.x*blockDim.x+threadIdx.x,stride=gridDim.x*blockDim.x;
  if(v.native_packet&&v.native_packet[0]==0&&v.native_packet[1]==0){if(!blockIdx.x&&!threadIdx.x)certificate_finish(v,handle,true);return;}
  if(!certificate_valid(v)){if(!tid)certificate_finish(v,handle,false);return;}
  if(certificate_witness_hit(v)){if(!tid)certificate_finish(v,handle,true);return;}
  uint8_t* previous=v.frontiers;uint8_t* next=previous+v.cells;
  for(int s=tid;s<v.meta[1];s+=stride)previous[s]=s==v.meta[0];
  if(!tid)v.verdict[0]=0;grid.sync();
  for(int p=0;p<v.horizon;++p){int known=v.known[p];
    for(int dst=tid;dst<v.meta[1];dst+=stride){bool hit=false;
      for(int j=v.offsets[dst];j<v.offsets[dst+1]&&!hit;++j){int edge=v.permutation[j];hit=previous[v.source[edge]]&&certificate_edge(v,known,v.label[edge]);}
      next[dst]=hit;
    }
    grid.sync();auto swap=previous;previous=next;next=swap;
  }
  bool hit=false;for(int s=tid;s<v.meta[1];s+=stride)hit|=previous[s]&&v.terminal[s];
  if(hit)atomicExch(v.verdict,1);grid.sync();if(!tid)certificate_finish(v,handle,v.verdict[0]!=0);
}
// The current handoff's exact status/normalizer contract, guarded by the
// Boolean decision. The large fallback Graph is truly skipped on acceptance;
// this small protocol publisher remains and is measured, not called free.
__global__ void certificate_publish_fallback(const int64_t* control,const int64_t* selected,
    const int* source_status,const int* invalid,const float* normalizers,int64_t* output,int* status,int h,
    int* witness_valid=nullptr,int* witness_classes=nullptr,const int* known=nullptr,
    const int* lookup=nullptr,bool direct=false,int* witness_groups=nullptr) {
  if(control[0]==0){
    if(witness_valid){bool full=true;for(int p=threadIdx.x;p<h;p+=blockDim.x)full&=known[p]>=0;
      if(__syncthreads_and(full)){for(int p=threadIdx.x;p<h;p+=blockDim.x){witness_classes[p]=known[p];if(witness_groups)witness_groups[p]=-1;}
        __syncthreads();if(!threadIdx.x)witness_valid[0]=1;}}
    if(!threadIdx.x)status[0]=1;return;
  }
  __shared__ int code;
  if(!threadIdx.x){int raw=source_status[0];code=raw==1?1:raw<0?-3:-1;
    for(int p=0;p<h;++p)if(invalid[p]||(normalizers&&!(isfinite(normalizers[p])||normalizers[p]==-INFINITY)))code=-3;
    status[0]=code;
  }
  __syncthreads();for(int p=threadIdx.x;p<h;p+=blockDim.x){
    output[p]=code==1?selected[p]:-1;
    if(witness_valid&&code==1){witness_classes[p]=direct?int(selected[p]):lookup[selected[p]];if(witness_groups)witness_groups[p]=-1;}
  }
  if(witness_valid){__syncthreads();if(!threadIdx.x&&code==1)witness_valid[0]=1;}
}
// An intentionally unfused, otherwise identical Boolean baseline. This is
// only the certification execution-granularity ablation, not a new solver.
__global__ void certificate_initialize(CertificateView v) {
  int s=blockIdx.x*blockDim.x+threadIdx.x;if(s<v.meta[1])v.frontiers[s]=s==v.meta[0];
}
__global__ void certificate_layer(CertificateView v,int p) {
  int dst=blockIdx.x*blockDim.x+threadIdx.x;if(dst>=v.meta[1])return;
  uint8_t* previous=v.frontiers+(p%2)*v.cells;uint8_t* next=v.frontiers+((p+1)%2)*v.cells;int known=v.known[p];bool hit=false;
  if(known>=-1)for(int j=v.offsets[dst];j<v.offsets[dst+1]&&!hit;++j){int edge=v.permutation[j];hit=previous[v.source[edge]]&&certificate_edge(v,known,v.label[edge]);}
  next[dst]=hit;
}
__global__ void certificate_layered_finish(CertificateView v,cudaGraphConditionalHandle handle) {
  bool valid=certificate_valid(v);bool hit=false;uint8_t* final=v.frontiers+(v.horizon%2)*v.cells;
  if(valid)for(int s=threadIdx.x;s<v.meta[1];s+=blockDim.x)hit|=final[s]&&v.terminal[s];
  int pass=__syncthreads_or(hit);if(!threadIdx.x)certificate_finish(v,handle,pass);
}
// Shared per-position Boolean group support: reuse each membership decision
// across all incoming edges without a global HxG table or dense adjacency.
template<int Width,bool Sorted>
__global__ void certificate_fused_shared(CertificateView v,cudaGraphConditionalHandle handle) {
  extern __shared__ uint8_t memory[];uint8_t* previous=memory;uint8_t* next=memory+v.cells;uint8_t* supported=memory+2*v.cells;
  if(v.native_packet&&v.native_packet[0]==0&&v.native_packet[1]==0){if(!blockIdx.x&&!threadIdx.x)certificate_finish(v,handle,true);return;}
  if(!certificate_valid(v)){if(!threadIdx.x)certificate_finish(v,handle,false);return;}
  if(certificate_witness_hit(v)){if(!threadIdx.x)certificate_finish(v,handle,true);return;}
  for(int s=threadIdx.x;s<v.meta[1];s+=blockDim.x)previous[s]=s==v.meta[0];
  __syncthreads();
  for(int p=0;p<v.horizon;++p){int known=v.known[p];int count=v.direct?v.vocab:v.meta[3];
    for(int g=threadIdx.x;g<count;g+=blockDim.x)supported[g]=certificate_edge(v,known,g);
    __syncthreads();bool live=false;
    int lane=threadIdx.x%Width;unsigned lanes=((1u<<Width)-1)<<(threadIdx.x%32/Width*Width);
    for(int dst=threadIdx.x/Width;dst<v.meta[1];dst+=blockDim.x/Width){bool hit=false;
      for(int j=v.offsets[dst]+lane;j<v.offsets[dst+1]&&!hit;j+=Width){
        int src,g;if constexpr(Sorted){src=v.ordered_source[j];g=v.ordered_label[j];}
        else{int edge=v.permutation[j];src=v.source[edge];g=v.label[edge];}
        hit=previous[src]&&supported[g];
      }
      if constexpr(Width>1)hit=(__ballot_sync(lanes,hit)&lanes)!=0;
      if(!lane){next[dst]=hit;live|=hit;}
    }
    if(!__syncthreads_or(live)){if(!threadIdx.x)certificate_finish(v,handle,false);return;}
    auto swap=previous;previous=next;next=swap;
  }
  bool hit=false;for(int s=threadIdx.x;s<v.meta[1];s+=blockDim.x)hit|=previous[s]&&v.terminal[s];
  int pass=__syncthreads_or(hit);if(!threadIdx.x)certificate_finish(v,handle,pass);
}
// Sparse active-frontier expansion is still H-layer Boolean propagation,
// not DFS/search. Source CSR avoids scanning edges of unreachable states.
__global__ void certificate_fused_frontier(CertificateView v,cudaGraphConditionalHandle handle) {
  extern __shared__ uint32_t memory32[];int words=(v.cells+31)/32;
  uint32_t* previous=memory32;uint32_t* next=previous+words;uint8_t* supported=reinterpret_cast<uint8_t*>(next+words);
  if(v.native_packet&&v.native_packet[0]==0&&v.native_packet[1]==0){if(!blockIdx.x&&!threadIdx.x)certificate_finish(v,handle,true);return;}
  if(!certificate_valid(v)){if(!threadIdx.x)certificate_finish(v,handle,false);return;}
  if(certificate_witness_hit(v)){if(!threadIdx.x)certificate_finish(v,handle,true);return;}
  for(int w=threadIdx.x;w<words;w+=blockDim.x)previous[w]=0;
  __syncthreads();if(!threadIdx.x)previous[v.meta[0]/32]=1u<<(v.meta[0]%32);__syncthreads();
  for(int p=0;p<v.horizon;++p){int known=v.known[p];int count=v.direct?v.vocab:v.meta[3];
    for(int w=threadIdx.x;w<words;w+=blockDim.x)next[w]=0;
    for(int g=threadIdx.x;g<count;g+=blockDim.x)supported[g]=certificate_edge(v,known,g);
    __syncthreads();
    for(int src=threadIdx.x/8;src<v.meta[1];src+=blockDim.x/8)if(previous[src/32]&(1u<<(src%32))){
      for(int j=v.out_offsets[src]+threadIdx.x%8;j<v.out_offsets[src+1];j+=8)if(supported[v.out_label[j]]){
        int dst=v.out_target[j];atomicOr(next+dst/32,1u<<(dst%32));
      }
    }
    __syncthreads();bool live=false;for(int w=threadIdx.x;w<words;w+=blockDim.x)live|=next[w]!=0;
    if(!__syncthreads_or(live)){if(!threadIdx.x)certificate_finish(v,handle,false);return;}
    auto swap=previous;previous=next;next=swap;
  }
  bool hit=false;for(int s=threadIdx.x;s<v.meta[1];s+=blockDim.x)hit|=bool(previous[s/32]&(1u<<(s%32)))&&v.terminal[s];
  int pass=__syncthreads_or(hit);if(!threadIdx.x)certificate_finish(v,handle,pass);
}
// Compact active-state queues. Each layer visits only reachable outgoing
// edges; a shared bitset deduplicates targets without dense group support.
// Boolean OR is order independent; this path never chooses a MAP backpointer.
__device__ inline void certificate_queue_body(CertificateView v,cudaGraphConditionalHandle handle) {
  extern __shared__ uint32_t seen[];
  __shared__ int count,next_count;
  if(v.native_packet&&v.native_packet[0]==0&&v.native_packet[1]==0){if(!threadIdx.x)certificate_finish(v,handle,true);return;}
  if(!certificate_valid(v)){if(!threadIdx.x)certificate_finish(v,handle,false);return;}
  if(certificate_witness_hit(v)){if(!threadIdx.x)certificate_finish(v,handle,true);return;}
  if(!threadIdx.x){count=1;v.frontier_ids[0]=v.meta[0];}__syncthreads();
  int* previous=v.frontier_ids;int* next=previous+v.cells;
  for(int p=0;p<v.horizon;++p){
    for(int w=threadIdx.x;w<(v.cells+31)/32;w+=blockDim.x)seen[w]=0;
    if(!threadIdx.x)next_count=0;__syncthreads();
    int known=v.known[p];
    for(int i=threadIdx.x/8;i<count;i+=blockDim.x/8){
      int src=previous[i];
      for(int j=v.out_offsets[src]+threadIdx.x%8;j<v.out_offsets[src+1];j+=8){
        int g=v.out_label[j];
        if(certificate_edge(v,known,g)){
          int dst=v.out_target[j];unsigned bit=1u<<(dst%32);
          if(!(atomicOr(seen+dst/32,bit)&bit)){int slot=atomicAdd(&next_count,1);next[slot]=dst;}
        }
      }
    }
    __syncthreads();
    if(!next_count){if(!threadIdx.x)certificate_finish(v,handle,false);return;}
    if(!threadIdx.x)count=next_count;
    auto swap=previous;previous=next;next=swap;__syncthreads();
  }
  bool hit=false;for(int i=threadIdx.x;i<count;i+=blockDim.x)hit|=v.terminal[previous[i]];
  int pass=__syncthreads_or(hit);if(!threadIdx.x)certificate_finish(v,handle,pass);
}

__global__ void certificate_fused_queue(CertificateView v,cudaGraphConditionalHandle handle) {certificate_queue_body(v,handle);}

// Same warp-per-row mapping in layered and fused paths, isolating fusion from
// utilization. The original scalar-row variant remains an explicit ablation.
template<int Width>
__global__ void certificate_layer_warp(CertificateView v,int p) {
  static_assert(Width==8||Width==32,"supported Boolean row widths");
  int dst=(blockIdx.x*blockDim.x+threadIdx.x)/Width,lane=threadIdx.x%Width;if(dst>=v.meta[1])return;
  constexpr unsigned mask=0xffffffffu>>(32-Width);unsigned lanes=mask<<(threadIdx.x%32/Width*Width);
  uint8_t* previous=v.frontiers+(p%2)*v.cells;uint8_t* next=v.frontiers+((p+1)%2)*v.cells;int known=v.known[p];bool hit=false;
  if(known>=-1)for(int j=v.offsets[dst]+lane;j<v.offsets[dst+1]&&!hit;j+=Width){int edge=v.permutation[j];hit=previous[v.source[edge]]&&certificate_edge(v,known,v.label[edge]);}
  bool any=(__ballot_sync(lanes,hit)&lanes)!=0;if(!lane)next[dst]=any;
}
template<int Width>
__global__ void certificate_fused_multi_warp(CertificateView v,cudaGraphConditionalHandle handle) {
  // Full known tapes avoid the cooperative H-layer scan; other cases retain
  // the existing multi-SM path. All CTAs take the same branch before grid sync.
  if(v.frontier_ids&&v.native_packet&&v.native_packet[2]==0){
    if(!blockIdx.x)certificate_queue_body(v,handle);return;
  }
  static_assert(Width==8||Width==32,"supported Boolean row widths");
  auto grid=cooperative_groups::this_grid();int tid=blockIdx.x*blockDim.x+threadIdx.x,stride=gridDim.x*blockDim.x;
  constexpr unsigned mask=0xffffffffu>>(32-Width);unsigned lanes=mask<<(threadIdx.x%32/Width*Width);
  if(v.native_packet&&v.native_packet[0]==0&&v.native_packet[1]==0){if(!blockIdx.x&&!threadIdx.x)certificate_finish(v,handle,true);return;}
  if(!certificate_valid(v)){if(!tid)certificate_finish(v,handle,false);return;}
  if(certificate_witness_hit(v)){if(!tid)certificate_finish(v,handle,true);return;}
  uint8_t* previous=v.frontiers;uint8_t* next=previous+v.cells;
  for(int s=tid;s<v.meta[1];s+=stride)previous[s]=s==v.meta[0];if(!tid)v.verdict[0]=0;grid.sync();
  for(int p=0;p<v.horizon;++p){int known=v.known[p];
    for(int dst=tid/Width;dst<v.meta[1];dst+=stride/Width){bool hit=false;
      for(int j=v.offsets[dst]+threadIdx.x%Width;j<v.offsets[dst+1]&&!hit;j+=Width){int edge=v.permutation[j];hit=previous[v.source[edge]]&&certificate_edge(v,known,v.label[edge]);}
      bool any=(__ballot_sync(lanes,hit)&lanes)!=0;if(threadIdx.x%Width==0)next[dst]=any;
    }
    grid.sync();auto swap=previous;previous=next;next=swap;
  }
  bool hit=false;for(int s=tid;s<v.meta[1];s+=stride)hit|=previous[s]&&v.terminal[s];if(hit)atomicExch(v.verdict,1);grid.sync();if(!tid)certificate_finish(v,handle,v.verdict[0]!=0);
}

// Same exact H-layer reachability, sharing MAP's bounded incoming-edge jobs.
// Short rows publish directly; only heavy rows need a second, Boolean merge.
constexpr int CertificateFrontierCapacity=1024;
constexpr int CertificateFrontierHash=4096;
constexpr int CertificateFrontierSharedBytes=(2*CertificateFrontierCapacity+CertificateFrontierHash)*sizeof(int);
// A bounded, exact breadth-first frontier. Overflow resumes the existing dense
// propagation from the LAST complete frontier, never from a truncated set.
template<bool ProfileLayers> __device__ void certificate_sparse_prefix(CertificateView v,cudaGraphConditionalHandle handle){
  extern __shared__ int certificate_prefix_memory[];
  int* previous=certificate_prefix_memory;int* next=previous+CertificateFrontierCapacity;int* seen=next+CertificateFrontierCapacity;
  __shared__ int count,next_count,overflow;
  if(!threadIdx.x){count=1;previous[0]=v.meta[0];if constexpr(ProfileLayers)v.layer_counts[0]=1;}__syncthreads();
  for(int p=0;p<v.horizon;++p){
    for(int i=threadIdx.x;i<CertificateFrontierHash;i+=blockDim.x)seen[i]=-1;
    if(!threadIdx.x){next_count=0;overflow=0;}__syncthreads();int known=v.known[p];
    for(int i=threadIdx.x/8;i<count;i+=blockDim.x/8){int src=previous[i];
      for(int j=v.out_offsets[src]+threadIdx.x%8;j<v.out_offsets[src+1]&&!atomicAdd(&overflow,0);j+=8){
        int e=v.out_perm[j];if(!certificate_edge(v,known,v.label[e]))continue;int dst=v.target[e];
        unsigned slot=(unsigned(dst)*0x9e3779b9u)&(CertificateFrontierHash-1);
        while(!atomicAdd(&overflow,0)){
          int old=atomicCAS(seen+slot,-1,dst);if(old==dst)break;
          if(old==-1){int index=atomicAdd(&next_count,1);if(index<CertificateFrontierCapacity)next[index]=dst;else atomicExch(&overflow,1);break;}
          slot=(slot+1)&(CertificateFrontierHash-1);
        }
      }
    }
    __syncthreads();
    if(overflow){
      for(int i=threadIdx.x;i<count;i+=blockDim.x)v.frontier_ids[i]=previous[i];
      if(!threadIdx.x){v.prefix_resume[0]=p;v.prefix_resume[1]=count;}return;
    }
    if constexpr(ProfileLayers)if(!threadIdx.x)v.layer_counts[p+1]=next_count;
    if(!next_count){if(!threadIdx.x){v.prefix_resume[0]=-1;certificate_finish(v,handle,false);}return;}
    if(!threadIdx.x)count=next_count;auto swap=previous;previous=next;next=swap;__syncthreads();
  }
  bool hit=false;for(int i=threadIdx.x;i<count;i+=blockDim.x)hit|=v.terminal[previous[i]];
  int pass=__syncthreads_or(hit);if(!threadIdx.x){v.prefix_resume[0]=-1;certificate_finish(v,handle,pass);}
}
template<bool StopEmpty=false,bool ProfileLayers=false,bool SparsePrefix=false>
__global__ void certificate_fused_segmented(CertificateView v,cudaGraphConditionalHandle handle) {
  auto grid=cooperative_groups::this_grid();int tid=blockIdx.x*blockDim.x+threadIdx.x,stride=gridDim.x*blockDim.x;
  constexpr int Width=8;int lane=threadIdx.x%Width;unsigned lanes=0xffu<<((threadIdx.x%32)/Width*Width);
  if constexpr(StopEmpty||ProfileLayers)for(int p=tid;p<=v.horizon;p+=stride)v.layer_counts[p]=0;
  if(v.native_packet&&v.native_packet[0]==0&&v.native_packet[1]==0){if(!tid)certificate_finish(v,handle,true);return;}
  if(!certificate_valid(v)){if(!tid)certificate_finish(v,handle,false);return;}
  if(certificate_witness_hit(v)){if(!tid)certificate_finish(v,handle,true);return;}
  int begin=0;
  if constexpr(SparsePrefix){
    grid.sync();if(!blockIdx.x)certificate_sparse_prefix<ProfileLayers>(v,handle);grid.sync();
    if(v.prefix_resume[0]<0)return;begin=v.prefix_resume[0];
  }
  uint8_t* previous=v.frontiers;uint8_t* next=previous+v.cells;
  for(int s=tid;s<v.meta[1];s+=stride)previous[s]=SparsePrefix?0:s==v.meta[0];
  if constexpr(SparsePrefix){grid.sync();for(int i=tid;i<v.prefix_resume[1];i+=stride)previous[v.frontier_ids[i]]=1;}
  if(!tid){v.verdict[0]=0;if constexpr(StopEmpty||ProfileLayers)v.layer_counts[0]=1;}grid.sync();
  for(int p=begin;p<v.horizon;++p){int known=v.known[p];
    int live=0;
    for(int job=tid/Width;job<v.jobs_meta[1];job+=stride/Width){bool hit=false;int dst=v.job_targets[job];
      for(int j=v.job_begins[job]+lane;j<v.job_ends[job]&&!hit;j+=Width){int edge=v.permutation[j];hit=previous[v.source[edge]]&&certificate_edge(v,known,v.label[edge]);}
      bool any=(__ballot_sync(lanes,hit)&lanes)!=0;
      if(!lane){if(v.job_offsets[dst+1]-v.job_offsets[dst]==1){next[dst]=any;live+=any;}else v.tile_reachable[job]=any;}
    }
    grid.sync();
    for(int slot=tid/Width;slot<v.jobs_meta[0];slot+=stride/Width){int dst=v.heavy_rows[slot];bool hit=false;
      for(int j=v.job_offsets[dst]+lane;j<v.job_offsets[dst+1]&&!hit;j+=Width)hit=v.tile_reachable[j]!=0;
      bool any=(__ballot_sync(lanes,hit)&lanes)!=0;if(!lane){next[dst]=any;live+=any;}
    }
    // The existing end-of-layer grid barrier publishes both reachability and
    // liveness. No host receipt or additional grid barrier is needed.
    if constexpr(ProfileLayers){using Reduce=cub::BlockReduce<int,256>;__shared__ typename Reduce::TempStorage temp;
      int count=Reduce(temp).Sum(live);if(!threadIdx.x&&count)atomicAdd(v.layer_counts+p+1,count);
    }else if constexpr(StopEmpty){int any=__syncthreads_or(live!=0);if(!threadIdx.x&&any)atomicExch(v.layer_counts+p+1,1);}
    grid.sync();auto swap=previous;previous=next;next=swap;
    if constexpr(StopEmpty)if(v.layer_counts[p+1]==0){if(!tid)certificate_finish(v,handle,false);return;}
  }
  bool hit=false;for(int s=tid;s<v.meta[1];s+=stride)hit|=previous[s]&&v.terminal[s];if(hit)atomicExch(v.verdict,1);grid.sync();if(!tid)certificate_finish(v,handle,v.verdict[0]!=0);
}

// Plain MAP uses the same conditional body/workspace. Only a genuinely empty
// native step skips solving; it must neither validate unused scores nor fail
// because the unused graph has no finite witness.
__global__ void native_map_probe(CertificateView v,cudaGraphConditionalHandle handle,const int64_t* packet) {
  if(!threadIdx.x)certificate_finish(v,handle,packet[1]==0&&packet[0]==0);
}
__global__ void publish_native_round(CertificateView v,const int64_t* packet,
    const int64_t* canvas,const bool* frozen,const int64_t* proposals,const bool* candidates,
    const int64_t* selected,const int* map_status,const int* invalid,
    int64_t* output,bool* accepted,int64_t* receipt,int64_t* counters,
    const float* confidence=nullptr,const int* stage_status=nullptr,int64_t* failure=nullptr,
    bool candidates_are_holes=false) {
  __shared__ int code;bool pass=v.control[0]==0;int p=threadIdx.x;
  __shared__ float ranks[256];
  __shared__ int path_states[256];
  if(!p){code=1;
    if(packet[0]!=0)code=-4;
    else if(packet[1]>0&&!pass){code=map_status[0]==1?1:map_status[0]<0?-3:-1;
      for(int i=0;i<v.horizon;++i)if(invalid[i])code=-3;
      if(stage_status&&code==1)code=stage_status[0];}
    receipt[0]=code;receipt[1]=packet[1]>0&&!pass;receipt[2]=packet[1];receipt[3]=packet[1]>0&&pass;
    ++counters[0];counters[1]+=packet[1]>0;counters[2]+=packet[1]>0&&pass;
    counters[3]+=packet[1]>0&&!pass;counters[4]+=packet[1];counters[5]+=packet[1]==0;
    if(failure&&code!=1&&!*failure)*failure=code;}
  if(confidence&&p<v.horizon)ranks[p]=!frozen[p]&&packet[1]>0&&!pass?confidence[p]:-INFINITY;
  __syncthreads();
  if(p<v.horizon){bool take=(candidates_are_holes?!candidates[p]:candidates[p])&&!frozen[p];accepted[p]=take;
    if(confidence&&!pass){int rank=0;for(int i=0;i<v.horizon;++i)rank+=ranks[i]>ranks[p]||(ranks[i]==ranks[p]&&i<p);
      take=!frozen[p]&&rank<packet[1];}
    // A deferred error must never enqueue an invalid embedding index in the
    // next model forward. The first failure is raised at the block boundary.
    accepted[p]=take&&code==1;
    output[p]=code==1?(frozen[p]?canvas[p]:take&&!pass?selected[p]:proposals[p]):v.mask;}
  if(v.witness_valid&&code==1&&packet[1]>0){
    // Reuse the accepting MAP's authoritative backpointers on fallback only.
    // Store an edge group, so any token supporting that SAME path can certify
    // later batches; global class equality was unnecessarily restrictive.
    if(v.witness_groups&&!pass){
      if(!p){int state=v.map_end[0];for(int i=v.horizon-1;i>=0;--i){path_states[i]=state;state=v.map_back_source[int64_t(i)*v.cells+state];}}
      __syncthreads();
    }
    bool full=true;for(int i=p;i<v.horizon;i+=blockDim.x)full&=v.known[i]>=0;
    bool complete=__syncthreads_and(full);
    if(!pass||complete){for(int i=p;i<v.horizon;i+=blockDim.x){
      int cl=pass?v.known[i]:(v.direct?int(selected[i]):v.lookup[selected[i]]);v.witness_classes[i]=cl;
      if(v.witness_groups){int group=-1;
        if(!pass&&cl>=0){int dst=path_states[i],src=i?path_states[i-1]:v.meta[0];
          for(int j=v.offsets[dst];j<v.offsets[dst+1];++j){int edge=v.permutation[j],g=v.label[edge];
            if(v.source[edge]==src&&certificate_edge(v,cl,g)){group=g;break;}}}
        v.witness_groups[i]=group;
      }
    }
      __syncthreads();if(!p)v.witness_valid[0]=1;}
  }
}
