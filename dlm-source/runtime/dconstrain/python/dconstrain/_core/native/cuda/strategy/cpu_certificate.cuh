#pragma once
// Native CPU Boolean DP. GPU classification/whole-logit validation is reused;
// only H class IDs + one invalid flag cross the device boundary each round.
struct CpuCertificateCounters {
  int64_t runs=0,passed=0,rebinds=0,readback_ns=0,build_ns=0,core_ns=0,publish_ns=0,host_ns=0;
  int64_t topology_bytes=0,round_d2h_bytes=0,edges=0,layers=0,elided_layers=0;
};
static CpuCertificateCounters cpu_cert_totals;
static int64_t cpu_cert_clock(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
__global__ void cpu_certificate_pack(CertificateView v,int* packed){
  bool valid=certificate_valid(v);
  for(int p=threadIdx.x;p<v.horizon;p+=blockDim.x)packed[p]=v.known[p];
  if(!threadIdx.x)packed[v.horizon]=!valid;
}
class CpuCertificate {
 public:
  std::shared_ptr<Workspace> owner;std::shared_ptr<CertificateGraph> validation;
  Tensor control,host_control,packed,host_input,host_topology,initial_witness,initial_witness_groups;bool initial_witness_valid=false;
  cudaEvent_t ready=nullptr,published=nullptr;cudaGraph_t fallback=nullptr;cudaGraphExec_t exec=nullptr;
  py::object snapshot_owner;int64_t early_prepare_ns=0;
  uint64_t bound_epoch=0;bool requested_suffix=false,use_suffix=false,published_once=false,shortest_seed=false;
  size_t os=0,od=0,ol=0,ot=0,orr=0,op=0,og=0;
  int n=0,a=0,g=0,k=0,start=0,h=0;uint32_t generation=0;
  std::vector<int> offsets,target,label,cursor,front,next,distance;std::vector<uint32_t> stamps;
  std::vector<uint8_t> suffix;int last_peak=0,last_edges=0,last_layers=0,last_elided=0;int64_t last_core_ns=0;
  explicit CpuCertificate(std::shared_ptr<LeaseOwner> lease,uintptr_t map_graph,bool suffix_mode,bool prefer_shortest=false):owner(lease->owner),requested_suffix(suffix_mode),shortest_seed(prefer_shortest){
    lease->check();auto& w=*owner;c10::cuda::CUDAGuard guard(w.input.device());h=w.h;
    validation=std::make_shared<CertificateGraph>(lease,0,"cpu");control=validation->control;
    auto cp=w.input.options().device(torch::kCPU).dtype(torch::kInt32).pinned_memory(true);
    host_input=torch::empty({h+1},cp);packed=torch::empty({h+1},w.input.options().dtype(torch::kInt32));
    host_control=torch::empty({2},cp.dtype(torch::kInt64));initial_witness=torch::empty({h},cp);initial_witness_groups=torch::empty({h},cp);
    size_t p=0;auto reserve=[&](size_t bytes){p=(p+7)&~size_t(7);size_t old=p;p+=bytes;return old;};
    os=reserve(size_t(w.a)*4);od=reserve(size_t(w.a)*4);ol=reserve(size_t(w.a)*4);ot=reserve(w.c);
    orr=reserve(w.direct?0:size_t(w.k)*w.row_bytes);op=reserve(w.direct?0:size_t(w.g)*4);og=reserve(w.direct?0:size_t(w.g)*4);
    host_topology=torch::empty({int64_t(p)},cp.dtype(torch::kUInt8));
    offsets.resize(w.c+1);cursor.resize(w.c+1);target.resize(w.a);label.resize(w.a);
    front.resize(w.c);next.resize(w.c);stamps.resize(w.c);
    try{
      C10_CUDA_CHECK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
      C10_CUDA_CHECK(cudaEventCreateWithFlags(&published,cudaEventDisableTiming));
      if(map_graph){C10_CUDA_CHECK(cudaGraphClone(&fallback,reinterpret_cast<cudaGraph_t>(map_graph)));C10_CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec,fallback,0));}
    }catch(...){cleanup();throw;}
  }
  void cleanup(){
    try{c10::cuda::CUDAGuard guard(owner->input.device());if(published_once)cudaEventSynchronize(published);
      if(exec)cudaGraphExecDestroy(exec);if(fallback)cudaGraphDestroy(fallback);if(ready)cudaEventDestroy(ready);if(published)cudaEventDestroy(published);
    }catch(...){}exec=nullptr;fallback=nullptr;ready=published=nullptr;
  }
  ~CpuCertificate(){cleanup();}
  uint8_t* raw(){return host_topology.data_ptr<uint8_t>();}
  const uint8_t* terminals(){return raw()+ot;}
  bool allowed(int group,int known){
    auto& w=*owner;
    if(w.direct){
      if(group<0||group>=w.vocab||group==w.mask||(known!=-1&&known!=group))return false;
      for(auto reserved:w.prepared_reserved)if(group==reserved)return false;
      return true;
    }
    if(known==-1)return reinterpret_cast<int*>(raw()+og)[group]!=0;
    unsigned pred=reinterpret_cast<uint32_t*>(raw()+op)[group];
    return raw()[orr+size_t(known)*w.row_bytes+pred/8]&(1u<<(pred%8));
  }
  void download(cudaStream_t stream){
    auto& w=*owner;n=w.actual_c;a=w.actual_a;g=w.actual_g;k=w.actual_k;start=w.start;
    auto copy=[&](size_t at,const void* source,size_t bytes){if(bytes){C10_CUDA_CHECK(cudaMemcpyAsync(raw()+at,source,bytes,cudaMemcpyDeviceToHost,stream));cpu_cert_totals.topology_bytes+=bytes;}};
    copy(os,w.owned_sources.data_ptr(),size_t(a)*4);copy(od,w.owned_targets.data_ptr(),size_t(a)*4);copy(ol,w.owned_labels.data_ptr(),size_t(a)*4);copy(ot,w.owned_terminal.data_ptr(),n);
    if(!w.direct){copy(orr,w.rows,size_t(k)*w.row_bytes);copy(op,w.predicates,size_t(g)*4);copy(og,validation->legal_groups.data_ptr(),size_t(g)*4);}
  }
  void build(){
    TORCH_CHECK(n>0&&start>=0&&start<n,"CPU certificate start/geometry invalid");
    std::fill(offsets.begin(),offsets.begin()+n+1,0);
    auto s=reinterpret_cast<int*>(raw()+os),d=reinterpret_cast<int*>(raw()+od),l=reinterpret_cast<int*>(raw()+ol);
    for(int e=0;e<a;++e){TORCH_CHECK(s[e]>=0&&s[e]<n&&d[e]>=0&&d[e]<n&&l[e]>=0&&l[e]<(owner->direct?owner->vocab:g),"CPU certificate invalid edge");++offsets[s[e]+1];}
    for(int x=0;x<n;++x)offsets[x+1]+=offsets[x];std::copy(offsets.begin(),offsets.begin()+n+1,cursor.begin());
    for(int e=0;e<a;++e){int j=cursor[s[e]]++;target[j]=d[e];label[j]=l[e];}
    if(!owner->direct)for(int x=0;x<g;++x)TORCH_CHECK(reinterpret_cast<uint32_t*>(raw()+op)[x]<unsigned(owner->row_bytes*8),"CPU group predicate out of range");
    use_suffix=requested_suffix&&size_t(h+1)*n<=(size_t(64)<<20);
    if(use_suffix){suffix.resize(size_t(h+1)*n);for(int s0=0;s0<n;++s0)suffix[s0]=terminals()[s0];
      for(int r=1;r<=h;++r)for(int s0=0;s0<n;++s0){bool hit=false;for(int j=offsets[s0];j<offsets[s0+1]&&!hit;++j)hit=allowed(label[j],-1)&&suffix[size_t(r-1)*n+target[j]];suffix[size_t(r)*n+s0]=hit;}}
  }
  void attach_map_graph(std::shared_ptr<LeaseOwner> lease,uintptr_t map_graph){
    lease->check();TORCH_CHECK(lease->owner==owner&&bound_epoch==lease->epoch,"CPU prepared graph changed owner/epoch");
    TORCH_CHECK(!exec&&!fallback&&map_graph,"CPU fallback graph must attach exactly once");
    TORCH_CHECK(at::cuda::getCurrentCUDAStream(owner->input.get_device()).stream()==owner->last_stream,"CPU prepared fallback stream changed");
    C10_CUDA_CHECK(cudaGraphClone(&fallback,reinterpret_cast<cudaGraph_t>(map_graph)));
    C10_CUDA_CHECK(cudaGraphInstantiateWithFlags(&exec,fallback,0));
  }
  void prepare_snapshot(std::shared_ptr<LeaseOwner> lease,py::capsule capsule){
    auto t0=cpu_cert_clock();lease->check();auto& w=*owner;
    TORCH_CHECK(lease->owner==owner&&at::cuda::getCurrentCUDAStream(w.input.get_device()).stream()==w.last_stream,"CPU snapshot owner/stream changed");
    auto* snap=static_cast<FaDecodeHostSnapshot*>(PyCapsule_GetPointer(capsule.ptr(),FA_DECODE_HOST_SNAPSHOT_CAPSULE));
    TORCH_CHECK(snap&&snap->abi==1&&w.source_bridge_context&&snap->bridge_context==w.source_bridge_context&&snap->view.device_address==w.source_device_address,"CPU snapshot belongs to another native publication");
    const auto& v=snap->view;
    TORCH_CHECK(v.horizon==w.h&&v.cell_count==w.actual_c&&v.application_count==w.actual_a&&v.group_count==w.actual_g&&v.packed_class_count==w.actual_k&&v.token_id_count==w.actual_t&&v.start_cell==w.start&&v.input_bytes==snap->input.size(),"CPU snapshot exact geometry changed");
    auto at=[&](uint64_t offset,size_t bytes)->const uint8_t*{TORCH_CHECK(offset<=snap->input.size()&&bytes<=snap->input.size()-offset,"CPU snapshot column bounds");return snap->input.data()+offset;};
    n=w.actual_c;a=w.actual_a;g=w.actual_g;k=w.actual_k;start=w.start;
    std::memset(raw(),0,host_topology.nbytes());
    auto s=reinterpret_cast<uint32_t*>(raw()+os),d=reinterpret_cast<uint32_t*>(raw()+od),l=reinterpret_cast<uint32_t*>(raw()+ol);
    if(v.application_range_count){
      const auto* ranges=reinterpret_cast<const FaDecodeApplicationRangeV1*>(at(v.application_ranges_offset,size_t(v.application_range_count)*sizeof(FaDecodeApplicationRangeV1)));
      size_t filled=0;
      for(unsigned j=0;j<v.application_range_count;++j){auto r=ranges[j];TORCH_CHECK(r.first==filled&&r.count<=size_t(a)-filled&&uint64_t(r.source)+r.count<=unsigned(n)&&uint64_t(r.target)+r.count<=unsigned(n)&&r.group<unsigned(g),"CPU snapshot application range invalid");
        for(unsigned t=0;t<r.count;++t){s[r.first+t]=r.source+t;d[r.first+t]=r.target+t;l[r.first+t]=r.group;}filled+=r.count;}
      TORCH_CHECK(filled==unsigned(a),"CPU snapshot application ranges incomplete");
    }else{std::memcpy(s,at(v.application_sources_offset,size_t(a)*4),size_t(a)*4);std::memcpy(d,at(v.application_targets_offset,size_t(a)*4),size_t(a)*4);std::memcpy(l,at(v.application_groups_offset,size_t(a)*4),size_t(a)*4);}
    std::memcpy(raw()+ot,at(v.terminal_offset,n),n);
    int row=(uint64_t(v.predicate_count?v.predicate_count:v.group_count)+7)/8;
    TORCH_CHECK(row<=w.row_bytes&&uint64_t(row)*k==v.packed_row_byte_count,"CPU snapshot packed rows invalid");
    auto packed=at(v.packed_rows_offset,v.packed_row_byte_count);
    for(int cl=0;cl<k;++cl)std::memcpy(raw()+orr+size_t(cl)*w.row_bytes,packed+size_t(cl)*row,row);
    auto pred=reinterpret_cast<uint32_t*>(raw()+op);
    if(v.predicate_count)std::memcpy(pred,at(v.group_predicate_ids_offset,size_t(g)*4),size_t(g)*4);else for(int gr=0;gr<g;++gr)pred[gr]=gr;
    std::vector<uint8_t> legal(k,0);
    auto tokens=reinterpret_cast<const uint32_t*>(at(v.token_ids_offset,size_t(v.token_id_count)*4));
    auto classes=reinterpret_cast<const uint32_t*>(at(v.token_class_ids_offset,size_t(v.token_id_count)*4));
    for(unsigned i=0;i<v.token_id_count;++i){TORCH_CHECK(tokens[i]<unsigned(w.vocab)&&classes[i]<unsigned(k),"CPU snapshot token/class invalid");bool live=true;for(auto excluded:w.prepared_reserved)live&=tokens[i]!=excluded;legal[classes[i]]|=live;}
    auto groups=reinterpret_cast<int*>(raw()+og);
    std::vector<uint8_t> supported(row,0);
    for(int cl=0;cl<k;++cl)if(legal[cl])for(int b=0;b<row;++b)supported[b]|=packed[size_t(cl)*row+b];
    for(int gr=0;gr<g;++gr){TORCH_CHECK(pred[gr]<unsigned(row*8),"CPU snapshot predicate invalid");
      groups[gr]=(supported[pred[gr]/8]&(1u<<(pred[gr]%8)))!=0;}
    build();bound_epoch=lease->epoch;snapshot_owner=capsule;
    if(shortest_seed&&use_suffix){distance.assign(n,h+1);
      for(int state=0;state<n;++state)for(int r=0;r<=h;++r)if(suffix[size_t(r)*n+state]){distance[state]=r;break;}}
    initial_witness_valid=use_suffix&&suffix[size_t(h)*n+start];
    if(initial_witness_valid){int state=start;
      for(int p=0;p<h;++p){bool found=false;
        int selected=-1,best=h+2;
        for(int j=offsets[state];j<offsets[state+1];++j){int gr=label[j];if(!groups[gr]||!suffix[size_t(h-p-1)*n+target[j]])continue;
          int rank=shortest_seed?distance[target[j]]:0;
          if(rank<best){best=rank;selected=j;}if(!best)break;}
        if(selected>=0){int gr=label[selected];
          int chosen=-1;for(int cl=0;cl<k;++cl)if(legal[cl]&&(raw()[orr+size_t(cl)*w.row_bytes+pred[gr]/8]&(1u<<(pred[gr]%8)))){chosen=cl;break;}
          TORCH_CHECK(chosen>=0,"CPU initial witness class missing");initial_witness.data_ptr<int>()[p]=chosen;initial_witness_groups.data_ptr<int>()[p]=gr;state=target[selected];found=true;}
        TORCH_CHECK(found,"CPU exact suffix witness reconstruction failed");}
      TORCH_CHECK(terminals()[state],"CPU exact suffix witness ended outside terminal set");
    }
    early_prepare_ns=cpu_cert_clock()-t0;++cpu_cert_totals.rebinds;cpu_cert_totals.build_ns+=early_prepare_ns;
  }
  void seed_gpu(std::shared_ptr<LeaseOwner> lease,std::shared_ptr<CertificateGraph> gpu){
    lease->check();TORCH_CHECK(lease->owner==owner&&bound_epoch==lease->epoch&&snapshot_owner&&gpu->owner==owner&&gpu->witness_enabled,"CPU witness lost exact BLOCK/epoch/native publication");
    TORCH_CHECK(at::cuda::getCurrentCUDAStream(owner->input.get_device()).stream()==owner->last_stream,"CPU witness upload stream changed");
    gpu->bind(lease);
    if(initial_witness_valid){
      C10_CUDA_CHECK(cudaMemcpyAsync(gpu->witness_classes.data_ptr(),initial_witness.data_ptr(),size_t(h)*4,cudaMemcpyHostToDevice,owner->last_stream));
      if(gpu->witness_groups.defined())C10_CUDA_CHECK(cudaMemcpyAsync(gpu->witness_groups.data_ptr(),initial_witness_groups.data_ptr(),size_t(h)*4,cudaMemcpyHostToDevice,owner->last_stream));
      C10_CUDA_CHECK(cudaMemsetAsync(gpu->witness_valid.data_ptr(),1,sizeof(int),owner->last_stream));
      finish_publication(owner->last_stream);
    }
  }
  bool evaluate(const int* known,bool invalid){
    last_peak=1;last_edges=last_layers=last_elided=0;if(invalid)return false;
    for(int p=0;p<h;++p)if(known[p]<-1||known[p]>=(owner->direct?owner->vocab:k))return false;
    int last=h-1;if(use_suffix)while(last>=0&&known[last]==-1)--last;
    last_elided=h-1-last;if(last<0)return suffix[size_t(h)*n+start];
    int count=1;front[0]=start;
    for(int p=0;p<=last;++p){
      if(++generation==0){std::fill(stamps.begin(),stamps.end(),0);generation=1;}
      int out=0;
      for(int i=0;i<count;++i){int s0=front[i];for(int j=offsets[s0];j<offsets[s0+1];++j){++last_edges;int dst=target[j];
        if(stamps[dst]==generation||!allowed(label[j],known[p])||(use_suffix&&!suffix[size_t(h-p-1)*n+dst]))continue;
        stamps[dst]=generation;next[out++]=dst;}}
      ++last_layers;last_peak=std::max(last_peak,out);if(!out)return false;front.swap(next);count=out;
    }
    for(int i=0;i<count;++i)if(use_suffix?suffix[size_t(h-last-1)*n+front[i]]:terminals()[front[i]])return true;
    return false;
  }
  bool decide(std::shared_ptr<LeaseOwner> lease,Tensor logits,Tensor tokens,Tensor holes,Tensor packet){
    int64_t t0=cpu_cert_clock();lease->check();TORCH_CHECK(lease->owner==owner,"CPU certificate workspace changed");
    c10::cuda::CUDAGuard guard(owner->input.device());
    // Pinned pages must outlive an exceptional asynchronous copy as well.
    // This guard synchronizes only on an exception, never on the normal path.
    struct FailureFence {
      cudaStream_t stream;int exceptions=std::uncaught_exceptions();
      ~FailureFence(){if(std::uncaught_exceptions()>exceptions)cudaStreamSynchronize(stream);}
    } failure_fence{owner->last_stream};
    validation->replay(lease,logits,tokens,holes,packet);auto& w=*owner;auto stream=w.last_stream;
    cpu_certificate_pack<<<1,256,0,stream>>>(validation->view,packed.data_ptr<int>());C10_CUDA_KERNEL_LAUNCH_CHECK();
    bool rebind=bound_epoch!=lease->epoch;if(rebind)download(stream);
    C10_CUDA_CHECK(cudaMemcpyAsync(host_input.data_ptr(),packed.data_ptr(),size_t(h+1)*4,cudaMemcpyDeviceToHost,stream));
    C10_CUDA_CHECK(cudaEventRecord(ready,stream));C10_CUDA_CHECK(cudaEventSynchronize(ready));int64_t t1=cpu_cert_clock();
    if(rebind){build();bound_epoch=lease->epoch;++cpu_cert_totals.rebinds;}int64_t t2=cpu_cert_clock();
    bool pass=evaluate(host_input.data_ptr<int>(),host_input.data_ptr<int>()[h]!=0);int64_t t3=cpu_cert_clock();last_core_ns=t3-t2;
    auto hc=host_control.data_ptr<int64_t>();hc[0]=pass?0:1;hc[1]=pass?1:0;
    C10_CUDA_CHECK(cudaMemcpyAsync(control.data_ptr(),hc,16,cudaMemcpyHostToDevice,stream));
    C10_CUDA_CHECK(cudaEventRecord(published,stream));published_once=true;
    ++cpu_cert_totals.runs;cpu_cert_totals.passed+=pass;cpu_cert_totals.readback_ns+=t1-t0;cpu_cert_totals.build_ns+=t2-t1;cpu_cert_totals.core_ns+=t3-t2;
    cpu_cert_totals.round_d2h_bytes+=size_t(h+1)*4;cpu_cert_totals.edges+=last_edges;cpu_cert_totals.layers+=last_layers;cpu_cert_totals.elided_layers+=last_elided;
    return pass;
  }
  void finish_publication(cudaStream_t stream){C10_CUDA_CHECK(cudaEventRecord(published,stream));published_once=true;C10_CUDA_CHECK(cudaEventRecord(owner->done,stream));}
  void replay(std::shared_ptr<LeaseOwner> lease,Tensor logits,Tensor tokens,Tensor holes,Tensor packet){
    int64_t t=cpu_cert_clock();decide(lease,logits,tokens,holes,packet);finish_publication(owner->last_stream);cpu_cert_totals.host_ns+=cpu_cert_clock()-t;
  }
  void run(std::shared_ptr<LeaseOwner> lease,Tensor logits,Tensor tokens,Tensor holes,Tensor packet,Tensor invalid,Tensor normalizers,Tensor output,Tensor status){
    auto& w=*owner;for(const auto& t:{invalid,normalizers,output,status})TORCH_CHECK(t.device()==w.input.device()&&t.is_contiguous(),"CPU certificate handoff layout changed");
    TORCH_CHECK(invalid.scalar_type()==torch::kInt32&&invalid.numel()==h&&normalizers.scalar_type()==torch::kFloat32&&normalizers.numel()==h&&output.scalar_type()==torch::kInt64&&output.numel()==h&&status.scalar_type()==torch::kInt32&&status.numel()==1,"CPU certificate handoff geometry changed");
    int64_t t0=cpu_cert_clock();bool pass=decide(lease,logits,tokens,holes,packet);int64_t t1=cpu_cert_clock();
    if(!pass){TORCH_CHECK(exec,"CPU certificate missing current MAP fallback graph");C10_CUDA_CHECK(cudaGraphLaunch(exec,w.last_stream));}
    certificate_publish_fallback<<<1,128,0,w.last_stream>>>(control.data_ptr<int64_t>(),w.out.data_ptr<int64_t>(),w.valid.data_ptr<int>(),invalid.data_ptr<int>(),normalizers.data_ptr<float>(),output.data_ptr<int64_t>(),status.data_ptr<int>(),h);
    C10_CUDA_KERNEL_LAUNCH_CHECK();finish_publication(w.last_stream);int64_t t2=cpu_cert_clock();cpu_cert_totals.publish_ns+=t2-t1;cpu_cert_totals.host_ns+=t2-t0;
  }
  bool pure(std::shared_ptr<LeaseOwner> lease,Tensor known,bool invalid){lease->check();TORCH_CHECK(lease->owner==owner&&bound_epoch==lease->epoch,"CPU graph has not bound the current epoch");TORCH_CHECK(at::cuda::getCurrentCUDAStream(owner->input.get_device()).stream()==owner->last_stream,"CPU certificate pure stream changed");TORCH_CHECK(known.device().is_cpu()&&known.scalar_type()==torch::kInt32&&known.is_contiguous()&&known.numel()==h,"CPU known tape geometry changed");int64_t t=cpu_cert_clock();bool pass=evaluate(known.data_ptr<int>(),invalid);last_core_ns=cpu_cert_clock()-t;return pass;}
  py::dict info(){py::dict d;d["mode"]=requested_suffix?"cpu_suffix":"cpu_frontier";d["suffix_enabled"]=use_suffix;d["input_invalid"]=bound_epoch?host_input.data_ptr<int>()[h]!=0:true;d["cells"]=n;d["applications"]=a;d["epoch"]=bound_epoch;d["last_active_peak"]=last_peak;d["last_visited_edges"]=last_edges;d["last_layers"]=last_layers;d["last_elided_layers"]=last_elided;d["last_core_ns"]=last_core_ns;d["early_prepare_ns"]=early_prepare_ns;d["initial_witness_valid"]=initial_witness_valid;d["shortest_seed"]=shortest_seed;d["has_cpu_snapshot"]=bool(snapshot_owner)&&!snapshot_owner.is_none();d["cpu_bytes"]=host_topology.nbytes()+host_input.nbytes()+host_control.nbytes()+int64_t(offsets.capacity()+target.capacity()+label.capacity()+cursor.capacity()+front.capacity()+next.capacity()+stamps.capacity()+distance.capacity())*4+suffix.capacity();return d;}
  Tensor known_snapshot(){TORCH_CHECK(bound_epoch,"CPU graph not bound");return host_input.slice(0,0,h).clone();}
};
py::dict cpu_certificate_counters(){auto& x=cpu_cert_totals;py::dict d;
#define CPU_COUNTER(n) d[#n]=x.n;
 CPU_COUNTER(runs) CPU_COUNTER(passed) CPU_COUNTER(rebinds) CPU_COUNTER(readback_ns) CPU_COUNTER(build_ns) CPU_COUNTER(core_ns) CPU_COUNTER(publish_ns) CPU_COUNTER(host_ns) CPU_COUNTER(topology_bytes) CPU_COUNTER(round_d2h_bytes) CPU_COUNTER(edges) CPU_COUNTER(layers) CPU_COUNTER(elided_layers)
#undef CPU_COUNTER
 return d;
}
