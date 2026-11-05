#pragma once
// The IF body is a clone of the maintained ordinary MAP Graph. A safe branch
// does NOT launch its preparation/LSE/Class/Group/DP nodes at all.
class CertificateGraph {
 public:
  bool model_normalizers_required=true;
  std::shared_ptr<Workspace> owner;CertificateView view{};uint64_t bound_epoch=0;
  Tensor witness_valid,witness_classes,witness_groups,witness_counters,native_packet,policy_counters,round_eligible,layer_counts,prefix_resume;bool witness_enabled=false,stop_empty=false,profile_layers=false,sparse_prefix=false;
  std::shared_ptr<PosteriorContext> shared_csr;
  Tensor legal_classes,legal_groups,known,bad,control,verdict,frontiers,ordered_source,ordered_label,out_offsets,out_permutation,out_columns,out_temp,out_target,out_label,frontier_ids,tile_reachable;
  cudaGraph_t graph=nullptr;cudaGraphExec_t executable=nullptr;cudaGraphConditionalHandle handle{};
  cudaGraphNode_t tail=nullptr;std::vector<Tensor> native_outputs;
  std::string mode;int blocks=1;uint64_t replays=0,binds=0;
  CertificateGraph(std::shared_ptr<LeaseOwner> lease,uintptr_t map_graph,const std::string& requested,bool use_witness=false,bool use_groups=false,std::shared_ptr<PosteriorContext> csr=nullptr):owner(lease->owner),witness_enabled(use_witness),shared_csr(std::move(csr)) {
    lease->check();auto& w=*owner;c10::cuda::CUDAGuard guard(w.input.device());
    std::string dispatch=requested;
    const std::string suffix=":admission";
    view.skip_ineligible=dispatch.size()>=suffix.size()&&dispatch.compare(dispatch.size()-suffix.size(),suffix.size(),suffix)==0;
    if(view.skip_ineligible)dispatch.resize(dispatch.size()-suffix.size());
    const std::string prefix_suffix=":prefix";
    sparse_prefix=dispatch.size()>=prefix_suffix.size()&&dispatch.compare(dispatch.size()-prefix_suffix.size(),prefix_suffix.size(),prefix_suffix)==0;
    if(sparse_prefix)dispatch.resize(dispatch.size()-prefix_suffix.size());
    TORCH_CHECK(w.direct||w.frozen_fast,"certificate needs the current token-class dictionary");
    TORCH_CHECK(dispatch=="hybrid"||dispatch=="queue"||dispatch=="map"||dispatch=="cpu"||dispatch=="auto"||dispatch=="single"||dispatch=="multi"||dispatch=="layered"||dispatch=="shared"||dispatch=="shared8"||dispatch=="shared8_sorted"||dispatch=="frontier"||dispatch=="multi32"||dispatch=="layered_scalar"||dispatch=="multi8"||dispatch=="layered8","unknown certificate dispatch");
    auto ints=w.input.options().dtype(torch::kInt32);legal_classes=torch::empty({w.k},ints);legal_groups=torch::empty({w.g},ints);
    known=torch::empty({w.h},ints);bad=torch::empty({w.h,(w.vocab+4095)/4096},ints);verdict=torch::empty({},ints);
    policy_counters=torch::zeros({6},ints.dtype(torch::kInt64));round_eligible=torch::zeros({1},ints);
    view.policy_counters=policy_counters.data_ptr<int64_t>();view.round_eligible=round_eligible.data_ptr<int>();
    control=torch::empty({2},ints.dtype(torch::kInt64));native_packet=torch::empty({3},ints.dtype(torch::kInt64));frontiers=torch::empty({2,w.c},ints.dtype(torch::kUInt8));
    view.meta=w.meta.data_ptr<int>();view.prepared=w.prepared.data_ptr<int>();view.offsets=w.offsets.data_ptr<int>();view.permutation=w.permutation.data_ptr<int>();
    view.source=w.sources;view.label=w.labels;view.terminal=w.terminal;view.cells=w.c;view.groups=w.g;view.classes=w.k;view.row_bytes=w.row_bytes;
    view.observed=w.prepared_fixed?w.fixed_mask.data_ptr<bool>():nullptr;view.strict_native=w.prepared_strict_native;
    view.native_packet=w.prepared_fixed?native_packet.data_ptr<int64_t>():nullptr;
    view.horizon=w.h;view.mask=w.mask;view.vocab=w.vocab;view.tiles=(w.vocab+4095)/4096;view.direct=w.direct;
    if(!w.direct){view.lookup=w.token_class.data_ptr<int>();view.ambiguous=w.frozen_safe.data_ptr<int>();view.rows=w.rows;view.predicates=w.predicates;
      view.class_offsets=w.classes_offsets.data_ptr<int>();view.class_permutation=w.classes_perm.data_ptr<int>();view.token_ids=w.owned_tokens.data_ptr<int>();}
    view.class_legal=legal_classes.data_ptr<int>();view.group_legal=legal_groups.data_ptr<int>();view.known=known.data_ptr<int>();view.tile_invalid=bad.data_ptr<int>();
    view.verdict=verdict.data_ptr<int>();view.control=control.data_ptr<int64_t>();view.frontiers=frontiers.data_ptr<uint8_t>();
    const int support_slots=w.direct?w.vocab:w.g;
    mode=dispatch=="auto"?(w.c<=64?"single":w.c<=512&&8*int64_t((w.c+31)/32)+support_slots<=48000?"frontier":"multi32"):dispatch;
    const char* segmented_setting=std::getenv("DCONSTRAIN_CERTIFICATE_SEGMENTED");
    const char* early_setting=std::getenv("DCONSTRAIN_CERTIFICATE_EARLY_EXIT");
    const char* profile_setting=std::getenv("DCONSTRAIN_CERTIFICATE_PROFILE_LAYERS");
    stop_empty=early_setting&&std::string(early_setting)=="1";
    profile_layers=profile_setting&&std::string(profile_setting)=="1";
    const char* prefix_setting=std::getenv("DCONSTRAIN_CERTIFICATE_SPARSE_PREFIX");
    sparse_prefix=sparse_prefix||(prefix_setting&&std::string(prefix_setting)=="1");
    auto segmented_kernel=sparse_prefix?
        (stop_empty?(profile_layers?certificate_fused_segmented<true,true,true>:certificate_fused_segmented<true,false,true>):
                    (profile_layers?certificate_fused_segmented<false,true,true>:certificate_fused_segmented<false,false,true>)):
        (stop_empty?(profile_layers?certificate_fused_segmented<true,true,false>:certificate_fused_segmented<true,false,false>):
                    (profile_layers?certificate_fused_segmented<false,true,false>:certificate_fused_segmented<false,false,false>));
    if(dispatch=="auto"&&w.edge_mode()&&!(segmented_setting&&std::string(segmented_setting)=="0")){
      mode="segmented";tile_reachable=torch::empty({w.job_capacity},ints.dtype(torch::kUInt8));
      view.jobs_meta=w.job_meta.data_ptr<int>();view.job_offsets=w.job_offsets.data_ptr<int>();view.job_targets=w.job_targets.data_ptr<int>();
      view.job_begins=w.job_begins.data_ptr<int>();view.job_ends=w.job_ends.data_ptr<int>();view.heavy_rows=w.job_heavy_rows.data_ptr<int>();view.tile_reachable=tile_reachable.data_ptr<uint8_t>();
      if(stop_empty||profile_layers){layer_counts=torch::empty({w.h+1},ints);view.layer_counts=layer_counts.data_ptr<int>();}
      if(sparse_prefix){
        prefix_resume=torch::empty({2},ints);frontier_ids=torch::empty({CertificateFrontierCapacity},ints);
        view.prefix_resume=prefix_resume.data_ptr<int>();view.frontier_ids=frontier_ids.data_ptr<int>();view.target=w.owned_targets.data_ptr<int>();
        if(shared_csr){TORCH_CHECK(shared_csr->owner==owner,"certificate source CSR owner changed");view.out_offsets=shared_csr->source_off.data_ptr<int>();view.out_perm=shared_csr->source_perm.data_ptr<int>();}
        else{w.reserve_csr(w.a,w.c,out_offsets,out_permutation,out_columns,out_temp);view.out_offsets=out_offsets.data_ptr<int>();view.out_perm=out_permutation.data_ptr<int>();}
      }
      int active=0;C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,segmented_kernel,256,sparse_prefix?CertificateFrontierSharedBytes:0));
      auto props=at::cuda::getDeviceProperties(w.input.get_device());TORCH_CHECK(props->cooperativeLaunch,"segmented certificate unavailable");
      blocks=std::max(1,std::min({256,(w.job_capacity+31)/32,2*props->multiProcessorCount,active*props->multiProcessorCount}));
    }
    if(mode=="single"){TORCH_CHECK(2*int64_t(w.c)<=48000,"single-CTA certificate shared capacity exceeded");}
    else if(mode.rfind("shared",0)==0){TORCH_CHECK(2*int64_t(w.c)+support_slots<=48000,"shared certificate capacity exceeded");}
    else if(mode=="queue"||mode=="hybrid"){TORCH_CHECK(4*int64_t((w.c+31)/32)<=48000,"queue certificate shared capacity exceeded");}
    else if(mode=="frontier"){TORCH_CHECK(8*int64_t((w.c+31)/32)+support_slots<=48000,"frontier certificate shared capacity exceeded");}
    else if(mode=="multi"){int active=0;C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,certificate_fused_multi,128,0));
      auto props=at::cuda::getDeviceProperties(w.input.get_device());TORCH_CHECK(props->cooperativeLaunch,"cooperative certificate unavailable");
      blocks=std::max(1,std::min({16,(w.c+127)/128,active*props->multiProcessorCount}));}
    if(mode=="multi32"||mode=="multi8"||mode=="hybrid"){
      int width=mode=="multi8"?8:32;int active=0;auto kernel=mode=="multi8"?certificate_fused_multi_warp<8>:certificate_fused_multi_warp<32>;C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,kernel,256,0));
      auto props=at::cuda::getDeviceProperties(w.input.get_device());TORCH_CHECK(props->cooperativeLaunch,"cooperative certificate unavailable");
      blocks=std::max(1,std::min({256,(w.c+(256/width)-1)/(256/width),2*props->multiProcessorCount,active*props->multiProcessorCount}));
    }
    if(mode=="shared8_sorted"){ordered_source=torch::empty({w.a},ints);ordered_label=torch::empty({w.a},ints);view.ordered_source=ordered_source.data_ptr<int>();view.ordered_label=ordered_label.data_ptr<int>();}
    if(mode=="frontier"||mode=="queue"||mode=="hybrid"){
      w.reserve_csr(w.a,w.c,out_offsets,out_permutation,out_columns,out_temp);out_target=torch::empty({w.a},ints);out_label=torch::empty({w.a},ints);
      view.out_offsets=out_offsets.data_ptr<int>();view.out_target=out_target.data_ptr<int>();view.out_label=out_label.data_ptr<int>();
      if(mode=="queue"||mode=="hybrid"){frontier_ids=torch::empty({2,w.c},ints);view.frontier_ids=frontier_ids.data_ptr<int>();}
    }
    TORCH_CHECK(!witness_enabled||(mode!="cpu"&&mode.rfind("layered",0)!=0),"cached witness requires a fused GPU Boolean dispatch");
    if(witness_enabled){witness_valid=torch::zeros({1},ints);witness_classes=torch::empty({w.h},ints);
      witness_counters=torch::zeros({2},ints.dtype(torch::kInt64));view.witness_valid=witness_valid.data_ptr<int>();
      view.witness_classes=witness_classes.data_ptr<int>();view.witness_counters=witness_counters.data_ptr<int64_t>();
      if(use_groups){witness_groups=torch::full({w.h},-1,ints);view.witness_groups=witness_groups.data_ptr<int>();view.map_back_source=w.bs.data_ptr<int>();view.map_end=w.end.data_ptr<int>();}}
    if(mode=="cpu")return; // validation buffers only; no Boolean DP Graph
    try{
      C10_CUDA_CHECK(cudaGraphCreate(&graph,0));C10_CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle,graph,1,cudaGraphCondAssignDefault));
      cudaGraphNode_t probe,branch;cudaKernelNodeParams params{};void* args[]={&view,&handle};
      params.func=mode=="segmented"?reinterpret_cast<void*>(segmented_kernel):mode=="queue"?reinterpret_cast<void*>(certificate_fused_queue):mode=="map"?reinterpret_cast<void*>(native_map_probe):mode=="single"?reinterpret_cast<void*>(certificate_fused_small):mode=="shared"?reinterpret_cast<void*>(certificate_fused_shared<1,false>):mode=="shared8"?reinterpret_cast<void*>(certificate_fused_shared<8,false>):mode=="shared8_sorted"?reinterpret_cast<void*>(certificate_fused_shared<8,true>):mode=="frontier"?reinterpret_cast<void*>(certificate_fused_frontier):(mode=="multi32"||mode=="hybrid")?reinterpret_cast<void*>(certificate_fused_multi_warp<32>):mode=="multi8"?reinterpret_cast<void*>(certificate_fused_multi_warp<8>):reinterpret_cast<void*>(certificate_fused_multi);
      params.gridDim=dim3(blocks);params.blockDim=dim3(mode=="multi"?128:256);params.sharedMemBytes=(mode=="queue"||mode=="hybrid")?4*((w.c+31)/32):mode=="single"?2*w.c:mode.rfind("shared",0)==0?2*w.c+support_slots:mode=="frontier"?8*((w.c+31)/32)+support_slots:0;params.kernelParams=args;
      if(mode=="segmented"&&sparse_prefix)params.sharedMemBytes=CertificateFrontierSharedBytes;
      const int64_t* native_packet_ptr=native_packet.data_ptr<int64_t>();void* map_args[]={&view,&handle,&native_packet_ptr};if(mode=="map")params.kernelParams=map_args;
      if(mode=="layered"||mode=="layered8"||mode=="layered_scalar"){
        cudaKernelNodeParams init{};init.func=reinterpret_cast<void*>(certificate_initialize);init.gridDim=dim3((w.c+255)/256);init.blockDim=dim3(256);void* initial_args[]={&view};init.kernelParams=initial_args;
        C10_CUDA_CHECK(cudaGraphAddKernelNode(&probe,graph,nullptr,0,&init));
        for(int p=0;p<w.h;++p){cudaGraphNode_t step;cudaKernelNodeParams layer{};layer.func=mode=="layered_scalar"?reinterpret_cast<void*>(certificate_layer):mode=="layered8"?reinterpret_cast<void*>(certificate_layer_warp<8>):reinterpret_cast<void*>(certificate_layer_warp<32>);layer.gridDim=dim3(mode=="layered_scalar"?(w.c+255)/256:mode=="layered8"?(w.c+31)/32:(w.c+7)/8);layer.blockDim=dim3(256);void* layer_args[]={&view,&p};layer.kernelParams=layer_args;
          C10_CUDA_CHECK(cudaGraphAddKernelNode(&step,graph,&probe,1,&layer));probe=step;}
        cudaGraphNode_t finish;cudaKernelNodeParams done{};done.func=reinterpret_cast<void*>(certificate_layered_finish);done.gridDim=dim3(1);done.blockDim=dim3(256);done.kernelParams=args;
        C10_CUDA_CHECK(cudaGraphAddKernelNode(&finish,graph,&probe,1,&done));probe=finish;
      }else{C10_CUDA_CHECK(cudaGraphAddKernelNode(&probe,graph,nullptr,0,&params));}
      if(mode=="multi"||mode=="multi32"||mode=="multi8"||mode=="hybrid"||mode=="segmented"){cudaKernelNodeAttrValue attr{};attr.cooperative=1;C10_CUDA_CHECK(cudaGraphKernelNodeSetAttribute(probe,cudaKernelNodeAttributeCooperative,&attr));}
      cudaGraphNodeParams conditional{};conditional.type=cudaGraphNodeTypeConditional;conditional.conditional.handle=handle;conditional.conditional.type=cudaGraphCondTypeIf;conditional.conditional.size=1;
      C10_CUDA_CHECK(cudaGraphAddNode(&branch,graph,&probe,1,&conditional));
      tail=branch;
      if(map_graph){cudaGraphNode_t child;C10_CUDA_CHECK(cudaGraphAddChildGraphNode(&child,conditional.conditional.phGraph_out[0],nullptr,0,reinterpret_cast<cudaGraph_t>(map_graph)));}
      C10_CUDA_CHECK(cudaGraphInstantiateWithFlags(&executable,graph,0));
    }catch(...){if(executable)cudaGraphExecDestroy(executable);if(graph)cudaGraphDestroy(graph);throw;}
  }
  ~CertificateGraph(){try{c10::cuda::CUDAGuard guard(owner->input.device());if(executable)cudaGraphExecDestroy(executable);if(graph)cudaGraphDestroy(graph);}catch(...){}}
  void bind(std::shared_ptr<LeaseOwner> lease){
    lease->check();TORCH_CHECK(lease->owner==owner,"certificate bind owner changed");auto& w=*owner;c10::cuda::CUDAGuard guard(w.input.device());
    auto stream=at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();TORCH_CHECK(stream==w.last_stream,"certificate bind stream changed");
    if(bound_epoch!=lease->epoch){
      if(mode=="segmented"&&sparse_prefix){
        if(shared_csr)shared_csr->bind(lease);
        else w.build_csr(w.sources,w.actual_a,w.actual_c,w.c,out_offsets,out_permutation,out_columns,out_temp,stream);
      }
      if(witness_enabled)C10_CUDA_CHECK(cudaMemsetAsync(witness_valid.data_ptr(),0,sizeof(int),stream));
      if(witness_groups.defined())C10_CUDA_CHECK(cudaMemsetAsync(witness_groups.data_ptr(),255,witness_groups.nbytes(),stream));
      if(mode=="frontier"||mode=="queue"||mode=="hybrid"){
        w.build_csr(w.sources,w.actual_a,w.actual_c,w.c,out_offsets,out_permutation,out_columns,out_temp,stream);
        if(w.actual_a)reorder_payload<<<(w.actual_a+255)/256,256,0,stream>>>(out_permutation.data_ptr<int>(),w.owned_targets.data_ptr<int>(),w.labels,out_target.data_ptr<int>(),out_label.data_ptr<int>(),w.actual_a);
      }
      if(mode=="shared8_sorted"&&w.actual_a)reorder_payload<<<(w.actual_a+255)/256,256,0,stream>>>(w.permutation.data_ptr<int>(),w.sources,w.labels,ordered_source.data_ptr<int>(),ordered_label.data_ptr<int>(),w.actual_a);
      if(!w.direct&&mode!="map"){
      certificate_class_legal<<<(w.actual_k+255)/256,256,0,stream>>>(view);
      certificate_group_legal<<<(w.actual_g+255)/256,256,0,stream>>>(view,w.support_offset.data_ptr<int>(),w.support_id.data_ptr<int>(),reinterpret_cast<uint32_t*>(w.support_bits.data_ptr<int>()));
    }bound_epoch=lease->epoch;++binds;}
  }
  void prepare_native(std::shared_ptr<LeaseOwner> lease,Tensor tokens,Tensor holes,
      Tensor invalid,Tensor output,Tensor accepted,Tensor receipt,Tensor counters,
      c10::optional<Tensor> confidence=c10::nullopt,c10::optional<Tensor> stage_status=c10::nullopt) {
    lease->check();TORCH_CHECK(lease->owner==owner&&owner->prepared_fixed&&mode!="cpu","native publication needs its fixed-tape workspace");
    auto& w=*owner;c10::cuda::CUDAGuard guard(w.input.device());
    std::vector<Tensor> outputs{tokens,holes,invalid,output,accepted,receipt,counters};
    if(confidence)outputs.push_back(*confidence);if(stage_status)outputs.push_back(*stage_status);
    if(!native_outputs.empty()){
      TORCH_CHECK(outputs.size()==native_outputs.size(),"native publication confidence changed");
      for(size_t i=0;i<outputs.size();++i)TORCH_CHECK(outputs[i].data_ptr()==native_outputs[i].data_ptr(),"native publication storage changed");
      return;
    }
    TORCH_CHECK(replays==0,"attach native publication before the first replay");
    // stage_native already owns an exact copy of canvas/frozen and the merged
    // proposal tape. Its holes encode !candidate at mutable positions. The
    // publisher can therefore follow the conditional node without host work.
    auto packet_ptr=native_packet.data_ptr<int64_t>();auto canvas_ptr=w.fixed.data_ptr<int64_t>();auto frozen_ptr=w.fixed_mask.data_ptr<bool>();
    auto proposals_ptr=tokens.data_ptr<int64_t>();auto holes_ptr=holes.data_ptr<bool>();auto selected_ptr=w.out.data_ptr<int64_t>();auto map_status_ptr=w.valid.data_ptr<int>();
    auto invalid_ptr=invalid.data_ptr<int>();auto output_ptr=output.data_ptr<int64_t>();auto accepted_ptr=accepted.data_ptr<bool>();
    auto receipt_ptr=receipt.data_ptr<int64_t>();auto counters_ptr=counters.data_ptr<int64_t>();
    auto confidence_ptr=confidence?confidence->data_ptr<float>():nullptr;auto stage_status_ptr=stage_status?stage_status->data_ptr<int>():nullptr;
    auto failure_ptr=counters.numel()==7?counters_ptr+6:nullptr;bool inverted=true;
    void* args[]={&view,&packet_ptr,&canvas_ptr,&frozen_ptr,&proposals_ptr,&holes_ptr,&selected_ptr,&map_status_ptr,&invalid_ptr,&output_ptr,&accepted_ptr,&receipt_ptr,&counters_ptr,&confidence_ptr,&stage_status_ptr,&failure_ptr,&inverted};
    cudaKernelNodeParams params{};params.func=reinterpret_cast<void*>(publish_native_round);params.gridDim=dim3(1);params.blockDim=dim3(256);params.kernelParams=args;
    cudaGraphNode_t publisher;C10_CUDA_CHECK(cudaGraphAddKernelNode(&publisher,graph,&tail,1,&params));
    C10_CUDA_CHECK(cudaGraphExecDestroy(executable));executable=nullptr;
    C10_CUDA_CHECK(cudaGraphInstantiateWithFlags(&executable,graph,0));
    native_outputs=std::move(outputs);tail=publisher;
  }
  void replay(std::shared_ptr<LeaseOwner> lease,Tensor logits,Tensor tokens,Tensor holes,Tensor packet,c10::optional<Tensor> checked=c10::nullopt) {
    replay_into(lease,logits,tokens,holes,packet,checked,true);
  }
  void replay_into(std::shared_ptr<LeaseOwner> lease,Tensor logits,Tensor tokens,Tensor holes,Tensor packet,c10::optional<Tensor> checked,bool record_done) {
    lease->check();TORCH_CHECK(lease->owner==owner,"certificate workspace changed");auto& w=*owner;c10::cuda::CUDAGuard guard(w.input.device());
    auto stream=at::cuda::getCurrentCUDAStream(w.input.get_device()).stream();TORCH_CHECK(stream==w.last_stream,"certificate stream changed");
    cudaStreamCaptureStatus capture;C10_CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));TORCH_CHECK(capture==cudaStreamCaptureStatusNone,"certificate replay inside model capture");
    TORCH_CHECK(logits.device()==w.input.device()&&logits.scalar_type()==torch::kFloat32&&logits.is_contiguous()&&logits.sizes()==w.input.sizes(),"certificate logits geometry changed");
    for(const auto& t:{tokens,holes,packet})TORCH_CHECK(t.device()==w.input.device()&&t.is_contiguous(),"certificate tape device/layout changed");
    TORCH_CHECK(tokens.scalar_type()==torch::kInt64&&tokens.dim()==1&&tokens.numel()==w.h&&holes.scalar_type()==torch::kBool&&holes.dim()==1&&holes.numel()==w.h&&packet.scalar_type()==torch::kInt64&&packet.numel()==3,"certificate tape dtype/geometry changed");
    bind(lease);
    if(w.prepared_fixed&&packet.data_ptr()!=native_packet.data_ptr())native_packet.copy_(packet);
    if(mode!="map"){
      if(checked){
        TORCH_CHECK(view.strict_native&&checked->device()==w.input.device()&&checked->scalar_type()==torch::kInt32&&checked->is_contiguous()&&checked->numel()==w.h,"score receipt requires native raw-score validation");
        certificate_classify_checked<<<1,256,0,stream>>>(view,checked->data_ptr<int>(),tokens.data_ptr<int64_t>(),holes.data_ptr<bool>(),packet.data_ptr<int64_t>());
      }else certificate_classify_validate<<<dim3(view.tiles,w.h),256,0,stream>>>(view,logits.data_ptr<float>(),tokens.data_ptr<int64_t>(),holes.data_ptr<bool>(),packet.data_ptr<int64_t>());
    }
    if(mode!="cpu"){C10_CUDA_CHECK(cudaGraphLaunch(executable,stream));}if(record_done)C10_CUDA_CHECK(cudaEventRecord(w.done,stream));C10_CUDA_KERNEL_LAUNCH_CHECK();++replays;
  }
  void use_posterior_confidence() {
    TORCH_CHECK(shared_csr&&shared_csr->owner==owner,
                "posterior handoff requires the same bound posterior owner");
    model_normalizers_required=false;
  }
  void run(std::shared_ptr<LeaseOwner> lease,Tensor logits,Tensor tokens,Tensor holes,Tensor packet,
      Tensor invalid,Tensor normalizers,Tensor output,Tensor status) {
    TORCH_CHECK(mode!="cpu","validation-only mode needs CpuCertificate.run");
    auto& w=*owner;
    for(const auto& t:{invalid,normalizers,output,status})TORCH_CHECK(t.device()==w.input.device()&&t.is_contiguous(),"certificate handoff device/layout changed");
    TORCH_CHECK(invalid.scalar_type()==torch::kInt32&&invalid.numel()==w.h&&normalizers.scalar_type()==torch::kFloat32&&normalizers.numel()==w.h&&output.scalar_type()==torch::kInt64&&output.numel()==w.h&&status.scalar_type()==torch::kInt32&&status.numel()==1,"certificate handoff geometry changed");
    TORCH_CHECK(native_outputs.empty(),"native-bound graph cannot publish a generic result");
    replay_into(lease,logits,tokens,holes,packet,c10::nullopt,false);
    certificate_publish_fallback<<<1,128,0,at::cuda::getCurrentCUDAStream(w.input.get_device())>>>(control.data_ptr<int64_t>(),w.out.data_ptr<int64_t>(),w.valid.data_ptr<int>(),invalid.data_ptr<int>(),model_normalizers_required?normalizers.data_ptr<float>():nullptr,output.data_ptr<int64_t>(),status.data_ptr<int>(),w.h,
      witness_enabled?witness_valid.data_ptr<int>():nullptr,witness_enabled?witness_classes.data_ptr<int>():nullptr,
      view.known,view.lookup,w.direct,view.witness_groups);
    C10_CUDA_KERNEL_LAUNCH_CHECK();C10_CUDA_CHECK(cudaEventRecord(w.done,w.last_stream));
  }
  void run_native(std::shared_ptr<LeaseOwner> lease,Tensor logits,Tensor known,Tensor holes,Tensor packet,
      Tensor canvas,Tensor frozen,Tensor proposals,Tensor candidates,Tensor invalid,
      Tensor output,Tensor accepted,Tensor receipt,Tensor counters,
      c10::optional<Tensor> confidence=c10::nullopt,c10::optional<Tensor> stage_status=c10::nullopt,c10::optional<Tensor> checked=c10::nullopt,bool stage_inputs=false) {
    lease->check();auto& w=*owner;
    if(stage_inputs)lease->stage_native(canvas,frozen,proposals,candidates,known,holes,packet,logits,checked);
    TORCH_CHECK(w.prepared_fixed&&view.observed==w.fixed_mask.data_ptr<bool>(),"native round requires the frozen-aware MAP graph");
    auto vector=[&](const Tensor& t,torch::ScalarType type,int n){TORCH_CHECK(t.device()==w.input.device()&&t.is_contiguous()&&t.dim()==1&&t.numel()==n&&t.scalar_type()==type,"native publication dtype/device/shape mismatch");};
    vector(canvas,torch::kInt64,w.h);vector(frozen,torch::kBool,w.h);vector(proposals,torch::kInt64,w.h);vector(candidates,torch::kBool,w.h);vector(invalid,torch::kInt32,w.h);vector(output,torch::kInt64,w.h);vector(accepted,torch::kBool,w.h);vector(receipt,torch::kInt64,4);
    TORCH_CHECK(counters.numel()==6||counters.numel()==7,"native counters require six counts and optional sticky error");vector(counters,torch::kInt64,counters.numel());
    if(confidence)vector(*confidence,torch::kFloat32,w.h);
    if(stage_status)TORCH_CHECK(stage_status->device()==w.input.device()&&stage_status->scalar_type()==torch::kInt32&&stage_status->numel()==1,"stage status geometry changed");
    if(!native_outputs.empty())prepare_native(lease,known,holes,invalid,output,accepted,receipt,counters,confidence,stage_status);
    replay_into(lease,logits,known,holes,packet,checked,false);
    if(native_outputs.empty())publish_native_round<<<1,256,0,w.last_stream>>>(view,packet.data_ptr<int64_t>(),canvas.data_ptr<int64_t>(),frozen.data_ptr<bool>(),proposals.data_ptr<int64_t>(),candidates.data_ptr<bool>(),w.out.data_ptr<int64_t>(),w.valid.data_ptr<int>(),invalid.data_ptr<int>(),output.data_ptr<int64_t>(),accepted.data_ptr<bool>(),receipt.data_ptr<int64_t>(),counters.data_ptr<int64_t>(),confidence?confidence->data_ptr<float>():nullptr,stage_status?stage_status->data_ptr<int>():nullptr,counters.numel()==7?counters.data_ptr<int64_t>()+6:nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();C10_CUDA_CHECK(cudaEventRecord(w.done,w.last_stream));
  }
  py::dict info(){py::dict d;d["mode"]=mode;d["witness_cache"]=witness_enabled;d["group_witness"]=witness_groups.defined();d["stop_empty"]=mode=="segmented"&&stop_empty;d["profile_layers"]=mode=="segmented"&&profile_layers;d["sparse_prefix"]=mode=="segmented"&&sparse_prefix;d["shared_source_csr"]=mode=="segmented"&&sparse_prefix&&bool(shared_csr);d["blocks"]=blocks;d["replays"]=replays;d["binds"]=binds;d["score_reduction_on_safe_branch"]=false;d["backpointers_on_safe_branch"]=false;d["dense_group_tape"]=false;d["workspace_bytes"]=legal_classes.nbytes()+legal_groups.nbytes()+known.nbytes()+bad.nbytes()+control.nbytes()+verdict.nbytes()+frontiers.nbytes()+(tile_reachable.defined()?tile_reachable.nbytes():0)+(layer_counts.defined()?layer_counts.nbytes():0)+(prefix_resume.defined()?prefix_resume.nbytes():0)+(witness_valid.defined()?witness_valid.nbytes()+witness_classes.nbytes()+witness_counters.nbytes():0)+(witness_groups.defined()?witness_groups.nbytes():0)+(frontier_ids.defined()?frontier_ids.nbytes():0)+(ordered_source.defined()?ordered_source.nbytes()+ordered_label.nbytes():0)+(out_offsets.defined()?out_offsets.nbytes()+out_permutation.nbytes()+out_columns.nbytes()+out_temp.nbytes()+(out_target.defined()?out_target.nbytes()+out_label.nbytes():0):0);return d;}
};
