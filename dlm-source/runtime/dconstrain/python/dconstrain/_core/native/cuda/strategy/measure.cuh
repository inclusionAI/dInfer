#pragma once
// Offline diagnostics inside shortrow_detail; never used by checked_run.
struct MeasuredGraph {
  cudaGraph_t graph=nullptr;cudaGraphExec_t exec=nullptr;
  cudaEvent_t begin=nullptr,end=nullptr;
  ~MeasuredGraph(){if(exec)cudaGraphExecDestroy(exec);if(graph)cudaGraphDestroy(graph);
    if(begin)cudaEventDestroy(begin);if(end)cudaEventDestroy(end);}
  py::dict run(cudaStream_t stream,int repeats){
    TORCH_CHECK(repeats>0&&repeats<=1000,"diagnostic repeat bound");
    C10_CUDA_CHECK(cudaEventCreate(&begin));C10_CUDA_CHECK(cudaEventCreate(&end));
    for(int i=0;i<5;++i)C10_CUDA_CHECK(cudaGraphLaunch(exec,stream));
    std::vector<double> values;
    for(int i=0;i<repeats;++i){
      C10_CUDA_CHECK(cudaEventRecord(begin,stream));C10_CUDA_CHECK(cudaGraphLaunch(exec,stream));
      C10_CUDA_CHECK(cudaEventRecord(end,stream));C10_CUDA_CHECK(cudaEventSynchronize(end));
      float ms=0;C10_CUDA_CHECK(cudaEventElapsedTime(&ms,begin,end));values.push_back(1000.*ms);
    }
    auto sorted=values;std::sort(sorted.begin(),sorted.end());py::dict d;
    d["gpu_us_median"]=sorted[sorted.size()/2];d["gpu_us_min"]=sorted.front();d["all_gpu_us"]=values;return d;
  }
};
__global__ void empty_boundary(){}
__global__ void dependent_boundary(const float* previous,float* next){
  if(!threadIdx.x)next[blockIdx.x]=__fadd_rn(previous[blockIdx.x],1.f);
}
py::dict benchmark_boundaries(Tensor anchor,int layers,int blocks,int repeats,bool dependent){
  TORCH_CHECK(anchor.is_cuda()&&layers>=0&&layers<=256&&blocks>0&&blocks<=65536,"boundary geometry");
  c10::cuda::CUDAGuard guard(anchor.device());auto stream=at::cuda::getCurrentCUDAStream(anchor.get_device()).stream();
  auto data=torch::zeros({2,blocks},anchor.options().dtype(torch::kFloat32));
  MeasuredGraph g;cudaStream_t capture=nullptr;cudaEvent_t ready=nullptr;
  if(layers){
    C10_CUDA_CHECK(cudaStreamCreateWithFlags(&capture,cudaStreamNonBlocking));C10_CUDA_CHECK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    C10_CUDA_CHECK(cudaEventRecord(ready,stream));C10_CUDA_CHECK(cudaStreamWaitEvent(capture,ready));
    C10_CUDA_CHECK(cudaStreamBeginCapture(capture,cudaStreamCaptureModeThreadLocal));
    for(int p=0;p<layers;++p){
      if(dependent)dependent_boundary<<<blocks,128,0,capture>>>(data.data_ptr<float>()+(p%2)*blocks,data.data_ptr<float>()+((p+1)%2)*blocks);
      else empty_boundary<<<blocks,128,0,capture>>>();
    }
    C10_CUDA_CHECK(cudaStreamEndCapture(capture,&g.graph));
    C10_CUDA_CHECK(cudaEventDestroy(ready));C10_CUDA_CHECK(cudaStreamDestroy(capture));
  }else C10_CUDA_CHECK(cudaGraphCreate(&g.graph,0));
  C10_CUDA_CHECK(cudaGraphInstantiate(&g.exec,g.graph,nullptr,nullptr,0));
  auto d=g.run(stream,repeats);d["layers"]=layers;d["blocks_per_layer"]=blocks;
  d["kind"]=dependent?"one dependent scalar per CTA":"empty kernel";
  d["scope"]="GPU Graph replay only; diagnostic boundary/work floor, never subtracted from checked solve";return d;
}

std::string stage_of(void* f){
  auto is=[&](auto p){return f==reinterpret_cast<void*>(p);};
  if(is(initialize_dynamic))return "initialize";
  if(is(condition_validate))return "condition";
  if(is(class_tile_maximum)||is(merge_class_tiles))return "class";
  if(is(group_capacity)||is(group_subwarp<4,false>)||is(group_subwarp<8,false>)||is(group_subwarp<16,false>)||is(group_subwarp<32,false>)||is(group_subwarp<4,true>)||is(group_subwarp<8,true>)||is(group_subwarp<16,true>)||is(group_subwarp<32,true>)||is(merged_group_shared<4,false>)||is(merged_group_shared<8,false>)||is(merged_group_shared<16,false>)||is(merged_group_shared<32,false>)||is(merged_group_shared<4,true>)||is(merged_group_shared<8,true>)||is(merged_group_shared<16,true>)||is(merged_group_shared<32,true>))return "group";
  if(is(condition_frozen))return "condition";
  if(is(group_scheduled_short<false>)||is(group_scheduled_short<true>)||is(group_scheduled_long<false>)||is(group_scheduled_long<true>))return "group";
  if(is(group_tiny_direct<false>)||is(group_tiny_direct<true>)||is(group_tiny_regular<false>)||is(group_tiny_regular<true>))return "group";
  if(is(class_tiles_frozen)||is(merge_frozen))return "class";
  if(is(dp_sorted<false,4>)||is(dp_sorted<false,8>)||is(dp_sorted<false,16>)||is(dp_sorted<false,32>)||is(dp_sorted<true,4>)||is(dp_sorted<true,8>)||is(dp_sorted<true,16>)||is(dp_sorted<true,32>))return "dp";
  if(is(trace)||is(trace_parallel)||is(terminal_tiles)||is(trace_from_partials))return "terminal";
  if(is(dp_subgroup<false,4>)||is(dp_subgroup<true,4>)||is(dp_subgroup<false,8>)||is(dp_subgroup<true,8>)||
     is(dp_subgroup<false,16>)||is(dp_subgroup<true,16>)||is(dp_subgroup<false,32>)||is(dp_subgroup<true,32>)||
     is(dp_capacity<false>)||is(dp_capacity<true>)||is(dp_edge_tiles<false,8>)||is(dp_edge_tiles<true,8>)||
     is(dp_edge_tiles<false,32>)||is(dp_edge_tiles<true,32>)||is(dp_persistent<false,false>)||is(dp_persistent<false,true>)||
     is(dp_persistent<true,false>)||is(dp_persistent<true,true>)||is(fused_small<false,false>)||is(fused_small<false,true>)||is(fused_small<true,false>))return "dp";
  return "other";
}
py::dict benchmark_stage(Workspace& owner,const std::string& part,int repeats){
  TORCH_CHECK(part=="dp"||part=="class"||part=="group"||part=="condition"||part=="terminal","unknown diagnostic stage");
  c10::cuda::CUDAGuard guard(owner.input.device());auto stream=at::cuda::getCurrentCUDAStream(owner.input.get_device()).stream();
  TORCH_CHECK(stream==owner.last_stream,"diagnostic stream changed");
  MeasuredGraph g;C10_CUDA_CHECK(cudaGraphClone(&g.graph,owner.graph));
  size_t n=0;C10_CUDA_CHECK(cudaGraphGetNodes(g.graph,nullptr,&n));std::vector<cudaGraphNode_t> nodes(n);
  C10_CUDA_CHECK(cudaGraphGetNodes(g.graph,nodes.data(),&n));
  C10_CUDA_CHECK(cudaGraphInstantiate(&g.exec,g.graph,nullptr,nullptr,0));int kept=0;
  for(auto node:nodes){cudaGraphNodeType type;C10_CUDA_CHECK(cudaGraphNodeGetType(node,&type));bool enabled=false;
    if(type==cudaGraphNodeTypeKernel){cudaKernelNodeParams p;C10_CUDA_CHECK(cudaGraphKernelNodeGetParams(node,&p));
      auto which=stage_of(p.func);enabled=which==part||(part=="dp"&&which=="initialize");
    }else if(type==cudaGraphNodeTypeMemset)enabled=part=="dp"&&owner.edge_mode();
    if(enabled)++kept;else C10_CUDA_CHECK(cudaGraphNodeSetEnabled(g.exec,node,0));
  }
  TORCH_CHECK(kept>0,"diagnostic stage has no nodes");auto d=g.run(stream,repeats);d["stage"]=part;d["enabled_nodes"]=kept;d["original_nodes"]=n;
  d["scope"]="cloned Graph with other nodes disabled; DP includes initialization and fused trace/groups when in that kernel; no status DMA or external staging; diagnostic only";return d;
}
