#pragma once
// Explicit offline testing adapter. Production always uses the native DMA ABI;
// this fixture builds the SAME CSR/class dictionary from controlled CUDA tapes.
std::shared_ptr<LeaseOwner> testing_grouped(std::shared_ptr<Pool> pool,Tensor src,Tensor dst,Tensor groups,
    Tensor terminal,Tensor tokens,Tensor classes,Tensor rows,Tensor predicates,int horizon,int vocab,int start,int mask,const std::vector<int64_t>& reserved,const std::string& mode){
  TORCH_CHECK(src.is_cuda()&&src.scalar_type()==torch::kInt32&&src.is_contiguous(),"fixture CUDA int32 source");
  for(const auto& x:{dst,groups,tokens,classes,predicates})TORCH_CHECK(x.device()==src.device()&&x.scalar_type()==torch::kInt32&&x.is_contiguous()&&x.dim()==1,"fixture CUDA int32 tapes");
  TORCH_CHECK(src.dim()==1&&src.numel()==dst.numel()&&src.numel()==groups.numel()&&tokens.numel()==classes.numel(),"fixture edges/tokens lengths");
  TORCH_CHECK(rows.device()==src.device()&&rows.scalar_type()==torch::kUInt8&&rows.dim()==2&&rows.is_contiguous()&&rows.size(0)>0&&rows.size(1)>0&&predicates.numel()<=8*rows.size(1),"fixture packed class rows");
  TORCH_CHECK(terminal.device()==src.device()&&terminal.scalar_type()==torch::kBool&&terminal.is_contiguous()&&terminal.dim()==1&&start>=0&&start<terminal.numel()&&horizon>0&&horizon<=256&&vocab>0&&mask>=0&&mask<vocab,"fixture geometry");
  c10::cuda::CUDAGuard guard(src.device());auto anchor=torch::empty({horizon,vocab},src.options().dtype(torch::kFloat32));pool->stream_gate(anchor);auto stream=at::cuda::getCurrentCUDAStream(src.get_device()).stream();
  Capacity cap{bucket(terminal.numel()),bucket(src.numel()),bucket(predicates.numel()),bucket(rows.size(0)),bucket(tokens.numel()),bucket(rows.size(1))};
  auto selected=pool->policy(mode,terminal.numel(),src.numel());
  auto tiny=selected.find(":tiny4");if(tiny!=std::string::npos&&predicates.numel()<4096)selected.erase(tiny,6);
  auto w=pool->acquire(anchor,horizon,vocab,mask,cap,false,selected,0);w->begin(terminal.numel(),src.numel(),predicates.numel(),rows.size(0),tokens.numel(),start,stream,reserved);
  try{
    w->copy(w->owned_sources.data_ptr(),src.data_ptr(),src.nbytes(),stream);w->copy(w->owned_targets.data_ptr(),dst.data_ptr(),dst.nbytes(),stream);w->copy(w->owned_labels.data_ptr(),groups.data_ptr(),groups.nbytes(),stream);
    w->copy(w->owned_terminal.data_ptr(),terminal.data_ptr(),terminal.nbytes(),stream);w->copy(w->owned_tokens.data_ptr(),tokens.data_ptr(),tokens.nbytes(),stream);w->copy(w->owned_classes.data_ptr(),classes.data_ptr(),classes.nbytes(),stream);
    C10_CUDA_CHECK(cudaMemsetAsync(w->owned_rows.data_ptr(),0,w->owned_rows.nbytes(),stream));C10_CUDA_CHECK(cudaMemcpy2DAsync(w->owned_rows.data_ptr(),cap.row_bytes,rows.data_ptr(),rows.size(1),rows.size(1),rows.size(0),cudaMemcpyDeviceToDevice,stream));
    C10_CUDA_CHECK(cudaMemsetAsync(w->owned_predicates.data_ptr(),0,w->owned_predicates.nbytes(),stream));w->copy(w->owned_predicates.data_ptr(),predicates.data_ptr(),predicates.nbytes(),stream);
    w->finish_bind(stream);return std::make_shared<LeaseOwner>(w);
  }catch(...){w->release();throw;}
}
