#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

// Publish into the original BLOCK outputs. Keep the original invalid-row /
// model-normalizer contract and translate shortrow's no-path status to -1.
__global__ void publish_shortrow_witness(const int64_t* selected,const int32_t* source_status,
    const int32_t* invalid_rows,const float* normalizers,int64_t* output,int32_t* status,int h) {
  __shared__ int code;
  if(!threadIdx.x) {
    int raw=source_status[0];code=raw==1?1:raw<0?-3:-1;
    for(int p=0;p<h;++p) {
      if(invalid_rows[p] || (normalizers && !(isfinite(normalizers[p]) || normalizers[p]==-INFINITY)))code=-3;
    }
    status[0]=code;
  }
  __syncthreads();
  for(int p=threadIdx.x;p<h;p+=blockDim.x)output[p]=code==1?selected[p]:-1;
}

void publish(torch::Tensor selected,torch::Tensor source_status,torch::Tensor invalid,
    c10::optional<torch::Tensor> normalizers,torch::Tensor output,torch::Tensor status) {
  TORCH_CHECK(selected.is_cuda()&&selected.is_contiguous()&&selected.scalar_type()==torch::kInt64&&selected.dim()==1&&selected.numel()>0&&selected.numel()<=256,"selected int64 H");
  const auto h=selected.numel();
  for(const auto& t:{source_status,invalid,output,status})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.device()==selected.device(),"handoff device/contiguity");
  TORCH_CHECK(source_status.scalar_type()==torch::kInt32&&source_status.numel()==1&&invalid.scalar_type()==torch::kInt32&&invalid.numel()==h&&output.scalar_type()==torch::kInt64&&output.numel()==h&&status.scalar_type()==torch::kInt32&&status.numel()==1,"handoff shape/dtype");
  const float* norm=nullptr;
  if(normalizers.has_value()) {
    const auto& t=*normalizers;TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.device()==selected.device()&&t.scalar_type()==torch::kFloat32&&t.numel()==h,"normalizers float32 H");norm=t.data_ptr<float>();
  }
  c10::cuda::CUDAGuard guard(selected.device());
  publish_shortrow_witness<<<1,128,0,at::cuda::getCurrentCUDAStream(selected.get_device())>>>(selected.data_ptr<int64_t>(),source_status.data_ptr<int32_t>(),invalid.data_ptr<int32_t>(),norm,output.data_ptr<int64_t>(),status.data_ptr<int32_t>(),h);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("publish",&publish);}
