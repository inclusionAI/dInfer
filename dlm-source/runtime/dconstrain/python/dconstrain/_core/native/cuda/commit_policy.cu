// Small policy kernels. No score matrix, DP/backpointer, or Graph ownership.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
using torch::Tensor;

__global__ void progress_kernel(const int64_t* kinds, bool* allowed, int h) {
  __shared__ int last;
  if (!threadIdx.x) last = -1;
  __syncthreads();
  for (int p=threadIdx.x; p<h; p+=blockDim.x)
    if (kinds[p]==1) atomicMax(&last,p);
  __syncthreads();
  for (int p=threadIdx.x; p<h; p+=blockDim.x)
    allowed[p] &= kinds[p]==1 || (kinds[p]==2 && p<last);
}

// LLaDA's existing packet/record ABI is confined to this adapter kernel.
// Refresh normally filters eligible transfers. The optional staging mode also
// writes grammar-selected MASK corrections as editable conditioning tokens.
// Original model probabilities and the existing TP/history transaction remain.
__global__ void llada_refresh_kernel(const int64_t* current, const int64_t* kinds,
    const int64_t* proposal, const int64_t* selected, const int32_t* status,
    int64_t* packet, int64_t* output, int64_t* output_kinds, bool* holes,
    double* record, int count, int h, int mask_kind, const int64_t* control,
    int64_t colon, int64_t zero, int64_t argument_begin, int32_t* refresh_budget,
    bool stage_mask_corrections) {
  // On certificate success, selected/posterior buffers are unpublished.
  if ((control && control[0]!=1) || status[0]!=1 || packet[0]!=0) return;
  if (refresh_budget && refresh_budget[0]<=0) return;
  int p=threadIdx.x, tail=count-h;
  __shared__ int corrections, transfers, remaining, deferred;
  if (!p) { corrections=0; transfers=0; remaining=0; deferred=0; }
  __syncthreads();
  if (p<h) {
    int action=int(record[count+7+3*p]);
    // A typed ARGUMENT_BEGIN is reachable only after the canonical call index.
    // Exact token IDs come from this tokenizer; no value token is globally ignored.
    bool index_only=colon>=0 && p>0 && p+1<h && selected[p-1]==colon &&
        selected[p]==zero && selected[p+1]==argument_begin;
    bool eligible=action==3 || action==5;
    bool staged=stage_mask_corrections && kinds[tail+p]==mask_kind;
    if ((eligible || staged) && selected[p]!=proposal[p] && !index_only)
      atomicAdd(&corrections,1);
    if ((action==3 || action==5) && selected[p]==proposal[p])
      atomicAdd(&deferred,1);
  }
  __syncthreads();
  if (!corrections || !deferred) return;
  if (p<h) {
    int r=count+7+3*p, action=int(record[r]);
    bool transfer=action==3 || action==5;
    if (stage_mask_corrections && kinds[tail+p]==mask_kind && selected[p]!=proposal[p]) {
      // A provisional MASK->editable-token write, with the original low model
      // probability retained in record[r+2]. Unchanged values wait a forward.
      output[tail+p]=selected[p]; output_kinds[tail+p]=1;
      record[r]=3.; transfer=true;
    }
    if (transfer && selected[p]==proposal[p]) {
      output[tail+p]=current[tail+p]; output_kinds[tail+p]=kinds[tail+p];
      record[r]=0.; transfer=false;
    }
    holes[p]=output_kinds[tail+p]==mask_kind;
    if (transfer) atomicAdd(&transfers,1);
    if (holes[p]) atomicAdd(&remaining,1);
  }
  __syncthreads();
  if (!p) {
    packet[1]=transfers; packet[2]=remaining;
    if (refresh_budget) --refresh_budget[0];
  }
}

void vector(const Tensor& t,const Tensor& anchor,torch::ScalarType type,int64_t n) {
  TORCH_CHECK(t.is_cuda() && t.device()==anchor.device() && t.scalar_type()==type &&
      t.is_contiguous() && t.numel()==n,"commit policy tensor geometry");
}
void progress_delete(Tensor kinds,Tensor allowed) {
  int h=kinds.numel();
  vector(kinds,kinds,torch::kInt64,h); vector(allowed,kinds,torch::kBool,h);
  c10::cuda::CUDAGuard guard(kinds.device());
  progress_kernel<<<1,128,0,at::cuda::getCurrentCUDAStream(kinds.get_device())>>>(
      kinds.data_ptr<int64_t>(),allowed.data_ptr<bool>(),h);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void llada_refresh(Tensor current,Tensor kinds,Tensor proposal,Tensor selected,
    Tensor status,Tensor packet,Tensor output,Tensor output_kinds,Tensor holes,
    Tensor record,int64_t mask_kind,c10::optional<Tensor> control,
    int64_t colon,int64_t zero,int64_t argument_begin,c10::optional<Tensor> refresh_budget,
    bool stage_mask_corrections) {
  int count=current.numel(),h=selected.numel();
  TORCH_CHECK(h>0 && h<=128 && count>=h,"commit policy horizon");
  for (auto t:{current,kinds,output,output_kinds}) vector(t,current,torch::kInt64,count);
  for (auto t:{proposal,selected}) vector(t,current,torch::kInt64,h);
  vector(status,current,torch::kInt32,1); vector(packet,current,torch::kInt64,3);
  vector(holes,current,torch::kBool,h); vector(record,current,torch::kFloat64,count+7+3*h);
  if (control) vector(*control,current,torch::kInt64,2);
  if (refresh_budget) vector(*refresh_budget,current,torch::kInt32,1);
  TORCH_CHECK(current.data_ptr()!=output.data_ptr() && kinds.data_ptr()!=output_kinds.data_ptr(),
      "commit policy cannot mutate the source canvas");
  c10::cuda::CUDAGuard guard(current.device());
  llada_refresh_kernel<<<1,128,0,at::cuda::getCurrentCUDAStream(current.get_device())>>>(
      current.data_ptr<int64_t>(),kinds.data_ptr<int64_t>(),proposal.data_ptr<int64_t>(),
      selected.data_ptr<int64_t>(),status.data_ptr<int32_t>(),packet.data_ptr<int64_t>(),
      output.data_ptr<int64_t>(),output_kinds.data_ptr<int64_t>(),holes.data_ptr<bool>(),
      record.data_ptr<double>(),count,h,mask_kind,control?control->data_ptr<int64_t>():nullptr,
      colon,zero,argument_begin,refresh_budget?refresh_budget->data_ptr<int32_t>():nullptr,
      stage_mask_corrections);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("progress_delete", &progress_delete);
  m.def("llada_refresh", &llada_refresh,
      pybind11::arg("current"),pybind11::arg("kinds"),pybind11::arg("proposal"),
      pybind11::arg("selected"),pybind11::arg("status"),pybind11::arg("packet"),
      pybind11::arg("output"),pybind11::arg("output_kinds"),pybind11::arg("holes"),
      pybind11::arg("record"),pybind11::arg("mask_kind"),pybind11::arg("control"),
      pybind11::arg("colon")=-1,pybind11::arg("zero")=-1,pybind11::arg("argument_begin")=-1,
      pybind11::arg("refresh_budget")=pybind11::none(),
      pybind11::arg("stage_mask_corrections")=false);
}
