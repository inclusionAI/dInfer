#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
using torch::Tensor;

// Transform speculative native actions only. The existing certificate and TP
// commit remain the authority; neither source canvas nor history is written.
__global__ void compact_kernel(const int64_t* source,const int64_t* source_kind,
 const bool* source_origin,int64_t* candidate,int64_t* kinds,bool* holes,
 bool* candidate_origin,int64_t* packet,int64_t* summary,
 int count,int tail,int64_t mask,int64_t del,int64_t split,int64_t editable,int64_t active){
 __shared__ int64_t tape[128],old_kind[128];
 int i=threadIdx.x;
 if(i<count){tape[i]=candidate[i];old_kind[i]=kinds[i];}
 __syncthreads();if(i)return;
 int deleted=0,inserted=0;bool protected_move=false;int out=0;
 for(int p=0;p<count;++p){
  int64_t action=tape[p];bool writable=source_kind[p]==editable||source_kind[p]==active;
  if(p<tail){candidate[p]=source[p];kinds[p]=source_kind[p];candidate_origin[p]=source_origin[p];++out;continue;}
  if((action==del||action==split)&&!writable)protected_move=true;
  if(action==del){++deleted;continue;}
  if(action==split){
   ++inserted;
   if(out<count){candidate[out]=mask;kinds[out]=active;candidate_origin[out]=false;}++out;
   action=source[p];
  }
  if(!writable&&out!=p)protected_move=true;
  if(out<count){candidate[out]=action;kinds[out]=tape[p]==split?source_kind[p]:old_kind[p];candidate_origin[out]=source_origin[p];}
  ++out;
 }
 for(int p=out;p<count;++p){candidate[p]=mask;kinds[p]=active;candidate_origin[p]=false;}
 int remaining=0;
 for(int p=tail;p<count;++p){holes[p-tail]=kinds[p]==active;remaining+=holes[p-tail];}
 // Bit 1 meant an unprocessed structural tape. It is now a canonical canvas.
 // Preserve top-k/finite, anti-loop, terminal and capacity fallback reasons.
 packet[0]=(packet[0]&~int64_t(2))|(protected_move?1:0);packet[2]=remaining;
 summary[0]=deleted;summary[1]=inserted;summary[2]=protected_move;
}

__global__ void finish_kernel(const bool* source_origin,bool* candidate_origin,
 const int64_t* summary,const int64_t* control,int64_t* native_control,int64_t* counters,int count,const int64_t* weighted_deletes){
 bool accepted=control[0]==0&&control[1]==1;
 if(!accepted&&!(weighted_deletes&&control[0]==1&&weighted_deletes[0]>0))for(int p=threadIdx.x;p<count;p+=blockDim.x)candidate_origin[p]=source_origin[p];
 if(threadIdx.x)return;
 int64_t d=summary[0],s=summary[1];native_control[0]=accepted&&(d||s)?1:0;native_control[1]=0;if(!(d||s))return;
 ++counters[0];counters[1]+=d;counters[2]+=s;counters[3]+=accepted;
 counters[4]+=accepted?d:0;counters[5]+=accepted?s:0;
 counters[6]+=!accepted;counters[7]+=accepted?0:d;counters[8]+=accepted?0:s;
 counters[9]+=summary[2]!=0;
}

void vector(const Tensor& t,const Tensor& anchor,torch::ScalarType dtype,int64_t n){
 TORCH_CHECK(t.is_cuda()&&t.device()==anchor.device()&&t.scalar_type()==dtype&&t.is_contiguous()&&t.numel()==n,"structural tensor geometry changed");
}
void compact(Tensor source,Tensor source_kind,Tensor source_origin,Tensor candidate,Tensor kinds,Tensor holes,
 Tensor candidate_origin,Tensor packet,Tensor summary,int64_t tail,int64_t mask,int64_t del,int64_t split,int64_t editable,int64_t active){
 int64_t n=source.numel();TORCH_CHECK(source.dim()==1&&n<=128&&tail>=0&&tail<n,"structural canvas capacity");
 for(auto t:{source,source_kind,candidate,kinds})vector(t,source,torch::kInt64,n);
 for(auto t:{source_origin,candidate_origin})vector(t,source,torch::kBool,n);
 vector(holes,source,torch::kBool,n-tail);vector(packet,source,torch::kInt64,3);vector(summary,source,torch::kInt64,3);
 TORCH_CHECK(source.data_ptr()!=candidate.data_ptr()&&source_kind.data_ptr()!=kinds.data_ptr()&&source_origin.data_ptr()!=candidate_origin.data_ptr(),"structural speculation aliases source");
 c10::cuda::CUDAGuard guard(source.device());auto stream=at::cuda::getCurrentCUDAStream(source.get_device());
 compact_kernel<<<1,128,0,stream>>>(source.data_ptr<int64_t>(),source_kind.data_ptr<int64_t>(),source_origin.data_ptr<bool>(),candidate.data_ptr<int64_t>(),kinds.data_ptr<int64_t>(),holes.data_ptr<bool>(),candidate_origin.data_ptr<bool>(),packet.data_ptr<int64_t>(),summary.data_ptr<int64_t>(),n,tail,mask,del,split,editable,active);C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void finish(Tensor source_origin,Tensor candidate_origin,Tensor summary,Tensor control,Tensor native_control,Tensor counters,c10::optional<Tensor> weighted_deletes=c10::nullopt){
 vector(source_origin,source_origin,torch::kBool,source_origin.numel());vector(candidate_origin,source_origin,torch::kBool,source_origin.numel());
 vector(summary,source_origin,torch::kInt64,3);vector(control,source_origin,torch::kInt64,2);vector(native_control,source_origin,torch::kInt64,2);vector(counters,source_origin,torch::kInt64,10);
 c10::cuda::CUDAGuard guard(source_origin.device());auto stream=at::cuda::getCurrentCUDAStream(source_origin.get_device());
 if(weighted_deletes)vector(*weighted_deletes,source_origin,torch::kInt64,1);
 finish_kernel<<<1,128,0,stream>>>(source_origin.data_ptr<bool>(),candidate_origin.data_ptr<bool>(),summary.data_ptr<int64_t>(),control.data_ptr<int64_t>(),native_control.data_ptr<int64_t>(),counters.data_ptr<int64_t>(),source_origin.numel(),weighted_deletes?weighted_deletes->data_ptr<int64_t>():nullptr);C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// A weighted witness containing DELETE commits ONLY those structural actions,
// as in the historical DINGO controller. The ordinary transfer kernel skips
// this already constructed candidate; the original weighted receipt is kept.
__global__ void weighted_delete_kernel(const int64_t* source,const int64_t* kinds,const bool* origin,
 const int64_t* selected,int32_t* status,int64_t* packet,int64_t* candidate,int64_t* candidate_kinds,
 bool* holes,bool* candidate_origin,double* record,int64_t* snapshot,const int64_t* history,
 int history_size,int capacity,int count,int tail,int64_t mask,int64_t del,int64_t editable,int64_t active,
 const int64_t* control,int64_t* transfer_control,int64_t* deleted){
 if(threadIdx.x)return;
 transfer_control[0]=control[0];transfer_control[1]=control[1];deleted[0]=0;
 if(control[0]!=1||status[0]!=1)return;
 int h=count-tail,n=0;
 for(int p=0;p<h;++p)if(selected[p]==del){
  if(kinds[tail+p]!=editable&&kinds[tail+p]!=active){status[0]=-4;packet[0]=64;return;}
  ++n;
 }
 if(!n)return;
 bool repeated=false;
 for(int r=0;r<history_size;++r){bool equal=true;for(int p=0;p<count;++p)equal&=source[p]==history[r*(count+2*h)+p];repeated|=equal;}
 int out=0,remaining=0;
 for(int p=0;p<count;++p){
  snapshot[p]=source[p];record[p]=double(source[p]);
  bool remove=p>=tail&&selected[p-tail]==del;
  if(p>=tail){int r=count+7+3*(p-tail);record[r]=remove?(kinds[p]==active?3.:5.):0.;record[r+1]=remove?double(del):double(source[p]);record[r+2]=0.;}
  if(remove)continue;
  candidate[out]=source[p];candidate_kinds[out]=kinds[p];candidate_origin[out]=origin[p];++out;
 }
 for(int p=out;p<count;++p){candidate[p]=mask;candidate_kinds[p]=active;candidate_origin[p]=false;}
 for(int p=tail;p<count;++p){holes[p-tail]=candidate_kinds[p]==active;remaining+=holes[p-tail];}
 packet[0]=(repeated?4:0)|(history_size==capacity?16:0);packet[1]=n;packet[2]=remaining;
 deleted[0]=n;transfer_control[0]=0;
}
void weighted_delete(Tensor source,Tensor kinds,Tensor origin,Tensor selected,Tensor status,Tensor packet,
 Tensor candidate,Tensor candidate_kinds,Tensor holes,Tensor candidate_origin,Tensor record,Tensor snapshot,
 Tensor history,int64_t history_size,int64_t tail,int64_t mask,int64_t del,int64_t editable,int64_t active,
 Tensor control,Tensor transfer_control,Tensor deleted){
 int64_t n=source.numel(),h=n-tail;TORCH_CHECK(n<=128&&h>0&&tail>=0&&history.dim()==2&&history.size(1)==n+2*h&&history_size>=0&&history_size<=history.size(0),"weighted DELETE geometry");
 for(auto t:{source,kinds,candidate,candidate_kinds,snapshot})vector(t,source,torch::kInt64,n);
 for(auto t:{origin,candidate_origin})vector(t,source,torch::kBool,n);
 vector(selected,source,torch::kInt64,h);vector(holes,source,torch::kBool,h);vector(status,source,torch::kInt32,1);
 vector(packet,source,torch::kInt64,3);vector(record,source,torch::kFloat64,n+7+3*h);
 vector(history,source,torch::kInt64,history.numel());vector(control,source,torch::kInt64,2);vector(transfer_control,source,torch::kInt64,2);vector(deleted,source,torch::kInt64,1);
 TORCH_CHECK(source.data_ptr()!=candidate.data_ptr()&&origin.data_ptr()!=candidate_origin.data_ptr()&&control.data_ptr()!=transfer_control.data_ptr(),"weighted DELETE aliases source");
 c10::cuda::CUDAGuard guard(source.device());auto stream=at::cuda::getCurrentCUDAStream(source.get_device());
 weighted_delete_kernel<<<1,1,0,stream>>>(source.data_ptr<int64_t>(),kinds.data_ptr<int64_t>(),origin.data_ptr<bool>(),selected.data_ptr<int64_t>(),status.data_ptr<int>(),packet.data_ptr<int64_t>(),candidate.data_ptr<int64_t>(),candidate_kinds.data_ptr<int64_t>(),holes.data_ptr<bool>(),candidate_origin.data_ptr<bool>(),record.data_ptr<double>(),snapshot.data_ptr<int64_t>(),history.data_ptr<int64_t>(),history_size,history.size(0),n,tail,mask,del,editable,active,control.data_ptr<int64_t>(),transfer_control.data_ptr<int64_t>(),deleted.data_ptr<int64_t>());C10_CUDA_KERNEL_LAUNCH_CHECK();
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("compact",&compact);m.def("weighted_delete",&weighted_delete);m.def("finish",&finish,pybind11::arg("source_origin"),pybind11::arg("candidate_origin"),pybind11::arg("summary"),pybind11::arg("control"),pybind11::arg("native_control"),pybind11::arg("counters"),pybind11::arg("weighted_deletes")=pybind11::none());}
