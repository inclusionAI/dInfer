#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <chrono>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <string_view>
#include "planner_dma_bridge.h"
namespace py=pybind11;
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
using U=uint32_t;
struct ClassData { U groups=0;std::vector<uint8_t> rows;std::vector<U> tids,cids; };
#include "membership_classes.hpp"
struct Layout {
  std::shared_ptr<ClassData> classes;
  FaDecodePlannerDeviceViewV1 view{};
  std::vector<uint8_t> bytes;
  template<class T> void reserve(uint64_t& offset,size_t count){
    const size_t end=(view.logical_bytes+alignof(T)-1)/alignof(T)*alignof(T);
    offset=end;view.logical_bytes=end+count*sizeof(T);
  }
  template<class T> void add(uint64_t& offset,const std::vector<T>& v){
    bytes.resize((bytes.size()+alignof(T)-1)/alignof(T)*alignof(T));
    offset=bytes.size();size_t n=v.size()*sizeof(T);bytes.resize(bytes.size()+n);
    if(n)std::memcpy(bytes.data()+offset,v.data(),n);
  }
};
// Exact membership partition; token IDs retain ascending order. All numeric
// execution and CUDA class/CSR construction remain in the maintained runtime.
std::shared_ptr<Layout> pack(py::array_t<U,py::array::c_style> edges,
 py::array_t<U,py::array::c_style> terminals,
 py::array_t<int64_t,py::array::c_style> tokens,
 py::array_t<int64_t,py::array::c_style> owners,U groups,U cells,U h,U vocab,std::shared_ptr<ClassData> reuse){
 if(edges.ndim()!=2||edges.shape(1)!=3||tokens.size()!=owners.size()||!groups||!cells||!h||h>256)
   throw std::invalid_argument("invalid grouped canvas geometry");
 py::gil_scoped_release release;
 auto out=std::make_shared<Layout>();auto& v=out->view;
 std::shared_ptr<ClassData> cd=reuse;
 if(cd){if(cd->groups!=groups)throw std::invalid_argument("cached membership namespace changed");}
 else cd=build_classes(tokens.data(),owners.data(),tokens.size(),groups,vocab);
 out->classes=cd;auto& rows=cd->rows;auto& tids=cd->tids;auto& cids=cd->cids;
 std::vector<uint8_t> terminal(cells,0);std::vector<U> src,dst,label;
 src.reserve(edges.shape(0));dst.reserve(edges.shape(0));label.reserve(edges.shape(0));
 for(ssize_t i=0;i<terminals.size();++i){U t=terminals.data()[i];if(t>=cells)throw std::invalid_argument("terminal bounds");terminal[t]=1;}
 for(ssize_t i=0;i<edges.shape(0);++i){auto p=edges.data()+i*3;
   if(p[0]>=cells||p[1]>=groups||p[2]>=cells)throw std::invalid_argument("edge bounds");
   src.push_back(p[0]);label.push_back(p[1]);dst.push_back(p[2]);}
 if(tids.empty())throw std::invalid_argument("empty token support");
 out->bytes.reserve(rows.size()+(tids.size()+cids.size()+3*src.size())*sizeof(U)+terminal.size()+32);
 out->add(v.packed_rows_offset,rows);out->add(v.token_ids_offset,tids);out->add(v.token_class_ids_offset,cids);
 out->add(v.application_sources_offset,src);out->add(v.application_targets_offset,dst);out->add(v.application_groups_offset,label);
 out->add(v.terminal_offset,terminal);v.input_bytes=out->bytes.size();
 v.logical_bytes=out->bytes.size();
 out->reserve<int32_t>(v.viability_target_offset,cells);out->reserve<int32_t>(v.viability_source_offset,cells);
 out->reserve<uint8_t>(v.group_support_offset,size_t(h)*groups);
v.packed_row_byte_count=rows.size();v.packed_class_count=rows.size()/((groups+7)/8);
 v.token_id_count=tids.size();v.application_count=src.size();v.cell_count=cells;v.group_count=groups;
 v.horizon=h;v.start_cell=0;v.group_support_count=size_t(h)*groups;
 return out;
}

// Exact application segments, using the maintained planner's ABI and GPU
// binder. No host expansion or separate CUDA kernel implementation here.
std::shared_ptr<Layout> pack_ranges(py::array_t<U,py::array::c_style> ranges,
 py::array_t<U,py::array::c_style> terminals,
 py::array_t<int64_t,py::array::c_style> tokens,
 py::array_t<int64_t,py::array::c_style> owners,U groups,U cells,U h,U vocab,U applications,std::shared_ptr<ClassData> reuse){
 if(ranges.ndim()!=2||ranges.shape(1)!=5||tokens.size()!=owners.size()||!groups||!cells||!h||h>256)
   throw std::invalid_argument("invalid ranged canvas geometry");
 py::gil_scoped_release release;
 auto out=std::make_shared<Layout>();auto& v=out->view;auto cd=reuse;
 if(cd){if(cd->groups!=groups)throw std::invalid_argument("cached membership namespace changed");}
 else cd=build_classes(tokens.data(),owners.data(),tokens.size(),groups,vocab);
 out->classes=cd;std::vector<uint8_t> terminal(cells,0);std::vector<FaDecodeApplicationRangeV1> native;
 native.reserve(ranges.shape(0));uint64_t count=0;
 for(ssize_t i=0;i<terminals.size();++i){U t=terminals.data()[i];if(t>=cells)throw std::invalid_argument("terminal bounds");terminal[t]=1;}
 for(ssize_t i=0;i<ranges.shape(0);++i){const auto* p=ranges.data()+i*5;
   if(!p[1]||p[0]!=count||uint64_t(p[2])+p[1]>cells||uint64_t(p[3])+p[1]>cells||p[4]>=groups)
     throw std::invalid_argument("application range bounds/order");
   count+=p[1];native.push_back({p[0],p[1],p[2],p[3],p[4]});
 }
 if(count!=applications||native.empty()||cd->tids.empty())throw std::invalid_argument("application range count/support");
 out->bytes.reserve(cd->rows.size()+(cd->tids.size()+cd->cids.size())*sizeof(U)+native.size()*sizeof(FaDecodeApplicationRangeV1)+terminal.size()+64);
 out->add(v.packed_rows_offset,cd->rows);out->add(v.token_ids_offset,cd->tids);out->add(v.token_class_ids_offset,cd->cids);
 out->add(v.application_ranges_offset,native);out->add(v.terminal_offset,terminal);v.input_bytes=out->bytes.size();v.logical_bytes=v.input_bytes;
 out->reserve<U>(v.application_sources_offset,applications);out->reserve<U>(v.application_targets_offset,applications);out->reserve<U>(v.application_groups_offset,applications);
 out->reserve<int32_t>(v.viability_target_offset,cells);out->reserve<int32_t>(v.viability_source_offset,cells);out->reserve<uint8_t>(v.group_support_offset,size_t(h)*groups);
 v.packed_row_byte_count=cd->rows.size();v.packed_class_count=cd->rows.size()/((groups+7)/8);v.token_id_count=cd->tids.size();
 v.application_count=applications;v.application_range_count=native.size();v.cell_count=cells;v.group_count=groups;v.horizon=h;v.start_cell=0;v.group_support_count=size_t(h)*groups;
 return out;
}

using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct DeviceScope {
 int previous=0;
 explicit DeviceScope(int device){ck(cudaGetDevice(&previous));ck(cudaSetDevice(device));}
 ~DeviceScope(){cudaSetDevice(previous);}
};
// A slot is reusable only after both all host owners and all GPU consumers
// have released it. Destruction synchronizes only at explicit pool shutdown.
struct Buffer {
 mutable std::mutex mutex;
 void* pinned=nullptr;void* device=nullptr;int32_t* viability=nullptr;
 size_t input_capacity=0,device_capacity=0;int ordinal=0;bool quarantined=false;
 cudaEvent_t ready=nullptr;std::unordered_map<uintptr_t,cudaEvent_t> consumed;
 explicit Buffer(int d):ordinal(d){}
 bool available()const{
  std::lock_guard<std::mutex> lock(mutex);
  if(quarantined)return false;
  if(ready&&cudaEventQuery(ready)!=cudaSuccess)return false;
  for(auto e:consumed)if(cudaEventQuery(e.second)!=cudaSuccess)return false;
  return true;
 }
 ~Buffer(){DeviceScope scope(ordinal);
  if(quarantined)cudaDeviceSynchronize();
  if(ready){cudaEventSynchronize(ready);cudaEventDestroy(ready);}
  for(auto e:consumed){cudaEventSynchronize(e.second);cudaEventDestroy(e.second);}
  if(device)cudaFree(device);if(pinned)cudaFreeHost(pinned);if(viability)cudaFreeHost(viability);
 }
};
struct Publication {
 FaDecodePlannerDmaBridgeV1 bridge{};FaDecodePlannerDeviceViewV1 view{};
 std::shared_ptr<Buffer> buffer;bool active=false,applications_bound=false;uintptr_t active_stream=0;
 double allocation_ms=0,host_copy_ms=0,enqueue_ms=0;bool pool_hit=false;
 size_t pool_payload_bytes=0,pool_slots=0;
 explicit Publication(std::shared_ptr<Buffer> b):buffer(std::move(b)){
  bridge={13,this,wait,record,record,no_sampling,no_weighted};
 }
 static int wait(void* ctx,uintptr_t s,FaDecodePlannerDeviceViewV1* out,FaDecodePlannerBindApplicationsV1 bind){
  auto& p=*static_cast<Publication*>(ctx);std::lock_guard<std::mutex> lock(p.buffer->mutex);
  if(!out)return 9;if(p.active)return 11;int d=-1;if(cudaGetDevice(&d)!=cudaSuccess||d!=p.buffer->ordinal)return 9;
  if(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(s),p.buffer->ready,0)!=cudaSuccess)return 9;
  for(auto e:p.buffer->consumed)if(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(s),e.second,0)!=cudaSuccess)return 8;
  if(!p.applications_bound&&p.view.application_range_count){
   if(!bind)return 9;
   if(bind(&p.view,s)!=0){p.buffer->quarantined=true;return 9;}
   p.applications_bound=true;
  }
  p.active=true;p.active_stream=s;*out=p.view;return 5;
 }
 static int record(void* ctx,uintptr_t s){
  auto& p=*static_cast<Publication*>(ctx);std::lock_guard<std::mutex> lock(p.buffer->mutex);
  if(!p.active||p.active_stream!=s)return 8;
  cudaEvent_t e=nullptr;auto it=p.buffer->consumed.find(s);
  if(it==p.buffer->consumed.end()){
   if(cudaEventCreateWithFlags(&e,cudaEventDisableTiming)!=cudaSuccess)return 9;p.buffer->consumed.emplace(s,e);
  }else e=it->second;
  if(cudaEventRecord(e,reinterpret_cast<cudaStream_t>(s))!=cudaSuccess)return 9;
  p.active=false;return 5;
 }
 static int no_sampling(void*,FaDecodePlannerSamplingSchemaV1*){return 9;}
 static int no_weighted(void*,FaDecodePlannerWeightedMetadataV1*){return 9;}
 py::capsule capsule(){auto* owner=new std::shared_ptr<Publication>(self.lock());
   py::capsule cap(&bridge,FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE,[](PyObject* c){delete static_cast<std::shared_ptr<Publication>*>(PyCapsule_GetContext(c));});
   PyCapsule_SetContext(cap.ptr(),owner);return cap;
 }
 std::weak_ptr<Publication> self;
};
struct PublicationPool {
 int ordinal=0;cudaStream_t stream=nullptr;std::mutex mutex;
 std::vector<std::shared_ptr<Buffer>> buffers;size_t bytes=0;
 static constexpr size_t limit=size_t(2)<<30;
 explicit PublicationPool(int device):ordinal(device){
  DeviceScope scope(ordinal);int supported=0;ck(cudaDeviceGetAttribute(&supported,cudaDevAttrMemoryPoolsSupported,ordinal));
  if(!supported)throw std::runtime_error("stream-ordered CUDA allocation unsupported");
  ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
 }
 std::shared_ptr<Publication> publish(std::shared_ptr<Layout> layout){
  std::lock_guard<std::mutex> lock(mutex);DeviceScope scope(ordinal);auto begin=Clock::now();
  std::shared_ptr<Buffer> slot;
  for(const auto& candidate:buffers)if(candidate.use_count()==1&&candidate->available()
      &&candidate->input_capacity>=layout->view.input_bytes&&candidate->device_capacity>=layout->view.logical_bytes){
   if(!slot||candidate->device_capacity<slot->device_capacity)slot=candidate;
  }
  const bool hit=bool(slot);
  if(!slot){
   // One size class per growth. No cudaFree, event synchronize or pinned free
   // occurs during a canvas publication or retirement.
   auto round=[](size_t n){size_t v=4096;while(v<n)v*=2;return v;};
   size_t input=round(layout->view.input_bytes),device=round(layout->view.logical_bytes);
   if(buffers.size()>=32||input+device>limit-bytes)throw std::runtime_error("stack publication pool budget exceeded");
   slot=std::make_shared<Buffer>(ordinal);
   ck(cudaMallocHost(&slot->pinned,input));slot->input_capacity=input;
   ck(cudaMallocAsync(&slot->device,device,stream));slot->device_capacity=device;
   ck(cudaMallocHost(reinterpret_cast<void**>(&slot->viability),sizeof(int32_t)));
   ck(cudaEventCreateWithFlags(&slot->ready,cudaEventDisableTiming));
   // Register ownership before enqueueing: failure keeps the backing alive.
   buffers.push_back(slot);bytes+=input+device;
  }
  auto result=std::make_shared<Publication>(slot);result->self=result;result->view=layout->view;
  result->allocation_ms=elapsed(begin);result->pool_hit=hit;result->pool_payload_bytes=bytes;result->pool_slots=buffers.size();
  begin=Clock::now();std::memcpy(slot->pinned,layout->bytes.data(),layout->view.input_bytes);*slot->viability=0;
  result->host_copy_ms=elapsed(begin);
  result->view.device_address=reinterpret_cast<uintptr_t>(slot->device);
  result->view.pinned_viability_address=reinterpret_cast<uintptr_t>(slot->viability);
  begin=Clock::now();ck(cudaMemcpyAsync(slot->device,slot->pinned,layout->view.input_bytes,cudaMemcpyHostToDevice,stream));
  ck(cudaEventRecord(slot->ready,stream));result->enqueue_ms=elapsed(begin);
  return result;
 }
 ~PublicationPool(){DeviceScope scope(ordinal);if(stream)cudaStreamSynchronize(stream);buffers.clear();if(stream)cudaStreamDestroy(stream);}
};
PYBIND11_MODULE(stack_bridge,m){
 py::class_<ClassData,std::shared_ptr<ClassData>>(m,"ClassData");
 py::class_<Layout,std::shared_ptr<Layout>>(m,"Layout").def_readonly("classes",&Layout::classes).def_property_readonly("info",[](Layout& p){py::dict d;auto& v=p.view;
 d["cells"]=v.cell_count;d["edges"]=v.application_count;d["groups"]=v.group_count;d["classes"]=v.packed_class_count;d["tokens"]=v.token_id_count;d["bytes"]=v.logical_bytes;d["input_bytes"]=v.input_bytes;d["ranges"]=v.application_range_count;return d;});
 m.def("pack",&pack,py::arg("edges"),py::arg("terminals"),py::arg("tokens"),py::arg("owners"),py::arg("groups"),py::arg("cells"),py::arg("h"),py::arg("vocab"),py::arg("reuse")=nullptr);
 m.def("pack_ranges",&pack_ranges,py::arg("ranges"),py::arg("terminals"),py::arg("tokens"),py::arg("owners"),py::arg("groups"),py::arg("cells"),py::arg("h"),py::arg("vocab"),py::arg("applications"),py::arg("reuse")=nullptr);
 py::class_<Publication,std::shared_ptr<Publication>>(m,"Publication")
 .def_property_readonly("capsule",&Publication::capsule)
 .def_property_readonly("info",[](Publication& p){py::dict d;
 d["allocation_ms"]=p.allocation_ms;d["host_copy_ms"]=p.host_copy_ms;d["enqueue_ms"]=p.enqueue_ms;d["pool_hit"]=p.pool_hit;d["pool_payload_bytes"]=p.pool_payload_bytes;d["pool_slots"]=p.pool_slots;d["device_address"]=p.view.device_address;return d;});
 py::class_<PublicationPool,std::shared_ptr<PublicationPool>>(m,"PublicationPool")
 .def(py::init<int>(),py::call_guard<py::gil_scoped_release>())
 .def("publish",&PublicationPool::publish,py::call_guard<py::gil_scoped_release>());

}
