#include "planner_dma.hpp"

#include <chrono>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>

namespace fa_decode::planner_dma {
namespace {

using Clock = std::chrono::steady_clock;
using CudaError = int;
using CudaStream = void*;
using CudaEvent = void*;

constexpr CudaError kCudaSuccess = 0;
constexpr CudaError kCudaErrorNotReady = 600;
constexpr unsigned kCudaStreamNonBlocking = 1;
constexpr unsigned kCudaEventDefault = 0;
constexpr unsigned kCudaEventDisableTiming = 2;
constexpr int kCudaMemcpyHostToDevice = 1;
constexpr int kCudaMemcpyDeviceToHost = 2;

std::uint64_t Nanoseconds(Clock::duration duration) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count());
}

bool PlannerTerminal(planner_service::TicketStatus status) {
  using planner_service::TicketStatus;
  return status == TicketStatus::kReady || status == TicketStatus::kOversize ||
         status == TicketStatus::kCanceled || status == TicketStatus::kError ||
         status == TicketStatus::kClosed || status == TicketStatus::kStale;
}

struct PendingReplay {
  std::shared_ptr<PersistentPlannerDmaService> service;
  planner_service::TicketKey key;
};

thread_local PendingReplay g_pending_replay;

}  // namespace

struct PersistentPlannerDmaService::CudaRuntime {
  using HostAlloc = CudaError (*)(void**, std::size_t, unsigned);
  using FreeHost = CudaError (*)(void*);
  using Malloc = CudaError (*)(void**, std::size_t);
  using Free = CudaError (*)(void*);
  using StreamCreateWithPriority = CudaError (*)(CudaStream*, unsigned, int);
  using StreamDestroy = CudaError (*)(CudaStream);
  using StreamSynchronize = CudaError (*)(CudaStream);
  using DeviceSynchronize = CudaError (*)();
  using GetDevice = CudaError (*)(int*);
  using SetDevice = CudaError (*)(int);
  using DeviceGetStreamPriorityRange = CudaError (*)(int*, int*);
  using EventCreateWithFlags = CudaError (*)(CudaEvent*, unsigned);
  using EventDestroy = CudaError (*)(CudaEvent);
  using EventRecord = CudaError (*)(CudaEvent, CudaStream);
  using EventQuery = CudaError (*)(CudaEvent);
  using EventSynchronize = CudaError (*)(CudaEvent);
  using EventElapsedTime = CudaError (*)(float*, CudaEvent, CudaEvent);
  using MemcpyAsync = CudaError (*)(void*, const void*, std::size_t, int,
                                    CudaStream);
  using Memcpy = CudaError (*)(void*, const void*, std::size_t, int);
  using StreamWaitEvent = CudaError (*)(CudaStream, CudaEvent, unsigned);
  using GetErrorString = const char* (*)(CudaError);

  void* library = nullptr;
  HostAlloc host_alloc = nullptr;
  FreeHost free_host = nullptr;
  Malloc malloc = nullptr;
  Free free = nullptr;
  StreamCreateWithPriority stream_create_with_priority = nullptr;
  StreamDestroy stream_destroy = nullptr;
  StreamSynchronize stream_synchronize = nullptr;
  DeviceSynchronize device_synchronize = nullptr;
  GetDevice get_device = nullptr;
  SetDevice set_device = nullptr;
  DeviceGetStreamPriorityRange device_get_stream_priority_range = nullptr;
  EventCreateWithFlags event_create_with_flags = nullptr;
  EventDestroy event_destroy = nullptr;
  EventRecord event_record = nullptr;
  EventQuery event_query = nullptr;
  EventSynchronize event_synchronize = nullptr;
  EventElapsedTime event_elapsed_time = nullptr;
  MemcpyAsync memcpy_async = nullptr;
  Memcpy memcpy = nullptr;
  StreamWaitEvent stream_wait_event = nullptr;
  GetErrorString get_error_string = nullptr;
  CudaStream stream = nullptr;
  int device = 0;

  template <typename T>
  T Symbol(const char* name) {
    void* symbol = dlsym(library, name);
    if (symbol == nullptr)
      throw std::runtime_error(std::string("missing CUDA runtime symbol: ") +
                               name);
    return reinterpret_cast<T>(symbol);
  }

  CudaRuntime() {
    constexpr const char* candidates[] = {"libcudart.so", "libcudart.so.12",
                                          "libcudart.so.11.0"};
    for (const char* candidate : candidates) {
      library = dlopen(candidate, RTLD_NOW | RTLD_LOCAL);
      if (library != nullptr) break;
    }
    if (library == nullptr)
      throw std::runtime_error("CUDA runtime is unavailable");
    try {
      host_alloc = Symbol<HostAlloc>("cudaHostAlloc");
      free_host = Symbol<FreeHost>("cudaFreeHost");
      malloc = Symbol<Malloc>("cudaMalloc");
      free = Symbol<Free>("cudaFree");
      stream_create_with_priority =
          Symbol<StreamCreateWithPriority>("cudaStreamCreateWithPriority");
      stream_destroy = Symbol<StreamDestroy>("cudaStreamDestroy");
      stream_synchronize =
          Symbol<StreamSynchronize>("cudaStreamSynchronize");
      device_synchronize = Symbol<DeviceSynchronize>("cudaDeviceSynchronize");
      get_device = Symbol<GetDevice>("cudaGetDevice");
      set_device = Symbol<SetDevice>("cudaSetDevice");
      device_get_stream_priority_range = Symbol<DeviceGetStreamPriorityRange>(
          "cudaDeviceGetStreamPriorityRange");
      event_create_with_flags =
          Symbol<EventCreateWithFlags>("cudaEventCreateWithFlags");
      event_destroy = Symbol<EventDestroy>("cudaEventDestroy");
      event_record = Symbol<EventRecord>("cudaEventRecord");
      event_query = Symbol<EventQuery>("cudaEventQuery");
      event_synchronize = Symbol<EventSynchronize>("cudaEventSynchronize");
      event_elapsed_time = Symbol<EventElapsedTime>("cudaEventElapsedTime");
      memcpy_async = Symbol<MemcpyAsync>("cudaMemcpyAsync");
      memcpy = Symbol<Memcpy>("cudaMemcpy");
      stream_wait_event = Symbol<StreamWaitEvent>("cudaStreamWaitEvent");
      get_error_string = Symbol<GetErrorString>("cudaGetErrorString");
      int least_priority = 0;
      int greatest_priority = 0;
      Check(get_device(&device), "query current CUDA device");
      Check(device_get_stream_priority_range(&least_priority,
                                             &greatest_priority),
            "query stream priority");
      Check(stream_create_with_priority(&stream, kCudaStreamNonBlocking,
                                        least_priority),
            "create low-priority DMA stream");
    } catch (...) {
      if (stream != nullptr) stream_destroy(stream);
      dlclose(library);
      library = nullptr;
      throw;
    }
  }

  ~CudaRuntime() {
    if (stream != nullptr) stream_destroy(stream);
    if (library != nullptr) dlclose(library);
  }

  void Check(CudaError error, const char* operation) const {
    if (error == kCudaSuccess) return;
    const char* detail =
        get_error_string == nullptr ? nullptr : get_error_string(error);
    throw std::runtime_error(std::string(operation) + " failed: " +
                             (detail == nullptr ? "unknown CUDA error"
                                                : detail));
  }
};

struct PersistentPlannerDmaService::Slot {
  std::atomic<DmaStatus> status{DmaStatus::kFree};
  std::atomic<bool> cancel_requested{false};
  planner_service::TicketKey key;
  void* host_data = nullptr;
  void* pinned_viability = nullptr;
  void* device_data = nullptr;
  std::size_t capacity_bytes = 0;
  // Failed frees retain ownership for Close; newly published slabs stay valid.
  std::vector<std::pair<void*, void*>> retired_allocations;
  CudaEvent copy_start = nullptr;
  CudaEvent bind_start = nullptr, bind_complete = nullptr;
  CudaEvent copy_complete = nullptr;
  CudaEvent consumption_complete = nullptr;
  planner_service::NativeTransferLayout layout;
  std::uint64_t notify_nanoseconds = 0;
  std::uint64_t ready_to_event_nanoseconds = 0;
  std::uint32_t copy_count = 0;
  std::uint32_t error_code = 0;
  float h2d_milliseconds = 0.0F;
  bool transfer_lease = false;
  bool transfer_attached = false;
  bool dispatcher_active = false;
  bool copy_in_flight = false;
  bool copy_event_recorded = false;
  bool published_to_model = false;
  bool applications_bound = false;
  std::uint32_t application_bind_count = 0;
  std::uintptr_t consumer_stream = 0;
  bool consumption_recorded = false;
};

PersistentPlannerDmaService::PersistentPlannerDmaService(
    std::shared_ptr<planner_service::PersistentPlannerService> planner,
    std::size_t slot_bytes, bool enable_component_timing)
    : planner_(std::move(planner)),
      cuda_(std::make_unique<CudaRuntime>()),
      slot_bytes_(slot_bytes),
      maximum_slot_bytes_(slot_bytes),
      component_timing_enabled_(enable_component_timing) {
  if (!planner_ || planner_->closed() || slot_bytes_ == 0 ||
      (!planner_->capacities().elastic_topology &&
       slot_bytes_ > 1024U * 1024U * 1024U))
    throw std::invalid_argument("invalid planner DMA service capacity");
  slots_.reserve(planner_->capacities().ring_capacity);
  try {
    for (std::size_t index = 0; index < planner_->capacities().ring_capacity;
         ++index) {
      auto slot = std::make_unique<Slot>();
      try {
        cuda_->Check(cuda_->host_alloc(&slot->host_data, slot_bytes_, 0),
                     "allocate pinned planner slab");
        // Graph/control result addresses remain stable across slab growth.
        cuda_->Check(cuda_->host_alloc(&slot->pinned_viability,
                                      sizeof(std::int32_t), 0),
                     "allocate pinned planner result");
        slot->capacity_bytes = slot_bytes_;
        cuda_->Check(cuda_->malloc(&slot->device_data, slot_bytes_),
                     "allocate device planner slab");
        if (component_timing_enabled_) {
          cuda_->Check(cuda_->event_create_with_flags(&slot->copy_start,
                                                      kCudaEventDefault),
                       "create DMA timing start event");
          cuda_->Check(cuda_->event_create_with_flags(&slot->bind_start, kCudaEventDefault), "create bind timing start");
          cuda_->Check(cuda_->event_create_with_flags(&slot->bind_complete, kCudaEventDefault), "create bind timing end");
        }
        cuda_->Check(cuda_->event_create_with_flags(&slot->copy_complete,
                                                    component_timing_enabled_
                                                        ? kCudaEventDefault
                                                        : kCudaEventDisableTiming),
                     "create DMA completion event");
        cuda_->Check(cuda_->event_create_with_flags(&slot->consumption_complete,
                                                    kCudaEventDisableTiming),
                     "create consumption completion event");
        const auto status = planner_->ConfigureTransferSlot(
            static_cast<std::uint32_t>(index),
            static_cast<std::uint8_t*>(slot->host_data), slot_bytes_,
            [this, target = slot.get()](std::uint64_t request_identity,
                std::uint64_t generation, std::size_t required,
                std::uint8_t** data, std::size_t* capacity) {
              return GrowTransfer(target, request_identity, generation,
                                  required, data, capacity);
            });
        if (status != planner_service::TicketStatus::kFree)
          throw std::runtime_error("planner transfer slot is unavailable");
        slot->transfer_attached = true;
      } catch (...) {
        if (slot->transfer_attached)
          planner_->UnconfigureTransferSlot(
              static_cast<std::uint32_t>(index),
              static_cast<std::uint8_t*>(slot->host_data));
        if (slot->consumption_complete != nullptr)
          cuda_->event_destroy(slot->consumption_complete);
        if (slot->copy_complete != nullptr)
          cuda_->event_destroy(slot->copy_complete);
        if (slot->copy_start != nullptr) cuda_->event_destroy(slot->copy_start);
        if (slot->bind_start != nullptr) cuda_->event_destroy(slot->bind_start);
        if (slot->bind_complete != nullptr) cuda_->event_destroy(slot->bind_complete);
        if (slot->device_data != nullptr) cuda_->free(slot->device_data);
        if (slot->pinned_viability != nullptr) cuda_->free_host(slot->pinned_viability);
        if (slot->host_data != nullptr) cuda_->free_host(slot->host_data);
        throw;
      }
      slots_.push_back(std::move(slot));
    }
  } catch (...) {
    for (std::size_t index = 0; index < slots_.size(); ++index) {
      Slot& slot = *slots_[index];
      planner_->UnconfigureTransferSlot(
          static_cast<std::uint32_t>(index),
          static_cast<std::uint8_t*>(slot.host_data));
      if (slot.consumption_complete != nullptr)
        cuda_->event_destroy(slot.consumption_complete);
      if (slot.copy_complete != nullptr)
        cuda_->event_destroy(slot.copy_complete);
      if (slot.copy_start != nullptr) cuda_->event_destroy(slot.copy_start);
      if (slot.bind_start != nullptr) cuda_->event_destroy(slot.bind_start);
      if (slot.bind_complete != nullptr) cuda_->event_destroy(slot.bind_complete);
      if (slot.device_data != nullptr) cuda_->free(slot.device_data);
      if (slot.pinned_viability != nullptr) cuda_->free_host(slot.pinned_viability);
      if (slot.host_data != nullptr) cuda_->free_host(slot.host_data);
    }
    throw;
  }
  dispatcher_ = std::thread(&PersistentPlannerDmaService::DispatcherMain, this);
}

PersistentPlannerDmaService::~PersistentPlannerDmaService() {
  if (Close() != DmaStatus::kClosed) {
    // A failed CUDA fence cannot authorize freeing queued-copy/model storage.
    // Explicit Close reports the error and can retry. At final destruction,
    // retain the CUDA runtime, events and raw allocations for process teardown.
    cuda_.release();
  }
}

bool PersistentPlannerDmaService::Matches(
    const Slot& slot, const planner_service::TicketKey& key) const {
  return key.slot < slots_.size() && slot.key.slot == key.slot &&
         slot.key.request_identity == key.request_identity &&
         slot.key.generation == key.generation;
}

DmaDescriptor PersistentPlannerDmaService::Describe(const Slot& slot) const {
  // A diagnostic snapshot is retained before Release invalidates the key.
  // Release-only timing left every such H2D observation at its initial zero.
  // Query existing events only in opt-in timing mode; never synchronize.
  float h2d_ms = slot.h2d_milliseconds;
  if (slot.copy_start && slot.copy_count &&
      cuda_->event_query(slot.copy_complete) == kCudaSuccess)
    cuda_->event_elapsed_time(&h2d_ms, slot.copy_start, slot.copy_complete);
  float bind_ms = -1.0F;
  if (slot.bind_complete && slot.application_bind_count &&
      cuda_->event_query(slot.bind_complete) == kCudaSuccess)
    cuda_->event_elapsed_time(&bind_ms, slot.bind_start, slot.bind_complete);
  return {slot.status.load(std::memory_order_acquire),
          slot.key,
          slot.notify_nanoseconds,
          slot.ready_to_event_nanoseconds,
          slot.layout.logical_bytes,
          slot.layout.input_bytes,
          reinterpret_cast<std::uint64_t>(slot.device_data),
          slot.copy_count,
          slot.error_code,
          h2d_ms,
          slot.application_bind_count, bind_ms};
}

DmaStatus PersistentPlannerDmaService::Stage(
    const planner_service::TicketKey& key) {
  if (key.slot >= slots_.size()) return DmaStatus::kStale;
  const auto planner_status = planner_->Poll(key).status;
  if (planner_status != planner_service::TicketStatus::kReserved)
    return planner_status == planner_service::TicketStatus::kOversize
               ? DmaStatus::kOversize
               : DmaStatus::kError;
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_.load(std::memory_order_acquire)) return DmaStatus::kClosed;
  Slot& slot = *slots_[key.slot];
  if (slot.status.load(std::memory_order_acquire) != DmaStatus::kFree)
    return DmaStatus::kBusy;
  slot.key = key;
  slot.cancel_requested.store(false, std::memory_order_release);
  slot.layout = {};
  slot.notify_nanoseconds = 0;
  slot.ready_to_event_nanoseconds = 0;
  slot.copy_count = 0;
  slot.error_code = 0;
  slot.h2d_milliseconds = 0.0F;
  // The slot-exclusive result scalar also carries the next Boolean epoch
  // between rounds. A new ticket never inherits the prior request's range.
  *static_cast<std::int32_t*>(slot.pinned_viability) = 0;
  slot.transfer_lease = false;
  slot.dispatcher_active = false;
  slot.copy_in_flight = false;
  slot.copy_event_recorded = false;
  slot.published_to_model = false;
  slot.applications_bound = false;
  slot.application_bind_count = 0;
  slot.consumer_stream = 0;
  slot.consumption_recorded = false;
  slot.status.store(DmaStatus::kStaged, std::memory_order_release);
  return DmaStatus::kStaged;
}

DmaStatus PersistentPlannerDmaService::ArmAfterReplay(
    const planner_service::TicketKey& key, std::uint64_t* notify_nanoseconds) {
  const auto started = Clock::now();
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_.load(std::memory_order_acquire)) return DmaStatus::kClosed;
  if (dispatcher_error_.load(std::memory_order_acquire) != 0)
    return DmaStatus::kError;
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key))
    return DmaStatus::kStale;
  Slot& slot = *slots_[key.slot];
  if (slot.status.load(std::memory_order_acquire) != DmaStatus::kStaged)
    return DmaStatus::kError;
  // These planner calls are bounded control work. Keep acquisition and its
  // owner publication atomic with respect to Cancel, Release and Close.
  const auto leased = planner_->AcquireTransferLease(key);
  if (leased != planner_service::TicketStatus::kReserved)
    return leased == planner_service::TicketStatus::kBusy ? DmaStatus::kBusy
                                                          : DmaStatus::kError;
  slot.transfer_lease = true;
  const auto armed = planner_->Arm(key);
  if (armed != planner_service::TicketStatus::kArmed) {
    slot.error_code = static_cast<std::uint32_t>(armed);
    slot.status.store(DmaStatus::kError, std::memory_order_release);
    state_changed_.notify_all();
    return DmaStatus::kError;
  }
  const std::uint64_t elapsed = Nanoseconds(Clock::now() - started);
  slot.notify_nanoseconds = elapsed;
  slot.status.store(DmaStatus::kArmed, std::memory_order_release);
  if (notify_nanoseconds != nullptr) *notify_nanoseconds = elapsed;
  work_ready_.notify_one();
  return DmaStatus::kArmed;
}

DmaDescriptor PersistentPlannerDmaService::Poll(
    const planner_service::TicketKey& key) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key))
    return {DmaStatus::kStale, key};
  return Describe(*slots_[key.slot]);
}

DmaDescriptor PersistentPlannerDmaService::WaitEvent(
    const planner_service::TicketKey& key, std::uint64_t timeout_ns) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key))
    return {DmaStatus::kStale, key};
  Slot& slot = *slots_[key.slot];
  state_changed_.wait_for(lock, std::chrono::nanoseconds(timeout_ns), [&] {
    const auto status = slot.status.load(std::memory_order_acquire);
    return !Matches(slot, key) || status == DmaStatus::kEventRecorded ||
           status == DmaStatus::kConsumed || status == DmaStatus::kCanceled ||
           status == DmaStatus::kOversize || status == DmaStatus::kError ||
           status == DmaStatus::kClosed;
  });
  return Matches(slot, key) ? Describe(slot)
                            : DmaDescriptor{DmaStatus::kStale, key};
}

DmaStatus PersistentPlannerDmaService::WaitOnModelStream(
    const planner_service::TicketKey& key, std::uintptr_t model_stream,
    NativeDeviceExecutorDescriptor* descriptor) {
  if (descriptor == nullptr) return DmaStatus::kError;
  std::unique_lock<std::mutex> lock(mutex_);
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key))
    return DmaStatus::kStale;
  Slot& slot = *slots_[key.slot];
  DmaStatus status = slot.status.load(std::memory_order_acquire);
  // STAGED means no Graph replay notification occurred (eager/no-Graph).
  // Waiting here would deadlock the first solver consumer forever. Return the
  // explicit status so the request owner can disarm/retire and run the strict
  // serial exact fallback. Only a replay-armed transaction may wait.
  if (status == DmaStatus::kStaged) return status;
  if (status == DmaStatus::kArmed || status == DmaStatus::kWaitingPlanner) {
    state_changed_.wait(lock, [&] {
      const DmaStatus current = slot.status.load(std::memory_order_acquire);
      return !Matches(slot, key) || current == DmaStatus::kEventRecorded ||
             current == DmaStatus::kConsumed ||
             current == DmaStatus::kCanceled ||
             current == DmaStatus::kOversize ||
             current == DmaStatus::kError || current == DmaStatus::kClosed;
    });
  }
  if (!Matches(slot, key)) return DmaStatus::kStale;
  status = slot.status.load(std::memory_order_acquire);
  if ((status != DmaStatus::kEventRecorded && status != DmaStatus::kConsumed) ||
      slot.cancel_requested.load(std::memory_order_acquire))
    return slot.cancel_requested.load(std::memory_order_acquire)
               ? DmaStatus::kCanceled
               : status;
  if (status == DmaStatus::kEventRecorded) {
    const CudaError waited = cuda_->stream_wait_event(
        reinterpret_cast<CudaStream>(model_stream), slot.copy_complete, 0);
    if (waited != kCudaSuccess) {
      slot.error_code = static_cast<std::uint32_t>(waited);
      slot.status.store(DmaStatus::kError, std::memory_order_release);
      return DmaStatus::kError;
    }
    slot.published_to_model = true;
    slot.consumer_stream = model_stream;
    slot.status.store(DmaStatus::kConsumed, std::memory_order_release);
  } else if (model_stream != slot.consumer_stream) {
    // The bound outputs and solver scratch have one authoritative stream.
    // Reject foreign consumers rather than silently racing another stream.
    return DmaStatus::kError;
  }
  // Each solver use must re-record the completion event. Re-recording the
  // same CUDA event on the same authoritative stream safely extends the lease
  // through all earlier and current kernels without allocating a new event.
  slot.consumption_recorded = false;
  *descriptor = {Describe(slot), static_cast<std::uint8_t*>(slot.device_data),
                 static_cast<std::int32_t*>(slot.pinned_viability),
                 slot.layout};
  return DmaStatus::kConsumed;
}

DmaStatus PersistentPlannerDmaService::BindApplications(
    const planner_service::TicketKey& key, std::uintptr_t stream,
    const FaDecodePlannerDeviceViewV1& view, FaDecodePlannerBindApplicationsV1 bind) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key)) return DmaStatus::kStale;
  Slot& slot = *slots_[key.slot];
  if (slot.status.load(std::memory_order_acquire) != DmaStatus::kConsumed ||
      slot.cancel_requested.load(std::memory_order_acquire) ||
      slot.consumer_stream != stream || slot.consumption_recorded ||
      view.device_address != reinterpret_cast<std::uint64_t>(slot.device_data)) return DmaStatus::kError;
  if (!slot.applications_bound && slot.layout.application_range_count) {
    // No allocator, new event or device synchronization. The callback only
    // enqueues one expansion on the existing authoritative consumer stream.
    int error = slot.bind_start ? cuda_->event_record(slot.bind_start, reinterpret_cast<CudaStream>(stream)) : 0;
    if (!error) error = bind ? bind(&view, stream) : -1;
    if (!error && slot.bind_complete) error = cuda_->event_record(slot.bind_complete, reinterpret_cast<CudaStream>(stream));
    if (error) {
      slot.error_code = static_cast<std::uint32_t>(error);
      slot.status.store(DmaStatus::kError, std::memory_order_release);
      return DmaStatus::kError;
    }
    ++slot.application_bind_count;
  }
  slot.applications_bound = true;
  return DmaStatus::kConsumed;
}

DmaStatus PersistentPlannerDmaService::SamplingSchema(
    const planner_service::TicketKey& key, planner::OrderedSamplingLabels* labels) const {
  if (labels == nullptr) return DmaStatus::kError;
  *labels = {};
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_.load(std::memory_order_acquire)) return DmaStatus::kClosed;
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key)) return DmaStatus::kStale;
  const Slot& slot = *slots_[key.slot];
  if (slot.cancel_requested.load(std::memory_order_acquire)) return DmaStatus::kCanceled;
  const auto status = slot.status.load(std::memory_order_acquire);
  if (status != DmaStatus::kConsumed) return status;
  if (!slot.published_to_model || slot.consumption_recorded) return DmaStatus::kError;
  planner_service::NativeExecutorDescriptor descriptor;
  if (planner_->Executor(key, &descriptor, false) != planner_service::TicketStatus::kReady)
    return DmaStatus::kError;
  // Universal token/special rows do not imply an ordered per-BLOCK label plan.
  // Semantic prefix uses this schema namespace with its packed predicates.
  *labels = descriptor.sampling_labels;
  return DmaStatus::kConsumed;
}

// Owned immutable CPU input snapshot. Valid only under the same active
// consumption lease as the device view. No device copy or CUDA fence.
DmaStatus PersistentPlannerDmaService::CopyNativeHostInputs(
    const planner_service::TicketKey& key, std::vector<std::uint8_t>* bytes) const {
  if(!bytes)return DmaStatus::kError;
  std::lock_guard<std::mutex> lock(mutex_);
  if(closed_.load(std::memory_order_acquire))return DmaStatus::kClosed;
  if(key.slot>=slots_.size()||!Matches(*slots_[key.slot],key))return DmaStatus::kStale;
  const Slot& slot=*slots_[key.slot];
  if(slot.cancel_requested.load(std::memory_order_acquire))return DmaStatus::kCanceled;
  if(slot.status.load(std::memory_order_acquire)!=DmaStatus::kConsumed||!slot.published_to_model||slot.consumption_recorded||slot.layout.input_bytes>slot.capacity_bytes)return DmaStatus::kError;
  const auto* begin=static_cast<const std::uint8_t*>(slot.host_data);
  bytes->assign(begin,begin+slot.layout.input_bytes);
  return DmaStatus::kConsumed;
}

DmaStatus PersistentPlannerDmaService::WeightedMetadata(
    const planner_service::TicketKey& key, FaDecodePlannerWeightedMetadataV1* metadata) const {
  if (metadata == nullptr) return DmaStatus::kError;
  *metadata = {};
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key)) return DmaStatus::kStale;
  const Slot& slot = *slots_[key.slot];
  if (slot.cancel_requested.load(std::memory_order_acquire)) return DmaStatus::kCanceled;
  const auto status = slot.status.load(std::memory_order_acquire);
  if (status != DmaStatus::kConsumed) return status;
  if (!slot.published_to_model || slot.consumption_recorded) return DmaStatus::kError;
  if (planner_->WeightedMetadata(key, metadata) != planner_service::TicketStatus::kReady)
    return DmaStatus::kError;
  return DmaStatus::kConsumed;
}

DmaStatus PersistentPlannerDmaService::RecordConsumptionComplete(
    const planner_service::TicketKey& key, std::uintptr_t model_stream) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key))
    return DmaStatus::kStale;
  Slot& slot = *slots_[key.slot];
  if (!slot.published_to_model || slot.consumption_recorded)
    return DmaStatus::kError;
  const CudaError recorded = cuda_->event_record(
      slot.consumption_complete, reinterpret_cast<CudaStream>(model_stream));
  if (recorded != kCudaSuccess) {
    slot.error_code = static_cast<std::uint32_t>(recorded);
    slot.status.store(DmaStatus::kError, std::memory_order_release);
    return DmaStatus::kError;
  }
  slot.consumption_recorded = true;
  return slot.status.load(std::memory_order_acquire);
}

DmaStatus PersistentPlannerDmaService::AbortConsumption(
    const planner_service::TicketKey& key, std::uintptr_t model_stream) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key))
    return DmaStatus::kStale;
  Slot& slot = *slots_[key.slot];
  if (!slot.published_to_model) return DmaStatus::kError;
  if (!slot.consumption_recorded) {
    const auto stream = reinterpret_cast<CudaStream>(model_stream);
    const CudaError recorded =
        cuda_->event_record(slot.consumption_complete, stream);
    if (recorded == kCudaSuccess) {
      slot.consumption_recorded = true;
    } else {
      const CudaError synchronized = cuda_->stream_synchronize(stream);
      slot.error_code = static_cast<std::uint32_t>(
          synchronized == kCudaSuccess ? recorded : synchronized);
      if (synchronized != kCudaSuccess) {
        slot.status.store(DmaStatus::kError, std::memory_order_release);
        return DmaStatus::kError;
      }
      slot.published_to_model = false;
    }
  }
  slot.cancel_requested.store(true, std::memory_order_release);
  slot.status.store(DmaStatus::kError, std::memory_order_release);
  state_changed_.notify_all();
  return DmaStatus::kError;
}

DmaStatus PersistentPlannerDmaService::Cancel(
    const planner_service::TicketKey& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key))
    return DmaStatus::kStale;
  Slot& slot = *slots_[key.slot];
  slot.cancel_requested.store(true, std::memory_order_release);
  planner_->Cancel(key);
  const DmaStatus status = slot.status.load(std::memory_order_acquire);
  if (status == DmaStatus::kStaged || status == DmaStatus::kArmed ||
      status == DmaStatus::kWaitingPlanner ||
      status == DmaStatus::kEventRecorded || status == DmaStatus::kConsumed) {
    slot.status.store(DmaStatus::kCanceled, std::memory_order_release);
    state_changed_.notify_all();
    return DmaStatus::kCanceled;
  }
  return status;
}

DmaStatus PersistentPlannerDmaService::Release(
    const planner_service::TicketKey& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key))
    return DmaStatus::kStale;
  Slot& slot = *slots_[key.slot];
  const DmaStatus status = slot.status.load(std::memory_order_acquire);
  if (slot.dispatcher_active || status == DmaStatus::kArmed ||
      status == DmaStatus::kWaitingPlanner)
    return DmaStatus::kBusy;
  if (slot.published_to_model) {
    if (!slot.consumption_recorded) return DmaStatus::kBusy;
    const CudaError consumed = cuda_->event_query(slot.consumption_complete);
    if (consumed == kCudaErrorNotReady) return DmaStatus::kBusy;
    if (consumed != kCudaSuccess) return DmaStatus::kError;
    // The model stream waited on copy_complete before publication, and the
    // consumption event is recorded after every solver use.  Its completion
    // therefore proves that the earlier DMA event completed as well; querying
    // both events would add a redundant CUDA runtime call to every normal
    // release.
    slot.copy_in_flight = false;
    if (slot.copy_start != nullptr)
      cuda_->event_elapsed_time(&slot.h2d_milliseconds, slot.copy_start,
                                slot.copy_complete);
  } else if (slot.copy_in_flight) {
    // A failed record can leave copy_complete at a previous ticket's fence.
    // Only the DMA stream itself can certify this unrecorded copy completed.
    const CudaError queried = slot.copy_event_recorded
        ? cuda_->event_query(slot.copy_complete)
        : cuda_->stream_synchronize(cuda_->stream);
    if (queried == kCudaErrorNotReady) return DmaStatus::kBusy;
    if (queried != kCudaSuccess) return DmaStatus::kError;
    slot.copy_in_flight = false;
    if (slot.copy_start != nullptr && slot.copy_event_recorded)
      cuda_->event_elapsed_time(&slot.h2d_milliseconds, slot.copy_start,
                                slot.copy_complete);
  }
  if (slot.transfer_lease) {
    const auto released = planner_->ReleaseTransferLease(key);
    if (released == planner_service::TicketStatus::kBusy)
      return DmaStatus::kBusy;
    if (released != planner_service::TicketStatus::kFree &&
        released != planner_service::TicketStatus::kStale)
      return DmaStatus::kError;
    slot.transfer_lease = false;
  }
  const auto planner_released = planner_->Release(key);
  if (planner_released != planner_service::TicketStatus::kFree &&
      planner_released != planner_service::TicketStatus::kStale)
    return DmaStatus::kBusy;
  slot.key = {};
  slot.layout = {};
  slot.cancel_requested.store(false, std::memory_order_release);
  slot.published_to_model = false;
  slot.consumption_recorded = false;
  slot.status.store(DmaStatus::kFree, std::memory_order_release);
  state_changed_.notify_all();
  return DmaStatus::kFree;
}

DmaStatus PersistentPlannerDmaService::SynchronizeForTest(
    const planner_service::TicketKey& key) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key))
    return DmaStatus::kStale;
  Slot& slot = *slots_[key.slot];
  const DmaStatus status = slot.status.load(std::memory_order_acquire);
  if (status != DmaStatus::kEventRecorded && status != DmaStatus::kConsumed)
    return status;
  const CudaError synchronized = cuda_->event_synchronize(slot.copy_complete);
  if (synchronized != kCudaSuccess) return DmaStatus::kError;
  slot.copy_in_flight = false;
  if (slot.copy_start != nullptr)
    cuda_->event_elapsed_time(&slot.h2d_milliseconds, slot.copy_start,
                              slot.copy_complete);
  return status;
}

DmaStatus PersistentPlannerDmaService::CopyDeviceBytesForTest(
    const planner_service::TicketKey& key, std::vector<std::uint8_t>* bytes, bool applications_only) {
  if (bytes == nullptr) return DmaStatus::kError;
  std::lock_guard<std::mutex> lock(mutex_);
  if (key.slot >= slots_.size() || !Matches(*slots_[key.slot], key))
    return DmaStatus::kStale;
  Slot& slot = *slots_[key.slot];
  const DmaStatus status = slot.status.load(std::memory_order_acquire);
  if (status != DmaStatus::kEventRecorded && status != DmaStatus::kConsumed)
    return status;
  if (applications_only) {
    if ((slot.layout.application_range_count && !slot.applications_bound) || !slot.consumption_recorded ||
        cuda_->event_synchronize(slot.consumption_complete) != kCudaSuccess) return DmaStatus::kError;
    const std::size_t column_bytes = std::size_t(slot.layout.application_count) * 4;
    try { bytes->resize(column_bytes * 3); } catch (...) { return DmaStatus::kError; }
    const std::uint64_t offsets[] = {slot.layout.application_sources_offset,
        slot.layout.application_targets_offset, slot.layout.application_groups_offset};
    for (unsigned i = 0; i < 3; ++i)
      if (column_bytes && cuda_->memcpy(bytes->data() + column_bytes * i,
          static_cast<std::uint8_t*>(slot.device_data) + offsets[i], column_bytes,
          kCudaMemcpyDeviceToHost) != kCudaSuccess) return DmaStatus::kError;
    return status;
  }
  if (cuda_->event_synchronize(slot.copy_complete) != kCudaSuccess)
    return DmaStatus::kError;
  try {
    bytes->resize(slot.layout.input_bytes);
  } catch (...) {
    return DmaStatus::kError;
  }
  if (!bytes->empty() &&
      cuda_->memcpy(bytes->data(), slot.device_data, bytes->size(),
                    kCudaMemcpyDeviceToHost) != kCudaSuccess)
    return DmaStatus::kError;
  return status;
}

void PersistentPlannerDmaService::Publish(Slot* slot, DmaStatus status,
                                          std::uint32_t error_code) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    slot->error_code = error_code;
    if (slot->cancel_requested.load(std::memory_order_acquire))
      status = DmaStatus::kCanceled;
    slot->status.store(status, std::memory_order_release);
  }
  state_changed_.notify_all();
}

planner_service::TicketStatus PersistentPlannerDmaService::GrowTransfer(
    Slot* slot, std::uint64_t request_identity, std::uint64_t generation,
    std::size_t required, std::uint8_t** data, std::size_t* capacity) {
  using planner_service::TicketStatus;
  if (!data || !capacity || !required) return TicketStatus::kError;
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_.load(std::memory_order_acquire) ||
      slot->cancel_requested.load(std::memory_order_acquire))
    return TicketStatus::kCanceled;
  const auto status = slot->status.load(std::memory_order_acquire);
  if (!planner_->capacities().elastic_topology || !slot->transfer_lease ||
      slot->key.request_identity != request_identity ||
      slot->key.generation != generation || slot->copy_in_flight ||
      slot->published_to_model || slot->consumption_recorded ||
      (status != DmaStatus::kStaged && status != DmaStatus::kArmed && status != DmaStatus::kWaitingPlanner))
    return TicketStatus::kError;
  if (required > slot->capacity_bytes) {
    // Reserve retirement bookkeeping before allocating. An allocation failure
    // leaves the old attached slab and stable pinned result intact.
    slot->retired_allocations.reserve(slot->retired_allocations.size() + 2);
    CudaError error = cuda_->set_device(cuda_->device);
    void* host = nullptr;
    void* device = nullptr;
    if (error == kCudaSuccess) error = cuda_->host_alloc(&host, required, 0);
    if (error == kCudaSuccess) error = cuda_->malloc(&device, required);
    if (error != kCudaSuccess) {
      if (device && cuda_->free(device) != kCudaSuccess)
        slot->retired_allocations.emplace_back(nullptr, device);
      if (host && cuda_->free_host(host) != kCudaSuccess)
        slot->retired_allocations.emplace_back(host, nullptr);
      slot->error_code = static_cast<std::uint32_t>(error);
      return error == 2 ? TicketStatus::kOversize : TicketStatus::kError;
    }
    void* old_host = slot->host_data;
    void* old_device = slot->device_data;
    slot->host_data = host;
    slot->device_data = device;
    slot->capacity_bytes = required;
    // No copy/model use exists yet. Retain any failed free for fenced Close.
    if (cuda_->free(old_device) != kCudaSuccess)
      slot->retired_allocations.emplace_back(nullptr, old_device);
    if (cuda_->free_host(old_host) != kCudaSuccess)
      slot->retired_allocations.emplace_back(old_host, nullptr);
    auto maximum = maximum_slot_bytes_.load(std::memory_order_relaxed);
    while (maximum < required &&
           !maximum_slot_bytes_.compare_exchange_weak(maximum, required)) {}
    growth_count_.fetch_add(1, std::memory_order_release);
  }
  *data = static_cast<std::uint8_t*>(slot->host_data);
  *capacity = slot->capacity_bytes;
  return TicketStatus::kReady;
}

void PersistentPlannerDmaService::RunCopy(
    Slot* slot, std::uint64_t planner_ready_nanoseconds) {
  planner_service::NativeTransferView transfer;
  const auto planner_status = planner_->Transfer(slot->key, &transfer);
  if (planner_status != planner_service::TicketStatus::kReady) {
    Publish(slot,
            planner_status == planner_service::TicketStatus::kOversize
                ? DmaStatus::kOversize
                : planner_status == planner_service::TicketStatus::kCanceled
                      ? DmaStatus::kCanceled
                      : DmaStatus::kError,
            static_cast<std::uint32_t>(planner_status));
    return;
  }
  if (transfer.host_data != slot->host_data ||
      transfer.layout.input_bytes == 0 ||
      transfer.layout.logical_bytes == 0 ||
      transfer.layout.input_bytes > transfer.layout.logical_bytes ||
      transfer.layout.logical_bytes > slot->capacity_bytes) {
    Publish(slot, transfer.layout.logical_bytes > slot->capacity_bytes
                      ? DmaStatus::kOversize
                      : DmaStatus::kError,
            1);
    return;
  }
  CudaError error =
      slot->copy_start == nullptr
          ? kCudaSuccess
          : cuda_->event_record(slot->copy_start, cuda_->stream);
  if (error == kCudaSuccess) {
    error = cuda_->memcpy_async(slot->device_data, slot->host_data,
                               transfer.layout.input_bytes,
                               kCudaMemcpyHostToDevice, cuda_->stream);
    if (error == kCudaSuccess) {
      const CudaError recorded =
          cuda_->event_record(slot->copy_complete, cuda_->stream);
      std::lock_guard<std::mutex> lock(mutex_);
      slot->copy_in_flight = true;
      slot->copy_event_recorded = recorded == kCudaSuccess;
      error = recorded;
    }
  }
  if (error != kCudaSuccess) {
    Publish(slot, DmaStatus::kError, static_cast<std::uint32_t>(error));
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    slot->layout = transfer.layout;
    const std::uint64_t event_recorded_nanoseconds = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now().time_since_epoch())
            .count());
    slot->ready_to_event_nanoseconds =
        event_recorded_nanoseconds >= planner_ready_nanoseconds
            ? event_recorded_nanoseconds - planner_ready_nanoseconds
            : 0;
    slot->copy_count += 1;
    slot->status.store(slot->cancel_requested.load(std::memory_order_acquire)
                           ? DmaStatus::kCanceled
                           : DmaStatus::kEventRecorded,
                       std::memory_order_release);
    total_copy_count_.fetch_add(1, std::memory_order_release);
  }
  state_changed_.notify_all();
}

void PersistentPlannerDmaService::DispatcherMain() {
  if (cuda_->set_device(cuda_->device) != kCudaSuccess) {
    dispatcher_error_.store(2, std::memory_order_release);
    state_changed_.notify_all();
    return;
  }
  for (;;) {
    Slot* selected = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      work_ready_.wait(lock, [&] {
        if (closed_.load(std::memory_order_acquire)) return true;
        for (const auto& slot : slots_)
          if (slot->status.load(std::memory_order_acquire) == DmaStatus::kArmed)
            return true;
        return false;
      });
      for (const auto& slot : slots_) {
        if (slot->status.load(std::memory_order_acquire) == DmaStatus::kArmed) {
          selected = slot.get();
          selected->dispatcher_active = true;
          selected->status.store(DmaStatus::kWaitingPlanner,
                                 std::memory_order_release);
          break;
        }
      }
      if (selected == nullptr && closed_.load(std::memory_order_acquire)) break;
    }
    if (selected == nullptr) continue;
    for (;;) {
      const auto result = planner_->Wait(selected->key, 10'000'000);
      if (PlannerTerminal(result.status)) {
        if (result.status == planner_service::TicketStatus::kReady)
          RunCopy(selected, result.terminal_monotonic_nanoseconds);
        else
          Publish(selected,
                  result.status == planner_service::TicketStatus::kOversize
                      ? DmaStatus::kOversize
                      : result.status ==
                                planner_service::TicketStatus::kCanceled
                            ? DmaStatus::kCanceled
                            : DmaStatus::kError,
                  static_cast<std::uint32_t>(result.status));
        break;
      }
      if (closed_.load(std::memory_order_acquire) ||
          selected->cancel_requested.load(std::memory_order_acquire)) {
        Publish(selected, DmaStatus::kCanceled);
        break;
      }
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      selected->dispatcher_active = false;
    }
    state_changed_.notify_all();
  }
}

DmaStatus PersistentPlannerDmaService::Close() {
  std::lock_guard<std::mutex> close_lock(close_mutex_);
  if (resources_released_) return DmaStatus::kClosed;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    closed_.store(true, std::memory_order_release);
    for (auto& slot : slots_) {
      slot->cancel_requested.store(true, std::memory_order_release);
      if (slot->key.request_identity != 0) planner_->Cancel(slot->key);
    }
  }
  work_ready_.notify_all();
  state_changed_.notify_all();
  if (dispatcher_.joinable()) dispatcher_.join();
  for (auto& slot : slots_) {
    planner_service::TicketKey key;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      key = slot->key;
    }
    if (key.request_identity != 0)
      while (!PlannerTerminal(planner_->Wait(key, 100'000'000).status)) {}
  }
  // A failed CUDA fence retains raw storage, but cannot retain a callback
  // to this DMA owner after its destructor. All workers above are terminal.
  for (std::size_t index = 0; index < slots_.size(); ++index) {
    const auto& slot = *slots_[index];
    if (slot.transfer_attached &&
        planner_->ClearTransferGrowth(static_cast<std::uint32_t>(index),
            static_cast<const std::uint8_t*>(slot.host_data)) !=
            planner_service::TicketStatus::kFree)
      return DmaStatus::kError;
  }
  // Service shutdown is outside the hot path. This device-wide fence protects
  // an already-published slab even when the caller failed before recording the
  // normal model-stream consumption event.
  std::lock_guard<std::mutex> lock(mutex_);
  CudaError error = cuda_->set_device(cuda_->device);
  if (error == kCudaSuccess) error = cuda_->device_synchronize();
  for (auto& slot : slots_) {
    slot->status.store(DmaStatus::kClosed, std::memory_order_release);
    if (error != kCudaSuccess)
      slot->error_code = static_cast<std::uint32_t>(error);
  }
  state_changed_.notify_all();
  if (error != kCudaSuccess) return DmaStatus::kError;
  DmaStatus result = DmaStatus::kClosed;
  for (std::size_t index = 0; index < slots_.size(); ++index) {
    Slot& slot = *slots_[index];
    if (slot.host_data == nullptr) continue;
    slot.copy_in_flight = false;
    slot.published_to_model = false;
    const auto key = slot.key;
    if (key.request_identity != 0) {
      if (slot.transfer_lease) {
        const auto released = planner_->ReleaseTransferLease(key);
        if (released != planner_service::TicketStatus::kFree &&
            released != planner_service::TicketStatus::kStale) {
          result = DmaStatus::kError;
          continue;
        }
        slot.transfer_lease = false;
      }
      const auto released = planner_->Release(key);
      if (released != planner_service::TicketStatus::kFree &&
          released != planner_service::TicketStatus::kStale) {
        result = DmaStatus::kError;
        continue;
      }
    }
    // Never free a transfer target still visible to the planner. Preserve the
    // allocation and report a failed detach so an explicit owner can retry.
    if (slot.transfer_attached) {
      const auto unconfigured = planner_->UnconfigureTransferSlot(
          static_cast<std::uint32_t>(index),
          static_cast<std::uint8_t*>(slot.host_data));
      if (unconfigured != planner_service::TicketStatus::kFree) {
        result = DmaStatus::kError;
        continue;
      }
      slot.transfer_attached = false;
    }
    CudaError release_error = kCudaSuccess;
    for (auto* event : {&slot.consumption_complete, &slot.copy_complete,
                        &slot.copy_start, &slot.bind_start, &slot.bind_complete}) {
      if (*event == nullptr) continue;
      const CudaError destroyed = cuda_->event_destroy(*event);
      if (destroyed == kCudaSuccess) *event = nullptr;
      else if (release_error == kCudaSuccess) release_error = destroyed;
    }
    if (slot.device_data != nullptr) {
      const CudaError freed = cuda_->free(slot.device_data);
      if (freed == kCudaSuccess) slot.device_data = nullptr;
      else if (release_error == kCudaSuccess) release_error = freed;
    }
    for (auto& retired : slot.retired_allocations) {
      if (retired.second) {
        const auto freed = cuda_->free(retired.second);
        if (freed == kCudaSuccess) retired.second = nullptr;
        else if (release_error == kCudaSuccess) release_error = freed;
      }
      if (retired.first) {
        const auto freed = cuda_->free_host(retired.first);
        if (freed == kCudaSuccess) retired.first = nullptr;
        else if (release_error == kCudaSuccess) release_error = freed;
      }
    }
    if (release_error == kCudaSuccess && slot.pinned_viability) {
      release_error = cuda_->free_host(slot.pinned_viability);
      if (release_error == kCudaSuccess) slot.pinned_viability = nullptr;
    }
    // Keep host_data last as the sentinel for retryable resource retirement.
    if (release_error == kCudaSuccess) {
      release_error = cuda_->free_host(slot.host_data);
      if (release_error == kCudaSuccess) slot.host_data = nullptr;
    }
    if (release_error != kCudaSuccess) {
      slot.error_code = static_cast<std::uint32_t>(release_error);
      result = DmaStatus::kError;
    }
  }
  resources_released_ = result == DmaStatus::kClosed;
  return result;
}

DmaStatus StageReplayNotification(
    std::shared_ptr<PersistentPlannerDmaService> service,
    const planner_service::TicketKey& key) {
  if (!service || service->closed()) return DmaStatus::kClosed;
  if (g_pending_replay.service) return DmaStatus::kBusy;
  const DmaStatus staged = service->Stage(key);
  if (staged != DmaStatus::kStaged) return staged;
  g_pending_replay = {std::move(service), key};
  return DmaStatus::kStaged;
}

DmaStatus NotifyCudaGraphReplay() {
  PendingReplay pending = std::move(g_pending_replay);
  g_pending_replay = {};
  if (!pending.service) return DmaStatus::kFree;
  return pending.service->ArmAfterReplay(pending.key);
}

DmaStatus DisarmReplayNotification() {
  PendingReplay pending = std::move(g_pending_replay);
  g_pending_replay = {};
  if (!pending.service) return DmaStatus::kFree;
  pending.service->Cancel(pending.key);
  return DmaStatus::kCanceled;
}

}  // namespace fa_decode::planner_dma
