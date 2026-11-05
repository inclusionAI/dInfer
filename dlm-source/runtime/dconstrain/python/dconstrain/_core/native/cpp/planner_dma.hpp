#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "planner_service.hpp"

namespace fa_decode::planner_dma {

enum class DmaStatus : std::uint32_t {
  kFree = 0,
  kStaged = 1,
  kArmed = 2,
  kWaitingPlanner = 3,
  kEventRecorded = 4,
  kConsumed = 5,
  kCanceled = 6,
  kOversize = 7,
  kError = 8,
  kClosed = 9,
  kStale = 10,
  kBusy = 11,
};

struct DmaDescriptor {
  DmaStatus status = DmaStatus::kFree;
  planner_service::TicketKey key;
  std::uint64_t notify_nanoseconds = 0;
  std::uint64_t ready_to_event_nanoseconds = 0;
  std::uint64_t logical_bytes = 0;
  std::uint64_t input_bytes = 0;
  std::uint64_t device_address = 0;
  std::uint32_t copy_count = 0;
  std::uint32_t error_code = 0;
  float h2d_milliseconds = 0.0F;
  std::uint32_t application_bind_count = 0;
  float application_bind_milliseconds = -1.0F;
};

struct NativeDeviceExecutorDescriptor {
  DmaDescriptor descriptor;
  std::uint8_t* device_data = nullptr;
  std::int32_t* pinned_viability = nullptr;
  planner_service::NativeTransferLayout layout;
};

class PersistentPlannerDmaService final {
 public:
  PersistentPlannerDmaService(
      std::shared_ptr<planner_service::PersistentPlannerService> planner,
      std::size_t slot_bytes, bool enable_component_timing = false);
  ~PersistentPlannerDmaService();

  PersistentPlannerDmaService(const PersistentPlannerDmaService&) = delete;
  PersistentPlannerDmaService& operator=(const PersistentPlannerDmaService&) =
      delete;

  DmaStatus Stage(const planner_service::TicketKey& key);
  // Called once immediately after CUDA Graph replay enqueues its kernels.
  // This is bounded control work: acquire the native transfer lease, arm the
  // existing planner ticket and publish one dispatcher slot.
  DmaStatus ArmAfterReplay(const planner_service::TicketKey& key,
                           std::uint64_t* notify_nanoseconds = nullptr);
  DmaDescriptor Poll(const planner_service::TicketKey& key) const;
  DmaDescriptor WaitEvent(const planner_service::TicketKey& key,
                          std::uint64_t timeout_ns);
  DmaStatus WaitOnModelStream(const planner_service::TicketKey& key,
                              std::uintptr_t model_stream,
                              NativeDeviceExecutorDescriptor* descriptor);
  DmaStatus BindApplications(const planner_service::TicketKey& key,
                             std::uintptr_t model_stream,
                             const FaDecodePlannerDeviceViewV1& view,
                             FaDecodePlannerBindApplicationsV1 bind);
  // The caller records this after the final solver use on the authoritative
  // model stream. A consumed device slab cannot be released or reused until
  // this independent event completes.
  DmaStatus RecordConsumptionComplete(const planner_service::TicketKey& key,
                                      std::uintptr_t model_stream);
  // Only between WaitOnModelStream and the FINAL consumption event. The
  // returned schema spans are immutable, but ticket identity is still checked.
  DmaStatus SamplingSchema(const planner_service::TicketKey& key,
                           planner::OrderedSamplingLabels* labels) const;
  DmaStatus CopyNativeHostInputs(const planner_service::TicketKey& key,
                                std::vector<std::uint8_t>* bytes) const;
  DmaStatus WeightedMetadata(const planner_service::TicketKey& key,
                            FaDecodePlannerWeightedMetadataV1* metadata) const;
  // Exception-only cleanup after publication. It first tries to record the
  // normal consumption event; if CUDA rejects that record, it synchronizes
  // the authoritative stream before making the slot releasable as ERROR.
  DmaStatus AbortConsumption(const planner_service::TicketKey& key,
                             std::uintptr_t model_stream);
  DmaStatus Cancel(const planner_service::TicketKey& key);
  DmaStatus Release(const planner_service::TicketKey& key);
  DmaStatus SynchronizeForTest(const planner_service::TicketKey& key);
  DmaStatus CopyDeviceBytesForTest(const planner_service::TicketKey& key,
                                   std::vector<std::uint8_t>* bytes,
                                   bool applications_only = false);
  // Admission closes immediately. Failed fencing/detachment retains resources
  // for a later Close; kClosed means every owned allocation was released.
  DmaStatus Close();

  std::size_t slot_bytes() const {
    return maximum_slot_bytes_.load(std::memory_order_acquire);
  }
  std::size_t initial_slot_bytes() const { return slot_bytes_; }
  std::uint64_t growth_count() const {
    return growth_count_.load(std::memory_order_acquire);
  }
  std::size_t ring_capacity() const { return slots_.size(); }
  std::uint64_t total_copy_count() const {
    return total_copy_count_.load(std::memory_order_acquire);
  }
  bool closed() const { return closed_.load(std::memory_order_acquire); }

 private:
  struct CudaRuntime;
  struct Slot;

  bool Matches(const Slot& slot,
               const planner_service::TicketKey& key) const;
  DmaDescriptor Describe(const Slot& slot) const;
  void Publish(Slot* slot, DmaStatus status, std::uint32_t error_code = 0);
  void DispatcherMain();
  void RunCopy(Slot* slot, std::uint64_t planner_ready_nanoseconds);
  planner_service::TicketStatus GrowTransfer(
      Slot* slot, std::uint64_t request_identity, std::uint64_t generation,
      std::size_t required, std::uint8_t** data, std::size_t* capacity);

  std::shared_ptr<planner_service::PersistentPlannerService> planner_;
  std::unique_ptr<CudaRuntime> cuda_;
  std::size_t slot_bytes_ = 0;
  std::atomic<std::size_t> maximum_slot_bytes_{0};
  std::atomic<std::uint64_t> growth_count_{0};
  bool component_timing_enabled_ = false;
  std::vector<std::unique_ptr<Slot>> slots_;
  mutable std::mutex mutex_;
  std::mutex close_mutex_;
  bool resources_released_ = false;
  std::condition_variable work_ready_;
  std::condition_variable state_changed_;
  std::atomic<bool> closed_{false};
  std::atomic<std::uint64_t> total_copy_count_{0};
  std::atomic<std::uint32_t> dispatcher_error_{0};
  std::thread dispatcher_;
};

// One-shot thread-local release point used by the exact CUDA Graph replay
// proxy. A pending key is consumed exactly once; eager/direct-hit/error paths
// disarm it explicitly and cannot leak into the next replay.
DmaStatus StageReplayNotification(
    std::shared_ptr<PersistentPlannerDmaService> service,
    const planner_service::TicketKey& key);
DmaStatus NotifyCudaGraphReplay();
DmaStatus DisarmReplayNotification();

}  // namespace fa_decode::planner_dma
