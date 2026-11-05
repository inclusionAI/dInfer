
#ifndef CUB_WRAPPED_NAMESPACE
#define CUB_WRAPPED_NAMESPACE at_cuda_detail
#endif
#include <ATen/cuda/cub.cuh>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <map>
#include <mutex>
#include <vector>
#include "planner_dma_bridge.h"
namespace cub = at_cuda_detail::cub;
#include "stable_application_csr.cuh"
namespace cg = cooperative_groups;

namespace fa_decode::solver::chain {
struct ZeroCutObjective {
  static constexpr bool HasCuts = false;
  static constexpr int32_t Infinity = 1 << 30;
  __device__ int32_t Initial(int64_t, int64_t) const { return 0; }
  __device__ int32_t Candidate(int64_t, int64_t, int64_t, int*, int64_t) const { return 0; }
  __device__ void Store(int64_t, int64_t, int32_t, int64_t) const {}
  __device__ int32_t Final(int64_t, int64_t, int64_t) const { return 0; }
  __device__ void Result(int32_t) const {}
  __device__ bool Validate(int64_t, int64_t, int64_t) const { return true; }
  __device__ int CoverageStatus() const { return 1; }
  __device__ bool ValidateApplication(int64_t, int64_t, int64_t) const { return true; }
  __device__ int64_t NumericIndex(int64_t p, int64_t groups, int64_t group) const { return p * groups + group; }
};


template<class Objective>
__device__ inline float AdjustApplicationScore(const Objective&,int64_t,int64_t,int64_t,float score) { return score; }
}

namespace fa_decode::solver::reduction {
inline __device__ void WarpArgMax(float& value, int64_t& index) {
  const int lane = threadIdx.x & 31;
  for (int offset = 16; offset; offset >>= 1) {
    const float other = __shfl_down_sync(0xffffffff, value, offset);
    const int64_t other_index = __shfl_down_sync(0xffffffff, index, offset);
    if (lane + offset < 32 && (other > value || (other == value && other_index < index))) {
      value = other; index = other_index;
    }
  }
}

template <int Threads>
inline __device__ void BlockArgMax(float& value, int64_t& index, float* values, int64_t* indices) {
  const int tid = threadIdx.x;
  values[tid] = value; indices[tid] = index; __syncthreads();
  for (int n = Threads / 2; n; n /= 2) {
    if (tid < n && (values[tid + n] > values[tid] ||
        (values[tid + n] == values[tid] && indices[tid + n] < indices[tid]))) {
      values[tid] = values[tid + n]; indices[tid] = indices[tid + n];
    }
    __syncthreads();
  }
  value = values[0]; index = indices[0]; __syncthreads();
}


}
namespace {
constexpr int kThreads=256;
bool PlannerApplicationsWithin(const FaDecodePlannerDeviceViewV1& v) {
  const uint64_t limit = v.application_range_count ? v.logical_bytes : v.input_bytes;
  const uint64_t bytes = uint64_t(v.application_count) * sizeof(int32_t);
  for (auto offset : {v.application_sources_offset, v.application_targets_offset, v.application_groups_offset})
    if (offset % 4 || offset > limit || bytes > limit - offset ||
        (v.application_range_count && offset < v.input_bytes)) return false;
  return true;
}

__global__ void planner_expand_application_ranges(
    const FaDecodeApplicationRangeV1* ranges, uint32_t count,
    int32_t* sources, int32_t* targets, int32_t* groups) {
  const auto lane = threadIdx.x & 31;
  for (uint32_t i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
       i < count; i += gridDim.x * (blockDim.x / 32)) {
    const auto r = ranges[i];
    for (uint32_t k = lane; k < r.count; k += 32) {
      sources[r.first + k] = static_cast<int32_t>(r.source + k);
      targets[r.first + k] = static_cast<int32_t>(r.target + k);
      groups[r.first + k] = static_cast<int32_t>(r.group);
    }
  }
}

int BindPlannerApplicationRanges(const FaDecodePlannerDeviceViewV1* v, uintptr_t raw_stream) {
  if (!v || !v->device_address || !PlannerApplicationsWithin(*v) ||
      v->application_ranges_offset % alignof(FaDecodeApplicationRangeV1) ||
      v->application_ranges_offset > v->input_bytes ||
      uint64_t(v->application_range_count) * sizeof(FaDecodeApplicationRangeV1) > v->input_bytes - v->application_ranges_offset)
    return static_cast<int>(cudaErrorInvalidValue);
  if (!v->application_range_count) return 0;
  auto* base = reinterpret_cast<uint8_t*>(v->device_address);
  const auto blocks = static_cast<unsigned>(std::min<uint64_t>(32768, (uint64_t(v->application_range_count) + 7) / 8));
  planner_expand_application_ranges<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(raw_stream)>>>(
      reinterpret_cast<const FaDecodeApplicationRangeV1*>(base + v->application_ranges_offset), v->application_range_count,
      reinterpret_cast<int32_t*>(base + v->application_sources_offset),
      reinterpret_cast<int32_t*>(base + v->application_targets_offset),
      reinterpret_cast<int32_t*>(base + v->application_groups_offset));
  return static_cast<int>(cudaGetLastError());
}

int WaitPlannerView(FaDecodePlannerDmaBridgeV1* bridge, uintptr_t stream, FaDecodePlannerDeviceViewV1* view) {
  return bridge->wait_on_stream(bridge->context, stream, view, BindPlannerApplicationRanges);
}

__device__ inline bool weighted_round_enabled(const int64_t* control) {
  return !control || control[0] == 1;
}

const int64_t* checked_round_control(const c10::optional<torch::Tensor>& control,
                                    std::initializer_list<torch::Tensor> buffers) {
  if (!control.has_value()) return nullptr;
  const auto& value = *control;
  TORCH_CHECK(value.is_cuda() && value.is_contiguous() && value.scalar_type() == torch::kInt64 &&
              value.dim() == 1 && value.numel() == 2, "weighted round control geometry");
  TORCH_CHECK(value.storage_offset() * value.element_size() + value.nbytes() <= value.storage().nbytes(),
              "weighted round control storage changed");
  const auto begin = reinterpret_cast<uintptr_t>(value.data_ptr());
  for (const auto& buffer : buffers) {
    if (!buffer.defined()) continue;
    TORCH_CHECK(value.device() == buffer.device(), "weighted round control device");
    const auto other = reinterpret_cast<uintptr_t>(buffer.data_ptr());
    TORCH_CHECK(begin + value.nbytes() <= other || other + buffer.nbytes() <= begin,
                "weighted round control aliases numeric/transport storage");
  }
  return value.data_ptr<int64_t>();
}

__device__ __forceinline__ bool packed_predicate_support(
    const uint8_t* rows, int64_t cls, int64_t row_bytes, int64_t group,
    const uint32_t* group_predicates = nullptr) {
  const auto column = group_predicates ? static_cast<int64_t>(group_predicates[group]) : group;
  return (rows[cls * row_bytes + column / 8] >> (column & 7)) & 1U;
}

class PlannerConsumptionGuard final {
 public:
  PlannerConsumptionGuard(FaDecodePlannerDmaBridgeV1* bridge,
                          cudaStream_t stream)
      : bridge_(bridge), stream_(stream) {}

  PlannerConsumptionGuard(const PlannerConsumptionGuard&) = delete;
  PlannerConsumptionGuard& operator=(const PlannerConsumptionGuard&) = delete;

  ~PlannerConsumptionGuard() {
    if (!active_) return;
    const int recorded = bridge_->record_consumption(
        bridge_->context, reinterpret_cast<uintptr_t>(stream_));
    if (recorded != 5)
      bridge_->abort_consumption(
          bridge_->context, reinterpret_cast<uintptr_t>(stream_));
  }

  int Finish() {
    if (!active_) return 5;
    const int recorded = bridge_->record_consumption(
        bridge_->context, reinterpret_cast<uintptr_t>(stream_));
    active_ = false;
    if (recorded != 5)
      bridge_->abort_consumption(
          bridge_->context, reinterpret_cast<uintptr_t>(stream_));
    return recorded;
  }

  // Only a model-thread owner that will finish after its last consumer may
  // take over this event obligation. Exceptions before handoff retain RAII.
  void HandOff() { active_ = false; }

 private:
  FaDecodePlannerDmaBridgeV1* bridge_ = nullptr;
  cudaStream_t stream_ = nullptr;
  bool active_ = true;
};


__device__ inline void atomic_max_double(float* address,float value) {
  int* p=reinterpret_cast<int*>(address); int old=*p,assumed;
  do { assumed=old; if (!(value>__int_as_float(old))) break;
    old=atomicCAS(p,assumed,__float_as_int(value)); } while(old!=assumed);
}
constexpr int64_t kPersistentViterbiCells = 8192;
// Large native transactions use the same recurrence with request-owned global
// rank scratch. Shared memory is an optimization, not a geometry limitation.
// Representation limits, NOT memory quotas. CUDA/Torch's allocator owns the
// available-memory decision and propagates OOM; do not silently reroute a
// fitting BLOCK to the legacy solver at 4 GiB or one million cells.
// Rank sorting pads to a power of two; its signed int indices need headroom.
constexpr int64_t kGlobalViterbiCells = INT32_MAX / 2;
constexpr uint64_t kNativeLayoutMaxBytes = INT64_MAX;

int64_t viterbi_rank_elements(int64_t cells) {
  int64_t sorted = 1;
  while (sorted < cells) sorted <<= 1;
  return cells + sorted * 3;
}

template <bool MultiCta>
__device__ __forceinline__ void viterbi_barrier() {
  if constexpr (MultiCta) cg::this_grid().sync();
  else __syncthreads();
}

struct ViterbiTerminalWinner {
  float score = -INFINITY;
  int64_t rank = INT64_MAX, cell = INT64_MAX;
  int32_t loss = fa_decode::solver::chain::ZeroCutObjective::Infinity;
  int32_t nan = 0;
};

struct ViterbiTerminalMinimum {
  __device__ ViterbiTerminalWinner operator()(ViterbiTerminalWinner a, ViterbiTerminalWinner b) const {
    const auto nan = a.nan | b.nan;
    if (b.loss < a.loss || (b.loss == a.loss && (b.score > a.score ||
        (b.score == a.score && (b.rank < a.rank || (b.rank == a.rank && b.cell < a.cell)))))) a = b;
    a.nan = nan;
    return a;
  }
};

template <class Objective>
__device__ void finish_multicta_viterbi(const float* scores, const int64_t* ranks,
    const int64_t* back_tokens, const int64_t* back_cells, const bool* terminal,
    const bool* validity, int32_t* status, int64_t* output, int64_t h, int64_t cells,
    int64_t vocabulary, int64_t* scratch, const Objective& objective) {
  using Reduce = cub::BlockReduce<ViterbiTerminalWinner, kThreads>;
  __shared__ typename Reduce::TempStorage reduce_storage;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  ViterbiTerminalWinner winner;
  ViterbiTerminalMinimum minimum;
  for (int64_t c = tid; c < cells; c += stride) {
    if (terminal[c]) {
      const auto score = scores[h * cells + c];
      winner = minimum(winner, {score, ranks[c], c, objective.Final(h, c, cells), int32_t(isnan(score))});
    }
  }
  winner = Reduce(reduce_storage).Reduce(winner, minimum);
  // DP has finished using selected/sorted. Borrow its existing allocation,
  // one compact winner per CTA; never an extra request/workspace allocation.
  auto* winners = reinterpret_cast<ViterbiTerminalWinner*>(scratch);
  if (threadIdx.x == 0) winners[blockIdx.x] = winner;
  for (int64_t p = tid; p < h; p += stride) output[p] = -1;
  viterbi_barrier<true>();
  if (tid != 0) return;
  winner = {};
  for (int b = 0; b < gridDim.x; ++b) winner = minimum(winner, winners[b]);
  if (!validity[0]) { status[0] = -3; return; }
  if (winner.nan || winner.score == INFINITY) { status[0] = -3; return; }
  if (winner.score == -INFINITY) { status[0] = -1; return; }
  if (winner.rank < 0 || winner.rank == INT64_MAX || winner.cell == INT64_MAX) {
    status[0] = 0; return;
  }
  int64_t current = winner.cell;
  for (int64_t p = h; p > 0; --p) {
    const auto token = back_tokens[p * cells + current], source = back_cells[p * cells + current];
    if (token < 0 || token >= vocabulary || source < 0 || source >= cells) { status[0] = 0; return; }
    output[p - 1] = token;
    current = source;
  }
  objective.Result(winner.loss);
  status[0] = 1;
}

template <bool TargetMajor, typename Objective = fa_decode::solver::chain::ZeroCutObjective, bool MultiCta = false>
__global__ void persistent_log_viterbi_kernel(
    float* scores, int64_t* back_tokens, int64_t* back_cells,
    int64_t* ranks, const float* maxima, const int64_t* tokens,
    const int32_t* sources, const int32_t* targets, const int32_t* groups,
    const int32_t* target_offsets, const bool* terminal,
    const bool* probability_validity, int32_t* output_status,
    int64_t* output_tokens, int64_t start_cell,
    int64_t horizon, int64_t cells, int64_t group_count,
    int64_t applications, int64_t vocabulary, int sort_count,
    const int32_t* layout_valid = nullptr, Objective objective = {},
    const int64_t* prefix_control = nullptr, const int64_t* round_control = nullptr,
    const int64_t* scalar_selection = nullptr, bool empty_scalar_only = false,
    int64_t* global_storage = nullptr) {
  if (!weighted_round_enabled(round_control)) return;
  static_assert(TargetMajor || !Objective::HasCuts,
                "cut objectives require the target-owned recurrence");
  if constexpr (Objective::HasCuts) {
    // The same BLOCK may contain scalar-free rounds. Select the ordinary
    // branch recurrence entirely on device, before any DP scratch access.
    if (scalar_selection) {
      const bool empty = scalar_selection[0] == 1 && scalar_selection[1] == 0;
      if (empty != empty_scalar_only) return;
    }
  }
  extern __shared__ int64_t storage[];
  int64_t* selected = global_storage ? global_storage : storage;
  int64_t* sorted = selected + sort_count;
  int32_t* dense = reinterpret_cast<int32_t*>(sorted + sort_count);
  __shared__ int local_invalid;
  // The last sixth of the existing 3*sort_count int64 scratch is spare after
  // selected/sorted/dense. It owns the grid verdict and rank-scan tile totals.
  int& invalid = MultiCta ? *reinterpret_cast<int*>(dense + sort_count) : local_invalid;
  constexpr int64_t sentinel = INT64_MAX;
  const int tid = MultiCta ? blockIdx.x * blockDim.x + threadIdx.x : threadIdx.x;
  const int stride = MultiCta ? gridDim.x * blockDim.x : blockDim.x;
  if constexpr (Objective::HasCuts) {
   if (prefix_control) {
    const int64_t code = prefix_control[0], consumed = prefix_control[1];
    const int64_t reason = prefix_control[2], live = prefix_control[3];
    const bool common = consumed >= 0 && consumed <= horizon && live >= 0 &&
                        live <= objective.guide_count;
    const bool complete = code == 1 && (reason >= 0 && reason <= 2) &&
                          ((reason == 0) == (consumed == horizon));
    const bool unsupported = code == 2 && reason == 0 && consumed < horizon;
    if (!common || !(complete || unsupported)) {
      if (!tid) { output_status[0] = -3; objective.Result(-1); }
      for (int64_t p = tid; p < horizon; p += stride) output_tokens[p] = -1;
      return;
    }
   }
   if (prefix_control && prefix_control[0] != 1) {
    // Coverage misses are not invalid compiler transitions. Do not initialize
    // or execute a second DP before the original producer's exact fallback.
    if (!tid) { output_status[0] = prefix_control[0] == 2 ? 2 : -3; objective.Result(-1); }
    for (int64_t p = tid; p < horizon; p += stride) output_tokens[p] = -1;
    return;
   }
  }
  if (layout_valid && !layout_valid[0]) {
    if (!tid) { output_status[0] = -3; objective.Result(-1); }
    for (int64_t p = tid; p < horizon; p += stride) output_tokens[p] = -1;
    return;  // Never read unpublished CSR/backpointer storage.
  }
  if (objective.CoverageStatus() != 1) {
    if (!tid) { output_status[0] = objective.CoverageStatus(); objective.Result(-1); }
    for (int64_t p = tid; p < horizon; p += stride) output_tokens[p] = -1;
    return;
  }
  if (tid == 0) { invalid = 0; objective.Result(-1); }
  if (terminal != nullptr) {
    // The fused entry owns initialization. Every later score/backpointer row
    // is overwritten by the CTA recurrence, so clearing the full reusable
    // workspace on every round is unnecessary.
    for (int64_t c = tid; c < cells; c += stride) {
      scores[c] = c == start_cell ? 0.0 : -INFINITY;
      back_tokens[c] = -1;
      back_cells[c] = -1;
      ranks[c] = c == start_cell ? 0 : sentinel;
      objective.Initial(c, start_cell);
    }
  }
  viterbi_barrier<MultiCta>();
  if (!objective.Validate(horizon, cells, group_count)) atomicExch(&invalid, 1);
  // Validate before any indirect access. Invalidated applications have no
  // semantics and their unused source/group fields need not be valid.
  for (int64_t a = tid; a < applications; a += stride) {
    const int32_t target = targets[a];
    if (target == -1) continue;
    if (target < 0 || target >= cells || sources[a] < 0 ||
        sources[a] >= cells || groups[a] < 0 || groups[a] >= group_count)
      atomicExch(&invalid, 1);
    else if (!objective.ValidateApplication(sources[a], target, groups[a])) atomicExch(&invalid, 1);
  }
  if constexpr (TargetMajor) {
    if (tid == 0 && target_offsets[0] != 0) atomicExch(&invalid, 1);
    for (int64_t c = tid; c < cells; c += stride) {
      const int32_t begin = target_offsets[c], end = target_offsets[c + 1];
      if (begin < 0 || end < begin || end > applications) {
        atomicExch(&invalid, 1);
      } else {
        for (int32_t a = begin; a < end; ++a)
          if (targets[a] != c) atomicExch(&invalid, 1);
      }
    }
    const int32_t end = target_offsets[cells];
    if (end >= 0 && end <= applications) {
      for (int64_t a = end + tid; a < applications; a += stride)
        if (targets[a] != -1) atomicExch(&invalid, 1);
    }
  }
  viterbi_barrier<MultiCta>();
  if (invalid) {
    // The unchanged device backtrace turns this into a failed certificate.
    for (int64_t i = tid; i < horizon * cells; i += stride) {
      scores[cells + i] = -INFINITY;
      back_tokens[cells + i] = -1;
      back_cells[cells + i] = -1;
    }
    for (int64_t c = tid; c < cells; c += stride) ranks[c] = sentinel;
    if (terminal != nullptr) {
      for (int64_t p = tid; p < horizon; p += stride) {
        output_tokens[p] = -1;
      }
      if (tid == 0) {
        output_status[0] = -3;
      }
    }
    return;
  }
  int64_t bound = 0;
  for (int64_t p = 0; p < horizon; ++p) {
    const float* prior = scores + p * cells;
    float* next = scores + (p + 1) * cells;
    int64_t* row_tokens = back_tokens + (p + 1) * cells;
    int64_t* row_cells = back_cells + (p + 1) * cells;
    if constexpr (TargetMajor) {
      // One owner per target, one visit per incoming application. Score max
      // is independent of witness validity: +inf must propagate even when
      // there is no valid rank/token. All readers see the previous ranks;
      // they are updated only after the whole CTA finishes this position.
      for (int64_t c = tid; c < cells; c += stride) {
        float best = -INFINITY;
        int32_t best_loss = Objective::Infinity;
        int64_t best_key = sentinel, best_source = sentinel;
        for (int32_t a = target_offsets[c]; a < target_offsets[c + 1]; ++a) {
          const int32_t source = sources[a], group = groups[a];
          const int64_t numerical = objective.NumericIndex(p, group_count, group);
          const float old = prior[source], weight = maxima[numerical];
          const float candidate = fa_decode::solver::chain::AdjustApplicationScore(
              objective, p, source, group, __fadd_rn(old, weight));
          if (!(old > -INFINITY && weight > -INFINITY) || isnan(candidate)) continue;
          const int32_t loss = objective.Candidate(p, source, group, &invalid, cells);
          if (loss >= Objective::Infinity) continue;
          if (loss < best_loss || (loss == best_loss && candidate > best)) {
            best_loss = loss;
            best = candidate;
            best_key = best_source = sentinel;
          }
          const int64_t token = tokens[numerical], rank = ranks[source];
          if (loss == best_loss && isfinite(candidate) && candidate == best && token >= 0 &&
              token < vocabulary && rank >= 0 && rank <= bound) {
            const int64_t key = rank * vocabulary + token;
            if (key < best_key || (key == best_key && source < best_source)) {
              best_key = key;
              best_source = source;
            }
          }
        }
        next[c] = best;
        selected[c] = best_key;
        row_cells[c] = best_source;
        objective.Store(p, c, best_loss, cells);
      }
    } else {
    for (int64_t c = tid; c < cells; c += stride) {
      next[c] = -INFINITY;
      selected[c] = sentinel;
      row_cells[c] = sentinel;
    }
    viterbi_barrier<MultiCta>();
    for (int64_t a = tid; a < applications; a += stride) {
      const int32_t target = targets[a];
      if (target < 0) continue;
      const float source = prior[sources[a]];
      const float weight = maxima[p * group_count + groups[a]];
      // Match the old score pass: a finite-logit accumulation that overflows
      // to +inf must keep propagating, so terminal validation cannot silently
      // select a different finite path on the next position.
      if (source > -INFINITY && weight > -INFINITY)
        atomic_max_double(next + target, __fadd_rn(source, weight));
    }
    viterbi_barrier<MultiCta>();
    for (int64_t a = tid; a < applications; a += stride) {
      const int32_t target = targets[a];
      if (target < 0) continue;
      const int32_t source = sources[a];
      const int32_t group = groups[a];
      const float candidate = __fadd_rn(prior[source], maxima[p * group_count + group]);
      const int64_t token = tokens[p * group_count + group];
      const int64_t rank = ranks[source];
      if (isfinite(candidate) && candidate == next[target] &&
          token >= 0 && token < vocabulary && rank >= 0 && rank <= bound) {
        const int64_t key = rank * vocabulary + token;
        atomicMin(reinterpret_cast<unsigned long long*>(selected + target),
                  static_cast<unsigned long long>(key));
      }
    }
    viterbi_barrier<MultiCta>();
    // Source cell is only the final tie-breaker. It must never become part
    // of the next prefix rank (equal token histories share the same rank).
    for (int64_t a = tid; a < applications; a += stride) {
      const int32_t target = targets[a];
      if (target < 0) continue;
      const int32_t source = sources[a];
      const int32_t group = groups[a];
      const float candidate = __fadd_rn(prior[source], maxima[p * group_count + group]);
      const int64_t token = tokens[p * group_count + group];
      const int64_t rank = ranks[source];
      if (isfinite(candidate) && candidate == next[target] &&
          token >= 0 && token < vocabulary && rank >= 0 && rank <= bound &&
          rank * vocabulary + token == selected[target]) {
        atomicMin(reinterpret_cast<unsigned long long*>(row_cells + target),
                  static_cast<unsigned long long>(source));
      }
    }
    }
    viterbi_barrier<MultiCta>();
    if constexpr (Objective::HasCuts) {
      // Candidate validation is shared by the whole row, including targets
      // with a finite competing witness. Never turn an invalid semantic
      // edge or overflowing cut into an ordinary unreachable application.
      // The zero-cut MAP instantiation has no extra shared-memory read.
      if (invalid) {
        if (tid == 0) output_status[0] = -3;
        for (int64_t i = tid; i < horizon; i += stride) output_tokens[i] = -1;
        return;
      }
    }
    const int64_t extended = bound * vocabulary + vocabulary - 1;
    const bool compress = p + 1 < horizon &&
        extended > (INT64_MAX - 1 - (vocabulary - 1)) / vocabulary;
    for (int c = tid; c < sort_count; c += stride) {
      const bool valid = c < cells && isfinite(next[c]) &&
          selected[c] < sentinel && row_cells[c] < cells;
      if (c < cells) {
        row_tokens[c] = valid ? selected[c] % vocabulary : -1;
        if (!valid) row_cells[c] = -1;
        if (!compress) ranks[c] = valid ? selected[c] : sentinel;
      }
      sorted[c] = valid ? selected[c] : sentinel;
    }
    viterbi_barrier<MultiCta>();
    if (compress) {
      // Cross-warp exchanges use the owned shared/global scratch. Complete
      // each size's within-warp tail in registers before the dependency barrier.
      for (int64_t size = 2; size <= sort_count; size <<= 1) {
        for (int distance = size >> 1; distance >= 32; distance >>= 1) {
          for (int c = tid; c < sort_count; c += stride) {
            const int partner = c ^ distance;
            if (partner > c) {
              const int64_t a = sorted[c], b = sorted[partner];
              if (((c & size) == 0) ? a > b : a < b) {
                sorted[c] = b;
                sorted[partner] = a;
              }
            }
          }
          viterbi_barrier<MultiCta>();
        }
        for (int base = 0; base < sort_count; base += stride) {
          const int c = base + tid;
          // All 256 threads execute every shuffle, even when sort_count<32
          // or this tile is partial. Inactive lanes carry sentinel; xor
          // distances below32 cannot cross a warp/tile. FULL_MASK is thus
          // valid without a divergent lane guard around the intrinsic.
          long long key = c < sort_count ? sorted[c] : sentinel;
          for (int distance = static_cast<int>((size >> 1) < 16 ? (size >> 1) : 16); distance; distance >>= 1) {
            const long long other = __shfl_xor_sync(0xffffffffu, key, distance);
            const bool take_min = ((c & size) == 0) == ((c & distance) == 0);
            key = take_min ? (key < other ? key : other) : (key > other ? key : other);
          }
          if (c < sort_count) sorted[c] = key;
        }
        viterbi_barrier<MultiCta>();
      }
      if constexpr (MultiCta) {
        // Contiguous CTA tiles preserve dense rank identity, including equal
        // keys straddling CTA boundaries. No single lane scans all states.
        using Scan = cub::BlockScan<int32_t, kThreads>;
        __shared__ typename Scan::TempStorage scan_storage;
        __shared__ int32_t preceding;
        int32_t* totals = dense + sort_count + 1;
        const int chunk = ((sort_count + stride - 1) / stride) * blockDim.x;
        int32_t total = 0;
        for (int base = blockIdx.x * chunk; base < (blockIdx.x + 1) * chunk; base += blockDim.x) {
          const int c = base + threadIdx.x;
          const int32_t fresh = c < sort_count && sorted[c] != sentinel &&
              (c == 0 || sorted[c] != sorted[c - 1]);
          int32_t inclusive, aggregate;
          Scan(scan_storage).InclusiveSum(fresh, inclusive, aggregate);
          if (c < sort_count) dense[c] = total + inclusive - 1;
          total += aggregate;
          __syncthreads();  // Only this CTA reuses its scan temp storage.
        }
        if (threadIdx.x == 0) totals[blockIdx.x] = total;
        viterbi_barrier<true>();
        if (threadIdx.x == 0) {
          preceding = 0;
          for (int b = 0; b < blockIdx.x; ++b) preceding += totals[b];
        }
        __syncthreads();
        for (int c = blockIdx.x * chunk + threadIdx.x;
             c < min(sort_count, int((blockIdx.x + 1) * chunk)); c += blockDim.x)
          dense[c] += preceding;
      } else {
        if (tid == 0) {
          int32_t rank = -1;
          int64_t previous = -1;
          for (int c = 0; c < sort_count; ++c) {
            const int64_t key = sorted[c];
            if (key != sentinel && key != previous) ++rank;
            dense[c] = rank;
            previous = key;
          }
        }
      }
      viterbi_barrier<MultiCta>();
      for (int64_t c = tid; c < cells; c += stride) {
        const int64_t key = selected[c];
        if (row_cells[c] < 0 || key == sentinel) {
          ranks[c] = sentinel;
          continue;
        }
        int lo = 0, hi = sort_count;
        while (lo < hi) {
          const int mid = lo + (hi - lo) / 2;
          if (sorted[mid] < key) lo = mid + 1;
          else hi = mid;
        }
        ranks[c] = dense[lo];
      }
    }
    viterbi_barrier<MultiCta>();
    bound = compress ? cells - 1 : extended;
  }
  if constexpr (MultiCta) {
    if (terminal != nullptr) {
      finish_multicta_viterbi(scores, ranks, back_tokens, back_cells, terminal,
          probability_validity, output_status, output_tokens, horizon, cells, vocabulary, selected, objective);
      return;
    }
  }
  if (terminal != nullptr && tid == 0) {
    // Finish on this CTA: terminal score, exact lexicographic rank/cell and
    // backtrace all consume the DP rows while they are still authoritative.
    // Fully overwrite a reused output before validating any witness.
    for (int64_t p = 0; p < horizon; ++p) output_tokens[p] = -1;
    if (!probability_validity[0]) {
      output_status[0] = -3;
      return;
    }
    const float* final_scores = scores + horizon * cells;
    float best_score = -INFINITY;
    int32_t best_loss = Objective::Infinity;
    bool nan_score = false;
    for (int64_t c = 0; c < cells; ++c) {
      if (!terminal[c]) continue;
      const float score = final_scores[c];
      const int32_t loss = objective.Final(horizon, c, cells);
      nan_score |= isnan(score);
      if (loss < best_loss || (loss == best_loss && score > best_score)) {
        best_loss = loss; best_score = score;
      }
    }
    if (nan_score || best_score == INFINITY) {
      output_status[0] = -3;
      return;
    }
    if (best_score == -INFINITY) {
      output_status[0] = -1;
      return;
    }
    int64_t best_rank = sentinel;
    for (int64_t c = 0; c < cells; ++c) {
      if (terminal[c] && objective.Final(horizon, c, cells) == best_loss &&
          final_scores[c] == best_score && ranks[c] < best_rank) {
        best_rank = ranks[c];
      }
    }
    // A finite terminal score without an exact prefix rank is an incomplete
    // witness, never permission to select a non-winning sentinel cell.
    if (best_rank < 0 || best_rank == sentinel) {
      output_status[0] = 0;
      return;
    }
    int64_t current = sentinel;
    for (int64_t c = 0; c < cells; ++c) {
      if (terminal[c] && objective.Final(horizon, c, cells) == best_loss && final_scores[c] == best_score &&
          ranks[c] == best_rank) {
        current = c;
        break;
      }
    }
    if (current == sentinel) {
      output_status[0] = 0;
      return;
    }
    for (int64_t position = horizon; position > 0; --position) {
      const int64_t index = position * cells + current;
      const int64_t token = back_tokens[index];
      const int64_t following = back_cells[index];
      if (token < 0 || token >= vocabulary || following < 0 ||
          following >= cells) {
        output_status[0] = 0;
        return;
      }
      output_tokens[position - 1] = token;
      current = following;
    }
    objective.Result(best_loss);
    output_status[0] = 1;
  }
}


int persistent_viterbi_cell_capacity(int device) {
  static std::mutex mutex; static std::map<int,int> cached;
  std::lock_guard<std::mutex> lock(mutex);
  if(cached.count(device)) return cached[device];
  cudaDeviceProp properties{}; C10_CUDA_CHECK(cudaGetDeviceProperties(&properties,device));
  cudaFuncAttributes attributes{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes,persistent_log_viterbi_kernel<true>));
  int cells=1,available=properties.sharedMemPerBlockOptin-attributes.sharedSizeBytes;
  while(cells<kPersistentViterbiCells && cells*2*20<=available)cells*=2;
  TORCH_CHECK(cells*20<=available,"persistent shared-memory capacity");
  C10_CUDA_CHECK(cudaFuncSetAttribute(persistent_log_viterbi_kernel<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,cells*20));
  return cached[device]=cells;
}
void launch_fp32(cudaStream_t stream,float* scores,int64_t* back_tokens,int64_t* back_cells,
    int64_t* ranks,const float* maxima,const int64_t* tokens,const int32_t* sources,
    const int32_t* targets,const int32_t* groups,const int32_t* offsets,const bool* terminal,
    const bool* valid,int32_t* status,int64_t* output,int64_t start,int64_t h,int64_t c,
    int64_t g,int64_t a,int64_t vocab,int sort,const int32_t* layout,const int64_t* control) {
  using Objective=fa_decode::solver::chain::ZeroCutObjective;
  bool global=c>persistent_viterbi_cell_capacity(c10::cuda::current_device());
  Objective objective{};const int64_t* prefix=nullptr;const int64_t* scalar=nullptr;bool empty=false;
  int64_t* scratch=global?ranks+c:nullptr;
  if(global) {
    cudaDeviceProp prop{};C10_CUDA_CHECK(cudaGetDeviceProperties(&prop,c10::cuda::current_device()));
    int resident=0;C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,persistent_log_viterbi_kernel<true,Objective,true>,kThreads,0));
    int blocks=std::min<int64_t>(resident>0&&prop.cooperativeLaunch?prop.multiProcessorCount:0,(c+kThreads-1)/kThreads);
    if(blocks>1) {
      void* args[]={&scores,&back_tokens,&back_cells,&ranks,&maxima,&tokens,&sources,&targets,&groups,&offsets,&terminal,&valid,&status,&output,&start,&h,&c,&g,&a,&vocab,&sort,&layout,&objective,&prefix,&control,&scalar,&empty,&scratch};
      C10_CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(persistent_log_viterbi_kernel<true,Objective,true>),dim3(blocks),dim3(kThreads),args,0,stream));return;
    }
  }
  persistent_log_viterbi_kernel<true><<<1,kThreads,global?0:sort*20,stream>>>(scores,back_tokens,back_cells,ranks,maxima,tokens,sources,targets,groups,offsets,terminal,valid,status,output,start,h,c,g,a,vocab,sort,layout,{},nullptr,control,nullptr,false,scratch);
}
void check_cuda_contiguous(const torch::Tensor& v,const char* n){TORCH_CHECK(v.is_cuda()&&v.is_contiguous(),n," CUDA contiguous");}
void check_int32(const torch::Tensor& v,const char* n){check_cuda_contiguous(v,n);TORCH_CHECK(v.scalar_type()==torch::kInt32,n," int32");}
void check_int64(const torch::Tensor& v,const char* n){check_cuda_contiguous(v,n);TORCH_CHECK(v.scalar_type()==torch::kInt64,n," int64");}
struct DeleteDictionaryView {
  const uint32_t* tokens = nullptr;
  const uint32_t* classes = nullptr;
  const uint8_t* rows = nullptr;
  const bool* terminal = nullptr;
  const int32_t* sources = nullptr;
  const int32_t* targets = nullptr;
  const int32_t* groups = nullptr;
  int64_t horizon = 0, cell_count = 0, application_count = 0;
  int64_t group_count = 0, class_count = 0, token_count = 0, start_cell = 0;
  const uint32_t* group_predicates = nullptr;
  int64_t predicate_count = 0;
  __host__ __device__ int64_t RowBytes() const {
    return ((predicate_count ? predicate_count : group_count) + 7) / 8;
  }
  __device__ bool Supports(int64_t cls, int64_t group) const {
    return packed_predicate_support(rows, cls, RowBytes(), group, group_predicates);
  }
};

// The numerical controllers own storage once per BLOCK; the reusable CSR
// primitive itself sees only raw pointers, sizes and the authoritative stream.
struct StableApplicationCsrBacking {
  torch::Tensor columns, temporary;
  fa_decode::solver::StableCsrWorkspace view{};
};

size_t stable_application_csr_bytes(int64_t count) {
  TORCH_CHECK(count >= 0 && count <= INT32_MAX, "application CSR count overflow");
  size_t temporary = 0;
  C10_CUDA_CHECK(fa_decode::solver::StableCsrTemporaryBytes(static_cast<int32_t>(count), &temporary));
  return temporary;
}

StableApplicationCsrBacking allocate_application_csr(
    int64_t count, size_t temporary_bytes, const torch::TensorOptions& options) {
  StableApplicationCsrBacking backing;
  backing.columns = torch::empty({3, count}, options.dtype(torch::kInt32));
  backing.temporary = torch::empty({int64_t(temporary_bytes)}, options.dtype(torch::kUInt8));
  auto* data = backing.columns.data_ptr<int32_t>();
  backing.view = {data, count ? data + count : data, count ? data + 2 * count : data,
      backing.temporary.data_ptr(), temporary_bytes, static_cast<int32_t>(count)};
  return backing;
}


struct PlannerViterbiContext {
  pybind11::object bridge_owner;
  FaDecodePlannerDmaBridgeV1* bridge = nullptr;
  FaDecodePlannerDeviceViewV1 view{};
  DeleteDictionaryView dictionary{};
  std::vector<torch::Tensor> inputs, work;
  StableApplicationCsrBacking csr;
  torch::Tensor application_permutation;
  std::array<const void*, 5> input_addresses{};
  int64_t vocabulary = 0;
  torch::ScalarType score_dtype = torch::kFloat32;
};
constexpr const char* kPlannerViterbiContext = "dconstrain._core.planner_viterbi.fp32.v1";

__global__ void count_map_dictionary_kernel(
    DeleteDictionaryView view, int64_t vocabulary, int32_t* class_offsets,
    int32_t* valid) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < view.token_count) {
    const uint32_t token = view.tokens[i], cls = view.classes[i];
    if (token >= vocabulary || cls >= view.class_count ||
        (i && view.tokens[i - 1] >= token)) atomicExch(valid, 0);
    else atomicAdd(class_offsets + cls + 1, 1);
  }
  if (i < view.application_count) {
    const int32_t target = view.targets[i];
    if (target < 0 || target >= view.cell_count || view.sources[i] < 0 ||
        view.sources[i] >= view.cell_count || view.groups[i] < 0 ||
        view.groups[i] >= view.group_count) atomicExch(valid, 0);
  }
}

__global__ void prefix_map_dictionary_kernel(
    int32_t* class_offsets, int32_t* cursors, int64_t classes) {
  if (threadIdx.x == 0) {
    for (int64_t i = 1; i <= classes; ++i) class_offsets[i] += class_offsets[i - 1];
    for (int64_t i = 0; i < classes; ++i) cursors[i] = class_offsets[i];
  }
}

__global__ void fill_map_dictionary_kernel(
    DeleteDictionaryView view, int32_t* cursors, int32_t* members,
    const int32_t* application_permutation, int32_t* sources, int32_t* targets,
    int32_t* groups, const int32_t* valid) {
  if (!valid[0]) return;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < view.token_count)
    members[atomicAdd(cursors + view.classes[i], 1)] = i;
  if (i < view.application_count) {
    const int32_t application = application_permutation[i];
    sources[i] = view.sources[application]; targets[i] = view.targets[application];
    groups[i] = view.groups[application];
  }
}

__device__ inline void map_warp_max(float& best, int64_t& token) {
  fa_decode::solver::reduction::WarpArgMax(best, token);
}

template <typename scalar_t>
__global__ void map_class_maxima_tiled_kernel(
    const scalar_t* scores, const uint32_t* tokens, const int32_t* offsets,
    const int32_t* members, float* maxima, int64_t* selected,
    const int32_t* valid, int64_t vocabulary, int64_t classes, const int64_t* round_control = nullptr,
    const int64_t* excluded = nullptr, bool probability_domain = false,
    const int64_t* scalar_selection = nullptr) {
  if (!weighted_round_enabled(round_control)) return;
  if (scalar_selection && (scalar_selection[0] != 1 || scalar_selection[1] <= 0)) return;
  __shared__ float values[kThreads];
  __shared__ int64_t ids[kThreads];
  constexpr int tile = kThreads / 32;
  const int64_t row = blockIdx.y, first = int64_t(blockIdx.x) * tile;
  const int tid = threadIdx.x, lane = tid & 31;
  // Small classes use a warp, eight per CTA. An unusually large/default class
  // uses the whole CTA instead of serializing its members through one warp.
  // All branches in this loop are CTA-uniform, including the invalid case.
  for (int j = 0; j < tile && first + j < classes; ++j) {
    const int64_t cls = first + j;
    if (!valid[0] || offsets[cls + 1] - offsets[cls] <= kThreads) continue;
    float best = -INFINITY; int64_t token = INT64_MAX;
    for (int32_t i = offsets[cls] + tid; i < offsets[cls + 1]; i += kThreads) {
      const int64_t t = tokens[members[i]];
      const float value = excluded && t == excluded[row] ? (probability_domain ? 0.0 : -INFINITY) :
          static_cast<float>(scores[row * vocabulary + t]);
      if (value > best || (value == best && t < token)) { best = value; token = t; }
    }
    fa_decode::solver::reduction::BlockArgMax<kThreads>(best, token, values, ids);
    if (!tid) { maxima[row * classes + cls] = best; selected[row * classes + cls] = token; }
    __syncthreads();
  }
  const int64_t cls = first + tid / 32;
  if (cls >= classes) return;  // Whole warp inactive.
  if (valid[0] && offsets[cls + 1] - offsets[cls] > kThreads) return;
  float best = -INFINITY; int64_t token = INT64_MAX;
  if (valid[0]) for (int32_t i = offsets[cls] + lane; i < offsets[cls + 1]; i += 32) {
    const int64_t t = tokens[members[i]];
    const float value = excluded && t == excluded[row] ? (probability_domain ? 0.0 : -INFINITY) :
        static_cast<float>(scores[row * vocabulary + t]);
    if (value > best || (value == best && t < token)) { best = value; token = t; }
  }
  map_warp_max(best, token);
  if (!lane) { maxima[row * classes + cls] = best; selected[row * classes + cls] = token; }
}

__global__ void transpose_map_group_classes_kernel(
    const uint8_t* packed, uint32_t* group_classes, const int32_t* valid,
    int64_t groups, int64_t classes, int64_t row_bytes,
    const uint32_t* group_predicates = nullptr, const bool* native_valid = nullptr) {
  const int64_t word = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int64_t words = (classes + 31) / 32;
  if (word >= groups * words) return;  // Whole warp inactive.
  const int lane = threadIdx.x & 31;
  const int64_t group = word / words, cls = (word % words) * 32 + lane;
  const bool member = (valid ? valid[0] : native_valid[0]) && cls < classes &&
      packed_predicate_support(packed, cls, row_bytes, group, group_predicates);
  const uint32_t bits = __ballot_sync(0xffffffff, member);
  if (!lane) group_classes[word] = bits;
}

__global__ void map_group_maxima_kernel(
    const uint32_t* group_classes, const float* class_maxima, const int64_t* class_tokens,
    float* maxima, int64_t* tokens, const int32_t* layout_valid,
    const int32_t* invalid_rows, const float* normalizers, bool* valid,
    int64_t horizon, int64_t groups, int64_t classes, bool check_normalizers,
    const int64_t* round_control = nullptr, int64_t output_stride = 0, bool publish_valid = true,
    const int64_t* scalar_selection = nullptr) {
  if (!weighted_round_enabled(round_control)) return;
  if (scalar_selection && (scalar_selection[0] != 1 || scalar_selection[1] <= 0)) return;
  const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (i == 0 && !lane && publish_valid) {
    bool ok = layout_valid[0];
    for (int64_t p = 0; p < horizon; ++p)
      ok = ok && !invalid_rows[p] && (!check_normalizers || isfinite(normalizers[p]) || normalizers[p] == -INFINITY);
    valid[0] = ok;
  }
  if (i >= horizon * groups) return;
  const int64_t p = i / groups, g = i % groups, words = (classes + 31) / 32;
  float best = -INFINITY;
  int64_t token = INT64_MAX;
  for (int64_t word = lane; word < words; word += 32) {
    uint32_t bits = group_classes[g * words + word];
    while (bits) {
      const int64_t cls = word * 32 + __ffs(bits) - 1;
      const float value = class_maxima[p * classes + cls];
      const int64_t t = class_tokens[p * classes + cls];
      if (value > best || (value == best && t < token)) { best = value; token = t; }
      bits &= bits - 1;
    }
  }
  map_warp_max(best, token);
  if (!lane) {
    const int64_t out = output_stride ? p * output_stride + g : i;
    maxima[out] = best; tokens[out] = token == INT64_MAX ? -1 : token;
  }
}

pybind11::object make_planner_numerical_context(
    pybind11::capsule bridge_capsule, torch::Tensor scores, torch::Tensor normalizers,
    torch::Tensor invalid_rows, torch::Tensor tokens, torch::Tensor status,
    int full_mode = 0) {
  TORCH_CHECK(full_mode == 0, "FP32 extension supports ordinary MAP only");
  check_cuda_contiguous(scores, "MAP scores"); check_int32(invalid_rows, "MAP invalid rows");
  check_int64(tokens, "MAP tokens"); check_int32(status, "MAP status");
  const bool has_confidence = normalizers.defined();
  if (has_confidence) check_cuda_contiguous(normalizers, "MAP normalizers");
  TORCH_CHECK(scores.dim() == 2 && (scores.scalar_type() == torch::kFloat32) &&
      invalid_rows.dim() == 1 && invalid_rows.numel() == scores.size(0) &&
      tokens.sizes() == invalid_rows.sizes() &&
      (has_confidence ? (normalizers.scalar_type() == torch::kFloat32 &&
          normalizers.sizes() == invalid_rows.sizes()) : full_mode == 0) &&
      status.dim() == 0 && scores.size(1) > 0, "MAP caller buffers shape/dtype");
  std::vector<torch::Tensor> input = {scores, normalizers, invalid_rows, tokens, status};
  for (size_t i = 0; i < input.size(); ++i) {
    if (!input[i].defined()) continue;
    TORCH_CHECK(input[i].device() == scores.device(), "MAP caller buffers device");
    const auto p = reinterpret_cast<uintptr_t>(input[i].data_ptr()), end = p + input[i].nbytes();
    for (size_t j = 0; j < i; ++j) {
      if (!input[j].defined()) continue;
      const auto q = reinterpret_cast<uintptr_t>(input[j].data_ptr());
      TORCH_CHECK(end <= q || q + input[j].nbytes() <= p, "MAP caller buffers alias");
    }
  }
  auto* bridge = static_cast<FaDecodePlannerDmaBridgeV1*>(
      PyCapsule_GetPointer(bridge_capsule.ptr(), FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE));
  TORCH_CHECK(bridge && bridge->abi_version == FA_DECODE_PLANNER_DMA_BRIDGE_ABI &&
      bridge->context && bridge->wait_on_stream && bridge->record_consumption &&
      bridge->abort_consumption, "MAP planner bridge ABI");
  const c10::cuda::CUDAGuard guard(scores.device());
  const auto stream = at::cuda::getCurrentCUDAStream(scores.get_device()).stream();
  FaDecodePlannerDeviceViewV1 view{};
  const int result = WaitPlannerView(bridge, reinterpret_cast<uintptr_t>(stream), &view);
  // Only explicit capacity or absent Graph release is an exact fallback.
  if (result == 1 || result == 7 || result == 11) return pybind11::none();
  TORCH_CHECK(result == 5, "MAP planner ticket cannot be consumed: ", result);
  PlannerConsumptionGuard consumption(bridge, stream);
  const uint64_t h = view.horizon, c = view.cell_count, a = view.application_count;
  const uint64_t g = view.group_count, k = view.packed_class_count, t = view.token_id_count;
  TORCH_CHECK(h == static_cast<uint64_t>(scores.size(0)) && c && g && k && t &&
      view.start_cell < c && view.device_address && view.input_bytes &&
      view.input_bytes <= view.logical_bytes && view.packed_row_byte_count ==
          k * ((uint64_t(view.predicate_count ? view.predicate_count : g) + 7) / 8),
      "MAP planner geometry mismatch");
  TORCH_CHECK(scores.size(1) <= (INT64_MAX - 1) / int64_t(c), "MAP prefix rank overflow");
  const auto within = [&](uint64_t offset, uint64_t bytes, uint64_t align) {
    return offset % align == 0 && offset <= view.input_bytes && bytes <= view.input_bytes - offset;
  };
  TORCH_CHECK(within(view.token_ids_offset, t * 4, 4) && within(view.token_class_ids_offset, t * 4, 4) &&
      PlannerApplicationsWithin(view) && within(view.terminal_offset, c, 1) &&
      within(view.packed_rows_offset, view.packed_row_byte_count, 1) &&
      (!view.predicate_count || within(view.group_predicate_ids_offset, g * 4, 4)), "MAP planner descriptor range");
  for (const auto& value : input) {
    if (!value.defined()) continue;
    const auto p = reinterpret_cast<uintptr_t>(value.data_ptr());
    TORCH_CHECK(p + value.nbytes() <= view.device_address || p >= view.device_address + view.logical_bytes,
        "MAP buffers alias native slab");
  }
  const uint64_t cells = (h + 1) * c;
  const bool witness = full_mode == 0 || (full_mode & 8);
  const uint64_t extra = full_mode ?
      (h * (k + g) + ((full_mode & 1) ? cells : 0) + cells +
       ((full_mode & 4) ? h * g + h * 4 : 0) + 2) * 8 +
      h * (4 + 4 + 8) + 4 + (c + 1 + a) * 4 +
      ((full_mode & 4) ? (g + 1 + a) * 4 : 0) : 0;
  // Full additionally owns source CSR, and group CSR only for marginal queries.
  const uint64_t bytes = (k + c + 2) * 4 + t * 4 + (k + c) * 4 + a * 12 +
      (witness ? h * (k + g) * 12 + cells * 20 + viterbi_rank_elements(c) * 8 : 0) + 5 +
      g * ((k + 31) / 32) * 4 + extra;
  // Gemma uses H=256. MAP workspace and recurrence are dynamically sized.
  // Keep the original H<=128 limit for posterior/sampling modes.
  if (h > (full_mode == 0 ? 256u : 128u) || c > kGlobalViterbiCells || k > INT32_MAX || a > INT32_MAX ||
      t > INT32_MAX || g > INT32_MAX || bytes > kNativeLayoutMaxBytes ||
      view.logical_bytes > kNativeLayoutMaxBytes) {
    TORCH_CHECK(consumption.Finish() == 5, "MAP unsupported consumption failed");
    return pybind11::none();
  }
  const size_t csr_temporary = stable_application_csr_bytes(a);
  const uint64_t csr_bytes = a * 16 + csr_temporary;  // keys/sorted/ids + permutation.
  if (bytes + csr_bytes > kNativeLayoutMaxBytes - view.logical_bytes) {
    TORCH_CHECK(consumption.Finish() == 5, "MAP CSR capacity consumption failed");
    return pybind11::none();
  }
  auto context = std::make_unique<PlannerViterbiContext>();
  context->bridge_owner = bridge_capsule; context->bridge = bridge; context->view = view;
  context->vocabulary = scores.size(1); context->inputs = std::move(input);
  context->score_dtype = scores.scalar_type();
  for (size_t i = 0; i < 5; ++i)
    context->input_addresses[i] = context->inputs[i].defined() ? context->inputs[i].data_ptr() : nullptr;
  const auto* base = reinterpret_cast<const uint8_t*>(view.device_address);
  context->dictionary = {reinterpret_cast<const uint32_t*>(base + view.token_ids_offset),
      reinterpret_cast<const uint32_t*>(base + view.token_class_ids_offset), base + view.packed_rows_offset,
      reinterpret_cast<const bool*>(base + view.terminal_offset),
      reinterpret_cast<const int32_t*>(base + view.application_sources_offset),
      reinterpret_cast<const int32_t*>(base + view.application_targets_offset),
      reinterpret_cast<const int32_t*>(base + view.application_groups_offset),
      int64_t(h), int64_t(c), int64_t(a), int64_t(g), int64_t(k), int64_t(t), view.start_cell,
      view.predicate_count ? reinterpret_cast<const uint32_t*>(base + view.group_predicate_ids_offset) : nullptr,
      view.predicate_count};
  const auto empty = [&](std::initializer_list<int64_t> shape, torch::ScalarType dtype) {
    return torch::empty(shape, scores.options().dtype(dtype));
  };
  const auto ints = scores.options().dtype(torch::kInt32);
  context->work = {
      torch::zeros({int64_t(k + 1)}, ints), torch::zeros({int64_t(c + 1)}, ints),
      empty({int64_t(k + c)}, torch::kInt32), empty({int64_t(t)}, torch::kInt32),
      full_mode ? torch::zeros({int64_t(a)}, ints) : empty({int64_t(a)}, torch::kInt32),
      full_mode ? torch::zeros({int64_t(a)}, ints) : empty({int64_t(a)}, torch::kInt32),
      full_mode ? torch::zeros({int64_t(a)}, ints) : empty({int64_t(a)}, torch::kInt32),
      empty({witness ? int64_t(h) : 0, int64_t(k)}, torch::kFloat32), empty({witness ? int64_t(h) : 0, int64_t(k)}, torch::kInt64),
      empty({witness ? int64_t(h) : 0, int64_t(g)}, torch::kFloat32), empty({witness ? int64_t(h) : 0, int64_t(g)}, torch::kInt64),
      torch::ones({}, ints), empty({}, torch::kBool),
      empty({witness ? int64_t(h + 1) : 0, int64_t(c)}, torch::kFloat32),
      empty({witness ? int64_t(h + 1) : 0, int64_t(c)}, torch::kInt64),
      empty({witness ? int64_t(h + 1) : 0, int64_t(c)}, torch::kInt64), empty({witness ? viterbi_rank_elements(c) : 0}, torch::kInt64),
      empty({int64_t(g), int64_t((k + 31) / 32)}, torch::kInt32)};
  context->csr = allocate_application_csr(a, csr_temporary, scores.options());
  context->application_permutation = empty({int64_t(a)}, torch::kInt32);
  const auto& w = context->work;
  const int grid = (std::max(t, a) + kThreads - 1) / kThreads;
  count_map_dictionary_kernel<<<grid, kThreads, 0, stream>>>(context->dictionary, scores.size(1),
      w[0].data_ptr<int32_t>(), w[11].data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(fa_decode::solver::BuildStableApplicationCsr(context->dictionary.targets, a, c,
      w[1].data_ptr<int32_t>(), context->application_permutation.data_ptr<int32_t>(),
      w[11].data_ptr<int32_t>(), context->csr.view, stream));
  prefix_map_dictionary_kernel<<<1, 1, 0, stream>>>(w[0].data_ptr<int32_t>(), w[2].data_ptr<int32_t>(), k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  fill_map_dictionary_kernel<<<grid, kThreads, 0, stream>>>(context->dictionary, w[2].data_ptr<int32_t>(),
      w[3].data_ptr<int32_t>(), context->application_permutation.data_ptr<int32_t>(),
      w[4].data_ptr<int32_t>(), w[5].data_ptr<int32_t>(),
      w[6].data_ptr<int32_t>(), w[11].data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const int64_t group_words = g * ((k + 31) / 32);
  transpose_map_group_classes_kernel<<<(group_words + kThreads / 32 - 1) / (kThreads / 32), kThreads, 0, stream>>>(
      context->dictionary.rows, reinterpret_cast<uint32_t*>(w[17].data_ptr<int32_t>()),
      w[11].data_ptr<int32_t>(), g, k, context->dictionary.RowBytes(), context->dictionary.group_predicates);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(consumption.Finish() == 5, "MAP preparation consumption failed");
  return pybind11::capsule(context.release(), kPlannerViterbiContext, [](PyObject* object) {
    delete static_cast<PlannerViterbiContext*>(PyCapsule_GetPointer(object, kPlannerViterbiContext));
  });
}

pybind11::object make_planner_viterbi_context(
    pybind11::capsule bridge, torch::Tensor scores, c10::optional<torch::Tensor> normalizers,
    torch::Tensor invalid_rows, torch::Tensor tokens, torch::Tensor status) {
  return make_planner_numerical_context(
      bridge, scores, normalizers.value_or(torch::Tensor()), invalid_rows, tokens, status);
}

void run_planner_viterbi_impl(pybind11::capsule capsule, torch::Tensor tape = {},
    int64_t mask = -1, int64_t del = -1, int64_t split = -1, int64_t argument_begin = -1,
    bool scalar_guard = true, c10::optional<torch::Tensor> round_control = c10::nullopt) {
  auto* context = static_cast<PlannerViterbiContext*>(PyCapsule_GetPointer(capsule.ptr(), kPlannerViterbiContext));
  TORCH_CHECK(context && context->bridge, "MAP context is invalid");
  const auto& in = context->inputs;
  const auto& w = context->work;
  const auto& old = context->view;
  const auto* control = checked_round_control(round_control, {in[0], in[1], in[2], in[3], in[4]});
  for (size_t i = 0; i < 5; ++i) {
    if (i == 1 && context->input_addresses[i] == nullptr) {
      TORCH_CHECK(!in[i].defined(), "tokens-only MAP objective changed");
      continue;
    }
    TORCH_CHECK(in[i].is_contiguous() && in[i].device() == in[0].device() &&
        in[i].data_ptr() == context->input_addresses[i] &&
        in[i].dim() == (i == 0 ? 2 : i == 4 ? 0 : 1) &&
        (i != 0 || (in[i].size(0) == old.horizon && in[i].size(1) == context->vocabulary)) &&
        in[i].scalar_type() == (i == 0 ? context->score_dtype : i == 1 ? torch::kFloat32 :
                               i == 3 ? torch::kInt64 : torch::kInt32) &&
        in[i].storage_offset() * in[i].element_size() + in[i].nbytes() <= in[i].storage().nbytes() &&
        in[i].numel() == (i == 0 ? int64_t(old.horizon) * context->vocabulary : i == 4 ? 1 : old.horizon),
        "MAP input storage changed");
  }
  const c10::cuda::CUDAGuard guard(in[0].device());
  const auto stream = at::cuda::getCurrentCUDAStream(in[0].get_device()).stream();
  FaDecodePlannerDeviceViewV1 now{};
  const int status = WaitPlannerView(context->bridge, reinterpret_cast<uintptr_t>(stream), &now);
  TORCH_CHECK(status == 5, "MAP planner ticket stale/canceled: ", status);
  PlannerConsumptionGuard consumption(context->bridge, stream);
  TORCH_CHECK(now.device_address == old.device_address && now.input_bytes == old.input_bytes &&
      now.horizon == old.horizon && now.cell_count == old.cell_count && now.start_cell == old.start_cell &&
      now.application_count == old.application_count && now.group_count == old.group_count &&
      now.packed_class_count == old.packed_class_count && now.token_id_count == old.token_id_count &&
      now.token_ids_offset == old.token_ids_offset && now.token_class_ids_offset == old.token_class_ids_offset &&
      now.packed_rows_offset == old.packed_rows_offset && now.terminal_offset == old.terminal_offset &&
      now.predicate_count == old.predicate_count && now.group_predicate_ids_offset == old.group_predicate_ids_offset &&
      now.sampling_index_bytes == old.sampling_index_bytes &&
      now.application_sources_offset == old.application_sources_offset &&
      now.application_targets_offset == old.application_targets_offset && now.application_groups_offset == old.application_groups_offset &&
      now.sampling_group_offsets == old.sampling_group_offsets &&
      now.sampling_group_labels_offset == old.sampling_group_labels_offset &&
      now.sampling_global_labels_offset == old.sampling_global_labels_offset &&
      now.sampling_group_origins_offset == old.sampling_group_origins_offset &&
      now.sampling_public_group_count == old.sampling_public_group_count &&
      now.sampling_edge_label_count == old.sampling_edge_label_count &&
      now.sampling_label_count == old.sampling_label_count,
      "MAP native descriptor changed");
  const int64_t h = old.horizon, c = old.cell_count, g = old.group_count, k = old.packed_class_count;
  TORCH_CHECK(!tape.defined(),"ordinary FP32 MAP only");
  const auto* round_valid=w[11].data_ptr<int32_t>();
  AT_DISPATCH_FLOATING_TYPES(in[0].scalar_type(), "planner_map_class_maxima", [&] {
    map_class_maxima_tiled_kernel<<<dim3((k + kThreads / 32 - 1) / (kThreads / 32), h), kThreads, 0, stream>>>(in[0].data_ptr<scalar_t>(),
        context->dictionary.tokens, w[0].data_ptr<int32_t>(), w[3].data_ptr<int32_t>(),
        w[7].data_ptr<float>(), w[8].data_ptr<int64_t>(), round_valid, context->vocabulary, k, control);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  map_group_maxima_kernel<<<(h * g + kThreads / 32 - 1) / (kThreads / 32), kThreads, 0, stream>>>(
      reinterpret_cast<uint32_t*>(w[17].data_ptr<int32_t>()), w[7].data_ptr<float>(), w[8].data_ptr<int64_t>(),
      w[9].data_ptr<float>(), w[10].data_ptr<int64_t>(), round_valid,
      in[2].data_ptr<int32_t>(), in[1].defined() ? in[1].data_ptr<float>() : nullptr,
      w[12].data_ptr<bool>(), h, g, k,
      in[1].defined() && in[0].scalar_type() == torch::kFloat32, control);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int sort_count = 1; while (sort_count < c) sort_count <<= 1;

  launch_fp32(stream,w[13].data_ptr<float>(),w[14].data_ptr<int64_t>(),w[15].data_ptr<int64_t>(),
      w[16].data_ptr<int64_t>(),w[9].data_ptr<float>(),w[10].data_ptr<int64_t>(),
      w[4].data_ptr<int32_t>(),w[5].data_ptr<int32_t>(),w[6].data_ptr<int32_t>(),
      w[1].data_ptr<int32_t>(),context->dictionary.terminal,w[12].data_ptr<bool>(),
      in[4].data_ptr<int32_t>(),in[3].data_ptr<int64_t>(),old.start_cell,h,c,g,
      old.application_count,context->vocabulary,sort_count,w[11].data_ptr<int32_t>(),control);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(consumption.Finish() == 5, "MAP round consumption failed");
}


void run_planner_viterbi_into(pybind11::capsule capsule){run_planner_viterbi_impl(capsule);}
void run_prepared_planner_viterbi_into(pybind11::capsule capsule,torch::Tensor control){run_planner_viterbi_impl(capsule,{},-1,-1,-1,-1,true,control);}
pybind11::dict context_info(pybind11::capsule capsule) {
  auto* c=static_cast<PlannerViterbiContext*>(PyCapsule_GetPointer(capsule.ptr(),kPlannerViterbiContext));
  TORCH_CHECK(c,"FP32 context");pybind11::dict d;d["dtype"]="float32";d["horizon"]=c->view.horizon;
  d["cells"]=c->view.cell_count;d["applications"]=c->view.application_count;d["groups"]=c->view.group_count;d["classes"]=c->view.packed_class_count;
  d["tie_rule"]="original lexicographic token-prefix rank, then source/cell";
  int64_t bytes=0;for(auto& t:c->work)bytes+=t.nbytes();d["work_bytes"]=bytes;
  d["class_dtype"]=c->work[7].scalar_type()==torch::kFloat32?"float32":"unexpected";
  d["group_dtype"]=c->work[9].scalar_type()==torch::kFloat32?"float32":"unexpected";
  d["dp_dtype"]=c->work[13].scalar_type()==torch::kFloat32?"float32":"unexpected";return d;
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("make_planner_viterbi_context",&make_planner_viterbi_context);
  m.def("run_planner_viterbi_into",&run_planner_viterbi_into);
  m.def("run_prepared_planner_viterbi_into",&run_prepared_planner_viterbi_into);
  m.def("context_info",&context_info);
  m.def("is_context",[](pybind11::capsule c){return bool(PyCapsule_IsValid(c.ptr(),kPlannerViterbiContext));});
}
