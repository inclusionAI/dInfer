// Include ATen's wrapped CUB before any header can instantiate global CUB.
// ScanUtils and the existing CUB primitives must share a single namespace.
#ifndef CUB_WRAPPED_NAMESPACE
#define CUB_WRAPPED_NAMESPACE at_cuda_detail
#endif
#include <ATen/cuda/cub.cuh>
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/core/TransformationHelper.h>
#include <ATen/native/cuda/Reduce.cuh>
#include <ATen/native/cuda/ScanUtils.cuh>
#include <ATen/native/ReduceOpsUtils.h>
#include <torch/version.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <curand.h>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <map>
#include <mutex>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace cub = at_cuda_detail::cub;
#include "../cpp/planner_dma_bridge.h"
#ifdef FA_DECODE_EXPECTED_PLANNER_ABI
static_assert(FA_DECODE_EXPECTED_PLANNER_ABI == FA_DECODE_PLANNER_DMA_BRIDGE_ABI,
              "planner bridge and JIT build identity disagree");
#endif
#include "stable_application_csr.cuh"
#include "solver_reduction.cuh"
#include "solver_chain.cuh"
#include "guarded_mass_normalization.cuh"

namespace cg = cooperative_groups;

namespace {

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

constexpr int kThreads = 256;
constexpr int64_t kNativeProposalHeaderValues = 7;
constexpr int64_t kNativeProposalRowValues = 3;

// Shared round control: [actual weighted branch, original Boolean verdict].
// Every dense primitive checks this before touching its numeric workspace.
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

__global__ void publish_weighted_round_control_kernel(
    const int32_t* viability, const int64_t* packet, int64_t* control, int64_t horizon,
    const int64_t* native_control) {
  const int verdict = viability[0];
  const bool valid = (verdict == 0 || verdict == 1) && !(packet[0] & ~31LL) &&
      packet[1] >= 0 && packet[1] <= horizon && packet[2] >= 0 && packet[2] <= horizon;
  control[1] = verdict;
  control[0] = valid ? int64_t(verdict == 0 && packet[0] == 0 && packet[1] > 0 &&
      (!native_control || native_control[0] != 2)) : -1;
}

void publish_weighted_round_control(torch::Tensor viability, torch::Tensor packet, torch::Tensor control,
                                    int64_t horizon, c10::optional<torch::Tensor> native_control = c10::nullopt) {
  TORCH_CHECK(viability.is_cuda() && viability.is_contiguous() && viability.scalar_type() == torch::kInt32 &&
      viability.numel() == 1 && packet.is_cuda() && packet.is_contiguous() &&
      packet.scalar_type() == torch::kInt64 && packet.dim() == 1 && packet.numel() == 3 &&
      horizon > 0 && horizon <= 128, "weighted branch input geometry");
  checked_round_control(control, {viability, packet});
  const auto* native = checked_round_control(native_control, {viability, packet, control});
  const c10::cuda::CUDAGuard guard(control.device());
  publish_weighted_round_control_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream(control.get_device())>>>(
      viability.data_ptr<int32_t>(), packet.data_ptr<int64_t>(), control.data_ptr<int64_t>(), horizon, native);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
__global__ void prepare_compact_viterbi_scores_kernel(
    const scalar_t* logits,
    float* scores,
    const int64_t* reserved_token_ids,
    int32_t* invalid_rows,
    int64_t vocabulary_size) {
  const int64_t row = blockIdx.x;
  if (threadIdx.x == 0) {
    invalid_rows[row] = 0;
  }
  __syncthreads();
  const int64_t reserved0 = reserved_token_ids[0];
  const int64_t reserved1 = reserved_token_ids[1];
  const int64_t reserved2 = reserved_token_ids[2];
  for (int64_t token = threadIdx.x; token < vocabulary_size;
       token += blockDim.x) {
    const float value = static_cast<float>(logits[row * vocabulary_size + token]);
    const bool reserved =
        token == reserved0 || token == reserved1 || token == reserved2;
    const bool invalid = !reserved && (isnan(value) || value == INFINITY);
    if (invalid) {
      atomicExch(invalid_rows + row, 1);
    }
    scores[row * vocabulary_size + token] =
        reserved || invalid ? -INFINITY : value;
  }
}

__device__ inline void atomic_max_double(double* address, double value) {
  auto* bits = reinterpret_cast<unsigned long long*>(address);
  unsigned long long old = *bits;
  while (value > __longlong_as_double(old)) {
    const unsigned long long assumed = old;
    old = atomicCAS(bits, assumed, __double_as_longlong(value));
    if (old == assumed) {
      break;
    }
  }
}

__global__ void cooperative_alpha_kernel(
    double* alpha,
    const double* group_sums,
    const int32_t* application_sources,
    const int32_t* application_targets,
    const int32_t* application_groups,
    int64_t horizon,
    int64_t application_count,
    int64_t cell_count,
    int64_t edge_count,
    const double* probabilities,
    int64_t vocabulary_size,
    int64_t structural_token,
    const bool* structural_allowed,
    const int64_t* round_control) {
  if (!weighted_round_enabled(round_control)) return;
  const cg::grid_group grid = cg::this_grid();
  const int64_t thread =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t position = 0; position < horizon; ++position) {
    const double* source_alpha = alpha + position * cell_count;
    double* target_alpha = alpha + (position + 1) * cell_count;
    const double* position_group_sums = group_sums + position * edge_count;

    for (int64_t linear = thread; linear < application_count; linear += stride) {
      const int32_t target = application_targets[linear];
      if (target < 0) {
        continue;
      }
      const int32_t source = application_sources[linear];
      const int32_t group = application_groups[linear];
      atomicAdd(
          target_alpha + target,
          source_alpha[source] * position_group_sums[group]);
    }

    if (structural_token >= 0 && structural_allowed[position]) {
      const double probability =
          probabilities[position * vocabulary_size + structural_token];
      for (int64_t cell = thread; cell < cell_count; cell += stride) {
        atomicAdd(target_alpha + cell, probability * source_alpha[cell]);
      }
    }

    grid.sync();
  }
}

__global__ void cooperative_alpha_viterbi_kernel(
    double* alpha,
    double* viterbi,
    const double* group_sums,
    const double* group_maxima,
    const int32_t* application_sources,
    const int32_t* application_targets,
    const int32_t* application_groups,
    int64_t horizon,
    int64_t application_count,
    int64_t cell_count,
    int64_t edge_count,
    const double* probabilities,
    int64_t vocabulary_size,
    int64_t structural_token,
    const bool* structural_allowed) {
  const cg::grid_group grid = cg::this_grid();
  const int64_t thread =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t position = 0; position < horizon; ++position) {
    const double* source_alpha = alpha + position * cell_count;
    double* target_alpha = alpha + (position + 1) * cell_count;
    const double* source_viterbi = viterbi + position * cell_count;
    double* target_viterbi = viterbi + (position + 1) * cell_count;
    const double* position_group_sums = group_sums + position * edge_count;
    const double* position_group_maxima = group_maxima + position * edge_count;

    for (int64_t linear = thread; linear < application_count; linear += stride) {
      const int32_t target = application_targets[linear];
      if (target < 0) {
        continue;
      }
      const int32_t source = application_sources[linear];
      const int32_t group = application_groups[linear];
      atomicAdd(
          target_alpha + target,
          source_alpha[source] * position_group_sums[group]);
      const double maximum = position_group_maxima[group];
      const double source_score = source_viterbi[source];
      if (maximum > 0.0 && source_score > -INFINITY) {
        atomic_max_double(
            target_viterbi + target, source_score + log(maximum));
      }
    }

    if (structural_token >= 0 && structural_allowed[position]) {
      const double probability =
          probabilities[position * vocabulary_size + structural_token];
      for (int64_t cell = thread; cell < cell_count; cell += stride) {
        atomicAdd(target_alpha + cell, probability * source_alpha[cell]);
        const double source_score = source_viterbi[cell];
        if (probability > 0.0 && source_score > -INFINITY) {
          atomic_max_double(
              target_viterbi + cell, source_score + log(probability));
        }
      }
    }

    grid.sync();
  }
}

// Shared max-plus transaction. Small geometries stay on one CTA; large
// native-owned geometries use a resident cooperative grid with the SAME
// recurrence, exact lexicographic ties and dense prefix ranks. The
// shared-memory fast-path bound is independent of the BLOCK global-memory
// budget. Native capsules also own global scratch for larger transactions;
// legacy caller-buffer admission retains the actual shared-memory limit.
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
  double score = -INFINITY;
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
__device__ void finish_multicta_viterbi(const double* scores, const int64_t* ranks,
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
    double* scores, int64_t* back_tokens, int64_t* back_cells,
    int64_t* ranks, const double* maxima, const int64_t* tokens,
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
    const double* prior = scores + p * cells;
    double* next = scores + (p + 1) * cells;
    int64_t* row_tokens = back_tokens + (p + 1) * cells;
    int64_t* row_cells = back_cells + (p + 1) * cells;
    if constexpr (TargetMajor) {
      // One owner per target, one visit per incoming application. Score max
      // is independent of witness validity: +inf must propagate even when
      // there is no valid rank/token. All readers see the previous ranks;
      // they are updated only after the whole CTA finishes this position.
      for (int64_t c = tid; c < cells; c += stride) {
        double best = -INFINITY;
        int32_t best_loss = Objective::Infinity;
        int64_t best_key = sentinel, best_source = sentinel;
        for (int32_t a = target_offsets[c]; a < target_offsets[c + 1]; ++a) {
          const int32_t source = sources[a], group = groups[a];
          const int64_t numerical = objective.NumericIndex(p, group_count, group);
          const double old = prior[source], weight = maxima[numerical];
          const double candidate = __dadd_rn(old, weight);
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
      const double source = prior[sources[a]];
      const double weight = maxima[p * group_count + groups[a]];
      // Match the old score pass: a finite-logit accumulation that overflows
      // to +inf must keep propagating, so terminal validation cannot silently
      // select a different finite path on the next position.
      if (source > -INFINITY && weight > -INFINITY)
        atomic_max_double(next + target, __dadd_rn(source, weight));
    }
    viterbi_barrier<MultiCta>();
    for (int64_t a = tid; a < applications; a += stride) {
      const int32_t target = targets[a];
      if (target < 0) continue;
      const int32_t source = sources[a];
      const int32_t group = groups[a];
      const double candidate = __dadd_rn(prior[source], maxima[p * group_count + group]);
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
      const double candidate = __dadd_rn(prior[source], maxima[p * group_count + group]);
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
    const double* final_scores = scores + horizon * cells;
    double best_score = -INFINITY;
    int32_t best_loss = Objective::Infinity;
    bool nan_score = false;
    for (int64_t c = 0; c < cells; ++c) {
      if (!terminal[c]) continue;
      const double score = final_scores[c];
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

__global__ void cooperative_beta_kernel(
    double* beta,
    const double* group_sums,
    const int32_t* application_sources,
    const int32_t* application_targets,
    const int32_t* application_groups,
    int64_t horizon,
    int64_t application_count,
    int64_t cell_count,
    int64_t edge_count,
    const double* source_alpha,
    double* group_factors,
    bool collect_marginals,
    const double* probabilities,
    int64_t vocabulary_size,
    int64_t structural_token,
    const bool* structural_allowed,
    const int64_t* round_control) {
  if (!weighted_round_enabled(round_control)) return;
  const cg::grid_group grid = cg::this_grid();
  const int64_t thread =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t position = horizon - 1; position >= 0; --position) {
    const double* target_beta = beta + (position + 1) * cell_count;
    double* source_beta = beta + position * cell_count;
    const double* position_group_sums = group_sums + position * edge_count;
    const double* position_alpha =
        collect_marginals ? source_alpha + position * cell_count : nullptr;
    double* position_factors =
        collect_marginals ? group_factors + position * edge_count : nullptr;

    for (int64_t linear = thread; linear < application_count; linear += stride) {
      const int32_t target = application_targets[linear];
      if (target < 0) {
        continue;
      }
      const int32_t source = application_sources[linear];
      const int32_t group = application_groups[linear];
      const double suffix = target_beta[target];
      atomicAdd(source_beta + source, suffix * position_group_sums[group]);
      if (collect_marginals) {
        atomicAdd(position_factors + group, position_alpha[source] * suffix);
      }
    }

    if (structural_token >= 0 && structural_allowed[position]) {
      const double probability =
          probabilities[position * vocabulary_size + structural_token];
      for (int64_t cell = thread; cell < cell_count; cell += stride) {
        atomicAdd(source_beta + cell, probability * target_beta[cell]);
      }
    }

    // The following row reads every value written above.  Cooperative launch
    // guarantees that all persistent blocks are resident, making this a safe
    // device-wide dependency barrier without returning to the host.
    grid.sync();
  }
}

__global__ void cooperative_boolean_kernel(
    int32_t* target_viability,
    int32_t* source_viability,
    const bool* terminal,
    const bool* group_support,
    const int32_t* application_sources,
    const int32_t* application_targets,
    const int32_t* application_groups,
    int64_t horizon,
    int64_t application_count,
    int64_t cell_count,
    int64_t group_count,
    int64_t normalization_cell,
    int32_t initial_epoch,
    bool reset_workspaces,
    int32_t* final_output,
    int64_t output_cell,
    bool output_aliases_workspace,
    const int64_t* round_control,
    const int64_t* checked_tokens,
    int64_t checked_vocabulary) {
  if (!weighted_round_enabled(round_control)) return;
  const cg::grid_group grid = cg::this_grid();
  const int64_t thread =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

  for (int64_t cell = thread; cell < cell_count; cell += stride) {
    if (terminal[cell])
      target_viability[cell] = initial_epoch;
    else if (reset_workspaces)
      target_viability[cell] = 0;
    if (reset_workspaces) source_viability[cell] = 0;
  }
  grid.sync();

  // Epoch values make each destination row logically empty without clearing
  // every cell and then paying an additional device-wide barrier per
  // position. Direct planner rounds use disjoint ranges saved in their
  // slot-exclusive pinned scalar; first use and wrap initialize both
  // workspaces, so an earlier value cannot alias this launch's range.
  int32_t target_epoch = initial_epoch;
  int32_t source_epoch = initial_epoch + 1;
  for (int64_t position = horizon - 1; position >= 0; --position) {
    const bool* position_support = group_support + position * group_count;
    for (int64_t linear = thread; linear < application_count; linear += stride) {
      const int32_t target = application_targets[linear];
      if (target < 0 || target_viability[target] != target_epoch) {
        continue;
      }
      const int32_t group = application_groups[linear];
      if (position_support[group]) {
        const int32_t source = application_sources[linear];
        atomicExch(source_viability + source, source_epoch);
      }
    }
    grid.sync();

    int32_t* temporary = target_viability;
    target_viability = source_viability;
    source_viability = temporary;
    target_epoch = source_epoch;
    if (position > 0) ++source_epoch;
  }

  // Public callers consume the complete final row and therefore retain its
  // exact 0/1 ABI. The direct planner bridge consumes only start_cell; avoid
  // rewriting every other cell in that request-owned workspace.
  if (normalization_cell >= 0) {
    if (thread == 0) {
      int32_t viable =
          target_viability[normalization_cell] == target_epoch ? 1 : 0;
      // Public CUDA tapes stay on device. Reuse this launch and its existing
      // scalar readback for the value contract, including wildcard rows.
      // Invalid input is distinct from a valid but impossible assignment.
      if (checked_tokens) for (int64_t p = 0; p < horizon; ++p) {
        if (checked_tokens[p] < -1 || checked_tokens[p] >= checked_vocabulary) {
          viable = -1;
          break;
        }
      }
      target_viability[normalization_cell] = viable;
      if (final_output != nullptr) final_output[0] = viable;
    }
  } else {
    for (int64_t cell = thread; cell < cell_count; cell += stride) {
      const int32_t viable = target_viability[cell] == target_epoch ? 1 : 0;
      target_viability[cell] = viable;
      if (final_output != nullptr && !output_aliases_workspace &&
          cell == output_cell) {
        final_output[0] = viable;
      }
    }
    // Preserve the public device API even if the caller uses a workspace
    // cell as its output. Normal request-owned scalar outputs are disjoint
    // and do not pay this compatibility barrier.
    if (final_output != nullptr && output_aliases_workspace) {
      grid.sync();
      if (thread == 0) final_output[0] = target_viability[output_cell];
    }
  }
}

__device__ __forceinline__ bool packed_predicate_support(
    const uint8_t* rows, int64_t cls, int64_t row_bytes, int64_t group,
    const uint32_t* group_predicates = nullptr) {
  const auto column = group_predicates ? static_cast<int64_t>(group_predicates[group]) : group;
  return (rows[cls * row_bytes + column / 8] >> (column & 7)) & 1U;
}

__global__ void planner_group_support_kernel(
    bool* group_support,
    const uint8_t* packed_rows,
    const uint32_t* token_ids,
    const uint32_t* token_class_ids,
    int64_t token_count,
    int64_t class_count,
    int64_t row_bytes,
    const int64_t* fixed_tokens,
    const bool* wildcard_positions,
    int64_t horizon,
    int64_t group_count, const uint32_t* group_predicates = nullptr,
    int64_t reserved_0 = -1, int64_t reserved_1 = -1, int64_t reserved_2 = -1) {
  constexpr int64_t kInvalidClass = -1;
  constexpr int64_t kWildcardClass = -2;
  const int64_t position = static_cast<int64_t>(blockIdx.x);
  if (position >= horizon) return;
  __shared__ int64_t resolved_class;
  if (threadIdx.x == 0) {
    resolved_class = kInvalidClass;
    if (wildcard_positions[position]) {
      resolved_class = kWildcardClass;
    } else {
      const int64_t raw_token = fixed_tokens[position];
      if (raw_token >= 0 && raw_token != reserved_0 &&
          raw_token != reserved_1 && raw_token != reserved_2 &&
          raw_token <=
              static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t token = static_cast<uint32_t>(raw_token);
        int64_t first = 0;
        int64_t last = token_count;
        while (first < last) {
          const int64_t middle = first + (last - first) / 2;
          if (token_ids[middle] < token)
            first = middle + 1;
          else
            last = middle;
        }
        if (first != token_count && token_ids[first] == token) {
          const uint32_t class_id = token_class_ids[first];
          if (class_id < static_cast<uint64_t>(class_count))
            resolved_class = static_cast<int64_t>(class_id);
        }
      }
    }
  }
  __syncthreads();
  for (int64_t group = threadIdx.x; group < group_count;
       group += blockDim.x) {
    const int64_t linear = position * group_count + group;
    if (resolved_class == kWildcardClass) {
      bool allowed = reserved_0 < 0;
      // Only language-internal exclusions reach this branch. The ordinary
      // model controls are absent from the classifier and use the unchanged
      // constant-time wildcard path. Do not assume a nonempty group still
      // has a token after excluding an ordinary singleton or EOS.
      if (!allowed) {
        for (int64_t i = 0; i < token_count; ++i) {
          const int64_t token = token_ids[i];
          if (token == reserved_0 || token == reserved_1 || token == reserved_2)
            continue;
          const auto cls = token_class_ids[i];
          if (cls < class_count && packed_predicate_support(
                  packed_rows, cls, row_bytes, group, group_predicates)) {
            allowed = true;
            break;
          }
        }
      }
      group_support[linear] = allowed;
    } else if (resolved_class == kInvalidClass) {
      group_support[linear] = false;
    } else {
      group_support[linear] = packed_predicate_support(
          packed_rows, resolved_class, row_bytes, group, group_predicates);
    }
  }
}

constexpr int64_t kNativeProposalMaximumHorizon = 128;
constexpr int64_t kNativeProposalFallback = 1;

// Greedy repeated-state continuation. Only this BLOCK's accepted history is
// read. The original record stays intact for an exact host handoff; successful
// device commits record the actual candidate token, not its old proposal.
struct NativeRepeatContext {
  torch::Tensor history, packet, scores, excluded, directive;
  int64_t count, tail, horizon, vocabulary, round = 0;
  cudaStream_t stream;
};
constexpr const char* kNativeRepeatContext = "dconstrain._core.native_repeat.v1";

__global__ void repeat_directive_kernel(const int64_t* canvas, const int64_t* history,
    const int64_t* packet, const double* record, bool* excluded, int64_t* directive,
    int count, int tail, int h, int history_size, int vocabulary) {
  if (threadIdx.x) return;
  directive[0] = -1; directive[1] = 0;
  if (packet[0] != 4) return;  // Ties, structural proposals and capacity stay exact fallback.
  const int row = int(record[count + 5]);
  if (row < 0 || row >= h || !(int64_t(record[count + 7 + 3 * row]) & 1)) return;
  bool repeated = false;
  for (int p = 0; p < history_size; ++p) {
    bool same = true;
    for (int i = 0; i < count; ++i) same &= history[p * (count + 2 * h) + i] == canvas[i];
    repeated |= same;
  }
  if (!repeated) return;
  // sampled_tokens_by_position is global within this BLOCK, not restricted
  // to history rows whose input canvas equals the current one.
  for (int p = 0; p < history_size; ++p) {
    const auto* prior = history + p * (count + 2 * h);
    if (!prior[count + row]) continue;
    const auto token = prior[count + h + row];
    if (token < 0 || token >= vocabulary) return;
    excluded[token] = true;
  }
  directive[0] = row;
}

__global__ void repeat_greedy_kernel(const float* logits, const bool* excluded,
    int64_t* directive, int64_t* candidate, int64_t* kinds, bool* masks,
    int64_t* packet, int tail, int vocabulary, int64_t mask, int64_t del, int64_t split) {
  if (directive[0] < 0) return;
  __shared__ float values[256];
  __shared__ int indices[256];
  __shared__ int invalid;
  const int tid = threadIdx.x, row = int(directive[0]);
  if (!tid) invalid = 0;
  __syncthreads();
  float best = -INFINITY; int index = INT_MAX;
  for (int token = tid; token < vocabulary; token += blockDim.x) {
    if (excluded[token]) continue;
    const float value = logits[int64_t(row) * vocabulary + token];
    if (isnan(value) || value == INFINITY) atomicExch(&invalid, 1);
    if (value > best || (value == best && token < index)) { best = value; index = token; }
  }
  values[tid] = best; indices[tid] = index;
  __syncthreads();
  for (int stride = 128; stride; stride >>= 1) {
    if (tid < stride && (values[tid + stride] > values[tid] ||
        (values[tid + stride] == values[tid] && indices[tid + stride] < indices[tid]))) {
      values[tid] = values[tid + stride]; indices[tid] = indices[tid + stride];
    }
    __syncthreads();
  }
  if (!tid && !invalid && isfinite(values[0]) && indices[0] != mask &&
      indices[0] != del && indices[0] != split) {
    if (masks[row]) --packet[2];
    candidate[tail + row] = indices[0]; kinds[tail + row] = 1; masks[row] = false;
    directive[1] = 1;
    packet[0] &= ~4LL;
  }
  // All-excluded or a resampled structural action uses the original exact
  // resampler/controller. No speculative write or fake progress is published.
}

__global__ void repeat_scores_kernel(const float* logits, float* scores, const bool* excluded,
    const int64_t* directive, int64_t size, int vocabulary) {
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
       i += int64_t(blockDim.x) * gridDim.x)
    scores[i] = directive[1] == 1 && i / vocabulary == directive[0] && excluded[i % vocabulary]
        ? -INFINITY : logits[i];
}

__global__ void repeat_finish_packet_kernel(const int64_t* directive, int64_t* packet) {
  // Transfer independently rechecks repeated history. This receipt certifies
  // that its exclusions were already applied before THIS weighted solve.
  if (directive[1] == 1) packet[0] &= ~4LL;
}

pybind11::tuple make_native_repeat_context(torch::Tensor history, torch::Tensor packet,
    torch::Tensor logits, int64_t tail) {
  TORCH_CHECK(history.is_cuda() && history.is_contiguous() && history.scalar_type() == torch::kInt64 &&
      history.dim() == 2 && history.size(0) > 0 && packet.is_cuda() && packet.is_contiguous() &&
      packet.scalar_type() == torch::kInt64 && packet.dim() == 1 && packet.numel() == 3 &&
      logits.is_cuda() && logits.is_contiguous() && logits.scalar_type() == torch::kFloat32 &&
      logits.dim() == 2 && logits.size(0) > 0 && logits.size(0) <= 128 && logits.size(1) > 0 &&
      logits.size(1) < INT_MAX && tail >= 0 && tail + logits.size(0) <= 256 &&
      history.size(1) == tail + 3 * logits.size(0) && history.device() == logits.device() &&
      packet.device() == logits.device(), "repeat BLOCK geometry/device");
  const c10::cuda::CUDAGuard guard(logits.device());
  auto c = std::make_unique<NativeRepeatContext>();
  c->history = history; c->packet = packet; c->tail = tail;
  c->horizon = logits.size(0); c->vocabulary = logits.size(1); c->count = tail + c->horizon;
  c->scores = torch::empty_like(logits);
  c->excluded = torch::empty({c->vocabulary}, logits.options().dtype(torch::kBool));
  c->directive = torch::empty({2}, logits.options().dtype(torch::kInt64));
  c->stream = at::cuda::getCurrentCUDAStream(logits.get_device()).stream();
  auto scores = c->scores;
  pybind11::capsule capsule(c.release(), kNativeRepeatContext, [](PyObject* p) {
    delete static_cast<NativeRepeatContext*>(PyCapsule_GetPointer(p, kNativeRepeatContext));
  });
  return pybind11::make_tuple(capsule, scores);
}

void run_native_repeat_into(pybind11::capsule owner, torch::Tensor logits, torch::Tensor canvas,
    torch::Tensor candidate, torch::Tensor kinds, torch::Tensor masks, torch::Tensor record,
    int64_t history_size, int64_t round, int64_t mask, int64_t del, int64_t split) {
  auto* c = static_cast<NativeRepeatContext*>(PyCapsule_GetPointer(owner.ptr(), kNativeRepeatContext));
  TORCH_CHECK(c && round == c->round + 1 && history_size > 0 && history_size < c->history.size(0),
      "repeat stale round/history capacity");
  TORCH_CHECK(mask >= 0 && mask < c->vocabulary && del >= 0 && del < c->vocabulary &&
      split >= 0 && split < c->vocabulary && mask != del && mask != split && del != split,
      "repeat reserved token identity");
  TORCH_CHECK(logits.sizes() == c->scores.sizes() && logits.scalar_type() == torch::kFloat32 &&
      logits.is_contiguous() && logits.device() == c->scores.device(), "repeat logits changed");
  for (const auto& t : {canvas, candidate, kinds})
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == torch::kInt64 &&
        t.dim() == 1 && t.numel() == c->count && t.device() == logits.device(), "repeat canvas changed");
  TORCH_CHECK(masks.is_contiguous() && masks.scalar_type() == torch::kBool && masks.dim() == 1 &&
      masks.numel() == c->horizon && masks.device() == logits.device() && record.is_contiguous() &&
      record.scalar_type() == torch::kFloat64 && record.dim() == 1 &&
      record.numel() == c->count + 7 + 3 * c->horizon && record.device() == logits.device(), "repeat record changed");
  // Context owns its score/mask scratch; callers must not alias any mutable
  // proposal output with the authoritative source or accepted history.
  const auto overlap = [](const torch::Tensor& a, const torch::Tensor& b) {
    const auto x = reinterpret_cast<uintptr_t>(a.data_ptr()), y = reinterpret_cast<uintptr_t>(b.data_ptr());
    return x < y + b.nbytes() && y < x + a.nbytes();
  };
  const torch::Tensor writes[] = {candidate, kinds, masks, c->packet, c->scores};
  for (size_t i = 0; i < 5; ++i) {
    for (const auto& r : {canvas, record, logits, c->history})
      TORCH_CHECK(!overlap(writes[i], r), "repeat input/output alias");
    for (size_t j = 0; j < i; ++j) TORCH_CHECK(!overlap(writes[i], writes[j]), "repeat output alias");
  }
  const c10::cuda::CUDAGuard guard(logits.device());
  const auto stream = at::cuda::getCurrentCUDAStream(logits.get_device()).stream();
  TORCH_CHECK(stream == c->stream, "repeat authoritative stream changed");
  C10_CUDA_CHECK(cudaMemsetAsync(c->excluded.data_ptr(), 0, c->excluded.nbytes(), stream));
  repeat_directive_kernel<<<1, 1, 0, stream>>>(canvas.data_ptr<int64_t>(), c->history.data_ptr<int64_t>(),
      c->packet.data_ptr<int64_t>(), record.data_ptr<double>(), c->excluded.data_ptr<bool>(),
      c->directive.data_ptr<int64_t>(), c->count, c->tail, c->horizon, history_size, c->vocabulary);
  repeat_greedy_kernel<<<1, 256, 0, stream>>>(logits.data_ptr<float>(), c->excluded.data_ptr<bool>(),
      c->directive.data_ptr<int64_t>(), candidate.data_ptr<int64_t>(), kinds.data_ptr<int64_t>(),
      masks.data_ptr<bool>(), c->packet.data_ptr<int64_t>(), c->tail, c->vocabulary, mask, del, split);
  repeat_scores_kernel<<<std::min<int64_t>(4096, (logits.numel() + 255) / 256), 256, 0, stream>>>(
      logits.data_ptr<float>(), c->scores.data_ptr<float>(), c->excluded.data_ptr<bool>(),
      c->directive.data_ptr<int64_t>(), logits.numel(), c->vocabulary);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  c->round = round;
}

void finish_native_repeat_into(pybind11::capsule owner, int64_t round) {
  auto* c = static_cast<NativeRepeatContext*>(PyCapsule_GetPointer(owner.ptr(), kNativeRepeatContext));
  TORCH_CHECK(c && round > 0 && round == c->round, "repeat transfer stale round");
  const c10::cuda::CUDAGuard guard(c->scores.device());
  const auto stream = at::cuda::getCurrentCUDAStream(c->scores.get_device()).stream();
  TORCH_CHECK(stream == c->stream, "repeat transfer stream changed");
  repeat_finish_packet_kernel<<<1, 1, 0, stream>>>(c->directive.data_ptr<int64_t>(), c->packet.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Build the common native InDel proposal in one ordered transaction.  H is at
// most 128 in this path, so one CUDA thread deliberately performs the small
// reductions and exact rank calculation.  That avoids a launch chain plus an
// intermediate host read merely to choose the threshold/top-k branch.
//
// host_record layout (all values are exactly representable as float64):
//   canvas tokens [canvas_size]
//   active/original/total/high counts, fallback, anti-loop suffix row,
//   transfer count [7]
//   per suffix row: selected flags, selected token, selected confidence [H, 3]
// flags: bit0 transfer, bit1 M2T, bit2 T2T, bit3 DELETE, bit4 SPLIT.
__global__ void native_parallel_proposal_kernel(
    const int64_t* canvas,
    const int64_t* slot_kinds,
    const bool* original_mask,
    const int64_t* m2t_tokens,
    const float* m2t_probabilities,
    const int64_t* t2t_tokens,
    const float* t2t_probabilities,
    const float* anti_loop_t2t_probabilities,
    int64_t* action_tape,
    int64_t* candidate_slot_kinds,
    bool* candidate_mask_positions,
    double* host_record,
    int64_t canvas_size,
    int64_t prompt_tail_len,
    int64_t horizon,
    int64_t mask_id,
    int64_t delete_id,
    int64_t split_id,
    int64_t token_editable_kind,
    int64_t mask_active_kind,
    float m2t_threshold,
    float edit_threshold,
    int64_t* input_snapshot = nullptr,
    const int64_t* accepted_history = nullptr,
    int64_t history_size = 0,
    int64_t history_capacity = 0,
    int64_t* device_packet = nullptr) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;

  for (int64_t position = 0; position < canvas_size; ++position) {
    const int64_t token = canvas[position];
    action_tape[position] = token;
    candidate_slot_kinds[position] = slot_kinds[position];
    host_record[position] = static_cast<double>(token);
    if (input_snapshot != nullptr) input_snapshot[position] = token;
  }

  int64_t active_mask_count = 0;
  int64_t original_mask_count = 0;
  int64_t total_mask_count = 0;
  int64_t high_confidence_count = 0;
  bool finite_probabilities = true;
  for (int64_t row = 0; row < horizon; ++row) {
    const int64_t position = prompt_tail_len + row;
    const bool active = canvas[position] == mask_id &&
                        slot_kinds[position] == mask_active_kind;
    active_mask_count += active;
    total_mask_count += active;
    original_mask_count += active && original_mask[position];
    high_confidence_count +=
        active && m2t_probabilities[row] > m2t_threshold;
    finite_probabilities = finite_probabilities &&
        isfinite(m2t_probabilities[row]) && isfinite(t2t_probabilities[row]) &&
        isfinite(anti_loop_t2t_probabilities[row]);
  }

  const int64_t new_mask_count = total_mask_count - original_mask_count;
  const int64_t minimum_progress = 1 + new_mask_count;
  const bool topk_path =
      total_mask_count > 0 && original_mask_count > 0 &&
      high_confidence_count < minimum_progress;
  bool boundary_tie = false;
  if (topk_path) {
    // PyTorch deliberately leaves CUDA top-k boundary tie order unspecified.
    // Detect that case and ask the caller to execute the authoritative legacy
    // operation instead of silently choosing a different token trajectory.
    for (int64_t row = 0; row < horizon && !boundary_tie; ++row) {
      const int64_t position = prompt_tail_len + row;
      if (canvas[position] != mask_id ||
          slot_kinds[position] != mask_active_kind)
        continue;
      const float confidence = m2t_probabilities[row];
      int64_t greater = 0;
      int64_t equal = 0;
      for (int64_t other = 0; other < horizon; ++other) {
        const int64_t other_position = prompt_tail_len + other;
        if (canvas[other_position] != mask_id ||
            slot_kinds[other_position] != mask_active_kind)
          continue;
        const float other_confidence = m2t_probabilities[other];
        greater += other_confidence > confidence;
        equal += other_confidence == confidence;
      }
      if (greater < minimum_progress &&
          greater + equal > minimum_progress && equal > 1)
        boundary_tie = true;
    }
  }
  const bool fallback = !finite_probabilities || boundary_tie;

  int64_t transfer_count = 0;
  int64_t chosen_row = -1;
  float chosen_confidence = INFINITY;
  const int64_t rows_base =
      canvas_size + kNativeProposalHeaderValues;
  for (int64_t row = 0; row < horizon; ++row) {
    const int64_t position = prompt_tail_len + row;
    const int64_t current = canvas[position];
    const int64_t kind = slot_kinds[position];
    const bool mask_index =
        current == mask_id && kind == mask_active_kind;
    const int64_t proposed_token =
        mask_index ? m2t_tokens[row] : t2t_tokens[row];
    const float proposal_probability =
        mask_index ? m2t_probabilities[row] : t2t_probabilities[row];

    bool mask_transfer = false;
    if (total_mask_count > 0) {
      if (original_mask_count == 0) {
        mask_transfer = mask_index;
      } else if (high_confidence_count >= minimum_progress) {
        mask_transfer = mask_index && proposal_probability > m2t_threshold;
      } else if (!fallback && mask_index) {
        int64_t greater = 0;
        for (int64_t other = 0; other < horizon; ++other) {
          const int64_t other_position = prompt_tail_len + other;
          if (canvas[other_position] == mask_id &&
              slot_kinds[other_position] == mask_active_kind &&
              m2t_probabilities[other] > proposal_probability)
            ++greater;
        }
        mask_transfer = greater < minimum_progress;
      }
    }
    const bool edit_transfer =
        current != mask_id && kind == token_editable_kind &&
        proposal_probability > edit_threshold && current != proposed_token;
    const bool transfer = mask_transfer || edit_transfer;
    int64_t flags = 0;
    if (transfer) {
      flags = 1 | (static_cast<int64_t>(mask_transfer) << 1) |
              (static_cast<int64_t>(edit_transfer) << 2) |
              (static_cast<int64_t>(proposed_token == delete_id) << 3) |
              (static_cast<int64_t>(proposed_token == split_id) << 4);
      action_tape[position] = proposed_token;
      ++transfer_count;
      if (proposed_token != current) {
        const float confidence = anti_loop_t2t_probabilities[row];
        if (chosen_row < 0 || confidence < chosen_confidence) {
          chosen_row = row;
          chosen_confidence = confidence;
        }
      }
    }
    const int64_t selected_token = action_tape[position];
    if (kind == token_editable_kind || kind == mask_active_kind) {
      candidate_slot_kinds[position] =
          selected_token == mask_id ? mask_active_kind : token_editable_kind;
    }
    candidate_mask_positions[row] =
        candidate_slot_kinds[position] == mask_active_kind;
    const int64_t record = rows_base + row * kNativeProposalRowValues;
    host_record[record] = static_cast<double>(flags);
    host_record[record + 1] = static_cast<double>(proposed_token);
    host_record[record + 2] = static_cast<double>(proposal_probability);
  }

  const int64_t header = canvas_size;
  host_record[header] = static_cast<double>(active_mask_count);
  host_record[header + 1] = static_cast<double>(original_mask_count);
  host_record[header + 2] = static_cast<double>(total_mask_count);
  host_record[header + 3] = static_cast<double>(high_confidence_count);
  host_record[header + 4] =
      static_cast<double>(fallback ? kNativeProposalFallback : 0);
  host_record[header + 5] = static_cast<double>(chosen_row);
  host_record[header + 6] = static_cast<double>(transfer_count);
  if (device_packet != nullptr) {
    int64_t remaining = active_mask_count;
    int64_t candidate_masks = 0;
    bool structural = false;
    for (int64_t row = 0; row < horizon; ++row) {
      candidate_masks += candidate_mask_positions[row];
      const int64_t flags = static_cast<int64_t>(
          host_record[rows_base + row * kNativeProposalRowValues]);
      structural |= (flags & 24) != 0;
      const int64_t token = action_tape[prompt_tail_len + row];
      if ((flags & 2) && token != mask_id) --remaining;
      if ((flags & 4) && token == mask_id) ++remaining;
    }
    bool repeated = false;
    const int64_t stride = canvas_size + 2 * horizon;
    for (int64_t prior = 0; prior < history_size && !repeated; ++prior) {
      bool equal = true;
      for (int64_t position = 0; position < canvas_size; ++position)
        equal &= accepted_history[prior * stride + position] == canvas[position];
      repeated = equal;
    }
    // Low five bits are exact fallback reasons, never an approximate verdict.
    device_packet[0] = static_cast<int64_t>(fallback || remaining != candidate_masks) |
                       (static_cast<int64_t>(structural) << 1) |
                       (static_cast<int64_t>(repeated) << 2) |
                       // A mask-free write still gets a post-edit forward.
                       // Only a mask-free no-op needs the terminal replay now.
                       (static_cast<int64_t>(remaining == 0 && transfer_count == 0) << 3) |
                       (static_cast<int64_t>(transfer_count > 0 &&
                           history_size == history_capacity) << 4);
    device_packet[1] = transfer_count;
    device_packet[2] = remaining;
  }
}

// This is a weighted selected-tape adapter, NOT a native proposal. Prefix
// ranks/backpointers and tokens come from the existing exact Viterbi solver.
// All candidate writes are speculative; TP pack is the sole history/apply
// commit and rejects an invalid status before touching either.
__global__ void weighted_viterbi_transfer_kernel(
    const int64_t* canvas, const int64_t* kinds, const bool* origin,
    const int64_t* selected, const float* scores, const float* normalizers,
    int32_t* status, int64_t* packet, int64_t* candidate, int64_t* candidate_kinds,
    bool* masks, double* record, int64_t* input_snapshot,
    const int64_t* accepted_history, int64_t history_size,
    int64_t history_capacity, int64_t count, int64_t tail, int64_t horizon,
    int64_t vocabulary, int64_t mask_id, int64_t delete_id, int64_t split_id,
    int64_t editable_kind, int64_t mask_kind, double m2t_threshold,
    double t2t_margin, const double* posterior_queries = nullptr,
    const int32_t* delete_summary = nullptr,
    bool preserve_native_barrier = false, bool semantic_transport = false,
    const int64_t* round_control = nullptr) {
  if (!weighted_round_enabled(round_control)) return;
  if (blockIdx.x != 0) return;
  // The guarded semantic producer did not run DP. Preserve the original
  // proposal for a single exact handoff after the common TP boundary.
  if (semantic_transport && status[0] == 2) return;
  // The native proposal was produced from this round's already sampled
  // tokens. A structural tape or ambiguous native top-k belongs to the
  // authoritative controller, never to this speculative weighted result.
  // Keep its packet, snapshot and record intact for the existing TP handoff.
  // No source canvas/history has been modified by either producer.
  if (preserve_native_barrier && (packet[0] & 3)) {
    if (threadIdx.x == 0) status[0] = 1;
    return;
  }
  if (delete_summary && delete_summary[0] < 0) {
    if (threadIdx.x == 0) {
      status[0] = delete_summary[0]; packet[0] = 64; packet[1] = packet[2] = 0;
    }
    return;
  }
  if (delete_summary && delete_summary[1] > 0) return;
  __shared__ int valid;
  __shared__ int incoming_status;
  __shared__ int64_t mask_count;
  __shared__ int64_t original_count;
  __shared__ int64_t high_count;
  __shared__ int64_t transfer_count;
  __shared__ int64_t remaining_count;
  __shared__ int repeated;
  __shared__ int row_mismatch;
  if (threadIdx.x == 0) {
    incoming_status = status[0];
    valid = incoming_status == 1;
    mask_count = 0;
    original_count = 0;
    high_count = 0;
  }
  __syncthreads();
  for (int64_t row = threadIdx.x;
       incoming_status == 1 && row < horizon; row += blockDim.x) {
    const int64_t token = selected[row];
    const int64_t current = canvas[tail + row];
    const bool row_valid =
        token >= 0 && token < vocabulary && current >= 0 && current < vocabulary &&
        token != mask_id && token != delete_id && token != split_id &&
        (posterior_queries != nullptr || isfinite(normalizers[row]));
    if (!row_valid) {
      atomicExch(&valid, 0);
      continue;
    }
    const double selected_value =
        posterior_queries ? posterior_queries[row * 2] :
        expf(scores[row * vocabulary + token] - normalizers[row]);
    const double current_value =
        posterior_queries ? posterior_queries[row * 2 + 1] :
        expf(scores[row * vocabulary + current] - normalizers[row]);
    if (!(isfinite(selected_value) && isfinite(current_value))) {
      atomicExch(&valid, 0);
      continue;
    }
    const bool active = kinds[tail + row] == mask_kind;
    atomicAdd(reinterpret_cast<unsigned long long*>(&mask_count),
              static_cast<unsigned long long>(active));
    atomicAdd(reinterpret_cast<unsigned long long*>(&original_count),
              static_cast<unsigned long long>(active && origin[tail + row]));
    atomicAdd(reinterpret_cast<unsigned long long*>(&high_count),
              static_cast<unsigned long long>(
                  active && static_cast<double>(selected_value) > m2t_threshold));
    // The record is speculative until the sole TP commit gate accepts this
    // proposal. Reuse its confidence lane as block-wide scratch so horizons
    // larger than one CUDA block do not require fixed-size shared storage.
    const int64_t r = count + kNativeProposalHeaderValues +
                      row * kNativeProposalRowValues;
    record[r + 2] = selected_value;
  }
  __syncthreads();
  // No confidence gather, candidate apply or history write for a malformed
  // witness. Unknown reason bit 6 forces the common TP error propagation.
  if (!valid) {
    if (threadIdx.x == 0) {
      if (incoming_status == 1) status[0] = -4;
      packet[0] = 64;
      packet[1] = 0;
      packet[2] = 0;
    }
    return;
  }
  const int64_t minimum = original_count == 0 ? mask_count :
      min(mask_count, 1 + mask_count - original_count);
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    candidate[i] = canvas[i]; candidate_kinds[i] = kinds[i];
    input_snapshot[i] = canvas[i];
    record[i] = static_cast<double>(canvas[i]);
  }
  if (threadIdx.x == 0) repeated = 0;
  __syncthreads();
  const int64_t history_stride = count + 2 * horizon;
  for (int64_t prior = 0; prior < history_size; ++prior) {
    if (threadIdx.x == 0) row_mismatch = 0;
    __syncthreads();
    for (int64_t position = threadIdx.x; position < count; position += blockDim.x) {
      if (accepted_history[prior * history_stride + position] != canvas[position]) {
        atomicExch(&row_mismatch, 1);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0 && row_mismatch == 0) repeated = 1;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    transfer_count = 0;
    remaining_count = mask_count;
  }
  __syncthreads();
  for (int64_t row = threadIdx.x; row < horizon; row += blockDim.x) {
    const int64_t position = tail + row;
    const int64_t r = count + kNativeProposalHeaderValues +
                      row * kNativeProposalRowValues;
    const double selected_confidence = record[r + 2];
    const double current_confidence =
        posterior_queries ? posterior_queries[row * 2 + 1] :
        expf(scores[row * vocabulary + canvas[position]] - normalizers[row]);
    const bool active = kinds[position] == mask_kind;
    bool transfer = false;
    if (active) {
      if (high_count >= minimum) {
        transfer = static_cast<double>(selected_confidence) > m2t_threshold;
      }
      else {
        int64_t rank = 0;
        for (int64_t other = 0; other < horizon; ++other) {
          const int64_t other_r = count + kNativeProposalHeaderValues +
                                  other * kNativeProposalRowValues;
          const double other_confidence = record[other_r + 2];
          rank += kinds[tail + other] == mask_kind &&
              (other_confidence > selected_confidence ||
               (other_confidence == selected_confidence && other < row));
        }
        transfer = rank < minimum;
      }
    } else if (kinds[position] == editable_kind && selected[row] != canvas[position]) {
      // Oracle Python math.log operates on float32 values promoted to double.
      transfer = log(fmax(selected_confidence, 1e-45)) -
          log(fmax(current_confidence, 1e-45)) >= t2t_margin;
    }
    if (transfer) {
      candidate[position] = selected[row]; candidate_kinds[position] = editable_kind;
      atomicAdd(reinterpret_cast<unsigned long long*>(&transfer_count), 1ULL);
      if (active) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&remaining_count),
                  static_cast<unsigned long long>(-1LL));
      }
    }
    masks[row] = candidate_kinds[position] == mask_kind;
    record[r] = transfer ? (active ? 3.0 : 5.0) : 0.0;
    record[r + 1] = static_cast<double>(selected[row]);
    record[r + 2] = selected_confidence;
  }
  __syncthreads();
  // Structural proposal, native top-k ambiguity, repeated history and full
  // history capacity retain the exact controller fallback. Do not reuse its
  // counts or chosen tokens for the weighted decision.
  if (threadIdx.x == 0) {
    packet[0] = (repeated ? 4 : 0) | (transfer_count == 0 ? 8 : 0) |
                (transfer_count > 0 && history_size == history_capacity ? 16 : 0);
    packet[1] = transfer_count;
    packet[2] = remaining_count;
  }
}

__global__ void pack_tp_canvas_outcome_kernel(
    const int64_t* current_tokens,
    const bool* origin_mask,
    const bool* canvas_aligned,
    int64_t* wire,
    int64_t token_count,
    int64_t mask_id,
    bool changed,
    bool done) {
  __shared__ int original_mask_present;
  if (threadIdx.x == 0) original_mask_present = 0;
  __syncthreads();
  for (int64_t position = threadIdx.x; position < token_count;
       position += blockDim.x) {
    const int64_t token = current_tokens[position];
    const bool original = origin_mask[position];
    const uint64_t packed =
        (static_cast<uint64_t>(token) & 0xffffffffULL) |
        (static_cast<uint64_t>(original) << 32);
    wire[position] = static_cast<int64_t>(packed);
    if (original && token == mask_id) atomicExch(&original_mask_present, 1);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    wire[token_count] = static_cast<int64_t>(changed) |
                        (static_cast<int64_t>(done) << 1) |
                        (static_cast<int64_t>(original_mask_present != 0) << 3) |
                        (static_cast<int64_t>(!canvas_aligned[0]) << 4);
  }
}

__global__ void pack_tp_device_proposal_outcome_kernel(
    int64_t* current_tokens, bool* current_origin,
    const int64_t* candidate_tokens, const bool* candidate_origin,
    const bool* aligned, const int32_t* viability,
    const int64_t* packet, const int64_t* input_snapshot,
    const double* record, int64_t* history, int64_t history_size, int64_t history_capacity,
    int64_t* wire, int64_t count, int64_t horizon, int64_t mask_id,
    bool require_nonempty, bool boolean_evaluated, bool weighted_result,
    const int64_t* sampling_packet, const int64_t* semantic_control, int64_t semantic_capacity,
    const int64_t* round_control, const int64_t* scalar_control = nullptr,
    const int64_t* native_control = nullptr) {
  if (round_control) {
    weighted_result = round_control[0] == 1;
    boolean_evaluated = !weighted_result;
  }
  const int verdict = round_control && !weighted_result ? int(round_control[1]) : viability[0];
  const int64_t native_mode = native_control && !weighted_result ? native_control[0] : 0;
  const bool delegated = native_mode == 2;
  __shared__ int accepted;
  __shared__ int original_present;
  __shared__ int malformed;
  __shared__ int64_t reasons;
  __shared__ int canvas_aligned;
  if (threadIdx.x == 0) {
    // Block-viterbi sends a safe but empty/incomplete batch to its original
    // exact witness path. NFSO retains its original safe no-op semantics.
    reasons = packet[0] | static_cast<int64_t>(
        (!boolean_evaluated && !weighted_result) || (require_nonempty && packet[1] == 0));
    if (semantic_control && weighted_result && viability[0] == 2) reasons |= 32;
    malformed = (packet[0] & ~31LL) != 0 || packet[1] < 0 || packet[1] > horizon ||
                packet[2] < 0 || packet[2] > horizon ||
                (packet[0] == 0 && ((packet[2] == 0 && packet[1] == 0) ||
                    (packet[1] > 0 && history_size == history_capacity)));
    malformed |= weighted_result && viability[0] != 1 && !(semantic_control && viability[0] == 2);
    malformed |= native_control && (native_control[0] < 0 || native_control[0] > 2 || native_control[1] != 0);
    malformed |= round_control && ((round_control[0] != 0 && round_control[0] != 1) ||
        (round_control[1] != 0 && round_control[1] != 1) || (weighted_result && round_control[1] != 0));
    if (semantic_control && weighted_result) {
      const int64_t producer = semantic_control[0], consumed = semantic_control[1];
      const int64_t reason = semantic_control[2], live = semantic_control[3];
      const bool common = consumed >= 0 && consumed <= horizon && live >= 0 && live <= semantic_capacity;
      const bool scalar_common = !scalar_control || (scalar_control[1] >= 0 && scalar_control[1] <= horizon);
      const bool prefix_ready = producer == 1 && (reason >= 0 && reason <= 2) && ((reason == 0) == (consumed == horizon));
      const bool ready = prefix_ready && viability[0] == 1 && (!scalar_control || scalar_control[0] == 1);
      const bool unsupported = producer == 2 && viability[0] == 2 && reason == 0 && consumed < horizon;
      const bool scalar_unsupported = prefix_ready && viability[0] == 2 && scalar_control && scalar_control[0] == 2;
      malformed |= !weighted_result || sampling_packet || !common || !scalar_common ||
          !(ready || (unsupported && (!scalar_control || scalar_control[0] == 2)) || scalar_unsupported);
    }
    malformed |= sampling_packet && weighted_result && (sampling_packet[1] < 0 ||
        sampling_packet[1] >= (1LL << 28) || sampling_packet[1] % 4);
    canvas_aligned = aligned[0];
    original_present = 0;
  }
  __syncthreads();
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x)
    if (current_tokens[i] != input_snapshot[i]) atomicExch(&canvas_aligned, 0);
  __syncthreads();
  if (threadIdx.x == 0)
    accepted = !malformed && reasons == 0 && (boolean_evaluated || weighted_result) &&
               (verdict == 1 || delegated) && canvas_aligned;
  __syncthreads();
  // The proposal snapshot is independent of both candidate and current
  // canvas. No future conditional apply can race with history's input read.
  if (accepted && packet[1] > 0) {
    int64_t* row = history + history_size * (count + 2 * horizon);
    for (int64_t i = threadIdx.x; i < count; i += blockDim.x)
      row[i] = input_snapshot[i];
    for (int64_t i = threadIdx.x; i < horizon; i += blockDim.x) {
      row[count + i] = static_cast<int64_t>(
          record[count + kNativeProposalHeaderValues +
                 i * kNativeProposalRowValues]) & 1;
      // Weighted structural actions are source-aligned. DELETE compacts the
      // candidate, so reading that destination would record the wrong action.
      row[count + horizon + i] = (weighted_result || native_mode) && row[count + i] ? static_cast<int64_t>(
          record[count + kNativeProposalHeaderValues + i * kNativeProposalRowValues + 1]) :
          candidate_tokens[count - horizon + i];
    }
  }
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    const int64_t token = accepted ? candidate_tokens[i] : current_tokens[i];
    // A prepared native-safe branch keeps its exact current origin bank.
    // Only the weighted branch may publish structural origin edits.
    const bool origin = accepted && (!round_control || weighted_result || native_control) ?
        candidate_origin[i] : current_origin[i];
    wire[i] = static_cast<int64_t>((static_cast<uint64_t>(token) & 0xffffffffULL)
                                 | (static_cast<uint64_t>(origin) << 32));
    if (accepted) {
      current_tokens[i] = token;
      current_origin[i] = origin;
    }
    if (origin && token == mask_id) atomicExch(&original_present, 1);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    // Existing bits 0..6 remain intact; bit7 identifies this packet. Three
    // disjoint uint8 fields contain reasons/count/remaining (H<=128).
    wire[count] = static_cast<int64_t>(accepted && packet[1] > 0) |
                  (static_cast<int64_t>(malformed) << 2) |
                  (static_cast<int64_t>(original_present != 0) << 3) |
                  (static_cast<int64_t>(!canvas_aligned) << 4) | (1LL << 5) |
                  (static_cast<int64_t>(accepted) << 6) | (1LL << 7) |
                  ((reasons & 255) << 8) | ((packet[1] & 255) << 16) |
                  ((packet[2] & 255) << 24) |
                  (static_cast<int64_t>(boolean_evaluated && !weighted_result && !delegated && verdict != 0) << 32) |
                  (static_cast<int64_t>(weighted_result) << 33) |
                  (static_cast<int64_t>(native_mode == 1) << 34) |
                  (static_cast<int64_t>(delegated) << 35);
    // This is the actual draw count, including draws before a late error.
    // Bit 62 marks the extension; bits 34..61 are unused by legacy packets.
    // No second D2H: the existing final TP read commits this count FIRST.
    if (sampling_packet && weighted_result)
      wire[count] |= (1LL << 62) | ((sampling_packet[1] & ((1LL << 28) - 1)) << 34);
  }
}

__global__ void unpack_tp_device_proposal_outcome_kernel(
    const int64_t* wire, int64_t* tokens, bool* origin, int64_t count) {
  const int64_t raw = wire[count];
  const bool sampling = (raw & (1LL << 62)) != 0;
  if (raw < 0 || (sampling ?
      (!(raw & (1LL << 33)) || ((raw >> 34) & ((1LL << 28) - 1)) % 4) :
      (raw >> 36) != 0)) return;
  // Sampling owns bits 34..61 only when bit 62 is set. Otherwise bits
  // 34/35 carry the native physical/delegated InDel receipt on EVERY rank.
  const int64_t flags = raw & ((1LL << (sampling ? 34 : 36)) - 1);
  const bool viable = flags & (1LL << 32), weighted = flags & (1LL << 33);
  const bool structural = flags & (1LL << 34), delegated = flags & (1LL << 35);
  // Only this protocol's accepted, error-free packet may apply before the
  // final host read. Legacy packets retain their original host-controlled path.
  const int64_t transfers = (flags >> 16) & 255;
  const int64_t remaining = (flags >> 24) & 255;
  if (!(flags & (1LL << 7)) || !(flags & (1LL << 6)) || (flags & 22) ||
      !(flags & (1LL << 5)) ||
      int(viable) + int(weighted) + int(delegated) != 1 ||
      (structural && (weighted || delegated)) || (delegated && !transfers) ||
      ((flags >> 8) & 255) != 0 ||
      transfers > 128 || (remaining == 0 && transfers == 0) || remaining > 128 ||
      static_cast<bool>(flags & 1) != (transfers > 0)) return;
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    const uint64_t value = static_cast<uint64_t>(wire[i]);
    tokens[i] = static_cast<int64_t>(value & 0xffffffffULL);
    origin[i] = (value & (1ULL << 32)) != 0;
  }
}

__global__ void unpack_tp_legacy_canvas_outcome_kernel(
    const int64_t* wire, int64_t* tokens, bool* origin, int64_t count) {
  const int64_t flags = wire[count];
  // Host code still validates and propagates status before launching. The
  // guard also prevents accidental pre-validation writes on direct callers.
  if (flags & ((1LL << 2) | (1LL << 4) | (1LL << 7))) return;
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    const uint64_t value = static_cast<uint64_t>(wire[i]);
    tokens[i] = static_cast<int64_t>(value & 0xffffffffULL);
    origin[i] = (value & (1ULL << 32)) != 0;
  }
}

template <bool TargetMajor, typename Objective = fa_decode::solver::chain::ZeroCutObjective>
int configure_persistent_viterbi(int shared_limit) {
  cudaFuncAttributes attributes{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, persistent_log_viterbi_kernel<TargetMajor, Objective>));
  int cells = 1;
  const int available = shared_limit - static_cast<int>(attributes.sharedSizeBytes);
  while (cells < kPersistentViterbiCells && cells * 2 * 20 <= available) cells *= 2;
  TORCH_CHECK(cells * 20 <= available, "device lacks persistent Viterbi shared memory");
  // Once per device/specialization, never a per-round CUDA attribute call.
  C10_CUDA_CHECK(cudaFuncSetAttribute(persistent_log_viterbi_kernel<TargetMajor, Objective>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, cells * 20));
  return cells;
}

struct CooperativeLaunchProperties {
  bool supported = false;
  int multiprocessors = 0;
  int alpha_blocks_per_sm = 0;
  int alpha_viterbi_blocks_per_sm = 0;
  int beta_blocks_per_sm = 0;
  int boolean_blocks_per_sm = 0;
};

struct CooperativeLaunchCacheEntry {
  std::once_flag initialized;
  std::once_flag viterbi_initialized;
  int viterbi_cells = 0;
  std::array<int, 4> viterbi_grid_capacity{};
  CooperativeLaunchProperties properties;
};

class CooperativeLaunchCache final {
 private:
  CooperativeLaunchCacheEntry& Entry(int device) {
    std::call_once(devices_initialized_, [this] {
      int device_count = 0;
      C10_CUDA_CHECK(cudaGetDeviceCount(&device_count));
      TORCH_CHECK(device_count > 0, "CUDA reports no visible devices");
      devices_.reserve(static_cast<std::size_t>(device_count));
      for (int index = 0; index < device_count; ++index)
        devices_.push_back(std::make_unique<CooperativeLaunchCacheEntry>());
    });
    TORCH_CHECK(
        device >= 0 && static_cast<std::size_t>(device) < devices_.size(),
        "CUDA device is outside the cached device table: ", device);
    return *devices_[device];
  }

 public:
  int ViterbiCells(int device) {
    auto& entry = Entry(device);
    std::call_once(entry.viterbi_initialized, [device, &entry] {
      const c10::cuda::CUDAGuard guard(
          c10::Device(c10::DeviceType::CUDA, device));
      int shared_limit = 0, shared_default = 0;
      C10_CUDA_CHECK(cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
      C10_CUDA_CHECK(cudaDeviceGetAttribute(&shared_default, cudaDevAttrMaxSharedMemoryPerBlock, device));
      shared_limit = std::max(shared_limit, shared_default);
      using namespace fa_decode::solver::chain;
      entry.viterbi_cells = std::min({
          configure_persistent_viterbi<false>(shared_limit),
          configure_persistent_viterbi<true>(shared_limit),
          configure_persistent_viterbi<true, BranchCutObjective>(shared_limit),
          configure_persistent_viterbi<true, ScalarCutObjective>(shared_limit)});
      int supported = 0, sms = 0;
      C10_CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCooperativeLaunch, device));
      C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
      if (supported) {
        const auto capacity = [sms](auto kernel) {
          int resident = 0;
          C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, kThreads, 0));
          // One CTA per SM is sufficient to expose state parallelism without
          // multiplying persistent grid-barrier participants unnecessarily.
          return resident > 0 ? sms : 0;
        };
        entry.viterbi_grid_capacity = {
          capacity(persistent_log_viterbi_kernel<false, ZeroCutObjective, true>),
          capacity(persistent_log_viterbi_kernel<true, ZeroCutObjective, true>),
          capacity(persistent_log_viterbi_kernel<true, BranchCutObjective, true>),
          capacity(persistent_log_viterbi_kernel<true, ScalarCutObjective, true>)};
      }
    });
    return entry.viterbi_cells;
  }

  template <bool TargetMajor, class Objective>
  int ViterbiGrid(int device, int64_t cells) {
    ViterbiCells(device);  // Same once-only BLOCK preparation as shared admission.
    using namespace fa_decode::solver::chain;
    constexpr int index = !TargetMajor ? 0 : std::is_same_v<Objective, ZeroCutObjective> ? 1 :
        std::is_same_v<Objective, BranchCutObjective> ? 2 : 3;
    return static_cast<int>(std::min<int64_t>(Entry(device).viterbi_grid_capacity[index],
        (cells + kThreads - 1) / kThreads));
  }

  const CooperativeLaunchProperties& Get(int device) {
    auto& entry = Entry(device);
    // Boolean-only preparation must not eagerly load/configure MAP kernels.
    std::call_once(entry.initialized, [device, &entry] {
      const c10::cuda::CUDAGuard guard(c10::Device(c10::DeviceType::CUDA, device));
      int supported = 0;
      C10_CUDA_CHECK(cudaDeviceGetAttribute(
          &supported, cudaDevAttrCooperativeLaunch, device));
      entry.properties.supported = supported != 0;
      C10_CUDA_CHECK(cudaDeviceGetAttribute(
          &entry.properties.multiprocessors,
          cudaDevAttrMultiProcessorCount, device));
      if (!entry.properties.supported) return;
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &entry.properties.alpha_blocks_per_sm,
          cooperative_alpha_kernel, kThreads, 0));
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &entry.properties.alpha_viterbi_blocks_per_sm,
          cooperative_alpha_viterbi_kernel, kThreads, 0));
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &entry.properties.beta_blocks_per_sm,
          cooperative_beta_kernel, kThreads, 0));
      C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &entry.properties.boolean_blocks_per_sm,
          cooperative_boolean_kernel, kThreads, 0));
    });
    return entry.properties;
  }

 private:
  std::once_flag devices_initialized_;
  std::vector<std::unique_ptr<CooperativeLaunchCacheEntry>> devices_;
};

CooperativeLaunchCache& cooperative_launch_cache() {
  static CooperativeLaunchCache cache;
  return cache;
}

const CooperativeLaunchProperties& cooperative_launch_properties(int device) {
  return cooperative_launch_cache().Get(device);
}

int persistent_viterbi_cell_capacity(int device) {
  return cooperative_launch_cache().ViterbiCells(device);
}

// Native capsule owners reserve the optional scratch with their rank buffer
// at BLOCK admission. Launch never allocates, synchronizes or reads a verdict.
// Tensor entrypoints validate the same complete global rank backing.
template <bool TargetMajor, typename Objective = fa_decode::solver::chain::ZeroCutObjective>
void launch_persistent_log_viterbi(
    cudaStream_t stream, double* scores, int64_t* back_tokens, int64_t* back_cells,
    int64_t* ranks, const double* maxima, const int64_t* tokens,
    const int32_t* sources, const int32_t* targets, const int32_t* groups,
    const int32_t* target_offsets, const bool* terminal,
    const bool* probability_validity, int32_t* output_status,
    int64_t* output_tokens, int64_t start_cell,
    int64_t horizon, int64_t cells, int64_t group_count,
    int64_t applications, int64_t vocabulary, int sort_count,
    const int32_t* layout_valid = nullptr, Objective objective = {},
    const int64_t* prefix_control = nullptr, const int64_t* round_control = nullptr,
    const int64_t* scalar_selection = nullptr, bool empty_scalar_only = false) {
  const bool global = cells > persistent_viterbi_cell_capacity(c10::cuda::current_device());
  if (global) {
    const int blocks = cooperative_launch_cache().ViterbiGrid<TargetMajor, Objective>(
        c10::cuda::current_device(), cells);
    if (blocks > 1) {
      int64_t* global_storage = ranks + cells;
      void* arguments[] = {&scores, &back_tokens, &back_cells, &ranks, &maxima, &tokens,
        &sources, &targets, &groups, &target_offsets, &terminal, &probability_validity,
        &output_status, &output_tokens, &start_cell, &horizon, &cells, &group_count,
        &applications, &vocabulary, &sort_count, &layout_valid, &objective, &prefix_control,
        &round_control, &scalar_selection, &empty_scalar_only, &global_storage};
      C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
          reinterpret_cast<void*>(persistent_log_viterbi_kernel<TargetMajor, Objective, true>),
          dim3(blocks), dim3(kThreads), arguments, 0, stream));
      return;
    }
  }
  const size_t shared_bytes = global ? 0 : sort_count * 20;
  persistent_log_viterbi_kernel<TargetMajor, Objective><<<1, kThreads, shared_bytes, stream>>>(
      scores, back_tokens, back_cells, ranks, maxima, tokens, sources, targets, groups,
      target_offsets, terminal, probability_validity, output_status, output_tokens,
      start_cell, horizon, cells, group_count, applications, vocabulary, sort_count,
      layout_valid, objective, prefix_control, round_control, scalar_selection,
      empty_scalar_only, global ? ranks + cells : nullptr);
}

void check_cuda_contiguous(const torch::Tensor& value, const char* name) {
  TORCH_CHECK(value.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(value.is_contiguous(), name, " must be contiguous");
}

void check_double(const torch::Tensor& value, const char* name) {
  check_cuda_contiguous(value, name);
  TORCH_CHECK(value.scalar_type() == torch::kFloat64, name, " must be float64");
}

void check_int32(const torch::Tensor& value, const char* name) {
  check_cuda_contiguous(value, name);
  TORCH_CHECK(value.scalar_type() == torch::kInt32, name, " must be int32");
}

void check_int64(const torch::Tensor& value, const char* name) {
  check_cuda_contiguous(value, name);
  TORCH_CHECK(value.scalar_type() == torch::kInt64, name, " must be int64");
}

void check_float(const torch::Tensor& value, const char* name) {
  check_cuda_contiguous(value, name);
  TORCH_CHECK(value.scalar_type() == torch::kFloat32, name, " must be float32");
}

void check_bool(const torch::Tensor& value, const char* name) {
  check_cuda_contiguous(value, name);
  TORCH_CHECK(value.scalar_type() == torch::kBool, name, " must be bool");
}

int launch_cooperative_boolean_raw(
    int32_t* target_pointer,
    int32_t* source_pointer,
    const bool* terminal_pointer,
    const bool* support_pointer,
    const int32_t* application_source_pointer,
    const int32_t* application_target_pointer,
    const int32_t* application_group_pointer,
    int64_t horizon,
    int64_t application_count,
    int64_t cell_count,
    int64_t group_count,
    int device,
    cudaStream_t stream,
    int64_t normalization_cell = -1,
    int32_t initial_epoch = 1,
    bool reset_workspaces = true,
    int32_t* final_output = nullptr,
    int64_t output_cell = 0,
    const int64_t* round_control = nullptr,
    const int64_t* checked_tokens = nullptr,
    int64_t checked_vocabulary = -1) {
  TORCH_CHECK(
      horizon > 0 &&
          horizon < static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
      "cooperative Boolean horizon exceeds the epoch range");
  TORCH_CHECK(
      normalization_cell >= -1 && normalization_cell < cell_count,
      "cooperative Boolean normalization cell is outside the workspace");
  TORCH_CHECK(
      final_output == nullptr ||
          (output_cell >= 0 && output_cell < cell_count &&
           (normalization_cell < 0 || output_cell == normalization_cell)),
      "cooperative Boolean output cell is outside the normalized workspace");
  TORCH_CHECK(
      initial_epoch > 0 &&
          static_cast<int64_t>(initial_epoch) + horizon <=
              static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
      "cooperative Boolean epoch range exceeds int32");
  const auto& launch = cooperative_launch_properties(device);
  TORCH_CHECK(
      launch.supported,
      "CUDA cooperative launch is unsupported");
  const int active_blocks_per_sm = launch.boolean_blocks_per_sm;
  TORCH_CHECK(
      active_blocks_per_sm > 0,
      "cooperative Boolean has zero occupancy");
  const int64_t requested_blocks = std::max<int64_t>(
      1, (std::max<int64_t>(application_count, cell_count) + kThreads - 1) /
             kThreads);
  const int blocks = static_cast<int>(std::min<int64_t>(
      requested_blocks,
      static_cast<int64_t>(launch.multiprocessors) * active_blocks_per_sm));
  const uintptr_t output_address = reinterpret_cast<uintptr_t>(final_output);
  const auto aliases = [output_address, cell_count](const int32_t* workspace) {
    const uintptr_t start = reinterpret_cast<uintptr_t>(workspace);
    return output_address >= start &&
        output_address - start < static_cast<uint64_t>(cell_count) * sizeof(int32_t);
  };
  bool output_aliases_workspace =
      final_output != nullptr && (aliases(target_pointer) || aliases(source_pointer));
  void* arguments[] = {
      &target_pointer,
      &source_pointer,
      &terminal_pointer,
      &support_pointer,
      &application_source_pointer,
      &application_target_pointer,
      &application_group_pointer,
      &horizon,
      &application_count,
      &cell_count,
      &group_count,
      &normalization_cell,
      &initial_epoch,
      &reset_workspaces,
      &final_output,
      &output_cell,
      &output_aliases_workspace,
      &round_control,
      &checked_tokens,
      &checked_vocabulary,
  };
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(cooperative_boolean_kernel),
      dim3(blocks), dim3(kThreads), arguments, 0, stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return blocks;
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

}  // namespace

bool cooperative_launch_supported() {
  int device = -1;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  return cooperative_launch_properties(device).supported;
}

void run_native_parallel_proposal_into_impl(
    torch::Tensor canvas,
    torch::Tensor slot_kinds,
    torch::Tensor original_mask,
    int64_t prompt_tail_len,
    torch::Tensor m2t_tokens,
    torch::Tensor m2t_probabilities,
    torch::Tensor t2t_tokens,
    torch::Tensor t2t_probabilities,
    torch::Tensor anti_loop_t2t_probabilities,
    int64_t mask_id,
    int64_t delete_id,
    int64_t split_id,
    int64_t token_editable_kind,
    int64_t mask_active_kind,
    double m2t_threshold,
    double edit_threshold,
    torch::Tensor input_snapshot,
    torch::Tensor accepted_history,
    torch::Tensor device_packet,
    int64_t history_size,
    torch::Tensor action_tape,
    torch::Tensor candidate_slot_kinds,
    torch::Tensor candidate_mask_positions,
    torch::Tensor host_record) {
  check_int64(canvas, "canvas");
  check_int64(slot_kinds, "slot_kinds");
  check_bool(original_mask, "original_mask");
  check_int64(m2t_tokens, "m2t_tokens");
  check_float(m2t_probabilities, "m2t_probabilities");
  check_int64(t2t_tokens, "t2t_tokens");
  check_float(t2t_probabilities, "t2t_probabilities");
  check_float(
      anti_loop_t2t_probabilities, "anti_loop_t2t_probabilities");
  TORCH_CHECK(
      canvas.dim() == 1 && slot_kinds.dim() == 1 && original_mask.dim() == 1,
      "native proposal canvas inputs must be vectors");
  TORCH_CHECK(
      canvas.sizes() == slot_kinds.sizes() &&
          canvas.sizes() == original_mask.sizes(),
      "native proposal canvas inputs differ in shape");
  TORCH_CHECK(
      prompt_tail_len >= 0 && prompt_tail_len <= canvas.numel(),
      "native proposal prompt tail is outside the canvas");
  const int64_t horizon = canvas.numel() - prompt_tail_len;
  TORCH_CHECK(
      horizon > 0 && horizon <= kNativeProposalMaximumHorizon,
      "native proposal horizon must be in [1, 128]");
  const auto proposal_shape = m2t_tokens.sizes();
  TORCH_CHECK(
      m2t_tokens.dim() == 1 && m2t_tokens.numel() == horizon &&
          m2t_probabilities.sizes() == proposal_shape &&
          t2t_tokens.sizes() == proposal_shape &&
          t2t_probabilities.sizes() == proposal_shape &&
          anti_loop_t2t_probabilities.sizes() == proposal_shape,
      "native proposal vectors must share the generated horizon");
  const int device = canvas.get_device();
  if (device_packet.defined()) {
    check_int64(input_snapshot, "proposal input snapshot");
    check_int64(accepted_history, "accepted proposal history");
    check_int64(device_packet, "proposal device packet");
    TORCH_CHECK(
        input_snapshot.sizes() == canvas.sizes() &&
            input_snapshot.data_ptr() != canvas.data_ptr() &&
            accepted_history.dim() == 2 &&
            accepted_history.size(1) == canvas.numel() + 2 * horizon &&
            history_size >= 0 && history_size <= accepted_history.size(0) &&
            device_packet.dim() == 1 && device_packet.numel() == 3 &&
            input_snapshot.get_device() == device &&
            accepted_history.get_device() == device &&
            device_packet.get_device() == device,
        "native proposal BLOCK workspace identity/shape is invalid");
    TORCH_CHECK(
        input_snapshot.data_ptr() != accepted_history.data_ptr() &&
            input_snapshot.data_ptr() != device_packet.data_ptr() &&
            accepted_history.data_ptr() != device_packet.data_ptr(),
        "native proposal BLOCK workspaces must not alias");
  }
  TORCH_CHECK(
      slot_kinds.get_device() == device && original_mask.get_device() == device &&
          m2t_tokens.get_device() == device &&
          m2t_probabilities.get_device() == device &&
          t2t_tokens.get_device() == device &&
          t2t_probabilities.get_device() == device &&
          anti_loop_t2t_probabilities.get_device() == device,
      "all native proposal tensors must share one CUDA device");

  const c10::cuda::CUDAGuard device_guard(canvas.device());
  const int64_t record_values =
      canvas.numel() + kNativeProposalHeaderValues +
      horizon * kNativeProposalRowValues;
  check_int64(action_tape, "proposal action output");
  check_int64(candidate_slot_kinds, "proposal kind output");
  check_bool(candidate_mask_positions, "proposal mask output");
  check_cuda_contiguous(host_record, "proposal record output");
  TORCH_CHECK(action_tape.sizes() == canvas.sizes() &&
                  candidate_slot_kinds.sizes() == slot_kinds.sizes() &&
                  candidate_mask_positions.dim() == 1 &&
                  candidate_mask_positions.numel() == horizon &&
                  host_record.dim() == 1 && host_record.numel() == record_values &&
                  host_record.scalar_type() == torch::kFloat64,
              "native proposal output layout mismatch");
  const auto overlaps = [](const torch::Tensor& a, const torch::Tensor& b) {
    if (!b.defined()) return false;
    const auto a0 = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto b0 = reinterpret_cast<uintptr_t>(b.data_ptr());
    return a0 < b0 + b.numel() * b.element_size() &&
           b0 < a0 + a.numel() * a.element_size();
  };
  const torch::Tensor outputs[] = {
      action_tape, candidate_slot_kinds, candidate_mask_positions, host_record};
  for (int i = 0; i < 4; ++i) {
    TORCH_CHECK(outputs[i].get_device() == device, "proposal output device mismatch");
    for (const auto& input : {canvas, slot_kinds, original_mask, m2t_tokens,
                             m2t_probabilities, t2t_tokens, t2t_probabilities,
                             anti_loop_t2t_probabilities, input_snapshot,
                             accepted_history, device_packet})
      TORCH_CHECK(!overlaps(outputs[i], input), "proposal output aliases input/workspace");
    for (int j = 0; j < i; ++j)
      TORCH_CHECK(!overlaps(outputs[i], outputs[j]), "proposal outputs overlap");
  }
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  native_parallel_proposal_kernel<<<1, 1, 0, stream>>>(
      canvas.data_ptr<int64_t>(),
      slot_kinds.data_ptr<int64_t>(),
      original_mask.data_ptr<bool>(),
      m2t_tokens.data_ptr<int64_t>(),
      m2t_probabilities.data_ptr<float>(),
      t2t_tokens.data_ptr<int64_t>(),
      t2t_probabilities.data_ptr<float>(),
      anti_loop_t2t_probabilities.data_ptr<float>(),
      action_tape.data_ptr<int64_t>(),
      candidate_slot_kinds.data_ptr<int64_t>(),
      candidate_mask_positions.data_ptr<bool>(),
      host_record.data_ptr<double>(),
      canvas.numel(),
      prompt_tail_len,
      horizon,
      mask_id,
      delete_id,
      split_id,
      token_editable_kind,
      mask_active_kind,
      static_cast<float>(m2t_threshold),
      static_cast<float>(edit_threshold),
      device_packet.defined() ? input_snapshot.data_ptr<int64_t>() : nullptr,
      device_packet.defined() ? accepted_history.data_ptr<int64_t>() : nullptr,
      history_size,
      device_packet.defined() ? accepted_history.size(0) : 0,
      device_packet.defined() ? device_packet.data_ptr<int64_t>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

pybind11::tuple run_native_parallel_proposal_impl(
    torch::Tensor canvas, torch::Tensor slot_kinds, torch::Tensor original_mask,
    int64_t prompt_tail_len, torch::Tensor m2t_tokens,
    torch::Tensor m2t_probabilities, torch::Tensor t2t_tokens,
    torch::Tensor t2t_probabilities, torch::Tensor anti_loop_t2t_probabilities,
    int64_t mask_id, int64_t delete_id, int64_t split_id,
    int64_t token_editable_kind, int64_t mask_active_kind,
    double m2t_threshold, double edit_threshold, torch::Tensor input_snapshot = {},
    torch::Tensor accepted_history = {}, torch::Tensor device_packet = {},
    int64_t history_size = 0) {
  const int64_t horizon = canvas.numel() - prompt_tail_len;
  TORCH_CHECK(horizon > 0 && horizon <= kNativeProposalMaximumHorizon,
              "native proposal horizon must be in [1, 128]");
  auto action_tape = torch::empty_like(canvas);
  auto candidate_slot_kinds = torch::empty_like(slot_kinds);
  auto candidate_mask_positions = torch::empty({horizon}, canvas.options().dtype(torch::kBool));
  auto host_record = torch::empty(
      {canvas.numel() + kNativeProposalHeaderValues + horizon * kNativeProposalRowValues},
      canvas.options().dtype(torch::kFloat64));
  run_native_parallel_proposal_into_impl(
      canvas, slot_kinds, original_mask, prompt_tail_len, m2t_tokens,
      m2t_probabilities, t2t_tokens, t2t_probabilities,
      anti_loop_t2t_probabilities, mask_id, delete_id, split_id,
      token_editable_kind, mask_active_kind, m2t_threshold, edit_threshold,
      input_snapshot, accepted_history, device_packet, history_size,
      action_tape, candidate_slot_kinds, candidate_mask_positions, host_record);
  return pybind11::make_tuple(
      action_tape, candidate_slot_kinds, candidate_mask_positions, host_record);
}

pybind11::tuple run_native_parallel_proposal(
    torch::Tensor canvas, torch::Tensor slot_kinds, torch::Tensor original_mask,
    int64_t prompt_tail_len, torch::Tensor m2t_tokens,
    torch::Tensor m2t_probabilities, torch::Tensor t2t_tokens,
    torch::Tensor t2t_probabilities, torch::Tensor anti_loop_t2t_probabilities,
    int64_t mask_id, int64_t delete_id, int64_t split_id,
    int64_t token_editable_kind, int64_t mask_active_kind,
    double m2t_threshold, double edit_threshold) {
  return run_native_parallel_proposal_impl(
      canvas, slot_kinds, original_mask, prompt_tail_len, m2t_tokens,
      m2t_probabilities, t2t_tokens, t2t_probabilities,
      anti_loop_t2t_probabilities, mask_id, delete_id, split_id,
      token_editable_kind, mask_active_kind, m2t_threshold, edit_threshold);
}


void run_native_device_proposal_into(
    torch::Tensor canvas, torch::Tensor slot_kinds, torch::Tensor original_mask,
    int64_t prompt_tail_len, torch::Tensor m2t_tokens,
    torch::Tensor m2t_probabilities, torch::Tensor t2t_tokens,
    torch::Tensor t2t_probabilities, torch::Tensor anti_loop_t2t_probabilities,
    int64_t mask_id, int64_t delete_id, int64_t split_id,
    int64_t token_editable_kind, int64_t mask_active_kind,
    double m2t_threshold, double edit_threshold, torch::Tensor input_snapshot,
    torch::Tensor accepted_history, torch::Tensor device_packet, int64_t history_size,
    torch::Tensor action_tape, torch::Tensor candidate_slot_kinds,
    torch::Tensor candidate_mask_positions, torch::Tensor host_record) {
  run_native_parallel_proposal_into_impl(
      canvas, slot_kinds, original_mask, prompt_tail_len, m2t_tokens,
      m2t_probabilities, t2t_tokens, t2t_probabilities,
      anti_loop_t2t_probabilities, mask_id, delete_id, split_id,
      token_editable_kind, mask_active_kind, m2t_threshold, edit_threshold,
      input_snapshot, accepted_history, device_packet, history_size,
      action_tape, candidate_slot_kinds, candidate_mask_positions, host_record);
}

template <bool PreserveNativeBarrier = false, bool PosteriorQueries = false, bool SemanticTransport = false>
void run_weighted_viterbi_transfer_into(
    torch::Tensor canvas, torch::Tensor kinds, torch::Tensor origin,
    torch::Tensor selected, torch::Tensor scores, torch::Tensor normalizers,
    torch::Tensor status, torch::Tensor packet, torch::Tensor candidate,
    torch::Tensor candidate_kinds, torch::Tensor masks, torch::Tensor record,
    torch::Tensor input_snapshot, torch::Tensor accepted_history,
    int64_t history_size,
    int64_t tail, int64_t mask_id, int64_t delete_id, int64_t split_id,
    int64_t editable_kind, int64_t mask_kind, double m2t_threshold, double t2t_margin,
    c10::optional<torch::Tensor> round_control = c10::nullopt) {
  check_int64(canvas, "canvas"); check_int64(kinds, "kinds");
  check_bool(origin, "origin"); check_int64(selected, "selected");
  check_cuda_contiguous(scores, "scores"); check_cuda_contiguous(normalizers, "normalizers");
  check_int32(status, "status"); check_int64(packet, "packet");
  check_int64(candidate, "candidate"); check_int64(candidate_kinds, "candidate_kinds");
  check_bool(masks, "masks"); check_cuda_contiguous(record, "record");
  check_int64(input_snapshot, "input_snapshot");
  check_int64(accepted_history, "accepted_history");
  const int64_t count = canvas.numel(), horizon = selected.numel();
  TORCH_CHECK(canvas.dim() == 1 && kinds.sizes() == canvas.sizes() &&
      origin.sizes() == canvas.sizes() && tail >= 0 && tail + horizon == count &&
      horizon > 0 && horizon <= 128 && selected.dim() == 1 &&
      scores.dim() == 2 && scores.size(0) == horizon && scores.size(1) > 0 &&
      (PosteriorQueries ?
          (scores.scalar_type() == torch::kFloat64 && scores.size(1) == 2 &&
           (normalizers.scalar_type() == torch::kFloat64 || normalizers.scalar_type() == torch::kFloat32) && normalizers.dim() == 2 &&
           normalizers.size(0) == horizon && normalizers.size(1) > 0) :
          (scores.scalar_type() == torch::kFloat32 && normalizers.scalar_type() == torch::kFloat32 &&
           normalizers.dim() == 1 && normalizers.numel() == horizon)) && status.numel() == 1 &&
      packet.dim() == 1 && packet.numel() == 3 && candidate.sizes() == canvas.sizes() &&
      candidate_kinds.sizes() == kinds.sizes() && masks.dim() == 1 && masks.numel() == horizon &&
      record.dim() == 1 && record.scalar_type() == torch::kFloat64 &&
      record.numel() == count + kNativeProposalHeaderValues + horizon * kNativeProposalRowValues &&
      input_snapshot.sizes() == canvas.sizes() && accepted_history.dim() == 2 &&
      accepted_history.size(0) > 0 &&
      accepted_history.size(1) == count + 2 * horizon &&
      history_size >= 0 && history_size <= accepted_history.size(0) &&
      candidate.data_ptr() != canvas.data_ptr() && candidate_kinds.data_ptr() != kinds.data_ptr(),
      "weighted transfer BLOCK shape/ownership mismatch");
  for (const auto& t : {kinds, origin, selected, scores, normalizers, status,
                        packet, candidate, candidate_kinds, masks, record,
                        input_snapshot, accepted_history})
    TORCH_CHECK(t.device() == canvas.device(), "weighted transfer device mismatch");
  const auto overlaps = [](const torch::Tensor& a, const torch::Tensor& b) {
    const uintptr_t ab = reinterpret_cast<uintptr_t>(a.data_ptr());
    const uintptr_t bb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return ab < bb + b.numel() * b.element_size() &&
           bb < ab + a.numel() * a.element_size();
  };
  const torch::Tensor outputs[] = {
      candidate, candidate_kinds, masks, record, status, packet, input_snapshot};
  const torch::Tensor inputs[] = {
      canvas, kinds, origin, selected, scores, normalizers, accepted_history};
  for (size_t i = 0; i < sizeof(outputs) / sizeof(outputs[0]); ++i) {
    for (const auto& input : inputs)
      TORCH_CHECK(!overlaps(outputs[i], input), "weighted output aliases input/workspace");
    for (size_t j = 0; j < i; ++j)
      TORCH_CHECK(!overlaps(outputs[i], outputs[j]), "weighted outputs overlap");
  }
  TORCH_CHECK(std::isfinite(m2t_threshold) && std::isfinite(t2t_margin),
              "weighted thresholds must be finite");
  const auto* control = checked_round_control(round_control, {canvas, kinds, origin, selected, scores,
      normalizers, status, packet, candidate, candidate_kinds, masks, record, input_snapshot, accepted_history});
  const c10::cuda::CUDAGuard guard(canvas.device());
  const auto stream = at::cuda::getCurrentCUDAStream(canvas.get_device()).stream();
    weighted_viterbi_transfer_kernel<<<1, 128, 0, stream>>>(
        canvas.data_ptr<int64_t>(), kinds.data_ptr<int64_t>(), origin.data_ptr<bool>(),
        selected.data_ptr<int64_t>(), PosteriorQueries ? nullptr : scores.data_ptr<float>(),
        PosteriorQueries ? nullptr : normalizers.data_ptr<float>(),
        status.data_ptr<int32_t>(), packet.data_ptr<int64_t>(), candidate.data_ptr<int64_t>(),
        candidate_kinds.data_ptr<int64_t>(), masks.data_ptr<bool>(), record.data_ptr<double>(),
        input_snapshot.data_ptr<int64_t>(), accepted_history.data_ptr<int64_t>(),
        history_size, accepted_history.size(0), count, tail, horizon,
        PosteriorQueries ? normalizers.size(1) : scores.size(1),
        mask_id, delete_id, split_id,
        editable_kind, mask_kind, m2t_threshold, t2t_margin,
        PosteriorQueries ? scores.data_ptr<double>() : nullptr, nullptr, PreserveNativeBarrier, SemanticTransport, control);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void prepare_compact_viterbi_scores(
    torch::Tensor logits,
    torch::Tensor scores,
    torch::Tensor reserved_token_ids,
    torch::Tensor invalid_rows) {
  check_cuda_contiguous(logits, "logits");
  check_float(scores, "scores");
  check_int64(reserved_token_ids, "reserved_token_ids");
  check_int32(invalid_rows, "invalid_rows");
  TORCH_CHECK(
      logits.dim() == 2 && logits.size(0) > 0 && logits.size(0) <= 128 &&
          logits.size(1) > 0 && scores.sizes() == logits.sizes() &&
          reserved_token_ids.dim() == 1 && reserved_token_ids.numel() == 3 &&
          invalid_rows.dim() == 1 && invalid_rows.numel() == logits.size(0) &&
          (logits.scalar_type() == torch::kBFloat16 ||
           logits.scalar_type() == torch::kFloat16 ||
           logits.scalar_type() == torch::kFloat32),
      "compact Viterbi score geometry/dtype mismatch");
  for (const auto& value : {scores, reserved_token_ids, invalid_rows}) {
    TORCH_CHECK(value.device() == logits.device(),
                "compact Viterbi score device mismatch");
  }
  const auto overlaps = [](const torch::Tensor& a, const torch::Tensor& b) {
    const uintptr_t ab = reinterpret_cast<uintptr_t>(a.data_ptr());
    const uintptr_t bb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return ab < bb + b.numel() * b.element_size() &&
           bb < ab + a.numel() * a.element_size();
  };
  TORCH_CHECK(
      !overlaps(scores, logits) && !overlaps(scores, reserved_token_ids) &&
          !overlaps(scores, invalid_rows) && !overlaps(logits, reserved_token_ids) &&
          !overlaps(logits, invalid_rows) &&
          !overlaps(invalid_rows, reserved_token_ids),
      "compact Viterbi score inputs/outputs overlap");
  const c10::cuda::CUDAGuard guard(logits.device());
  const auto stream = at::cuda::getCurrentCUDAStream(logits.get_device()).stream();
  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half,
      at::ScalarType::BFloat16,
      logits.scalar_type(),
      "prepare_compact_viterbi_scores",
      [&] {
        prepare_compact_viterbi_scores_kernel<scalar_t>
            <<<logits.size(0), kThreads, 0, stream>>>(
                logits.data_ptr<scalar_t>(),
                scores.data_ptr<float>(),
                reserved_token_ids.data_ptr<int64_t>(),
                invalid_rows.data_ptr<int32_t>(),
                logits.size(1));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}



void pack_tp_device_proposal_outcome(
    torch::Tensor current_tokens, torch::Tensor current_origin,
    torch::Tensor candidate_tokens, torch::Tensor candidate_origin,
    torch::Tensor aligned, torch::Tensor viability, torch::Tensor packet,
    torch::Tensor input_snapshot, torch::Tensor record,
    torch::Tensor history, int64_t history_size, torch::Tensor wire,
    int64_t horizon, int64_t mask_id, bool require_nonempty, bool boolean_evaluated,
    bool weighted_result = false, c10::optional<torch::Tensor> sampling_packet = c10::nullopt,
    c10::optional<torch::Tensor> semantic_control = c10::nullopt, int64_t semantic_capacity = 0,
    c10::optional<torch::Tensor> round_control = c10::nullopt,
    c10::optional<torch::Tensor> scalar_control = c10::nullopt,
    c10::optional<torch::Tensor> native_control = c10::nullopt) {
  TORCH_CHECK(!round_control.has_value() || (!weighted_result && boolean_evaluated),
      "weighted branch protocol not supported");
  TORCH_CHECK(!semantic_control.has_value() || (!sampling_packet.has_value() &&
      (round_control.has_value() || (weighted_result && !boolean_evaluated))),
              "semantic TP status cannot alias Boolean/sampling protocol");
  check_int64(current_tokens, "current_tokens");
  check_bool(current_origin, "current_origin");
  check_int64(candidate_tokens, "candidate_tokens");
  check_bool(candidate_origin, "candidate_origin");
  check_bool(aligned, "aligned");
  check_int32(viability, "viability");
  check_int64(packet, "packet");
  check_int64(input_snapshot, "input_snapshot");
  check_cuda_contiguous(record, "record");
  check_int64(history, "history");
  check_int64(wire, "wire");
  const int64_t count = current_tokens.numel();
  const int device = current_tokens.get_device();
  TORCH_CHECK(
      horizon > 0 && horizon <= kNativeProposalMaximumHorizon && count >= horizon &&
          current_tokens.dim() == 1 &&
          candidate_tokens.sizes() == current_tokens.sizes() &&
          current_origin.sizes() == current_tokens.sizes() &&
          candidate_origin.sizes() == current_tokens.sizes() &&
          input_snapshot.sizes() == current_tokens.sizes() &&
          input_snapshot.data_ptr() != current_tokens.data_ptr() &&
          input_snapshot.data_ptr() != candidate_tokens.data_ptr() &&
          history.dim() == 2 && history.size(1) == count + 2 * horizon &&
          history_size >= 0 && history_size <= history.size(0) &&
          packet.dim() == 1 && packet.numel() == 3 && aligned.numel() == 1 &&
          viability.numel() == 1 && wire.dim() == 1 && wire.numel() == count + 1 &&
          record.scalar_type() == torch::kFloat64 && record.dim() == 1 &&
          record.numel() == count + kNativeProposalHeaderValues +
                                horizon * kNativeProposalRowValues,
      "device proposal outcome BLOCK shape/ownership mismatch");
  for (const auto& value : {current_origin, candidate_tokens, candidate_origin,
                           aligned, viability, packet, input_snapshot, record,
                           history, wire})
    TORCH_CHECK(value.get_device() == device, "device proposal outcome device mismatch");
  const auto overlaps = [](const torch::Tensor& a, const torch::Tensor& b) {
    const uintptr_t ab = reinterpret_cast<uintptr_t>(a.data_ptr());
    const uintptr_t bb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return ab < bb + b.numel() * b.element_size() &&
           bb < ab + a.numel() * a.element_size();
  };
  const torch::Tensor buffers[] = {
      current_tokens, current_origin, candidate_tokens, candidate_origin,
      aligned, viability, packet, input_snapshot, record, history, wire,
  };
  for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); ++i) {
    for (size_t j = 0; j < i; ++j) {
      const bool exact_origin_alias =
          ((i == 3 && j == 1) || (i == 1 && j == 3)) &&
          candidate_origin.data_ptr() == current_origin.data_ptr() &&
          candidate_origin.numel() == current_origin.numel();
      TORCH_CHECK(
          exact_origin_alias || !overlaps(buffers[i], buffers[j]),
          "device proposal outcome buffers overlap");
    }
  }
  if (sampling_packet.has_value()) {
    check_int64(*sampling_packet, "sampling_packet");
    TORCH_CHECK((weighted_result || round_control.has_value()) && sampling_packet->dim() == 1 && sampling_packet->numel() == 2 &&
        sampling_packet->get_device() == device, "sampling TP packet shape/device mismatch");
    for (const auto& value : buffers)
      TORCH_CHECK(!overlaps(*sampling_packet, value), "sampling TP packet overlaps transport");
  }
  if (semantic_control.has_value()) {
    check_int64(*semantic_control, "semantic_control");
    TORCH_CHECK(semantic_control->dim() == 1 && semantic_control->numel() == 4 &&
                semantic_control->get_device() == device && semantic_capacity > 0,
                "semantic TP control shape/device/capacity mismatch");
    for (const auto& value : buffers)
      TORCH_CHECK(!overlaps(*semantic_control, value), "semantic TP control overlaps transport");
  } else {
    TORCH_CHECK(semantic_capacity == 0, "semantic capacity has no control owner");
  }
  if (scalar_control.has_value()) {
    check_int64(*scalar_control, "scalar_control");
    TORCH_CHECK(semantic_control.has_value() && scalar_control->sizes() == at::IntArrayRef({2}) &&
        scalar_control->get_device() == device, "scalar TP control owner/shape/device");
    for (const auto& value : buffers) TORCH_CHECK(!overlaps(*scalar_control, value), "scalar control aliases transport");
    TORCH_CHECK(!overlaps(*scalar_control, *semantic_control), "scalar control aliases prefix");
  }
  const c10::cuda::CUDAGuard guard(current_tokens.device());
  const auto* control = checked_round_control(round_control, {current_tokens, current_origin, candidate_tokens,
      candidate_origin, aligned, viability, packet, input_snapshot, record, history, wire});
  TORCH_CHECK(!native_control || !sampling_packet, "native structural receipt cannot alias sampling draws");
  const auto* native = checked_round_control(native_control, {current_tokens, current_origin, candidate_tokens,
      candidate_origin, aligned, viability, packet, input_snapshot, record, history, wire});
  if (native_control) {
    checked_round_control(round_control, {*native_control});
    if (semantic_control) checked_round_control(native_control, {*semantic_control});
    if (scalar_control) checked_round_control(native_control, {*scalar_control});
  }
  if (semantic_control.has_value()) checked_round_control(round_control, {*semantic_control});
  if (scalar_control.has_value()) checked_round_control(round_control, {*scalar_control});
  if (sampling_packet.has_value()) checked_round_control(round_control, {*sampling_packet});
  const auto stream = at::cuda::getCurrentCUDAStream(device).stream();
  pack_tp_device_proposal_outcome_kernel<<<1, 128, 0, stream>>>(
      current_tokens.data_ptr<int64_t>(), current_origin.data_ptr<bool>(),
      candidate_tokens.data_ptr<int64_t>(), candidate_origin.data_ptr<bool>(),
      aligned.data_ptr<bool>(), viability.data_ptr<int32_t>(),
      packet.data_ptr<int64_t>(), input_snapshot.data_ptr<int64_t>(),
      record.data_ptr<double>(), history.data_ptr<int64_t>(), history_size, history.size(0),
      wire.data_ptr<int64_t>(), count, horizon, mask_id, require_nonempty, boolean_evaluated,
      weighted_result, sampling_packet.has_value() ? sampling_packet->data_ptr<int64_t>() : nullptr,
      semantic_control.has_value() ? semantic_control->data_ptr<int64_t>() : nullptr, semantic_capacity, control,
      scalar_control.has_value() ? scalar_control->data_ptr<int64_t>() : nullptr, native);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void pack_tp_canvas_outcome(
    torch::Tensor current_tokens,
    torch::Tensor origin_mask,
    torch::Tensor canvas_aligned,
    torch::Tensor wire,
    int64_t mask_id,
    bool changed,
    bool done) {
  check_int64(current_tokens, "current_tokens");
  check_bool(origin_mask, "origin_mask");
  check_bool(canvas_aligned, "canvas_aligned");
  check_int64(wire, "wire");
  TORCH_CHECK(
      current_tokens.dim() == 1 && origin_mask.sizes() == current_tokens.sizes(),
      "TP canvas tokens and origin mask must be aligned vectors");
  TORCH_CHECK(
      canvas_aligned.numel() == 1,
      "TP canvas alignment predicate must contain one value");
  TORCH_CHECK(
      wire.dim() == 1 && wire.numel() == current_tokens.numel() + 1,
      "TP canvas wire must contain the canvas plus one status value");
  const int device = current_tokens.get_device();
  TORCH_CHECK(
      origin_mask.get_device() == device && canvas_aligned.get_device() == device &&
          wire.get_device() == device,
      "TP canvas pack tensors must share one CUDA device");
  const c10::cuda::CUDAGuard device_guard(current_tokens.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  pack_tp_canvas_outcome_kernel<<<1, 128, 0, stream>>>(
      current_tokens.data_ptr<int64_t>(),
      origin_mask.data_ptr<bool>(),
      canvas_aligned.data_ptr<bool>(),
      wire.data_ptr<int64_t>(),
      current_tokens.numel(),
      mask_id,
      changed,
      done);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void unpack_tp_device_proposal_outcome(
    torch::Tensor wire, torch::Tensor tokens, torch::Tensor origin) {
  check_int64(wire, "wire");
  check_int64(tokens, "tokens");
  check_bool(origin, "origin");
  TORCH_CHECK(tokens.dim() == 1 && origin.sizes() == tokens.sizes() &&
                  wire.dim() == 1 && wire.numel() == tokens.numel() + 1 &&
                  wire.get_device() == tokens.get_device() &&
                  origin.get_device() == tokens.get_device(),
              "device proposal TP unpack shape/device mismatch");
  const c10::cuda::CUDAGuard guard(tokens.device());
  const auto stream = at::cuda::getCurrentCUDAStream(tokens.get_device()).stream();
  unpack_tp_device_proposal_outcome_kernel<<<1, 128, 0, stream>>>(
      wire.data_ptr<int64_t>(), tokens.data_ptr<int64_t>(),
      origin.data_ptr<bool>(), tokens.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void unpack_tp_legacy_canvas_outcome(
    torch::Tensor wire, torch::Tensor tokens, torch::Tensor origin) {
  check_int64(wire, "wire");
  check_int64(tokens, "tokens");
  check_bool(origin, "origin");
  TORCH_CHECK(tokens.dim() == 1 && origin.sizes() == tokens.sizes() &&
                  wire.dim() == 1 && wire.numel() == tokens.numel() + 1 &&
                  wire.get_device() == tokens.get_device() &&
                  origin.get_device() == tokens.get_device(),
              "legacy TP unpack shape/device mismatch");
  const c10::cuda::CUDAGuard guard(tokens.device());
  const auto stream = at::cuda::getCurrentCUDAStream(tokens.get_device()).stream();
  unpack_tp_legacy_canvas_outcome_kernel<<<1, 128, 0, stream>>>(
      wire.data_ptr<int64_t>(), tokens.data_ptr<int64_t>(),
      origin.data_ptr<bool>(), tokens.numel());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t run_cooperative_alpha_guarded(
    torch::Tensor alpha,
    torch::Tensor group_sums,
    torch::Tensor application_sources,
    torch::Tensor application_targets,
    torch::Tensor application_groups,
    torch::Tensor probabilities,
    int64_t structural_token,
    torch::Tensor structural_allowed,
    const int64_t* round_control) {
  check_double(alpha, "alpha");
  check_double(group_sums, "group_sums");
  check_int32(application_sources, "application_sources");
  check_int32(application_targets, "application_targets");
  check_int32(application_groups, "application_groups");
  check_double(probabilities, "probabilities");
  TORCH_CHECK(alpha.dim() == 2, "alpha must have shape [H + 1, cells]");
  TORCH_CHECK(group_sums.dim() == 2, "group_sums must have shape [H, edges]");
  TORCH_CHECK(
      probabilities.dim() == 2,
      "probabilities must have shape [H, vocabulary]");
  TORCH_CHECK(
      application_sources.dim() == 1 && application_targets.dim() == 1 &&
          application_groups.dim() == 1,
      "cooperative applications must be vectors");
  TORCH_CHECK(
      application_sources.numel() == application_targets.numel() &&
          application_sources.numel() == application_groups.numel(),
      "cooperative application vectors differ in length");
  int64_t horizon = group_sums.size(0);
  int64_t cell_count = alpha.size(1);
  int64_t edge_count = group_sums.size(1);
  TORCH_CHECK(alpha.size(0) == horizon + 1, "alpha horizon differs from group sums");
  TORCH_CHECK(
      probabilities.size(0) == horizon,
      "probability horizon differs from group sums");
  TORCH_CHECK(horizon > 0, "cooperative alpha requires a positive horizon");
  TORCH_CHECK(cell_count > 0 && edge_count > 0, "alpha geometry must be positive");
  TORCH_CHECK(
      alpha.get_device() == group_sums.get_device() &&
          alpha.get_device() == application_sources.get_device() &&
          alpha.get_device() == application_targets.get_device() &&
          alpha.get_device() == application_groups.get_device() &&
          alpha.get_device() == probabilities.get_device(),
      "all cooperative alpha tensors must share one CUDA device");
  if (structural_token >= 0) {
    check_cuda_contiguous(structural_allowed, "structural_allowed");
    TORCH_CHECK(
        structural_allowed.scalar_type() == torch::kBool,
        "structural_allowed must be bool");
    TORCH_CHECK(
        structural_allowed.dim() == 1 && structural_allowed.numel() == horizon,
        "structural_allowed must have shape [H]");
    TORCH_CHECK(
        structural_token < probabilities.size(1),
        "structural token is outside the vocabulary");
    TORCH_CHECK(
        alpha.get_device() == structural_allowed.get_device(),
        "structural guard must share the alpha CUDA device");
  } else {
    TORCH_CHECK(
        structural_allowed.numel() == 0,
        "absent structural action requires an empty guard");
  }

  const c10::cuda::CUDAGuard device_guard(alpha.device());
  const int device = alpha.get_device();
  const auto& launch = cooperative_launch_properties(device);
  TORCH_CHECK(launch.supported, "CUDA cooperative launch is unsupported");
  const int active_blocks_per_sm = launch.alpha_blocks_per_sm;
  TORCH_CHECK(active_blocks_per_sm > 0, "cooperative alpha has zero occupancy");
  int64_t application_count = application_sources.numel();
  const int64_t requested_blocks = std::max<int64_t>(
      1, (std::max<int64_t>(application_count, cell_count) + kThreads - 1) /
             kThreads);
  const int blocks = static_cast<int>(std::min<int64_t>(
      requested_blocks,
      static_cast<int64_t>(launch.multiprocessors) * active_blocks_per_sm));

  double* alpha_pointer = alpha.data_ptr<double>();
  const double* group_pointer = group_sums.data_ptr<double>();
  const int32_t* source_pointer = application_sources.data_ptr<int32_t>();
  const int32_t* target_pointer = application_targets.data_ptr<int32_t>();
  const int32_t* application_group_pointer = application_groups.data_ptr<int32_t>();
  const double* probability_pointer = probabilities.data_ptr<double>();
  int64_t vocabulary_size = probabilities.size(1);
  const bool* allowed_pointer =
      structural_token >= 0 ? structural_allowed.data_ptr<bool>() : nullptr;
  void* arguments[] = {
      &alpha_pointer,
      &group_pointer,
      &source_pointer,
      &target_pointer,
      &application_group_pointer,
      &horizon,
      &application_count,
      &cell_count,
      &edge_count,
      &probability_pointer,
      &vocabulary_size,
      &structural_token,
      &allowed_pointer,
      &round_control,
  };
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(cooperative_alpha_kernel),
      dim3(blocks),
      dim3(kThreads),
      arguments,
      0,
      stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return blocks;
}

int64_t run_cooperative_alpha(
    torch::Tensor alpha, torch::Tensor group_sums, torch::Tensor sources,
    torch::Tensor targets, torch::Tensor groups, torch::Tensor probabilities,
    int64_t structural_token, torch::Tensor allowed) {
  return run_cooperative_alpha_guarded(alpha, group_sums, sources, targets, groups,
      probabilities, structural_token, allowed, nullptr);
}

void run_persistent_log_viterbi_impl(
    torch::Tensor scores, torch::Tensor back_tokens, torch::Tensor back_cells,
    torch::Tensor prefix_rank, torch::Tensor group_maxima, torch::Tensor group_tokens,
    torch::Tensor sources, torch::Tensor targets, torch::Tensor groups,
    int64_t vocabulary_size, torch::Tensor target_offsets,
    torch::Tensor terminal = torch::Tensor(),
    torch::Tensor probability_validity = torch::Tensor(),
    torch::Tensor output_status = torch::Tensor(),
    torch::Tensor output_tokens = torch::Tensor(), int64_t start_cell = -1,
    const std::vector<torch::Tensor>* semantic = nullptr,
    torch::Tensor prefix_control = torch::Tensor(),
    const std::vector<torch::Tensor>* scalar = nullptr,
    c10::optional<torch::Tensor> round_control = c10::nullopt,
    int64_t shared_resident_bytes = 0, bool compact_scalar_banks = false,
    c10::optional<torch::Tensor> product_valid = c10::nullopt) {
  check_double(scores, "Viterbi scores");
  check_double(group_maxima, "Viterbi group maxima");
  check_int64(back_tokens, "Viterbi back tokens");
  check_int64(back_cells, "Viterbi back cells");
  check_int64(prefix_rank, "Viterbi prefix rank");
  check_int64(group_tokens, "Viterbi group tokens");
  check_int32(sources, "Viterbi application sources");
  check_int32(targets, "Viterbi application targets");
  check_int32(groups, "Viterbi application groups");
  TORCH_CHECK(scores.dim() == 2 && group_maxima.dim() == 2,
              "Viterbi score geometry must be matrices");
  const int64_t horizon = group_maxima.size(0);
  const int64_t cells = scores.size(1);
  const int64_t numerical_groups = group_maxima.size(1);
  TORCH_CHECK(!compact_scalar_banks || (scalar && numerical_groups % 3 == 0 &&
      numerical_groups / 3 <= INT32_MAX / 13), "scalar numeric bank geometry");
  const int64_t group_count = compact_scalar_banks ? numerical_groups / 3 * 13 : numerical_groups;
  TORCH_CHECK(!compact_scalar_banks || product_valid.has_value(), "scalar product validity is required");
  const int32_t* product_validity = nullptr;
  if (product_valid.has_value()) {
    check_int32(*product_valid, "scalar product validity");
    TORCH_CHECK(product_valid->dim() == 0 && product_valid->device() == scores.device(), "scalar product validity shape/device");
    product_validity = product_valid->data_ptr<int32_t>();
    checked_round_control(round_control, {*product_valid});
    const auto a = reinterpret_cast<uintptr_t>(product_validity);
    for (const auto& t : {scores, back_tokens, back_cells, prefix_rank, output_status, output_tokens}) if (t.defined()) {
      const auto b = reinterpret_cast<uintptr_t>(t.data_ptr());
      TORCH_CHECK(!t.nbytes() || a + 4 <= b || b + t.nbytes() <= a, "scalar validity aliases output");
    }
    if (semantic) for (size_t i = 6; i < semantic->size(); ++i) {
      const auto& t = (*semantic)[i]; const auto b = reinterpret_cast<uintptr_t>(t.data_ptr());
      TORCH_CHECK(!t.nbytes() || a + 4 <= b || b + t.nbytes() <= a, "scalar validity aliases loss");
    }
  }
  const int64_t semantic_groups = scalar ? group_count / 13 : group_count;
  if (scalar) TORCH_CHECK(semantic && scalar->size() == 2 && prefix_control.defined() &&
      cells % 3 == 0 && group_count % 13 == 0 && start_cell >= 0 && start_cell < cells / 3,
      "scalar product geometry");
  const bool owned_global_rank = cells > 0 && cells <= kGlobalViterbiCells &&
      prefix_rank.dim() == 1 && prefix_rank.numel() == viterbi_rank_elements(cells);
  TORCH_CHECK(horizon > 0 && cells > 0 &&
              (cells <= persistent_viterbi_cell_capacity(scores.get_device()) || owned_global_rank) &&
              group_count > 0 && scores.size(0) == horizon + 1,
              "persistent Viterbi capacity/geometry is unsupported");
  TORCH_CHECK(vocabulary_size > 0 &&
              vocabulary_size <= (INT64_MAX - 1) / cells,
              "Viterbi prefix key overflows int64");
  TORCH_CHECK(back_tokens.sizes() == scores.sizes() &&
              back_cells.sizes() == scores.sizes() && prefix_rank.dim() == 1 &&
              (prefix_rank.numel() == cells || owned_global_rank) && group_tokens.sizes() == group_maxima.sizes(),
              "Viterbi output shape differs from its geometry");
  TORCH_CHECK(sources.dim() == 1 && targets.dim() == 1 && groups.dim() == 1 &&
              sources.numel() == targets.numel() && sources.numel() == groups.numel() &&
              sources.numel() * 12 +
                  (target_offsets.defined() ? target_offsets.numel() * 4 : 0) <=
                  kNativeLayoutMaxBytes,
              "Viterbi application layout exceeds capacity");
  if (target_offsets.defined()) {
    check_int32(target_offsets, "Viterbi target offsets");
    TORCH_CHECK(target_offsets.dim() == 1 && target_offsets.numel() == cells + 1 &&
                target_offsets.device() == scores.device(), "Viterbi target offsets geometry");
  }
  const bool fused = terminal.defined();
  TORCH_CHECK(
      fused == probability_validity.defined() && fused == output_status.defined() &&
          fused == output_tokens.defined(),
      "fused Viterbi outputs must be provided together");
  if (fused) {
    check_bool(terminal, "Viterbi terminal");
    check_bool(probability_validity, "Viterbi probability validity");
    check_int32(output_status, "Viterbi output status");
    check_int64(output_tokens, "Viterbi output tokens");
    TORCH_CHECK(
        terminal.dim() == 1 && terminal.numel() == cells &&
            probability_validity.dim() == 0 && output_status.dim() == 0 &&
            output_tokens.dim() == 1 && output_tokens.numel() == horizon &&
            terminal.device() == scores.device() &&
            probability_validity.device() == scores.device() &&
            output_status.device() == scores.device() &&
            output_tokens.device() == scores.device() && start_cell >= 0 &&
            start_cell < cells,
        "fused Viterbi terminal/output geometry is invalid");
  }
  const auto overlaps = [](const torch::Tensor& a, const torch::Tensor& b) {
    const auto ab = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto bb = reinterpret_cast<uintptr_t>(b.data_ptr());
    return a.numel() && b.numel() &&
        ab < bb + b.numel() * b.element_size() &&
        bb < ab + a.numel() * a.element_size();
  };
  const torch::Tensor outputs[] = {scores, back_tokens, back_cells, prefix_rank};
  const torch::Tensor inputs[] = {group_maxima, group_tokens, sources, targets, groups};
  for (int i = 0; i < 4; ++i) {
    TORCH_CHECK(outputs[i].device() == scores.device(), "Viterbi output device differs");
    for (int j = i + 1; j < 4; ++j)
      TORCH_CHECK(!overlaps(outputs[i], outputs[j]), "Viterbi outputs overlap");
    for (const auto& input : inputs) {
      TORCH_CHECK(input.device() == scores.device(), "Viterbi input device differs");
      TORCH_CHECK(!overlaps(outputs[i], input), "Viterbi output aliases input");
    }
    TORCH_CHECK(!target_offsets.defined() || !overlaps(outputs[i], target_offsets),
                "Viterbi output aliases offsets");
    if (fused) {
      TORCH_CHECK(!overlaps(outputs[i], terminal) &&
                      !overlaps(outputs[i], probability_validity) &&
                      !overlaps(outputs[i], output_status) &&
                      !overlaps(outputs[i], output_tokens),
                  "fused Viterbi output aliases DP input/output");
    }
  }
  if (fused) {
    const torch::Tensor fused_outputs[] = {output_status, output_tokens};
    const torch::Tensor fused_inputs[] = {
        terminal, probability_validity, group_maxima, group_tokens,
        sources, targets, groups, target_offsets,
    };
    for (int i = 0; i < 2; ++i) {
      TORCH_CHECK(!overlaps(fused_outputs[i], fused_outputs[1 - i]),
                  "fused Viterbi outputs overlap");
      for (const auto& input : fused_inputs) {
        TORCH_CHECK(!input.defined() || !overlaps(fused_outputs[i], input),
                    "fused Viterbi output aliases input");
      }
    }
  }
  if (semantic != nullptr) {
    TORCH_CHECK(fused && target_offsets.defined() && semantic->size() == 8,
                "semantic witness requires fused target-major geometry");
    const auto& s = *semantic;
    for (int i = 0; i < 8; ++i) {
      if (i < 6) check_int64(s[i], "semantic guide/layout");
      else check_int32(s[i], "semantic loss workspace/output");
      TORCH_CHECK(s[i].device() == scores.device(), "semantic device differs");
    }
    TORCH_CHECK(s[0].dim() == 1 && s[0].numel() == horizon &&
                s[1].dim() == 1 && s[1].numel() == horizon + 1 &&
                s[2].dim() == 2 && s[2].size(1) == 3 &&
                s[3].dim() == 2 && s[3].size(0) == semantic_groups && s[3].size(1) == 3 &&
                s[4].dim() == 1 && s[4].numel() == semantic_groups + 1 &&
                s[5].dim() == 2 && s[5].size(1) == 2 &&
                s[6].dim() == 2 && s[6].size(0) == 2 && s[6].size(1) == cells &&
                s[7].dim() == 0, "semantic guide/layout shape differs");
    int64_t resident = sources.numel() * 12 + target_offsets.numel() * 4;
    for (const auto& t : s) resident += t.numel() * t.element_size();
    TORCH_CHECK(resident <= kNativeLayoutMaxBytes, "semantic application layout exceeds capacity");
    const torch::Tensor common[] = {scores, back_tokens, back_cells, prefix_rank,
        group_maxima, group_tokens, sources, targets, groups, target_offsets,
        terminal, probability_validity, output_status, output_tokens};
    for (int i = 0; i < 8; ++i) {
      for (int j = i + 1; j < 8; ++j)
        TORCH_CHECK(!overlaps(s[i], s[j]), "semantic input/output overlap");
      for (const auto& t : common)
        TORCH_CHECK(!overlaps(s[i], t), "semantic workspace aliases Viterbi input/output");
    }
    if (prefix_control.defined()) {
      check_int64(prefix_control, "semantic prefix control");
      TORCH_CHECK(prefix_control.device() == scores.device() && prefix_control.dim() == 1 &&
                  prefix_control.numel() == 4, "semantic prefix control geometry");
      for (const auto& t : common)
        TORCH_CHECK(!overlaps(prefix_control, t), "prefix control aliases Viterbi storage");
      for (const auto& t : s)
        TORCH_CHECK(!overlaps(prefix_control, t), "prefix control aliases semantic storage");
    }
    if (scalar) {
      const auto& v = *scalar;
      for (const auto& t : v) {
        check_int64(t, "scalar span evidence");
        TORCH_CHECK(t.device() == scores.device(), "scalar span device");
        for (const auto& other : common) TORCH_CHECK(!overlaps(t, other), "scalar evidence aliases DP");
        for (const auto& other : s) TORCH_CHECK(!overlaps(t, other), "scalar evidence aliases semantic");
        TORCH_CHECK(!overlaps(t, prefix_control), "scalar evidence aliases prefix control");
      }
      TORCH_CHECK(v[0].dim() == 2 && v[0].size(1) == 3 && v[0].size(0) <= horizon &&
          v[1].sizes() == at::IntArrayRef({2}) && !overlaps(v[0], v[1]), "scalar span geometry");
      uint64_t total = 0;
      for (const auto& t : common) if (t.defined()) total += t.nbytes();
      for (const auto& t : s) total += t.nbytes();
      for (const auto& t : v) total += t.nbytes();
      total += prefix_control.nbytes();
      TORCH_CHECK(shared_resident_bytes >= 0 && shared_resident_bytes <= kNativeLayoutMaxBytes &&
          total + shared_resident_bytes <= kNativeLayoutMaxBytes, "scalar shared product exceeds capacity");
    }
  }
  const int64_t* weighted = checked_round_control(round_control, {scores, back_tokens, back_cells, prefix_rank,
      group_maxima, group_tokens, sources, targets, groups, target_offsets, terminal,
      probability_validity, output_status, output_tokens, prefix_control});
  if (round_control.has_value() && semantic) for (const auto& t : *semantic)
    checked_round_control(round_control, {t});
  if (round_control.has_value() && scalar) for (const auto& t : *scalar)
    checked_round_control(round_control, {t});
  const c10::cuda::CUDAGuard guard(scores.device());
  int sort_count = 1;
  while (sort_count < cells) sort_count <<= 1;
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(scores.get_device()).stream();
  if (semantic != nullptr) {
    const auto& s = *semantic;
    fa_decode::solver::chain::BranchCutObjective objective{
        s[0].data_ptr<int64_t>(), s[1].data_ptr<int64_t>(), s[2].data_ptr<int64_t>(),
        s[3].data_ptr<int64_t>(), s[4].data_ptr<int64_t>(), s[5].data_ptr<int64_t>(),
        s[2].size(0), s[5].size(0), s[6].data_ptr<int32_t>(), s[7].data_ptr<int32_t>(),
        prefix_control.defined() ? prefix_control.data_ptr<int64_t>() + 3 : nullptr};
    if (scalar) {
      fa_decode::solver::chain::ScalarCutObjective value_objective{
          objective, (*scalar)[0].data_ptr<int64_t>(), (*scalar)[1].data_ptr<int64_t>(),
          (*scalar)[0].size(0), cells / 3, group_count / 13, s[2].size(0), terminal.data_ptr<bool>(), compact_scalar_banks};
      launch_persistent_log_viterbi<true, fa_decode::solver::chain::ScalarCutObjective>(stream,
          scores.data_ptr<double>(), back_tokens.data_ptr<int64_t>(), back_cells.data_ptr<int64_t>(),
          prefix_rank.data_ptr<int64_t>(), group_maxima.data_ptr<double>(), group_tokens.data_ptr<int64_t>(),
          sources.data_ptr<int32_t>(), targets.data_ptr<int32_t>(), groups.data_ptr<int32_t>(),
          target_offsets.data_ptr<int32_t>(), terminal.data_ptr<bool>(), probability_validity.data_ptr<bool>(),
          output_status.data_ptr<int32_t>(), output_tokens.data_ptr<int64_t>(), start_cell, horizon, cells, group_count,
          sources.numel(), vocabulary_size, sort_count, product_validity, value_objective, prefix_control.data_ptr<int64_t>(), weighted);
    } else launch_persistent_log_viterbi<true, fa_decode::solver::chain::BranchCutObjective>(stream,
        scores.data_ptr<double>(), back_tokens.data_ptr<int64_t>(),
        back_cells.data_ptr<int64_t>(), prefix_rank.data_ptr<int64_t>(),
        group_maxima.data_ptr<double>(), group_tokens.data_ptr<int64_t>(),
        sources.data_ptr<int32_t>(), targets.data_ptr<int32_t>(), groups.data_ptr<int32_t>(),
        target_offsets.data_ptr<int32_t>(), terminal.data_ptr<bool>(),
        probability_validity.data_ptr<bool>(), output_status.data_ptr<int32_t>(),
        output_tokens.data_ptr<int64_t>(), start_cell, horizon, cells, group_count,
        sources.numel(), vocabulary_size, sort_count, nullptr, objective,
        prefix_control.defined() ? prefix_control.data_ptr<int64_t>() : nullptr);
  } else if (target_offsets.defined()) {
    launch_persistent_log_viterbi<true>(stream,
        scores.data_ptr<double>(), back_tokens.data_ptr<int64_t>(),
        back_cells.data_ptr<int64_t>(), prefix_rank.data_ptr<int64_t>(),
        group_maxima.data_ptr<double>(), group_tokens.data_ptr<int64_t>(),
        sources.data_ptr<int32_t>(), targets.data_ptr<int32_t>(), groups.data_ptr<int32_t>(),
        target_offsets.data_ptr<int32_t>(),
        fused ? terminal.data_ptr<bool>() : nullptr,
        fused ? probability_validity.data_ptr<bool>() : nullptr,
        fused ? output_status.data_ptr<int32_t>() : nullptr,
        fused ? output_tokens.data_ptr<int64_t>() : nullptr, start_cell,
        horizon, cells, group_count,
        sources.numel(), vocabulary_size, sort_count);
  } else {
  launch_persistent_log_viterbi<false>(stream,
      scores.data_ptr<double>(), back_tokens.data_ptr<int64_t>(),
      back_cells.data_ptr<int64_t>(), prefix_rank.data_ptr<int64_t>(),
      group_maxima.data_ptr<double>(), group_tokens.data_ptr<int64_t>(),
      sources.data_ptr<int32_t>(), targets.data_ptr<int32_t>(), groups.data_ptr<int32_t>(),
      nullptr, fused ? terminal.data_ptr<bool>() : nullptr,
      fused ? probability_validity.data_ptr<bool>() : nullptr,
      fused ? output_status.data_ptr<int32_t>() : nullptr,
      fused ? output_tokens.data_ptr<int64_t>() : nullptr, start_cell,
      horizon, cells, group_count, sources.numel(), vocabulary_size, sort_count);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}



void run_persistent_log_viterbi_fused_csr(
    torch::Tensor scores, torch::Tensor back_tokens, torch::Tensor back_cells,
    torch::Tensor prefix_rank, torch::Tensor group_maxima, torch::Tensor group_tokens,
    torch::Tensor sources, torch::Tensor targets, torch::Tensor groups,
    int64_t vocabulary, torch::Tensor target_offsets, torch::Tensor terminal,
    torch::Tensor probability_validity, torch::Tensor output_status,
    torch::Tensor output_tokens, int64_t start_cell) {
  run_persistent_log_viterbi_impl(
      scores, back_tokens, back_cells, prefix_rank, group_maxima, group_tokens,
      sources, targets, groups, vocabulary, target_offsets, terminal,
      probability_validity, output_status, output_tokens, start_cell);
}

void run_persistent_semantic_viterbi_fused_csr(
    torch::Tensor scores, torch::Tensor back_tokens, torch::Tensor back_cells,
    torch::Tensor prefix_rank, torch::Tensor group_maxima, torch::Tensor group_tokens,
    torch::Tensor sources, torch::Tensor targets, torch::Tensor groups,
    int64_t vocabulary, torch::Tensor target_offsets, torch::Tensor terminal,
    torch::Tensor probability_validity, torch::Tensor output_status,
    torch::Tensor output_tokens, int64_t start_cell,
    torch::Tensor row_sources, torch::Tensor row_offsets, torch::Tensor guides,
    torch::Tensor edges, torch::Tensor event_offsets, torch::Tensor events,
    torch::Tensor loss_rows, torch::Tensor minimum_loss) {
  const std::vector<torch::Tensor> semantic{row_sources, row_offsets, guides, edges,
      event_offsets, events, loss_rows, minimum_loss};
  run_persistent_log_viterbi_impl(scores, back_tokens, back_cells, prefix_rank,
      group_maxima, group_tokens, sources, targets, groups, vocabulary, target_offsets,
      terminal, probability_validity, output_status, output_tokens, start_cell, &semantic);
}

void run_device_prefix_semantic_viterbi(
    torch::Tensor scores, torch::Tensor back_tokens, torch::Tensor back_cells,
    torch::Tensor prefix_rank, torch::Tensor group_maxima, torch::Tensor group_tokens,
    torch::Tensor sources, torch::Tensor targets, torch::Tensor groups,
    int64_t vocabulary, torch::Tensor target_offsets, torch::Tensor terminal,
    torch::Tensor probability_validity, torch::Tensor output_status,
    torch::Tensor output_tokens, int64_t start_cell,
    torch::Tensor row_sources, torch::Tensor row_offsets, torch::Tensor guides,
    torch::Tensor edges, torch::Tensor event_offsets, torch::Tensor events,
    torch::Tensor loss_rows, torch::Tensor minimum_loss, torch::Tensor prefix_control) {
  const std::vector<torch::Tensor> semantic{row_sources, row_offsets, guides, edges,
      event_offsets, events, loss_rows, minimum_loss};
  run_persistent_log_viterbi_impl(scores, back_tokens, back_cells, prefix_rank,
      group_maxima, group_tokens, sources, targets, groups, vocabulary, target_offsets,
      terminal, probability_validity, output_status, output_tokens, start_cell, &semantic, prefix_control);
}



// BLOCK-only value-state product. Input is the existing validated target CSR,
// output borrows caller-owned capacity. No host cell/app scan or Tensor graph.
__global__ void scalar_product_layout_kernel(const int32_t* sources, const int32_t* targets,
    const int32_t* groups, const int32_t* offsets, const bool* terminal,
    int32_t* out_sources, int32_t* out_targets, int32_t* out_groups, int32_t* out_offsets,
    bool* out_terminal, int32_t* valid, int64_t cells, int64_t apps, int64_t group_count) {
  if (!threadIdx.x) valid[0] = offsets[0] == 0 && offsets[cells] == apps;
  __syncthreads();
  for (int64_t c = threadIdx.x; c < cells; c += blockDim.x) {
    const int64_t lo = offsets[c], hi = offsets[c + 1];
    if (lo < 0 || hi < lo || hi > apps) { atomicExch(valid, 0); continue; }
    for (int64_t a = lo; a < hi; ++a)
      if (targets[a] != c || sources[a] < 0 || sources[a] >= cells || groups[a] < 0 || groups[a] >= group_count)
        atomicExch(valid, 0);
  }
  __syncthreads();
  if (!valid[0]) return;
  const int from[13] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2};
  const int to[13] = {0, 1, 2, 0, 0, 1, 2, 0, 0, 0, 2, 0, 0};
  const int before[3] = {0, 8, 10}, multiplicity[3] = {8, 2, 3};
  for (int64_t c = threadIdx.x; c < cells; c += blockDim.x) {
    for (int state = 0; state < 3; ++state) {
      const int64_t target = state * cells + c;
      int64_t out = before[state] * apps + multiplicity[state] * offsets[c];
      out_offsets[target] = out;
      out_terminal[target] = !state && terminal[c];
      for (int64_t a = offsets[c]; a < offsets[c + 1]; ++a) for (int kind = 0; kind < 13; ++kind) {
        if (to[kind] != state) continue;
        out_sources[out] = from[kind] * cells + sources[a]; out_targets[out] = target;
        out_groups[out++] = kind * group_count + groups[a];
      }
    }
  }
  if (!threadIdx.x) out_offsets[3 * cells] = 13 * apps;
}


int64_t run_cooperative_alpha_viterbi(
    torch::Tensor alpha,
    torch::Tensor viterbi,
    torch::Tensor group_sums,
    torch::Tensor group_maxima,
    torch::Tensor application_sources,
    torch::Tensor application_targets,
    torch::Tensor application_groups,
    torch::Tensor probabilities,
    int64_t structural_token,
    torch::Tensor structural_allowed) {
  check_double(alpha, "alpha");
  check_double(viterbi, "viterbi");
  check_double(group_sums, "group_sums");
  check_double(group_maxima, "group_maxima");
  check_int32(application_sources, "application_sources");
  check_int32(application_targets, "application_targets");
  check_int32(application_groups, "application_groups");
  check_double(probabilities, "probabilities");
  TORCH_CHECK(alpha.dim() == 2, "alpha must have shape [H + 1, cells]");
  TORCH_CHECK(
      viterbi.sizes() == alpha.sizes(),
      "viterbi shape must match alpha");
  TORCH_CHECK(group_sums.dim() == 2, "group_sums must have shape [H, edges]");
  TORCH_CHECK(
      group_maxima.sizes() == group_sums.sizes(),
      "group_maxima shape must match group_sums");
  TORCH_CHECK(
      probabilities.dim() == 2,
      "probabilities must have shape [H, vocabulary]");
  TORCH_CHECK(
      application_sources.dim() == 1 && application_targets.dim() == 1 &&
          application_groups.dim() == 1,
      "cooperative applications must be vectors");
  TORCH_CHECK(
      application_sources.numel() == application_targets.numel() &&
          application_sources.numel() == application_groups.numel(),
      "cooperative application vectors differ in length");
  int64_t horizon = group_sums.size(0);
  int64_t cell_count = alpha.size(1);
  int64_t edge_count = group_sums.size(1);
  TORCH_CHECK(alpha.size(0) == horizon + 1, "alpha horizon differs from group sums");
  TORCH_CHECK(
      probabilities.size(0) == horizon,
      "probability horizon differs from group sums");
  TORCH_CHECK(horizon > 0, "cooperative alpha requires a positive horizon");
  TORCH_CHECK(cell_count > 0 && edge_count > 0, "alpha geometry must be positive");
  TORCH_CHECK(
      alpha.get_device() == viterbi.get_device() &&
          alpha.get_device() == group_sums.get_device() &&
          alpha.get_device() == group_maxima.get_device() &&
          alpha.get_device() == application_sources.get_device() &&
          alpha.get_device() == application_targets.get_device() &&
          alpha.get_device() == application_groups.get_device() &&
          alpha.get_device() == probabilities.get_device(),
      "all cooperative alpha/Viterbi tensors must share one CUDA device");
  if (structural_token >= 0) {
    check_cuda_contiguous(structural_allowed, "structural_allowed");
    TORCH_CHECK(
        structural_allowed.scalar_type() == torch::kBool,
        "structural_allowed must be bool");
    TORCH_CHECK(
        structural_allowed.dim() == 1 && structural_allowed.numel() == horizon,
        "structural_allowed must have shape [H]");
    TORCH_CHECK(
        structural_token < probabilities.size(1),
        "structural token is outside the vocabulary");
    TORCH_CHECK(
        alpha.get_device() == structural_allowed.get_device(),
        "structural guard must share the alpha CUDA device");
  } else {
    TORCH_CHECK(
        structural_allowed.numel() == 0,
        "absent structural action requires an empty guard");
  }

  const c10::cuda::CUDAGuard device_guard(alpha.device());
  const int device = alpha.get_device();
  const auto& launch = cooperative_launch_properties(device);
  TORCH_CHECK(launch.supported, "CUDA cooperative launch is unsupported");
  const int active_blocks_per_sm = launch.alpha_viterbi_blocks_per_sm;
  TORCH_CHECK(
      active_blocks_per_sm > 0,
      "cooperative alpha/Viterbi has zero occupancy");
  int64_t application_count = application_sources.numel();
  const int64_t requested_blocks = std::max<int64_t>(
      1, (std::max<int64_t>(application_count, cell_count) + kThreads - 1) /
             kThreads);
  const int blocks = static_cast<int>(std::min<int64_t>(
      requested_blocks,
      static_cast<int64_t>(launch.multiprocessors) * active_blocks_per_sm));

  double* alpha_pointer = alpha.data_ptr<double>();
  double* viterbi_pointer = viterbi.data_ptr<double>();
  const double* group_sum_pointer = group_sums.data_ptr<double>();
  const double* group_maximum_pointer = group_maxima.data_ptr<double>();
  const int32_t* source_pointer = application_sources.data_ptr<int32_t>();
  const int32_t* target_pointer = application_targets.data_ptr<int32_t>();
  const int32_t* application_group_pointer = application_groups.data_ptr<int32_t>();
  const double* probability_pointer = probabilities.data_ptr<double>();
  int64_t vocabulary_size = probabilities.size(1);
  const bool* allowed_pointer =
      structural_token >= 0 ? structural_allowed.data_ptr<bool>() : nullptr;
  void* arguments[] = {
      &alpha_pointer,
      &viterbi_pointer,
      &group_sum_pointer,
      &group_maximum_pointer,
      &source_pointer,
      &target_pointer,
      &application_group_pointer,
      &horizon,
      &application_count,
      &cell_count,
      &edge_count,
      &probability_pointer,
      &vocabulary_size,
      &structural_token,
      &allowed_pointer,
  };
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(cooperative_alpha_viterbi_kernel),
      dim3(blocks),
      dim3(kThreads),
      arguments,
      0,
      stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return blocks;
}

int64_t run_cooperative_beta_guarded(
    torch::Tensor beta,
    torch::Tensor group_sums,
    torch::Tensor application_sources,
    torch::Tensor application_targets,
    torch::Tensor application_groups,
    torch::Tensor source_alpha,
    torch::Tensor group_factors,
    torch::Tensor probabilities,
    int64_t structural_token,
    torch::Tensor structural_allowed,
    bool collect_marginals,
    const int64_t* round_control) {
  check_double(beta, "beta");
  check_double(group_sums, "group_sums");
  check_int32(application_sources, "application_sources");
  check_int32(application_targets, "application_targets");
  check_int32(application_groups, "application_groups");
  check_double(probabilities, "probabilities");
  TORCH_CHECK(beta.dim() == 2, "beta must have shape [H + 1, cells]");
  TORCH_CHECK(group_sums.dim() == 2, "group_sums must have shape [H, edges]");
  TORCH_CHECK(
      probabilities.dim() == 2,
      "probabilities must have shape [H, vocabulary]");
  TORCH_CHECK(
      application_sources.dim() == 1 && application_targets.dim() == 1 &&
          application_groups.dim() == 1,
      "cooperative applications must be vectors");
  TORCH_CHECK(
      application_sources.numel() == application_targets.numel() &&
          application_sources.numel() == application_groups.numel(),
      "cooperative application vectors differ in length");
  int64_t horizon = group_sums.size(0);
  int64_t cell_count = beta.size(1);
  int64_t edge_count = group_sums.size(1);
  TORCH_CHECK(beta.size(0) == horizon + 1, "beta horizon differs from group sums");
  TORCH_CHECK(
      probabilities.size(0) == horizon,
      "probability horizon differs from group sums");
  TORCH_CHECK(horizon > 0, "cooperative beta requires a positive horizon");
  TORCH_CHECK(cell_count > 0 && edge_count > 0, "beta geometry must be positive");
  TORCH_CHECK(
      beta.get_device() == group_sums.get_device() &&
          beta.get_device() == application_sources.get_device() &&
          beta.get_device() == application_targets.get_device() &&
          beta.get_device() == application_groups.get_device() &&
          beta.get_device() == probabilities.get_device(),
      "all cooperative beta tensors must share one CUDA device");
  if (collect_marginals) {
    check_double(source_alpha, "source_alpha");
    check_double(group_factors, "group_factors");
    TORCH_CHECK(source_alpha.sizes() == beta.sizes(), "source alpha shape differs");
    TORCH_CHECK(
        group_factors.sizes() == group_sums.sizes(),
        "group factor shape differs");
    TORCH_CHECK(
        beta.get_device() == source_alpha.get_device() &&
            beta.get_device() == group_factors.get_device(),
        "marginal tensors must share the beta CUDA device");
  } else {
    TORCH_CHECK(
        source_alpha.numel() == 0 && group_factors.numel() == 0,
        "disabled marginal tensors must be empty");
  }
  if (structural_token >= 0) {
    check_cuda_contiguous(structural_allowed, "structural_allowed");
    TORCH_CHECK(
        structural_allowed.scalar_type() == torch::kBool,
        "structural_allowed must be bool");
    TORCH_CHECK(
        structural_allowed.dim() == 1 && structural_allowed.numel() == horizon,
        "structural_allowed must have shape [H]");
    TORCH_CHECK(
        structural_token < probabilities.size(1),
        "structural token is outside the vocabulary");
    TORCH_CHECK(
        beta.get_device() == structural_allowed.get_device(),
        "structural guard must share the beta CUDA device");
  } else {
    TORCH_CHECK(
        structural_allowed.numel() == 0,
        "absent structural action requires an empty guard");
  }

  const c10::cuda::CUDAGuard device_guard(beta.device());
  const int device = beta.get_device();
  const auto& launch = cooperative_launch_properties(device);
  TORCH_CHECK(launch.supported, "CUDA cooperative launch is unsupported");
  const int active_blocks_per_sm = launch.beta_blocks_per_sm;
  TORCH_CHECK(active_blocks_per_sm > 0, "cooperative beta has zero occupancy");
  int64_t application_count = application_sources.numel();
  const int64_t requested_blocks = std::max<int64_t>(
      1, (std::max<int64_t>(application_count, cell_count) + kThreads - 1) /
             kThreads);
  const int blocks = static_cast<int>(std::min<int64_t>(
      requested_blocks,
      static_cast<int64_t>(launch.multiprocessors) * active_blocks_per_sm));

  double* beta_pointer = beta.data_ptr<double>();
  const double* group_pointer = group_sums.data_ptr<double>();
  const int32_t* source_pointer = application_sources.data_ptr<int32_t>();
  const int32_t* target_pointer = application_targets.data_ptr<int32_t>();
  const int32_t* application_group_pointer = application_groups.data_ptr<int32_t>();
  const double* alpha_pointer =
      collect_marginals ? source_alpha.data_ptr<double>() : nullptr;
  double* factor_pointer =
      collect_marginals ? group_factors.data_ptr<double>() : nullptr;
  const double* probability_pointer = probabilities.data_ptr<double>();
  int64_t vocabulary_size = probabilities.size(1);
  const bool* allowed_pointer =
      structural_token >= 0 ? structural_allowed.data_ptr<bool>() : nullptr;
  void* arguments[] = {
      &beta_pointer,
      &group_pointer,
      &source_pointer,
      &target_pointer,
      &application_group_pointer,
      &horizon,
      &application_count,
      &cell_count,
      &edge_count,
      &alpha_pointer,
      &factor_pointer,
      &collect_marginals,
      &probability_pointer,
      &vocabulary_size,
      &structural_token,
      &allowed_pointer,
      &round_control,
  };
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(cooperative_beta_kernel),
      dim3(blocks),
      dim3(kThreads),
      arguments,
      0,
      stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return blocks;
}

int64_t run_cooperative_beta(
    torch::Tensor beta, torch::Tensor group_sums,
    torch::Tensor sources, torch::Tensor targets, torch::Tensor groups,
    torch::Tensor alpha, torch::Tensor factors, torch::Tensor probabilities,
    int64_t structural_token, torch::Tensor allowed, bool collect_marginals) {
  return run_cooperative_beta_guarded(beta, group_sums, sources, targets, groups,
      alpha, factors, probabilities, structural_token, allowed, collect_marginals, nullptr);
}

int64_t run_cooperative_boolean_impl(
    torch::Tensor target_viability,
    torch::Tensor source_viability,
    torch::Tensor terminal,
    torch::Tensor group_support,
    torch::Tensor application_sources,
    torch::Tensor application_targets,
    torch::Tensor application_groups,
    int32_t* final_output,
    int64_t output_cell) {
  check_int32(target_viability, "target_viability");
  check_int32(source_viability, "source_viability");
  check_bool(terminal, "terminal");
  check_bool(group_support, "group_support");
  check_int32(application_sources, "application_sources");
  check_int32(application_targets, "application_targets");
  check_int32(application_groups, "application_groups");
  TORCH_CHECK(
      target_viability.dim() == 1 && source_viability.dim() == 1,
      "Boolean viability workspaces must be vectors");
  TORCH_CHECK(
      target_viability.sizes() == source_viability.sizes() &&
          target_viability.sizes() == terminal.sizes(),
      "Boolean viability workspaces and terminal differ in shape");
  TORCH_CHECK(
      target_viability.data_ptr<int32_t>() !=
          source_viability.data_ptr<int32_t>(),
      "Boolean viability workspaces must not alias");
  TORCH_CHECK(
      group_support.dim() == 2,
      "Boolean group support must have shape [H, groups]");
  TORCH_CHECK(
      application_sources.dim() == 1 && application_targets.dim() == 1 &&
          application_groups.dim() == 1,
      "cooperative Boolean applications must be vectors");
  TORCH_CHECK(
      application_sources.numel() == application_targets.numel() &&
          application_sources.numel() == application_groups.numel(),
      "cooperative Boolean application vectors differ in length");
  int64_t horizon = group_support.size(0);
  int64_t group_count = group_support.size(1);
  int64_t cell_count = target_viability.numel();
  TORCH_CHECK(horizon > 0, "cooperative Boolean requires a positive horizon");
  TORCH_CHECK(
      cell_count > 0 && group_count > 0,
      "cooperative Boolean geometry must be positive");
  TORCH_CHECK(
      target_viability.get_device() == source_viability.get_device() &&
          target_viability.get_device() == terminal.get_device() &&
          target_viability.get_device() == group_support.get_device() &&
          target_viability.get_device() == application_sources.get_device() &&
          target_viability.get_device() == application_targets.get_device() &&
          target_viability.get_device() == application_groups.get_device(),
      "all cooperative Boolean tensors must share one CUDA device");

  const c10::cuda::CUDAGuard device_guard(target_viability.device());
  const int device = target_viability.get_device();
  TORCH_CHECK(
      cooperative_launch_properties(device).supported,
      "CUDA cooperative launch is unsupported");
  int64_t application_count = application_sources.numel();
  int32_t* target_pointer = target_viability.data_ptr<int32_t>();
  int32_t* source_pointer = source_viability.data_ptr<int32_t>();
  const bool* terminal_pointer = terminal.data_ptr<bool>();
  const bool* support_pointer = group_support.data_ptr<bool>();
  const int32_t* application_source_pointer =
      application_sources.data_ptr<int32_t>();
  const int32_t* application_target_pointer =
      application_targets.data_ptr<int32_t>();
  const int32_t* application_group_pointer =
      application_groups.data_ptr<int32_t>();
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  return launch_cooperative_boolean_raw(
      target_pointer, source_pointer, terminal_pointer, support_pointer,
      application_source_pointer, application_target_pointer,
      application_group_pointer, horizon, application_count, cell_count,
      group_count, device, stream, -1, 1, true, final_output, output_cell);
}

int64_t run_cooperative_boolean(
    torch::Tensor target_viability,
    torch::Tensor source_viability,
    torch::Tensor terminal,
    torch::Tensor group_support,
    torch::Tensor application_sources,
    torch::Tensor application_targets,
    torch::Tensor application_groups) {
  return run_cooperative_boolean_impl(
      target_viability, source_viability, terminal, group_support,
      application_sources, application_targets, application_groups, nullptr, 0);
}

int64_t run_cooperative_boolean_device(
    torch::Tensor target_viability,
    torch::Tensor source_viability,
    torch::Tensor terminal,
    torch::Tensor group_support,
    torch::Tensor application_sources,
    torch::Tensor application_targets,
    torch::Tensor application_groups,
    torch::Tensor device_viability,
    int64_t start_cell) {
  check_int32(device_viability, "device_viability");
  TORCH_CHECK(
      device_viability.numel() == 1,
      "device_viability must contain one int32 value");
  TORCH_CHECK(
      start_cell >= 0 && start_cell < target_viability.numel(),
      "Boolean start cell is outside the viability workspace");
  TORCH_CHECK(
      device_viability.get_device() == target_viability.get_device(),
      "device_viability must share the Boolean workspace device");
  return run_cooperative_boolean_impl(
      target_viability,
      source_viability,
      terminal,
      group_support,
      application_sources,
      application_targets,
      application_groups,
      device_viability.data_ptr<int32_t>(),
      start_cell);
}

void run_bound_packed_boolean_device(
    torch::Tensor token_ids, torch::Tensor token_class_ids, torch::Tensor packed_rows,
    torch::Tensor target, torch::Tensor source, torch::Tensor terminal,
    torch::Tensor support, torch::Tensor app_sources, torch::Tensor app_targets,
    torch::Tensor app_groups, int64_t start_cell,
    torch::Tensor fixed_tokens, torch::Tensor wildcards, torch::Tensor viability) {
  check_int64(fixed_tokens, "fixed_tokens");
  check_bool(wildcards, "wildcards");
  check_bool(support, "support");
  check_cuda_contiguous(token_ids, "token_ids");
  check_cuda_contiguous(token_class_ids, "token_class_ids");
  check_cuda_contiguous(packed_rows, "packed_rows");
  TORCH_CHECK(token_ids.scalar_type() == torch::kUInt32 &&
              token_class_ids.scalar_type() == torch::kUInt32 &&
              packed_rows.scalar_type() == torch::kUInt8,
              "bound classifier dtypes differ");
  TORCH_CHECK(token_ids.dim() == 1 && token_class_ids.sizes() == token_ids.sizes() &&
              packed_rows.dim() == 2 && support.dim() == 2 &&
              fixed_tokens.dim() == 1 && wildcards.sizes() == fixed_tokens.sizes() &&
              support.size(0) == fixed_tokens.numel() && support.size(1) > 0 &&
              packed_rows.size(1) == (support.size(1) + 7) / 8,
              "bound classifier geometry differs");
  for (const auto& value : {token_ids, token_class_ids, packed_rows, wildcards, support})
    TORCH_CHECK(value.device() == fixed_tokens.device(), "bound classifier device differs");
  const c10::cuda::CUDAGuard guard(fixed_tokens.device());
  const auto stream = at::cuda::getCurrentCUDAStream(fixed_tokens.get_device()).stream();
  planner_group_support_kernel<<<fixed_tokens.numel(), 128, 0, stream>>>(
      support.data_ptr<bool>(), packed_rows.data_ptr<uint8_t>(), token_ids.data_ptr<uint32_t>(),
      token_class_ids.data_ptr<uint32_t>(), token_ids.numel(), packed_rows.size(0),
      packed_rows.size(1), fixed_tokens.data_ptr<int64_t>(), wildcards.data_ptr<bool>(),
      fixed_tokens.numel(), support.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  run_cooperative_boolean_device(target, source, terminal, support, app_sources,
                                app_targets, app_groups, viability, start_cell);
}

pybind11::tuple run_planner_cooperative_boolean_impl(
    pybind11::capsule bridge_capsule,
    torch::Tensor fixed_tokens,
    torch::Tensor wildcard_positions,
    torch::Tensor* device_viability,
    const std::vector<int64_t>& reserved_token_ids = {},
    int64_t vocab_size = -1) {
  TORCH_CHECK(vocab_size == -1 || vocab_size > 0, "planner Boolean vocabulary is invalid");
  TORCH_CHECK(reserved_token_ids.size() <= 3,
              "planner Boolean accepts at most three reserved token IDs");
  int64_t reserved[3] = {-1, -1, -1};
  for (size_t i = 0; i < reserved_token_ids.size(); ++i) {
    TORCH_CHECK(reserved_token_ids[i] >= 0 &&
                    reserved_token_ids[i] <= std::numeric_limits<uint32_t>::max(),
                "planner Boolean reserved token ID is invalid");
    reserved[i] = reserved_token_ids[i];
  }
  auto* bridge = static_cast<FaDecodePlannerDmaBridgeV1*>(
      PyCapsule_GetPointer(bridge_capsule.ptr(),
                           FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE));
  TORCH_CHECK(bridge != nullptr, "planner Boolean bridge capsule is invalid");
  TORCH_CHECK(
      bridge->abi_version == FA_DECODE_PLANNER_DMA_BRIDGE_ABI &&
          bridge->context != nullptr && bridge->wait_on_stream != nullptr &&
          bridge->record_consumption != nullptr &&
          bridge->abort_consumption != nullptr,
      "planner Boolean bridge ABI is invalid");
  check_cuda_contiguous(fixed_tokens, "fixed_tokens");
  check_bool(wildcard_positions, "wildcard_positions");
  TORCH_CHECK(
      fixed_tokens.scalar_type() == torch::kInt64,
      "fixed_tokens must be int64");
  TORCH_CHECK(
      fixed_tokens.dim() == 1 && wildcard_positions.dim() == 1 &&
          fixed_tokens.numel() == wildcard_positions.numel(),
      "planner Boolean inputs must share shape [H]");
  TORCH_CHECK(
      fixed_tokens.get_device() == wildcard_positions.get_device(),
      "planner Boolean inputs must share one CUDA device");
  if (device_viability != nullptr) {
    check_int32(*device_viability, "device_viability");
    TORCH_CHECK(
        device_viability->numel() == 1,
        "device_viability must contain one int32 value");
    TORCH_CHECK(
        device_viability->get_device() == fixed_tokens.get_device(),
        "device_viability must share the planner input device");
  }
  const c10::cuda::CUDAGuard device_guard(fixed_tokens.device());
  const int device = fixed_tokens.get_device();
  TORCH_CHECK(
      cooperative_launch_properties(device).supported,
      "CUDA cooperative launch is unsupported");
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(device).stream();
  FaDecodePlannerDeviceViewV1 view{};
  const int wait_status = WaitPlannerView(bridge, reinterpret_cast<uintptr_t>(stream), &view);
  if (wait_status != 5) {
    // Return the lightweight native status without materializing a planner
    // result or publishing a partial descriptor. The request owner alone
    // decides whether the status is an allowed strict fallback (STAGED,
    // OVERSIZE, BUSY) or a fail-closed service error.
    return pybind11::make_tuple(wait_status, false, 0, 0, 0);
  }
  PlannerConsumptionGuard consumption(bridge, stream);
  TORCH_CHECK(
      view.device_address != 0 && view.pinned_viability_address != 0 &&
          view.input_bytes != 0 && view.input_bytes <= view.logical_bytes &&
          view.horizon > 0 &&
          view.horizon <
              static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) &&
          view.horizon == static_cast<uint32_t>(fixed_tokens.numel()) &&
          view.cell_count > 0 &&
          (view.group_count > 0 || view.application_count == 0) &&
          view.start_cell < view.cell_count && view.token_id_count > 0 &&
          view.packed_class_count > 0 &&
          view.packed_row_byte_count % view.packed_class_count == 0 &&
          static_cast<uint64_t>(view.group_support_count) ==
              static_cast<uint64_t>(view.horizon) * view.group_count,
      "planner Boolean device descriptor is invalid");
  auto within_logical = [&](uint64_t offset, uint64_t bytes) {
    return offset <= view.logical_bytes && bytes <= view.logical_bytes - offset;
  };
  auto within_input = [&](uint64_t offset, uint64_t bytes) {
    return offset <= view.input_bytes && bytes <= view.input_bytes - offset;
  };
  const uint64_t row_bytes =
      view.packed_row_byte_count / view.packed_class_count;
  TORCH_CHECK(
      row_bytes == (uint64_t(view.predicate_count ? view.predicate_count : view.group_count) + 7U) / 8U &&
          (!view.predicate_count || within_input(view.group_predicate_ids_offset, uint64_t(view.group_count) * 4)) &&
          within_input(view.packed_rows_offset, view.packed_row_byte_count) &&
          within_input(
              view.token_ids_offset,
              static_cast<uint64_t>(view.token_id_count) * sizeof(uint32_t)) &&
          within_input(
              view.token_class_ids_offset,
              static_cast<uint64_t>(view.token_id_count) * sizeof(uint32_t)) &&
          PlannerApplicationsWithin(view) &&
          within_input(view.terminal_offset, view.cell_count * sizeof(bool)) &&
          within_logical(
              view.viability_target_offset,
              static_cast<uint64_t>(view.cell_count) * sizeof(int32_t)) &&
          within_logical(
              view.viability_source_offset,
              static_cast<uint64_t>(view.cell_count) * sizeof(int32_t)) &&
          within_logical(view.group_support_offset,
                         view.group_support_count * sizeof(bool)),
      "planner Boolean device spans exceed the transfer slab");
  auto* base = reinterpret_cast<uint8_t*>(view.device_address);
  auto* group_support =
      reinterpret_cast<bool*>(base + view.group_support_offset);
  // CUDA grid.x supports at least INT32_MAX blocks. The descriptor validation
  // above rejects larger horizons before narrowing to the launch dimension.
  const int support_blocks = static_cast<int>(view.horizon);
  // One position owns one block. Do not schedule eight mostly-idle warps for
  // the common small-group case; retain 256 threads and its grid-stride group
  // loop for wide classifiers.
  if (view.group_support_count != 0) {
    int support_threads = 32;
    while (support_threads < static_cast<int64_t>(view.group_count) &&
           support_threads < kThreads)
      support_threads *= 2;
    planner_group_support_kernel<<<support_blocks, support_threads, 0, stream>>>(
        group_support,
        base + view.packed_rows_offset,
        reinterpret_cast<const uint32_t*>(base + view.token_ids_offset),
        reinterpret_cast<const uint32_t*>(base + view.token_class_ids_offset),
        view.token_id_count,
        view.packed_class_count,
        row_bytes,
        fixed_tokens.data_ptr<int64_t>(),
        wildcard_positions.data_ptr<bool>(),
        view.horizon,
        view.group_count, view.predicate_count
            ? reinterpret_cast<const uint32_t*>(base + view.group_predicate_ids_offset) : nullptr,
        reserved[0], reserved[1], reserved[2]);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  auto* target =
      reinterpret_cast<int32_t*>(base + view.viability_target_offset);
  auto* source =
      reinterpret_cast<int32_t*>(base + view.viability_source_offset);
  auto* epoch =
      reinterpret_cast<int32_t*>(view.pinned_viability_address);
  const int64_t maximum_initial_epoch =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - view.horizon;
  const int32_t saved_epoch = *epoch;
  const bool reset_workspaces =
      saved_epoch <= 0 ||
      static_cast<int64_t>(saved_epoch) > maximum_initial_epoch;
  const int32_t initial_epoch = reset_workspaces ? 1 : saved_epoch;
  const int blocks = launch_cooperative_boolean_raw(
      target,
      source,
      reinterpret_cast<const bool*>(base + view.terminal_offset),
      group_support,
      reinterpret_cast<const int32_t*>(base + view.application_sources_offset),
      reinterpret_cast<const int32_t*>(base + view.application_targets_offset),
      reinterpret_cast<const int32_t*>(base + view.application_groups_offset),
      view.horizon,
      view.application_count,
      view.cell_count,
      view.group_count,
      device,
      stream,
      view.start_cell,
      initial_epoch,
      reset_workspaces,
      device_viability == nullptr ? nullptr : device_viability->data_ptr<int32_t>(),
      view.start_cell,
      nullptr, vocab_size < 0 ? nullptr : fixed_tokens.data_ptr<int64_t>(), vocab_size);
  const int32_t* final = view.horizon % 2 == 0 ? target : source;
  if (device_viability == nullptr) {
    C10_CUDA_CHECK(cudaMemcpyAsync(
        epoch, final + view.start_cell, sizeof(*epoch),
        cudaMemcpyDeviceToHost, stream));
  }
  const int record_status = consumption.Finish();
  TORCH_CHECK(
      record_status == 5,
      "planner DMA bridge consumption record failed: ", record_status);
  const int64_t next_epoch =
      static_cast<int64_t>(initial_epoch) + view.horizon + 1;
  const int32_t saved_next_epoch =
      next_epoch <= maximum_initial_epoch
          ? static_cast<int32_t>(next_epoch)
          : 0;
  bool is_viable = false;
  if (device_viability == nullptr) {
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    const int32_t verdict = *epoch;
    *epoch = saved_next_epoch;
    if (verdict == -1)
      throw pybind11::value_error("native tape contains an out-of-vocabulary token");
    is_viable = verdict != 0;
  } else {
    // The direct device result never touches the slot-exclusive host scalar.
    // The epoch is a launch input copied by value, so publishing its next
    // range now is independent of the queued device work and avoids a host
    // wait on the successful path.
    *epoch = saved_next_epoch;
  }
  return pybind11::make_tuple(
      wait_status, is_viable, blocks, view.group_support_count,
      view.cell_count);
}

pybind11::tuple run_planner_cooperative_boolean(
    pybind11::capsule bridge_capsule,
    torch::Tensor fixed_tokens,
    torch::Tensor wildcard_positions,
    const std::vector<int64_t>& reserved_token_ids, int64_t vocab_size) {
  return run_planner_cooperative_boolean_impl(
      std::move(bridge_capsule), std::move(fixed_tokens),
      std::move(wildcard_positions), nullptr, reserved_token_ids, vocab_size);
}

pybind11::tuple run_planner_cooperative_boolean_device(
    pybind11::capsule bridge_capsule,
    torch::Tensor fixed_tokens,
    torch::Tensor wildcard_positions,
    torch::Tensor device_viability) {
  return run_planner_cooperative_boolean_impl(
      std::move(bridge_capsule), std::move(fixed_tokens),
      std::move(wildcard_positions), &device_viability);
}

// This capsule retains request-owned Tensor storage once, not per round. Its
// immutable topology is the currently authoritative BLOCK, never a process
// cache. Python compatibility callers must consume before releasing it.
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


// MAP consumes the same sample-owned dictionary as Boolean. Only the target
// and class indexes below are new BLOCK workspaces; no Python executor,
// vocabulary gather/top-k or second topology materialization is involved.
namespace shared_chain = fa_decode::solver::chain;
namespace {
struct PlannerSemanticContext;
struct PlannerScalarContext;
}
struct SignedMarginalWorkspace;

struct PlannerViterbiContext {
  std::shared_ptr<PlannerSemanticContext> semantic;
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
constexpr const char* kPlannerViterbiContext = "dconstrain._core.planner_viterbi.v1";

// Borrowed metadata boundary shared by numeric owners. Constructing this
// view does not allocate another executor, CSR, Tensor or semantic prefix.
struct PlannerSemanticOwnerView {
  FaDecodePlannerDmaBridgeV1* bridge;
  const FaDecodePlannerDeviceViewV1& view;
  const DeleteDictionaryView& dictionary;
  const torch::Tensor& anchor;
  const std::vector<torch::Tensor>& work;
  const std::vector<torch::Tensor>& inputs;
  int64_t vocabulary;
  uint64_t auxiliary_bytes;
  const torch::Tensor* source_offsets = nullptr;
  const torch::Tensor* source_apps = nullptr;
};

PlannerSemanticOwnerView planner_semantic_owner(PlannerViterbiContext* context) {
  return {context->bridge, context->view, context->dictionary, context->work[11],
      context->work, context->inputs, context->vocabulary,
      context->csr.columns.nbytes() + context->csr.temporary.nbytes() +
      context->application_permutation.nbytes()};
}

struct PlannerSemanticRound {
  shared_chain::BranchCutObjective objective{};
  const int64_t* control = nullptr;
  const int32_t* valid = nullptr;
  const int64_t* execution_control = nullptr;
  PlannerScalarContext* scalar = nullptr;
};
namespace {
PlannerSemanticRound planner_semantic_round_view(const PlannerSemanticContext&);
PlannerSemanticRound launch_planner_semantic_prefix(PlannerViterbiContext*, const PlannerSemanticContext&,
    const SignedMarginalWorkspace*, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    int64_t, int64_t, int64_t, int64_t, bool, cudaStream_t, const int64_t* = nullptr);
PlannerSemanticRound launch_planner_semantic_prefix(const PlannerSemanticOwnerView&, const PlannerSemanticContext&,
    const SignedMarginalWorkspace*, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    int64_t, int64_t, int64_t, int64_t, bool, cudaStream_t, const int64_t*);
void launch_planner_scalar_witness(PlannerViterbiContext*, const PlannerSemanticRound&,
    const torch::Tensor&, const torch::Tensor&, const double*, const int64_t*,
    int32_t*, int64_t*, bool, cudaStream_t, const int64_t*);
}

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

__device__ inline void map_warp_max(double& best, int64_t& token) {
  fa_decode::solver::reduction::WarpArgMax(best, token);
}

template <typename scalar_t>
__global__ void map_class_maxima_tiled_kernel(
    const scalar_t* scores, const uint32_t* tokens, const int32_t* offsets,
    const int32_t* members, double* maxima, int64_t* selected,
    const int32_t* valid, int64_t vocabulary, int64_t classes, const int64_t* round_control = nullptr,
    const int64_t* excluded = nullptr, bool probability_domain = false,
    const int64_t* scalar_selection = nullptr) {
  if (!weighted_round_enabled(round_control)) return;
  if (scalar_selection && (scalar_selection[0] != 1 || scalar_selection[1] <= 0)) return;
  __shared__ double values[kThreads];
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
    double best = -INFINITY; int64_t token = INT64_MAX;
    for (int32_t i = offsets[cls] + tid; i < offsets[cls + 1]; i += kThreads) {
      const int64_t t = tokens[members[i]];
      const double value = excluded && t == excluded[row] ? (probability_domain ? 0.0 : -INFINITY) :
          static_cast<double>(scores[row * vocabulary + t]);
      if (value > best || (value == best && t < token)) { best = value; token = t; }
    }
    fa_decode::solver::reduction::BlockArgMax<kThreads>(best, token, values, ids);
    if (!tid) { maxima[row * classes + cls] = best; selected[row * classes + cls] = token; }
    __syncthreads();
  }
  const int64_t cls = first + tid / 32;
  if (cls >= classes) return;  // Whole warp inactive.
  if (valid[0] && offsets[cls + 1] - offsets[cls] > kThreads) return;
  double best = -INFINITY; int64_t token = INT64_MAX;
  if (valid[0]) for (int32_t i = offsets[cls] + lane; i < offsets[cls + 1]; i += 32) {
    const int64_t t = tokens[members[i]];
    const double value = excluded && t == excluded[row] ? (probability_domain ? 0.0 : -INFINITY) :
        static_cast<double>(scores[row * vocabulary + t]);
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
    const uint32_t* group_classes, const double* class_maxima, const int64_t* class_tokens,
    double* maxima, int64_t* tokens, const int32_t* layout_valid,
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
  double best = -INFINITY;
  int64_t token = INT64_MAX;
  for (int64_t word = lane; word < words; word += 32) {
    uint32_t bits = group_classes[g * words + word];
    while (bits) {
      const int64_t cls = word * 32 + __ffs(bits) - 1;
      const double value = class_maxima[p * classes + cls];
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

__global__ void scalar_row_reference_kernel(const int64_t* tape, const int64_t* spans,
    const int64_t* scalar_status, int64_t* references, int64_t h, int64_t capacity,
    const int64_t* control) {
  if (!weighted_round_enabled(control)) return;
  const int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= h || (scalar_status[0] == 1 && scalar_status[1] == 0)) return;
  references[p] = -1;
  if (scalar_status[0] != 1 || scalar_status[1] < 0 || scalar_status[1] > capacity) return;
  for (int64_t i = 0; i < scalar_status[1]; ++i) {
    if (p < spans[3 * i]) break;
    if (p < spans[3 * i + 1]) { references[p] = tape[p]; break; }
  }
}

template <typename scalar_t>
__global__ void scalar_publish_banks_kernel(DeleteDictionaryView dictionary, const scalar_t* scores,
    const int64_t* references, const double* original, const int64_t* original_tokens,
    double* banks, int64_t* tokens, int64_t h, int64_t vocabulary, bool probability_domain,
    const int64_t* control, const int64_t* scalar_selection) {
  if (!weighted_round_enabled(control)) return;
  if (scalar_selection[0] != 1 || scalar_selection[1] <= 0) return;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= h * dictionary.group_count) return;
  const int64_t g = i % dictionary.group_count, p = i / dictionary.group_count;
  const int64_t base = p * 3 * dictionary.group_count + g, token = references[p];
  banks[base] = original[i]; tokens[base] = original_tokens[i];
  if (token < 0) {
    banks[base + dictionary.group_count] = original[i];
    tokens[base + dictionary.group_count] = original_tokens[i];
  } else {
    int64_t lo = 0, hi = dictionary.token_count;
    while (lo < hi) { const int64_t mid = lo + (hi - lo) / 2;
      if (dictionary.tokens[mid] < token) lo = mid + 1; else hi = mid; }
    const bool member = token < vocabulary && lo < dictionary.token_count && dictionary.tokens[lo] == token &&
        dictionary.classes[lo] < dictionary.class_count &&
        dictionary.Supports(dictionary.classes[lo], g);
    const double value = member ? static_cast<double>(scores[p * vocabulary + token]) :
        (probability_domain ? 0.0 : -INFINITY);
    banks[base + dictionary.group_count] = probability_domain ? (value > 0 ? log(value) : -INFINITY) : value;
    tokens[base + dictionary.group_count] = member ? token : -1;
  }
  if (probability_domain) {
    const double value = banks[base + 2 * dictionary.group_count];
    banks[base + 2 * dictionary.group_count] = value > 0 ? log(value) : -INFINITY;
  }
}

// Three real numeric banks, not thirteen H*G copies. The ordinary bank is
// borrowed after the existing reduction; only exclusion reuses its class
// scratch. Branch/value transition identity stays in the product layout.
template <typename scalar_t>
void launch_scalar_banks(DeleteDictionaryView dictionary, const scalar_t* scores,
    const int32_t* class_offsets, const int32_t* members, const uint32_t* group_classes,
    double* class_maxima, int64_t* class_tokens, const int32_t* layout_valid,
    const int32_t* invalid_rows, const float* normalizers, bool* probability_valid,
    const int64_t* tape, const int64_t* spans, const int64_t* scalar_status, int64_t span_capacity,
    int64_t* references, const double* original, const int64_t* original_tokens,
    double* banks, int64_t* tokens, int64_t h, int64_t vocabulary, bool probability_domain,
    cudaStream_t stream, const int64_t* control) {
  const int64_t g = dictionary.group_count, k = dictionary.class_count;
  scalar_row_reference_kernel<<<(h + 255) / 256, 256, 0, stream>>>(
      tape, spans, scalar_status, references, h, span_capacity, control);
  map_class_maxima_tiled_kernel<<<dim3((k + 7) / 8, h), 256, 0, stream>>>(
      scores, dictionary.tokens, class_offsets, members, class_maxima, class_tokens,
      layout_valid, vocabulary, k, control, references, probability_domain, scalar_status);
  map_group_maxima_kernel<<<(h * g + 7) / 8, 256, 0, stream>>>(
      group_classes, class_maxima, class_tokens, banks + 2 * g, tokens + 2 * g, layout_valid,
      invalid_rows, normalizers, probability_valid, h, g, k, false, control, 3 * g, false, scalar_status);
  scalar_publish_banks_kernel<<<(h * g + 255) / 256, 256, 0, stream>>>(dictionary, scores, references,
      original, original_tokens, banks, tokens, h, vocabulary, probability_domain, control, scalar_status);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

pybind11::object make_planner_numerical_context(
    pybind11::capsule bridge_capsule, torch::Tensor scores, torch::Tensor normalizers,
    torch::Tensor invalid_rows, torch::Tensor tokens, torch::Tensor status,
    int full_mode = 0) {
  check_cuda_contiguous(scores, "MAP scores"); check_int32(invalid_rows, "MAP invalid rows");
  check_int64(tokens, "MAP tokens"); check_int32(status, "MAP status");
  const bool has_confidence = normalizers.defined();
  if (has_confidence) check_cuda_contiguous(normalizers, "MAP normalizers");
  TORCH_CHECK(scores.dim() == 2 && (scores.scalar_type() == torch::kFloat32 ||
      scores.scalar_type() == torch::kFloat64) &&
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
      (witness ? h * (k + g) * 16 + cells * 24 + viterbi_rank_elements(c) * 8 : 0) + 5 +
      g * ((k + 31) / 32) * 4 + extra;
  // MAP and alpha/beta-only queried confidence use dynamically sized arrays.
  // Keep other Full and ordered sampling modes at their existing H<=128 bound.
  const uint64_t horizon_limit = full_mode == 0 || full_mode == 7 ? 256u : 128u;
  if (h > horizon_limit || c > kGlobalViterbiCells || k > INT32_MAX || a > INT32_MAX ||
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
      empty({witness ? int64_t(h) : 0, int64_t(k)}, torch::kFloat64), empty({witness ? int64_t(h) : 0, int64_t(k)}, torch::kInt64),
      empty({witness ? int64_t(h) : 0, int64_t(g)}, torch::kFloat64), empty({witness ? int64_t(h) : 0, int64_t(g)}, torch::kInt64),
      torch::ones({}, ints), empty({}, torch::kBool),
      empty({witness ? int64_t(h + 1) : 0, int64_t(c)}, torch::kFloat64),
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
      TORCH_CHECK(!in[i].defined() && !context->semantic, "tokens-only MAP objective changed");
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
  TORCH_CHECK(tape.defined() == bool(context->semantic), "MAP semantic objective changed within BLOCK");
  PlannerSemanticRound semantic;
  if (tape.defined()) semantic = launch_planner_semantic_prefix(
      context, *context->semantic, nullptr, tape, in[0], in[3], mask, del, split, argument_begin, scalar_guard, stream, control);
  const auto* round_valid = semantic.valid ? semantic.valid : w[11].data_ptr<int32_t>();
  AT_DISPATCH_FLOATING_TYPES(in[0].scalar_type(), "planner_map_class_maxima", [&] {
    map_class_maxima_tiled_kernel<<<dim3((k + kThreads / 32 - 1) / (kThreads / 32), h), kThreads, 0, stream>>>(in[0].data_ptr<scalar_t>(),
        context->dictionary.tokens, w[0].data_ptr<int32_t>(), w[3].data_ptr<int32_t>(),
        w[7].data_ptr<double>(), w[8].data_ptr<int64_t>(), round_valid, context->vocabulary, k, control);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  map_group_maxima_kernel<<<(h * g + kThreads / 32 - 1) / (kThreads / 32), kThreads, 0, stream>>>(
      reinterpret_cast<uint32_t*>(w[17].data_ptr<int32_t>()), w[7].data_ptr<double>(), w[8].data_ptr<int64_t>(),
      w[9].data_ptr<double>(), w[10].data_ptr<int64_t>(), round_valid,
      in[2].data_ptr<int32_t>(), in[1].defined() ? in[1].data_ptr<float>() : nullptr,
      w[12].data_ptr<bool>(), h, g, k,
      in[1].defined() && in[0].scalar_type() == torch::kFloat32, control);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int sort_count = 1; while (sort_count < c) sort_count <<= 1;
  if (semantic.scalar) launch_planner_scalar_witness(context, semantic, in[0], tape,
      w[9].data_ptr<double>(), w[10].data_ptr<int64_t>(), in[4].data_ptr<int32_t>(), in[3].data_ptr<int64_t>(),
      false, stream, control);
  else if (semantic.control) launch_persistent_log_viterbi<true, shared_chain::BranchCutObjective>(stream,
      w[13].data_ptr<double>(), w[14].data_ptr<int64_t>(), w[15].data_ptr<int64_t>(),
      w[16].data_ptr<int64_t>(), w[9].data_ptr<double>(), w[10].data_ptr<int64_t>(),
      w[4].data_ptr<int32_t>(), w[5].data_ptr<int32_t>(), w[6].data_ptr<int32_t>(),
      w[1].data_ptr<int32_t>(), context->dictionary.terminal, w[12].data_ptr<bool>(),
      in[4].data_ptr<int32_t>(), in[3].data_ptr<int64_t>(), old.start_cell, h, c, g,
      old.application_count, context->vocabulary, sort_count, round_valid, semantic.objective, semantic.control, control);
  else launch_persistent_log_viterbi<true>(stream,
      w[13].data_ptr<double>(), w[14].data_ptr<int64_t>(), w[15].data_ptr<int64_t>(),
      w[16].data_ptr<int64_t>(), w[9].data_ptr<double>(), w[10].data_ptr<int64_t>(),
      w[4].data_ptr<int32_t>(), w[5].data_ptr<int32_t>(), w[6].data_ptr<int32_t>(),
      w[1].data_ptr<int32_t>(), context->dictionary.terminal, w[12].data_ptr<bool>(),
      in[4].data_ptr<int32_t>(), in[3].data_ptr<int64_t>(), old.start_cell, h, c, g,
      old.application_count, context->vocabulary, sort_count, w[11].data_ptr<int32_t>(), {}, nullptr, control);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(consumption.Finish() == 5, "MAP round consumption failed");
}

void run_planner_viterbi_into(pybind11::capsule capsule) { run_planner_viterbi_impl(capsule); }

void run_prepared_planner_viterbi_into(pybind11::capsule capsule, torch::Tensor control) {
  run_planner_viterbi_impl(capsule, {}, -1, -1, -1, -1, true, control);
}

void run_planner_semantic_viterbi_into(pybind11::capsule capsule, torch::Tensor tape,
    int64_t mask, int64_t del, int64_t split, int64_t argument_begin, bool scalar_guard) {
  run_planner_viterbi_impl(capsule, tape, mask, del, split, argument_begin, scalar_guard);
}

void run_prepared_planner_semantic_viterbi_into(pybind11::capsule capsule, torch::Tensor tape,
    int64_t mask, int64_t del, int64_t split, int64_t argument_begin, bool scalar_guard, torch::Tensor control) {
  run_planner_viterbi_impl(capsule, tape, mask, del, split, argument_begin, scalar_guard, control);
}

template <typename scalar_t, typename score_t>
__global__ void prepare_planner_map_scores_kernel(
    const scalar_t* logits, score_t* scores, float* confidence, int32_t* invalid_rows,
    int64_t vocabulary, int64_t mask_id, int64_t delete_id, int64_t split_id,
    const int64_t* round_control = nullptr) {
  if (!weighted_round_enabled(round_control)) return;
  const int64_t row = blockIdx.x;
  if (!threadIdx.x) invalid_rows[row] = 0;
  __syncthreads();
  for (int64_t t = threadIdx.x; t < vocabulary; t += blockDim.x) {
    const score_t x = static_cast<score_t>(logits[row * vocabulary + t]);
    const bool reserved = t == mask_id || t == delete_id || t == split_id;
    const bool invalid = !reserved && (isnan(x) || x == INFINITY);
    if (invalid) atomicExch(invalid_rows + row, 1);
    const score_t value = reserved || invalid ? -INFINITY : x;
    scores[row * vocabulary + t] = value;
    if constexpr (std::is_same_v<score_t, double>)
      if (confidence) confidence[row * vocabulary + t] = static_cast<float>(value);
  }
}

// MODEL_FLOAT32 keeps PyTorch's exact max/sub/exp/sum/log/add order. Its
// Reduce.cuh launch configuration and reduction operators are unchanged;
// only gpu_reduce_kernel's per-call CUDA allocator is replaced by BLOCK
// scratch. In particular H=1 / model-sized V needs global CTA scratch too.
struct ModelLseAdd {
  __device__ float operator()(float a, float b) const { return a + b; }
};
struct ModelLseMax {
  __device__ float operator()(float a, float b) const { return (isnan(a) || a > b) ? a : b; }
};
template <typename F>
using ModelLseOps = decltype(at::native::func_wrapper<float>(F{}));
template <typename F>
using ModelLseReduce = at::native::ReduceOp<float, ModelLseOps<F>, uint32_t, float, 4, 4>;

struct ModelLseContext {
  torch::Tensor confidence, normalizers, maxima, max_flat, exponential, global, semaphores;
  std::unique_ptr<ModelLseReduce<ModelLseMax>> maximum;
  std::unique_ptr<ModelLseReduce<ModelLseAdd>> sum;
  std::array<const void*, 2> addresses;
  int64_t h, v;
};
constexpr const char* kModelLseContext = "dconstrain._core.model_float32_lse.v1";

template <typename F>
std::unique_ptr<ModelLseReduce<F>> model_lse_reduce(at::TensorIterator& iter,
    const torch::Tensor& global, const torch::Tensor& semaphores, float identity) {
  auto config = at::native::setReduceConfig<float, float, 4, 4>(iter);
  auto result = std::make_unique<ModelLseReduce<F>>(
      at::native::func_wrapper<float>(F{}), config,
      at::native::make_input_calculator<uint32_t>(iter), at::native::make_output_calculator<uint32_t>(iter),
      iter.data_ptr(1), static_cast<char*>(iter.data_ptr(0)), std::nullopt, nullptr,
      global.data_ptr(), reinterpret_cast<int*>(semaphores.data_ptr()), identity, 1, 0);
  result->accumulate = iter.should_accumulate(); result->final_output = iter.is_final_output();
  return result;
}

pybind11::tuple make_model_float32_logsumexp_context(torch::Tensor confidence, torch::Tensor normalizers) {
  check_cuda_contiguous(confidence, "model LSE confidence");
  check_cuda_contiguous(normalizers, "model LSE normalizers");
  TORCH_CHECK(confidence.scalar_type() == torch::kFloat32 && normalizers.scalar_type() == torch::kFloat32 &&
      confidence.dim() == 2 && confidence.size(0) > 0 && confidence.size(1) > 0 &&
      normalizers.sizes() == at::IntArrayRef({confidence.size(0)}) &&
      confidence.device() == normalizers.device(), "model LSE geometry/dtype");
  const auto begin = reinterpret_cast<uintptr_t>(confidence.data_ptr());
  const auto end = reinterpret_cast<uintptr_t>(normalizers.data_ptr());
  TORCH_CHECK(begin + confidence.nbytes() <= end || end + normalizers.nbytes() <= begin,
      "model LSE input/output alias");
  const c10::cuda::CUDAGuard guard(confidence.device());
  auto context = std::make_unique<ModelLseContext>();
  context->confidence = confidence; context->normalizers = normalizers;
  context->h = confidence.size(0); context->v = confidence.size(1);
  context->addresses = {confidence.data_ptr(), normalizers.data_ptr()};
  context->maxima = torch::empty({context->h, 1}, confidence.options());
  context->max_flat = context->maxima.view({context->h});
  context->exponential = torch::empty_like(confidence);
  const int64_t axis = 1;
  auto maximum = at::native::make_reduction("model LSE maximum", context->maxima, confidence,
      at::IntArrayRef(&axis, 1), true, torch::kFloat32);
  auto sum = at::native::make_reduction("model LSE sum", context->normalizers, context->exponential,
      at::IntArrayRef(&axis, 1), false, torch::kFloat32);
  TORCH_CHECK(maximum.can_use_32bit_indexing() && sum.can_use_32bit_indexing(), "model LSE index overflow");
  const auto a = at::native::setReduceConfig<float, float, 4, 4>(maximum);
  const auto b = at::native::setReduceConfig<float, float, 4, 4>(sum);
  const auto temporary = std::max(a.should_global_reduce() ? a.global_memory_size() : 0,
                                b.should_global_reduce() ? b.global_memory_size() : 0);
  const auto semaphores = std::max(a.should_global_reduce() ? a.semaphore_size() : 0,
                                 b.should_global_reduce() ? b.semaphore_size() : 0);
  context->global = torch::empty({temporary}, confidence.options().dtype(torch::kUInt8));
  context->semaphores = torch::empty({semaphores}, confidence.options().dtype(torch::kUInt8));
  context->maximum = model_lse_reduce<ModelLseMax>(maximum, context->global, context->semaphores, -INFINITY);
  context->sum = model_lse_reduce<ModelLseAdd>(sum, context->global, context->semaphores, 0.f);
  // Additional numeric working memory, explicitly separate from topology's
  // layout cap. One HxV exp scratch replaces the original round temporary.
  const int64_t bytes = context->maxima.nbytes() + context->exponential.nbytes() + temporary + semaphores;
  return pybind11::make_tuple(pybind11::capsule(context.release(), kModelLseContext, [](PyObject* object) {
    delete static_cast<ModelLseContext*>(PyCapsule_GetPointer(object, kModelLseContext));
  }), bytes);
}

__global__ void clear_infinite_model_maximum(float* maximum, int64_t h, const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < h && isinf(maximum[i])) maximum[i] = 0.f;
}

template <typename F>
struct GuardedModelLseReduce : ModelLseReduce<F> {
  const int64_t* control;
  template <int output_vec_size>
  __device__ void run() const {
    if (!weighted_round_enabled(control)) return;
    ModelLseReduce<F>::template run<output_vec_size>();
  }
};

__global__ void clear_model_lse_semaphores(int* data, int64_t n, const int64_t* control) {
  if (!weighted_round_enabled(control)) return;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) data[i] = 0;
}

template <typename F>
void launch_model_lse_reduce(const ModelLseReduce<F>& reduce, cudaStream_t stream, const int64_t* control) {
  if (reduce.config.should_global_reduce()) {
    if (control) {
      const int64_t n = reduce.config.semaphore_size() / sizeof(int);
      clear_model_lse_semaphores<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(reduce.semaphores, n, control);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else C10_CUDA_CHECK(cudaMemsetAsync(reduce.semaphores, 0, reduce.config.semaphore_size(), stream));
  }
  if (control) {
    GuardedModelLseReduce<F> guarded{reduce, control};
    at::native::launch_reduce_kernel<at::native::mnt_wrapper<float>::MAX_NUM_THREADS>(reduce.config, guarded);
  } else at::native::launch_reduce_kernel<at::native::mnt_wrapper<float>::MAX_NUM_THREADS>(reduce.config, reduce);
}

// The same FP32 point operations as aten sub/exp/log/add, in separate
// kernels with their original store/round boundaries. The guard is outside
// the element loop: a safe round never reads or writes dense numeric data.
template <int Operation>
__global__ void model_lse_pointwise(float* output, const float* source, const float* maximum,
                                   int64_t n, int64_t v, const int64_t* control) {
  if (!weighted_round_enabled(control)) return;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if constexpr (Operation == 0) output[i] = source[i] - maximum[i / v];
  if constexpr (Operation == 1) output[i] = std::exp(output[i]);
  if constexpr (Operation == 2) output[i] = std::log(output[i]);
  if constexpr (Operation == 3) output[i] = output[i] + maximum[i];
}

void run_model_float32_logsumexp_impl(pybind11::capsule capsule,
    c10::optional<torch::Tensor> round_control, const int64_t* native_control) {
  auto* context = static_cast<ModelLseContext*>(PyCapsule_GetPointer(capsule.ptr(), kModelLseContext));
  TORCH_CHECK(context, "model LSE owner released");
  const auto& source = context->confidence;
  const auto& result = context->normalizers;
  TORCH_CHECK(source.is_contiguous() && result.is_contiguous() && source.scalar_type() == torch::kFloat32 &&
      result.scalar_type() == torch::kFloat32 && source.device() == result.device() &&
      source.sizes() == at::IntArrayRef({context->h, context->v}) && result.sizes() == at::IntArrayRef({context->h}) &&
      source.data_ptr() == context->addresses[0] && result.data_ptr() == context->addresses[1] &&
      source.storage_offset() * source.element_size() + source.nbytes() <= source.storage().nbytes() &&
      result.storage_offset() * result.element_size() + result.nbytes() <= result.storage().nbytes(),
      "model LSE backing changed");
  const c10::cuda::CUDAGuard guard(source.device());
  const auto* checked = checked_round_control(round_control, {source, result, context->maxima,
      context->exponential, context->global, context->semaphores});
  const auto* control = native_control ? native_control : checked;
  const auto stream = at::cuda::getCurrentCUDAStream(source.get_device()).stream();
  launch_model_lse_reduce<ModelLseMax>(*context->maximum, stream, control);
  clear_infinite_model_maximum<<<(context->h + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      context->maxima.data_ptr<float>(), context->h, control);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  const int dense_grid = (source.numel() + kThreads - 1) / kThreads;
  const int row_grid = (context->h + kThreads - 1) / kThreads;
  if (control) {
    model_lse_pointwise<0><<<dense_grid, kThreads, 0, stream>>>(context->exponential.data_ptr<float>(),
        source.data_ptr<float>(), context->maxima.data_ptr<float>(), source.numel(), context->v, control);
    model_lse_pointwise<1><<<dense_grid, kThreads, 0, stream>>>(context->exponential.data_ptr<float>(),
        nullptr, nullptr, source.numel(), context->v, control);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else {
    at::sub_out(context->exponential, source, context->maxima);
    context->exponential.exp_();
  }
  launch_model_lse_reduce<ModelLseAdd>(*context->sum, stream, control);
  if (control) {
    model_lse_pointwise<2><<<row_grid, kThreads, 0, stream>>>(result.data_ptr<float>(),
        nullptr, nullptr, context->h, 1, control);
    model_lse_pointwise<3><<<row_grid, kThreads, 0, stream>>>(result.data_ptr<float>(),
        nullptr, context->maxima.data_ptr<float>(), context->h, 1, control);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } else context->normalizers.log_().add_(context->max_flat);
}

void run_model_float32_logsumexp_into(pybind11::capsule capsule,
                                    c10::optional<torch::Tensor> round_control = c10::nullopt) {
  run_model_float32_logsumexp_impl(capsule, round_control, nullptr);
}

void prepare_planner_map_scores(
    torch::Tensor logits, torch::Tensor scores, c10::optional<torch::Tensor> model_confidence,
    torch::Tensor invalid_rows,
    int64_t mask_id, int64_t delete_id, int64_t split_id,
    c10::optional<torch::Tensor> round_control = c10::nullopt) {
  check_cuda_contiguous(logits, "MAP logits"); check_cuda_contiguous(scores, "MAP scores");
  const torch::Tensor confidence = model_confidence.value_or(torch::Tensor());
  const bool has_confidence = confidence.defined();
  if (has_confidence) check_cuda_contiguous(confidence, "MAP confidence");
  check_int32(invalid_rows, "MAP invalid rows");
  const bool full = logits.scalar_type() == torch::kFloat64;
  TORCH_CHECK(logits.is_floating_point() && logits.dim() == 2 &&
      scores.sizes() == logits.sizes() &&
      scores.scalar_type() == (full ? torch::kFloat64 : torch::kFloat32) &&
      (!has_confidence || (confidence.sizes() == logits.sizes() &&
          confidence.scalar_type() == torch::kFloat32)) && invalid_rows.dim() == 1 &&
      invalid_rows.numel() == logits.size(0), "MAP effective score geometry");
  // The semantic canvas API accepts zero to three reserved controls. Unused
  // slots are -1; the existing token-equality kernel never matches a sentinel.
  const auto valid_reserved = [&](int64_t id) { return id == -1 || (id >= 0 && id < logits.size(1)); };
  const auto distinct_reserved = [](int64_t a, int64_t b) { return a == -1 || b == -1 || a != b; };
  TORCH_CHECK(scores.device() == logits.device() &&
      (!has_confidence || confidence.device() == logits.device()) &&
      invalid_rows.device() == logits.device() && valid_reserved(mask_id) && valid_reserved(delete_id) &&
      valid_reserved(split_id) && distinct_reserved(mask_id, delete_id) &&
      distinct_reserved(mask_id, split_id) && distinct_reserved(delete_id, split_id), "MAP effective score owner");
  const auto overlap = [](const torch::Tensor& a, const torch::Tensor& b) {
    if (!a.defined() || !b.defined()) return false;
    const auto p = reinterpret_cast<uintptr_t>(a.data_ptr()), q = reinterpret_cast<uintptr_t>(b.data_ptr());
    return p < q + b.nbytes() && q < p + a.nbytes();
  };
  TORCH_CHECK(!overlap(logits, scores) && !overlap(logits, confidence) &&
      !overlap(logits, invalid_rows) && !overlap(scores, invalid_rows) && !overlap(confidence, invalid_rows) &&
      (!has_confidence || (full ? !overlap(scores, confidence) :
          scores.data_ptr() == confidence.data_ptr())), "MAP effective score alias");
  const auto* control = checked_round_control(round_control, {logits, scores, confidence, invalid_rows});
  const c10::cuda::CUDAGuard guard(logits.device());
  const auto stream = at::cuda::getCurrentCUDAStream(logits.get_device()).stream();
  if (full) {
    prepare_planner_map_scores_kernel<double, double><<<logits.size(0), kThreads, 0, stream>>>(
        logits.data_ptr<double>(), scores.data_ptr<double>(), has_confidence ? confidence.data_ptr<float>() : nullptr,
        invalid_rows.data_ptr<int32_t>(), logits.size(1), mask_id, delete_id, split_id, control);
  } else {
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
        logits.scalar_type(), "planner_map_effective_scores", [&] {
      prepare_planner_map_scores_kernel<scalar_t, float><<<logits.size(0), kThreads, 0, stream>>>(
          logits.data_ptr<scalar_t>(), scores.data_ptr<float>(), has_confidence ? confidence.data_ptr<float>() : nullptr,
          invalid_rows.data_ptr<int32_t>(), logits.size(1), mask_id, delete_id, split_id, control);
    });
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t, typename output_t = double>
__global__ void prepare_planner_full_logits_kernel(
    const scalar_t* logits, output_t* effective, const int64_t* canvas,
    int64_t* current, int64_t vocabulary, int64_t tail,
    int64_t mask_id, int64_t delete_id, int64_t split_id, const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  const int64_t row = blockIdx.x;
  if (!threadIdx.x) current[row] = canvas[tail + row];
  for (int64_t t = threadIdx.x; t < vocabulary; t += blockDim.x)
    effective[row * vocabulary + t] = t == mask_id || t == delete_id || t == split_id ?
        -INFINITY : static_cast<output_t>(logits[row * vocabulary + t]);
}

void prepare_planner_full_logits(torch::Tensor logits, torch::Tensor effective,
    torch::Tensor canvas, torch::Tensor current, int64_t tail,
    int64_t mask_id, int64_t delete_id, int64_t split_id,
    c10::optional<torch::Tensor> round_control = c10::nullopt) {
  check_cuda_contiguous(logits, "full logits"); check_cuda_contiguous(effective, "effective score scratch");
  check_int64(canvas, "full canvas"); check_int64(current, "full current");
  TORCH_CHECK(logits.is_floating_point() && logits.dim() == 2 &&
      (effective.scalar_type() == torch::kFloat64 || effective.scalar_type() == torch::kFloat32) &&
      logits.size(0) > 0 && logits.size(0) <= 128 && effective.sizes() == logits.sizes() &&
      canvas.dim() == 1 && current.dim() == 1 && current.numel() == logits.size(0) &&
      tail >= 0 && tail + current.numel() == canvas.numel(), "full input geometry");
  TORCH_CHECK(effective.device() == logits.device() && current.device() == logits.device() &&
      canvas.device() == logits.device() && mask_id >= 0 && mask_id < logits.size(1) &&
      delete_id >= 0 && delete_id < logits.size(1) && split_id >= 0 && split_id < logits.size(1) &&
      mask_id != delete_id && mask_id != split_id && delete_id != split_id, "full input owner");
  const torch::Tensor tensors[] = {logits, effective, canvas, current};
  for (const auto& value : tensors)
    TORCH_CHECK(value.storage_offset() * value.element_size() + value.nbytes() <= value.storage().nbytes(),
                "full input storage changed");
  for (size_t i = 0; i < 4; ++i) for (size_t j = 0; j < i; ++j) {
    const auto p = reinterpret_cast<uintptr_t>(tensors[i].data_ptr());
    const auto q = reinterpret_cast<uintptr_t>(tensors[j].data_ptr());
    TORCH_CHECK(p >= q + tensors[j].nbytes() || q >= p + tensors[i].nbytes(), "full input alias");
  }
  const c10::cuda::CUDAGuard guard(logits.device());
  const auto* control = checked_round_control(round_control, {logits, effective, canvas, current});
  const auto stream = at::cuda::getCurrentCUDAStream(logits.get_device()).stream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
      logits.scalar_type(), "planner_full_logits", [&] {
    if (effective.scalar_type() == torch::kFloat32)
      prepare_planner_full_logits_kernel<scalar_t, float><<<logits.size(0), kThreads, 0, stream>>>(
          logits.data_ptr<scalar_t>(), effective.data_ptr<float>(), canvas.data_ptr<int64_t>(),
          current.data_ptr<int64_t>(), logits.size(1), tail, mask_id,
          delete_id, split_id, control);
    else
      prepare_planner_full_logits_kernel<scalar_t><<<logits.size(0), kThreads, 0, stream>>>(
          logits.data_ptr<scalar_t>(), effective.data_ptr<double>(), canvas.data_ptr<int64_t>(),
          current.data_ptr<int64_t>(), logits.size(1), tail, mask_id,
          delete_id, split_id, control);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct GuardedMassContext {
  torch::Tensor source;
  const void* address;
  fa_decode::solver::guarded_mass::Dispatch dispatch;
};
constexpr const char* kGuardedMassContext = "dconstrain._core.guarded_mass.v1";

pybind11::object make_guarded_mass_normalization_context(torch::Tensor source) {
  check_double(source, "mass normalization source");
  TORCH_CHECK(source.dim() == 2 && source.size(0) > 0 && source.size(0) <= 128 &&
      source.size(1) > 0 && source.numel() <= INT32_MAX &&
      source.storage_offset() * source.element_size() + source.nbytes() <= source.storage().nbytes(),
      "mass normalization geometry/storage");
  // The guarded specialization follows this exact upstream dispatch. Other
  // versions retain unguarded ATen and cannot admit the prepared mass path.
  if (TORCH_VERSION_MAJOR != 2 || TORCH_VERSION_MINOR != 9 || TORCH_VERSION_PATCH != 1)
    return pybind11::none();
  const c10::cuda::CUDAGuard guard(source.device());
  if (at::cuda::warp_size() != 32) return pybind11::none();
  auto context = std::make_unique<GuardedMassContext>();
  context->source = source; context->address = source.data_ptr();
  context->dispatch = fa_decode::solver::guarded_mass::Prepare(
      source.size(0), source.size(1), source.data_ptr<double>(),
      at::cuda::getDeviceProperties(source.get_device())->sharedMemPerBlock);
  return pybind11::capsule(context.release(), kGuardedMassContext, [](PyObject* object) {
    delete static_cast<GuardedMassContext*>(PyCapsule_GetPointer(object, kGuardedMassContext));
  });
}

void run_guarded_mass_normalization_impl(pybind11::capsule capsule, torch::Tensor round_control, bool probability) {
  auto* context = static_cast<GuardedMassContext*>(PyCapsule_GetPointer(capsule.ptr(), kGuardedMassContext));
  TORCH_CHECK(context, "mass normalization owner released");
  const auto& source = context->source;
  check_double(source, "mass normalization source");
  TORCH_CHECK(source.sizes() == at::IntArrayRef({context->dispatch.rows, context->dispatch.columns}) &&
      source.data_ptr() == context->address &&
      source.storage_offset() * source.element_size() + source.nbytes() <= source.storage().nbytes(),
      "mass normalization backing changed");
  const auto* control = checked_round_control(round_control, {source});
  const c10::cuda::CUDAGuard guard(source.device());
  const auto stream = at::cuda::getCurrentCUDAStream(source.get_device()).stream();
  fa_decode::solver::guarded_mass::Launch(context->dispatch, source.data_ptr<double>(), control, stream);
  if (probability) fa_decode::solver::guarded_mass::Exp<<<(source.numel() + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      source.data_ptr<double>(), source.numel(), control);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void run_guarded_mass_normalization_into(pybind11::capsule capsule, torch::Tensor control, bool probability) {
  run_guarded_mass_normalization_impl(capsule, control, probability);
}

// Non-idempotent probability semiring over the same native applications and
// disjoint token classes. Application multiplicity is retained: none of the
// recurrences below deduplicates source/target/group triples.
__global__ void validate_full_probabilities_kernel(
    const double* probabilities, const int64_t* current, int32_t* invalid,
    int64_t vocabulary, const int64_t* prefix_control = nullptr) {
  if (prefix_control && prefix_control[0] != 1) return;
  const int64_t p = blockIdx.x;
  if (!threadIdx.x) invalid[p] = current[p] < 0 || current[p] >= vocabulary;
  __syncthreads();
  for (int64_t t = threadIdx.x; t < vocabulary; t += blockDim.x) {
    const double value = probabilities[p * vocabulary + t];
    if (!isfinite(value) || value < 0) atomicExch(invalid + p, 1);
  }
}

__global__ void full_class_sums_kernel(
    const double* probabilities, const uint32_t* tokens, const int32_t* offsets,
    const int32_t* members, double* sums, const int32_t* layout_valid,
    const int32_t* invalid, int64_t vocabulary, int64_t classes,
    const int64_t* prefix_control = nullptr) {
  if (prefix_control && prefix_control[0] != 1) return;
  __shared__ double scratch[kThreads];
  const int64_t p = blockIdx.y, cls = blockIdx.x;
  double sum = 0.0;
  if (layout_valid[0] && !invalid[p])
    for (int32_t i = offsets[cls] + threadIdx.x; i < offsets[cls + 1]; i += blockDim.x)
      sum += probabilities[p * vocabulary + tokens[members[i]]];
  sum = fa_decode::solver::reduction::BlockSum<kThreads>(sum, scratch);
  if (!threadIdx.x) sums[p * classes + cls] = sum;
}

__global__ void full_group_sums_kernel(
    const uint32_t* membership, const double* class_sums, double* group_sums,
    int64_t horizon, int64_t groups, int64_t classes, const int64_t* prefix_control = nullptr) {
  if (prefix_control && prefix_control[0] != 1) return;
  const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (i >= horizon * groups) return; // Whole warp inactive.
  const int lane = threadIdx.x & 31;
  const int64_t p = i / groups, group = i % groups, words = (classes + 31) / 32;
  double sum = 0.0;
  for (int64_t word = lane; word < words; word += 32) {
    uint32_t bits = membership[group * words + word];
    while (bits) {
      sum += class_sums[p * classes + word * 32 + __ffs(bits) - 1];
      bits &= bits - 1;
    }
  }
  sum = fa_decode::solver::reduction::WarpSum(sum);
  if (!lane) group_sums[i] = sum;
}

__global__ void probability_maxima_to_logs_kernel(double* maxima, int64_t count,
    const int64_t* prefix_control = nullptr) {
  if (prefix_control && prefix_control[0] != 1) return;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) maxima[i] = maxima[i] > 0.0 ? log(maxima[i]) : -INFINITY;
}

__global__ void finish_full_partition_kernel(
    const double* alpha, const double* beta, const bool* terminal,
    const int32_t* layout_valid, const int32_t* invalid, double* partition,
    double* log_z, int32_t* status, int64_t* tokens, int64_t horizon,
    int64_t cells, int64_t start, bool uses_alpha, bool witness,
    const int64_t* prefix_control = nullptr) {
  if (prefix_control && prefix_control[0] != 1) return;
  __shared__ double scratch[kThreads];
  double sum = 0.0;
  if (uses_alpha) {
    for (int64_t c = threadIdx.x; c < cells; c += blockDim.x)
      if (terminal[c]) sum += alpha[horizon * cells + c];
  } else if (!threadIdx.x) sum = beta[start];
  scratch[threadIdx.x] = sum; __syncthreads();
  for (int n = kThreads / 2; n; n /= 2) {
    if (threadIdx.x < n) scratch[threadIdx.x] += scratch[threadIdx.x + n];
    __syncthreads();
  }
  if (!threadIdx.x) {
    bool valid = layout_valid[0];
    for (int64_t p = 0; p < horizon; ++p) valid = valid && !invalid[p];
    partition[0] = scratch[0];
    log_z[0] = valid && scratch[0] >= 0 && isfinite(scratch[0]) ? log(scratch[0]) : NAN;
    if (!valid || !isfinite(scratch[0]) || scratch[0] < 0) status[0] = -3;
    else if (scratch[0] == 0 && (!witness || status[0] == 1)) status[0] = -1;
    else if (!witness) status[0] = 1;
  }
  __syncthreads();
  if (status[0] != 1 || !witness)
    for (int64_t p = threadIdx.x; p < horizon; p += blockDim.x) tokens[p] = -1;
}

template <bool Logarithmic, typename View>
int shared_chain_blocks(int64_t cells, int device) {
  int occupancy = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &occupancy, shared_chain::Recurrences<Logarithmic, View>, kThreads, 0));
  return std::min<int64_t>(occupancy * at::cuda::getDeviceProperties(device)->multiProcessorCount,
                          (cells + kThreads - 1) / kThreads);
}

template <bool Logarithmic, typename View>
void launch_shared_chain(View view, const double* groups, const int32_t* valid,
    const int32_t* invalid, double* alpha, double* beta, double* log_z,
    int64_t horizon, bool need_alpha, bool need_beta, int blocks, cudaStream_t stream,
    const int64_t* prefix_control = nullptr) {
  void* args[] = {&view, &groups, &valid, &invalid, &alpha, &beta, &log_z,
                 &horizon, &need_alpha, &need_beta, &prefix_control};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(shared_chain::Recurrences<Logarithmic, View>),
      dim3(blocks), dim3(kThreads), args, 0, stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct FullQuery {
  const int32_t* status;
  const int64_t *tokens, *current;
  int64_t* query_tokens;
  __device__ bool Okay() const { return status[0] == 1; }
  __device__ int64_t Token(int64_t p, int64_t q) const { return q ? current[p] : tokens[p]; }
  __device__ void Publish(int64_t p, int64_t q, int64_t token) const { query_tokens[p * 2 + q] = token; }
};
struct FullMembership {
  DeleteDictionaryView view;
  struct Bound {
    const uint8_t* row;
    const uint32_t* predicates;
    __device__ int64_t Count(int64_t g) const {
      const auto p = predicates ? predicates[g] : g;
      return row ? ((row[p / 8] >> (p & 7)) & 1) : 0;
    }
  };
  __device__ Bound Bind(int64_t token) const {
    int64_t lo = 0, hi = view.token_count;
    while (lo < hi) {
      const int64_t mid = lo + (hi - lo) / 2;
      if (view.tokens[mid] < token) lo = mid + 1; else hi = mid;
    }
    return {lo < view.token_count && view.tokens[lo] == token ?
        view.rows + view.classes[lo] * view.RowBytes() : nullptr, view.group_predicates};
  }
};

// The legacy full materializer is NOT a positive membership sum: default
// factors plus signed override corrections can cancel to exactly zero.
// Retain its scan-and-segment arithmetic, but materialize only two queries.
// Same installed ATen FP64 sum/inner scan and CUB inclusive scan policies.
// Freeze dispatch and allocate scratch once at BLOCK admission. The only
// difference at run is a uniform branch before the original device core.
struct SignedAdd {
  __device__ double operator()(double a, double b) const { return a + b; }
};
using SignedSumOps = decltype(at::native::func_wrapper<double>(SignedAdd{}));
using SignedSumReduce = at::native::ReduceOp<double, SignedSumOps, uint32_t, double, 4, 4>;
struct GuardedSignedSum : SignedSumReduce {
  const int64_t* control;
  template <int N> __device__ void run() const {
    if (!weighted_round_enabled(control)) return;
    SignedSumReduce::template run<N>();
  }
};
__global__ void signed_empty_sum(double* output, int64_t h, const int64_t* control) {
  if (!weighted_round_enabled(control)) return;
  if (threadIdx.x < h) output[threadIdx.x] = 0.;
}
__global__ void guarded_signed_inner_scan(double* output, const double* input,
    uint32_t h, uint32_t n, uint32_t log_x, const int64_t* control) {
  if (!weighted_round_enabled(control)) return;
  alignas(sizeof(double)) extern __shared__ char storage[];
  double* row = reinterpret_cast<double*>(storage) + (1 << log_x) * 2 * threadIdx.y;
  at::native::tensor_kernel_scan_innermost_dim_impl<double, uint32_t>(
      row, output, input, h, n, log_x, 0., std::plus<double>{});
}
using SignedScanState = cub::ScanTileState<double>;
using SignedScanOffset = cub::detail::choose_offset_t<int64_t>;
using SignedScanDispatch = cub::DispatchScan<const double*, double*, cub::Sum, cub::NullType, SignedScanOffset>;
using SignedScanPolicy = SignedScanDispatch::MaxPolicy;
__global__ void guarded_signed_scan_init(SignedScanState state, int tiles, const int64_t* control) {
  if (!weighted_round_enabled(control)) return;
  state.InitializeStatus(tiles);
}
template <typename Policy>
__global__ __launch_bounds__(int(Policy::ActivePolicy::ScanPolicyT::BLOCK_THREADS))
void guarded_signed_scan(const double* input, double* output, SignedScanState state,
    int first_tile, SignedScanOffset n, const int64_t* control) {
  if (!weighted_round_enabled(control)) return;
  using Agent = cub::AgentScan<typename Policy::ActivePolicy::ScanPolicyT, const double*, double*,
      cub::Sum, cub::NullType, SignedScanOffset, double, false>;
  __shared__ typename Agent::TempStorage storage;
  Agent(storage, input, output, cub::Sum{}, cub::NullType{}).ConsumeRange(n, state, first_tile);
}
struct SignedScanContext {
  std::array<torch::Tensor, 4> values;
  std::array<const void*, 4> addresses;
  torch::Tensor global, semaphores, temporary;
  std::array<const void*, 3> scratch_addresses{};
  std::array<int64_t, 3> scratch_bytes{};
  std::unique_ptr<SignedSumReduce> sum;
  SignedScanState state;
  int64_t h = 0, d = 0, n = 0;
  int tiles = 0, scan_threads = 0, scan_grid = 0;
  uint32_t log_x = 0;
  dim3 inner_threads, inner_grid;
};
struct FreezeSignedScanPolicy {
  SignedScanContext* context;
  template <typename Policy> cudaError_t Invoke() {
    using P = typename Policy::ScanPolicyT;
    context->scan_threads = P::BLOCK_THREADS;
    context->tiles = static_cast<int>((context->n + P::BLOCK_THREADS * P::ITEMS_PER_THREAD - 1) /
        (P::BLOCK_THREADS * P::ITEMS_PER_THREAD));
    return cudaSuccess;
  }
};

std::unique_ptr<SignedScanContext> make_signed_scan_context(
    torch::Tensor defaults, torch::Tensor base, torch::Tensor terms, torch::Tensor prefix) {
  auto context = std::make_unique<SignedScanContext>();
  context->values = {defaults, base, terms, prefix};
  for (size_t i = 0; i < 4; ++i) {
    const auto& t = context->values[i];
    check_double(t, "signed scan backing");
    TORCH_CHECK(t.device() == defaults.device() &&
        t.storage_offset() * t.element_size() + t.nbytes() <= t.storage().nbytes(), "signed scan storage");
    context->addresses[i] = t.data_ptr();
    const auto begin = reinterpret_cast<uintptr_t>(t.data_ptr());
    for (size_t j = 0; j < i; ++j) {
      const auto& other = context->values[j];
      const auto p = reinterpret_cast<uintptr_t>(other.data_ptr());
      TORCH_CHECK(!t.nbytes() || !other.nbytes() || begin + t.nbytes() <= p || p + other.nbytes() <= begin,
          "signed scan backing alias");
    }
  }
  TORCH_CHECK(defaults.dim() == 2 && terms.dim() == 2 && defaults.size(0) > 0 && defaults.size(0) <= 128 &&
      terms.size(0) == defaults.size(0) && prefix.sizes() == terms.sizes() &&
      base.sizes() == at::IntArrayRef({defaults.size(0)}) && defaults.numel() <= INT32_MAX &&
      terms.numel() <= INT32_MAX, "signed scan geometry");
  const c10::cuda::CUDAGuard device(defaults.device());
  context->h = defaults.size(0); context->d = defaults.size(1); context->n = terms.size(1);
  const auto byte_options = defaults.options().dtype(torch::kUInt8);
  context->global = torch::empty({0}, byte_options);
  context->semaphores = torch::empty({0}, byte_options);
  context->temporary = torch::empty({0}, byte_options);
  if (context->d) {
    const int64_t axis = 1;
    auto iter = at::native::make_reduction("signed sum", base, defaults,
        at::IntArrayRef(&axis, 1), false, torch::kFloat64);
    TORCH_CHECK(iter.can_use_32bit_indexing(), "signed sum index overflow");
    auto config = at::native::setReduceConfig<double, double, 4, 4>(iter);
    context->global = torch::empty({config.should_global_reduce() ? config.global_memory_size() : 0}, byte_options);
    context->semaphores = torch::empty({config.should_global_reduce() ? config.semaphore_size() : 0}, byte_options);
    context->sum = std::make_unique<SignedSumReduce>(at::native::func_wrapper<double>(SignedAdd{}), config,
        at::native::make_input_calculator<uint32_t>(iter), at::native::make_output_calculator<uint32_t>(iter),
        iter.data_ptr(1), static_cast<char*>(iter.data_ptr(0)), std::nullopt, nullptr,
        context->global.data_ptr(), reinterpret_cast<int*>(context->semaphores.data_ptr()), 0., 1, 0);
    context->sum->accumulate = iter.should_accumulate(); context->sum->final_output = iter.is_final_output();
  }
  if (context->n && context->h == 1) {
    int version = 0;
    C10_CUDA_CHECK(cub::PtxVersion(version));
    FreezeSignedScanPolicy dispatch{context.get()};
    C10_CUDA_CHECK(SignedScanPolicy::Invoke(version, dispatch));
    size_t bytes = 0, allocation_sizes[1];
    void* allocations[1] = {};
    C10_CUDA_CHECK(SignedScanState::AllocationSize(context->tiles, allocation_sizes[0]));
    C10_CUDA_CHECK(cub::AliasTemporaries(nullptr, bytes, allocations, allocation_sizes));
    size_t original_bytes = 0;
    C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, original_bytes,
        terms.data_ptr<double>(), prefix.data_ptr<double>(), context->n));
    bytes = std::max(bytes, original_bytes);
    context->temporary = torch::empty({static_cast<int64_t>(bytes)}, byte_options);
    C10_CUDA_CHECK(cub::AliasTemporaries(context->temporary.data_ptr(), bytes, allocations, allocation_sizes));
    C10_CUDA_CHECK(context->state.Init(context->tiles, allocations[0], allocation_sizes[0]));
    context->scan_grid = std::min(context->tiles, at::cuda::getCurrentDeviceProperties()->maxGridSize[0]);
  } else if (context->n) {
    context->log_x = at::native::get_log_num_threads_x_inner_scan<uint32_t>(context->h, context->n);
    context->inner_threads = dim3(1 << context->log_x, 512 / (1 << context->log_x));
    context->inner_grid = dim3((context->h + context->inner_threads.y - 1) / context->inner_threads.y);
  }
  const std::array<torch::Tensor, 3> scratch{context->global, context->semaphores, context->temporary};
  for (size_t i = 0; i < 3; ++i) {
    context->scratch_addresses[i] = scratch[i].data_ptr(); context->scratch_bytes[i] = scratch[i].numel();
  }
  return context;
}

void validate_signed_scan(const SignedScanContext& s) {
  const auto& x = s.values;
  for (size_t i = 0; i < 4; ++i) {
    const auto& t = x[i];
    TORCH_CHECK(t.is_contiguous() && t.scalar_type() == torch::kFloat64 && t.data_ptr() == s.addresses[i] &&
        t.device() == x[0].device() && t.storage_offset() * t.element_size() + t.nbytes() <= t.storage().nbytes(),
        "signed scan backing changed");
  }
  TORCH_CHECK(x[0].sizes() == at::IntArrayRef({s.h, s.d}) && x[1].sizes() == at::IntArrayRef({s.h}) &&
      x[2].sizes() == at::IntArrayRef({s.h, s.n}) && x[3].sizes() == x[2].sizes(), "signed scan shape changed");
  const std::array<torch::Tensor, 3> scratch{s.global, s.semaphores, s.temporary};
  for (size_t i = 0; i < 3; ++i) {
    const auto& t = scratch[i];
    TORCH_CHECK(t.is_contiguous() && t.scalar_type() == torch::kUInt8 && t.device() == x[0].device() &&
        t.dim() == 1 && t.numel() == s.scratch_bytes[i] && t.data_ptr() == s.scratch_addresses[i] &&
        t.storage_offset() + t.nbytes() <= t.storage().nbytes(), "signed scan scratch backing changed");
  }
}
void launch_signed_sum_scan(SignedScanContext& s, const int64_t* control, cudaStream_t stream) {
  validate_signed_scan(s);
  const auto& x = s.values;
  if (!s.d) signed_empty_sum<<<1, 128, 0, stream>>>(x[1].data_ptr<double>(), s.h, control);
  else {
    const auto& reduce = *s.sum;
    if (reduce.config.should_global_reduce()) {
      const int64_t n = reduce.config.semaphore_size() / sizeof(int);
      clear_model_lse_semaphores<<<(n + 255) / 256, 256, 0, stream>>>(reduce.semaphores, n, control);
    }
    GuardedSignedSum guarded{reduce, control};
    at::native::launch_reduce_kernel<at::native::mnt_wrapper<double>::MAX_NUM_THREADS>(reduce.config, guarded);
  }
  if (s.n && s.h == 1) {
    guarded_signed_scan_init<<<(s.tiles + 127) / 128, 128, 0, stream>>>(s.state, s.tiles, control);
    for (int first = 0; first < s.tiles; first += s.scan_grid)
      guarded_signed_scan<SignedScanPolicy><<<s.scan_grid, s.scan_threads, 0, stream>>>(
          x[2].data_ptr<double>(), x[3].data_ptr<double>(), s.state, first, s.n, control);
  } else if (s.n) guarded_signed_inner_scan<<<s.inner_grid, s.inner_threads, 512 * 2 * sizeof(double), stream>>>(
      x[3].data_ptr<double>(), x[2].data_ptr<double>(), s.h, s.n, s.log_x, control);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

struct SignedMarginalWorkspace {
  std::vector<torch::Tensor> recipe;
  std::vector<uint32_t> versions;
  std::vector<const void*> addresses;
  std::vector<std::vector<int64_t>> shapes;
  torch::Tensor labels, defaults, base, terms, prefix;
  torch::Tensor incidence_offsets, incidence_groups, incidence_permutation;
  torch::Tensor scan_temporary;
  std::unique_ptr<SignedScanContext> guarded_scan;
};
namespace {
void validate_signed_round_inputs(const SignedMarginalWorkspace&, const torch::Tensor&,
    const torch::Tensor&, const torch::Tensor&, const int64_t*);
}

struct NativeIndexColumn {
  const void* data = nullptr;
  uint32_t bytes = 8;
  __host__ __device__ int64_t operator[](int64_t i) const {
    return bytes == 4 ? static_cast<int64_t>(static_cast<const uint32_t*>(data)[i])
                      : static_cast<const int64_t*>(data)[i];
  }
};

__global__ void signed_marginal_incidence_keys(
    NativeIndexColumn offsets, NativeIndexColumn ids, const uint32_t* origins,
    int32_t* keys, int32_t* label_groups, int64_t groups, int64_t public_groups,
    const int32_t* valid) {
  const int64_t group = blockIdx.x * blockDim.x + threadIdx.x;
  if (group >= public_groups || !valid[0]) return;
  int64_t lo = 0, hi = groups;
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo) / 2;
    if (origins[mid] < group) lo = mid + 1; else hi = mid;
  }
  const int32_t compact = lo < groups && origins[lo] == group ? int32_t(lo) : -1;
  for (int64_t j = offsets[group]; j < offsets[group + 1]; ++j) {
    keys[j] = int32_t(ids[j]); label_groups[j] = compact;
  }
}

__global__ void signed_marginal_labels(const double* factors, double* labels,
    const int64_t* offsets, const int32_t* permutation, const int32_t* ids, const int32_t* status,
    int64_t h, int64_t groups, int64_t count, const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= h * (count + 1)) return;
  const int64_t p = i / (count + 1), label = i % (count + 1) - 1;
  double value = 0;
  if (label >= 0 && status[0] == 1)
    for (int64_t j = offsets[label]; j < offsets[label + 1]; ++j)
      if (ids[permutation[j]] >= 0) value += factors[p * groups + ids[permutation[j]]];
  labels[i] = value;
}

__global__ void signed_marginal_terms(const double* labels, const int64_t* defaults,
    const int64_t* overrides, const int64_t* previous, double* gathered,
    double* terms, int64_t h, int64_t labels_count, int64_t d, int64_t t, const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < h * d) gathered[i] = labels[(i / d) * (labels_count + 1) + defaults[i % d]];
  if (i < h * t) terms[i] = labels[(i / t) * (labels_count + 1) + overrides[i % t]] -
      labels[(i / t) * (labels_count + 1) + previous[i % t]];
}

__device__ int64_t signed_token_count(const int64_t* ids, int64_t lo, int64_t hi, int64_t token) {
  const int64_t end = hi;
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo) / 2;
    if (ids[mid] < token) lo = mid + 1; else hi = mid;
  }
  const int64_t first = lo;
  hi = end;
  while (lo < hi) {
    const int64_t mid = lo + (hi - lo) / 2;
    if (ids[mid] <= token) lo = mid + 1; else hi = mid;
  }
  return lo - first;
}

template <typename Query>
__global__ void signed_marginal_queries(Query query, const double* probabilities,
    const double* partition, const double* labels, const double* base, const double* prefix,
    const int64_t* spans, const int64_t* offsets, const int64_t* members,
    const int64_t* ordinary, const int64_t* specials, const int64_t* special_labels,
    double* output, int64_t h, int64_t vocabulary, int64_t l, int64_t t, int64_t m,
    int64_t ordinary_count, int64_t special_count, const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= h * 2) return;
  const int64_t p = i / 2, q = i % 2, token = query.Token(p, q);
  query.Publish(p, q, token);
  if (!query.Okay() || token < 0 || token >= vocabulary || !(partition[0] > 0)) {
    output[i] = 0; return;
  }
  double value = 0;
  for (int64_t repeat = signed_token_count(ordinary, 0, ordinary_count, token); repeat; --repeat)
    value += base[p];
  for (int64_t row = 0; row < m; ++row) {
    const int64_t multiplicity = signed_token_count(members, offsets[row], offsets[row + 1], token);
    if (!multiplicity) continue;
    const int64_t start = spans[row * 2], end = spans[row * 2 + 1];
    // This is prefix[end]-prefix[start], not a per-membership sum.
    const double end_value = end ? prefix[p * t + end - 1] : 0;
    const double start_value = start ? prefix[p * t + start - 1] : 0;
    for (int64_t repeat = multiplicity; repeat; --repeat) value += end_value - start_value;
  }
  for (int64_t s = 0; s < special_count; ++s)
    if (specials[s] == token) value += labels[p * (l + 1) + special_labels[s]];
  output[i] = (probabilities[p * vocabulary + token] * value) / partition[0];
}

template <typename Query>
void launch_signed_queries(SignedMarginalWorkspace& s, Query query, const torch::Tensor& probabilities,
    const double* factors, const int32_t* status, const double* partition, double* output,
    int64_t groups, const int64_t* control, cudaStream_t stream) {
  const auto& r = s.recipe;
  const int64_t h = probabilities.size(0), vocabulary = probabilities.size(1);
  const int64_t l = r[0].numel(), d = r[1].numel(), t = r[2].numel(), m = r[4].size(0);
  signed_marginal_labels<<<(h * (l + 1) + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      factors, s.labels.data_ptr<double>(), s.incidence_offsets.data_ptr<int64_t>(),
      s.incidence_permutation.data_ptr<int32_t>(), s.incidence_groups.data_ptr<int32_t>(),
      status, h, groups, l, control);
  if (d || t) signed_marginal_terms<<<(h * std::max(d, t) + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      s.labels.data_ptr<double>(), r[1].data_ptr<int64_t>(), r[2].data_ptr<int64_t>(),
      r[3].data_ptr<int64_t>(), s.defaults.data_ptr<double>(), s.terms.data_ptr<double>(), h, l, d, t, control);
  if (control) launch_signed_sum_scan(*s.guarded_scan, control, stream);
  else {
    at::sum_out(s.base, s.defaults, at::IntArrayRef{1}, false, c10::nullopt);
    if (t && h == 1) {
      size_t temporary = s.scan_temporary.nbytes();
      C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(s.scan_temporary.data_ptr(), temporary,
          s.terms.data_ptr<double>(), s.prefix.data_ptr<double>(), t, stream));
    } else if (t) at::cumsum_out(s.prefix, s.terms, 1, c10::nullopt);
  }
  signed_marginal_queries<<<(h * 2 + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      query, probabilities.data_ptr<double>(), partition,
      s.labels.data_ptr<double>(), s.base.data_ptr<double>(), s.prefix.data_ptr<double>(),
      r[4].data_ptr<int64_t>(), r[5].data_ptr<int64_t>(), r[6].data_ptr<int64_t>(), r[7].data_ptr<int64_t>(),
      r[8].data_ptr<int64_t>(), r[9].data_ptr<int64_t>(), output,
      h, vocabulary, l, t, m, r[7].numel(), r[8].numel(), control);
}

struct PlannerFullContext {
  std::shared_ptr<PlannerSemanticContext> semantic;
  std::shared_ptr<SignedMarginalWorkspace> signed_marginal;
  pybind11::object dictionary_owner;
  PlannerViterbiContext* dictionary = nullptr;
  std::vector<torch::Tensor> output;
  std::vector<const void*> addresses;
  std::vector<int64_t> sizes;
  std::vector<std::vector<int64_t>> shapes;
  torch::Tensor source_offsets, source_apps, group_offsets, group_apps;
  shared_chain::ApplicationView<int32_t> applications{};
  int chain_blocks = 0;
  int mode = 0;
};
constexpr const char* kPlannerFullContext = "dconstrain._core.planner_full.v1";

pybind11::object make_planner_full_context(
    pybind11::capsule bridge, torch::Tensor probabilities, int mode) {
  check_double(probabilities, "full probabilities");
  // Explicit capability bits: alpha=1, beta=2, marginals=4, witness=8.
  TORCH_CHECK(mode == 2 || mode == 3 || mode == 7 || mode == 11 || mode == 15,
      "unmapped native full operator requirements");
  TORCH_CHECK(probabilities.dim() == 2, "full probability geometry");
  const int64_t h = probabilities.size(0);
  auto normals = torch::empty({h}, probabilities.options().dtype(torch::kFloat32));
  auto invalid = torch::empty({h}, probabilities.options().dtype(torch::kInt32));
  auto tokens = torch::empty({h}, probabilities.options().dtype(torch::kInt64));
  auto status = torch::empty({}, probabilities.options().dtype(torch::kInt32));
  auto owner = make_planner_numerical_context(bridge, probabilities, normals, invalid, tokens, status, mode);
  if (owner.is_none()) return owner;
  auto* dictionary = static_cast<PlannerViterbiContext*>(PyCapsule_GetPointer(owner.ptr(), kPlannerViterbiContext));
  const c10::cuda::CUDAGuard guard(probabilities.device());
  const int64_t c = dictionary->view.cell_count, g = dictionary->view.group_count;
  const int64_t k = dictionary->view.packed_class_count;
  if (!cooperative_launch_properties(probabilities.get_device()).supported) return pybind11::none();
  auto context = std::make_unique<PlannerFullContext>();
  context->dictionary_owner = std::move(owner); context->dictionary = dictionary; context->mode = mode;
  context->chain_blocks = shared_chain_blocks<false, shared_chain::ApplicationView<int32_t>>(c, probabilities.get_device());
  if (!context->chain_blocks) return pybind11::none();
  // The round probability input is not a BLOCK asset. Do not retain the first
  // sample's HxV matrix just to keep dictionary/workspace ownership alive.
  dictionary->inputs[0] = torch::Tensor();
  const auto empty = [&](std::initializer_list<int64_t> shape) { return torch::empty(shape, probabilities.options()); };
  context->output = {empty({h, k}), empty({h, g}), empty({mode & 1 ? h + 1 : 0, c}),
      empty({h + 1, c}), empty({mode & 4 ? h : 0, g}), empty({}), empty({}),
      tokens, status, empty({mode & 4 ? h : 0, 2}),
      torch::empty({mode & 4 ? h : 0, 2}, probabilities.options().dtype(torch::kInt64))};
  const int64_t a = dictionary->view.application_count;
  const auto ints = probabilities.options().dtype(torch::kInt32);
  context->source_offsets = torch::empty({c + 1}, ints);
  context->source_apps = torch::empty({a}, ints);
  context->group_offsets = torch::empty({mode & 4 ? g + 1 : 0}, ints);
  context->group_apps = torch::empty({mode & 4 ? a : 0}, ints);
  const auto stream = at::cuda::getCurrentCUDAStream(probabilities.get_device()).stream();
  FaDecodePlannerDeviceViewV1 view{};
  TORCH_CHECK(WaitPlannerView(dictionary->bridge,
      reinterpret_cast<uintptr_t>(stream), &view) == 5, "full CSR setup ticket is not live");
  PlannerConsumptionGuard consumption(dictionary->bridge, stream);
  const auto& d = dictionary->dictionary;
  auto* valid = dictionary->work[11].data_ptr<int32_t>();
  C10_CUDA_CHECK(fa_decode::solver::BuildStableApplicationCsr(d.sources, a, c,
      context->source_offsets.data_ptr<int32_t>(), context->source_apps.data_ptr<int32_t>(),
      valid, dictionary->csr.view, stream));
  if (mode & 4) C10_CUDA_CHECK(fa_decode::solver::BuildStableApplicationCsr(d.groups, a, g,
      context->group_offsets.data_ptr<int32_t>(), context->group_apps.data_ptr<int32_t>(),
      valid, dictionary->csr.view, stream));
  context->applications = {d.sources, d.targets, d.groups,
      context->source_offsets.data_ptr<int32_t>(), dictionary->work[1].data_ptr<int32_t>(),
      context->group_offsets.data_ptr<int32_t>(), context->source_apps.data_ptr<int32_t>(),
      dictionary->application_permutation.data_ptr<int32_t>(), context->group_apps.data_ptr<int32_t>(),
      d.terminal, c, g, a, d.start_cell};
  TORCH_CHECK(consumption.Finish() == 5, "full CSR setup consumption failed");
  for (const auto& tensor : context->output) {
    context->addresses.push_back(tensor.data_ptr()); context->sizes.push_back(tensor.numel());
    context->shapes.push_back(tensor.sizes().vec());
  }
  auto output = context->output; // BLOCK setup only; publication never occurs in the planner worker.
  auto capsule = pybind11::capsule(context.release(), kPlannerFullContext, [](PyObject* object) {
    delete static_cast<PlannerFullContext*>(PyCapsule_GetPointer(object, kPlannerFullContext));
  });
  return pybind11::make_tuple(capsule, output);
}

void run_planner_full_impl(pybind11::capsule capsule, torch::Tensor probabilities, torch::Tensor current,
    torch::Tensor tape = {}, int64_t mask = -1, int64_t del = -1, int64_t split = -1,
    int64_t argument_begin = -1, bool scalar_guard = true,
    c10::optional<torch::Tensor> round_control = c10::nullopt) {
  auto* context = static_cast<PlannerFullContext*>(PyCapsule_GetPointer(capsule.ptr(), kPlannerFullContext));
  TORCH_CHECK(context && context->dictionary && context->dictionary->bridge, "full context owner missing");
  auto* dictionary = context->dictionary;
  const auto& old = dictionary->view;
  const auto& out = context->output;
  const auto& w = dictionary->work;
  const auto& in = dictionary->inputs;
  TORCH_CHECK(!round_control.has_value() || !context->signed_marginal || context->signed_marginal->guarded_scan,
              "semantic Full needs original signed-scan guard before admission");
  const auto* control = checked_round_control(round_control, {probabilities, current});
  if (round_control.has_value()) for (const auto& value : out) checked_round_control(round_control, {value});
  check_double(probabilities, "full probabilities"); check_int64(current, "full current tokens");
  TORCH_CHECK(probabilities.dim() == 2 && probabilities.size(0) == old.horizon &&
      probabilities.size(1) == dictionary->vocabulary && current.dim() == 1 &&
      current.numel() == old.horizon && current.device() == probabilities.device() &&
      probabilities.device() == out[0].device(), "full round geometry/device changed");
  for (const auto& value : {probabilities, current})
    TORCH_CHECK(value.storage_offset() * value.element_size() + value.nbytes() <= value.storage().nbytes(),
        "full input storage changed");
  for (size_t i = 0; i < out.size(); ++i) {
    const auto& value = out[i];
    TORCH_CHECK(value.is_contiguous() && value.numel() == context->sizes[i] &&
        value.sizes() == at::IntArrayRef(context->shapes[i]) &&
        value.scalar_type() == (i == 7 || i == 10 ? torch::kInt64 : i == 8 ? torch::kInt32 : torch::kFloat64) &&
        value.device() == probabilities.device() &&
        value.data_ptr() == context->addresses[i] && value.storage_offset() * value.element_size() +
        value.nbytes() <= value.storage().nbytes(), "full output storage changed");
    const auto p = reinterpret_cast<uintptr_t>(value.data_ptr());
    const auto q = reinterpret_cast<uintptr_t>(probabilities.data_ptr());
    const auto r = reinterpret_cast<uintptr_t>(current.data_ptr());
    TORCH_CHECK(!value.numel() || ((p + value.nbytes() <= q || p >= q + probabilities.nbytes()) &&
        (p + value.nbytes() <= r || p >= r + current.nbytes())), "full input/output alias");
  }
  if (context->signed_marginal)
    validate_signed_round_inputs(*context->signed_marginal, tape, probabilities, current, control);
  const c10::cuda::CUDAGuard guard(probabilities.device());
  const auto stream = at::cuda::getCurrentCUDAStream(probabilities.get_device()).stream();
  FaDecodePlannerDeviceViewV1 now{};
  const int status = WaitPlannerView(dictionary->bridge, reinterpret_cast<uintptr_t>(stream), &now);
  TORCH_CHECK(status == 5, "full planner ticket stale/canceled: ", status);
  PlannerConsumptionGuard consumption(dictionary->bridge, stream);
  TORCH_CHECK(now.device_address == old.device_address && now.input_bytes == old.input_bytes &&
      now.horizon == old.horizon && now.cell_count == old.cell_count && now.start_cell == old.start_cell &&
      now.application_count == old.application_count && now.group_count == old.group_count &&
      now.packed_class_count == old.packed_class_count && now.token_id_count == old.token_id_count &&
      now.token_ids_offset == old.token_ids_offset && now.token_class_ids_offset == old.token_class_ids_offset &&
      now.packed_rows_offset == old.packed_rows_offset && now.terminal_offset == old.terminal_offset &&
      now.predicate_count == old.predicate_count && now.group_predicate_ids_offset == old.group_predicate_ids_offset &&
      now.application_sources_offset == old.application_sources_offset &&
      now.application_targets_offset == old.application_targets_offset && now.application_groups_offset == old.application_groups_offset &&
      now.sampling_group_offsets == old.sampling_group_offsets &&
      now.sampling_group_labels_offset == old.sampling_group_labels_offset &&
      now.sampling_global_labels_offset == old.sampling_global_labels_offset &&
      now.sampling_group_origins_offset == old.sampling_group_origins_offset &&
      now.sampling_public_group_count == old.sampling_public_group_count &&
      now.sampling_edge_label_count == old.sampling_edge_label_count &&
      now.sampling_label_count == old.sampling_label_count && now.sampling_index_bytes == old.sampling_index_bytes,
      "full native descriptor changed");
  const int64_t h = old.horizon, c = old.cell_count, k = old.packed_class_count, g = old.group_count;
  const bool alpha = context->mode & 1, marginal = context->mode & 4, witness = context->mode & 8;
  TORCH_CHECK(tape.defined() == bool(context->semantic), "full semantic objective changed within BLOCK");
  PlannerSemanticRound semantic;
  if (tape.defined()) semantic = launch_planner_semantic_prefix(
      dictionary, *context->semantic, context->signed_marginal.get(),
      tape, probabilities, current, mask, del, split, argument_begin, scalar_guard, stream, control);
  const auto* round_valid = semantic.valid ? semantic.valid : w[11].data_ptr<int32_t>();
  const auto* execution_control = semantic.execution_control ? semantic.execution_control : control;
  validate_full_probabilities_kernel<<<h, kThreads, 0, stream>>>(probabilities.data_ptr<double>(),
      current.data_ptr<int64_t>(), in[2].data_ptr<int32_t>(), dictionary->vocabulary, execution_control);
  full_class_sums_kernel<<<dim3(k, h), kThreads, 0, stream>>>(probabilities.data_ptr<double>(),
      dictionary->dictionary.tokens, w[0].data_ptr<int32_t>(), w[3].data_ptr<int32_t>(),
      out[0].data_ptr<double>(), round_valid, in[2].data_ptr<int32_t>(), dictionary->vocabulary, k, execution_control);
  full_group_sums_kernel<<<(h * g + 7) / 8, kThreads, 0, stream>>>(
      reinterpret_cast<uint32_t*>(w[17].data_ptr<int32_t>()), out[0].data_ptr<double>(), out[1].data_ptr<double>(), h, g, k, execution_control);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  launch_shared_chain<false>(context->applications, out[1].data_ptr<double>(),
      round_valid, in[2].data_ptr<int32_t>(), out[2].data_ptr<double>(),
      out[3].data_ptr<double>(), nullptr, h, alpha, true, context->chain_blocks, stream, execution_control);
  if (marginal) shared_chain::GroupFactors<false><<<(h * g + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
      context->applications, shared_chain::GlobalPrefix{out[2].data_ptr<double>(), c},
      out[3].data_ptr<double>(), round_valid, in[2].data_ptr<int32_t>(),
      out[4].data_ptr<double>(), h, execution_control);
  if (witness) {
    map_class_maxima_tiled_kernel<double><<<dim3((k + 7) / 8, h), kThreads, 0, stream>>>(
        probabilities.data_ptr<double>(), dictionary->dictionary.tokens, w[0].data_ptr<int32_t>(), w[3].data_ptr<int32_t>(),
        w[7].data_ptr<double>(), w[8].data_ptr<int64_t>(), round_valid, dictionary->vocabulary, k, control);
    map_group_maxima_kernel<<<(h * g + 7) / 8, kThreads, 0, stream>>>(
        reinterpret_cast<uint32_t*>(w[17].data_ptr<int32_t>()), w[7].data_ptr<double>(), w[8].data_ptr<int64_t>(),
        w[9].data_ptr<double>(), w[10].data_ptr<int64_t>(), round_valid, in[2].data_ptr<int32_t>(),
        in[1].data_ptr<float>(), w[12].data_ptr<bool>(), h, g, k, false, control);
    probability_maxima_to_logs_kernel<<<(h * g + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        w[9].data_ptr<double>(), h * g, execution_control);
    int sort_count = 1; while (sort_count < c) sort_count <<= 1;
    if (semantic.scalar) launch_planner_scalar_witness(dictionary, semantic, probabilities, tape,
        w[9].data_ptr<double>(), w[10].data_ptr<int64_t>(), out[8].data_ptr<int32_t>(), out[7].data_ptr<int64_t>(),
        true, stream, control);
    else if (semantic.control) launch_persistent_log_viterbi<true, shared_chain::BranchCutObjective>(stream,
        w[13].data_ptr<double>(), w[14].data_ptr<int64_t>(), w[15].data_ptr<int64_t>(), w[16].data_ptr<int64_t>(),
        w[9].data_ptr<double>(), w[10].data_ptr<int64_t>(), w[4].data_ptr<int32_t>(), w[5].data_ptr<int32_t>(),
        w[6].data_ptr<int32_t>(), w[1].data_ptr<int32_t>(), dictionary->dictionary.terminal,
        w[12].data_ptr<bool>(), out[8].data_ptr<int32_t>(), out[7].data_ptr<int64_t>(),
        old.start_cell, h, c, g, old.application_count, dictionary->vocabulary, sort_count,
        round_valid, semantic.objective, semantic.control, control);
    else launch_persistent_log_viterbi<true>(stream,
        w[13].data_ptr<double>(), w[14].data_ptr<int64_t>(), w[15].data_ptr<int64_t>(), w[16].data_ptr<int64_t>(),
        w[9].data_ptr<double>(), w[10].data_ptr<int64_t>(), w[4].data_ptr<int32_t>(), w[5].data_ptr<int32_t>(),
        w[6].data_ptr<int32_t>(), w[1].data_ptr<int32_t>(), dictionary->dictionary.terminal,
        w[12].data_ptr<bool>(), out[8].data_ptr<int32_t>(), out[7].data_ptr<int64_t>(),
        old.start_cell, h, c, g, old.application_count, dictionary->vocabulary, sort_count,
        w[11].data_ptr<int32_t>(), {}, nullptr, control);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  finish_full_partition_kernel<<<1, kThreads, 0, stream>>>(out[2].data_ptr<double>(), out[3].data_ptr<double>(),
      dictionary->dictionary.terminal, w[11].data_ptr<int32_t>(), in[2].data_ptr<int32_t>(),
      out[5].data_ptr<double>(), out[6].data_ptr<double>(), out[8].data_ptr<int32_t>(), out[7].data_ptr<int64_t>(),
      h, c, old.start_cell, alpha, witness, execution_control);
  if (marginal && context->signed_marginal) {
    launch_signed_queries(*context->signed_marginal,
        FullQuery{out[8].data_ptr<int32_t>(), out[7].data_ptr<int64_t>(), current.data_ptr<int64_t>(),
            out[10].data_ptr<int64_t>()}, probabilities, out[4].data_ptr<double>(), out[8].data_ptr<int32_t>(),
        out[5].data_ptr<double>(), out[9].data_ptr<double>(), g, control, stream);
  } else if (marginal) shared_chain::MarginalQueries<false><<<dim3(h, 2), kThreads, 0, stream>>>(
      FullQuery{out[8].data_ptr<int32_t>(), out[7].data_ptr<int64_t>(), current.data_ptr<int64_t>(),
          out[10].data_ptr<int64_t>()}, FullMembership{dictionary->dictionary},
      shared_chain::PartitionNormalizer{out[5].data_ptr<double>()}, probabilities.data_ptr<double>(),
      out[4].data_ptr<double>(), out[9].data_ptr<double>(), dictionary->vocabulary, g, control);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(consumption.Finish() == 5, "full round consumption failed");
}

void run_planner_full_into(pybind11::capsule capsule, torch::Tensor probabilities, torch::Tensor current) {
  run_planner_full_impl(capsule, probabilities, current);
}

void run_prepared_planner_full_into(pybind11::capsule capsule, torch::Tensor probabilities,
    torch::Tensor current, torch::Tensor control) {
  run_planner_full_impl(capsule, probabilities, current, {}, -1, -1, -1, -1, true, control);
}

void run_planner_semantic_full_into(pybind11::capsule capsule, torch::Tensor probabilities,
    torch::Tensor current, torch::Tensor tape, int64_t mask, int64_t del, int64_t split,
    int64_t argument_begin, bool scalar_guard) {
  run_planner_full_impl(capsule, probabilities, current, tape, mask, del, split, argument_begin, scalar_guard);
}

void run_prepared_planner_semantic_full_into(pybind11::capsule capsule, torch::Tensor probabilities,
    torch::Tensor current, torch::Tensor tape, int64_t mask, int64_t del, int64_t split,
    int64_t argument_begin, bool scalar_guard, torch::Tensor control) {
  run_planner_full_impl(capsule, probabilities, current, tape, mask, del, split, argument_begin, scalar_guard, control);
}

// Torch 2.9.1 single-sample CUDA multinomial uses an exponential race.
// The sequence number is the *original* TensorIterator element index, not a
// compacted nonzero index. Exclusions therefore keep their original slots.
// This component accepts ordered edge/label and label/token CSR; it neither
// invents a new categorical distribution nor materializes a Python executor.
namespace {




__device__ void ordered_pair_max(double value, int64_t index, double* best, int64_t* selected) {
  if (value > *best || (value == *best && (*selected < 0 || index < *selected))) {
    *best = value; *selected = index;
  }
}

__device__ void ordered_block_max(double* values, int64_t* indices) {
  __syncthreads();
  for (int step = 128; step; step /= 2) {
    if (threadIdx.x < step && indices[threadIdx.x + step] >= 0)
      ordered_pair_max(values[threadIdx.x + step], indices[threadIdx.x + step],
                       values + threadIdx.x, indices + threadIdx.x);
    __syncthreads();
  }
}


template <typename Weights>
__device__ int64_t ordered_parallel_draw_291(
    cg::grid_group grid, const Weights& weights, int64_t count,
    uint64_t seed, uint64_t base, uint64_t* consumed, bool greedy,
    bool logarithmic, int grid_limit, double* shared_values, int64_t* shared_indices,
    double* partial_values, int64_t* partial_indices, int* flags) {
  const int64_t tid = grid.thread_rank(), threads = grid.size();
  if (tid == 0) flags[0] = 0;
  grid.sync();
  double best = -INFINITY;
  int64_t selected = -1;
  for (int64_t index = tid; index < count; index += threads) {
    const double value = weights[index];
    if (logarithmic ? (isnan(value) || value == INFINITY) :
        (!isfinite(value) || value < 0.0)) atomicExch(flags, 1);
    ordered_pair_max(value, index, &best, &selected);
  }
  shared_values[threadIdx.x] = best; shared_indices[threadIdx.x] = selected;
  ordered_block_max(shared_values, shared_indices);
  if (threadIdx.x == 0) {
    partial_values[blockIdx.x] = shared_values[0];
    partial_indices[blockIdx.x] = shared_indices[0];
  }
  grid.sync();
  if (tid == 0) {
    best = -INFINITY; selected = -1;
    for (int i = 0; i < gridDim.x; ++i)
      if (partial_indices[i] >= 0)
        ordered_pair_max(partial_values[i], partial_indices[i], &best, &selected);
    if (flags[0] || (logarithmic ? !isfinite(best) : !(best > 0.0)))
      flags[1] = flags[0] ? -3 : -1;
    partial_values[0] = best; partial_indices[0] = selected;
  }
  grid.sync();
  if (flags[1] || greedy) return flags[1] ? -1 : partial_indices[0];
  const double maximum = partial_values[0];
  const uint64_t offset = base + *consumed;
  const int64_t virtual_grid = min((count + 255) / 256, static_cast<int64_t>(grid_limit));
  const int64_t virtual_stride = virtual_grid * 256;
  best = -INFINITY; selected = -1;
  // Reproduce the original TensorIterator virtual thread. Initialize Philox
  // once per virtual thread, use BOTH double2 components, then advance that
  // same state. Physical cooperative geometry may be smaller than Torch's
  // non-cooperative grid; it never changes index -> subsequence/offset.
  for (int64_t virtual_tid = tid; virtual_tid < min(count, virtual_stride); virtual_tid += threads) {
    curandStatePhilox4_32_10_t state;
    curand_init(seed, virtual_tid, offset, &state);
    for (int64_t index = virtual_tid; index < count; index += virtual_stride * 2) {
      const double2 uniforms = curand_uniform2_double(&state);
      double value = logarithmic ? exp(weights[index] - maximum) : weights[index];
      value /= at::transformation::exponential<double>(uniforms.x, 1.0);
      ordered_pair_max(value, index, &best, &selected);
      if (index + virtual_stride < count) {
        const int64_t second = index + virtual_stride;
        value = logarithmic ? exp(weights[second] - maximum) : weights[second];
        value /= at::transformation::exponential<double>(uniforms.y, 1.0);
        ordered_pair_max(value, second, &best, &selected);
      }
    }
  }
  shared_values[threadIdx.x] = best; shared_indices[threadIdx.x] = selected;
  ordered_block_max(shared_values, shared_indices);
  // No CTA overwrites partial_values[0] before all CTAs have read maximum.
  grid.sync();
  if (threadIdx.x == 0) {
    partial_values[blockIdx.x] = shared_values[0]; partial_indices[blockIdx.x] = shared_indices[0];
  }
  grid.sync();
  if (tid == 0) {
    best = -INFINITY; selected = -1;
    for (int i = 0; i < gridDim.x; ++i)
      if (partial_indices[i] >= 0)
        ordered_pair_max(partial_values[i], partial_indices[i], &best, &selected);
    partial_indices[0] = selected;
    *consumed += ((count - 1) / (2 * virtual_stride) + 1) * 4;
  }
  grid.sync();
  return partial_indices[0];
}


// SCHEMA-only original label membership, copied once under an active native
// lease. This owner deliberately retains neither a request bridge nor a
// ticket's dynamic arrays. The model runtime, not a process-global map, owns it.
struct OrderedSchemaDevice291 {
  const uint32_t *ordinary, *members, *exclusions, *specials;
  const int64_t *member_offsets, *member_ids, *exclusion_offsets, *exclusion_ids;
  int64_t ordinary_count, member_count, exclusion_count, special_count;
  int64_t membership_count, ordinary_labels, exclusion_sets;
};
struct OrderedExclusionOwner291 {
  torch::Tensor positions, offsets;
};
struct OrderedSchemaContext291 {
  uint64_t identity = 0;
  std::array<uint64_t, 8> counts{};
  std::vector<torch::Tensor> columns;
  std::shared_ptr<OrderedExclusionOwner291> exclusions;
  OrderedSchemaDevice291 view{};
};
constexpr const char* kOrderedSchema291 = "dconstrain._core.ordered_sampling_schema.v1";

// SERVICE data only. Weak entries cannot retain VRAM after the last schema
// closes. A monotonic native allocation ID prevents pointer-reuse/ABA hits;
// device ordinal is part of the key. No request/ticket is retained here.
std::shared_ptr<OrderedExclusionOwner291> shared_exclusions_291(
    const FaDecodePlannerSamplingSchemaV1& raw, const torch::Tensor& anchor) {
  static std::mutex mutex;
  static std::map<std::pair<uint64_t, int>, std::weak_ptr<OrderedExclusionOwner291>> owners;
  std::lock_guard<std::mutex> lock(mutex);
  for (auto it = owners.begin(); it != owners.end();) {
    if (it->second.expired()) it = owners.erase(it); else ++it;
  }
  const auto key = std::make_pair(raw.exclusion_identity, anchor.get_device());
  auto found = owners.find(key);
  auto owner = raw.exclusion_identity && found != owners.end() ? found->second.lock() : nullptr;
  if (!owner) {
    owner = std::make_shared<OrderedExclusionOwner291>();
    for (const auto i : {2, 6}) {
      const auto dtype = i == 2 ? torch::kUInt32 : torch::kInt64;
      auto tensor = torch::empty({static_cast<int64_t>(raw.counts[i])}, anchor.options().dtype(dtype));
      if (raw.counts[i]) {
        auto host = torch::from_blob(reinterpret_cast<void*>(raw.addresses[i]),
            {static_cast<int64_t>(raw.counts[i])}, torch::TensorOptions().dtype(dtype).device(torch::kCPU));
        tensor.copy_(host, false);  // Existing setup boundary, not a hot-path synchronization.
      }
      (i == 2 ? owner->positions : owner->offsets) = std::move(tensor);
    }
    if (raw.exclusion_identity) owners[key] = owner;
  }
  TORCH_CHECK(owner->positions.numel() == static_cast<int64_t>(raw.counts[2]) &&
      owner->offsets.numel() == static_cast<int64_t>(raw.counts[6]), "shared exclusion dictionary geometry changed");
  const auto stream = at::cuda::getCurrentCUDAStream(anchor.get_device());
  if (owner->positions.numel())
    c10::cuda::CUDACachingAllocator::recordStream(owner->positions.storage().data_ptr(), stream);
  if (owner->offsets.numel())
    c10::cuda::CUDACachingAllocator::recordStream(owner->offsets.storage().data_ptr(), stream);
  return owner;
}

FaDecodePlannerDmaBridgeV1* ordered_bridge_291(const py::capsule& capsule) {
  auto* bridge = static_cast<FaDecodePlannerDmaBridgeV1*>(
      PyCapsule_GetPointer(capsule.ptr(), FA_DECODE_PLANNER_DMA_BRIDGE_CAPSULE));
  TORCH_CHECK(bridge && bridge->abi_version == FA_DECODE_PLANNER_DMA_BRIDGE_ABI &&
      bridge->context && bridge->wait_on_stream && bridge->record_consumption &&
      bridge->abort_consumption && bridge->sampling_schema, "ordered sampling bridge ABI mismatch");
  return bridge;
}

py::capsule make_planner_sampling_schema_291(const py::capsule& capsule, torch::Tensor device_anchor) {
  check_cuda_contiguous(device_anchor, "sampling schema device");
  auto* bridge = ordered_bridge_291(capsule);
  c10::cuda::CUDAGuard guard(device_anchor.device());
  const auto stream = at::cuda::getCurrentCUDAStream(device_anchor.get_device()).stream();
  FaDecodePlannerDeviceViewV1 view{};
  const int status = WaitPlannerView(bridge, reinterpret_cast<uintptr_t>(stream), &view);
  TORCH_CHECK(status == 5, "sampling schema ticket is not live: ", status);
  PlannerConsumptionGuard consumption(bridge, stream);
  FaDecodePlannerSamplingSchemaV1 raw{};
  TORCH_CHECK(bridge->sampling_schema(bridge->context, &raw) == 5 && raw.identity &&
      raw.counts[4] && raw.counts[6] && raw.counts[5] == raw.counts[7],
      "native snapshot has no original sampling rows");
  auto c = std::make_unique<OrderedSchemaContext291>();
  c->identity = raw.identity;
  for (int i = 0; i < 8; ++i) {
    const uint64_t width = i < 4 ? 4 : 8;
    TORCH_CHECK(raw.counts[i] <= INT64_MAX / width && (!raw.counts[i] || raw.addresses[i]),
        "invalid sampling schema span");
  }
  c->exclusions = shared_exclusions_291(raw, device_anchor);
  for (int i = 0; i < 8; ++i) {
    const auto type = i < 4 ? torch::kUInt32 : torch::kInt64;
    const uint64_t width = i < 4 ? 4 : 8;
    TORCH_CHECK(raw.counts[i] <= INT64_MAX / width && (!raw.counts[i] || raw.addresses[i]),
        "invalid sampling schema span");
    c->counts[i] = raw.counts[i];
    if (i == 2 || i == 6) {
      c->columns.push_back(i == 2 ? c->exclusions->positions : c->exclusions->offsets);
      continue;
    }
    auto tensor = torch::empty({static_cast<int64_t>(raw.counts[i])}, device_anchor.options().dtype(type));
    if (raw.counts[i]) {
      // Setup only. Synchronous ownership transfer allows release of the
      // borrowed CPU spans; no Python bytes/NumPy or sample payload is cached.
      auto host = torch::from_blob(reinterpret_cast<void*>(raw.addresses[i]),
          {static_cast<int64_t>(raw.counts[i])}, torch::TensorOptions().dtype(type).device(torch::kCPU));
      tensor.copy_(host, false);
    }
    c->columns.push_back(std::move(tensor));
  }
  const auto& a = c->columns;
  c->view = {a[0].data_ptr<uint32_t>(), a[1].data_ptr<uint32_t>(), a[2].data_ptr<uint32_t>(),
      a[3].data_ptr<uint32_t>(), a[4].data_ptr<int64_t>(), a[5].data_ptr<int64_t>(),
      a[6].data_ptr<int64_t>(), a[7].data_ptr<int64_t>(),
      a[0].numel(), a[1].numel(), a[2].numel(), a[3].numel(),
      a[4].numel() - 1, a[5].numel(), a[6].numel() - 1};
  TORCH_CHECK(consumption.Finish() == 5, "sampling schema consumption failed");
  return py::capsule(c.release(), kOrderedSchema291, [](PyObject* object) {
    delete static_cast<OrderedSchemaContext291*>(PyCapsule_GetPointer(object, kOrderedSchema291));
  });
}

// Explicit allocation census only. No synchronization, tensor publication,
// request hook or sampling invocation calls this function.
py::tuple planner_sampling_schema_storage_291(const py::capsule& capsule) {
  auto* c = static_cast<OrderedSchemaContext291*>(PyCapsule_GetPointer(capsule.ptr(), kOrderedSchema291));
  TORCH_CHECK(c && c->exclusions, "invalid sampling schema owner");
  return py::make_tuple(reinterpret_cast<uintptr_t>(c->view.exclusions),
      reinterpret_cast<uintptr_t>(c->view.exclusion_offsets),
      c->exclusions->positions.nbytes() + c->exclusions->offsets.nbytes());
}

// First-unsafe BLOCK setup only. Borrow the live ticket's existing typed
// namespaces and the immutable schema recipes; never round-trip topology,
// classifier tables or applications through Python. This is on the caller,
// not the allocation-free planner worker. Numeric owners remain lazy.
// Metadata belongs to the same native BLOCK budget as its numerical owner.
// An independent legacy 16 MiB ceiling rejected large schemas after the
// planner and structural workspace had already been successfully admitted.
// The publishing owner still checks their combined resident footprint.
constexpr uint64_t kWeightedMetadataWords = kNativeLayoutMaxBytes / sizeof(int64_t);

bool weighted_metadata_live(FaDecodePlannerDmaBridgeV1* bridge,
    const FaDecodePlannerDeviceViewV1& view, FaDecodePlannerWeightedMetadataV1* raw) {
  TORCH_CHECK(bridge->weighted_metadata &&
      bridge->weighted_metadata(bridge->context, raw) == 5,
      "weighted metadata lost its live ticket lease");
  if (!raw->schema_identity) return false; // Explicit old-snapshot capability fallback.
  TORCH_CHECK(raw->cells == view.cell_count && raw->start == view.start_cell &&
      raw->horizon == view.horizon && raw->label_count == view.sampling_label_count &&
      raw->public_group_count == view.sampling_public_group_count &&
      raw->cells > 0 && raw->start < raw->cells && raw->active_core_count <= raw->core_count &&
      raw->counts[7] == raw->core_count && raw->counts[8] == raw->edge_count + 1 &&
      raw->core_offsets && raw->edge_offsets &&
      raw->label_epoch && raw->label_to_compact && raw->label_stamps &&
      (!raw->active_core_count || raw->active_cores) &&
      (!raw->label_count || raw->active_labels) &&
      (!raw->ordinary_count || raw->ordinary_tokens) &&
      (!raw->special_count || raw->special_tokens), "weighted metadata BLOCK identity mismatch");
  for (unsigned i = 0; i < FA_DECODE_WEIGHTED_SCHEMA_COLUMNS; ++i)
    TORCH_CHECK(raw->counts[i] <= INT64_MAX / 8 && (!raw->counts[i] || raw->addresses[i]),
        "weighted schema span is invalid");
  return true;
}

template <std::size_t N>
std::vector<torch::Tensor> weighted_ids(const std::array<std::vector<int64_t>, N>& columns, torch::Tensor anchor) {
  int64_t size = 0;
  for (const auto& c : columns) size += c.size();
  TORCH_CHECK(size <= kWeightedMetadataWords, "weighted metadata capacity changed");
  auto host = torch::empty({size}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true));
  auto backing = torch::empty({size}, anchor.options().dtype(torch::kInt64));
  int64_t offset = 0;
  for (const auto& c : columns) {
    if (!c.empty()) std::memcpy(host.data_ptr<int64_t>() + offset, c.data(), c.size() * 8);
    offset += c.size();
  }
  // One contiguous asynchronous ownership transfer. PyTorch's pinned allocator
  // records the copy's stream use before host goes out of scope; every returned
  // view retains the one BLOCK device backing, without per-column waits.
  backing.copy_(host, true);
  std::vector<torch::Tensor> result;
  offset = 0;
  for (const auto& c : columns) {
    result.push_back(backing.narrow(0, offset, c.size())); offset += c.size();
  }
  return result;
}

py::object make_planner_signed_recipe(const py::capsule& capsule, torch::Tensor anchor) {
  check_cuda_contiguous(anchor, "signed recipe device");
  auto* bridge = ordered_bridge_291(capsule);
  c10::cuda::CUDAGuard guard(anchor.device());
  const auto stream = at::cuda::getCurrentCUDAStream(anchor.get_device()).stream();
  FaDecodePlannerDeviceViewV1 view{};
  TORCH_CHECK(WaitPlannerView(bridge, reinterpret_cast<uintptr_t>(stream), &view) == 5,
      "signed recipe ticket is not live");
  PlannerConsumptionGuard consumption(bridge, stream);
  FaDecodePlannerWeightedMetadataV1 r{};
  if (!weighted_metadata_live(bridge, view, &r)) return py::none();
  std::vector<torch::Tensor> result;
  const bool admitted = [&] {
  py::gil_scoped_release release;
  std::array<const int64_t*, FA_DECODE_WEIGHTED_SCHEMA_COLUMNS> w{};
  for (unsigned i = 0; i < w.size(); ++i) w[i] = reinterpret_cast<const int64_t*>(r.addresses[i]);
  const auto project = [&](int64_t label) -> int64_t {
    if (label < 0 || r.label_stamps[label] != r.label_epoch) return -1;
    const auto local = r.label_to_compact[label];
    TORCH_CHECK(local >= 0 && static_cast<uint64_t>(local) < r.label_count && r.active_labels[local] == label,
        "signed recipe label epoch/identity mismatch");
    return local;
  };
  // Count retained rows/members before allocating any GPU owner. Keep term
  // order and stable membership accumulation order of the exact Full oracle.
  struct Row { int64_t row, begin, end; };
  if (r.counts[4] > kWeightedMetadataWords) return false;
  std::vector<std::pair<int64_t, int64_t>> ranges(r.counts[4], {-1, -1});
  std::vector<Row> rows;
  std::array<std::vector<int64_t>, 10> host;
  int64_t term_count = 0;
  for (uint64_t i = 0; i < r.counts[1]; ++i) {
    const auto a = project(w[1][i]), b = project(w[2][i]);
    if (a == b) continue;
    if (term_count >= static_cast<int64_t>(kWeightedMetadataWords / 2)) return false;
    auto& range = ranges[w[3][i]];
    if (range.first == -1) range.first = term_count;
    range.second = ++term_count;
    host[2].push_back(a + 1); host[3].push_back(b + 1);
  }
  for (uint64_t i = 0; i < r.counts[13]; ++i) {
    const auto row = w[13][i];
    if (ranges[row].first >= 0) rows.push_back({row, ranges[row].first, ranges[row].second});
  }
  uint64_t total = r.label_count + r.ordinary_count + 2 * static_cast<uint64_t>(term_count) + 3 * rows.size() + 1;
  if (total > kWeightedMetadataWords) return false;
  for (uint64_t i = 0; i < r.counts[0]; ++i) if (project(w[0][i]) >= 0) ++total;
  for (uint64_t i = 0; i < r.label_count; ++i)
    if (r.active_labels[i] >= static_cast<int64_t>(r.ordinary_label_count)) total += 2;
  for (const auto& row : rows) {
    const auto m = w[4][row.row];
    const uint64_t count = w[5][m + 1] - w[5][m];
    if (count > kWeightedMetadataWords || total > kWeightedMetadataWords - count) return false;
    total += count;
  }
  if (total > kWeightedMetadataWords) return false;
  if (r.label_count) host[0].assign(r.active_labels, r.active_labels + r.label_count);
  for (uint64_t i = 0; i < r.counts[0]; ++i) {
    const auto local = project(w[0][i]);
    if (local >= 0) host[1].push_back(local + 1);
  }
  host[5].push_back(0);
  for (const auto& row : rows) {
    host[4].push_back(row.begin); host[4].push_back(row.end);
    const auto m = w[4][row.row], lo = w[5][m], hi = w[5][m + 1];
    if (hi != lo) host[6].insert(host[6].end(), w[6] + lo, w[6] + hi);
    host[5].push_back(host[6].size());
  }
  host[7].reserve(r.ordinary_count);
  for (uint64_t i = 0; i < r.ordinary_count; ++i) host[7].push_back(r.ordinary_tokens[i]);
  for (uint64_t i = 0; i < r.label_count; ++i) {
    const auto global = r.active_labels[i];
    if (global < static_cast<int64_t>(r.ordinary_label_count)) continue;
    TORCH_CHECK(static_cast<uint64_t>(global) - r.ordinary_label_count < r.special_count,
        "signed recipe special label is outside schema");
    host[8].push_back(r.special_tokens[global - r.ordinary_label_count]); host[9].push_back(i + 1);
  }
  result = weighted_ids(host, anchor);
  result[4] = result[4].view({static_cast<int64_t>(rows.size()), 2});
  TORCH_CHECK(consumption.Finish() == 5, "signed recipe consumption failed");
  return true;
  }();
  if (!admitted) return py::none();
  return py::cast(std::move(result));
}

py::object make_planner_scalar_columns(const py::capsule& capsule, torch::Tensor schema_flags) {
  check_bool(schema_flags, "scalar schema flags");
  TORCH_CHECK(schema_flags.dim() == 2 && schema_flags.size(1) == 2, "scalar schema flag geometry");
  auto* bridge = ordered_bridge_291(capsule);
  const c10::cuda::CUDAGuard guard(schema_flags.device());
  const auto stream = at::cuda::getCurrentCUDAStream(schema_flags.get_device()).stream();
  FaDecodePlannerDeviceViewV1 view{};
  TORCH_CHECK(WaitPlannerView(bridge, reinterpret_cast<uintptr_t>(stream), &view) == 5,
      "scalar metadata ticket is not live");
  PlannerConsumptionGuard consumption(bridge, stream);
  FaDecodePlannerWeightedMetadataV1 r{};
  if (!weighted_metadata_live(bridge, view, &r)) return py::none();
  TORCH_CHECK(schema_flags.size(0) == static_cast<int64_t>(r.edge_offsets[r.core_count]),
      "scalar schema edge identity");
  std::array<std::vector<int64_t>, 1> projected;
  torch::Tensor result;
  if (r.public_group_count > kWeightedMetadataWords) return py::none();
  {
    py::gil_scoped_release release;
    projected[0].reserve(r.public_group_count);
    for (uint64_t i = 0; i < r.active_core_count; ++i) {
      const auto core = r.active_cores[i];
      TORCH_CHECK(core < r.core_count, "scalar active core identity");
      for (uint64_t e = r.edge_offsets[core]; e < r.edge_offsets[core + 1]; ++e) projected[0].push_back(e);
    }
    TORCH_CHECK(projected[0].size() == r.public_group_count, "scalar public edge identity");
    auto indices = weighted_ids(projected, schema_flags)[0];
    result = schema_flags.index_select(0, indices);
    TORCH_CHECK(consumption.Finish() == 5, "scalar metadata consumption failed");
  }
  return py::cast(result);
}

// Internal producer ownership, not a content hash or a cross-BLOCK cache.
// A caller cannot turn arbitrary GPU columns into native planner output by
// passing a bool. Keep the exact ticket and five TensorImpl/version pairs.
struct PlannerSemanticColumnsOwner {
  py::capsule ticket;
  FaDecodePlannerDmaBridgeV1* bridge;
  std::vector<torch::Tensor> columns;
  std::vector<int64_t> versions;
};
constexpr const char* kPlannerSemanticColumnsOwner = "dconstrain._core.planner_semantic_columns.v1";

py::object make_planner_semantic_columns(const py::capsule& capsule, torch::Tensor anchor,
    int64_t horizon, bool retain_owner = false) {
  check_cuda_contiguous(anchor, "semantic metadata device");
  auto* bridge = ordered_bridge_291(capsule);
  c10::cuda::CUDAGuard guard(anchor.device());
  const auto stream = at::cuda::getCurrentCUDAStream(anchor.get_device()).stream();
  FaDecodePlannerDeviceViewV1 view{};
  TORCH_CHECK(WaitPlannerView(bridge, reinterpret_cast<uintptr_t>(stream), &view) == 5,
      "semantic metadata ticket is not live");
  PlannerConsumptionGuard consumption(bridge, stream);
  if (view.semantic.groups) {
    const auto& sem = view.semantic;
    TORCH_CHECK(horizon == view.horizon && sem.groups == view.sampling_public_group_count,
        "warm semantic preparation geometry changed");
    const int64_t sizes[] = {6LL * sem.cores, int64_t(sem.groups) + 1, 2LL * sem.events, sem.events};
    std::vector<torch::Tensor> columns;
    for (unsigned i = 0; i < 4; ++i) {
      const uint64_t width = i == 1 ? 4 : 8;
      TORCH_CHECK(sem.columns[i] % width == 0 && sem.columns[i] <= view.input_bytes &&
          uint64_t(sizes[i]) <= (view.input_bytes - sem.columns[i]) / width, "warm semantic column span");
      columns.push_back(torch::from_blob(reinterpret_cast<void*>(view.device_address + sem.columns[i]),
          {sizes[i]}, anchor.options().dtype(i == 1 ? torch::kUInt32 : torch::kInt64)));
    }
    columns[0] = columns[0].view({sem.cores, 6}); columns[2] = columns[2].view({sem.events, 2});
    TORCH_CHECK(consumption.Finish() == 5, "warm semantic consumption failed");
    const uint64_t capacity = view.horizon * std::max<uint64_t>(1, sem.max_events);
    if (!retain_owner) return py::make_tuple(std::move(columns), view.cell_count, view.start_cell, capacity);
    auto owner = std::make_unique<PlannerSemanticColumnsOwner>(PlannerSemanticColumnsOwner{capsule, bridge, columns, {}});
    for (const auto& t : columns) owner->versions.push_back(t._version());
    py::capsule native(owner.release(), kPlannerSemanticColumnsOwner, [](PyObject* object) {
      delete static_cast<PlannerSemanticColumnsOwner*>(PyCapsule_GetPointer(object, kPlannerSemanticColumnsOwner));
    });
    return py::make_tuple(std::move(columns), view.cell_count, view.start_cell, capacity, std::move(native));
  }
  FaDecodePlannerWeightedMetadataV1 r{};
  if (!weighted_metadata_live(bridge, view, &r)) return py::none();
  std::vector<torch::Tensor> result;
  uint64_t capacity = 0;
  const bool admitted = [&] {
  py::gil_scoped_release release;
  TORCH_CHECK(horizon > 0 && static_cast<uint64_t>(horizon) == r.horizon,
      "semantic metadata horizon changed");
  const auto* choices = reinterpret_cast<const int64_t*>(r.addresses[7]);
  const auto* offsets = reinterpret_cast<const int64_t*>(r.addresses[8]);
  const auto* local = reinterpret_cast<const int64_t*>(r.addresses[9]);
  const auto* alternatives = reinterpret_cast<const int64_t*>(r.addresses[10]);
  const auto* depths = reinterpret_cast<const int64_t*>(r.addresses[11]);
  uint64_t groups = 0, events = 0, maximum = 0;
  for (uint64_t i = 0; i < r.active_core_count; ++i) {
    const auto core = r.active_cores[i];
    TORCH_CHECK(core < r.core_count && (!i || core > r.active_cores[i - 1]) &&
        r.core_offsets[core + 1] > r.core_offsets[core], "semantic active core identity changed");
    groups += r.edge_offsets[core + 1] - r.edge_offsets[core];
    for (uint64_t e = r.edge_offsets[core]; e < r.edge_offsets[core + 1]; ++e) {
      const uint64_t count = offsets[e + 1] - offsets[e];
      events += count; maximum = std::max(maximum, count);
    }
  }
  TORCH_CHECK(groups == r.public_group_count, "semantic public edge order changed");
  // Identical admission formula to the compatibility metadata builder.
  if (maximum > kWeightedMetadataWords || r.horizon > kWeightedMetadataWords / std::max<uint64_t>(1, maximum))
    return false;
  capacity = r.horizon * std::max<uint64_t>(1, maximum);
  if (groups > kWeightedMetadataWords || events > kWeightedMetadataWords ||
      6 * groups + 4 * events + 5 * capacity + 3 * r.horizon + r.cells + 16 > kWeightedMetadataWords)
    return false;
  std::array<std::vector<int64_t>, 5> host;
  host[0].reserve(groups * 3); host[1].reserve(groups + 1); host[1].push_back(0);
  host[2].reserve(events * 2); host[3].reserve(events); host[4].reserve(groups);
  int64_t occurrence_base = 0;
  for (uint64_t i = 0; i < r.active_core_count; ++i) {
    const auto core = r.active_cores[i];
    const int64_t source_base = r.core_offsets[core], source_count = r.core_offsets[core + 1] - source_base;
    const int64_t choice_count = choices[core];
    TORCH_CHECK(choice_count == 0 || source_count <= (INT64_MAX - occurrence_base) / choice_count,
        "semantic occurrence multiplicity overflow");
    for (uint64_t e = r.edge_offsets[core]; e < r.edge_offsets[core + 1]; ++e) {
      host[0].push_back(source_base);
      host[0].push_back(choice_count ? occurrence_base : 0); host[0].push_back(choice_count);
      host[4].push_back(source_count);
      for (int64_t j = offsets[e]; j < offsets[e + 1]; ++j) {
        host[2].push_back(local[j]); host[2].push_back(alternatives[j]); host[3].push_back(depths[j]);
      }
      host[1].push_back(host[3].size());
    }
    occurrence_base += source_count * choice_count;
  }
  uint64_t words = 0;
  for (const auto& column : host) {
    if (column.size() > kWeightedMetadataWords - words) return false;
    words += column.size();
  }
  result = weighted_ids(host, anchor);
  result[0] = result[0].view({static_cast<int64_t>(groups), 3});
  result[2] = result[2].view({static_cast<int64_t>(events), 2});
  TORCH_CHECK(consumption.Finish() == 5, "semantic metadata consumption failed");
  return true;
  }();
  if (!admitted) return py::none();
  if (retain_owner) {
    auto owner = std::make_unique<PlannerSemanticColumnsOwner>(PlannerSemanticColumnsOwner{capsule, bridge, result, {}});
    for (const auto& t : result) owner->versions.push_back(t._version());
    py::capsule native(owner.release(), kPlannerSemanticColumnsOwner, [](PyObject* object) {
      delete static_cast<PlannerSemanticColumnsOwner*>(PyCapsule_GetPointer(object, kPlannerSemanticColumnsOwner));
    });
    return py::make_tuple(std::move(result), r.cells, r.start, capacity, std::move(native));
  }
  return py::make_tuple(std::move(result), r.cells, r.start, capacity);
}

struct OrderedNativeMetadata291 {
  const int32_t *sources, *targets, *groups;
  NativeIndexColumn group_offsets, group_labels, global_labels;
  const uint32_t* group_origins;
  const uint8_t* terminal;
  int64_t cells, applications, groups_count, public_groups, labels_count, edge_labels, start;
};

// The compact application order is the original public order with invalid
// applications removed. Stable source CSR keeps ordered edge -> label exactly,
// but never expands a candidate's token membership or per-round probabilities.
__global__ void ordered_candidate_lengths_291(
    OrderedNativeMetadata291 m, const int32_t* apps, int64_t* lengths, int32_t* valid) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i <= m.applications) lengths[i] = 0;
  if (!valid[0]) return;
  // Validate the label column once, not again for every application.
  if (i < m.edge_labels && (m.group_labels[i] < 0 || m.group_labels[i] >= m.labels_count))
    atomicExch(valid, 0);
  if (i >= m.applications) return;
  const int32_t a = apps[i];
  const int32_t source = m.sources[a], target = m.targets[a], group = m.groups[a];
  if (source < 0 || source >= m.cells || target < 0 || target >= m.cells ||
      group < 0 || group >= m.groups_count) { atomicExch(valid, 0); return; }
  const int64_t g = m.group_origins[group];
  if (g >= m.public_groups) { atomicExch(valid, 0); return; }
  if (i && m.sources[apps[i - 1]] == source) {
    const int32_t previous = m.groups[apps[i - 1]];
    if (previous < 0 || previous >= m.groups_count || m.group_origins[previous] >= g) {
      atomicExch(valid, 0); return;
    }
  }
  const int64_t lo = m.group_offsets[g], hi = m.group_offsets[g + 1];
  if (lo < 0 || hi < lo || hi > m.edge_labels) { atomicExch(valid, 0); return; }
  // Host geometry bounds A and edge_labels by INT32_MAX; the complete
  // candidate sum therefore fits INT64 without a serial overflow scan.
  lengths[i] = hi - lo;
}

__global__ void ordered_candidate_boundaries_291(
    const int64_t* source_offsets, const int64_t* prefix, int64_t* offsets, int64_t cells) {
  const int64_t cell = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (cell <= cells) offsets[cell] = prefix[source_offsets[cell]];
}

struct OrderedNativeCandidates291 {
  OrderedNativeMetadata291 m;
  const int32_t* apps;
  const int64_t* prefix;
  const double *label_weights, *beta;
  int64_t position, begin;
  bool logarithmic;
  __device__ int64_t application_index(int64_t relative) const {
    const int64_t candidate = begin + relative;
    int64_t lo = 0, hi = m.applications;
    while (lo < hi) { const int64_t mid = lo + (hi - lo) / 2;
      if (prefix[mid + 1] <= candidate) lo = mid + 1; else hi = mid; }
    return lo;
  }
  __device__ int64_t label(int64_t relative) const {
    const int64_t i = application_index(relative);
    const int64_t g = m.group_origins[m.groups[apps[i]]];
    return m.group_labels[m.group_offsets[g] + begin + relative - prefix[i]];
  }
  __device__ int64_t target(int64_t relative) const {
    return m.targets[apps[application_index(relative)]];
  }
  __device__ double operator[](int64_t relative) const {
    const double l = label_weights[position * m.labels_count + label(relative)];
    const double b = beta[(position + 1) * m.cells + target(relative)];
    return logarithmic ? l + b : l * b;
  }
};

struct OrderedNativeMembers291 {
  const double* source;
  const uint32_t *tokens, *excluded;
  int64_t count = 0, excluded_count = 0, vocabulary = 0;
  bool logarithmic = false;
  __device__ double operator[](int64_t i) const {
    int64_t lo = 0, hi = excluded_count;
    while (lo < hi) { const int64_t mid = lo + (hi - lo) / 2;
      if (excluded[mid] < i) lo = mid + 1; else hi = mid; }
    if (lo < excluded_count && excluded[lo] == i) return logarithmic ? -INFINITY : 0.0;
    return tokens[i] < vocabulary ? source[tokens[i]] : NAN;
  }
};

__device__ bool ordered_members_291(OrderedSchemaDevice291 s, int64_t global,
    const double* source, int64_t vocabulary, bool logarithmic, OrderedNativeMembers291* out) {
  if (global < 0 || global >= s.ordinary_labels) return false;
  const int64_t membership = s.member_ids[global], exclusion = s.exclusion_ids[global];
  if (membership < -1 || membership >= s.membership_count || exclusion < -1 || exclusion >= s.exclusion_sets) return false;
  *out = {}; out->source = source; out->vocabulary = vocabulary; out->logarithmic = logarithmic;
  if (membership == -1) { out->tokens = s.ordinary; out->count = s.ordinary_count; }
  else {
    const auto lo = s.member_offsets[membership], hi = s.member_offsets[membership + 1];
    if (lo < 0 || hi < lo || hi > s.member_count) return false;
    if (hi != lo) out->tokens = s.members + lo;
    out->count = hi - lo;
  }
  if (exclusion >= 0) {
    const auto lo = s.exclusion_offsets[exclusion], hi = s.exclusion_offsets[exclusion + 1];
    if (lo < 0 || hi < lo || hi > s.exclusion_count) return false;
    if (hi != lo) out->excluded = s.exclusions + lo;
    out->excluded_count = hi - lo;
  }
  return out->count >= 0;
}

struct OrderedReductionView291 {
  const uint64_t *member_keys, *pair_keys;
  const int32_t *member_representatives, *pair_representatives, *unique_counts;
  const int32_t *label_members, *label_pairs;
  double *member_mass, *pair_mass;
  uint8_t* direct;
  int64_t capacity;
};

// The same membership can occur in many active labels. Pair keys also retain
// the exclusion ID: sharing a base does not erase an exclusion or multiplicity.
__global__ void ordered_reduction_keys_291(OrderedSchemaDevice291 s,
    NativeIndexColumn globals, int64_t labels, bool pair, uint64_t* keys,
    int32_t* ordinals, int32_t* valid) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= labels) return;
  const int64_t global = globals[i];
  uint64_t member = 0, excluded = 0;
  bool okay = global >= 0 && global < s.ordinary_labels + s.special_count;
  if (okay && global < s.ordinary_labels) {
    const int64_t m = s.member_ids[global], e = s.exclusion_ids[global];
    okay = m >= -1 && m < s.membership_count && e >= -1 && e < s.exclusion_sets;
    member = uint64_t(m + 1); excluded = uint64_t(e + 1);
  } else if (okay) {
    member = uint64_t(s.membership_count + 1);
    excluded = uint64_t(global - s.ordinary_labels);
  }
  if (!okay) atomicExch(valid, 0);
  keys[i] = okay ? (pair ? (member << 32) | excluded : member) : UINT64_MAX;
  ordinals[i] = static_cast<int32_t>(i);
}

__global__ void ordered_reduction_lookup_291(const uint64_t* keys,
    const uint64_t* unique, const int32_t* count, int32_t* output,
    int64_t labels, int32_t* valid) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= labels) return;
  int32_t lo = 0, hi = count[0];
  if (hi <= 0 || hi > labels) { atomicExch(valid, 0); output[i] = 0; return; }
  while (lo < hi) {
    const int32_t mid = lo + (hi - lo) / 2;
    if (unique[mid] < keys[i]) lo = mid + 1; else hi = mid;
  }
  if (lo == count[0] || unique[lo] != keys[i]) { atomicExch(valid, 0); output[i] = 0; }
  else output[i] = lo;
}

template <bool Logarithmic>
__global__ void ordered_unique_member_mass_291(OrderedSchemaDevice291 s,
    NativeIndexColumn globals, const double* source, const int32_t* valid, const int32_t* invalid,
    OrderedReductionView291 r, int64_t vocabulary, const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  __shared__ double work[256];
  const int64_t p = blockIdx.x;
  for (int64_t u = blockIdx.y; u < r.unique_counts[0]; u += gridDim.y) {
    const int64_t global = globals[r.member_representatives[u]];
    OrderedNativeMembers291 members{};
    double value = NAN;
    if (valid[0] && !invalid[p] && global >= s.ordinary_labels)
      value = Logarithmic ? -INFINITY : 0.0;  // Special labels use their scalar directly.
    else if (valid[0] && !invalid[p] && ordered_members_291(
        s, global, source + p * vocabulary, vocabulary, Logarithmic, &members)) {
      members.excluded_count = 0;
      value = fa_decode::solver::reduction::BlockMass<Logarithmic, 256>(members, members.count, work);
    }
    if (!threadIdx.x) r.member_mass[p * r.capacity + u] = value;
    __syncthreads();
  }
}

struct OrderedExcludedValues291 {
  OrderedNativeMembers291 members;
  __device__ double operator[](int64_t i) const {
    const int64_t position = members.excluded[i];
    // Membership order and duplicate token occurrences are retained. Repeated
    // exclusion positions, if present, remove that occurrence only once.
    if (position >= members.count || (i && members.excluded[i - 1] == position))
      return members.logarithmic ? -INFINITY : 0.0;
    const uint32_t token = members.tokens[position];
    return token < members.vocabulary ? members.source[token] : NAN;
  }
};

template <bool Logarithmic>
__global__ void ordered_unique_pair_mass_291(OrderedSchemaDevice291 s,
    NativeIndexColumn globals, const double* source, const int32_t* valid, const int32_t* invalid,
    OrderedReductionView291 r, int64_t vocabulary, const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  const int lane = threadIdx.x & 31;
  const int64_t p = blockIdx.x;
  for (int64_t u = int64_t(blockIdx.y) * 8 + threadIdx.x / 32;
       u < r.unique_counts[1]; u += int64_t(gridDim.y) * 8) {
    const int64_t label = r.pair_representatives[u], global = globals[label];
    double result = NAN;
    bool direct = false;
    OrderedNativeMembers291 members{};
    if (valid[0] && !invalid[p] && global >= s.ordinary_labels && global < s.ordinary_labels + s.special_count) {
      const uint32_t token = s.specials[global - s.ordinary_labels];
      result = token < vocabulary ? source[p * vocabulary + token] : NAN;
    } else if (valid[0] && !invalid[p] && ordered_members_291(
        s, global, source + p * vocabulary, vocabulary, Logarithmic, &members)) {
      result = r.member_mass[p * r.capacity + r.label_members[label]];
      if (members.excluded_count) {
        const double excluded = fa_decode::solver::reduction::WarpMass<Logarithmic>(
            OrderedExcludedValues291{members}, members.excluded_count);
        direct = !fa_decode::solver::reduction::Difference<Logarithmic>(
            result, excluded, &result, members.count, members.excluded_count);
      }
    }
    if (!lane) { r.pair_mass[p * r.capacity + u] = result; r.direct[p * r.capacity + u] = direct; }
  }
}

template <bool Logarithmic>
__global__ void ordered_exact_pair_mass_291(OrderedSchemaDevice291 s,
    NativeIndexColumn globals, const double* source, OrderedReductionView291 r, int64_t vocabulary,
    const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  __shared__ double work[256];
  __shared__ uint32_t excluded_bits[fa_decode::solver::reduction::kExclusionBitmapWords];
  const int64_t p = blockIdx.x;
  for (int64_t u = blockIdx.y; u < r.unique_counts[1]; u += gridDim.y) {
    if (!r.direct[p * r.capacity + u]) continue;  // Whole-CTA device-only decision.
    OrderedNativeMembers291 members{};
    double result = NAN;
    if (ordered_members_291(s, globals[r.pair_representatives[u]], source + p * vocabulary,
                           vocabulary, Logarithmic, &members)) {
      if (members.excluded_count && fa_decode::solver::reduction::BuildExclusionBitmap<
          fa_decode::solver::reduction::kExclusionBitmapWords>(
              members.excluded, members.excluded_count, members.count, excluded_bits)) {
        // Keep every original slot and exactly the old reduction order; only
        // replace each element's exclusion binary search with one bit lookup.
        auto unexcluded = members;
        unexcluded.excluded_count = 0;
        result = fa_decode::solver::reduction::BlockMass<Logarithmic, 256>(
            fa_decode::solver::reduction::BitmapMaskedRow<Logarithmic, OrderedNativeMembers291>{
                unexcluded, excluded_bits}, members.count, work);
      } else {
        result = fa_decode::solver::reduction::BlockMass<Logarithmic, 256>(members, members.count, work);
      }
    }
    if (!threadIdx.x) r.pair_mass[p * r.capacity + u] = result;
    __syncthreads();
  }
}

__global__ void ordered_publish_label_mass_291(
    OrderedReductionView291 r, double* output, const int32_t* valid, int64_t horizon,
    const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < horizon * r.capacity)
    output[i] = valid[0] ? r.pair_mass[(i / r.capacity) * r.capacity + r.label_pairs[i % r.capacity]] : NAN;
}

struct OrderedNativeRound291 {
  OrderedNativeMetadata291 metadata;
  OrderedSchemaDevice291 schema;
  const int32_t *apps, *valid;
  const int64_t *prefix, *candidate_offsets;
  const double *source, *label_weights, *beta;
  int64_t horizon, vocabulary;
  int64_t *tokens, *choices, *packet, *cell;
  double* partial_values;
  int64_t* partial_indices;
  int32_t* flags;
};

__global__ void ordered_native_sampling_291_kernel(
    OrderedNativeRound291 d, uint64_t seed, uint64_t offset, int grid_limit, bool greedy, bool logarithmic,
    const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  const auto grid = cg::this_grid();
  const auto tid = grid.thread_rank();
  __shared__ double values[256];
  __shared__ int64_t indices[256];
  if (!tid) { d.flags[1] = d.valid[0] == 1 ? 0 : -2; d.packet[1] = 0; d.cell[0] = d.metadata.start; }
  grid.sync();
  for (int64_t p = 0; p < d.horizon && !d.flags[1]; ++p) {
    const auto cell = d.cell[0];
    // Uniform read after the previous round's grid barrier; reject before
    // indexing either candidate_offsets or terminal, without adding a sync.
    if (cell < 0 || cell >= d.metadata.cells) {
      if (!tid) d.flags[1] = -2;
      break;
    }
    const auto lo = d.candidate_offsets[cell], hi = d.candidate_offsets[cell + 1];
    const auto count = hi - lo;
    if (!tid && (count <= 0 || count > (1 << 24))) d.flags[1] = count <= 0 ? -1 : -2;
    grid.sync();
    if (d.flags[1]) break;
    OrderedNativeCandidates291 candidates{d.metadata, d.apps, d.prefix, d.label_weights, d.beta, p, lo, logarithmic};
    const int64_t choice = ordered_parallel_draw_291(grid, candidates, count, seed, offset,
        reinterpret_cast<uint64_t*>(d.packet + 1), greedy, logarithmic, grid_limit,
        values, indices, d.partial_values, d.partial_indices, d.flags);
    if (d.flags[1]) break;
    const int64_t global = d.metadata.global_labels[candidates.label(choice)];
    if (!tid && (global < 0 || global >= d.schema.ordinary_labels + d.schema.special_count)) d.flags[1] = -2;
    grid.sync();
    if (d.flags[1]) break;
    int64_t token = -1;
    if (global >= d.schema.ordinary_labels) token = d.schema.specials[global - d.schema.ordinary_labels];
    else {
      OrderedNativeMembers291 members{};
      const bool valid = ordered_members_291(d.schema, global, d.source + p * d.vocabulary,
          d.vocabulary, logarithmic, &members);
      if (!tid && (!valid || members.count > (1 << 24) || !members.count)) d.flags[1] = !members.count ? -1 : -2;
      grid.sync();
      if (d.flags[1]) break;
      const auto member = ordered_parallel_draw_291(grid, members, members.count, seed, offset,
          reinterpret_cast<uint64_t*>(d.packet + 1), greedy, logarithmic, grid_limit,
          values, indices, d.partial_values, d.partial_indices, d.flags);
      if (d.flags[1]) break;
      token = members.tokens[member];
    }
    grid.sync();
    if (!tid) {
      d.tokens[p] = token; d.choices[p] = lo + choice;
      d.cell[0] = candidates.target(choice);
    }
    grid.sync();
  }
  if (!tid) {
    if (!d.flags[1] && (d.cell[0] < 0 || d.cell[0] >= d.metadata.cells ||
        !d.metadata.terminal[d.cell[0]])) d.flags[1] = -4;
    d.packet[0] = d.flags[1] ? d.flags[1] : 1;
  }
}

__global__ void ordered_numeric_validate_291(const double* source, int32_t* invalid,
    int64_t vocabulary, bool logarithmic, const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  __shared__ int bad;
  if (!threadIdx.x) bad = 0;
  __syncthreads();
  for (int64_t t = threadIdx.x; t < vocabulary; t += blockDim.x) {
    const double x = source[blockIdx.x * vocabulary + t];
    if (logarithmic ? (isnan(x) || x == INFINITY) : (!isfinite(x) || x < 0)) atomicExch(&bad, 1);
  }
  __syncthreads();
  if (!threadIdx.x) invalid[blockIdx.x] = bad;
}

template <bool Logarithmic>
void launch_shared_ordered_reduction_291(OrderedSchemaDevice291 schema, OrderedNativeMetadata291 metadata,
    OrderedReductionView291 reduction, const double* source, double* output,
    const int32_t* valid, const int32_t* invalid, int64_t horizon, int64_t vocabulary, cudaStream_t stream,
    const int64_t* control = nullptr) {
  // Fixed bounded grid, unique count stays on device. No H*label CTAs that
  // each rescan the full ordinary universe, and no host risk-mask fetch.
  const int blocks = static_cast<int>(std::min<int64_t>(reduction.capacity, 128));
  const int warp_blocks = static_cast<int>(std::min<int64_t>((reduction.capacity + 7) / 8, 128));
  ordered_unique_member_mass_291<Logarithmic><<<dim3(horizon, blocks), 256, 0, stream>>>(
      schema, metadata.global_labels, source, valid, invalid, reduction, vocabulary, control);
  ordered_unique_pair_mass_291<Logarithmic><<<dim3(horizon, warp_blocks), 256, 0, stream>>>(
      schema, metadata.global_labels, source, valid, invalid, reduction, vocabulary, control);
  ordered_exact_pair_mass_291<Logarithmic><<<dim3(horizon, blocks), 256, 0, stream>>>(
      schema, metadata.global_labels, source, reduction, vocabulary, control);
  ordered_publish_label_mass_291<<<(horizon * reduction.capacity + 255) / 256, 256, 0, stream>>>(
      reduction, output, valid, horizon, control);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void ordered_native_group_sums_291(OrderedNativeMetadata291 m,
    const double* labels, double* groups, int64_t horizon, bool logarithmic,
    const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= horizon * m.groups_count) return;
  const int64_t p = i / m.groups_count, g = m.group_origins[i % m.groups_count];
  const int64_t lo = m.group_offsets[g], hi = m.group_offsets[g + 1];
  double maximum = -INFINITY, sum = 0.0;
  if (logarithmic) for (int64_t j = lo; j < hi; ++j)
    maximum = fmax(maximum, labels[p * m.labels_count + m.group_labels[j]]);
  if (!logarithmic || isfinite(maximum)) for (int64_t j = lo; j < hi; ++j) {
    const double x = labels[p * m.labels_count + m.group_labels[j]];
    sum += logarithmic ? exp(x - maximum) : x;
  }
  groups[i] = logarithmic ? (sum > 0 ? maximum + log(sum) : -INFINITY) : sum;
}

__device__ int64_t ordered_token_label_count_291(OrderedSchemaDevice291 s, int64_t global, int64_t token) {
  if (global >= s.ordinary_labels)
    return global < s.ordinary_labels + s.special_count && token == s.specials[global - s.ordinary_labels];
  OrderedNativeMembers291 m{};
  if (!ordered_members_291(s, global, nullptr, 0, false, &m) || token < 0) return 0;
  return shared_chain::SortedMemberOccurrences{m.tokens, m.excluded, m.count, m.excluded_count}.Count(token);
}

struct OrderedSelectedSources291 {
  OrderedNativeMetadata291 metadata;
  const int32_t* apps;
  const int64_t *prefix, *choices, *packet;
  __device__ int64_t Cell(int64_t p) const {
    if (packet[0] != 1) return -1;
    OrderedNativeCandidates291 indexer{metadata, apps, prefix, nullptr, nullptr, p, 0, true};
    return metadata.sources[apps[indexer.application_index(choices[p])]];
  }
  __device__ shared_chain::SelectedCellPrefix<true> Bind(int64_t p) const { return {Cell(p)}; }
};
struct OrderedConditionalNormalizer291 {
  OrderedSelectedSources291 selected;
  const double* beta;
  __device__ double operator[](int64_t p) const { return beta[p * selected.metadata.cells + selected.Cell(p)]; }
};
struct OrderedQuery291 {
  const int64_t *packet, *tokens, *current;
  int32_t* status;
  __device__ bool Okay() const { return packet[0] == 1; }
  __device__ int64_t Token(int64_t p, int64_t q) const { return q ? current[p] : tokens[p]; }
  __device__ void Publish(int64_t p, int64_t q, int64_t) const {
    if (!p && !q) status[0] = static_cast<int32_t>(packet[0]);
  }
};


// Confidence is independent of the selection domain. This is exactly the
// legacy exp(effective FP32 logit - FP32 row logsumexp), not exp(log_mass).
template <typename scalar_t>
__global__ void ordered_model_confidence_291(OrderedQuery291 query,
    const scalar_t* logits, const float* normalizers, double* output,
    int64_t horizon, int64_t vocabulary, int64_t mask, int64_t del, int64_t split,
    const int64_t* control = nullptr) {
  if (!weighted_round_enabled(control)) return;
  const int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= horizon * 2) return;
  const int64_t p = i / 2, q = i % 2;
  const int64_t token = query.Okay() ? query.Token(p, q) : -1;
  const float value = token >= 0 && token < vocabulary && token != mask && token != del && token != split ?
      static_cast<float>(logits[p * vocabulary + token]) : -INFINITY;
  output[i] = query.Okay() ? static_cast<double>(expf(value - normalizers[p])) : 0.0;
  query.Publish(p, q, token);
}
struct OrderedMembership291 {
  OrderedNativeMetadata291 metadata;
  OrderedSchemaDevice291 schema;
  struct Bound {
    OrderedNativeMetadata291 metadata;
    OrderedSchemaDevice291 schema;
    int64_t token;
    __device__ int64_t Count(int64_t group) const {
      const int64_t g = metadata.group_origins[group];
      int64_t count = 0;
      for (int64_t j = metadata.group_offsets[g]; j < metadata.group_offsets[g + 1]; ++j)
        count += ordered_token_label_count_291(schema, metadata.global_labels[metadata.group_labels[j]], token);
      return count;
    }
  };
  __device__ Bound Bind(int64_t token) const { return {metadata, schema, token}; }
};



// The optional complete schema dictionary proves only negative byte-token
// membership. It never invents a target or an environment-guard result.
struct SemanticUnprunedSupport {
  const uint8_t* rows = nullptr;
  const uint32_t* tokens = nullptr;
  const uint32_t* classes = nullptr;
  // Native-only triples: source core cell base, count, SCHEMA predicate.
  // Never accepted from caller-editable Python semantic columns.
  const int64_t* edges = nullptr;
  int64_t token_count = 0, class_count = 0, row_bytes = 0;
  const uint32_t* group_predicates = nullptr;
  const int64_t* core_ranges = nullptr;
  const uint32_t* public_predicates = nullptr;
  int64_t core_count = 0;
  const uint32_t* event_offsets = nullptr; // compact native semantic layout
  int64_t core_stride = 4; // native=6, external/legacy=4
};

// One request's original Boolean-tested tape, NOT the selected weighted path.
// Missing productive edges remain UNSUPPORTED unless ALL schema edges from
// the current local core exclude this ordinary token. Control reason 2 is
// that exact invalid-bytes prefix stop, not a failed solve or a dropped cut.
// control = {OK=1/UNSUPPORTED=2/ERROR=-3, consumed, end=0/hole=1/bytes=2, live_events}.
__global__ void semantic_prefix_guides_kernel(OrderedNativeMetadata291 m, OrderedSchemaDevice291 s,
    const int64_t* tape, int64_t h, int64_t mask, int64_t del, int64_t split,
    int64_t argument_begin, bool scalar_guard, const int64_t* edges,
    const int64_t* event_offsets, const int64_t* events, const int64_t* depths,
    int64_t event_count, int64_t capacity, int64_t* sources, int64_t* offsets,
    int64_t* guides, int64_t* stack, int64_t* guide_depths, int64_t* control,
    const int32_t* prepared_valid = nullptr, const int64_t* weighted_control = nullptr,
    const bool* scalar_flags = nullptr, int64_t* all_sources = nullptr,
    bool* scalar_phases = nullptr, bool* scalar_enums = nullptr,
    const int32_t* source_offsets = nullptr, const int32_t* source_apps = nullptr,
    SemanticUnprunedSupport unpruned = {}) {
  if (!weighted_round_enabled(weighted_control)) return;
  __shared__ int invalid, matches, selected, equivalent, stop;
  __shared__ int64_t cell, live, stack_count;
  __shared__ int possible, source_seen;
  __shared__ int64_t token_class;
  __shared__ unsigned long long transition;
  __shared__ int64_t core_first, core_count, core_index;
  const int tid = threadIdx.x;
  if (!tid) { invalid = 0; stop = 0; cell = m.start; live = stack_count = 0;
    control[0] = 1; control[1] = control[2] = control[3] = 0; }
  for (int64_t p = tid; p < h; p += blockDim.x) sources[p] = -1;
  if (scalar_flags) for (int64_t p = tid; p < h; p += blockDim.x) {
    all_sources[p] = -1; scalar_phases[p] = scalar_enums[p] = false;
  }
  for (int64_t p = tid; p <= h; p += blockDim.x) offsets[p] = 0;
  __syncthreads();
  if (prepared_valid) {
    if (!tid && !prepared_valid[0]) invalid = 1;
  } else {
  for (int64_t compact = tid; compact < m.groups_count; compact += blockDim.x) {
    const int64_t g = m.group_origins[compact];
    if (g >= m.public_groups) { atomicExch(&invalid, 1); continue; }
    const int64_t lo = m.group_offsets[g], hi = m.group_offsets[g + 1];
    if (lo < 0 || hi < lo || hi > m.edge_labels) { atomicExch(&invalid, 1); continue; }
    for (int64_t j = lo; j < hi; ++j)
      if (m.group_labels[j] < 0 || m.group_labels[j] >= m.labels_count) atomicExch(&invalid, 1);
  }
  for (int64_t l = tid; l < m.labels_count; l += blockDim.x)
    if (m.global_labels[l] < 0 || m.global_labels[l] >= s.ordinary_labels + s.special_count)
      atomicExch(&invalid, 1);
  for (int64_t l = tid; l < s.ordinary_labels; l += blockDim.x) {
    OrderedNativeMembers291 members{};
    if (!ordered_members_291(s, l, nullptr, 0, false, &members)) atomicExch(&invalid, 1);
  }
  }
  __syncthreads();
  if (invalid) { if (!tid) control[0] = -3; return; }
  for (int64_t p = 0; p < h; ++p) {
    const int64_t token = tape[p];
    if (!tid) { matches = 0; selected = INT_MAX; equivalent = 1; transition = ULLONG_MAX;
      token_class = -1; core_first = core_count = 0; core_index = -1;
      if (token == mask || token == del || token == split) { stop = 1; control[2] = 1; }
      else if (cell < 0 || cell >= m.cells) { stop = 1; control[0] = 2; }
      if (unpruned.rows) {
        int64_t lo = 0, hi = unpruned.token_count;
        while (lo < hi) { const auto mid = lo + (hi - lo) / 2;
          if (unpruned.tokens[mid] < token) lo = mid + 1; else hi = mid; }
        if (lo < unpruned.token_count && unpruned.tokens[lo] == token && unpruned.classes[lo] < unpruned.class_count)
          token_class = unpruned.classes[lo];
      }
      if (unpruned.core_ranges) {
        int64_t lo = 0, hi = unpruned.core_count;
        while (lo < hi) { const auto mid = lo + (hi - lo) / 2;
          if (unpruned.core_ranges[unpruned.core_stride * mid] <= cell) lo = mid + 1; else hi = mid; }
        if (lo && cell - unpruned.core_ranges[unpruned.core_stride * (lo - 1)] < unpruned.core_ranges[unpruned.core_stride * (lo - 1) + 1]) {
          core_index = lo - 1;
          core_first = unpruned.core_ranges[unpruned.core_stride * core_index + 2];
          core_count = unpruned.core_ranges[unpruned.core_stride * core_index + 3];
        }
      }
    }
    __syncthreads();
    if (stop) break;
    const auto query = OrderedMembership291{m, s}.Bind(token);
    const int64_t begin = source_offsets ? source_offsets[cell] : 0;
    const int64_t end = source_offsets ? source_offsets[cell + 1] : m.applications;
    for (int64_t index = begin + tid; index < end; index += blockDim.x) {
      const int64_t a = source_apps ? source_apps[index] : index;
      if (m.sources[a] != cell) continue;
      const int64_t g = m.groups[a];
      if (g < 0 || g >= m.groups_count) { atomicExch(&invalid, 1); continue; }
      const bool match = unpruned.group_predicates ? token_class >= 0 && packed_predicate_support(
          unpruned.rows, token_class, unpruned.row_bytes, g, unpruned.group_predicates) : query.Count(g) != 0;
      if (match) {
        const auto key = (static_cast<unsigned long long>(static_cast<uint32_t>(g)) << 32) |
            static_cast<uint32_t>(m.targets[a]);
        const auto prior = atomicCAS(&transition, ULLONG_MAX, key);
        if (prior != ULLONG_MAX && prior != key) atomicExch(&equivalent, 0);
        atomicAdd(&matches, 1); atomicMin(&selected, static_cast<int>(a));
      }
    }
    __syncthreads();
    // Product construction may retain duplicate applications for the same
    // source/group/target.  They are one semantic transition, not an
    // ambiguity.  Accept only that exact duplicate case; distinct groups or
    // targets still fail closed because they can carry different events.
    // The atomic pair check above resolves exact duplicate/ambiguity during
    // the first membership pass; no second source-application walk.
    if (!matches && !invalid && (unpruned.edges || unpruned.core_ranges)) {
      if (!tid) {
        possible = source_seen = 0; token_class = -1;
        // EOS, PAD, structural and unknown tokens retain the exact producer:
        // this certificate covers ordinary byte membership only.
        int64_t lo = 0, hi = s.ordinary_count;
        while (lo < hi) { const int64_t mid = lo + (hi - lo) / 2;
          if (s.ordinary[mid] < token) lo = mid + 1; else hi = mid; }
        if (lo < s.ordinary_count && s.ordinary[lo] == token) {
          lo = 0; hi = unpruned.token_count;
          while (lo < hi) { const int64_t mid = lo + (hi - lo) / 2;
            if (unpruned.tokens[mid] < token) lo = mid + 1; else hi = mid; }
          if (lo < unpruned.token_count && unpruned.tokens[lo] == token &&
              unpruned.classes[lo] < unpruned.class_count) token_class = unpruned.classes[lo];
        }
        lo = 0; hi = s.special_count;
        while (lo < hi) { const int64_t mid = lo + (hi - lo) / 2;
          if (s.specials[mid] < token) lo = mid + 1; else hi = mid; }
        if (lo < s.special_count && s.specials[lo] == token) token_class = -1;
        if (token_class < 0) possible = 1;
      }
      __syncthreads();
      const int64_t first = unpruned.core_ranges ? core_first : 0;
      const int64_t count = unpruned.core_ranges ? core_count : m.public_groups;
      if (token_class >= 0) for (int64_t g = first + tid; g < first + count; g += blockDim.x) {
        if (!unpruned.core_ranges && (cell < unpruned.edges[3 * g] || cell - unpruned.edges[3 * g] >= unpruned.edges[3 * g + 1])) continue;
        atomicExch(&source_seen, 1);
        const int64_t predicate = unpruned.public_predicates ? unpruned.public_predicates[g] : unpruned.edges[3 * g + 2];
        if (predicate < 0 || predicate / 8 >= unpruned.row_bytes) atomicExch(&invalid, 1);
        else if ((unpruned.rows[token_class * unpruned.row_bytes + predicate / 8] >> (predicate % 8)) & 1)
          atomicExch(&possible, 1);
      }
      __syncthreads();
      if (!tid && source_seen && !possible && !invalid) { stop = 1; control[2] = 2; }
      __syncthreads();
      if (stop) break;
    }
    if (!tid) {
      if (invalid) { stop = 1; control[0] = -3; }
      else if (matches < 1 || !equivalent || m.targets[selected] < 0 || m.targets[selected] >= m.cells) {
        stop = 1; control[0] = 2;
      } else if (scalar_guard && token == argument_begin) {
        // Only a consumed BEGIN can open the old scalar-lexeme producer.
        stop = 1; control[0] = 2;
      } else {
        const int64_t g = m.group_origins[m.groups[selected]];
        if (unpruned.event_offsets && (core_index < 0 || g < core_first || g - core_first >= core_count)) {
          stop = 1; control[0] = -3;
        }
        // Missing compact ownership fails closed without reading an invalid core.
        const auto* core = unpruned.event_offsets && core_index >= 0
            ? unpruned.core_ranges + unpruned.core_stride * core_index : nullptr;
        const int64_t first = unpruned.event_offsets ? unpruned.event_offsets[g] : event_offsets[g];
        const int64_t last = unpruned.event_offsets ? unpruned.event_offsets[g + 1] : event_offsets[g + 1];
        const int64_t local = cell - (core ? core[0] : edges ? edges[g * 3] : cell + 1);
        const int64_t count = core ? core[5] : edges ? edges[g * 3 + 2] : 0;
        const int64_t base = core ? core[4] : edges ? edges[g * 3 + 1] : 0;
        if (stop || first < 0 || last < first || last > event_count || local < 0 || count < 0 || base < 0 ||
            (count && local > (INT64_MAX - base) / count) || last - first > capacity - live) {
          stop = 1; control[0] = -3;
        } else {
          sources[p] = first == last ? -1 : cell;
          if (scalar_flags) {
            all_sources[p] = cell;
            scalar_phases[p] = scalar_flags[2 * g]; scalar_enums[p] = scalar_flags[2 * g + 1];
          }
          for (int64_t e = first; e < last; ++e) {
            const int64_t occurrence = events[e * 2], alternative = events[e * 2 + 1], depth = depths[e];
            if (occurrence < 0 || occurrence >= count || alternative < 0 || depth < 0 ||
                occurrence > INT64_MAX - (base + local * count)) {
              stop = 1; control[0] = -3; break;
            }
            // Ordered compiler depth, never dynamic occurrence ID. Closing
            // a subtree at the next depth<=root exactly matches the old stack.
            while (stack_count && guide_depths[stack[stack_count - 1]] >= depth) {
              const int64_t root = stack[--stack_count]; guides[root * 3 + 2] = live - root;
            }
            guides[live * 3] = base + local * count + occurrence;
            guides[live * 3 + 1] = alternative;
            guide_depths[live] = depth; stack[stack_count++] = live++;
          }
          offsets[p + 1] = live;
          if (!stop) { control[1] = p + 1; cell = m.targets[selected]; }
        }
      }
    }
    __syncthreads();
    if (stop) break;
  }
  if (!tid) {
    while (stack_count) { const int64_t root = stack[--stack_count]; guides[root * 3 + 2] = live - root; }
    for (int64_t p = control[1] + 1; p <= h; ++p) offsets[p] = live;
    control[3] = live;
    // The skipped DP never consumes partial guides on UNSUPPORTED or ERROR.
  }
}

// Scalar evidence consumes only the already-certified original native prefix.
// This does not enable scalar DP admission: the branch-only controller must
// retain its scalar guard until the shared value-state consumer is installed.
struct ScalarPrefixBuffer {
  uint8_t* bytes;
  int64_t* positions;
  int64_t* lexemes;  // kind, byte start, byte stop
  int64_t* stack;
  int64_t capacity;
};

__device__ bool scalar_number_valid(const uint8_t* s, int64_t lo, int64_t hi) {
  int64_t p = lo;
  if (p < hi && s[p] == '-') ++p;
  if (p == hi) return false;
  if (s[p] == '0') ++p;
  else {
    if (s[p] < '1' || s[p] > '9') return false;
    while (p < hi && s[p] >= '0' && s[p] <= '9') ++p;
  }
  if (p < hi && s[p] == '.') {
    const int64_t first = ++p;
    while (p < hi && s[p] >= '0' && s[p] <= '9') ++p;
    if (p == first) return false;
  }
  if (p < hi && (s[p] == 'e' || s[p] == 'E')) {
    ++p;
    if (p < hi && (s[p] == '+' || s[p] == '-')) ++p;
    const int64_t first = p;
    while (p < hi && s[p] >= '0' && s[p] <= '9') ++p;
    if (p == first) return false;
  }
  return p == hi;
}

__device__ int64_t scalar_lexemes(ScalarPrefixBuffer b, int64_t size, bool complete) {
  int64_t p = 0, count = 0;
  while (p < size) {
    const uint8_t c = b.bytes[p];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { ++p; continue; }
    const int64_t first = p;
    int64_t kind = c;
    if (c == '{' || c == '}' || c == '[' || c == ']' || c == ':' || c == ',') ++p;
    else if (c == '"') {
      bool escaped = false, closed = false;
      ++p;
      while (p < size) {
        const uint8_t current = b.bytes[p++];
        if (escaped) { escaped = false; continue; }
        if (current == '\\') { escaped = true; continue; }
        if (current == '"') { closed = true; break; }
      }
      if (!closed) break;
      kind = 1;  // string, including object keys
    } else if (c == 't' || c == 'f' || c == 'n') {
      const char* literal = c == 't' ? "true" : c == 'f' ? "false" : "null";
      const int64_t length = c == 'f' ? 5 : 4;
      if (size - p < length) break;
      bool valid = true;
      for (int64_t j = 0; j < length; ++j) valid &= b.bytes[p + j] == literal[j];
      if (!valid) break;
      p += length; kind = 2;
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      while (p < size) {
        const uint8_t v = b.bytes[p];
        if (!(v == '+' || v == '-' || v == '.' || v == 'e' || v == 'E' || (v >= '0' && v <= '9'))) break;
        ++p;
      }
      if ((p == size && !complete) || !scalar_number_valid(b.bytes, first, p)) break;
      kind = 2;
    } else break;
    b.lexemes[count * 3] = kind;
    b.lexemes[count * 3 + 1] = first;
    b.lexemes[count * 3 + 2] = p;
    ++count;
  }
  return count;
}

__device__ bool scalar_document(ScalarPrefixBuffer b, int64_t size, bool complete,
    const int64_t* sources, const bool* enum_rows, int64_t h, int64_t* spans, int64_t* live) {
  const int64_t count = scalar_lexemes(b, size, complete);
  int64_t at = 0, depth = 1;
  b.stack[0] = 0;  // root: value -> done
  while (at < count && depth) {
    const int64_t kind = b.lexemes[at * 3];
    int64_t& state = b.stack[depth - 1];
    if (state == 1) break;
    if (state == 10) {  // object key or close
      if (kind == '}') { --depth; ++at; continue; }
      if (kind != 1) break;
      state = 11; ++at; continue;
    }
    if (state == 11) {
      if (kind != ':') break;
      state = 12; ++at; continue;
    }
    if (state == 13 || state == 21) {  // comma or container close
      if (kind == (state == 13 ? '}' : ']')) { --depth; ++at; continue; }
      if (kind != ',') break;
      state = state == 13 ? 10 : 20; ++at; continue;
    }
    if (state == 20 && kind == ']') { --depth; ++at; continue; }
    if (state != 0 && state != 12 && state != 20) return false;
    state = state == 0 ? 1 : state == 12 ? 13 : 21;
    if (kind == '{' || kind == '[') {
      if (depth >= b.capacity) return false;
      b.stack[depth++] = kind == '{' ? 10 : 20;
    } else if (kind == 1 || kind == 2) {
      const int64_t first = b.lexemes[at * 3 + 1], last = b.lexemes[at * 3 + 2];
      if (first < 0 || last <= first || last > size) return false;
      const int64_t begin = b.positions[first], end = b.positions[last - 1] + 1;
      if (begin < 0 || end <= begin || end > h || sources[begin] < 0) return false;
      bool excluded = false;
      for (int64_t p = begin; p < end; ++p) excluded |= enum_rows[p];
      if (!excluded) {
        if (*live && begin < spans[(*live - 1) * 3 + 1]) {
          spans[(*live - 1) * 3 + 1] = max(end, spans[(*live - 1) * 3 + 1]);
        } else {
          if (*live >= h) return false;
          spans[*live * 3] = begin;
          spans[*live * 3 + 1] = end;
          spans[*live * 3 + 2] = sources[begin];
          ++*live;
        }
      }
    } else break;
    ++at;
  }
  return true;
}

__global__ void native_scalar_prefix_kernel(const int64_t* tape, const int64_t* sources,
    const bool* enum_rows, const int64_t* prefix, int64_t h, int64_t begin_token, int64_t end_token,
    const int64_t* ids, const int64_t* entries, const int64_t* byte_offsets, const uint8_t* raw,
    int64_t tokens, int64_t raw_size, ScalarPrefixBuffer b,
    int64_t* spans, int64_t* status, const int64_t* weighted, const bool* phases = nullptr) {
  if (!weighted_round_enabled(weighted)) return;
  if (threadIdx.x || blockIdx.x) return;
  status[0] = -3; status[1] = 0;
  const int64_t consumed = prefix[1];
  if (prefix[0] != 1) { status[0] = prefix[0] == 2 ? 2 : -3; return; }
  if (consumed < 0 || consumed > h || prefix[2] < 0 || prefix[2] > 2 ||
      ((prefix[2] == 0) != (consumed == h))) return;
  int64_t size = 0, live = 0;
  bool owned = false;
  for (int64_t p = 0; p < consumed; ++p) {
    const int64_t token = tape[p];
    if (token == begin_token) { owned = true; size = 0; continue; }
    if (token == end_token && owned) {
      if (!scalar_document(b, size, true, sources, enum_rows, h, spans, &live)) return;
      owned = false; size = 0; continue;
    }
    if (!owned) continue;
    if (phases && !phases[p]) continue;
    int64_t lo = 0, hi = tokens;
    while (lo < hi) { const int64_t mid = lo + (hi - lo) / 2; if (ids[mid] < token) lo = mid + 1; else hi = mid; }
    if (lo == tokens || ids[lo] != token) return;
    const int64_t entry = entries[lo];
    if (entry < 0 || entry >= tokens) return;
    const int64_t first = byte_offsets[entry], last = byte_offsets[entry + 1];
    if (first < 0 || last < first || last > raw_size) return;
    if (last - first > b.capacity - size) { status[0] = 2; return; }
    for (int64_t j = first; j < last; ++j) { b.bytes[size] = raw[j]; b.positions[size++] = p; }
  }
  if (owned && size && !scalar_document(b, size, false, sources, enum_rows, h, spans, &live)) return;
  status[0] = 1; status[1] = live;
}

void run_native_scalar_prefix_into(torch::Tensor tape, torch::Tensor sources, torch::Tensor enum_rows,
    torch::Tensor prefix, const std::vector<torch::Tensor>& vocabulary,
    const std::vector<torch::Tensor>& scratch, torch::Tensor spans, torch::Tensor status,
    int64_t begin_token, int64_t end_token, c10::optional<torch::Tensor> weighted = c10::nullopt) {
  check_int64(tape, "scalar original tape"); check_int64(sources, "scalar source cells");
  check_int64(prefix, "scalar prefix control"); check_int64(spans, "scalar span output");
  check_int64(status, "scalar evidence control");
  TORCH_CHECK(tape.dim() == 1 && tape.numel() > 0 && tape.numel() <= 128 && sources.sizes() == tape.sizes() &&
      prefix.sizes() == at::IntArrayRef({4}) && spans.sizes() == at::IntArrayRef({tape.numel(), 3}) &&
      status.sizes() == at::IntArrayRef({2}) && enum_rows.is_cuda() && enum_rows.is_contiguous() &&
      enum_rows.scalar_type() == torch::kBool && enum_rows.sizes() == tape.sizes() &&
      vocabulary.size() == 4 && scratch.size() == 4 && begin_token != end_token, "scalar prefix geometry");
  std::vector<torch::Tensor> inputs{tape, sources, enum_rows, prefix};
  inputs.insert(inputs.end(), vocabulary.begin(), vocabulary.end());
  std::vector<torch::Tensor> outputs = scratch;
  outputs.push_back(spans); outputs.push_back(status);
  uint64_t bytes = 0;
  for (size_t i = 0; i < vocabulary.size(); ++i) {
    const auto& t = vocabulary[i];
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.dim() == 1 &&
        t.scalar_type() == (i == 3 ? torch::kUInt8 : torch::kInt64), "scalar vocabulary dtype");
  }
  const int64_t n = vocabulary[0].numel(), capacity = scratch[0].numel();
  TORCH_CHECK(vocabulary[1].numel() == n && vocabulary[2].numel() == n + 1 && capacity > 0 &&
      scratch[0].scalar_type() == torch::kUInt8 && scratch[0].dim() == 1 &&
      scratch[1].sizes() == at::IntArrayRef({capacity}) &&
      scratch[2].sizes() == at::IntArrayRef({capacity, 3}) &&
      scratch[3].sizes() == at::IntArrayRef({capacity}), "scalar workspace geometry");
  for (size_t i = 1; i < scratch.size(); ++i) check_int64(scratch[i], "scalar scratch");
  const auto overlaps = [](const torch::Tensor& a, const torch::Tensor& c) {
    const auto x = reinterpret_cast<uintptr_t>(a.data_ptr()), y = reinterpret_cast<uintptr_t>(c.data_ptr());
    return a.nbytes() && c.nbytes() && x < y + c.nbytes() && y < x + a.nbytes();
  };
  for (const auto* list : {&inputs, &outputs}) for (const auto& t : *list) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.device() == tape.device(), "scalar buffer device");
    bytes += t.nbytes();
  }
  TORCH_CHECK(bytes <= kNativeLayoutMaxBytes, "scalar evidence capacity");
  for (size_t i = 0; i < outputs.size(); ++i) {
    for (const auto& input : inputs) TORCH_CHECK(!overlaps(outputs[i], input), "scalar output aliases input");
    for (size_t j = 0; j < i; ++j) TORCH_CHECK(!overlaps(outputs[i], outputs[j]), "scalar output aliases scratch");
  }
  const int64_t* control = checked_round_control(weighted, {tape, sources, enum_rows, prefix, spans, status,
      vocabulary[0], vocabulary[1], vocabulary[2], vocabulary[3], scratch[0], scratch[1], scratch[2], scratch[3]});
  const c10::cuda::CUDAGuard guard(tape.device());
  native_scalar_prefix_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream(tape.get_device())>>>(
      tape.data_ptr<int64_t>(), sources.data_ptr<int64_t>(), enum_rows.data_ptr<bool>(), prefix.data_ptr<int64_t>(),
      tape.numel(), begin_token, end_token, vocabulary[0].data_ptr<int64_t>(), vocabulary[1].data_ptr<int64_t>(),
      vocabulary[2].data_ptr<int64_t>(), vocabulary[3].data_ptr<uint8_t>(), n, vocabulary[3].numel(),
      {scratch[0].data_ptr<uint8_t>(), scratch[1].data_ptr<int64_t>(), scratch[2].data_ptr<int64_t>(),
       scratch[3].data_ptr<int64_t>(), capacity}, spans.data_ptr<int64_t>(), status.data_ptr<int64_t>(), control);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void scalar_ancestor_cuts_kernel(const int64_t* offsets, const int64_t* depths,
    const int64_t* guides, const int64_t* prefix, const int64_t* spans, int64_t* scalar,
    int64_t* output, int64_t h, int64_t capacity, int64_t span_capacity, const int64_t* weighted) {
  if (!weighted_round_enabled(weighted)) return;
  if (scalar[0] != 1) return;
  __shared__ int invalid;
  const int64_t live = prefix[3], count = scalar[1];
  if (!threadIdx.x) invalid = prefix[0] != 1 || live < 0 || live > capacity || count < 0 ||
      count > span_capacity || offsets[0] != 0 || offsets[h] != live;
  __syncthreads();
  if (invalid) { if (!threadIdx.x) scalar[0] = -3; return; }
  for (int64_t p = threadIdx.x; p < h; p += blockDim.x)
    if (offsets[p] < 0 || offsets[p + 1] < offsets[p] || offsets[p + 1] > live) atomicExch(&invalid, 1);
  for (int64_t i = threadIdx.x; i < live; i += blockDim.x)
    if (depths[i] < 0 || guides[3 * i + 2] < 1 || guides[3 * i + 2] >= (1 << 30) - count)
      atomicExch(&invalid, 1);
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x)
    if (spans[3 * i] < 0 || spans[3 * i + 1] <= spans[3 * i] || spans[3 * i + 1] > h ||
        (i && spans[3 * (i - 1) + 1] > spans[3 * i])) atomicExch(&invalid, 1);
  __syncthreads();
  if (invalid) { if (!threadIdx.x) scalar[0] = -3; return; }
  for (int64_t k = threadIdx.x; k < live; k += blockDim.x) {
    int64_t end_event = k + 1;
    while (end_event < live && depths[end_event] > depths[k]) ++end_event;
    int64_t first = 0, end = h;
    while (first < h && offsets[first + 1] <= k) ++first;
    if (end_event < live) {
      end = first;
      while (end < h && offsets[end + 1] <= end_event) ++end;
    }
    int64_t cut = guides[3 * k + 2];
    for (int64_t i = 0; i < count; ++i)
      cut += spans[3 * i] >= first && spans[3 * i] < end;
    output[3 * k] = guides[3 * k];
    output[3 * k + 1] = guides[3 * k + 1];
    output[3 * k + 2] = cut;
  }
}


void run_native_semantic_prefix(torch::Tensor tape, const std::vector<torch::Tensor>& schema,
    const std::vector<torch::Tensor>& metadata, const std::vector<torch::Tensor>& output,
    int64_t start, int64_t cells, int64_t mask, int64_t del, int64_t split,
    int64_t argument_begin, bool scalar_guard) {
  check_int64(tape, "semantic native tape");
  TORCH_CHECK(tape.dim() == 1 && tape.numel() > 0 && cells > 0 && start >= 0 && start < cells &&
      schema.size() == 8 && metadata.size() == 11 && output.size() == 6, "prefix descriptor arity/geometry");
  std::vector<torch::Tensor> inputs{tape};
  for (int i = 0; i < 8; ++i) {
    check_cuda_contiguous(schema[i], "prefix membership");
    TORCH_CHECK(schema[i].dim() == 1 && schema[i].device() == tape.device() &&
        schema[i].scalar_type() == (i < 4 ? torch::kUInt32 : torch::kInt64), "prefix membership dtype/device");
    inputs.push_back(schema[i]);
  }
  for (int i = 0; i < 11; ++i) {
    if (i < 3) check_int32(metadata[i], "prefix applications");
    else if (i == 3) { check_cuda_contiguous(metadata[i], "prefix group origins");
      TORCH_CHECK(metadata[i].scalar_type() == torch::kUInt32, "prefix origins dtype"); }
    else check_int64(metadata[i], "prefix event/label metadata");
    TORCH_CHECK(metadata[i].device() == tape.device(), "prefix metadata device");
    inputs.push_back(metadata[i]);
  }
  const auto &a = schema, &m = metadata, &o = output;
  TORCH_CHECK(o[2].dim() == 2, "prefix guide matrix required");
  const int64_t g = m[3].numel(), public_groups = m[6].size(0);
  const int64_t h = tape.numel(), capacity = o[2].size(0);
  TORCH_CHECK(a[4].numel() > 0 && a[6].numel() > 0 && a[5].numel() == a[7].numel() &&
      m[0].dim() == 1 && m[0].numel() <= INT32_MAX && m[1].sizes() == m[0].sizes() &&
      m[2].sizes() == m[0].sizes() && m[3].dim() == 1 && m[4].dim() == 1 && m[4].numel() == public_groups + 1 &&
      m[5].dim() == 1 && m[6].dim() == 2 && m[6].size(1) == 3 &&
      m[7].dim() == 1 && m[7].numel() == public_groups + 1 && m[8].dim() == 2 && m[8].size(1) == 2 &&
      m[9].dim() == 1 && m[9].numel() == m[8].size(0) && m[10].dim() == 1 &&
      m[10].numel() <= a[5].numel() + a[3].numel(), "prefix metadata shape");
  // Public full metadata uses identity maps; native tickets use compact
  // groups and active labels. Both maps are bounds-checked on device.
  for (const auto& t : o) { check_int64(t, "prefix output");
    TORCH_CHECK(t.device() == tape.device(), "prefix output device"); }
  TORCH_CHECK(o[0].dim() == 1 && o[0].numel() == h && o[1].dim() == 1 && o[1].numel() == h + 1 &&
      o[2].dim() == 2 && o[2].size(1) == 3 && o[3].dim() == 1 && o[3].numel() == capacity &&
      o[4].sizes() == o[3].sizes() && o[5].dim() == 1 && o[5].numel() == 4, "prefix output shape");
  const auto overlaps = [](const torch::Tensor& x, const torch::Tensor& y) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(x.data_ptr()), q = reinterpret_cast<uintptr_t>(y.data_ptr());
    return x.numel() && y.numel() && p < q + y.nbytes() && q < p + x.nbytes();
  };
  for (int i = 0; i < 6; ++i) {
    for (const auto& t : inputs) TORCH_CHECK(!overlaps(o[i], t), "prefix output aliases input");
    for (int j = i + 1; j < 6; ++j) TORCH_CHECK(!overlaps(o[i], o[j]), "prefix outputs overlap");
  }
  const c10::cuda::CUDAGuard guard(tape.device());
  const auto stream = at::cuda::getCurrentCUDAStream(tape.get_device()).stream();
  OrderedSchemaDevice291 s{a[0].data_ptr<uint32_t>(), a[1].data_ptr<uint32_t>(), a[2].data_ptr<uint32_t>(),
      a[3].data_ptr<uint32_t>(), a[4].data_ptr<int64_t>(), a[5].data_ptr<int64_t>(),
      a[6].data_ptr<int64_t>(), a[7].data_ptr<int64_t>(), a[0].numel(), a[1].numel(), a[2].numel(),
      a[3].numel(), a[4].numel() - 1, a[5].numel(), a[6].numel() - 1};
  OrderedNativeMetadata291 view{m[0].data_ptr<int32_t>(), m[1].data_ptr<int32_t>(), m[2].data_ptr<int32_t>(),
      {m[4].data_ptr<int64_t>(), 8}, {m[5].data_ptr<int64_t>(), 8}, {m[10].data_ptr<int64_t>(), 8}, m[3].data_ptr<uint32_t>(),
      nullptr, cells, m[0].numel(), g, public_groups, m[10].numel(), m[5].numel(), start};
  semantic_prefix_guides_kernel<<<1, 256, 0, stream>>>(view, s, tape.data_ptr<int64_t>(), h, mask, del, split,
      argument_begin, scalar_guard, m[6].data_ptr<int64_t>(), m[7].data_ptr<int64_t>(), m[8].data_ptr<int64_t>(),
      m[9].data_ptr<int64_t>(), m[8].size(0), capacity, o[0].data_ptr<int64_t>(), o[1].data_ptr<int64_t>(),
      o[2].data_ptr<int64_t>(), o[3].data_ptr<int64_t>(), o[4].data_ptr<int64_t>(), o[5].data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Native-ticket semantic metadata is prepared once, independently of any
// full executor/host-plan. Public provenance is indexed through the ticket's
// compact group and active-label maps, never through target-major app order.
struct PlannerScalarContext {
  std::vector<torch::Tensor> vocabulary, scratch, product, dp;
  torch::Tensor spans, status, flags, sources, phases, enums, guides, references;
  torch::Tensor banks, bank_tokens, losses, product_valid, round_valid;
  int64_t call_end;
  struct Storage {
    torch::Tensor tensor;
    const void* address;
    std::vector<int64_t> shape;
    at::ScalarType dtype;
    uint32_t version;
    bool immutable;
  };
  std::vector<Storage> storage;
};

struct PlannerSemanticContext {
  py::object schema_owner;
  OrderedSchemaContext291* schema = nullptr;
  OrderedNativeMetadata291 metadata{};
  std::vector<torch::Tensor> columns, output, witness;
  std::vector<uint32_t> versions;
  // Setup-only storage descriptions. Values in outputs change every round;
  // their address/shape/owner must not change while native pointers borrow them.
  struct Storage {
    torch::Tensor tensor;
    const void* address;
    std::vector<int64_t> shape;
    at::ScalarType dtype;
  };
  std::vector<Storage> storage;
  torch::Tensor valid, round_valid, execution_control;
  torch::Tensor source_offsets, source_apps;
  torch::Tensor unpruned_edges;  // Private native schema certificate, BLOCK-owned.
  SemanticUnprunedSupport support{};
  torch::Tensor prepared_cuts, prepared_cut_ranges;
  bool source_borrowed = false;
  bool columns_borrowed = false;
  std::shared_ptr<PlannerScalarContext> scalar;
};

PlannerSemanticRound planner_semantic_round_view(const PlannerSemanticContext& s) {
  const auto& o = s.output;
  const auto& m = s.columns;
  return {{o[0].data_ptr<int64_t>(), o[1].data_ptr<int64_t>(), o[2].data_ptr<int64_t>(),
      s.columns_borrowed ? nullptr : m[0].data_ptr<int64_t>(),
      s.columns_borrowed ? nullptr : m[1].data_ptr<int64_t>(), m[2].data_ptr<int64_t>(), o[2].size(0), m[2].size(0),
      s.witness[2].data_ptr<int32_t>(), s.witness[1].data_ptr<int32_t>(), o[5].data_ptr<int64_t>() + 3,
      s.metadata.group_origins, s.metadata.public_groups, s.valid.data_ptr<int32_t>(),
      s.prepared_cuts.defined() ? s.prepared_cuts.data_ptr<int32_t>() : nullptr,
      s.prepared_cut_ranges.defined() ? s.prepared_cut_ranges.data_ptr<int64_t>() : nullptr,
      s.prepared_cuts.defined() ? s.prepared_cuts.size(1) : 0,
      s.columns_borrowed ? s.support.core_ranges : nullptr,
      s.columns_borrowed ? s.support.event_offsets : nullptr,
      s.columns_borrowed ? s.support.core_count : 0},
      o[5].data_ptr<int64_t>(), s.round_valid.data_ptr<int32_t>(), s.execution_control.data_ptr<int64_t>(), s.scalar.get()};
}

bool semantic_storage_overlaps(const torch::Tensor& a, const torch::Tensor& b) {
  const auto p = reinterpret_cast<uintptr_t>(a.data_ptr()), q = reinterpret_cast<uintptr_t>(b.data_ptr());
  return a.numel() && b.numel() && p < q + b.nbytes() && q < p + a.nbytes();
}

// Compatibility/oracle columns only. Native-produced columns never run this
// size-dependent scan; their invariants belong to the native producer.
__global__ void validate_external_planner_semantic_metadata(OrderedNativeMetadata291 m, OrderedSchemaDevice291 s,
    const int64_t* edges, const int64_t* counts, const int64_t* offsets,
    const int64_t* events, const int64_t* depths, int64_t event_count,
    const int32_t* dictionary_valid, int32_t* valid) {
  __shared__ int okay;
  if (!threadIdx.x) okay = dictionary_valid[0] && offsets[0] == 0 && offsets[m.public_groups] == event_count;
  __syncthreads();
  for (int64_t compact = threadIdx.x; compact < m.groups_count; compact += blockDim.x) {
    const int64_t g = m.group_origins[compact];
    if (g >= m.public_groups || (compact && g <= m.group_origins[compact - 1])) atomicExch(&okay, 0);
  }
  for (int64_t g = threadIdx.x; g < m.public_groups; g += blockDim.x) {
    const int64_t lo = m.group_offsets[g], hi = m.group_offsets[g + 1];
    if (lo < 0 || hi < lo || hi > m.edge_labels || edges[g * 3] < 0 || counts[g] <= 0 ||
        edges[g * 3] > m.cells - counts[g] || edges[g * 3 + 1] < 0 || edges[g * 3 + 2] < 0 ||
        edges[g * 3 + 2] > (INT64_MAX - edges[g * 3 + 1]) / m.cells ||
        offsets[g] < 0 || offsets[g + 1] < offsets[g] || offsets[g + 1] > event_count) {
      atomicExch(&okay, 0); continue;
    }
    for (int64_t j = lo; j < hi; ++j)
      if (m.group_labels[j] < 0 || m.group_labels[j] >= m.labels_count) atomicExch(&okay, 0);
    for (int64_t e = offsets[g]; e < offsets[g + 1]; ++e)
      if (events[e * 2] < 0 || events[e * 2] >= edges[g * 3 + 2] ||
          events[e * 2 + 1] < 0 || depths[e] < 0) atomicExch(&okay, 0);
  }
  for (int64_t l = threadIdx.x; l < m.labels_count; l += blockDim.x)
    if (m.global_labels[l] < 0 || m.global_labels[l] >= s.ordinary_labels + s.special_count) atomicExch(&okay, 0);
  for (int64_t l = threadIdx.x; l < s.ordinary_labels; l += blockDim.x) {
    OrderedNativeMembers291 members{};
    if (!ordered_members_291(s, l, nullptr, 0, false, &members)) atomicExch(&okay, 0);
  }
  __syncthreads();
  if (okay) for (int64_t a = threadIdx.x; a < m.applications; a += blockDim.x) {
    const int64_t compact = m.groups[a];
    if (compact < 0 || compact >= m.groups_count) { atomicExch(&okay, 0); continue; }
    const int64_t g = m.group_origins[compact];
    if (m.sources[a] < edges[g * 3] || m.sources[a] - edges[g * 3] >= counts[g] ||
        m.targets[a] < 0 || m.targets[a] >= m.cells) atomicExch(&okay, 0);
  }
  __syncthreads();
  if (!threadIdx.x) valid[0] = okay;
}

__global__ void semantic_full_round_guard(const int32_t* valid, int64_t* control, int32_t* round_valid,
    int64_t* execution, const int64_t* weighted) {
  if (!weighted_round_enabled(weighted)) {
    execution[0] = weighted[0]; execution[1] = weighted[1]; return;
  }
  if (!valid[0]) control[0] = -3;
  round_valid[0] = valid[0] && control[0] == 1;
  execution[0] = control[0]; execution[1] = weighted ? weighted[1] : 0;
}

__global__ void validate_signed_marginal_recipe(const int64_t* globals, NativeIndexColumn native_globals,
    const int64_t* defaults, const int64_t* overrides, const int64_t* previous,
    const int64_t* spans, const int64_t* offsets, const int64_t* members,
    const int64_t* ordinary, const int64_t* specials, const int64_t* special_labels,
    int64_t l, int64_t d, int64_t t, int64_t m, int64_t k, int64_t o, int64_t s,
    int64_t vocabulary, int32_t* valid) {
  // BLOCK setup only. Native descriptor validation already bounds each source span.
  if (threadIdx.x || blockIdx.x) return;
  bool okay = valid[0] && offsets[0] == 0 && offsets[m] == k;
  for (int64_t i = 0; i < l; ++i) okay &= globals[i] == native_globals[i];
  for (int64_t i = 0; i < d; ++i) okay &= defaults[i] > 0 && defaults[i] <= l;
  for (int64_t i = 0; i < t; ++i)
    okay &= overrides[i] >= 0 && overrides[i] <= l && previous[i] >= 0 && previous[i] <= l;
  for (int64_t i = 0; i < m; ++i) {
    const int64_t lo = offsets[i], hi = offsets[i + 1];
    if (lo < 0 || hi < lo || hi > k || spans[2 * i] < 0 || spans[2 * i + 1] <= spans[2 * i] ||
        spans[2 * i + 1] > t) { okay = false; continue; }
    for (int64_t j = lo; j < hi; ++j)
      okay &= members[j] >= 0 && members[j] < vocabulary && (j == lo || members[j] >= members[j - 1]);
  }
  for (int64_t i = 0; i < o; ++i)
    okay &= ordinary[i] >= 0 && ordinary[i] < vocabulary && (!i || ordinary[i] >= ordinary[i - 1]);
  for (int64_t i = 0; i < s; ++i)
    okay &= specials[i] >= 0 && specials[i] < vocabulary && (!i || specials[i] > specials[i - 1]) &&
        special_labels[i] > 0 && special_labels[i] <= l;
  valid[0] = okay;
}

void validate_signed_recipe_admission(const FaDecodePlannerDeviceViewV1& v, const torch::Tensor& anchor,
    const std::vector<torch::Tensor>& dictionary_work,
    const std::vector<torch::Tensor>& numerical_output, const std::vector<torch::Tensor>& columns,
    const std::vector<torch::Tensor>& output, const std::vector<torch::Tensor>& witness,
    const std::vector<torch::Tensor>& recipe, uint64_t& bytes,
    size_t& signed_csr_temporary, size_t& signed_scan_temporary) {
  TORCH_CHECK(recipe.empty() || recipe.size() == 10, "signed marginal recipe arity");
  for (size_t i = 0; i < recipe.size(); ++i) {
    const auto& t = recipe[i]; check_int64(t, "signed marginal recipe");
    TORCH_CHECK(t.device() == anchor.device() && t.dim() == (i == 4 ? 2 : 1),
        "signed marginal recipe device/shape");
    TORCH_CHECK(t.storage_offset() * t.element_size() + t.nbytes() <= t.storage().nbytes(),
        "signed marginal recipe storage range");
    const auto address = reinterpret_cast<uintptr_t>(t.data_ptr());
    TORCH_CHECK(!t.nbytes() || address + t.nbytes() <= v.device_address ||
        address >= v.device_address + v.logical_bytes, "signed marginal recipe aliases native slab");
    for (size_t j = 0; j < i; ++j)
      TORCH_CHECK(!semantic_storage_overlaps(t, recipe[j]), "signed marginal recipe alias");
    for (const auto* values : std::array<const std::vector<torch::Tensor>*, 5>{
        &columns, &output, &witness, &numerical_output, &dictionary_work})
      for (const auto& other : *values)
        TORCH_CHECK(!semantic_storage_overlaps(t, other), "signed marginal recipe aliases metadata/output");
    bytes += t.nbytes();
  }
  if (!recipe.empty()) {
    TORCH_CHECK(recipe[0].numel() == int64_t(v.sampling_label_count) && recipe[2].numel() == recipe[3].numel() &&
        recipe[4].size(1) == 2 && recipe[5].numel() == recipe[4].size(0) + 1 && recipe[8].numel() == recipe[9].numel(),
        "signed marginal recipe dimensions changed");
    bytes += 8 * v.horizon * (recipe[0].numel() + 2 + recipe[1].numel() + 2 * recipe[2].numel());
    TORCH_CHECK(recipe[0].numel() <= INT32_MAX && recipe[2].numel() <= INT32_MAX,
        "signed marginal recipe index overflow");
    signed_csr_temporary = stable_application_csr_bytes(v.sampling_edge_label_count);
    if (v.horizon == 1 && recipe[2].numel())
      C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, signed_scan_temporary,
          static_cast<const double*>(nullptr), static_cast<double*>(nullptr), recipe[2].numel()));
    // Peak includes the setup-only keys/CSR sort workspace as well as the
    // resident incidence and H=1 scan scratch. No allocator is needed at run.
    bytes += 8 * (recipe[0].numel() + 1) + 24 * v.sampling_edge_label_count +
        signed_csr_temporary + signed_scan_temporary;
  }
}

std::shared_ptr<SignedMarginalWorkspace> build_signed_marginal_workspace(
    const FaDecodePlannerDeviceViewV1& v, const torch::Tensor& anchor, int64_t vocabulary,
    const OrderedNativeMetadata291& native_metadata, int32_t* valid,
    const std::vector<torch::Tensor>& recipe, uint64_t bytes,
    size_t signed_csr_temporary, size_t signed_scan_temporary, cudaStream_t stream) {
  const int64_t h = v.horizon, g = v.sampling_public_group_count;
  auto signed_marginal = std::make_shared<SignedMarginalWorkspace>();
  auto& r = *signed_marginal;
  r.recipe = recipe;
  for (const auto& t : recipe) {
    r.versions.push_back(t._version()); r.addresses.push_back(t.data_ptr()); r.shapes.push_back(t.sizes().vec());
  }
  const auto numeric_options = anchor.options().dtype(torch::kFloat64);
  r.labels = torch::empty({h, recipe[0].numel() + 1}, numeric_options);
  r.defaults = torch::empty({h, recipe[1].numel()}, numeric_options);
  r.base = torch::empty({h}, numeric_options);
  r.terms = torch::empty({h, recipe[2].numel()}, numeric_options);
  r.prefix = torch::empty_like(r.terms);
  r.incidence_offsets = torch::empty({recipe[0].numel() + 1}, recipe[0].options());
  const auto ints = recipe[0].options().dtype(torch::kInt32);
  r.incidence_groups = torch::empty({int64_t(v.sampling_edge_label_count)}, ints);
  r.incidence_permutation = torch::empty_like(r.incidence_groups);
#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 9 && TORCH_VERSION_PATCH == 1 && CUB_VERSION == 200700
  r.guarded_scan = make_signed_scan_context(r.defaults, r.base, r.terms, r.prefix);
  // Reuse the one exact CUB backing, not a duplicate H=1 temporary.
  r.scan_temporary = r.guarded_scan->temporary;
  if (bytes + r.guarded_scan->global.nbytes() + r.guarded_scan->semaphores.nbytes() +
      r.scan_temporary.nbytes() - signed_scan_temporary > kNativeLayoutMaxBytes) return nullptr;
#else
  r.scan_temporary = torch::empty({int64_t(signed_scan_temporary)}, recipe[0].options().dtype(torch::kUInt8));
#endif
  validate_signed_marginal_recipe<<<1, 1, 0, stream>>>(
      recipe[0].data_ptr<int64_t>(), native_metadata.global_labels,
      recipe[1].data_ptr<int64_t>(), recipe[2].data_ptr<int64_t>(), recipe[3].data_ptr<int64_t>(),
      recipe[4].data_ptr<int64_t>(), recipe[5].data_ptr<int64_t>(), recipe[6].data_ptr<int64_t>(),
      recipe[7].data_ptr<int64_t>(), recipe[8].data_ptr<int64_t>(), recipe[9].data_ptr<int64_t>(),
      recipe[0].numel(), recipe[1].numel(), recipe[2].numel(), recipe[4].size(0), recipe[6].numel(),
      recipe[7].numel(), recipe[8].numel(), vocabulary, valid);
  auto keys = torch::zeros_like(r.incidence_groups);
  auto csr = allocate_application_csr(v.sampling_edge_label_count, signed_csr_temporary, recipe[0].options());
  signed_marginal_incidence_keys<<<(g + 255) / 256, 256, 0, stream>>>(
      native_metadata.group_offsets, native_metadata.group_labels, native_metadata.group_origins,
      keys.data_ptr<int32_t>(), r.incidence_groups.data_ptr<int32_t>(), v.group_count, g, valid);
  C10_CUDA_CHECK(fa_decode::solver::BuildStableApplicationCsr(keys.data_ptr<int32_t>(), v.sampling_edge_label_count,
      recipe[0].numel(), r.incidence_offsets.data_ptr<int64_t>(), r.incidence_permutation.data_ptr<int32_t>(),
      valid, csr.view, stream));
  return signed_marginal;
}

bool prepare_planner_full_signed_queries(py::capsule capsule, const std::vector<torch::Tensor>& recipe) {
  auto* full = static_cast<PlannerFullContext*>(PyCapsule_GetPointer(capsule.ptr(), kPlannerFullContext));
  TORCH_CHECK(full && (full->mode & 4) && !full->semantic && !full->signed_marginal && recipe.size() == 10,
      "signed Full query owner/recipe changed");
  auto* d = full->dictionary;
  const auto& v = d->view;
  const auto& anchor = d->work[11];
  const c10::cuda::CUDAGuard guard(anchor.device());
  const auto stream = at::cuda::getCurrentCUDAStream(anchor.get_device()).stream();
  FaDecodePlannerDeviceViewV1 now{};
  TORCH_CHECK(WaitPlannerView(d->bridge, reinterpret_cast<uintptr_t>(stream), &now) == 5,
      "signed Full ticket stale/canceled");
  PlannerConsumptionGuard consumption(d->bridge, stream);
  TORCH_CHECK(now.device_address == v.device_address && now.input_bytes == v.input_bytes &&
      now.horizon == v.horizon && now.group_count == v.group_count && now.cell_count == v.cell_count,
      "signed Full native descriptor changed");
  if (!v.sampling_public_group_count || !v.sampling_label_count) return false;
  uint64_t bytes = v.logical_bytes;
  for (const auto& t : full->output) bytes += t.nbytes();
  for (const auto& t : d->work) bytes += t.nbytes();
  for (size_t i = 1; i < d->inputs.size(); ++i) bytes += d->inputs[i].nbytes();
  bytes += d->csr.columns.nbytes() + d->csr.temporary.nbytes() + d->application_permutation.nbytes();
  const std::vector<torch::Tensor> extra{full->source_offsets, full->source_apps, full->group_offsets, full->group_apps};
  for (const auto& t : extra) bytes += t.nbytes();
  size_t csr_bytes = 0, scan_bytes = 0;
  validate_signed_recipe_admission(v, anchor, d->work, full->output, extra, {}, {}, recipe, bytes, csr_bytes, scan_bytes);
  if (bytes > kNativeLayoutMaxBytes) return false;
  const auto span = [&](uint64_t offset, uint64_t count, uint64_t width) -> void* {
    TORCH_CHECK((v.sampling_index_bytes == 4 || v.sampling_index_bytes == 8) && width && offset % width == 0 && offset <= v.input_bytes && count <= (v.input_bytes - offset) / width,
        "signed Full span exceeds transfer");
    return reinterpret_cast<void*>(v.device_address + offset);
  };
  OrderedNativeMetadata291 metadata{};
  metadata.group_offsets = {span(v.sampling_group_offsets, v.sampling_public_group_count + 1, v.sampling_index_bytes), v.sampling_index_bytes};
  metadata.group_labels = {span(v.sampling_group_labels_offset, v.sampling_edge_label_count, v.sampling_index_bytes), v.sampling_index_bytes};
  metadata.global_labels = {span(v.sampling_global_labels_offset, v.sampling_label_count, v.sampling_index_bytes), v.sampling_index_bytes};
  metadata.group_origins = static_cast<uint32_t*>(span(v.sampling_group_origins_offset, v.group_count, 4));
  auto prepared = build_signed_marginal_workspace(v, anchor, d->vocabulary, metadata, anchor.data_ptr<int32_t>(),
      recipe, bytes, csr_bytes, scan_bytes, stream);
  if (!prepared) return false;
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(consumption.Finish() == 5, "signed Full setup consumption failed");
  full->signed_marginal = std::move(prepared);
  return true;
}

bool prepare_planner_semantic_metadata(const PlannerSemanticOwnerView& owner,
    std::shared_ptr<PlannerSemanticContext>& semantic_owner,
    std::shared_ptr<SignedMarginalWorkspace>* signed_owner,
    const std::vector<torch::Tensor>& numerical_output,
    const std::vector<torch::Tensor>& numerical_extra, py::capsule schema_capsule,
    const std::vector<torch::Tensor>& columns, const std::vector<torch::Tensor>& output,
    const std::vector<torch::Tensor>& witness, int64_t cells, int64_t start,
    const std::vector<torch::Tensor>& recipe,
    py::object native_columns = py::none()) {
  const auto* d = &owner;
  auto* schema = static_cast<OrderedSchemaContext291*>(PyCapsule_GetPointer(schema_capsule.ptr(), kOrderedSchema291));
  TORCH_CHECK(d->bridge && schema && !semantic_owner && (signed_owner || recipe.empty()),
      "native semantic context owner changed");
  const auto& anchor = d->anchor;
  const auto& v = d->view;
  const bool native_produced = !native_columns.is_none();
  const bool compact = native_produced && v.semantic.groups;
  TORCH_CHECK(cells == v.cell_count && start == v.start_cell && columns.size() == (compact ? 4 : 5) &&
      output.size() == 6 && witness.size() == 7 && schema->columns[0].device() == anchor.device(),
      "native semantic metadata owner/geometry changed");
  if (native_produced) {
    TORCH_CHECK(PyCapsule_IsValid(native_columns.ptr(), kPlannerSemanticColumnsOwner),
        "semantic columns require native producer ownership");
    const auto* producer = static_cast<PlannerSemanticColumnsOwner*>(
        PyCapsule_GetPointer(native_columns.ptr(), kPlannerSemanticColumnsOwner));
    TORCH_CHECK(producer->bridge == d->bridge && producer->columns.size() == columns.size(),
        "semantic columns changed native BLOCK owner");
    for (size_t i = 0; i < columns.size(); ++i)
      TORCH_CHECK(columns[i].unsafeGetTensorImpl() == producer->columns[i].unsafeGetTensorImpl() &&
          columns[i]._version() == producer->versions[i], "immutable native semantic columns changed");
  }
  const c10::cuda::CUDAGuard guard(anchor.device());
  const auto stream = at::cuda::getCurrentCUDAStream(anchor.get_device()).stream();
  FaDecodePlannerDeviceViewV1 now{};
  TORCH_CHECK(WaitPlannerView(d->bridge, reinterpret_cast<uintptr_t>(stream), &now) == 5,
      "semantic setup ticket stale/canceled");
  PlannerConsumptionGuard consumption(d->bridge, stream);
  FaDecodePlannerSamplingSchemaV1 raw{};
  TORCH_CHECK(d->bridge->sampling_schema(d->bridge->context, &raw) == 5 && raw.identity == schema->identity,
      "semantic universal schema owner differs");
  for (int i = 0; i < 8; ++i) TORCH_CHECK(raw.counts[i] == schema->counts[i], "semantic schema columns changed");
  if (!v.sampling_public_group_count || (!v.sampling_label_count &&
      !(native_produced && v.semantic.groups && recipe.empty()))) return false;
  uint64_t bytes = v.logical_bytes;
  // Charge the complete already-owned numeric/dictionary workspace, excluding
  // only the caller's round probability matrix (not retained by this owner).
  for (const auto& t : numerical_output) bytes += t.nbytes();
  for (const auto& t : d->work) bytes += t.nbytes();
  for (size_t i = 1; i < d->inputs.size(); ++i) bytes += d->inputs[i].nbytes();
  bytes += d->auxiliary_bytes;
  for (const auto& t : numerical_extra)
    bytes += t.nbytes();
  for (size_t i = 0; i < columns.size(); ++i) {
    const auto& t = columns[i];
    if (compact && i == 1) {
      check_cuda_contiguous(t, "semantic event offsets");
      TORCH_CHECK(t.scalar_type() == torch::kUInt32, "native semantic offsets must be uint32");
    } else check_int64(t, "semantic metadata column");
    TORCH_CHECK(t.device() == anchor.device(), "semantic metadata device differs");
    // Native columns borrow the slab already included in logical_bytes.
    if (!compact) bytes += t.nbytes();
  }
  for (const auto& t : output) { check_int64(t, "semantic prefix output"); bytes += t.nbytes();
    TORCH_CHECK(t.device() == anchor.device(), "semantic output device differs"); }
  for (const auto& t : witness) bytes += t.nbytes();
  size_t signed_csr_temporary = 0, signed_scan_temporary = 0;
  validate_signed_recipe_admission(v, anchor, d->work, numerical_output, columns, output, witness, recipe,
      bytes, signed_csr_temporary, signed_scan_temporary);
  bytes += 16;  // Shared execution control, including positive-query mode.
  const bool borrowed_source = d->source_offsets && d->source_apps;
  const size_t source_temporary = borrowed_source ? 0 : stable_application_csr_bytes(v.application_count);
  if (!borrowed_source) bytes += 4ULL * (v.cell_count + 1) + 16ULL * v.application_count + source_temporary;
  bytes += uint64_t(v.horizon) * (4ULL * v.semantic.max_core_groups + (v.semantic.max_core_groups ? 16 : 0));
  if (bytes > kNativeLayoutMaxBytes) return false;
  const int64_t g = v.sampling_public_group_count, h = v.horizon, capacity = output[2].size(0);
  TORCH_CHECK(columns[0].dim() == 2 && columns[0].size(0) == (compact ? v.semantic.cores : g) &&
      columns[0].size(1) == (compact ? 6 : 3) &&
      columns[1].dim() == 1 && columns[1].numel() == g + 1 && columns[2].dim() == 2 && columns[2].size(1) == 2 &&
      columns[3].dim() == 1 && columns[3].numel() == columns[2].size(0) &&
      (compact || (columns[4].dim() == 1 && columns[4].numel() == g)) &&
      output[0].sizes() == at::IntArrayRef({h}) && output[1].sizes() == at::IntArrayRef({h + 1}) &&
      output[2].sizes() == at::IntArrayRef({capacity, 3}) && output[3].sizes() == at::IntArrayRef({capacity}) &&
      output[4].sizes() == output[3].sizes() && output[5].sizes() == at::IntArrayRef({4}),
      "semantic metadata/output shape differs");
  check_int32(witness[1], "semantic minimum"); check_int32(witness[2], "semantic loss rows");
  TORCH_CHECK(witness[1].dim() == 0 && witness[2].sizes() == at::IntArrayRef({2, cells}) &&
      witness[1].device() == anchor.device() && witness[2].device() == anchor.device(),
      "semantic witness output differs");
  const auto span = [&](uint64_t offset, uint64_t count, uint64_t width) -> void* {
    TORCH_CHECK((v.sampling_index_bytes == 4 || v.sampling_index_bytes == 8) && width && offset % width == 0 && offset <= v.input_bytes && count <= (v.input_bytes - offset) / width,
        "semantic ticket span exceeds transfer");
    return reinterpret_cast<void*>(v.device_address + offset);
  };
  auto s = std::make_shared<PlannerSemanticContext>();
  if (v.predicate_count) {
    TORCH_CHECK(v.packed_class_count && v.packed_row_byte_count ==
        uint64_t(v.packed_class_count) * ((uint64_t(v.predicate_count) + 7) / 8),
        "unpruned semantic predicate geometry changed");
    FaDecodePlannerWeightedMetadataV1 r{};
    if (v.semantic.cores) {
      TORCH_CHECK(v.semantic.groups == g, "semantic public group namespace changed");
      s->support.core_ranges = static_cast<const int64_t*>(span(v.semantic.core_ranges_offset, 6ULL * v.semantic.cores, 8));
      s->support.public_predicates = static_cast<const uint32_t*>(span(v.semantic.edge_predicates_offset, g, 4));
      s->support.core_count = v.semantic.cores;
      s->support.core_stride = 6;
      if (compact) s->support.event_offsets = static_cast<const uint32_t*>(span(v.semantic.columns[1], g + 1, 4));
    } else if (weighted_metadata_live(d->bridge, v, &r) && r.edge_predicate_ids) {
      if (24ULL * g > kNativeLayoutMaxBytes - bytes) return false;
      bytes += 24ULL * g;
      py::gil_scoped_release release;
      std::vector<int64_t> certificate;
      certificate.reserve(3 * g);
      for (uint64_t i = 0; i < r.active_core_count; ++i) {
        const auto core = r.active_cores[i];
        TORCH_CHECK(core < r.core_count, "unpruned semantic source core changed");
        const int64_t first = r.core_offsets[core], count = r.core_offsets[core + 1] - first;
        TORCH_CHECK(first >= 0 && count > 0 && first <= cells - count,
            "unpruned semantic source range changed");
        for (uint64_t e = r.edge_offsets[core]; e < r.edge_offsets[core + 1]; ++e) {
          TORCH_CHECK(e < r.edge_count && r.edge_predicate_ids[e] < v.predicate_count,
              "unpruned semantic predicate namespace changed");
          certificate.push_back(first); certificate.push_back(count);
          certificate.push_back(r.edge_predicate_ids[e]);
        }
      }
      TORCH_CHECK(certificate.size() == 3 * g, "unpruned semantic edge enumeration changed");
      s->unpruned_edges = weighted_ids(std::array<std::vector<int64_t>, 1>{std::move(certificate)}, anchor)[0];
      s->support.edges = s->unpruned_edges.data_ptr<int64_t>();
    }
    s->support.rows = reinterpret_cast<const uint8_t*>(v.device_address + v.packed_rows_offset);
    s->support.tokens = reinterpret_cast<const uint32_t*>(v.device_address + v.token_ids_offset);
    s->support.classes = reinterpret_cast<const uint32_t*>(v.device_address + v.token_class_ids_offset);
    s->support.group_predicates = reinterpret_cast<const uint32_t*>(v.device_address + v.group_predicate_ids_offset);
    s->support.token_count = v.token_id_count;
    s->support.class_count = v.packed_class_count;
    s->support.row_bytes = v.packed_row_byte_count / v.packed_class_count;
  }
  s->schema_owner = schema_capsule; s->schema = schema;
  s->columns_borrowed = compact;
  s->columns = columns; s->output = output; s->witness = witness;
  for (const auto& t : columns) s->versions.push_back(t._version());
  const auto remember = [&](const torch::Tensor& t) {
    s->storage.push_back({t, t.data_ptr(), t.sizes().vec(), t.scalar_type()});
  };
  for (const auto& t : columns) remember(t);
  for (const auto& t : output) remember(t);
  remember(witness[1]); remember(witness[2]);
  for (size_t i = columns.size(); i < s->storage.size(); ++i) {
    const auto& t = s->storage[i].tensor;
    for (size_t j = 0; j < i; ++j)
      TORCH_CHECK(!semantic_storage_overlaps(t, s->storage[j].tensor), "semantic output aliases metadata/output");
    for (const auto& full : numerical_output)
      TORCH_CHECK(!semantic_storage_overlaps(t, full), "semantic output aliases numeric output");
    for (const auto& value : d->work)
      TORCH_CHECK(!semantic_storage_overlaps(t, value), "semantic output aliases MAP workspace");
    // Full owns its round probability input separately and deliberately
    // clears dictionary.inputs[0]; MAP retains all five exact backings.
    for (const auto& value : d->inputs) if (value.defined())
      TORCH_CHECK(!semantic_storage_overlaps(t, value), "semantic output aliases MAP input");
  }
  // Compatibility packet/head/tail and status_pair intentionally alias one
  // another, but none of their writable views may borrow numeric input.
  for (const auto& t : witness) for (const auto& value : d->inputs) if (value.defined())
    TORCH_CHECK(!semantic_storage_overlaps(t, value), "semantic witness aliases MAP input");
  s->metadata = {d->dictionary.sources, d->dictionary.targets, d->dictionary.groups,
      {v.sampling_label_count ? span(v.sampling_group_offsets, g + 1, v.sampling_index_bytes) : nullptr, v.sampling_index_bytes},
      {span(v.sampling_group_labels_offset, v.sampling_edge_label_count, v.sampling_index_bytes), v.sampling_index_bytes},
      {span(v.sampling_global_labels_offset, v.sampling_label_count, v.sampling_index_bytes), v.sampling_index_bytes},
      static_cast<uint32_t*>(span(v.sampling_group_origins_offset, v.group_count, 4)),
      nullptr, cells, v.application_count, v.group_count, g, v.sampling_label_count, v.sampling_edge_label_count, start};
  s->valid = torch::empty({}, anchor.options());
  s->round_valid = torch::empty({}, anchor.options());
  s->execution_control = torch::empty({2}, anchor.options().dtype(torch::kInt64));
  remember(s->execution_control);
  if (v.semantic.max_core_groups) {
    s->prepared_cuts = torch::empty({h, int64_t(v.semantic.max_core_groups)}, anchor.options().dtype(torch::kInt32));
    s->prepared_cut_ranges = torch::empty({h, 2}, anchor.options().dtype(torch::kInt64));
    remember(s->prepared_cuts); remember(s->prepared_cut_ranges);
  }
  if (native_produced) {
    // Inherit the existing numeric dictionary status; never re-walk groups,
    // schema membership descriptors or applications at semantic admission.
    C10_CUDA_CHECK(cudaMemcpyAsync(s->valid.data_ptr<int32_t>(), anchor.data_ptr<int32_t>(),
        sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
  } else {
    validate_external_planner_semantic_metadata<<<1, 256, 0, stream>>>(s->metadata, schema->view,
        columns[0].data_ptr<int64_t>(), columns[4].data_ptr<int64_t>(), columns[1].data_ptr<int64_t>(),
        columns[2].data_ptr<int64_t>(), columns[3].data_ptr<int64_t>(), columns[2].size(0),
        anchor.data_ptr<int32_t>(), s->valid.data_ptr<int32_t>());
  }
  if (borrowed_source) {
    TORCH_CHECK(d->source_offsets->scalar_type() == torch::kInt32 &&
        d->source_apps->scalar_type() == torch::kInt32 &&
        d->source_offsets->numel() == cells + 1 && d->source_apps->numel() == int64_t(v.application_count),
        "semantic borrowed source CSR geometry");
    s->source_offsets = *d->source_offsets; s->source_apps = *d->source_apps;
    s->source_borrowed = true;
  } else {
    s->source_offsets = torch::empty({cells + 1}, anchor.options());
    s->source_apps = torch::empty({int64_t(v.application_count)}, anchor.options());
    auto scratch = allocate_application_csr(v.application_count, source_temporary, anchor.options());
    C10_CUDA_CHECK(fa_decode::solver::BuildStableApplicationCsr(s->metadata.sources, v.application_count, cells,
        s->source_offsets.data_ptr<int32_t>(), s->source_apps.data_ptr<int32_t>(),
        s->valid.data_ptr<int32_t>(), scratch.view, stream));
  }
  remember(s->source_offsets); remember(s->source_apps);
  auto signed_marginal = recipe.empty() ? nullptr : build_signed_marginal_workspace(
      v, anchor, d->vocabulary, s->metadata, s->valid.data_ptr<int32_t>(), recipe, bytes,
      signed_csr_temporary, signed_scan_temporary, stream);
  if (!recipe.empty() && !signed_marginal) return false;
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(consumption.Finish() == 5, "semantic setup consumption failed");
  semantic_owner = std::move(s);
  if (signed_owner) *signed_owner = std::move(signed_marginal);
  return true;
}

bool prepare_planner_full_semantic(py::capsule capsule, py::capsule schema_capsule,
    const std::vector<torch::Tensor>& columns, const std::vector<torch::Tensor>& output,
    const std::vector<torch::Tensor>& witness, int64_t cells, int64_t start,
    const std::vector<torch::Tensor>& recipe, py::object native_columns = py::none()) {
  auto* context = static_cast<PlannerFullContext*>(PyCapsule_GetPointer(capsule.ptr(), kPlannerFullContext));
  TORCH_CHECK(context && context->mode == 15, "native semantic context owner/mode changed");
  auto owner = planner_semantic_owner(context->dictionary);
  owner.source_offsets = &context->source_offsets; owner.source_apps = &context->source_apps;
  return prepare_planner_semantic_metadata(owner, context->semantic, &context->signed_marginal,
      context->output, {context->source_offsets, context->source_apps, context->group_offsets, context->group_apps},
      schema_capsule, columns, output, witness, cells, start, recipe, native_columns);
}



bool prepare_planner_viterbi_semantic(py::capsule capsule, py::capsule schema_capsule,
    const std::vector<torch::Tensor>& columns, const std::vector<torch::Tensor>& output,
    const std::vector<torch::Tensor>& witness, int64_t cells, int64_t start,
    py::object native_columns = py::none()) {
  auto* context = static_cast<PlannerViterbiContext*>(PyCapsule_GetPointer(capsule.ptr(), kPlannerViterbiContext));
  TORCH_CHECK(context, "native semantic MAP context owner changed");
  return prepare_planner_semantic_metadata(planner_semantic_owner(context), context->semantic, nullptr, {}, {},
      schema_capsule, columns, output, witness, cells, start, {}, native_columns);
}

std::pair<PlannerViterbiContext*, PlannerSemanticContext*> scalar_context_owner(const py::capsule& capsule, bool full) {
  if (full) {
    auto* c = static_cast<PlannerFullContext*>(PyCapsule_GetPointer(capsule.ptr(), kPlannerFullContext));
    TORCH_CHECK(c && c->semantic && c->mode == 15, "scalar Full owner/mode changed");
    return {c->dictionary, c->semantic.get()};
  }
  auto* c = static_cast<PlannerViterbiContext*>(PyCapsule_GetPointer(capsule.ptr(), kPlannerViterbiContext));
  TORCH_CHECK(c && c->semantic, "scalar MAP owner changed");
  return {c, c->semantic.get()};
}

int64_t planner_semantic_reserved_bytes(const py::capsule& capsule, bool full) {
  const auto owners = scalar_context_owner(capsule, full);
  const auto* d = owners.first; const auto* m = owners.second;
  // Same owner accounting as make_planner_numerical_context: the dense
  // caller scores are NOT a native layout allocation. Universal vocabulary
  // views are borrowed too. Native slab/CSR/DP and added scalar storage count.
  int64_t bytes = d->view.logical_bytes;
  for (const auto& t : d->work) bytes += t.nbytes();
  for (size_t i = 1; i < d->inputs.size(); ++i) if (d->inputs[i].defined()) bytes += d->inputs[i].nbytes();
  bytes += d->csr.columns.nbytes() + d->csr.temporary.nbytes() + d->application_permutation.nbytes();
  if (!m->columns_borrowed) for (const auto& t : m->columns) bytes += t.nbytes();
  if (m->unpruned_edges.defined()) bytes += m->unpruned_edges.nbytes();
  for (const auto& t : m->output) bytes += t.nbytes();
  for (const auto& t : m->witness) bytes += t.nbytes();
  if (!m->source_borrowed) bytes += m->source_offsets.nbytes() + m->source_apps.nbytes();
  if (full) {
    auto* f = static_cast<PlannerFullContext*>(PyCapsule_GetPointer(capsule.ptr(), kPlannerFullContext));
    for (const auto& t : f->output) bytes += t.nbytes();
    for (const auto& t : {f->source_offsets, f->source_apps, f->group_offsets, f->group_apps}) bytes += t.nbytes();
    if (f->signed_marginal) {
      const auto& r = *f->signed_marginal;
      for (const auto& t : r.recipe) bytes += t.nbytes();
      for (const auto& t : {r.labels, r.defaults, r.base, r.terms, r.prefix, r.incidence_offsets,
          r.incidence_groups, r.incidence_permutation, r.scan_temporary}) if (t.defined()) bytes += t.nbytes();
      if (r.guarded_scan) bytes += r.guarded_scan->global.nbytes() + r.guarded_scan->semaphores.nbytes();
    }
  }
  return bytes;
}

int64_t planner_scalar_reserved_bytes(const py::capsule& capsule, bool full) {
  const auto owners = scalar_context_owner(capsule, full);
  const auto* d = owners.first; const auto* m = owners.second;
  const int64_t h = d->view.horizon, c = d->view.cell_count, a = d->view.application_count, g = d->view.group_count;
  TORCH_CHECK(c <= kGlobalViterbiCells / 3 && a <= INT32_MAX / 13 && g <= INT32_MAX / 13,
      "scalar product exceeds int32 index representation");
  int64_t bytes = planner_semantic_reserved_bytes(capsule, full);
  bytes += 13 * a * 12 + (3 * c + 1) * 4 + 3 * c;  // product
  bytes += (h + 1) * 3 * c * 24 + viterbi_rank_elements(3 * c) * 8 + 6 * c * 4;
  bytes += h * 3 * g * 16 + 18 * h + m->output[2].nbytes() + 2 * m->metadata.public_groups + 8;
  return bytes;
}

bool prepare_planner_scalar_context(const py::capsule& capsule, bool full,
    const std::vector<torch::Tensor>& vocabulary, const std::vector<torch::Tensor>& scratch,
    torch::Tensor spans, torch::Tensor status, torch::Tensor flags, int64_t call_end) {
  const auto owners = scalar_context_owner(capsule, full);
  auto* d = owners.first; auto* m = owners.second;
  const auto owner = planner_semantic_owner(d);
  TORCH_CHECK(!m->scalar && vocabulary.size() == 4 && scratch.size() == 4, "scalar BLOCK owner/arity");
  const int64_t h = owner.view.horizon, c = owner.view.cell_count, a = owner.view.application_count, g = owner.view.group_count;
  check_int64(spans, "scalar span owner"); check_int64(status, "scalar status owner"); check_bool(flags, "scalar flags");
  TORCH_CHECK(spans.sizes() == at::IntArrayRef({h, 3}) && status.sizes() == at::IntArrayRef({2}) &&
      flags.sizes() == at::IntArrayRef({m->metadata.public_groups, 2}), "scalar BLOCK evidence geometry");
  const int64_t capacity = scratch[0].numel();
  TORCH_CHECK(capacity > 0 && scratch[0].dim() == 1 && scratch[1].sizes() == at::IntArrayRef({capacity}) &&
      scratch[2].sizes() == at::IntArrayRef({capacity, 3}) && scratch[3].sizes() == at::IntArrayRef({capacity}),
      "scalar scratch geometry");
  for (int i = 0; i < 4; ++i) {
    check_cuda_contiguous(vocabulary[i], "scalar vocabulary"); check_cuda_contiguous(scratch[i], "scalar scratch");
    TORCH_CHECK(vocabulary[i].dim() == 1 && vocabulary[i].scalar_type() == (i == 3 ? torch::kUInt8 : torch::kInt64) &&
        scratch[i].scalar_type() == (i == 0 ? torch::kUInt8 : torch::kInt64), "scalar byte owner dtype");
  }
  TORCH_CHECK(vocabulary[1].numel() == vocabulary[0].numel() && vocabulary[2].numel() == vocabulary[0].numel() + 1,
      "scalar vocabulary geometry");
  int64_t bytes = planner_scalar_reserved_bytes(capsule, full) + spans.nbytes() + status.nbytes();
  for (const auto& t : scratch) bytes += t.nbytes();
  if (bytes > kNativeLayoutMaxBytes) return false;
  auto s = std::make_shared<PlannerScalarContext>();
  s->vocabulary = vocabulary; s->scratch = scratch; s->spans = spans; s->status = status; s->flags = flags; s->call_end = call_end;
  const auto anchor = m->output[0];
  const auto integers = anchor.options().dtype(torch::kInt32);
  const auto longs = anchor.options().dtype(torch::kInt64);
  const auto doubles = anchor.options().dtype(torch::kFloat64);
  const auto booleans = anchor.options().dtype(torch::kBool);
  s->product = {torch::empty({13 * a}, integers), torch::empty({13 * a}, integers), torch::empty({13 * a}, integers),
      torch::empty({3 * c + 1}, integers), torch::empty({3 * c}, booleans)};
  s->dp = {torch::empty({h + 1, 3 * c}, doubles), torch::empty({h + 1, 3 * c}, longs),
      torch::empty({h + 1, 3 * c}, longs), torch::empty({viterbi_rank_elements(3 * c)}, longs)};
  s->references = torch::empty({h}, longs);
  s->guides = torch::empty_like(m->output[2]); s->losses = torch::empty({2, 3 * c}, integers);
  s->banks = torch::empty({h, 3 * g}, doubles); s->bank_tokens = torch::empty({h, 3 * g}, longs);
  s->sources = torch::empty({h}, longs);
  s->phases = torch::empty({h}, booleans); s->enums = torch::empty({h}, booleans);
  s->product_valid = torch::empty({}, integers); s->round_valid = torch::empty({}, integers);
  const auto remember = [&](const torch::Tensor& t, bool immutable) {
    if (!t.defined()) return;
    TORCH_CHECK(t.device() == anchor.device(), "scalar backing device changed");
    for (const auto& old : s->storage) TORCH_CHECK(!semantic_storage_overlaps(t, old.tensor), "scalar backing aliases itself");
    for (const auto& old : owner.work) TORCH_CHECK(!semantic_storage_overlaps(t, old), "scalar backing aliases numeric owner");
    for (const auto& old : m->output) TORCH_CHECK(!semantic_storage_overlaps(t, old), "scalar backing aliases prefix owner");
    s->storage.push_back({t, t.data_ptr(), t.sizes().vec(), t.scalar_type(), static_cast<uint32_t>(t._version()), immutable});
  };
  for (const auto& t : vocabulary) remember(t, true);
  remember(flags, true);
  for (const auto& t : scratch) remember(t, false);
  for (const auto& t : s->product) remember(t, false);
  for (const auto& t : s->dp) remember(t, false);
  for (const auto& t : {spans, status, s->sources, s->references, s->phases, s->enums, s->guides,
      s->losses, s->banks, s->bank_tokens, s->product_valid, s->round_valid}) remember(t, false);
  const c10::cuda::CUDAGuard guard(anchor.device());
  const auto stream = at::cuda::getCurrentCUDAStream(anchor.get_device()).stream();
  FaDecodePlannerDeviceViewV1 view{};
  TORCH_CHECK(WaitPlannerView(owner.bridge, reinterpret_cast<uintptr_t>(stream), &view) == 5 &&
      view.device_address == owner.view.device_address, "scalar setup lost planner owner");
  PlannerConsumptionGuard consumption(owner.bridge, stream);
  scalar_product_layout_kernel<<<1, 256, 0, stream>>>(d->work[4].data_ptr<int32_t>(), d->work[5].data_ptr<int32_t>(),
      d->work[6].data_ptr<int32_t>(), d->work[1].data_ptr<int32_t>(), d->dictionary.terminal,
      s->product[0].data_ptr<int32_t>(), s->product[1].data_ptr<int32_t>(), s->product[2].data_ptr<int32_t>(),
      s->product[3].data_ptr<int32_t>(), s->product[4].data_ptr<bool>(), s->product_valid.data_ptr<int32_t>(), c, a, g);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(consumption.Finish() == 5, "scalar setup consumption failed");
  m->scalar = std::move(s);
  return true;
}




void launch_planner_cut_dp(PlannerViterbiContext* d, const PlannerSemanticRound& round,
    const double* original, const int64_t* original_tokens, const double* banks, const int64_t* bank_tokens,
    int32_t* status, int64_t* tokens, int32_t* loss, cudaStream_t stream, const int64_t* control) {
  const auto& w = d->work;
  const int64_t h = d->view.horizon, c = d->view.cell_count, g = d->view.group_count;
  auto branch = round.objective;
  branch.result = loss;
  int branch_sort = 1; while (branch_sort < c) branch_sort <<= 1;
  launch_persistent_log_viterbi<true, shared_chain::BranchCutObjective>(stream,
      w[13].data_ptr<double>(), w[14].data_ptr<int64_t>(), w[15].data_ptr<int64_t>(), w[16].data_ptr<int64_t>(),
      original, original_tokens, w[4].data_ptr<int32_t>(), w[5].data_ptr<int32_t>(), w[6].data_ptr<int32_t>(),
      w[1].data_ptr<int32_t>(), d->dictionary.terminal, w[12].data_ptr<bool>(), status, tokens,
      d->view.start_cell, h, c, g, d->view.application_count, d->vocabulary, branch_sort,
      round.valid, branch, round.control, control, round.scalar ? round.scalar->status.data_ptr<int64_t>() : nullptr, true);
  if (!round.scalar) { C10_CUDA_KERNEL_LAUNCH_CHECK(); return; }
  auto& s = *round.scalar;
  branch.guides = s.guides.data_ptr<int64_t>(); branch.loss_rows = s.losses.data_ptr<int32_t>();
  shared_chain::ScalarCutObjective objective{branch, s.spans.data_ptr<int64_t>(), s.status.data_ptr<int64_t>(),
      s.spans.size(0), c, g, branch.guide_count, s.product[4].data_ptr<bool>(), true};
  int sort_count = 1; while (sort_count < 3 * c) sort_count <<= 1;
  launch_persistent_log_viterbi<true, shared_chain::ScalarCutObjective>(stream,
      s.dp[0].data_ptr<double>(), s.dp[1].data_ptr<int64_t>(), s.dp[2].data_ptr<int64_t>(), s.dp[3].data_ptr<int64_t>(),
      banks, bank_tokens, s.product[0].data_ptr<int32_t>(),
      s.product[1].data_ptr<int32_t>(), s.product[2].data_ptr<int32_t>(), s.product[3].data_ptr<int32_t>(),
      s.product[4].data_ptr<bool>(), w[12].data_ptr<bool>(), status, tokens, d->view.start_cell,
      h, 3 * c, 13 * g, 13 * d->view.application_count, d->vocabulary, sort_count, round.valid,
      objective, round.control, control, s.status.data_ptr<int64_t>(), false);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_planner_scalar_witness(PlannerViterbiContext* d, const PlannerSemanticRound& round,
    const torch::Tensor& source, const torch::Tensor& tape, const double* original, const int64_t* original_tokens,
    int32_t* status, int64_t* tokens, bool probability_domain, cudaStream_t stream, const int64_t* control) {
  auto& s = *round.scalar; const auto& w = d->work;
  const int64_t h = d->view.horizon;
  AT_DISPATCH_FLOATING_TYPES(source.scalar_type(), "shared_scalar_banks", [&] {
    launch_scalar_banks(d->dictionary, source.data_ptr<scalar_t>(), w[0].data_ptr<int32_t>(), w[3].data_ptr<int32_t>(),
        reinterpret_cast<uint32_t*>(w[17].data_ptr<int32_t>()), w[7].data_ptr<double>(), w[8].data_ptr<int64_t>(),
        round.valid, d->inputs[2].data_ptr<int32_t>(), d->inputs[1].data_ptr<float>(), w[12].data_ptr<bool>(),
        tape.data_ptr<int64_t>(), s.spans.data_ptr<int64_t>(), s.status.data_ptr<int64_t>(), s.spans.size(0),
        s.references.data_ptr<int64_t>(), original, original_tokens, s.banks.data_ptr<double>(), s.bank_tokens.data_ptr<int64_t>(),
        h, d->vocabulary, probability_domain, stream, control);
  });
  launch_planner_cut_dp(d, round, original, original_tokens, s.banks.data_ptr<double>(), s.bank_tokens.data_ptr<int64_t>(),
      status, tokens, round.objective.result, stream, control);
}

void validate_signed_round_inputs(const SignedMarginalWorkspace& source,
    const torch::Tensor& tape, const torch::Tensor& probabilities, const torch::Tensor& current,
    const int64_t* weighted) {
  const auto check_control = [&](const torch::Tensor& t) {
    if (!weighted || !t.defined() || !t.nbytes()) return;
    const auto a = reinterpret_cast<uintptr_t>(weighted), b = reinterpret_cast<uintptr_t>(t.data_ptr());
    TORCH_CHECK(a + 2 * sizeof(int64_t) <= b || b + t.nbytes() <= a,
        "weighted control aliases semantic backing");
  };
  const auto& recipe = source;
  for (const auto& t : {recipe.labels, recipe.defaults, recipe.base, recipe.terms, recipe.prefix,
      recipe.incidence_offsets, recipe.incidence_groups, recipe.incidence_permutation, recipe.scan_temporary})
    check_control(t);
  if (recipe.guarded_scan) {
    validate_signed_scan(*recipe.guarded_scan);
    check_control(recipe.guarded_scan->global); check_control(recipe.guarded_scan->semaphores);
  }
  for (size_t i = 0; i < recipe.recipe.size(); ++i) {
    const auto& r = recipe.recipe[i];
    check_control(r);
    TORCH_CHECK(r._version() == recipe.versions[i] && r.data_ptr() == recipe.addresses[i] &&
        r.is_contiguous() && r.sizes() == at::IntArrayRef(recipe.shapes[i]) &&
        r.scalar_type() == torch::kInt64 && r.device() == probabilities.device() &&
        r.storage_offset() * r.element_size() + r.nbytes() <= r.storage().nbytes(),
        "immutable marginal recipe changed");
    for (const auto& input : {tape, probabilities, current}) if (input.defined())
        TORCH_CHECK(!semantic_storage_overlaps(r, input), "semantic round input aliases marginal recipe");
  }

}

__global__ void scalar_execution_guard_kernel(const int32_t* product, const int64_t* scalar,
    int32_t* valid, int64_t* execution, const int64_t* weighted) {
  if (!weighted_round_enabled(weighted)) return;
  valid[0] = valid[0] && product[0];
  if (!valid[0] || scalar[0] != 1) execution[0] = 0;
}

// Interpret first-divergence events once for each guide-source outgoing edge.
// No host read and no H x application allocation; all DP policies share cuts.
__global__ void prepare_semantic_cut_rows(shared_chain::BranchCutObjective objective,
    const int64_t* cores, int64_t core_count, int64_t core_stride, int32_t* cuts, int64_t* ranges,
    int64_t stride, int32_t* valid, const int64_t* prefix, const int64_t* weighted) {
  if (!weighted_round_enabled(weighted)) return;
  __shared__ int invalid;
  __shared__ int64_t first, count, selected_core;
  const int64_t p = blockIdx.x;
  if (!threadIdx.x) {
    invalid = 0; first = count = 0; selected_core = -1;
    const auto source = objective.row_sources[p];
    if (valid[0] && prefix[0] == 1 && source >= 0) {
      int64_t lo = 0, hi = core_count;
      while (lo < hi) { const auto mid = lo + (hi - lo) / 2;
        if (cores[core_stride * mid] <= source) lo = mid + 1; else hi = mid; }
      if (lo && source - cores[core_stride * (lo - 1)] < cores[core_stride * (lo - 1) + 1]) {
        selected_core = lo - 1;
        first = cores[core_stride * selected_core + 2]; count = cores[core_stride * selected_core + 3];
      }
      if (count > stride) { invalid = 1; count = 0; }
    }
    ranges[2 * p] = first; ranges[2 * p + 1] = count;
  }
  __syncthreads();
  // The inputs below use public groups already. Disable recursive cache use.
  objective.group_origins = nullptr; objective.prepared_cuts = nullptr;
  for (int64_t g = threadIdx.x; g < count; g += blockDim.x)
    cuts[p * stride + g] = objective.Cut(p, objective.row_sources[p], first + g, &invalid,
        objective.native_cores ? cores + core_stride * selected_core : nullptr);
  __syncthreads();
  if (!threadIdx.x && invalid) atomicExch(valid, 0);
}

PlannerSemanticRound launch_planner_semantic_prefix(PlannerViterbiContext* context,
    const PlannerSemanticContext& s, const SignedMarginalWorkspace* signed_marginal, const torch::Tensor& tape,
    const torch::Tensor& probabilities, const torch::Tensor& current,
    int64_t mask, int64_t del, int64_t split, int64_t argument_begin, bool scalar_guard, cudaStream_t stream,
    const int64_t* weighted) {
  return launch_planner_semantic_prefix(planner_semantic_owner(context), s, signed_marginal, tape,
      probabilities, current, mask, del, split, argument_begin, scalar_guard, stream, weighted);
}

PlannerSemanticRound launch_planner_semantic_prefix(const PlannerSemanticOwnerView& owner,
    const PlannerSemanticContext& s, const SignedMarginalWorkspace* signed_marginal, const torch::Tensor& tape,
    const torch::Tensor& probabilities, const torch::Tensor& current,
    int64_t mask, int64_t del, int64_t split, int64_t argument_begin, bool scalar_guard, cudaStream_t stream,
    const int64_t* weighted) {
  const auto* context = &owner;
  const auto& m = s.columns; const auto& o = s.output;
  const auto& v = context->view;
  const auto check_control = [&](const torch::Tensor& t) {
    if (!weighted || !t.defined() || !t.nbytes()) return;
    const auto a = reinterpret_cast<uintptr_t>(weighted), b = reinterpret_cast<uintptr_t>(t.data_ptr());
    TORCH_CHECK(a + 2 * sizeof(int64_t) <= b || b + t.nbytes() <= a,
        "weighted control aliases semantic backing");
  };
  if (weighted) {
    const auto a = reinterpret_cast<uintptr_t>(weighted);
    TORCH_CHECK(a + 2 * sizeof(int64_t) <= v.device_address || a >= v.device_address + v.logical_bytes,
        "weighted control aliases native slab");
    for (const auto& t : context->work) check_control(t);
    for (const auto& t : s.witness) check_control(t);
  }
  check_int64(tape, "semantic original tape");
  TORCH_CHECK(tape.device() == o[0].device() && tape.sizes() == at::IntArrayRef({int64_t(v.horizon)}),
      "semantic original tape geometry differs");
  for (size_t i = 0; i < m.size(); ++i)
    TORCH_CHECK(m[i]._version() == s.versions[i], "immutable semantic BLOCK metadata changed");
  for (size_t i = 0; i < s.storage.size(); ++i) {
    const auto& saved = s.storage[i]; const auto& t = saved.tensor;
    check_control(t);
    TORCH_CHECK(t.is_contiguous() && t.data_ptr() == saved.address && t.scalar_type() == saved.dtype &&
        t.sizes() == at::IntArrayRef(saved.shape) && t.device() == tape.device() &&
        t.storage_offset() * t.element_size() + t.nbytes() <= t.storage().nbytes(), "semantic storage changed");
    if (i >= m.size()) for (const auto& input : {tape, probabilities, current})
      TORCH_CHECK(!semantic_storage_overlaps(t, input), "semantic round input/output alias");
  }
  auto* scalar = scalar_guard ? s.scalar.get() : nullptr;
  TORCH_CHECK(!s.scalar || scalar_guard, "scalar BLOCK objective changed");
  if (scalar) for (const auto& saved : scalar->storage) {
    const auto& t = saved.tensor;
    check_control(t);
    TORCH_CHECK(t.data_ptr() == saved.address && t.sizes() == at::IntArrayRef(saved.shape) &&
        t.scalar_type() == saved.dtype && t.is_contiguous() && t.device() == tape.device() &&
        t.storage_offset() * t.element_size() + t.nbytes() <= t.storage().nbytes() &&
        (!saved.immutable || t._version() == saved.version), "scalar BLOCK backing changed");
    for (const auto& input : {tape, probabilities, current})
      TORCH_CHECK(!semantic_storage_overlaps(t, input), "scalar round input alias");
  }
  semantic_prefix_guides_kernel<<<1, 256, 0, stream>>>(s.metadata, s.schema->view, tape.data_ptr<int64_t>(), v.horizon,
      mask, del, split, argument_begin, scalar_guard && !scalar,
      s.columns_borrowed ? nullptr : m[0].data_ptr<int64_t>(),
      s.columns_borrowed ? nullptr : m[1].data_ptr<int64_t>(),
      m[2].data_ptr<int64_t>(), m[3].data_ptr<int64_t>(), m[2].size(0), o[2].size(0), o[0].data_ptr<int64_t>(),
      o[1].data_ptr<int64_t>(), o[2].data_ptr<int64_t>(), o[3].data_ptr<int64_t>(), o[4].data_ptr<int64_t>(),
      o[5].data_ptr<int64_t>(), s.valid.data_ptr<int32_t>(), weighted,
      scalar ? scalar->flags.data_ptr<bool>() : nullptr, scalar ? scalar->sources.data_ptr<int64_t>() : nullptr,
      scalar ? scalar->phases.data_ptr<bool>() : nullptr, scalar ? scalar->enums.data_ptr<bool>() : nullptr,
      s.source_offsets.data_ptr<int32_t>(), s.source_apps.data_ptr<int32_t>(),
      s.support);
  if (scalar) {
    const auto& b = scalar->scratch; const auto& vocab = scalar->vocabulary;
    native_scalar_prefix_kernel<<<1, 1, 0, stream>>>(tape.data_ptr<int64_t>(), scalar->sources.data_ptr<int64_t>(),
        scalar->enums.data_ptr<bool>(), o[5].data_ptr<int64_t>(), v.horizon, argument_begin, scalar->call_end,
        vocab[0].data_ptr<int64_t>(), vocab[1].data_ptr<int64_t>(), vocab[2].data_ptr<int64_t>(), vocab[3].data_ptr<uint8_t>(),
        vocab[0].numel(), vocab[3].numel(), {b[0].data_ptr<uint8_t>(), b[1].data_ptr<int64_t>(),
          b[2].data_ptr<int64_t>(), b[3].data_ptr<int64_t>(), b[0].numel()},
        scalar->spans.data_ptr<int64_t>(), scalar->status.data_ptr<int64_t>(), weighted, scalar->phases.data_ptr<bool>());
    scalar_ancestor_cuts_kernel<<<1, 256, 0, stream>>>(o[1].data_ptr<int64_t>(), o[4].data_ptr<int64_t>(),
        o[2].data_ptr<int64_t>(), o[5].data_ptr<int64_t>(), scalar->spans.data_ptr<int64_t>(), scalar->status.data_ptr<int64_t>(),
        scalar->guides.data_ptr<int64_t>(), v.horizon, o[2].size(0), scalar->spans.size(0), weighted);
  }
  semantic_full_round_guard<<<1, 1, 0, stream>>>(s.valid.data_ptr<int32_t>(), o[5].data_ptr<int64_t>(),
      s.round_valid.data_ptr<int32_t>(), s.execution_control.data_ptr<int64_t>(), weighted);
  if (scalar) scalar_execution_guard_kernel<<<1, 1, 0, stream>>>(scalar->product_valid.data_ptr<int32_t>(),
      scalar->status.data_ptr<int64_t>(), s.round_valid.data_ptr<int32_t>(), s.execution_control.data_ptr<int64_t>(), weighted);
  if (s.prepared_cuts.defined()) {
    auto round = planner_semantic_round_view(s);
    if (scalar) round.objective.guides = scalar->guides.data_ptr<int64_t>();
    prepare_semantic_cut_rows<<<v.horizon, 256, 0, stream>>>(round.objective, s.support.core_ranges,
        s.support.core_count, s.support.core_stride, s.prepared_cuts.data_ptr<int32_t>(), s.prepared_cut_ranges.data_ptr<int64_t>(),
        s.prepared_cuts.size(1), s.round_valid.data_ptr<int32_t>(), round.control, weighted);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return planner_semantic_round_view(s);
}






struct OrderedReductionBacking291 {
  std::vector<torch::Tensor> storage;
  OrderedReductionView291 view{};
};

struct SameReductionKey291 {
  __host__ __device__ bool operator()(uint64_t a, uint64_t b) const { return a == b; }
};

size_t ordered_reduction_temporary_bytes_291(int64_t labels) {
  TORCH_CHECK(labels > 0 && labels <= INT32_MAX, "reduction label count overflow");
  size_t sort_bytes = 0, select_bytes = 0;
  C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes,
      static_cast<const uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
      static_cast<const int32_t*>(nullptr), static_cast<int32_t*>(nullptr), int(labels)));
  C10_CUDA_CHECK(cub::DeviceSelect::UniqueByKey(nullptr, select_bytes,
      static_cast<const uint64_t*>(nullptr), static_cast<const int32_t*>(nullptr),
      static_cast<uint64_t*>(nullptr), static_cast<int32_t*>(nullptr),
      static_cast<int32_t*>(nullptr), int(labels), SameReductionKey291{}));
  return std::max(sort_bytes, select_bytes);
}

OrderedReductionBacking291 prepare_ordered_reduction_291(
    OrderedSchemaDevice291 schema, OrderedNativeMetadata291 metadata,
    int64_t horizon, const torch::TensorOptions& options, size_t temporary_bytes,
    int32_t* valid, cudaStream_t stream) {
  TORCH_CHECK(schema.membership_count < INT32_MAX && schema.exclusion_sets < INT32_MAX &&
      schema.special_count <= UINT32_MAX, "reduction membership key overflow");
  const int64_t labels = metadata.labels_count;
  const auto longs = options.dtype(torch::kInt64), ints = options.dtype(torch::kInt32);
  OrderedReductionBacking291 backing;
  backing.storage = {
      torch::empty({labels}, longs), torch::empty({labels}, longs),
      torch::empty({labels}, ints), torch::empty({labels}, ints),
      torch::empty({int64_t(temporary_bytes)}, options.dtype(torch::kUInt8)),
      torch::empty({2, labels}, longs), torch::empty({2, labels}, ints), torch::empty({2}, ints),
      torch::empty({2, labels}, ints), torch::empty({2, horizon, labels}, options.dtype(torch::kFloat64)),
      torch::empty({horizon, labels}, options.dtype(torch::kUInt8))};
  const auto& w = backing.storage;
  auto* keys = reinterpret_cast<uint64_t*>(w[0].data_ptr<int64_t>());
  auto* sorted_keys = reinterpret_cast<uint64_t*>(w[1].data_ptr<int64_t>());
  auto* unique_keys = reinterpret_cast<uint64_t*>(w[5].data_ptr<int64_t>());
  auto* representatives = w[6].data_ptr<int32_t>();
  auto* counts = w[7].data_ptr<int32_t>();
  auto* mapping = w[8].data_ptr<int32_t>();
  for (int mode = 0; mode < 2; ++mode) {
    ordered_reduction_keys_291<<<(labels + 255) / 256, 256, 0, stream>>>(
        schema, metadata.global_labels, labels, mode == 1, keys, w[2].data_ptr<int32_t>(), valid);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    size_t bytes = temporary_bytes;
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(w[4].data_ptr(), bytes, keys, sorted_keys,
        w[2].data_ptr<int32_t>(), w[3].data_ptr<int32_t>(), int(labels), 0, 64, stream));
    bytes = temporary_bytes;
    C10_CUDA_CHECK(cub::DeviceSelect::UniqueByKey(w[4].data_ptr(), bytes,
        sorted_keys, w[3].data_ptr<int32_t>(), unique_keys + mode * labels,
        representatives + mode * labels, counts + mode, int(labels), SameReductionKey291{}, stream));
    ordered_reduction_lookup_291<<<(labels + 255) / 256, 256, 0, stream>>>(
        keys, unique_keys + mode * labels, counts + mode, mapping + mode * labels, labels, valid);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  backing.view = {unique_keys, unique_keys + labels, representatives, representatives + labels,
      counts, mapping, mapping + labels, w[9].data_ptr<double>(), w[9].data_ptr<double>() + horizon * labels,
      w[10].data_ptr<uint8_t>(), labels};
  return backing;
}

struct OrderedPlannerContext291 {
  std::shared_ptr<SignedMarginalWorkspace> signed_marginal;
  py::object bridge_owner, schema_owner;
  FaDecodePlannerDmaBridgeV1* bridge = nullptr;
  OrderedSchemaContext291* schema = nullptr;
  FaDecodePlannerDeviceViewV1 view{};
  OrderedNativeMetadata291 metadata{};
  std::vector<torch::Tensor> storage;
  std::vector<void*> addresses;
  std::vector<int64_t> counts;
  std::vector<torch::Tensor> numerical_views;
  StableApplicationCsrBacking csr;
  torch::Tensor candidate_lengths, scan_temporary;
  OrderedReductionBacking291 reduction;
  torch::Tensor group_offsets, group_apps, group_factors;
  torch::Tensor model_normalizers;
  void* model_normalizers_address = nullptr;
  c10::ScalarType model_logits_type = torch::kFloat32;
  int64_t mask = -1, del = -1, split = -1;
  shared_chain::ApplicationView<int64_t> chain_view{};
  at::Generator generator;
  int64_t vocabulary = 0;
  int grid_limit = 0, blocks = 0;
  int numeric_mode = 0, chain_blocks = 0;
  uint64_t seed = 0, offset = 0;
  bool pending_rng = false, pending_consumption = false;
  cudaStream_t stream = nullptr;
  ~OrderedPlannerContext291() {
    if (pending_consumption && bridge) {
      if (bridge->record_consumption(bridge->context, reinterpret_cast<uintptr_t>(stream)) != 5)
        bridge->abort_consumption(bridge->context, reinterpret_cast<uintptr_t>(stream));
    }
  }
};
constexpr const char* kOrderedPlanner291 = "dconstrain._core.ordered_planner_sampling.v1";

OrderedPlannerContext291* ordered_planner_291(const py::capsule& owner) {
  auto* c = static_cast<OrderedPlannerContext291*>(PyCapsule_GetPointer(owner.ptr(), kOrderedPlanner291));
  TORCH_CHECK(c, "invalid native sampling owner");
  return c;
}

const int64_t* checked_ordered_control_291(const OrderedPlannerContext291& c,
    const c10::optional<torch::Tensor>& round_control, std::initializer_list<torch::Tensor> inputs) {
  const auto* control = checked_round_control(round_control, inputs);
  if (!control) return nullptr;
  TORCH_CHECK(!c.signed_marginal || c.signed_marginal->guarded_scan,
      "sampling needs exact signed guard admission");
  const auto check = [&](const torch::Tensor& t) {
    if (!t.defined() || !t.nbytes()) return;
    const auto a = reinterpret_cast<uintptr_t>(control), b = reinterpret_cast<uintptr_t>(t.data_ptr());
    TORCH_CHECK(a + 16 <= b || b + t.nbytes() <= a, "sampling control aliases backing");
  };
  for (const auto& t : c.storage) check(t);
  for (const auto& t : c.reduction.storage) check(t);
  for (const auto& t : c.schema->columns) check(t);
  for (const auto& t : {c.csr.columns, c.csr.temporary, c.candidate_lengths, c.scan_temporary,
      c.group_offsets, c.group_apps, c.group_factors, c.model_normalizers}) check(t);
  if (c.signed_marginal) {
    const auto& s = *c.signed_marginal;
    for (const auto& t : s.recipe) check(t);
    for (const auto& t : {s.labels, s.defaults, s.base, s.terms, s.prefix, s.incidence_offsets,
        s.incidence_groups, s.incidence_permutation, s.scan_temporary,
        s.guarded_scan->global, s.guarded_scan->semaphores}) check(t);
  }
  const auto a = reinterpret_cast<uintptr_t>(control);
  TORCH_CHECK(a + 16 <= c.view.device_address || a >= c.view.device_address + c.view.logical_bytes,
      "sampling control aliases native slab");
  return control;
}

py::object make_planner_ordered_sampling_291(
    const py::capsule& bridge_capsule, const py::capsule& schema_capsule,
    const at::Generator& generator, torch::Tensor source) {
#if TORCH_VERSION_MAJOR != 2 || TORCH_VERSION_MINOR != 9 || TORCH_VERSION_PATCH != 1 || CUDART_VERSION != 12080 || CURAND_VERSION != 10309 || CURAND_VER_BUILD != 55
  return py::none();
#else
  check_double(source, "ordered source");
  TORCH_CHECK(source.dim() == 2 && source.size(0) > 0 && source.size(0) <= 128 && source.size(1) > 0,
      "ordered source must be one FP64/log HxV buffer");
  auto* bridge = ordered_bridge_291(bridge_capsule);
  auto* schema = static_cast<OrderedSchemaContext291*>(PyCapsule_GetPointer(schema_capsule.ptr(), kOrderedSchema291));
  TORCH_CHECK(schema && schema->columns[0].device() == source.device() &&
      generator.device().is_cuda() && (generator.device().index() == source.get_device() ||
      (generator.device().index() == -1 && source.get_device() == c10::cuda::current_device())),
      "sampling schema/generator device mismatch");
  c10::cuda::CUDAGuard guard(source.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  int runtime = 0, active_blocks = 0;
  if (cudaRuntimeGetVersion(&runtime) != cudaSuccess || runtime != 12080 || props->major != 9 ||
      props->minor != 0 || props->multiProcessorCount != 78 || props->maxThreadsPerMultiProcessor != 2048 ||
      std::strcmp(props->name, "NVIDIA H20-3e") || !props->cooperativeLaunch ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, ordered_native_sampling_291_kernel, 256, 0) != cudaSuccess ||
      active_blocks <= 0) return py::none();
  const auto stream = at::cuda::getCurrentCUDAStream(source.get_device()).stream();
  FaDecodePlannerDeviceViewV1 v{};
  const int status = WaitPlannerView(bridge, reinterpret_cast<uintptr_t>(stream), &v);
  TORCH_CHECK(status == 5, "native sampling ticket is not live: ", status);
  PlannerConsumptionGuard consumption(bridge, stream);
  FaDecodePlannerSamplingSchemaV1 raw{};
  TORCH_CHECK(bridge->sampling_schema(bridge->context, &raw) == 5 && raw.identity == schema->identity,
      "sampling universal schema identity mismatch");
  for (int i = 0; i < 8; ++i) TORCH_CHECK(raw.counts[i] == schema->counts[i], "sampling universal schema changed");
  if (!v.sampling_label_count || !v.sampling_public_group_count) return py::none();
  TORCH_CHECK(v.device_address && v.input_bytes <= v.logical_bytes && v.horizon == source.size(0) &&
      v.cell_count > 0 && v.start_cell < v.cell_count && v.cell_count <= INT32_MAX &&
      v.application_count < INT32_MAX && v.sampling_edge_label_count <= INT32_MAX,
      "invalid ordered native geometry");
  const auto span = [&](uint64_t offset, uint64_t count, uint64_t width, bool application = false) -> void* {
    const auto limit = application && v.application_range_count ? v.logical_bytes : v.input_bytes;
    TORCH_CHECK((v.sampling_index_bytes == 4 || v.sampling_index_bytes == 8) && width && offset % width == 0 && offset <= limit && count <= (limit - offset) / width,
        "ordered native span exceeds transfer");
    return reinterpret_cast<void*>(v.device_address + offset);
  };
  auto c = std::make_unique<OrderedPlannerContext291>();
  c->bridge_owner = bridge_capsule; c->schema_owner = schema_capsule; c->bridge = bridge; c->schema = schema;
  c->view = v; c->vocabulary = source.size(1); c->generator = generator;
  c->grid_limit = props->multiProcessorCount * (props->maxThreadsPerMultiProcessor / 256);
  c->blocks = std::max(1, std::min(props->multiProcessorCount * active_blocks,
      static_cast<int>((std::max<uint64_t>(schema->view.ordinary_count, schema->view.member_count) + 255) / 256)));
  c->metadata = {
      static_cast<int32_t*>(span(v.application_sources_offset, v.application_count, 4, true)),
      static_cast<int32_t*>(span(v.application_targets_offset, v.application_count, 4, true)),
      static_cast<int32_t*>(span(v.application_groups_offset, v.application_count, 4, true)),
      {span(v.sampling_group_offsets, v.sampling_public_group_count + 1ULL, v.sampling_index_bytes), v.sampling_index_bytes},
      {span(v.sampling_group_labels_offset, v.sampling_edge_label_count, v.sampling_index_bytes), v.sampling_index_bytes},
      {span(v.sampling_global_labels_offset, v.sampling_label_count, v.sampling_index_bytes), v.sampling_index_bytes},
      static_cast<uint32_t*>(span(v.sampling_group_origins_offset, v.group_count, 4)),
      static_cast<uint8_t*>(span(v.terminal_offset, v.cell_count, 1)),
      v.cell_count, v.application_count, v.group_count, v.sampling_public_group_count,
      v.sampling_label_count, v.sampling_edge_label_count, v.start_cell};
  const auto h = static_cast<int64_t>(v.horizon), cells = static_cast<int64_t>(v.cell_count);
  const auto apps = static_cast<int64_t>(v.application_count);
  const size_t csr_temporary = stable_application_csr_bytes(apps);
  size_t scan_temporary = 0;
  C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scan_temporary,
      static_cast<const int64_t*>(nullptr), static_cast<int64_t*>(nullptr), int(apps + 1), stream));
  const uint64_t csr_bytes = apps * 12ULL + csr_temporary + (apps + 1) * 8ULL + scan_temporary;
  const uint64_t bytes = (2 * cells + apps + 3 * h + 7) * 8ULL + apps * 4ULL + c->blocks * 16ULL + 12 + csr_bytes;
  if (bytes > kNativeLayoutMaxBytes || v.logical_bytes > kNativeLayoutMaxBytes - bytes) return py::none();
  const auto longs = source.options().dtype(torch::kInt64);
  c->storage = {torch::empty({cells + 1}, longs), torch::empty({apps}, longs.dtype(torch::kInt32)),
      torch::empty({apps + 1}, longs), torch::empty({cells + 1}, longs), torch::empty({0}, longs),
      torch::ones({1}, longs.dtype(torch::kInt32)), torch::empty({h}, longs), torch::empty({h}, longs),
      torch::empty({2}, longs), torch::empty({1}, longs), torch::empty({c->blocks}, source.options()),
      torch::empty({c->blocks}, longs), torch::empty({2}, longs.dtype(torch::kInt32))};
  for (const auto& value : c->storage) { c->addresses.push_back(value.data_ptr()); c->counts.push_back(value.numel()); }
  c->csr = allocate_application_csr(apps, csr_temporary, source.options());
  c->candidate_lengths = torch::empty({apps + 1}, longs);
  c->scan_temporary = torch::empty({int64_t(scan_temporary)}, source.options().dtype(torch::kUInt8));
  const auto& w = c->storage;
  C10_CUDA_CHECK(fa_decode::solver::BuildStableApplicationCsr(c->metadata.sources, apps, cells,
      w[0].data_ptr<int64_t>(), w[1].data_ptr<int32_t>(), w[5].data_ptr<int32_t>(), c->csr.view, stream));
  ordered_candidate_lengths_291<<<(std::max<uint64_t>(apps + 1, v.sampling_edge_label_count) + 255) / 256, 256, 0, stream>>>(
      c->metadata, w[1].data_ptr<int32_t>(), c->candidate_lengths.data_ptr<int64_t>(), w[5].data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  C10_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(c->scan_temporary.data_ptr(), scan_temporary,
      c->candidate_lengths.data_ptr<int64_t>(), w[2].data_ptr<int64_t>(), int(apps + 1), stream));
  ordered_candidate_boundaries_291<<<(cells + 256) / 256, 256, 0, stream>>>(
      w[0].data_ptr<int64_t>(), w[2].data_ptr<int64_t>(), w[3].data_ptr<int64_t>(), cells);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(consumption.Finish() == 5, "native sampling setup consumption failed");
  auto output = std::vector<torch::Tensor>{w[6], w[7], w[8]};
  py::capsule owner(c.release(), kOrderedPlanner291, [](PyObject* object) {
    delete static_cast<OrderedPlannerContext291*>(PyCapsule_GetPointer(object, kOrderedPlanner291));
  });
  return py::make_tuple(owner, output);
#endif
}

// Numerical inputs are borrowed once per round; the sampler never constructs
// H x expanded membership weights. Both candidate and member accessors index
// the original order directly from the descriptor and one H x V source.
void run_planner_ordered_sampling_291(const py::capsule& owner, torch::Tensor source,
    torch::Tensor label_weights, torch::Tensor beta, bool greedy, bool logarithmic,
    c10::optional<torch::Tensor> round_control = c10::nullopt) {
  auto* c = ordered_planner_291(owner);
  TORCH_CHECK(!c->pending_rng && !c->pending_consumption, "prior sampling transaction has not reached final gate");
  for (size_t i = 0; i < c->storage.size(); ++i)
    TORCH_CHECK(c->storage[i].data_ptr() == c->addresses[i] && c->storage[i].numel() == c->counts[i] &&
        c->storage[i].is_contiguous() && c->storage[i].dim() == 1, "sampling workspace storage changed");
  for (const auto& value : {source, label_weights, beta}) {
    check_double(value, "sampling numerical input");
    TORCH_CHECK(value.device() == c->storage[0].device() && value.dim() == 2,
        "sampling numerical device/rank mismatch");
  }
  TORCH_CHECK(source.size(0) == c->view.horizon && source.size(1) == c->vocabulary &&
      label_weights.size(0) == c->view.horizon && label_weights.size(1) == c->view.sampling_label_count &&
      beta.size(0) == c->view.horizon + 1 && beta.size(1) == c->view.cell_count,
      "sampling numerical geometry changed");
  const auto* control = checked_ordered_control_291(*c, round_control,
      {source, label_weights, beta});
  c10::cuda::CUDAGuard guard(source.device());
  const auto stream = at::cuda::getCurrentCUDAStream(source.get_device()).stream();
  FaDecodePlannerDeviceViewV1 now{};
  const int status = WaitPlannerView(c->bridge, reinterpret_cast<uintptr_t>(stream), &now);
  TORCH_CHECK(status == 5, "native sampling ticket stale/canceled: ", status);
  PlannerConsumptionGuard consumption(c->bridge, stream);
  TORCH_CHECK(now.device_address == c->view.device_address && now.input_bytes == c->view.input_bytes &&
      now.horizon == c->view.horizon && now.start_cell == c->view.start_cell &&
      now.sampling_label_count == c->view.sampling_label_count,
      "native sampling descriptor changed");
  auto* gen = at::check_generator<at::CUDAGeneratorImpl>(c->generator);
  { std::lock_guard<std::mutex> lock(gen->mutex_); c->seed = gen->current_seed(); c->offset = gen->get_offset(); }
  TORCH_CHECK(c->offset <= UINT64_MAX - (1ULL << 28), "sampling RNG offset overflow");
  const auto& w = c->storage;
  OrderedNativeRound291 d{c->metadata, c->schema->view,
      w[1].data_ptr<int32_t>(), w[5].data_ptr<int32_t>(), w[2].data_ptr<int64_t>(), w[3].data_ptr<int64_t>(),
      source.data_ptr<double>(), label_weights.data_ptr<double>(), beta.data_ptr<double>(),
      c->view.horizon, c->vocabulary, w[6].data_ptr<int64_t>(), w[7].data_ptr<int64_t>(), w[8].data_ptr<int64_t>(),
      w[9].data_ptr<int64_t>(), w[10].data_ptr<double>(), w[11].data_ptr<int64_t>(), w[12].data_ptr<int32_t>()};
  c->pending_rng = true;
  void* arguments[] = {&d, &c->seed, &c->offset, &c->grid_limit, &greedy, &logarithmic, &control};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(ordered_native_sampling_291_kernel),
      dim3(c->blocks), dim3(256), arguments, 0, stream));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  c->stream = stream; c->pending_consumption = true; consumption.HandOff();
}

py::object make_planner_sampling_numeric_291(const py::capsule& bridge_capsule,
    const py::capsule& schema_capsule, const at::Generator& generator, torch::Tensor source,
    bool logarithmic, c10::optional<torch::Tensor> model_scores,
    c10::optional<torch::Tensor> model_normalizers, int64_t mask, int64_t del, int64_t split) {
  const bool local = model_scores.has_value();
  TORCH_CHECK(local == model_normalizers.has_value() && (!local || logarithmic),
      "model confidence requires log-mass selection and both FP32 inputs");
  if (local) {
    check_cuda_contiguous(*model_scores, "model confidence scores");
    check_cuda_contiguous(*model_normalizers, "model confidence normalizers");
    TORCH_CHECK(model_scores->is_floating_point() &&
        model_scores->sizes() == source.sizes() && model_scores->device() == source.device() &&
        model_normalizers->scalar_type() == torch::kFloat32 && model_normalizers->dim() == 1 &&
        model_normalizers->numel() == source.size(0) && model_normalizers->device() == source.device() &&
        mask >= 0 && mask < source.size(1) && del >= 0 && del < source.size(1) &&
        split >= 0 && split < source.size(1) && mask != del && mask != split && del != split,
        "model confidence backing mismatch");
  }
  auto result = make_planner_ordered_sampling_291(bridge_capsule, schema_capsule, generator, source);
  if (result.is_none()) return result;
  auto tuple = result.cast<py::tuple>();
  auto owner = tuple[0].cast<py::capsule>();
  auto* c = ordered_planner_291(owner);
  c10::cuda::CUDAGuard guard(source.device());
  const int64_t h = c->view.horizon, cells = c->view.cell_count, g = c->view.group_count;
  const int64_t labels = c->view.sampling_label_count, apps = c->view.application_count;
  if (cells > INT32_MAX || apps >= INT32_MAX || g >= INT32_MAX) return py::none();
  uint64_t bytes = c->view.logical_bytes;
  for (const auto& t : c->storage) bytes += t.nbytes();
  bytes += c->csr.columns.nbytes() + c->csr.temporary.nbytes() +
      c->candidate_lengths.nbytes() + c->scan_temporary.nbytes();
  const uint64_t additional = (h * labels + h * g + (h + 1) * cells * (logarithmic ? 1ULL : 2ULL) + 1 + h * 2) * 8ULL +
      h * 4ULL + 4ULL + (logarithmic ? 0ULL : (cells + 1) * 8ULL + apps * 4ULL) +
      (local ? model_normalizers->nbytes() :
       (g + 1) * 8ULL + apps * 4ULL + h * g * 8ULL);
  const size_t reduction_temporary = ordered_reduction_temporary_bytes_291(labels);
  const uint64_t reduction_bytes = 56ULL * labels + 17ULL * h * labels + 8 + reduction_temporary;
  if (bytes > kNativeLayoutMaxBytes || additional + reduction_bytes > kNativeLayoutMaxBytes - bytes)
    return py::none();
  c->chain_blocks = logarithmic ?
      shared_chain_blocks<true, shared_chain::ApplicationView<int64_t>>(cells, source.get_device()) :
      shared_chain_blocks<false, shared_chain::ApplicationView<int64_t>>(cells, source.get_device());
  if (!c->chain_blocks) return py::none();
  c->numeric_mode = logarithmic ? 2 : 7;
  const auto longs = source.options().dtype(torch::kInt64), ints = source.options().dtype(torch::kInt32);
  if (local) {
    c->model_logits_type = model_scores->scalar_type(); c->model_normalizers = *model_normalizers;
    c->model_normalizers_address = c->model_normalizers.data_ptr();
    c->mask = mask; c->del = del; c->split = split;
  } else {
    c->group_offsets = torch::empty({g + 1}, longs);
    c->group_apps = torch::empty({apps}, ints);
    c->group_factors = torch::empty({h * g}, source.options());
  }
  for (auto shape : {h * labels, h * g, (h + 1) * cells, logarithmic ? 0 : (h + 1) * cells, int64_t{1}, h * 2})
    c->storage.push_back(torch::empty({shape}, source.options()));
  c->storage.push_back(torch::empty({h}, ints));
  c->storage.push_back(torch::empty({logarithmic ? 0 : cells + 1}, longs));
  c->storage.push_back(torch::empty({logarithmic ? 0 : apps}, ints));
  c->storage.push_back(torch::empty({1}, ints));  // Common transfer's typed status.
  for (size_t i = c->addresses.size(); i < c->storage.size(); ++i) {
    c->addresses.push_back(c->storage[i].data_ptr()); c->counts.push_back(c->storage[i].numel());
  }
  const auto& w = c->storage;
  c->numerical_views = {w[13].view({h, labels}), w[14].view({h, g}), w[15].view({h + 1, cells}),
      w[16].view({logarithmic ? 0 : h + 1, cells}), w[17].view(c10::IntArrayRef{}), w[18].view({h, 2})};
  const auto stream = at::cuda::getCurrentCUDAStream(source.get_device()).stream();
  FaDecodePlannerDeviceViewV1 view{};
  TORCH_CHECK(WaitPlannerView(c->bridge, reinterpret_cast<uintptr_t>(stream), &view) == 5,
      "sampling numerical setup ticket is not live");
  PlannerConsumptionGuard consumption(c->bridge, stream);
  c->reduction = prepare_ordered_reduction_291(c->schema->view, c->metadata, h,
      source.options(), reduction_temporary, w[5].data_ptr<int32_t>(), stream);
  const int32_t *sources = c->metadata.sources, *targets = c->metadata.targets, *app_groups = c->metadata.groups;
  const int64_t* source_offsets = w[0].data_ptr<int64_t>();
  const int32_t* source_apps = w[1].data_ptr<int32_t>();
  const bool* terminal = reinterpret_cast<const bool*>(c->metadata.terminal);
  if (!logarithmic) C10_CUDA_CHECK(fa_decode::solver::BuildStableApplicationCsr(targets, apps, cells,
      w[20].data_ptr<int64_t>(), w[21].data_ptr<int32_t>(), w[5].data_ptr<int32_t>(), c->csr.view, stream));
  if (!local) C10_CUDA_CHECK(fa_decode::solver::BuildStableApplicationCsr(app_groups, apps, g,
      c->group_offsets.data_ptr<int64_t>(), c->group_apps.data_ptr<int32_t>(),
      w[5].data_ptr<int32_t>(), c->csr.view, stream));
  c->chain_view = {sources, targets, app_groups,
      source_offsets, w[20].data_ptr<int64_t>(), local ? nullptr : c->group_offsets.data_ptr<int64_t>(),
      source_apps, w[21].data_ptr<int32_t>(), local ? nullptr : c->group_apps.data_ptr<int32_t>(),
      terminal, cells, g, apps, c->view.start_cell};
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(consumption.Finish() == 5, "sampling numerical setup consumption failed");
  auto outputs = std::vector<torch::Tensor>{w[6], w[7], w[8]};
  outputs.insert(outputs.end(), c->numerical_views.begin(), c->numerical_views.end());
  outputs.push_back(w[22]);
  return py::make_tuple(owner, outputs);
}

bool prepare_planner_sampling_signed_queries_291(const py::capsule& owner, const std::vector<torch::Tensor>& recipe) {
  auto* c = ordered_planner_291(owner);
  TORCH_CHECK(c->numeric_mode == 7 && !c->signed_marginal && !c->pending_rng && !c->pending_consumption,
      "sampling signed policy/owner changed");
  TORCH_CHECK(recipe.size() == 10, "sampling signed recipe missing");
  const auto& anchor = c->storage[5];
  const c10::cuda::CUDAGuard guard(anchor.device());
  const auto stream = at::cuda::getCurrentCUDAStream(anchor.get_device()).stream();
  FaDecodePlannerDeviceViewV1 now{};
  TORCH_CHECK(WaitPlannerView(c->bridge, reinterpret_cast<uintptr_t>(stream), &now) == 5 &&
      now.device_address == c->view.device_address && now.input_bytes == c->view.input_bytes,
      "sampling signed BLOCK ticket changed");
  PlannerConsumptionGuard consumption(c->bridge, stream);
  auto extra = c->reduction.storage;  // BLOCK setup only; all alias/cap accounting uses the same owner.
  for (const auto& t : {c->csr.columns, c->csr.temporary, c->candidate_lengths, c->scan_temporary,
      c->group_offsets, c->group_apps, c->group_factors}) extra.push_back(t);
  uint64_t bytes = c->view.logical_bytes;
  for (const auto& t : c->storage) bytes += t.nbytes();
  for (const auto& t : extra) bytes += t.nbytes();
  size_t csr_bytes = 0, scan_bytes = 0;
  validate_signed_recipe_admission(c->view, anchor, c->storage, {}, extra, {}, {}, recipe,
      bytes, csr_bytes, scan_bytes);
  if (bytes > kNativeLayoutMaxBytes) return false;
  auto prepared = build_signed_marginal_workspace(c->view, anchor, c->vocabulary, c->metadata,
      anchor.data_ptr<int32_t>(), recipe, bytes, csr_bytes, scan_bytes, stream);
  if (!prepared) return false;
  TORCH_CHECK(consumption.Finish() == 5, "sampling signed setup consumption failed");
  c->signed_marginal = std::move(prepared);
  return true;
}

__global__ void ordered_publish_status_291(const int64_t* packet, int32_t* status, const int64_t* control) {
  if (weighted_round_enabled(control)) status[0] = static_cast<int32_t>(packet[0]);
}

void run_planner_sampling_numeric_291(const py::capsule& owner, torch::Tensor source,
    torch::Tensor current, bool greedy, c10::optional<torch::Tensor> model_logits,
    c10::optional<torch::Tensor> round_control = c10::nullopt) {
  auto* c = ordered_planner_291(owner);
  TORCH_CHECK(c->numeric_mode == 2 || c->numeric_mode == 7, "native sampling numerical mode not admitted");
  TORCH_CHECK(!c->pending_rng && !c->pending_consumption, "prior sampling transaction has not reached final gate");
  check_double(source, "sampling source"); check_int64(current, "sampling current");
  const int64_t h = c->view.horizon, cells = c->view.cell_count;
  TORCH_CHECK(source.dim() == 2 && source.size(0) == h && source.size(1) == c->vocabulary &&
      current.dim() == 1 && current.numel() == h && current.device() == source.device() &&
      source.device() == c->storage[0].device(), "sampling numerical source/current mismatch");
  for (size_t i = 0; i < c->storage.size(); ++i)
    TORCH_CHECK(c->storage[i].data_ptr() == c->addresses[i] && c->storage[i].numel() == c->counts[i] &&
        c->storage[i].is_contiguous() && c->storage[i].dim() == 1, "sampling numerical storage changed");
  const auto* control = checked_ordered_control_291(*c, round_control,
      {source, current, model_logits.value_or(torch::Tensor())});
  if (c->signed_marginal) validate_signed_round_inputs(*c->signed_marginal, {}, source, current, control);
  TORCH_CHECK(model_logits.has_value() == c->model_normalizers.defined(), "sampling confidence domain changed");
  if (model_logits) {
    check_cuda_contiguous(*model_logits, "sampling original model logits");
    TORCH_CHECK(model_logits->scalar_type() == c->model_logits_type &&
      model_logits->sizes() == source.sizes() && model_logits->device() == source.device() &&
      c->model_normalizers.data_ptr() == c->model_normalizers_address &&
      c->model_normalizers.dim() == 1 && c->model_normalizers.numel() == h &&
      c->model_normalizers.is_contiguous(), "sampling model confidence storage changed");
  }
  c10::cuda::CUDAGuard guard(source.device());
  const auto stream = at::cuda::getCurrentCUDAStream(source.get_device()).stream();
  FaDecodePlannerDeviceViewV1 now{};
  const int status = WaitPlannerView(c->bridge, reinterpret_cast<uintptr_t>(stream), &now);
  TORCH_CHECK(status == 5, "sampling numerical ticket stale/canceled: ", status);
  PlannerConsumptionGuard consumption(c->bridge, stream);
  TORCH_CHECK(now.device_address == c->view.device_address && now.input_bytes == c->view.input_bytes &&
      now.horizon == c->view.horizon && now.cell_count == cells, "sampling numerical descriptor changed");
  const auto& w = c->storage;
  bool logarithmic = c->numeric_mode == 2;
  ordered_numeric_validate_291<<<h, 256, 0, stream>>>(source.data_ptr<double>(), w[19].data_ptr<int32_t>(), c->vocabulary, logarithmic, control);
  if (logarithmic) launch_shared_ordered_reduction_291<true>(c->schema->view, c->metadata, c->reduction.view,
      source.data_ptr<double>(), w[13].data_ptr<double>(), w[5].data_ptr<int32_t>(), w[19].data_ptr<int32_t>(),
      h, c->vocabulary, stream, control);
  else launch_shared_ordered_reduction_291<false>(c->schema->view, c->metadata, c->reduction.view,
      source.data_ptr<double>(), w[13].data_ptr<double>(), w[5].data_ptr<int32_t>(), w[19].data_ptr<int32_t>(),
      h, c->vocabulary, stream, control);
  if (c->view.group_count) ordered_native_group_sums_291<<<(h * c->view.group_count + 255) / 256, 256, 0, stream>>>(
      c->metadata, w[13].data_ptr<double>(), w[14].data_ptr<double>(), h, logarithmic, control);
  auto* groups = w[14].data_ptr<double>(); auto* valid = w[5].data_ptr<int32_t>(); auto* invalid = w[19].data_ptr<int32_t>();
  auto* beta = w[15].data_ptr<double>(); auto* alpha = w[16].data_ptr<double>(); auto* log_z = w[17].data_ptr<double>();
  if (logarithmic) launch_shared_chain<true>(c->chain_view, groups, valid, invalid,
      nullptr, beta, log_z, h, false, true, c->chain_blocks, stream, control);
  else launch_shared_chain<false>(c->chain_view, groups, valid, invalid,
      alpha, beta, log_z, h, true, true, c->chain_blocks, stream, control);
  run_planner_ordered_sampling_291(owner, source, c->numerical_views[0], c->numerical_views[2], greedy, logarithmic,
      round_control);
  consumption.HandOff();
  try {
    const OrderedQuery291 query{w[8].data_ptr<int64_t>(), w[6].data_ptr<int64_t>(),
        current.data_ptr<int64_t>(), w[22].data_ptr<int32_t>()};
    const OrderedMembership291 membership{c->metadata, c->schema->view};
    auto* factors = c->group_factors.defined() ? c->group_factors.data_ptr<double>() : nullptr;
    if (model_logits) {
      AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
          model_logits->scalar_type(), "ordered_model_confidence", [&] {
        ordered_model_confidence_291<<<(h * 2 + 255) / 256, 256, 0, stream>>>(query,
            model_logits->data_ptr<scalar_t>(), c->model_normalizers.data_ptr<float>(),
            w[18].data_ptr<double>(), h, c->vocabulary, c->mask,
            c->del, c->split, control);
      });
    } else if (logarithmic) {
      const OrderedSelectedSources291 selected{c->metadata, w[1].data_ptr<int32_t>(),
          w[2].data_ptr<int64_t>(), w[7].data_ptr<int64_t>(), w[8].data_ptr<int64_t>()};
      shared_chain::GroupFactors<true><<<(h * c->chain_view.groups_count + 255) / 256, 256, 0, stream>>>(
          c->chain_view, selected, beta, valid, invalid, factors, h, control);
      const OrderedConditionalNormalizer291 normalizer{selected, beta};
      shared_chain::MarginalQueries<true><<<dim3(h, 2), 256, 0, stream>>>(query, membership,
          normalizer, source.data_ptr<double>(), factors,
          w[18].data_ptr<double>(), c->vocabulary, c->view.group_count, control);
    } else {
      shared_chain::GroupFactors<false><<<(h * c->chain_view.groups_count + 255) / 256, 256, 0, stream>>>(
          c->chain_view, shared_chain::GlobalPrefix{alpha, c->chain_view.cells}, beta, valid, invalid, factors, h, control);
      if (c->signed_marginal) {
        ordered_publish_status_291<<<1, 1, 0, stream>>>(w[8].data_ptr<int64_t>(), w[22].data_ptr<int32_t>(), control);
        launch_signed_queries(*c->signed_marginal, query, source, factors, w[22].data_ptr<int32_t>(),
            beta + c->view.start_cell, w[18].data_ptr<double>(), c->view.group_count, control, stream);
      } else shared_chain::MarginalQueries<false><<<dim3(h, 2), 256, 0, stream>>>(query, membership,
          shared_chain::PartitionNormalizer{beta + c->view.start_cell}, source.data_ptr<double>(), factors,
          w[18].data_ptr<double>(), c->vocabulary, c->view.group_count, control);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  } catch (...) {
    PlannerConsumptionGuard failed(c->bridge, stream); c->pending_consumption = false;
    throw;
  }
}

void finish_planner_ordered_sampling_consumption_291(const py::capsule& owner) {
  auto* c = ordered_planner_291(owner);
  TORCH_CHECK(c->pending_consumption, "sampling has no outstanding final consumption");
  c10::cuda::CUDAGuard guard(c->storage[0].device());
  TORCH_CHECK(c->stream == at::cuda::getCurrentCUDAStream(c->storage[0].get_device()).stream(),
      "sampling final consumer must use the authoritative stream");
  PlannerConsumptionGuard consumption(c->bridge, c->stream);
  c->pending_consumption = false;
  TORCH_CHECK(consumption.Finish() == 5, "sampling final consumption failed");
}



void commit_planner_ordered_sampling_rng_291(const py::capsule& owner, uint64_t consumed) {
  auto* c = ordered_planner_291(owner);
  TORCH_CHECK(c->pending_rng && !c->pending_consumption && consumed % 4 == 0 && consumed < (1ULL << 28),
      "sampling RNG requires the existing final consumer/host gate");
  auto* gen = at::check_generator<at::CUDAGeneratorImpl>(c->generator);
  std::lock_guard<std::mutex> lock(gen->mutex_);
  TORCH_CHECK(gen->current_seed() == c->seed && gen->get_offset() == c->offset,
      "request generator changed while native sampling was pending");
  gen->set_offset(c->offset + consumed); c->pending_rng = false;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.attr("NATIVE_LAYOUT_MAX_BYTES") = kNativeLayoutMaxBytes;
  module.attr("GLOBAL_VITERBI_MAX_CELLS") = kGlobalViterbiCells;
  module.def("persistent_viterbi_cell_capacity", &persistent_viterbi_cell_capacity);
  module.def("make_planner_scalar_columns", &make_planner_scalar_columns);
  module.def("planner_scalar_reserved_bytes", &planner_scalar_reserved_bytes);
  module.def("prepare_planner_scalar_context", &prepare_planner_scalar_context);
  module.def("run_native_scalar_prefix_into", &run_native_scalar_prefix_into,
      py::arg("tape"), py::arg("sources"), py::arg("enum_rows"), py::arg("prefix"),
      py::arg("vocabulary"), py::arg("scratch"), py::arg("spans"), py::arg("status"),
      py::arg("argument_begin"), py::arg("call_end"), py::arg("round_control") = py::none());
  module.def("run_native_semantic_prefix", &run_native_semantic_prefix);
  module.def("run_device_prefix_semantic_viterbi", &run_device_prefix_semantic_viterbi);
  module.def("stable_application_csr_bytes", &stable_application_csr_bytes);
  module.def("make_planner_sampling_numeric_291", &make_planner_sampling_numeric_291,
      py::arg("bridge"), py::arg("schema"), py::arg("generator"), py::arg("source"), py::arg("logarithmic"),
      py::arg("model_logits") = py::none(), py::arg("model_normalizers") = py::none(),
      py::arg("mask") = -1, py::arg("delete") = -1, py::arg("split") = -1);
  module.def("run_planner_sampling_numeric_291", &run_planner_sampling_numeric_291,
      py::arg("owner"), py::arg("source"), py::arg("current"), py::arg("greedy"),
      py::arg("model_logits") = py::none(), py::arg("round_control") = py::none());
  module.def("prepare_planner_sampling_signed_queries_291", &prepare_planner_sampling_signed_queries_291);
  module.def("make_planner_sampling_schema_291", &make_planner_sampling_schema_291);
  module.def("planner_sampling_schema_storage_291", &planner_sampling_schema_storage_291);
  module.def("make_planner_signed_recipe", &make_planner_signed_recipe);
  module.def("make_planner_semantic_columns", &make_planner_semantic_columns,
      py::arg("bridge"), py::arg("anchor"), py::arg("horizon"), py::arg("retain_owner") = false);
  module.def("finish_planner_ordered_sampling_consumption_291", &finish_planner_ordered_sampling_consumption_291);
  module.def("commit_planner_ordered_sampling_rng_291", &commit_planner_ordered_sampling_rng_291);
  // Keep the existing positional ABI; the shared branch control is optional.
  auto bind_transfer = [&](const char* name, auto function) {
    module.def(name, function, py::arg("canvas"), py::arg("kinds"), py::arg("origin"),
        py::arg("selected"), py::arg("scores"), py::arg("normalizers"), py::arg("status"),
        py::arg("packet"), py::arg("candidate"), py::arg("candidate_kinds"), py::arg("masks"),
        py::arg("record"), py::arg("input_snapshot"), py::arg("accepted_history"), py::arg("history_size"),
        py::arg("tail"), py::arg("mask_id"), py::arg("delete_id"), py::arg("split_id"),
        py::arg("editable_kind"), py::arg("mask_kind"), py::arg("m2t_threshold"), py::arg("t2t_margin"),
        py::arg("round_control") = py::none());
  };
  bind_transfer("run_weighted_posterior_transfer_into", &run_weighted_viterbi_transfer_into<false, true>);
  bind_transfer("run_native_guarded_weighted_posterior_transfer_into", &run_weighted_viterbi_transfer_into<true, true>);
  module.def("make_planner_full_context", &make_planner_full_context);
  module.def("prepare_planner_full_logits", &prepare_planner_full_logits,
      pybind11::arg("logits"), pybind11::arg("effective"), pybind11::arg("canvas"), pybind11::arg("current"),
      pybind11::arg("tail"), pybind11::arg("mask_id"), pybind11::arg("delete_id"), pybind11::arg("split_id"),
      pybind11::arg("round_control") = c10::nullopt);
  module.def("make_guarded_mass_normalization_context", &make_guarded_mass_normalization_context);
  module.def("run_guarded_mass_normalization_into", &run_guarded_mass_normalization_into);
  module.def("run_planner_full_into", &run_planner_full_into);
  module.def("run_prepared_planner_full_into", &run_prepared_planner_full_into);
  module.def("prepare_planner_full_semantic", &prepare_planner_full_semantic,
      py::arg("owner"), py::arg("schema"), py::arg("columns"), py::arg("output"), py::arg("witness"),
      py::arg("cells"), py::arg("start"), py::arg("recipe"), py::arg("native_columns") = py::none());
  module.def("make_model_float32_logsumexp_context", &make_model_float32_logsumexp_context);
  module.def("run_model_float32_logsumexp_into", &run_model_float32_logsumexp_into,
      py::arg("owner"), py::arg("round_control") = py::none());
  module.def("publish_weighted_round_control", &publish_weighted_round_control,
      py::arg("viability"), py::arg("packet"), py::arg("control"), py::arg("horizon"),
      py::arg("native_control") = py::none());
  module.def("make_native_repeat_context", &make_native_repeat_context);
  module.def("run_native_repeat_into", &run_native_repeat_into);
  module.def("finish_native_repeat_into", &finish_native_repeat_into);
  module.def("run_prepared_planner_viterbi_into", &run_prepared_planner_viterbi_into);
  module.def("prepare_planner_viterbi_semantic", &prepare_planner_viterbi_semantic,
      py::arg("owner"), py::arg("schema"), py::arg("columns"), py::arg("output"), py::arg("witness"),
      py::arg("cells"), py::arg("start"), py::arg("native_columns") = py::none());
  module.def("run_planner_semantic_viterbi_into", &run_planner_semantic_viterbi_into);
  module.def("run_planner_semantic_full_into", &run_planner_semantic_full_into);
  module.def("run_prepared_planner_semantic_viterbi_into", &run_prepared_planner_semantic_viterbi_into);
  module.def("run_prepared_planner_semantic_full_into", &run_prepared_planner_semantic_full_into);
  module.def("prepare_planner_full_signed_queries", &prepare_planner_full_signed_queries);
  module.def("make_planner_viterbi_context", &make_planner_viterbi_context,
             "Reserve sample-owned MAP directly from the native DMA dictionary");
  module.def("run_planner_viterbi_into", &run_planner_viterbi_into,
             "Enqueue exact class-max/group-max/persistent Viterbi without host publication");
  module.def("prepare_planner_map_scores", &prepare_planner_map_scores,
      py::arg("logits"), py::arg("scores"), py::arg("confidence"), py::arg("invalid_rows"),
      py::arg("mask_id"), py::arg("delete_id"), py::arg("split_id"), py::arg("round_control") = py::none());
  module.def(
      "run_persistent_log_viterbi_fused_csr",
      &run_persistent_log_viterbi_fused_csr);
  module.def(
      "run_persistent_semantic_viterbi_fused_csr",
      &run_persistent_semantic_viterbi_fused_csr);
  module.def("run_native_device_proposal_into", &run_native_device_proposal_into);
  bind_transfer("run_weighted_viterbi_transfer_into", &run_weighted_viterbi_transfer_into<false>);
  bind_transfer("run_native_guarded_weighted_viterbi_transfer_into", &run_weighted_viterbi_transfer_into<true>);
  bind_transfer("run_native_semantic_weighted_transfer_into", &run_weighted_viterbi_transfer_into<false, false, true>);
  bind_transfer("run_native_semantic_posterior_transfer_into", &run_weighted_viterbi_transfer_into<false, true, true>);
  module.def("prepare_compact_viterbi_scores", &prepare_compact_viterbi_scores);
  module.def("pack_tp_device_proposal_outcome", &pack_tp_device_proposal_outcome,
      pybind11::arg("current_tokens"), pybind11::arg("current_origin"),
      pybind11::arg("candidate_tokens"), pybind11::arg("candidate_origin"),
      pybind11::arg("aligned"), pybind11::arg("viability"), pybind11::arg("packet"),
      pybind11::arg("input_snapshot"), pybind11::arg("record"), pybind11::arg("history"),
      pybind11::arg("history_size"), pybind11::arg("wire"), pybind11::arg("horizon"),
      pybind11::arg("mask_id"), pybind11::arg("require_nonempty"),
      pybind11::arg("boolean_evaluated"), pybind11::arg("weighted_result") = false,
      pybind11::arg("sampling_packet") = pybind11::none(),
      pybind11::arg("semantic_control") = pybind11::none(), pybind11::arg("semantic_capacity") = 0,
      pybind11::arg("round_control") = pybind11::none(), pybind11::arg("scalar_control") = pybind11::none(),
      pybind11::arg("native_control") = pybind11::none());
  module.def("unpack_tp_device_proposal_outcome", &unpack_tp_device_proposal_outcome);
  module.def("unpack_tp_legacy_canvas_outcome", &unpack_tp_legacy_canvas_outcome);
  module.def("run_bound_packed_boolean_device", &run_bound_packed_boolean_device);
  module.def(
      "pack_tp_canvas_outcome",
      &pack_tp_canvas_outcome,
      "Pack one TP canvas and status packet in one CUDA launch");
  module.def(
      "run_native_parallel_proposal",
      &run_native_parallel_proposal,
      "Build one exact common-path native parallel proposal transaction");
  module.def(
      "cooperative_launch_supported",
      &cooperative_launch_supported,
      "Whether the current CUDA device supports cooperative launch");
  module.def(
      "run_cooperative_alpha",
      &run_cooperative_alpha,
      "Run all alpha positions in one finite cooperative CUDA launch");
  module.def(
      "run_cooperative_alpha_viterbi",
      &run_cooperative_alpha_viterbi,
      "Run all alpha and Viterbi-score positions in one finite cooperative CUDA launch");
  module.def(
      "run_cooperative_beta",
      &run_cooperative_beta,
      "Run all beta positions in one finite cooperative CUDA launch");
  module.def(
      "run_cooperative_boolean",
      &run_cooperative_boolean,
      "Run all Boolean backward positions in one finite cooperative CUDA launch");
  module.def(
      "run_cooperative_boolean_device",
      &run_cooperative_boolean_device,
      "Run Boolean and write its start-cell answer to a CUDA scalar");
  module.def(
      "run_planner_cooperative_boolean",
      &run_planner_cooperative_boolean,
      pybind11::arg("bridge"), pybind11::arg("fixed_tokens"),
      pybind11::arg("wildcard_positions"),
      pybind11::arg("reserved_token_ids") = std::vector<int64_t>{},
      pybind11::arg("vocab_size") = -1,
      "Consume one native planner ticket without Python executor materialization");
  module.def(
      "run_planner_cooperative_boolean_device",
      &run_planner_cooperative_boolean_device,
      "Write native planner viability to a caller-owned CUDA scalar");
}
