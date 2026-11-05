#ifndef FA_DECODE_SOLVER_REDUCTION_CUH
#define FA_DECODE_SOLVER_REDUCTION_CUH

// Common device reductions. Controllers supply the legal membership/quotient
// adapter; objective, original member ordering and RNG stay outside this layer.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace fa_decode::solver::reduction {

inline __device__ double Maximum(double a, double b) {
  return isnan(a) || isnan(b) ? NAN : fmax(a, b);
}

inline __device__ double WarpSum(double value) {
  for (int offset = 16; offset; offset >>= 1)
    value += __shfl_down_sync(0xffffffff, value, offset);
  return __shfl_sync(0xffffffff, value, 0);
}

inline __device__ double WarpMaximum(double value) {
  for (int offset = 16; offset; offset >>= 1)
    value = Maximum(value, __shfl_down_sync(0xffffffff, value, offset));
  return __shfl_sync(0xffffffff, value, 0);
}

inline __device__ void WarpArgMax(double& value, int64_t& index) {
  const int lane = threadIdx.x & 31;
  for (int offset = 16; offset; offset >>= 1) {
    const double other = __shfl_down_sync(0xffffffff, value, offset);
    const int64_t other_index = __shfl_down_sync(0xffffffff, index, offset);
    if (lane + offset < 32 && (other > value || (other == value && other_index < index))) {
      value = other; index = other_index;
    }
  }
}

template <int Threads>
inline __device__ double BlockSum(double value, double* scratch) {
  scratch[threadIdx.x] = value; __syncthreads();
  for (int n = Threads / 2; n; n /= 2) {
    if (threadIdx.x < n) scratch[threadIdx.x] += scratch[threadIdx.x + n];
    __syncthreads();
  }
  value = scratch[0]; __syncthreads();
  return value;
}

template <int Threads>
inline __device__ double BlockMaximum(double value, double* scratch) {
  scratch[threadIdx.x] = value; __syncthreads();
  for (int n = Threads / 2; n; n /= 2) {
    if (threadIdx.x < n) scratch[threadIdx.x] = Maximum(scratch[threadIdx.x], scratch[threadIdx.x + n]);
    __syncthreads();
  }
  value = scratch[0]; __syncthreads();
  return value;
}

template <int Threads>
inline __device__ void BlockArgMax(double& value, int64_t& index, double* values, int64_t* indices) {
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

template <bool Logarithmic, int Threads, typename Row>
inline __device__ double BlockMass(const Row& row, int64_t count, double* scratch) {
  double maximum = -INFINITY;
  if constexpr (Logarithmic) {
    for (int64_t i = threadIdx.x; i < count; i += Threads) maximum = Maximum(maximum, row[i]);
    maximum = BlockMaximum<Threads>(maximum, scratch);
    if (!isfinite(maximum)) return maximum;
  }
  double sum = 0.0;
  for (int64_t i = threadIdx.x; i < count; i += Threads)
    sum += Logarithmic ? exp(row[i] - maximum) : row[i];
  sum = BlockSum<Threads>(sum, scratch);
  if constexpr (Logarithmic) return sum > 0 ? maximum + log(sum) : -INFINITY;
  return sum;
}

// Query acceleration only: positions, leaf-to-thread assignment and the
// BlockMass summation tree stay unchanged. Storage belongs to the calling CTA,
// not to a schema/sample cache. Rows larger than this bounded scratch retain
// their original exact lookup path.
constexpr int kExclusionBitmapWords = 8192;  // 32 KiB; 262144 member positions.

template <int Words>
inline __device__ bool BuildExclusionBitmap(const uint32_t* excluded,
    int64_t excluded_count, int64_t member_count, uint32_t* bitmap) {
  if (member_count < 0 || member_count > int64_t(Words) * 32 ||
      excluded_count < 0 || (excluded_count && !excluded)) return false;
  const int64_t words = (member_count + 31) / 32;
  for (int64_t i = threadIdx.x; i < words; i += blockDim.x) bitmap[i] = 0;
  __syncthreads();
  // Sorted positions usually share a word within a warp. Coalesce them before
  // atomicOr: duplicates remove one position, never a duplicate token value.
  const int lane = threadIdx.x & 31;
  for (int64_t first = 0; first < excluded_count; first += blockDim.x) {
    const int64_t i = first + threadIdx.x;
    const uint32_t position = i < excluded_count ? excluded[i] : UINT32_MAX;
    const uint32_t word = i < excluded_count && position < member_count
        ? position >> 5 : UINT32_MAX;
    uint32_t bits = word == UINT32_MAX ? 0 : uint32_t(1) << (position & 31);
    const uint32_t previous = __shfl_up_sync(0xffffffff, word, 1);
    for (int offset = 16; offset; offset >>= 1) {
      const uint32_t other_word = __shfl_down_sync(0xffffffff, word, offset);
      const uint32_t other_bits = __shfl_down_sync(0xffffffff, bits, offset);
      if (lane + offset < 32 && word == other_word) bits |= other_bits;
    }
    if (word != UINT32_MAX && (!lane || word != previous)) atomicOr(bitmap + word, bits);
  }
  __syncthreads();
  return true;
}

template <bool Logarithmic, typename UnexcludedRow>
struct BitmapMaskedRow {
  UnexcludedRow row;
  const uint32_t* bitmap;
  inline __device__ double operator[](int64_t i) const {
    if (bitmap[i >> 5] & (uint32_t(1) << (i & 31)))
      return Logarithmic ? -INFINITY : 0.0;
    return row[i];
  }
};

template <bool Logarithmic, typename Row>
inline __device__ double WarpMass(const Row& row, int64_t count) {
  const int lane = threadIdx.x & 31;
  double maximum = -INFINITY;
  if constexpr (Logarithmic) {
    for (int64_t i = lane; i < count; i += 32) maximum = Maximum(maximum, row[i]);
    maximum = WarpMaximum(maximum);
    if (!isfinite(maximum)) return maximum;
  }
  double sum = 0.0;
  for (int64_t i = lane; i < count; i += 32)
    sum += Logarithmic ? exp(row[i] - maximum) : row[i];
  sum = WarpSum(sum);
  if constexpr (Logarithmic) return sum > 0 ? maximum + log(sum) : -INFINITY;
  return sum;
}

// Error relative to the rounded non-negative sum, with at most `depth` FP64
// additions on any leaf-to-root path. gamma/(1-gamma) changes the usual bound
// against the exact sum into a bound against the available rounded sum.
inline __device__ double SumErrorFactor(int64_t depth) {
  constexpr double unit_roundoff = 0x1p-53;
  const double nu = depth * unit_roundoff;
  if (nu >= 0.5) return INFINITY;
  const double gamma = nu / (1.0 - nu);
  return gamma / (1.0 - gamma);
}

// The log controller preserves the original oracle's log-complement contract.
// Probability subtraction instead admits only a bounded relative error against
// direct non-negative reduction. A fixed remaining/total cutoff is insufficient:
// even (1+1e-7)-1 loses about 5.8e-10 relative accuracy. All decisions stay on GPU.
template <bool Logarithmic>
inline __device__ bool Difference(double total, double excluded, double* result,
                                 int64_t member_count, int64_t excluded_count) {
  if constexpr (Logarithmic) {
    if (excluded == -INFINITY) { *result = total; return !isnan(total); }
    const double delta = excluded - total;
    if (!isfinite(total) || !isfinite(excluded) || delta >= -1e-8) return false;
    *result = total + log(-expm1(delta));
  } else {
    if (!isfinite(total) || !isfinite(excluded) || total < 0 || excluded < 0) return false;
    if (!excluded) { *result = total; return true; }
    const double remaining = total - excluded;
    if (!(remaining > 0)) return false;
    // BlockMass: ceil(n/256) serial additions + eight tree additions.
    // WarpMass: ceil(n/32) serial additions + five shuffle additions.
    const double base_error = SumErrorFactor((member_count + 255) / 256 + 8);
    const double exclusion_error = SumErrorFactor((excluded_count + 31) / 32 + 5);
    const double absolute_error = base_error * total + exclusion_error * excluded
                                + 0x1p-53 * remaining;
    // Half the 1e-12 direct-reference budget remains for the direct reduction's
    // own rounding. Large rows whose base bound already exceeds it go direct.
    if (base_error >= 5e-13 || absolute_error > 5e-13 * remaining) return false;
    *result = remaining;
  }
  return true;
}

}  // namespace fa_decode::solver::reduction
#endif
