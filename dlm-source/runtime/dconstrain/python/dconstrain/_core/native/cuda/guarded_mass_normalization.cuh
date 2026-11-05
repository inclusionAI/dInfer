#ifndef FA_DECODE_GUARDED_MASS_NORMALIZATION_CUH
#define FA_DECODE_GUARDED_MASS_NORMALIZATION_CUH

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/DeviceUtils.cuh>
#include <ATen/native/cuda/MemoryAccess.cuh>
#include <ATen/native/cuda/block_reduce.cuh>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <limits>

// FP64 contiguous last-axis specialization of PyTorch v2.9.1 SoftMax.cu
// and PersistentSoftmax.cuh (BSD-3-Clause, notice below). Keep its dispatch,
// reduction visitation and (x - max) - log(sum) rounding boundaries. The only
// extra device branch is before any input/workspace access. Probability exp
// remains a SEPARATE launch: it must not fuse with the log-softmax epilogue.
// This is not a general replacement for ATen softmax or other Torch versions.
namespace fa_decode::solver::guarded_mass {

template <typename T> struct Add {
  __device__ T operator()(T a, T b) const { return a + b; }
  __device__ T combine(T a, T b) const { return a + b; }
  __device__ T warp_shfl_down(T value, int offset) const { return WARP_SHFL_DOWN(value, offset); }
};
template <typename T> struct Max {
  __device__ T operator()(T a, T b) const { return a < b ? b : a; }
  __device__ T combine(T a, T b) const { return a < b ? b : a; }
  __device__ T warp_shfl_down(T value, int offset) const { return WARP_SHFL_DOWN(value, offset); }
};

template <int B, int W, template<typename> class Op>
__device__ void WarpReduce(double* values) {
  Op<double> op;
  #pragma unroll
  for (int offset = W / 2; offset > 0; offset /= 2) {
    #pragma unroll
    for (int i = 0; i < B; ++i) values[i] = op(values[i], WARP_SHFL_XOR(values[i], offset, W));
  }
}

template <int Log2, bool Logarithmic = true>
__global__ void Warp(double* data, int rows, int columns, const int64_t* control) {
  if (control[0] != 1) return;
  constexpr int P = 1 << Log2, W = P < 32 ? P : 32;
  constexpr int I = P / W, B = P <= 128 ? 2 : 1;
  const int first = (blockDim.y * blockIdx.x + threadIdx.y) * B;
  const int local = min(rows - first, B), lane = threadIdx.x;
  data += int64_t(first) * columns + lane;
  double values[B][I], maximum[B], sum[B]{};
  for (int i = 0; i < B; ++i) {
    const int size = i >= local ? 0 : columns;
    for (int j = 0; j < I; ++j)
      values[i][j] = lane + j * W < size ? data[i * columns + j * W] : -INFINITY;
  }
  #pragma unroll
  for (int i = 0; i < B; ++i) {
    maximum[i] = values[i][0];
    #pragma unroll
    for (int j = 0; j < I; ++j)
      maximum[i] = maximum[i] > values[i][j] ? maximum[i] : values[i][j];
  }
  WarpReduce<B, W, Max>(maximum);
  #pragma unroll
  for (int i = 0; i < B; ++i) {
    #pragma unroll
    for (int j = 0; j < I; ++j) sum[i] += std::exp(values[i][j] - maximum[i]);
  }
  WarpReduce<B, W, Add>(sum);
  #pragma unroll
  for (int i = 0; i < B; ++i) {
    if (i >= local) break;
    if constexpr (Logarithmic) sum[i] = std::log(sum[i]);
    #pragma unroll
    for (int j = 0; j < I; ++j) {
      if (lane + j * W >= columns) break;
      if constexpr (Logarithmic) data[i * columns + j * W] = values[i][j] - maximum[i] - sum[i];
      else data[i * columns + j * W] = std::exp(values[i][j] - maximum[i]) / sum[i];
    }
  }
}

template <template<typename> class Op>
__device__ double BlockReduce(double* cache, double value, double identity) {
  const double result = at::native::cuda_utils::BlockReduce<double, Op<double>>(value, Op<double>(), identity, cache);
  if (!threadIdx.x) cache[0] = result;
  __syncthreads();
  return cache[0];
}

template <int Registers, bool Logarithmic = true>
__global__ void Register(double* data, int columns, const int64_t* control) {
  if (control[0] != 1) return;
  extern __shared__ double cache[];
  data += int64_t(blockIdx.x) * columns;
  double values[Registers], maximum = -std::numeric_limits<double>::max(), sum = 0;
  #pragma unroll
  for (int i = 0; i < Registers; ++i) {
    const int offset = threadIdx.x + i * blockDim.x;
    if (offset < columns) { values[i] = data[offset]; maximum = ::max(maximum, values[i]); }
  }
  maximum = BlockReduce<Max>(cache, maximum, -std::numeric_limits<double>::max());
  #pragma unroll
  for (int i = 0; i < Registers; ++i)
    if (threadIdx.x + i * blockDim.x < columns) sum += std::exp(values[i] - maximum);
  sum = BlockReduce<Add>(cache, sum, 0.0);
  if constexpr (Logarithmic) sum = std::log(sum);
  #pragma unroll
  for (int i = 0; i < Registers; ++i) {
    const int offset = threadIdx.x + i * blockDim.x;
    if (offset < columns) {
      if constexpr (Logarithmic) data[offset] = values[i] - maximum - sum;
      else data[offset] = std::exp(values[i] - maximum) / sum;
    }
  }
}

using Pair = at::native::memory::aligned_vector<double, 2>;

template <bool Logarithmic = true>
__global__ void Shared(double* data, int columns, const int64_t* control) {
  if (control[0] != 1) return;
  extern __shared__ double cache[];
  auto* reduction = cache + columns;
  auto* packed = reinterpret_cast<Pair*>(data + int64_t(blockIdx.x) * columns);
  auto* saved = reinterpret_cast<Pair*>(cache);
  double maximum = -std::numeric_limits<double>::max(), sum = 0;
  for (int offset = threadIdx.x; offset * 2 < columns; offset += blockDim.x) {
    const Pair value = packed[offset]; saved[offset] = value;
    #pragma unroll
    for (int i = 0; i < 2; ++i) maximum = ::max(maximum, value.val[i]);
  }
  maximum = BlockReduce<Max>(reduction, maximum, -std::numeric_limits<double>::max());
  for (int offset = threadIdx.x; offset * 2 < columns; offset += blockDim.x) {
    const Pair value = saved[offset];
    #pragma unroll
    for (int i = 0; i < 2; ++i) sum += std::exp(value.val[i] - maximum);
  }
  sum = BlockReduce<Add>(reduction, sum, 0.0);
  if constexpr (Logarithmic) sum = std::log(sum);
  for (int offset = threadIdx.x; offset * 2 < columns; offset += blockDim.x) {
    const Pair value = saved[offset]; Pair output;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      if constexpr (Logarithmic) output.val[i] = value.val[i] - maximum - sum;
      else output.val[i] = std::exp(value.val[i] - maximum) / sum;
    }
    packed[offset] = output;
  }
}

template <bool Maximum>
__device__ double Fold(double accumulator, double value, double maximum) {
  if constexpr (Maximum) return ::max(accumulator, value);
  else return accumulator + std::exp(value - maximum);
}

template <bool Maximum>
__device__ double IlpReduce(const double* data, int size, int shift, double maximum, double identity) {
  double value = identity;
  int offset = threadIdx.x;
  if (shift > 0) {
    data -= shift; size += shift;
    if (offset >= shift && offset < size) value = Fold<Maximum>(value, data[offset], maximum);
    size -= blockDim.x > size ? size : blockDim.x;
    data += blockDim.x;
  }
  const int last = size % (2 * blockDim.x);
  for (; offset * 2 < size - last; offset += blockDim.x) {
    const Pair next = reinterpret_cast<const Pair*>(data)[offset];
    #pragma unroll
    for (int i = 0; i < 2; ++i) value = Fold<Maximum>(value, next.val[i], maximum);
  }
  for (offset = size - last + threadIdx.x; offset < size; offset += blockDim.x)
    value = Fold<Maximum>(value, data[offset], maximum);
  return value;
}

template <bool Logarithmic = true>
__global__ void Global(double* data, int columns, const int64_t* control) {
  if (control[0] != 1) return;
  extern __shared__ double cache[];
  data += int64_t(blockIdx.x) * columns;
  const int shift = reinterpret_cast<uintptr_t>(data) % 16 / sizeof(double);
  double maximum = IlpReduce<true>(data, columns, shift, 0, -std::numeric_limits<double>::max());
  maximum = BlockReduce<Max>(cache, maximum, -std::numeric_limits<double>::max());
  double sum = IlpReduce<false>(data, columns, shift, maximum, 0);
  sum = BlockReduce<Add>(cache, sum, 0.0);
  if constexpr (Logarithmic) sum = std::log(sum);
  // Same aligned ILP write, including odd row strides and the scalar tail.
  int size = columns, offset = threadIdx.x;
  if (shift > 0) {
    data -= shift; size += shift;
    if (offset >= shift && offset < size) {
      if constexpr (Logarithmic) data[offset] = data[offset] - maximum - sum;
      else data[offset] = std::exp(data[offset] - maximum) / sum;
    }
    size -= blockDim.x > size ? size : blockDim.x;
    data += blockDim.x;
  }
  const int last = size % (2 * blockDim.x);
  for (; offset * 2 < size - last; offset += blockDim.x) {
    const Pair value = reinterpret_cast<Pair*>(data)[offset]; Pair output;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      if constexpr (Logarithmic) output.val[i] = value.val[i] - maximum - sum;
      else output.val[i] = std::exp(value.val[i] - maximum) / sum;
    }
    reinterpret_cast<Pair*>(data)[offset] = output;
  }
  for (offset = size - last + threadIdx.x; offset < size; offset += blockDim.x) {
    if constexpr (Logarithmic) data[offset] = data[offset] - maximum - sum;
    else data[offset] = std::exp(data[offset] - maximum) / sum;
  }
}

// Frozen at BLOCK construction. No property lookup or dispatch scan per round.
struct Dispatch { int rows, columns, kind; dim3 grid, block; size_t shared_bytes; };
inline Dispatch Prepare(int rows, int columns, const double* data, size_t shared_capacity) {
  if (columns <= 1024) {
    int log2 = 0; while ((1 << log2) < columns) ++log2;
    const int power = 1 << log2, warp = std::min(power, 32), batch = power <= 128 ? 2 : 1;
    return {rows, columns, log2, dim3((rows + (128 / warp) * batch - 1) / ((128 / warp) * batch)),
            dim3(warp, 128 / warp), 0};
  }
  const int block = 1024, registers = (columns + block - 1) / block;
  const size_t reduction = block / 32 * sizeof(double);
  const bool shared = size_t(columns) < (shared_capacity - reduction) / sizeof(double) &&
      reinterpret_cast<uintptr_t>(data) % 16 == 0 && columns % 2 == 0;
  const int kind = registers < 10 ? 20 + registers : shared ? 40 : 41;
  return {rows, columns, kind, dim3(rows), dim3(block), shared && registers >= 10 ? columns * sizeof(double) + reduction : reduction};
}

template <bool Logarithmic = true>
inline void Launch(const Dispatch& d, double* data, const int64_t* control, cudaStream_t stream) {
  switch (d.kind) {
#define FA_MASS_WARP(N) case N: Warp<N, Logarithmic><<<d.grid, d.block, 0, stream>>>(data, d.rows, d.columns, control); break;
    FA_MASS_WARP(0) FA_MASS_WARP(1) FA_MASS_WARP(2) FA_MASS_WARP(3) FA_MASS_WARP(4)
    FA_MASS_WARP(5) FA_MASS_WARP(6) FA_MASS_WARP(7) FA_MASS_WARP(8) FA_MASS_WARP(9) FA_MASS_WARP(10)
#undef FA_MASS_WARP
#define FA_MASS_REG(N) case 20 + N: Register<N, Logarithmic><<<d.grid, d.block, d.shared_bytes, stream>>>(data, d.columns, control); break;
    FA_MASS_REG(1)
    FA_MASS_REG(2) FA_MASS_REG(3) FA_MASS_REG(4) FA_MASS_REG(5)
    FA_MASS_REG(6) FA_MASS_REG(7) FA_MASS_REG(8) FA_MASS_REG(9)
#undef FA_MASS_REG
    case 40: Shared<Logarithmic><<<d.grid, d.block, d.shared_bytes, stream>>>(data, d.columns, control); break;
    case 41: Global<Logarithmic><<<d.grid, d.block, d.shared_bytes, stream>>>(data, d.columns, control); break;
    default: TORCH_CHECK(false, "guarded mass normalization dispatch changed");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static __global__ void Exp(double* data, int64_t count, const int64_t* control) {
  if (control[0] != 1) return;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) data[i] = std::exp(data[i]);
}

}  // namespace fa_decode::solver::guarded_mass

/* Adapted from PyTorch (https://github.com/pytorch/pytorch/tree/v2.9.1).
Copyright (c) 2016-     Facebook, Inc (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the names of the copyright holders nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
*/
#endif
