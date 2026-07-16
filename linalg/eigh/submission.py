"""Batched symmetric eigensolver for Blackwell GPUs."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <torch/library.h>
#include <tuple>

inline cudaStream_t current_stream() { return c10::cuda::getCurrentCUDAStream().stream(); }

namespace cg = cooperative_groups;

__device__ __host__ constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }

constexpr unsigned FULL_MASK = 0xffffffffu;
struct PackedPanel {
  void *data;
  long batch_stride, row_stride;
  int row0;
};

template <bool HALF> __device__ __forceinline__ void store_scalar(void *base, size_t index, float value) {
  if constexpr (HALF)
    static_cast<__half *>(base)[index] = __float2half_rn(value);
  else
    static_cast<float *>(base)[index] = value;
}

template <bool DEPENDENT = false, typename Kernel, typename... Args>
void launch_clustered(Kernel kernel, int problems, int cluster_size, int threads, size_t smem_bytes,
                      Args... args) {
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
  if constexpr (!DEPENDENT) {
    if (cluster_size == 1) {
      kernel<<<problems, threads, smem_bytes, current_stream()>>>(args...);
      return;
    }
  }
  const long blocks = static_cast<long>(problems) * cluster_size;

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(blocks));
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = current_stream();
  cudaLaunchAttribute attrs[2] = {};
  auto &cluster = attrs[0];
  cluster.id = cudaLaunchAttributeClusterDimension;
  cluster.val.clusterDim.x = cluster_size;
  cluster.val.clusterDim.y = 1;
  cluster.val.clusterDim.z = 1;
  if constexpr (DEPENDENT) {
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
  }
  cfg.attrs = attrs;
  cfg.numAttrs = DEPENDENT ? 2 : 1;
  cudaLaunchKernelEx(&cfg, kernel, args...);
}

__device__ __forceinline__ float warp_sum(float value) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_xor_sync(FULL_MASK, value, offset);
  return value;
}

// Preserve subnormals despite fast-math.
__device__ __forceinline__ double fp32_to_fp64_preserve(float value) {
  double result;
  asm volatile("cvt.f64.f32 %0, %1;" : "=d"(result) : "f"(value));
  return result;
}

__device__ __forceinline__ float fp64_to_fp32_preserve(double value) {
  float result;
  asm volatile("cvt.rn.f32.f64 %0, %1;" : "=f"(result) : "d"(value));
  return result;
}

__device__ __forceinline__ double fp64_divide(double numerator, double denominator) {
  double result;
  asm volatile("div.rn.f64 %0, %1, %2;" : "=d"(result) : "d"(numerator), "d"(denominator));
  return result;
}

__device__ __forceinline__ float fp32_multiply_preserve(float left, float right) {
  float result;
  asm volatile("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(left), "f"(right));
  return result;
}

__device__ __forceinline__ float apply_fp32_scale(float value, bool robust, float inverse, double inverse64) {
  return robust ? fp64_to_fp32_preserve(fp32_to_fp64_preserve(value) * inverse64)
                : fp32_multiply_preserve(value, inverse);
}

// Update both symmetric tiles without materializing V W^T.
constexpr int TRAIL_TILE_SIZE = 64;
constexpr int TRAIL_K_STRIDE = 40;
constexpr int TRAIL_PRODUCT_STRIDE = 34;

__device__ __forceinline__ void trail_ldmatrix(unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3,
                                               const __half *p) {
  unsigned addr = (unsigned)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void trail_mma(float *c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                          unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <typename T> __device__ __forceinline__ float4 trail_load4(const T *p, long index) {
  return *reinterpret_cast<const float4 *>(&p[index]);
}

template <> __device__ __forceinline__ float4 trail_load4<__half>(const __half *p, long index) {
  const float2 lo = __half22float2(*reinterpret_cast<const __half2 *>(&p[index]));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2 *>(&p[index + 2]));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

template <bool HALF> __device__ __forceinline__ float4 trail_master4(const float *A, const __half *Ah, long index) {
  if constexpr (HALF)
    return trail_load4(Ah, index);
  else
    return trail_load4(A, index);
}

// Ah is the trailing master; only the row band needed by later panels stays FP32.
template <typename T, bool HALF_MASTER, int FIXED_N = 0, int FIXED_K = 0,
          int FIXED_FP32_ROWS = 0>
__global__ void __launch_bounds__(256, 6)
    trail_update_kernel(float *__restrict__ A, __half *__restrict__ Ah, const T *__restrict__ V,
                        const T *__restrict__ W, PackedPanel packed, int n, int p1,
                        int trailing, int tile_count, int pair_count, int m,
                        int k, int fp32_rows) {
  const int n_eff = FIXED_N ? FIXED_N : n;
  const int k_eff = FIXED_K ? FIXED_K : k;
  const int p1_eff = FIXED_N ? FIXED_N - trailing : p1;
  const int m_eff = FIXED_K ? trailing + FIXED_K : m;
  const int fp32_rows_eff = FIXED_FP32_ROWS ? FIXED_FP32_ROWS : fp32_rows;
  __shared__ __half p_ij_lo[TRAIL_TILE_SIZE][TRAIL_PRODUCT_STRIDE];
  __shared__ __half p_ji_lo[TRAIL_TILE_SIZE][TRAIL_PRODUCT_STRIDE];
  __shared__ __align__(16) __half work[4 * TRAIL_TILE_SIZE * TRAIL_K_STRIDE];
  __half(*v_i)[TRAIL_K_STRIDE] = reinterpret_cast<__half(*)[TRAIL_K_STRIDE]>(work);
  __half(*v_j)[TRAIL_K_STRIDE] =
      reinterpret_cast<__half(*)[TRAIL_K_STRIDE]>(work + TRAIL_TILE_SIZE * TRAIL_K_STRIDE);
  __half(*w_i)[TRAIL_K_STRIDE] =
      reinterpret_cast<__half(*)[TRAIL_K_STRIDE]>(work + 2 * TRAIL_TILE_SIZE * TRAIL_K_STRIDE);
  __half(*w_j)[TRAIL_K_STRIDE] =
      reinterpret_cast<__half(*)[TRAIL_K_STRIDE]>(work + 3 * TRAIL_TILE_SIZE * TRAIL_K_STRIDE);
  __half(*p_ij_hi)[TRAIL_PRODUCT_STRIDE] = reinterpret_cast<__half(*)[TRAIL_PRODUCT_STRIDE]>(work);
  __half(*p_ji_hi)[TRAIL_PRODUCT_STRIDE] =
      reinterpret_cast<__half(*)[TRAIL_PRODUCT_STRIDE]>(work + TRAIL_TILE_SIZE * TRAIL_PRODUCT_STRIDE);

  const long block = blockIdx.x;
  const int batch = (int)(block / pair_count);
  int pair = (int)(block - (long)batch * pair_count);
  int tile_row = 0;
  while (pair >= tile_count - tile_row) {
    pair -= tile_count - tile_row;
    ++tile_row;
  }
  const int tile_col = tile_row + pair;
  const int ty = threadIdx.y;
  const int tx = threadIdx.x;
  const int k0 = tx << 2;
  const int row_base = tile_row * TRAIL_TILE_SIZE;
  const int column_base = tile_col * TRAIL_TILE_SIZE;
  const long panel_base = (long)batch * m_eff * k_eff;
  cudaGridDependencySynchronize();

  if (packed.row0 >= 0 && tile_row == 0 && tile_col == 0) {
    T *output = static_cast<T *>(packed.data);
    const long output_base =
        (long)batch * packed.batch_stride + packed.row0 * (packed.row_stride + 1);
    for (int index = ty * 8 + tx; index < m_eff * k_eff; index += 256) {
      output[output_base + (index / k_eff) * packed.row_stride + index % k_eff] =
          V[panel_base + index];
    }
  }

  #pragma unroll
  for (int row_block = 0; row_block < TRAIL_TILE_SIZE; row_block += 32) {
    const int r = row_block + ty;
    const int row_i = row_base + r;
    const int row_j = column_base + r;
    float4 vi = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 wi = vi, vj = vi, wj = vi;
    if (row_i < trailing && k0 < k_eff) {
      const long index = panel_base + (long)(k_eff + row_i) * k_eff + k0;
      vi = trail_load4(V, index);
      wi = trail_load4(W, index);
    }
    if (row_j < trailing && k0 < k_eff) {
      const long index = panel_base + (long)(k_eff + row_j) * k_eff + k0;
      vj = trail_load4(V, index);
      wj = trail_load4(W, index);
    }
    *reinterpret_cast<__half2 *>(&v_i[r][k0]) = __floats2half2_rn(vi.x, vi.y);
    *reinterpret_cast<__half2 *>(&v_i[r][k0 + 2]) = __floats2half2_rn(vi.z, vi.w);
    *reinterpret_cast<__half2 *>(&w_i[r][k0]) = __floats2half2_rn(wi.x, wi.y);
    *reinterpret_cast<__half2 *>(&w_i[r][k0 + 2]) = __floats2half2_rn(wi.z, wi.w);
    *reinterpret_cast<__half2 *>(&v_j[r][k0]) = __floats2half2_rn(vj.x, vj.y);
    *reinterpret_cast<__half2 *>(&v_j[r][k0 + 2]) = __floats2half2_rn(vj.z, vj.w);
    *reinterpret_cast<__half2 *>(&w_j[r][k0]) = __floats2half2_rn(wj.x, wj.y);
    *reinterpret_cast<__half2 *>(&w_j[r][k0 + 2]) = __floats2half2_rn(wj.z, wj.w);
  }
  __syncthreads();

  const int warp = ty >> 2;
  const int lane = tx + ((ty & 3) << 3);
  const int mma_row = (warp & 3) << 4;
  const __half(*left)[TRAIL_K_STRIDE] = warp < 4 ? v_i : v_j;
  const __half(*right)[TRAIL_K_STRIDE] = warp < 4 ? w_j : w_i;
  const int lane_row = lane >> 2;
  const int lane_col = (lane & 3) << 1;

  #pragma unroll
  for (int col_half = 0; col_half < 2; ++col_half) {
    float acc[4][4] = {};
    #pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
      if (kc * 16 >= k_eff) break;
      const int kb = kc << 4;
      unsigned a0, a1, a2, a3;
      trail_ldmatrix(a0, a1, a2, a3, &left[mma_row + (lane & 15)][kb + ((lane >> 4) << 3)]);
      const int b_row = ((lane >> 4) << 3) + (lane & 7);
      const int k_offset = kb + (((lane >> 3) & 1) << 3);
      #pragma unroll
      for (int col = 0; col < 2; ++col) {
        unsigned b0, b1, b2, b3;
        trail_ldmatrix(b0, b1, b2, b3,
                       &right[(col_half << 5) + (col << 4) + b_row][k_offset]);
        trail_mma(acc[2 * col], a0, a1, a2, a3, b0, b1);
        trail_mma(acc[2 * col + 1], a0, a1, a2, a3, b2, b3);
      }
    }
    if (col_half == 1) __syncthreads();
    __half(*product)[TRAIL_PRODUCT_STRIDE] =
        col_half == 0 ? (warp < 4 ? p_ij_lo : p_ji_lo) : (warp < 4 ? p_ij_hi : p_ji_hi);
    #pragma unroll
    for (int col = 0; col < 4; ++col) {
      const int c = (col << 3) + lane_col;
      *reinterpret_cast<__half2 *>(&product[mma_row + lane_row][c]) = __floats2half2_rn(acc[col][0], acc[col][1]);
      *reinterpret_cast<__half2 *>(&product[mma_row + lane_row + 8][c]) =
          __floats2half2_rn(acc[col][2], acc[col][3]);
    }
  }
  __syncthreads();

  const long matrix_base = (long)batch * n_eff * n_eff;
  #pragma unroll
  for (int row_block = 0; row_block < TRAIL_TILE_SIZE; row_block += 32) {
    const int r = row_block + ty;
    #pragma unroll
    for (int col_block = 0; col_block < TRAIL_TILE_SIZE; col_block += 32) {
      const int c = col_block + k0;
      const __half(*ij_col)[TRAIL_PRODUCT_STRIDE] = col_block ? p_ij_hi : p_ij_lo;
      const __half(*ji_col)[TRAIL_PRODUCT_STRIDE] = col_block ? p_ji_hi : p_ji_lo;
      const __half(*ij_row)[TRAIL_PRODUCT_STRIDE] = row_block ? p_ij_hi : p_ij_lo;
      const __half(*ji_row)[TRAIL_PRODUCT_STRIDE] = row_block ? p_ji_hi : p_ji_lo;
      if (row_base + r < trailing && column_base + c < trailing) {
        const long index = matrix_base + (long)(p1_eff + row_base + r) * n_eff +
                           p1_eff + column_base + c;
        float4 a = trail_master4<HALF_MASTER>(A, Ah, index);
        float2 p01 = __half22float2(*reinterpret_cast<const __half2 *>(&ij_col[r][k0]));
        float2 p23 = __half22float2(*reinterpret_cast<const __half2 *>(&ij_col[r][k0 + 2]));
        a.x -= p01.x + __half2float(ji_row[c][ty]);
        a.y -= p01.y + __half2float(ji_row[c + 1][ty]);
        a.z -= p23.x + __half2float(ji_row[c + 2][ty]);
        a.w -= p23.y + __half2float(ji_row[c + 3][ty]);
        if (!HALF_MASTER || row_base + r < fp32_rows_eff)
          *reinterpret_cast<float4 *>(&A[index]) = a;
        *reinterpret_cast<__half2 *>(&Ah[index]) = __floats2half2_rn(a.x, a.y);
        *reinterpret_cast<__half2 *>(&Ah[index + 2]) = __floats2half2_rn(a.z, a.w);
      }
      if (tile_row != tile_col && column_base + r < trailing &&
          row_base + c < trailing) {
        const long index = matrix_base + (long)(p1_eff + column_base + r) * n_eff +
                           p1_eff + row_base + c;
        float4 a = trail_master4<HALF_MASTER>(A, Ah, index);
        float2 p01 = __half22float2(*reinterpret_cast<const __half2 *>(&ji_col[r][k0]));
        float2 p23 = __half22float2(*reinterpret_cast<const __half2 *>(&ji_col[r][k0 + 2]));
        a.x -= p01.x + __half2float(ij_row[c][ty]);
        a.y -= p01.y + __half2float(ij_row[c + 1][ty]);
        a.z -= p23.x + __half2float(ij_row[c + 2][ty]);
        a.w -= p23.y + __half2float(ij_row[c + 3][ty]);
        if (!HALF_MASTER || column_base + r < fp32_rows_eff)
          *reinterpret_cast<float4 *>(&A[index]) = a;
        *reinterpret_cast<__half2 *>(&Ah[index]) = __floats2half2_rn(a.x, a.y);
        *reinterpret_cast<__half2 *>(&Ah[index + 2]) = __floats2half2_rn(a.z, a.w);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && threadIdx.y == 0) cudaTriggerProgrammaticLaunchCompletion();
}

template <typename T, bool HALF_MASTER>
void launch_trail_update(float *A, __half *Ah, const T *V, const T *W,
                         PackedPanel packed, int batch, int n, int p1,
                         int trailing, int m, int k, int fp32_rows) {
  const int tile_count = cdiv(trailing, TRAIL_TILE_SIZE);
  const int pair_count = tile_count * (tile_count + 1) / 2;
  const long blocks = (long)batch * pair_count;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  cfg.stream = current_stream();
  cfg.gridDim = dim3((unsigned)blocks);
  cfg.blockDim = dim3(8, 32);
  auto launch = [&](auto kernel) {
    cudaLaunchKernelEx(&cfg, kernel, A, Ah, V, W, packed, n, p1,
                       trailing, tile_count, pair_count, m, k, fp32_rows);
  };
  if constexpr (HALF_MASTER) {
    if (n == 512 && k == 32 && fp32_rows == 160)
      return launch(trail_update_kernel<T, true, 512, 32, 160>);
    if (n == 1024 && k == 32 && fp32_rows == 288)
      return launch(trail_update_kernel<T, true, 1024, 32, 288>);
    if (n == 2048 && k == 16 && fp32_rows == 128)
      return launch(trail_update_kernel<T, true, 2048, 16, 128>);
    if (n == 2048 && k == 32 && fp32_rows == 128)
      return launch(trail_update_kernel<T, true, 2048, 32, 128>);
  }
  launch(trail_update_kernel<T, HALF_MASTER>);
}

// Integer magnitude reduction preserves FP32 subnormals.
__global__ void prescale_reduce_kernel(const float *__restrict__ input, float *__restrict__ scales,
                                       long matrix_elements, int chunks) {
  const int batch = blockIdx.x / chunks;
  const int chunk = blockIdx.x - batch * chunks;
  const long matrix_base = (long)batch * matrix_elements;
  const long vector_count = matrix_elements >> 2;
  const uint4 *__restrict__ vectors = reinterpret_cast<const uint4 *>(input + matrix_base);
  unsigned max_bits = 0;
  const long stride = (long)chunks * blockDim.x;
  for (long index = (long)chunk * blockDim.x + threadIdx.x;
       index < vector_count; index += stride) {
    uint4 values = vectors[index];
    unsigned x = values.x & 0x7fffffffu, y = values.y & 0x7fffffffu;
    unsigned z = values.z & 0x7fffffffu, w = values.w & 0x7fffffffu;
    unsigned pair0 = x > y ? x : y, pair1 = z > w ? z : w;
    unsigned value = pair0 > pair1 ? pair0 : pair1;
    max_bits = max_bits > value ? max_bits : value;
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    unsigned other = __shfl_xor_sync(FULL_MASK, max_bits, offset);
    max_bits = max_bits > other ? max_bits : other;
  }
  __shared__ unsigned warp_maxima[32];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) warp_maxima[warp] = max_bits;
  __syncthreads();
  if (warp == 0) {
    int warp_count = (blockDim.x + 31) >> 5;
    max_bits = lane < warp_count ? warp_maxima[lane] : 0u;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      unsigned other = __shfl_xor_sync(FULL_MASK, max_bits, offset);
      max_bits = max_bits > other ? max_bits : other;
    }
    if (lane == 0) atomicMax(reinterpret_cast<unsigned *>(&scales[batch]), max_bits);
  }
}

__global__ void prescale_apply_kernel(const float *__restrict__ input, float *__restrict__ A, __half *__restrict__ Ah,
                                      const float *__restrict__ scales, long matrix_elements,
                                      long total_vectors) {
  const long vectors_per_matrix = matrix_elements >> 2;
  for (long vector = blockIdx.x * (long)blockDim.x + threadIdx.x;
       vector < total_vectors; vector += (long)gridDim.x * blockDim.x) {
    int batch = (int)(vector / vectors_per_matrix);
    const unsigned scale_bits = __float_as_uint(scales[batch]) & 0x7fffffffu;
    const float denominator = scale_bits ? __uint_as_float(scale_bits) : 1.0f;
    long index = vector << 2;
    float4 values = *reinterpret_cast<const float4 *>(&input[index]);
    const bool robust = scale_bits != 0 && (scale_bits < 0x00800000u || scale_bits > 0x7e800000u);
    const float inverse = robust ? 0.0f : 1.0f / denominator;
    const double inverse64 = robust ? fp64_divide(1.0, fp32_to_fp64_preserve(denominator)) : 0.0;
    values.x = apply_fp32_scale(values.x, robust, inverse, inverse64);
    values.y = apply_fp32_scale(values.y, robust, inverse, inverse64);
    values.z = apply_fp32_scale(values.z, robust, inverse, inverse64);
    values.w = apply_fp32_scale(values.w, robust, inverse, inverse64);
    *reinterpret_cast<float4 *>(&A[index]) = values;
    *reinterpret_cast<__half2 *>(&Ah[index]) = __floats2half2_rn(values.x, values.y);
    *reinterpret_cast<__half2 *>(&Ah[index + 2]) = __floats2half2_rn(values.z, values.w);
  }
}

auto prescale(const at::Tensor &data) {
  const int batch = static_cast<int>(data.size(0));
  const int n = static_cast<int>(data.size(1));
  auto A = at::empty_like(data);
  auto Ah = at::empty(data.sizes(), data.options().dtype(at::kHalf));
  auto scale = at::empty({batch}, data.options());
  const float *input = data.data_ptr<float>();
  float *A_data = A.data_ptr<float>();
  __half *Ah_data = reinterpret_cast<__half *>(Ah.data_ptr<at::Half>());
  float *scales = scale.data_ptr<float>();
  const long matrix_elements = (long)n * n;
  constexpr int threads = 256;
  cudaMemsetAsync(scales, 0, (size_t)batch * sizeof(float), current_stream());
  const long vectors_per_matrix = matrix_elements >> 2;
  int chunks = (int)((vectors_per_matrix + (long)threads * 64 - 1) / ((long)threads * 64));
  if (chunks < 1) chunks = 1;
  if (chunks > 512) chunks = 512;
  const long reduce_blocks = (long)chunks * batch;
  prescale_reduce_kernel<<<(unsigned)reduce_blocks, threads, 0, current_stream()>>>(
      input, scales, matrix_elements, chunks);
  const long total_vectors = (long)batch * vectors_per_matrix;
  long apply_blocks = (total_vectors + threads - 1) / threads;
  if (apply_blocks > 65535) apply_blocks = 65535;
  prescale_apply_kernel<<<(int)apply_blocks, threads, 0, current_stream()>>>(
      input, A_data, Ah_data, scales, matrix_elements, total_vectors);
  return std::make_tuple(A, Ah, scale);
}

// One warp runs implicit-shift QL on one tridiagonal leaf.
__device__ __forceinline__ float steqr_pythag(float a, float b) {
  float absa = fabs(a), absb = fabs(b);
  if (absa > absb) {
    float r = absb / absa;
    return absa * sqrt(1.0f + r * r);
  }
  if (absb == 0.0f) return 0.0f;
  float r = absa / absb;
  return absb * sqrt(1.0f + r * r);
}
template <int N> __device__ __forceinline__ void steqr_ql(float *d, float *e, float (&z)[N], int lane) {
  const float eps = 1.1920929e-07f;
  for (int l = 0; l < N; ++l) {
    int iter = 0;
    while (true) {
      bool negligible = false;
      if (lane >= l && lane < N - 1) negligible = fabs(e[lane]) <= eps * (fabs(d[lane]) + fabs(d[lane + 1]));
      const unsigned ballot = __ballot_sync(FULL_MASK, negligible);
      const int first = __ffs((int)ballot);
      const int m = first ? first - 1 : N - 1;
      if (m == l || ++iter > 50) break;

      float g = 0.0f, s = 1.0f, c = 1.0f, p = 0.0f;
      int i = m - 1;
      if (lane == 0) {
        g = (d[l + 1] - d[l]) / (2.0f * e[l]);
        const float r = steqr_pythag(g, 1.0f);
        g = d[m] - d[l] + e[l] / (g + copysign(r, g));
      }
      while (true) {
        int column = -1;
        float gc = 1.0f, gs = 0.0f;
        if (lane == 0) {
          if (i >= l) {
            const float f = s * e[i], b = c * e[i];
            const float r = steqr_pythag(f, g);
            e[i + 1] = r;
            if (r == 0.0f) {
              d[i + 1] -= p;
              e[m] = 0.0f;
            } else {
              s = f / r;
              c = g / r;
              g = d[i + 1] - p;
              const float t = (d[i] - g) * s + 2.0f * c * b;
              p = s * t;
              d[i + 1] = g + p;
              g = c * t - b;
              column = i;
              gc = (float)c;
              gs = (float)s;
            }
          } else {
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0f;
          }
        }
        column = __shfl_sync(FULL_MASK, column, 0);
        if (column < 0) break;
        gc = __shfl_sync(FULL_MASK, gc, 0);
        gs = __shfl_sync(FULL_MASK, gs, 0);
        const float zi = z[column], zj = z[column + 1];
        z[column] = gc * zi - gs * zj;
        z[column + 1] = gs * zi + gc * zj;
        if (lane == 0) --i;
      }
    }
  }
}

template <int N> __device__ __forceinline__ int warp_stable_rank(float value, int lane) {
  int rank = 0;
  for (int source = 0; source < N; ++source) {
    const float other = __shfl_sync(FULL_MASK, value, source);
    if (other < value || (other == value && source < lane)) ++rank;
  }
  return rank;
}

template <int N, int LD>
__device__ __forceinline__ void solve_ql_eigensystem(float *d, float *e, float *Q, double *lambda, float scale,
                                                     int lane) {
  const bool active = lane < N;
  float row[N];
  for (int column = 0; column < N; ++column) row[column] = column == lane ? 1.0f : 0.0f;
  __syncwarp();
  steqr_ql<N>(d, e, row, lane);
  const float eigenvalue = active ? d[lane] : CUDART_INF_F;
  const int rank = warp_stable_rank<N>(eigenvalue, lane);
  for (int column = 0; column < N; ++column) {
    const int dst = __shfl_sync(FULL_MASK, rank, column);
    if (active) Q[lane * LD + dst] = row[column];
  }
  if (active) lambda[rank] = (double)eigenvalue * scale;
}

__device__ __forceinline__ float warp_max(float x) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(FULL_MASK, x, offset));
  return x;
}

template <int N> __device__ __forceinline__ float2 tridiag_bounds(const float *d, const float *e, int lane) {
  float lower = CUDART_INF_F, upper = -CUDART_INF_F;
  if (lane < N) {
    const float left = lane ? fabsf(e[lane - 1]) : 0.0f;
    const float right = lane < N - 1 ? fabsf(e[lane]) : 0.0f;
    lower = d[lane] - left - right;
    upper = d[lane] + left + right;
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    lower = fminf(lower, __shfl_xor_sync(FULL_MASK, lower, offset));
    upper = fmaxf(upper, __shfl_xor_sync(FULL_MASK, upper, offset));
  }
  return make_float2(lower, upper);
}

template <int N> __device__ __forceinline__ int sturm_count(const float *d, const float *e, float shift) {
  float pivot = d[0] - shift;
  int count = pivot < 0.0f;
  for (int row = 1; row < N; ++row) {
    const float off = e[row - 1];
    pivot = d[row] - shift - off * off / (pivot != 0.0f ? pivot : 1e-30f);
    count += pivot < 0.0f;
  }
  return count;
}

template <int N, int LD, bool CLAMP_PIVOT>
__device__ __forceinline__ void inverse_iteration(const float *d, const float *e, float eigenvalue, float perturbation,
                                                  float norm_t, float *Q, int column) {
  const float shift = eigenvalue + perturbation * 1.1920929e-07f * norm_t * fmaxf(1.0f, fabsf(eigenvalue));
  const float pivot_floor = 3e-7f * norm_t + 1e-30f;
  float y[N], super[N];
  unsigned state = (unsigned)column * 2654435761u ^ 0x9e3779b9u;
  for (int row = 0; row < N; ++row) {
    state = state * 1664525u + 1013904223u;
    y[row] = (float)(int)((state >> 9) & 0x7fffff) / 4194304.0f - 1.0f;
  }
  #pragma unroll 1
  for (int iteration = 0; iteration < 2; ++iteration) {
    float pivot = d[0] - shift;
    if constexpr (CLAMP_PIVOT) {
      if (fabsf(pivot) < pivot_floor) pivot = copysignf(pivot_floor, pivot == 0.0f ? 1.0f : pivot);
    } else if (pivot == 0.0f)
      pivot = 1e-30f;
    super[0] = e[0] / pivot;
    y[0] /= pivot;
    for (int row = 1; row < N; ++row) {
      const float off = e[row - 1];
      pivot = d[row] - shift - off * super[row - 1];
      if constexpr (CLAMP_PIVOT) {
        if (fabsf(pivot) < pivot_floor) pivot = copysignf(pivot_floor, pivot == 0.0f ? 1.0f : pivot);
      } else if (pivot == 0.0f)
        pivot = 1e-30f;
      if (row < N - 1) super[row] = e[row] / pivot;
      y[row] = (y[row] - off * y[row - 1]) / pivot;
    }
    for (int row = N - 2; row >= 0; --row) y[row] -= super[row] * y[row + 1];
    float magnitude = 0.0f;
    for (int row = 0; row < N; ++row) magnitude = fmaxf(magnitude, fabsf(y[row]));
    const float scale_factor = magnitude > 0.0f ? 1.0f / magnitude : 1.0f;
    float norm = 0.0f;
    for (int row = 0; row < N; ++row) {
      const float value = y[row] * scale_factor;
      norm += value * value;
    }
    const float inverse = scale_factor / fmaxf(sqrtf(norm), 1e-30f);
    for (int row = 0; row < N; ++row) y[row] *= inverse;
  }
  for (int row = 0; row < N; ++row) Q[row * LD + column] = y[row];
}

template <int N, int LD> __device__ __forceinline__ void normalize_column(float *Q, int column) {
  double norm = 0.0;
  for (int row = 0; row < N; ++row) {
    const double value = Q[row * LD + column];
    norm += value * value;
  }
  const float inverse = norm > 1e-60 ? (float)(1.0 / sqrt(norm)) : 1.0f;
  for (int row = 0; row < N; ++row) Q[row * LD + column] *= inverse;
}

template <int N, int LD> __device__ __forceinline__ void reorthogonalize(float *Q, int lane) {
  for (int pass = 0; pass < 2; ++pass) {
    for (int column = 0; column < N; ++column) {
      __syncwarp();
      if (lane == column) normalize_column<N, LD>(Q, column);
      __syncwarp();
      if (lane < N && lane > column) {
        double dot = 0.0;
        for (int row = 0; row < N; ++row) dot += (double)Q[row * LD + column] * Q[row * LD + lane];
        for (int row = 0; row < N; ++row) Q[row * LD + lane] -= (float)dot * Q[row * LD + column];
      }
    }
  }
}

template <int N, int LD, int PARTS, typename T>
__device__ __forceinline__ bool solve_tridiagonal_vectors(float *d, float *e, float *Q, T *lambda,
                                                          float norm_t, float repair_units, int *needs_mgs,
                                                          int *needs_ql) {
  static_assert(N % PARTS == 0);
  const int lane = threadIdx.x & 31;
  const int eigen = PARTS == 1 ? lane : threadIdx.x / PARTS;
  const int part = PARTS == 1 ? 0 : threadIdx.x % PARTS;
  const bool active = eigen < N;
  const float2 bounds = tridiag_bounds<N>(d, e, lane);
  const float pad = (fabsf(bounds.x) + fabsf(bounds.y)) * 3e-6f + 1e-30f;
  float lo = bounds.x - pad, hi = bounds.y + pad;

  if constexpr (PARTS > 1) {
    const float fraction = 0.2f * (part + 1);
    for (int iteration = 0; iteration < 10; ++iteration) {
      const float midpoint = lo + (hi - lo) * fraction;
      const int count = sturm_count<N>(d, e, midpoint);
      float next_lo = count <= eigen ? midpoint : lo;
      float next_hi = count > eigen ? midpoint : hi;
      #pragma unroll
      for (int offset = 1; offset < PARTS; offset <<= 1) {
        next_lo = fmaxf(next_lo, __shfl_xor_sync(FULL_MASK, next_lo, offset));
        next_hi = fminf(next_hi, __shfl_xor_sync(FULL_MASK, next_hi, offset));
      }
      lo = next_lo;
      hi = next_hi;
    }
  }
  constexpr int BISECTION_ITERS = PARTS == 1 ? 40 : 4;
  if (active) {
    #pragma unroll PARTS
    for (int iteration = 0; iteration < BISECTION_ITERS; ++iteration) {
      const float midpoint = 0.5f * (lo + hi);
      const int count = sturm_count<N>(d, e, midpoint);
      if (count <= eigen) lo = midpoint;
      else hi = midpoint;
    }
  }
  if (active && part == 0) lambda[eigen] = 0.5f * (lo + hi);
  if constexpr (PARTS == 1) __syncwarp();
  else __syncthreads();

  if constexpr (PARTS == 1) {
    if (active) {
      int cluster_start = lane;
      while (cluster_start > 0 && lambda[cluster_start] - lambda[cluster_start - 1] < 1e-3f * norm_t)
        --cluster_start;
      const float perturbation = (1.0f + lane - cluster_start) * ((lane & 1) ? -1.0f : 1.0f);
      inverse_iteration<N, LD, true>(d, e, lambda[lane], perturbation, norm_t, Q, lane);
    }
  } else if (threadIdx.x < 32) {
    const float perturbation = (lane & 1) ? -1.0f : 1.0f;
    inverse_iteration<N, LD, false>(d, e, (float)lambda[lane], perturbation, norm_t, Q, lane);
  }
  if constexpr (PARTS == 1) __syncwarp();
  else __syncthreads();

  if constexpr (PARTS > 1) {
    if (threadIdx.x == 0) *needs_mgs = *needs_ql = 0;
    __syncthreads();
  }

  double orthogonality = 0.0;
  if (active) {
    constexpr int PART_WIDTH = N / PARTS;
    for (int column = part * PART_WIDTH; column < (part + 1) * PART_WIDTH; ++column) {
      double dot = 0.0;
      for (int row = 0; row < N; ++row) dot += (double)Q[row * LD + column] * Q[row * LD + eigen];
      orthogonality += column == eigen ? fabs(dot - 1.0) : fabs(dot);
    }
  }
  #pragma unroll
  for (int offset = 1; offset < PARTS; offset <<= 1)
    orthogonality += __shfl_xor_sync(FULL_MASK, orthogonality, offset);
  constexpr double ORTHOGONALITY_LIMIT = 0.25 * 100.0 * N * 1.1920929e-07;
  const bool bad_orthogonality = active && part == 0 && orthogonality > ORTHOGONALITY_LIMIT;
  bool reorthogonalize_all;
  if constexpr (PARTS == 1) reorthogonalize_all = __any_sync(FULL_MASK, bad_orthogonality);
  else {
    if (bad_orthogonality) atomicOr(needs_mgs, 1);
    __syncthreads();
    reorthogonalize_all = *needs_mgs != 0;
  }
  const bool solver_lane = PARTS == 1 ? active : threadIdx.x < 32;
  if (reorthogonalize_all) {
    if constexpr (PARTS == 1) reorthogonalize<N, LD>(Q, lane);
    else if (threadIdx.x < 32) reorthogonalize<N, LD>(Q, lane);
  } else if (solver_lane) normalize_column<N, LD>(Q, lane);
  if constexpr (PARTS == 1) __syncwarp();
  else __syncthreads();

  double residual = 0.0;
  if (active) {
    for (int row = part; row < N; row += PARTS) {
      const double z = Q[row * LD + eigen];
      double value = (double)d[row] * z;
      if (row) value += (double)e[row - 1] * Q[(row - 1) * LD + eigen];
      if (row < N - 1) value += (double)e[row] * Q[(row + 1) * LD + eigen];
      residual += fabs(value - (double)lambda[eigen] * z);
    }
  }
  #pragma unroll
  for (int offset = 1; offset < PARTS; offset <<= 1)
    residual += __shfl_xor_sync(FULL_MASK, residual, offset);
  const bool bad_residual =
      active && part == 0 && residual > (double)repair_units * N * 1.1920929e-07 * norm_t;
  if constexpr (PARTS == 1) return __any_sync(FULL_MASK, bad_residual);
  if (bad_residual) atomicOr(needs_ql, 1);
  __syncthreads();
  return *needs_ql != 0;
}

template <int N, int WARPS>
__global__ __launch_bounds__(WARPS * 32, 4) void dc_leaf_bisect_kernel(const float *__restrict__ d_in,
                                                                       const float *__restrict__ e_in,
                                                                       float *__restrict__ Q_out,
                                                                       double *__restrict__ L_out,
                                                                       double *__restrict__ e_pad, int problems,
                                                                       int n) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const bool active = lane < N;
  const int problem = blockIdx.x * WARPS + warp;
  if (problem >= problems) return;

  extern __shared__ float leaf_storage[];
  float *d = leaf_storage + warp * (N * N + 3 * N);
  float *e = d + N;
  float *lambda = e + N;
  float *Q = lambda + N;
  const int leaves_per_matrix = n / N;
  const int batch = problem / leaves_per_matrix;
  const int leaf = problem - batch * leaves_per_matrix;
  const int row = leaf * N + lane;
  if (active) {
    const size_t index = (size_t)batch * n + row;
    const float ei = row < n - 1 ? e_in[(size_t)batch * (n - 1) + row] : 0.0f;
    float di = d_in[index];
    if (lane == N - 1 && leaf < leaves_per_matrix - 1) di -= ei;
    if (lane == 0 && leaf > 0) di -= e_in[(size_t)batch * (n - 1) + row - 1];
    d[lane] = di;
    e[lane] = lane < N - 1 ? ei : 0.0f;
    e_pad[index] = (double)ei;
  }
  __syncwarp();

  const float diagonal_max = warp_max(active ? fabsf(d[lane]) : 0.0f);
  const float off_max = warp_max(lane < N - 1 ? fabsf(e[lane]) : 0.0f);
  const float scale = fmaxf(diagonal_max, off_max);
  const float inverse_scale = scale > 0.0f ? 1.0f / scale : 1.0f;
  if (active) d[lane] *= inverse_scale;
  if (lane < N - 1) e[lane] *= inverse_scale;
  const float norm_t = (diagonal_max + 2.0f * off_max) * inverse_scale + 1e-30f;
  __syncwarp();

  const float repair_units = fmaxf(500.0f, 60.0f * n / N);
  if (solve_tridiagonal_vectors<N, N, 1>(d, e, Q, lambda, norm_t, repair_units, nullptr, nullptr)) {
    solve_ql_eigensystem<N, N>(d, e, Q_out + (size_t)problem * N * N,
                               L_out + (size_t)problem * N, scale, lane);
    return;
  }

  if (active) {
    float *output = Q_out + (size_t)problem * N * N;
    for (int row = 0; row < N; ++row) output[row * N + lane] = Q[row * N + lane];
    L_out[(size_t)problem * N + lane] = (double)lambda[lane] * scale;
  }
}

// Correct fast-sqrt rounding at triangular boundaries.
__device__ __forceinline__ int2 syevd32_packed_coord(int ordinal) {
  int row = __float2int_rd(0.5f * (sqrtf(8.0f * ordinal + 1.0f) - 1.0f));
  int base = row * (row + 1) / 2;
  if (base > ordinal) --row;
  else if ((row + 1) * (row + 2) / 2 <= ordinal) ++row;
  base = row * (row + 1) / 2;
  return make_int2(row, ordinal - base);
}

// One resident block solves one 32x32 matrix.
__global__ __launch_bounds__(128, 1) void syevd32_kernel(const float *__restrict__ A_in, float *__restrict__ Q_out,
                                                         float *__restrict__ L_out) {
  constexpr int N = 32, LD = 33, THREADS = 128, WARPS = 4;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  A_in += (size_t)blockIdx.x * N * N;
  Q_out += (size_t)blockIdx.x * N * N;
  L_out += (size_t)blockIdx.x * N;

  extern __shared__ char storage[];
  double *lambda = reinterpret_cast<double *>(storage);
  float *d = reinterpret_cast<float *>(lambda + N);
  float *e = d + N;
  float *A = e + N;
  float *V = A + N * LD;
  float *Z = V + N * LD;
  float *tau = Z + N * LD;
  float *work = tau + N;
  __shared__ unsigned partial[WARPS], scale_bits_shared;
  __shared__ int needs_mgs, needs_ql;

  int2 coord[4];
  #pragma unroll
  for (int slot = 0; slot < 4; ++slot) coord[slot] = syevd32_packed_coord(tid + slot * THREADS);

  constexpr int LOWER_COUNT = (N - 1) * N / 2;
  float held[5] = {};
  unsigned local_max = 0;
  #pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    const int packed = tid + slot * THREADS;
    if (packed < LOWER_COUNT) {
      const int row = 1 + coord[slot].x, col = 1 + coord[slot].y;
      held[slot] = A_in[row * N + col];
      const unsigned bits = __float_as_uint(held[slot]) & 0x7fffffffu;
      local_max = local_max > bits ? local_max : bits;
    }
  }
  if (tid < N) {
    held[4] = A_in[tid * N];
    const unsigned bits = __float_as_uint(held[4]) & 0x7fffffffu;
    local_max = local_max > bits ? local_max : bits;
  }
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned other = __shfl_xor_sync(FULL_MASK, local_max, offset);
    local_max = local_max > other ? local_max : other;
  }
  if (lane == 0) partial[warp] = local_max;
  __syncthreads();
  if (tid == 0) {
    unsigned value = 0;
    for (int w = 0; w < WARPS; ++w) value = value > partial[w] ? value : partial[w];
    scale_bits_shared = value;
  }
  __syncthreads();
  const unsigned scale_bits = scale_bits_shared;
  const float matrix_scale = scale_bits ? __uint_as_float(scale_bits) : 1.0f;
  const bool robust_scale = scale_bits != 0 && (scale_bits < 0x00800000u || scale_bits > 0x7e800000u);
  const float inverse = robust_scale ? 0.0f : 1.0f / matrix_scale;
  const double inverse64 = robust_scale ? fp64_divide(1.0, fp32_to_fp64_preserve(matrix_scale)) : 0.0;
  #pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    const int packed = tid + slot * THREADS;
    if (packed < LOWER_COUNT) {
      const int row = 1 + coord[slot].x, col = 1 + coord[slot].y;
      const float value = apply_fp32_scale(held[slot], robust_scale, inverse, inverse64);
      A[row * LD + col] = value;
      if (row != col) A[col * LD + row] = value;
    }
  }
  if (tid < N) {
    const float value = apply_fp32_scale(held[4], robust_scale, inverse, inverse64);
    A[tid * LD] = value;
    if (tid) A[tid] = value;
  }
  __syncthreads();

  for (int k = 0; k < N - 2; ++k) {
    if (warp == 0) {
      const float alpha = A[(k + 1) * LD + k];
      const float x = lane > k + 1 ? A[lane * LD + k] : 0.0f;
      float y = 0.0f, first_col = 0.0f;
      if (lane > k) {
        first_col = A[lane * LD + k + 1];
        for (int c = k + 2; c < N; ++c) y += A[lane * LD + c] * A[c * LD + k];
      }
      float sumsq = x * x, cross = x * first_col, quad = x * y;
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sumsq += __shfl_xor_sync(FULL_MASK, sumsq, offset);
        cross += __shfl_xor_sync(FULL_MASK, cross, offset);
        quad += __shfl_xor_sync(FULL_MASK, quad, offset);
      }
      const float y1 = __shfl_sync(FULL_MASK, y, k + 1);
      const float a1 = __shfl_sync(FULL_MASK, first_col, k + 1);
      float tau_k, beta, denominator;
      if (sumsq == 0.0f) {
        tau_k = 0.0f;
        beta = alpha;
        denominator = 1.0f;
      } else {
        beta = -copysignf(sqrtf(alpha * alpha + sumsq), alpha);
        tau_k = (beta - alpha) / beta;
        denominator = alpha - beta;
      }
      const float v = lane <= k ? 0.0f : (lane == k + 1 ? 1.0f : x / denominator);
      V[lane * LD + k] = v;
      if (lane == 0) {
        e[k] = beta;
        tau[k] = tau_k;
      }
      if (tau_k != 0.0f) {
        const float inverse = 1.0f / denominator;
        const float w = lane > k ? tau_k * (first_col + y * inverse) : 0.0f;
        const float projection = tau_k * (a1 + (y1 + cross) * inverse + quad * inverse * inverse);
        work[lane] = w - 0.5f * tau_k * projection * v;
      }
    }
    __syncthreads();
    if (tau[k] != 0.0f) {
      const int m = N - 1 - k, count = m * (m + 1) / 2;
      #pragma unroll
      for (int slot = 0; slot < 4; ++slot) {
        if (tid + slot * THREADS < count) {
          const int row = k + 1 + coord[slot].x, col = k + 1 + coord[slot].y;
          const float value = A[row * LD + col] -
                              (V[row * LD + k] * work[col] + work[row] * V[col * LD + k]);
          A[row * LD + col] = value;
          if (row != col) A[col * LD + row] = value;
        }
      }
      __syncthreads();
    }
  }
  if (warp == 0) d[lane] = A[lane * LD + lane];
  if (tid == 0) e[N - 2] = A[(N - 1) * LD + N - 2];
  __syncthreads();

  const float diagonal_max = warp_max(fabsf(d[lane]));
  const float off_max = warp_max(lane < N - 1 ? fabsf(e[lane]) : 0.0f);
  const float norm_t = diagonal_max + 2.0f * off_max + 1e-30f;
  const bool repair =
      solve_tridiagonal_vectors<N, LD, 4>(d, e, Z, lambda, norm_t, 32.0f, &needs_mgs, &needs_ql);
  if (repair && warp == 0) solve_ql_eigensystem<N, LD>(d, e, Z, lambda, 1.0f, lane);
  __syncthreads();
  for (int k = N - 3; k >= 0; --k) {
    if (tau[k] != 0.0f) {
      const int column = tid >> 2, part = tid & 3;
      float sum0 = 0.0f, sum1 = 0.0f;
      #pragma unroll
      for (int offset = 0; offset < 8; offset += 2) {
        const int i0 = k + 1 + part + 4 * offset;
        const int i1 = i0 + 4;
        if (i0 < N) sum0 += V[i0 * LD + k] * Z[i0 * LD + column];
        if (i1 < N) sum1 += V[i1 * LD + k] * Z[i1 * LD + column];
      }
      float projection = sum0 + sum1;
      projection += __shfl_xor_sync(FULL_MASK, projection, 1);
      projection += __shfl_xor_sync(FULL_MASK, projection, 2);
      if (part == 0) work[column] = projection;
      __syncthreads();
      const int rows = N - 1 - k;
      for (int index = tid; index < rows * N; index += THREADS) {
        const int row = k + 1 + index / N, col = index % N;
        Z[row * LD + col] -= tau[k] * V[row * LD + k] * work[col];
      }
      __syncthreads();
    }
  }

  for (int index = tid; index < N * N; index += THREADS) Q_out[index] = Z[index / N * LD + index % N];
  if (warp == 0) {
    const double value = lambda[lane] * fp32_to_fp64_preserve(matrix_scale);
    L_out[lane] = fp64_to_fp32_preserve(value);
  }
}

auto syevd_block(const at::Tensor &A) {
  auto Q = at::empty_like(A);
  auto L = at::empty({A.size(0), 32}, A.options());
  constexpr int smem_bytes = 32 * sizeof(double) + (3 * 32 * 33 + 4 * 32) * sizeof(float) + 64;
  syevd32_kernel<<<A.size(0), 128, smem_bytes, current_stream()>>>(
      A.data_ptr<float>(), Q.data_ptr<float>(), L.data_ptr<float>());
  return std::make_tuple(Q, L);
}

auto dc_leaf_solve(const at::Tensor &d, const at::Tensor &e) {
  const int batch = static_cast<int>(d.size(0));
  const int n = static_cast<int>(d.size(1));
  const int leaf = n < 512 ? 22 : 32;
  const int problems = batch * n / leaf;
  auto Q = at::empty({problems, leaf, leaf}, d.options());
  auto L = at::empty({problems, leaf}, d.options().dtype(at::kDouble));
  auto e_pad = at::empty({batch, n}, d.options().dtype(at::kDouble));
  constexpr int WARPS = 8;
  const long blocks = ((long)problems + WARPS - 1) / WARPS;
  if (leaf == 32) {
    constexpr size_t smem_bytes = WARPS * (32 * 32 + 3 * 32) * sizeof(float);
    dc_leaf_bisect_kernel<32, WARPS><<<(unsigned)blocks, WARPS * 32, smem_bytes, current_stream()>>>(
        d.data_ptr<float>(), e.data_ptr<float>(), Q.data_ptr<float>(), L.data_ptr<double>(), e_pad.data_ptr<double>(),
        problems, n);
  } else {
    constexpr size_t smem_bytes = WARPS * (22 * 22 + 3 * 22) * sizeof(float);
    dc_leaf_bisect_kernel<22, WARPS><<<(unsigned)blocks, WARPS * 32, smem_bytes, current_stream()>>>(
        d.data_ptr<float>(), e.data_ptr<float>(), Q.data_ptr<float>(), L.data_ptr<double>(), e_pad.data_ptr<double>(),
        problems, n);
  }
  return std::make_tuple(L, Q, e_pad);
}

// Batched tridiagonal divide-and-conquer merge.
namespace dc {

// Defeat fast-math's approximate division.
__device__ __forceinline__ double ieee_rcp(double value) { return __drcp_rn(value); }

__device__ __forceinline__ double secular_divide(double numerator, double denominator) {
  return numerator / denominator;
}
__device__ __forceinline__ float secular_divide(float numerator, float denominator) {
  return __fdiv_rn(numerator, denominator);
}

template <typename T>
__device__ __forceinline__ T secular_bracket_step(T psi, T psip, T phi, T phip,
                                                  T gap_lo, T gap_hi, T eta,
                                                  T &lo, T &hi, bool positive_interval,
                                                  T &residual_out, T &error_bound_out) {
  T residual = T(1) + psi + phi;
  residual_out = residual;
  error_bound_out = fabs(psi) + fabs(phi) + T(1);
  bool up = positive_interval ? residual < T(0) : residual > T(0);
  if (up)
    lo = eta;
  else
    hi = eta;
  T delta_lo = gap_lo - eta, delta_hi = gap_hi - eta;
  T A = psip * delta_lo * delta_lo, Bc = phip * delta_hi * delta_hi;
  T K = T(1) + (psi - psip * delta_lo) + (phi - phip * delta_hi);
  T a1 = -(K * (gap_lo + gap_hi) + A + Bc);
  T a0 = K * gap_lo * gap_hi + A * gap_hi + Bc * gap_lo;
  T disc = a1 * a1 - T(4) * K * a0;
  if (K != T(0) && disc >= T(0)) {
    T sq = sqrt(disc);
    T q = T(-0.5) * (a1 + ((a1 >= T(0)) ? sq : -sq));
    T r1 = secular_divide(q, K), r2 = secular_divide(a0, q);
    bool i1 = (r1 > lo && r1 < hi), i2 = (r2 > lo && r2 < hi);
    if (i1 && !i2) return r1;
    if (i2 && !i1) return r2;
    if (i1 && i2) return fabs(r1 - eta) < fabs(r2 - eta) ? r1 : r2;
  }
  return T(0.5) * (lo + hi);
}

// Li's middle-way secular update.
template <bool ILP>
__device__ __forceinline__ double middle_way_step(
    const double *__restrict__ d, const double *__restrict__ z, int k, int split,
    double pole, double rho, double gap_lo, double gap_hi, double eta,
    double &lo, double &hi, bool positive, double &residual_out,
    double &error_bound_out) {
  double psi, psip, phi, phip;
  if constexpr (ILP) {
    double psi0 = 0, psi1 = 0, psip0 = 0, psip1 = 0;
    int j = 0;
    for (; j + 1 < split; j += 2) {
      double den0 = (d[j] - pole) - eta, den1 = (d[j + 1] - pole) - eta;
      double inv0 = ieee_rcp(den0), inv1 = ieee_rcp(den1);
      double r0 = (z[j] * z[j]) * inv0, r1 = (z[j + 1] * z[j + 1]) * inv1;
      psi0 += r0;
      psi1 += r1;
      psip0 += r0 * inv0;
      psip1 += r1 * inv1;
    }
    for (; j < split; ++j) {
      double den = (d[j] - pole) - eta;
      double inv = ieee_rcp(den);
      double r = (z[j] * z[j]) * inv;
      psi0 += r;
      psip0 += r * inv;
    }
    double phi0 = 0, phi1 = 0, phip0 = 0, phip1 = 0;
    j = split;
    for (; j + 1 < k; j += 2) {
      double den0 = (d[j] - pole) - eta, den1 = (d[j + 1] - pole) - eta;
      double inv0 = ieee_rcp(den0), inv1 = ieee_rcp(den1);
      double r0 = (z[j] * z[j]) * inv0, r1 = (z[j + 1] * z[j + 1]) * inv1;
      phi0 += r0;
      phi1 += r1;
      phip0 += r0 * inv0;
      phip1 += r1 * inv1;
    }
    for (; j < k; ++j) {
      double den = (d[j] - pole) - eta;
      double inv = ieee_rcp(den);
      double r = (z[j] * z[j]) * inv;
      phi0 += r;
      phip0 += r * inv;
    }
    psi = (psi0 + psi1) * rho;
    psip = (psip0 + psip1) * rho;
    phi = (phi0 + phi1) * rho;
    phip = (phip0 + phip1) * rho;
  } else {
    double psi_ = 0, psip_ = 0, phi_ = 0, phip_ = 0;
    for (int j = 0; j < k; ++j) {
      double den = (d[j] - pole) - eta;
      double zz = z[j] * z[j];
      double inv = ieee_rcp(den);
      double r = zz * inv;
      double rp = r * inv;
      if (j < split) {
        psi_ += r;
        psip_ += rp;
      } else {
        phi_ += r;
        phip_ += rp;
      }
    }
    psi = psi_ * rho;
    psip = psip_ * rho;
    phi = phi_ * rho;
    phip = phip_ * rho;
  }
  return secular_bracket_step(psi, psip, phi, phip, gap_lo, gap_hi, eta,
                              lo, hi, positive, residual_out, error_bound_out);
}

__device__ __forceinline__ float2 fsub2(float2 a, float2 b) {
  float2 r;
  asm("{\n\t.reg .b64 ra, rb, rc;\n\t"
      "mov.b64 ra, {%2,%3};\n\t"
      "mov.b64 rb, {%4,%5};\n\t"
      "sub.rn.f32x2 rc, ra, rb;\n\t"
      "mov.b64 {%0,%1}, rc;\n\t}"
      : "=f"(r.x), "=f"(r.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return r;
}

__device__ __forceinline__ float2 rcp2(float2 d) {
  float x0, x1;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(x0) : "f"(d.x));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(x1) : "f"(d.y));
  float2 x = make_float2(x0, x1);
  float2 e = fsub2(make_float2(1.f, 1.f), __fmul2_rn(d, x));
  return __ffma2_rn(x, e, x);
}

__device__ __forceinline__ float rcp1(float d) {
  float x;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(x) : "f"(d));
  return fmaf(x, fmaf(-d, x, 1.0f), x);
}

__device__ __forceinline__ void two_sum(float2 &s, float2 &e, float2 x) {
  float2 t = __fadd2_rn(s, x);
  float2 bb = fsub2(t, s);
  e = __fadd2_rn(e, __fadd2_rn(fsub2(s, fsub2(t, bb)), fsub2(x, bb)));
  s = t;
}

__device__ __forceinline__ void two_sum(float &s, float &e, float x) {
  float t = s + x;
  float bb = t - s;
  e += (s - (t - bb)) + (x - bb);
  s = t;
}

__device__ __forceinline__ void accumulate_packed_secular_pairs(const float *__restrict__ d,
                                                                const float *__restrict__ z2, int begin, int end,
                                                                float2 shift2, float2 &sum, float2 &error,
                                                                float2 &derivative) {
  for (int j = begin; j < end; j += 2) {
    float2 denominator = __fadd2_rn(*reinterpret_cast<const float2 *>(d + j), shift2);
    float2 inverse = rcp2(denominator);
    float2 term = __fmul2_rn(*reinterpret_cast<const float2 *>(z2 + j), inverse);
    derivative = __ffma2_rn(term, inverse, derivative);
    two_sum(sum, error, term);
  }
}

// Two independent fp32 lanes share each arithmetic instruction in the secular seed.
__device__ __forceinline__ float middle_way_seed_step_x2(
    const float *__restrict__ d, const float *__restrict__ z2, int k, int split,
    float pole, float rho, float gap_lo, float gap_hi, float eta,
    float &lo, float &hi, bool positive, float &residual_out,
    float &error_bound_out) {
  const float shift = -pole - eta;
  const float2 shift2 = make_float2(shift, shift);
  float psi, psi_error, psip, phi, phi_error, phip;
  {
    float2 s2 = {0.f, 0.f}, e2 = {0.f, 0.f}, p2 = {0.f, 0.f};
    const int pair_end = split & ~1;
    accumulate_packed_secular_pairs(d, z2, 0, pair_end, shift2, s2, e2, p2);
    float s = s2.x, e = e2.x + e2.y, p = p2.x + p2.y;
    two_sum(s, e, s2.y);
    if (split & 1) {
      float inv = rcp1(d[split - 1] + shift);
      float r = z2[split - 1] * inv;
      p = fmaf(r, inv, p);
      two_sum(s, e, r);
    }
    psi = s;
    psi_error = e;
    psip = p;
  }
  {
    float2 s2 = {0.f, 0.f}, e2 = {0.f, 0.f}, p2 = {0.f, 0.f};
    float sum0 = 0.f, error0 = 0.f, derivative0 = 0.f;
    int j = split;
    if ((j & 1) && j < k) {
      float inv = rcp1(d[j] + shift);
      float r = z2[j] * inv;
      derivative0 = fmaf(r, inv, derivative0);
      two_sum(sum0, error0, r);
      ++j;
    }
    const int pair_end = j + ((k - j) & ~1);
    accumulate_packed_secular_pairs(d, z2, j, pair_end, shift2, s2, e2, p2);
    if (pair_end < k) {
      float inv = rcp1(d[pair_end] + shift);
      float r = z2[pair_end] * inv;
      derivative0 = fmaf(r, inv, derivative0);
      two_sum(sum0, error0, r);
    }
    float s = s2.x, e = e2.x + e2.y + error0;
    float p = p2.x + p2.y + derivative0;
    two_sum(s, e, s2.y);
    two_sum(s, e, sum0);
    phi = s;
    phi_error = e;
    phip = p;
  }
  psi = (psi + psi_error) * rho;
  psip *= rho;
  phi = (phi + phi_error) * rho;
  phip *= rho;
  return secular_bracket_step(psi, psip, phi, phip, gap_lo, gap_hi, eta,
                              lo, hi, positive, residual_out, error_bound_out);
}

__device__ __forceinline__ double fast_rcp(double value) {
  double x;
  asm("rcp.approx.ftz.f64 %0, %1;" : "=d"(x) : "d"(value));
  double r = fma(-value, x, 1.0);
  r = fma(r, r, r);
  x = fma(x, r, x);
  return fma(x, fma(-value, x, 1.0), x);
}

__device__ __forceinline__ int warp_scan_inclusive(int value) {
  const int lane = threadIdx.x & 31;
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int add = __shfl_up_sync(FULL_MASK, value, offset);
    if (lane >= offset) value += add;
  }
  return value;
}

__device__ __forceinline__ void block_scan_inclusive(
    int *values, int *scratch, int m, int tid, int threads) {
  const int items_per_thread = cdiv(m, threads);
  const int begin = tid * items_per_thread;
  const int end = min(begin + items_per_thread, m);
  int sum = 0;
  for (int i = begin; i < end; ++i) {
    sum += values[i];
    values[i] = sum;
  }

  const int prefix = warp_scan_inclusive(sum);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 31) scratch[warp] = prefix;
  __syncthreads();

  if (warp == 0) {
    const int warp_prefix = warp_scan_inclusive(lane < threads / 32 ? scratch[lane] : 0);
    if (lane < threads / 32) scratch[lane] = warp_prefix;
  }
  __syncthreads();

  const int offset = prefix - sum + (warp ? scratch[warp - 1] : 0);
  for (int i = begin; i < end; ++i) values[i] += offset;
  __syncthreads();
}

__device__ __forceinline__ int sorted_rank(const double *values, int size, double key, bool after_equal) {
  int lo = 0, hi = size;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (values[mid] < key || (after_equal && values[mid] == key))
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

template <bool HALF_WEIGHTS>
__global__ __launch_bounds__(256, 1) void dc_prep_kernel(
    const double *__restrict__ d_left, const double *__restrict__ d_right,
    const void *__restrict__ z_left, const void *__restrict__ z_right,
    long d_left_stride, long d_right_stride, long z_left_stride, long z_right_stride,
    const double *__restrict__ rho_in, long rho_batch_stride, long rho_merge_stride,
    int merges_per_matrix, double *__restrict__ d_out, double *__restrict__ z_out,
    int *__restrict__ k_out, double *__restrict__ rho_out,
    int *__restrict__ inverse_order, int *__restrict__ permutation_out,
    double *__restrict__ reflectors_out, double *__restrict__ reflector_beta_out,
    int *__restrict__ segment_start_out, int *__restrict__ segment_count_out,
    int h, int m, double deflation_multiplier, double gap_multiplier) {
  const int problem = blockIdx.x;
  const int tid = threadIdx.x;
  const int threads = blockDim.x;
  constexpr double EPS = 2.220446049250313e-16;
  constexpr double GAP_FACTOR = 4.5e7;

  extern __shared__ double storage[];
  double *d = storage;
  double *z = d + m;
  double *reflector = z + m;
  double *segment_work0 = reflector + m;
  double *segment_work1 = segment_work0 + m;
  int *permutation = reinterpret_cast<int *>(segment_work1 + m);
  int *segment_id = permutation + m;
  int *flags = segment_id + m;
  int *segment_start = flags + m;
  int *scan_scratch = segment_start + m;
  int *position = scan_scratch + m;
  __shared__ double shared_scale, shared_z_norm, shared_rho;
  __shared__ int shared_segment_count, shared_k;
  __shared__ double reduction[48];

  const double *left_values = d_left + (size_t)problem * d_left_stride;
  const double *right_values = d_right + (size_t)problem * d_right_stride;
  for (int source = tid; source < m; source += threads) {
    const bool right = source >= h;
    const int index = right ? source - h : source;
    const double value = right ? right_values[index] : left_values[index];
    const int dst = index + sorted_rank(right ? left_values : right_values, h, value, right);
    d[dst] = value;
    if constexpr (HALF_WEIGHTS) {
      const __half *left_weights = static_cast<const __half *>(z_left) +
                                   (size_t)problem * z_left_stride;
      const __half *right_weights = static_cast<const __half *>(z_right) +
                                    (size_t)problem * z_right_stride;
      z[dst] = (double)__half2float(right ? right_weights[index] : left_weights[index]);
    } else {
      const float *left_weights = static_cast<const float *>(z_left) +
                                  (size_t)problem * z_left_stride;
      const float *right_weights = static_cast<const float *>(z_right) +
                                   (size_t)problem * z_right_stride;
      z[dst] = (double)(right ? right_weights[index] : left_weights[index]);
    }
    permutation[dst] = source;
  }
  if (tid == 0) {
    shared_rho = merges_per_matrix > 0
                     ? rho_in[(size_t)(problem / merges_per_matrix) * rho_batch_stride +
                              (size_t)(problem % merges_per_matrix) * rho_merge_stride]
                     : rho_in[problem];
  }
  __syncthreads();

  double max_abs = 0.0, z_norm2 = 0.0;
  for (int i = tid; i < m; i += threads) {
    const double value = fabs(d[i]);
    if (value > max_abs) max_abs = value;
    z_norm2 += z[i] * z[i];
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    max_abs = fmax(max_abs, __shfl_down_sync(FULL_MASK, max_abs, offset));
    z_norm2 += __shfl_down_sync(FULL_MASK, z_norm2, offset);
  }
  if ((tid & 31) == 0) {
    reduction[tid >> 5] = max_abs;
    reduction[(tid >> 5) + 24] = z_norm2;
  }
  __syncthreads();
  if (tid == 0) {
    double block_max = 0.0, block_norm2 = 0.0;
    const int warps = (threads + 31) >> 5;
    for (int w = 0; w < warps; ++w) {
      block_max = fmax(block_max, reduction[w]);
      block_norm2 += reduction[w + 24];
    }
    shared_scale = fmax(block_max, 1e-30);
    shared_z_norm = fmax(sqrt(block_norm2), 1e-300);
  }
  __syncthreads();
  const double scale = shared_scale;
  const double z_norm = shared_z_norm;
  const double gap_tol = GAP_FACTOR * EPS * scale * gap_multiplier;

  for (int i = tid; i < m; i += threads) {
    const int start = i == 0 ? 1 : (d[i] - d[i - 1] > gap_tol ? 1 : 0);
    flags[i] = start;
    segment_id[i] = start;
  }
  __syncthreads();
  block_scan_inclusive(segment_id, scan_scratch, m, tid, threads);
  if (tid == 0) shared_segment_count = segment_id[m - 1];
  __syncthreads();
  const int segment_count = shared_segment_count;
  const size_t problem_base = (size_t)problem * m;
  if (segment_count == m) {
    for (int i = tid; i < m; i += threads) {
      segment_start[i] = i;
      reflectors_out[problem_base + i] = 0.0;
      reflector_beta_out[problem_base + i] = 0.0;
    }
  } else {
    for (int i = tid; i < m; i += threads) segment_id[i] -= 1;
    __syncthreads();

    for (int c = tid; c < m; c += threads) {
      segment_start[c] = m;
      segment_work0[c] = 0.0;
      segment_work1[c] = 0.0;
    }
    __syncthreads();
    for (int i = tid; i < m; i += threads) {
      const int segment = segment_id[i];
      if (flags[i]) segment_start[segment] = i;
      atomicAdd(&segment_work0[segment], 1.0);
      atomicAdd(&segment_work1[segment], z[i] * z[i]);
    }
    __syncthreads();

    for (int i = tid; i < m; i += threads) {
      const int segment = segment_id[i];
      if (segment_work0[segment] > 1.5) {
        if (flags[i]) {
          const double segment_norm = sqrt(fmax(segment_work1[segment], 0.0));
          const double representative = z[segment_start[segment]];
          const double sign = representative >= 0.0 ? 1.0 : -1.0;
          reflector[i] = z[i] + sign * segment_norm;
        } else {
          reflector[i] = z[i];
        }
      } else {
        reflector[i] = 0.0;
      }
    }
    __syncthreads();
    for (int c = tid; c < m; c += threads) {
      segment_work0[c] = 0.0;
      segment_work1[c] = 0.0;
    }
    __syncthreads();
    for (int i = tid; i < m; i += threads) {
      const int segment = segment_id[i];
      atomicAdd(&segment_work0[segment], reflector[i] * reflector[i]);
      atomicAdd(&segment_work1[segment], reflector[i] * z[i]);
    }
    __syncthreads();
    for (int i = tid; i < m; i += threads) {
      const int segment = segment_id[i];
      const double norm2 = segment_work0[segment];
      const double beta = norm2 > 0.0 ? 2.0 / norm2 : 0.0;
      z[i] -= reflector[i] * beta * segment_work1[segment];
      reflector_beta_out[problem_base + i] = beta;
      reflectors_out[problem_base + i] = reflector[i];
    }
    __syncthreads();
  }

  const double rho = shared_rho;
  const bool decoupled = fabs(rho) < 1e-300;
  const double z_tol = 8.0 * m * EPS * z_norm * deflation_multiplier;
  for (int i = tid; i < m; i += threads) {
    const int active = (!decoupled && fabs(z[i]) > z_tol) ? 1 : 0;
    flags[i] = active;
    position[i] = active;
  }
  __syncthreads();
  block_scan_inclusive(position, scan_scratch, m, tid, threads);
  if (tid == 0) shared_k = position[m - 1];
  __syncthreads();
  const int k = shared_k;
  for (int i = tid; i < m; i += threads) {
    const int inclusive = position[i];
    const int exclusive = inclusive - flags[i];
    position[i] = flags[i] ? exclusive : k + i - exclusive;
  }
  __syncthreads();
  const double jitter = 8.0 * EPS * scale;
  for (int i = tid; i < m; i += threads) {
    const int dst = position[i];
    double pole = d[i];
    if (flags[i]) pole += jitter * (double)dst;
    d_out[problem_base + dst] = pole;
    z_out[problem_base + dst] = z[i];
    inverse_order[problem_base + i] = dst;
    permutation_out[problem_base + i] = permutation[i];
    segment_start_out[problem_base + i] = segment_start[i];
  }
  if (tid == 0) {
    k_out[problem] = k;
    segment_count_out[problem] = segment_count;
    rho_out[problem] = decoupled ? 1.0 : rho;
  }
}

struct MergeWorkspace {
  MergeWorkspace(double *fp64_storage, int *i32_storage, int64_t elements, int problems)
      : d(fp64_storage), z(d + elements), rho(z + elements),
        reflectors(rho + problems), reflector_beta(reflectors + elements), k(i32_storage),
        segment_count(k + problems), inverse_order(segment_count + problems),
        permutation(inverse_order + elements), segment_start(permutation + elements) {}

  double *d;
  double *z;
  double *rho;
  double *reflectors;
  double *reflector_beta;
  int *k;
  int *segment_count;
  int *inverse_order;
  int *permutation;
  int *segment_start;
};

void launch_dc_prep(const at::Tensor &D, const at::Tensor &Q, const at::Tensor &rho,
                    const MergeWorkspace &workspace, double deflation_multiplier) {
  const int problems = static_cast<int>(D.size(0));
  const int h = static_cast<int>(D.size(2));
  const int m = 2 * h;
  const int merges_per_matrix = problems / static_cast<int>(rho.size(0));
  const double *D_data = D.data_ptr<double>();
  const char *Q_data = static_cast<const char *>(Q.data_ptr());
  const size_t element_bytes = Q.element_size();
  const void *zL = Q_data + (size_t)(h - 1) * Q.stride(2) * element_bytes;
  const void *zR = Q_data + (size_t)Q.stride(1) * element_bytes;
  const int threads = m <= 256 ? 128 : 256;
  const size_t smem_bytes = (size_t)(5 * m) * sizeof(double) + (size_t)(6 * m) * sizeof(int);
  static const auto float_kernel = [] {
    constexpr int max_smem_bytes = 2048 * (5 * sizeof(double) + 6 * sizeof(int));
    cudaFuncSetAttribute(dc_prep_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem_bytes);
    cudaFuncSetAttribute(dc_prep_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem_bytes);
    return dc_prep_kernel<false>;
  }();
  auto launch = [&](auto kernel) {
    kernel<<<problems, threads, smem_bytes, current_stream()>>>(
        D_data, D_data + D.stride(1), zL, zR, (long)D.stride(0),
        (long)D.stride(0), (long)Q.stride(0), (long)Q.stride(0), rho.data_ptr<double>(),
        (long)rho.stride(0), m, merges_per_matrix, workspace.d, workspace.z,
        workspace.k, workspace.rho, workspace.inverse_order, workspace.permutation,
        workspace.reflectors, workspace.reflector_beta, workspace.segment_start, workspace.segment_count, h,
        m, deflation_multiplier, 1.0);
  };
  auto kernel = Q.dtype() == at::kHalf ? dc_prep_kernel<true> : float_kernel;
  launch(kernel);
}

// One implementation serves ordinary and clustered merges. Cluster ranks
// partition roots, poles, and output columns; one rank compiles to the ordinary CTA.
__device__ __forceinline__ double read_vector(float value) { return (double)value; }
__device__ __forceinline__ double read_vector(__half value) { return (double)__half2float(value); }
__device__ __forceinline__ void write_vector(float *output, double value) { *output = (float)value; }
__device__ __forceinline__ void write_vector(__half *output, double value) {
  *output = __float2half_rn((float)value);
}

template <int CLUSTER_SIZE, typename T>
__global__ __launch_bounds__((CLUSTER_SIZE == 1) ? 256 : 1024, (CLUSTER_SIZE == 1) ? 5 : 1)
void merge_build_kernel(
    const double *__restrict__ d_in, const double *__restrict__ z_in,
    const int *__restrict__ k_in, const double *__restrict__ rho_in,
    const int *__restrict__ inverse_order_in, const int *__restrict__ permutation_in,
    const double *__restrict__ reflectors_in, const double *__restrict__ reflector_beta_in,
    const int *__restrict__ segment_start_in, const int *__restrict__ segment_count_in,
    T *__restrict__ V, double *__restrict__ L, int m,
    int newton_steps, int seed_steps,
    double residual_tolerance, double step_tolerance) {
  int rank = 0;
  if constexpr (CLUSTER_SIZE > 1) rank = cg::this_cluster().block_rank();
  const int problem = blockIdx.x / CLUSTER_SIZE;
  const int tid = threadIdx.x;
  const int threads = blockDim.x;

  extern __shared__ double storage[];
  double *d = storage;
  double *z = d + m;
  double *eta = z + m;
  double *z_hat = eta + m;
  double *column_scale = z_hat + m;
  double *reflectors = column_scale + m;
  double *reflector_beta = reflectors + m;
  float *d_f32 = reinterpret_cast<float *>(reflector_beta + m);
  float *z2_f32 = d_f32 + m;
  int *inverse_order = reinterpret_cast<int *>(z2_f32 + m);
  int *permutation = inverse_order + m;
  int *segment_start = permutation + m;
  int *output_order = segment_start + m;
  __shared__ int shared_k;
  __shared__ double shared_rho;
  __shared__ int shared_segment_count;
  __shared__ double shared_far;

  const size_t problem_base = (size_t)problem * m;
  for (int i = tid; i < m; i += threads) {
    d[i] = d_in[problem_base + i];
    z[i] = z_in[problem_base + i];
    d_f32[i] = (float)d[i];
    const float z_f32 = (float)z[i];
    z2_f32[i] = z_f32 * z_f32;
    reflectors[i] = reflectors_in[problem_base + i];
    reflector_beta[i] = reflector_beta_in[problem_base + i];
    inverse_order[i] = inverse_order_in[problem_base + i];
    permutation[i] = permutation_in[problem_base + i];
    segment_start[i] = segment_start_in[problem_base + i];
    eta[i] = 0.0;
    z_hat[i] = 0.0;
  }
  if (tid == 0) {
    shared_k = k_in[problem];
    shared_rho = rho_in[problem];
    shared_segment_count = segment_count_in[problem];
  }
  __syncthreads();
  const int k = shared_k;
  const double rho = shared_rho;
  const bool positive = rho > 0.0;

  const int roots_per_rank = (k + CLUSTER_SIZE - 1) / CLUSTER_SIZE;
  const int columns_per_rank = (m + CLUSTER_SIZE - 1) / CLUSTER_SIZE;
  const int root_begin = rank * roots_per_rank;
  const int root_end = min((rank + 1) * roots_per_rank, k);
  const int column_begin = rank * columns_per_rank;
  const int column_end = min((rank + 1) * columns_per_rank, m);

  double part = 0.0;
  for (int j = tid; j < k; j += threads) part += z[j] * z[j];
  __shared__ double reduction[32];
  for (int offset = 16; offset > 0; offset >>= 1)
    part += __shfl_down_sync(0xffffffffu, part, offset);
  if ((tid & 31) == 0) reduction[tid >> 5] = part;
  __syncthreads();
  if (tid == 0) {
    double s = 0.0;
    const int warps = (threads + 31) >> 5;
    for (int w = 0; w < warps; ++w) s += reduction[w];
    shared_far = rho * s;
  }
  __syncthreads();
  const double far = shared_far;

  const float rho_f32 = (float)rho, far_f32 = (float)far;
  for (int i = root_begin + tid; i < root_end; i += threads) {
    const int split = positive ? i + 1 : i;
    const float pole_f = d_f32[i];
    float gap_lo_f, gap_hi_f;
    if (positive) {
      gap_lo_f = 0.0f;
      gap_hi_f = (i == k - 1) ? far_f32 : d_f32[i + 1] - pole_f;
    } else {
      gap_lo_f = (i == 0) ? far_f32 : -(pole_f - d_f32[i - 1]);
      gap_hi_f = 0.0f;
    }
    const float gap_width_f = gap_hi_f - gap_lo_f;
    float lo_f = gap_lo_f, hi_f = gap_hi_f;
    float eta_f = 0.5f * (gap_lo_f + gap_hi_f);
    #pragma unroll 1
    for (int iteration = 0; iteration < seed_steps; ++iteration) {
      float residual_f, error_bound_f;
      float next_eta_f = middle_way_seed_step_x2(
          d_f32, z2_f32, k, split, pole_f, rho_f32, gap_lo_f, gap_hi_f,
          eta_f, lo_f, hi_f, positive, residual_f, error_bound_f);
      if (fabsf(residual_f) <= 2e-7f * error_bound_f) break;
      if (fabsf(next_eta_f - eta_f) <= 1e-6f * gap_width_f) {
        eta_f = next_eta_f;
        break;
      }
      eta_f = next_eta_f;
    }
    const double pole = d[i];
    double lo, hi;
    if (positive) {
      lo = 0.0;
      hi = (i == k - 1) ? far : d[i + 1] - pole;
    } else {
      lo = (i == 0) ? far : -(pole - d[i - 1]);
      hi = 0.0;
    }
    const double gap_lo = lo, gap_hi = hi, gap_width = gap_hi - gap_lo;
    double eta_i = (double)eta_f;
    if (!(eta_i > lo && eta_i < hi)) eta_i = 0.5 * (lo + hi);
    #pragma unroll 1
    for (int iteration = 0; iteration < newton_steps; ++iteration) {
      double residual, error_bound;
      double next_eta = middle_way_step<(CLUSTER_SIZE > 1)>(
          d, z, k, split, pole, rho, gap_lo, gap_hi, eta_i, lo, hi,
          positive, residual, error_bound);
      if (fabs(residual) <= residual_tolerance * error_bound) break;
      if (fabs(next_eta - eta_i) <= step_tolerance * gap_width) {
        eta_i = next_eta;
        break;
      }
      eta_i = next_eta;
    }
    eta[i] = eta_i;
  }
  // Publish every eta before forming z_hat.
  if constexpr (CLUSTER_SIZE > 1) {
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    for (int i = tid; i < k; i += threads) {
      const int owner = i / roots_per_rank;
      if (owner != rank) eta[i] = ((const double *)cluster.map_shared_rank(eta, owner))[i];
    }
  }
  __syncthreads();

  const double inv_sqrt_rho = rsqrt(fabs(rho));
  for (int j = root_begin + tid; j < root_end; j += threads) {
    const double pole = d[j], eta_j = eta[j];
    double log_product = (double)logf(fmaxf(fabsf((float)eta_j), 1e-30f));
    for (int kk = 0; kk < j; ++kk) {
      double pole_delta = d[kk] - pole;
      float ratio = (float)(pole_delta + eta[kk]) * rcp1((float)pole_delta);
      log_product += (double)logf(fmaxf(fabsf(ratio), 1e-30f));
    }
    for (int kk = j + 1; kk < k; ++kk) {
      double pole_delta = d[kk] - pole;
      float ratio = (float)(pole_delta + eta[kk]) * rcp1((float)pole_delta);
      log_product += (double)logf(fmaxf(fabsf(ratio), 1e-30f));
    }
    double magnitude = exp(0.5 * log_product) * inv_sqrt_rho;
    double sign = z[j] >= 0.0 ? 1.0 : -1.0;
    z_hat[j] = magnitude * sign;
  }
  if constexpr (CLUSTER_SIZE > 1) {
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    for (int j = tid; j < k; j += threads) {
      const int owner = j / roots_per_rank;
      if (owner != rank)
        z_hat[j] = ((const double *)cluster.map_shared_rank(z_hat, owner))[j];
    }
  }
  __syncthreads();

  double z_max = 0.0;
  for (int j = tid; j < k; j += threads) z_max = fmax(z_max, fabs(z_hat[j]));
  for (int offset = 16; offset > 0; offset >>= 1)
    z_max = fmax(z_max, __shfl_down_sync(0xffffffffu, z_max, offset));
  if ((tid & 31) == 0) reduction[tid >> 5] = z_max;
  __syncthreads();
  if (tid == 0) {
    double value = 0.0;
    for (int warp = 0; warp < (threads + 31) / 32; ++warp)
      value = fmax(value, reduction[warp]);
    shared_far = value;
  }
  __syncthreads();
  for (int i = column_begin + tid; i < min(column_end, k); i += threads) {
    const double pole = d[i], eta_i = eta[i];
    double min_denominator = 1e300;
    const int jlo = i > 0 ? i - 1 : 0;
    const int jhi = i + 1 < k ? i + 1 : k - 1;
    for (int j = jlo; j <= jhi; ++j) {
      const double delta = (d[j] - pole) - eta_i;
      min_denominator = fmin(min_denominator, fmax(fabs(delta), 1e-300));
    }
    double max_component = shared_far * ieee_rcp(min_denominator);
    double s = 0.0;
    if (max_component > 0.0) {
      const double inverse_max = ieee_rcp(max_component);
      for (int j = 0; j < k; ++j) {
        double delta = (d[j] - pole) - eta_i;
        if (fabs(delta) < 1e-300) delta = delta < 0.0 ? -1e-300 : 1e-300;
        double inv = fast_rcp(delta);
        double r = z_hat[j] * inv;
        r = fma(fma(-r, delta, z_hat[j]), inv, r);
        double v = r * inverse_max;
        s += v * v;
      }
    }
    column_scale[i] = (max_component > 0.0 && s > 0.0)
                          ? 1.0 / (max_component * sqrt(s))
                          : 1.0;
  }
  if constexpr (CLUSTER_SIZE > 1) {
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    for (int i = tid; i < k; i += threads) {
      const int owner = i / columns_per_rank;
      if (owner != rank)
        column_scale[i] = ((const double *)cluster.map_shared_rank(column_scale, owner))[i];
    }
  }
  __syncthreads();

  // The active roots and deflated poles are ascending. Rank each item in the
  // other list; active roots precede deflated poles on ties.
  for (int i = tid; i < m; i += threads) {
    const double value = i < k ? d[i] + eta[i] : d[i];
    int dst;
    if (i < k) {
      int lo = k, hi = m;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (d[mid] < value)
          lo = mid + 1;
        else
          hi = mid;
      }
      dst = i + lo - k;
    } else {
      int lo = 0, hi = k;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (d[mid] + eta[mid] <= value)
          lo = mid + 1;
        else
          hi = mid;
      }
      dst = i - k + lo;
    }
    L[problem_base + dst] = value;
    output_order[dst] = i;
  }
  __syncthreads();

  const size_t vector_base = (size_t)problem * m * m;
  const int columns = column_end - column_begin;
  for (int idx = tid; idx < m * columns; idx += threads) {
    const int row = idx / columns;
    const int col = column_begin + idx % columns;
    const int i = output_order[col];
    const int j = inverse_order[row];
    double value;
    if (i < k) {
      if (j < k) {
        double delta = (d[j] - d[i]) - eta[i];
        if (fabs(delta) < 1e-300) delta = delta < 0.0 ? -1e-300 : 1e-300;
        double inv = fast_rcp(delta);
        double r = z_hat[j] * inv;
        r = fma(fma(-r, delta, z_hat[j]), inv, r);
        value = r * column_scale[i];
      } else
        value = 0.0;
    } else
      value = j == i ? 1.0 : 0.0;
    write_vector(V + vector_base + (size_t)permutation[row] * m + col, value);
  }
  __syncthreads();

  const int segment_count = shared_segment_count;
  if (segment_count < m) {
    for (int c = 0; c < segment_count; ++c) {
      const int t0 = segment_start[c];
      const int t1 = c + 1 < segment_count ? segment_start[c + 1] : m;
      if (t1 - t0 < 2) continue;
      for (int i = column_begin + tid; i < column_end; i += threads) {
        double w = 0.0;
        for (int t = t0; t < t1; ++t)
          w += reflectors[t] * read_vector(V[vector_base + (size_t)permutation[t] * m + i]);
        for (int t = t0; t < t1; ++t) {
          size_t offset = vector_base + (size_t)permutation[t] * m + i;
          write_vector(V + offset,
                       read_vector(V[offset]) - reflector_beta[t] * reflectors[t] * w);
        }
      }
      __syncthreads();
    }
  }
  if constexpr (CLUSTER_SIZE > 1) cg::this_cluster().sync();
}

template <typename T>
void launch_merge_build(const MergeWorkspace &workspace, const at::Tensor &V,
                        const at::Tensor &L, int problems, int m, int cluster_size) {
  constexpr int newton_steps = 18;
  constexpr int seed_steps = 4;
  constexpr double residual_tolerance = 1e-9;
  constexpr double step_tolerance = 1e-4;
  T *V_data = static_cast<T *>(V.data_ptr());
  double *L_data = L.data_ptr<double>();
  const size_t smem_bytes = (size_t)m * (7 * sizeof(double) + 2 * sizeof(float) + 4 * sizeof(int));
  auto launch = [&](auto kernel) {
    const int threads = cluster_size == 1 ? 256 : 512;
    launch_clustered(kernel, problems, cluster_size, threads, smem_bytes, workspace.d, workspace.z,
                     workspace.k, workspace.rho, workspace.inverse_order, workspace.permutation,
                     workspace.reflectors, workspace.reflector_beta, workspace.segment_start, workspace.segment_count,
                     V_data, L_data, m, newton_steps, seed_steps, residual_tolerance, step_tolerance);
  };
  switch (cluster_size) {
    case 1:
      return launch(merge_build_kernel<1, T>);
    case 2:
      return launch(merge_build_kernel<2, T>);
    case 3:
      return launch(merge_build_kernel<3, T>);
    case 4:
      return launch(merge_build_kernel<4, T>);
    case 6:
      return launch(merge_build_kernel<6, T>);
    default:
      return launch(merge_build_kernel<8, T>);
  }
}

} // namespace dc
namespace tridiag {
template <bool HALF> __device__ __forceinline__ float tail_load_state(const void *state, size_t index) {
  if constexpr (HALF)
    return __half2float(static_cast<const __half *>(state)[index]);
  else
    return static_cast<const float *>(state)[index];
}

template <int M, bool HALF_OUTPUT>
__device__ __forceinline__ void tail_store_reflector(
    float *v, void *V, size_t output_base, const float *column, int row, int i,
    float tau, float inverse) {
  if (row == i + 1) {
    v[row] = 1.f;
    if (tau != 0.f) store_scalar<HALF_OUTPUT>(V, output_base + (size_t)row * M + i, 1.f);
  } else if (row < M) {
    const float value = column[row] * inverse;
    v[row] = value;
    store_scalar<HALF_OUTPUT>(V, output_base + (size_t)row * M + i, value);
  }
}

template <int M, int STRIDE, bool HALF_STATE, bool PENDING>
__device__ __forceinline__ float tail_row_update_dot(
    void *state, const float *v_prev, const float *x_prev, const float *v,
    int row, int first_col, float gamma, float tau) {
  if constexpr (HALF_STATE) {
    __half *matrix_row = static_cast<__half *>(state) + (size_t)row * STRIDE;
    const int c0 = first_col & ~7;
    float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int column = c0; column < M; column += 8) {
      uint4 raw = *reinterpret_cast<uint4 *>(matrix_row + column);
      const __half2 *half = reinterpret_cast<const __half2 *>(&raw);
      float2 f0 = __half22float2(half[0]), f1 = __half22float2(half[1]);
      float2 f2 = __half22float2(half[2]), f3 = __half22float2(half[3]);
      const float4 v0 = *reinterpret_cast<const float4 *>(v + column);
      const float4 v1 = *reinterpret_cast<const float4 *>(v + column + 4);
      if constexpr (PENDING) {
        const float vrow = v_prev[row];
        const float wrow = x_prev[row] - gamma * vrow;
        const float4 px0 = *reinterpret_cast<const float4 *>(x_prev + column);
        const float4 px1 = *reinterpret_cast<const float4 *>(x_prev + column + 4);
        const float4 pv0 = *reinterpret_cast<const float4 *>(v_prev + column);
        const float4 pv1 = *reinterpret_cast<const float4 *>(v_prev + column + 4);
        const float w0 = px0.x - gamma * pv0.x;
        const float w1 = px0.y - gamma * pv0.y;
        const float w2 = px0.z - gamma * pv0.z;
        const float w3 = px0.w - gamma * pv0.w;
        const float w4 = px1.x - gamma * pv1.x;
        const float w5 = px1.y - gamma * pv1.y;
        const float w6 = px1.z - gamma * pv1.z;
        const float w7 = px1.w - gamma * pv1.w;
        f0.x -= vrow * w0 + wrow * pv0.x;
        f0.y -= vrow * w1 + wrow * pv0.y;
        f1.x -= vrow * w2 + wrow * pv0.z;
        f1.y -= vrow * w3 + wrow * pv0.w;
        f2.x -= vrow * w4 + wrow * pv1.x;
        f2.y -= vrow * w5 + wrow * pv1.y;
        f3.x -= vrow * w6 + wrow * pv1.z;
        f3.y -= vrow * w7 + wrow * pv1.w;
      }
      if (column >= first_col) {
        if constexpr (PENDING) {
          __half2 *output = reinterpret_cast<__half2 *>(&raw);
          output[0] = __floats2half2_rn(f0.x, f0.y);
          output[1] = __floats2half2_rn(f1.x, f1.y);
          output[2] = __floats2half2_rn(f2.x, f2.y);
          output[3] = __floats2half2_rn(f3.x, f3.y);
          *reinterpret_cast<uint4 *>(matrix_row + column) = raw;
        }
        acc0.x += f0.x * v0.x;
        acc0.y += f0.y * v0.y;
        acc0.z += f1.x * v0.z;
        acc0.w += f1.y * v0.w;
        acc1.x += f2.x * v1.x;
        acc1.y += f2.y * v1.y;
        acc1.z += f3.x * v1.z;
        acc1.w += f3.y * v1.w;
      } else {
        const float values[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
        const float vectors[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        #pragma unroll
        for (int k = 0; k < 8; ++k)
          if (column + k >= first_col) {
            if constexpr (PENDING) matrix_row[column + k] = __float2half_rn(values[k]);
            acc0.x += values[k] * vectors[k];
          }
      }
    }
    return (((acc0.x + acc0.y) + (acc0.z + acc0.w)) + ((acc1.x + acc1.y) + (acc1.z + acc1.w))) * tau;
  } else {
    float *matrix_row = static_cast<float *>(state) + row * STRIDE;
    const int c0 = first_col & ~3;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int column = c0; column < M; column += 4) {
      float4 a = *reinterpret_cast<float4 *>(matrix_row + column);
      const float4 current_v = *reinterpret_cast<const float4 *>(v + column);
      if constexpr (PENDING) {
        const float vrow = v_prev[row];
        const float wrow = x_prev[row] - gamma * vrow;
        const float4 px = *reinterpret_cast<const float4 *>(x_prev + column);
        const float4 pv = *reinterpret_cast<const float4 *>(v_prev + column);
        float4 w;
        w.x = px.x - gamma * pv.x;
        w.y = px.y - gamma * pv.y;
        w.z = px.z - gamma * pv.z;
        w.w = px.w - gamma * pv.w;
        a.x -= vrow * w.x + wrow * pv.x;
        a.y -= vrow * w.y + wrow * pv.y;
        a.z -= vrow * w.z + wrow * pv.z;
        a.w -= vrow * w.w + wrow * pv.w;
      }
      if (column >= first_col) {
        if constexpr (PENDING) *reinterpret_cast<float4 *>(matrix_row + column) = a;
        acc.x += a.x * current_v.x;
        acc.y += a.y * current_v.y;
        acc.z += a.z * current_v.z;
        acc.w += a.w * current_v.w;
      } else {
        if (column + 1 >= first_col) {
          if constexpr (PENDING) matrix_row[column + 1] = a.y;
          acc.y += a.y * current_v.y;
        }
        if (column + 2 >= first_col) {
          if constexpr (PENDING) matrix_row[column + 2] = a.z;
          acc.z += a.z * current_v.z;
        }
        if (column + 3 >= first_col) {
          if constexpr (PENDING) matrix_row[column + 3] = a.w;
          acc.w += a.w * current_v.w;
        }
      }
    }
    return ((acc.x + acc.y) + (acc.z + acc.w)) * tau;
  }
}

template <int M, int THREADS, bool HALF_STATE>
__global__ __launch_bounds__(THREADS, 1) void latrd_tail_kernel(
    const float *__restrict__ A, void *V, float *__restrict__ d,
    float *__restrict__ e, int n, int p0) {
  constexpr int STRIDE = HALF_STATE ? (((M + 15) & ~15) | 8) : (((M + 11) & ~7) | 4);
  static_assert(HALF_STATE ? ((STRIDE & 7) == 0 && (((STRIDE * 2) >> 4) & 1) == 1)
                           : ((STRIDE & 3) == 0 && ((STRIDE >> 2) & 1) == 1));
  constexpr int PAD = HALF_STATE ? 8 : 4;
  constexpr int WARPS = THREADS / 32;
  const int batch = blockIdx.x, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const float *A_tail = A + (size_t)batch * n * n + (size_t)p0 * n + p0;
  const size_t output_base = (size_t)batch * M * M;
  d += (size_t)batch * n + p0;
  e += (size_t)batch * (n - 1) + p0;

  extern __shared__ char storage[];
  void *matrix_state = storage;
  float *v0 = reinterpret_cast<float *>(
      storage + (size_t)M * STRIDE * (HALF_STATE ? sizeof(__half) : sizeof(float)));
  float *x0 = v0 + M + PAD;
  float *v1 = x0 + M + PAD;
  float *x1 = v1 + M + PAD;
  float *partials = x1 + M + PAD;
  float *column = partials + WARPS;
  __shared__ float shared_tau, shared_inverse;

  for (int index = tid; index < M * M; index += THREADS) {
    int row = index / M, col = index - row * M;
    store_scalar<HALF_STATE>(matrix_state, row * STRIDE + col,
                             A_tail[(size_t)row * n + col]);
    store_scalar<HALF_STATE>(V, output_base + index, 0.f);
  }
  for (int index = tid; index < PAD; index += THREADS) {
    v0[M + index] = 0.f;
    x0[M + index] = 0.f;
    v1[M + index] = 0.f;
    x1[M + index] = 0.f;
  }
  __syncthreads();

  float gamma = 0.f;
  bool pending = false;
  for (int i = 0; i < M - 1; ++i) {
    float *v_prev = (i & 1) ? v0 : v1;
    float *x_prev = (i & 1) ? x0 : x1;
    float *v = (i & 1) ? v1 : v0;
    float *x = (i & 1) ? x1 : x0;
    const int row = i + 1 + tid;

    if (warp == 0) {
      float part = 0.f;
      if (pending) {
        const float wi = x_prev[i] - gamma * v_prev[i];
        const float vi = v_prev[i];
        for (int r = i + 2 + lane; r < M; r += 32) {
          float value = tail_load_state<HALF_STATE>(matrix_state, r * STRIDE + i) -
                        v_prev[r] * wi - (x_prev[r] - gamma * v_prev[r]) * vi;
          column[r] = value;
          part += value * value;
        }
      } else {
        for (int r = i + 2 + lane; r < M; r += 32) {
          float value = tail_load_state<HALF_STATE>(matrix_state, r * STRIDE + i);
          column[r] = value;
          part += value * value;
        }
      }
      part = warp_sum(part);
      if (lane == 0) {
        const float wi = pending ? x_prev[i] - gamma * v_prev[i] : 0.f;
        float alpha = tail_load_state<HALF_STATE>(matrix_state, (i + 1) * STRIDE + i);
        float diagonal = tail_load_state<HALF_STATE>(matrix_state, i * STRIDE + i);
        if (pending) {
          alpha -= v_prev[i + 1] * wi + (x_prev[i + 1] - gamma * v_prev[i + 1]) * v_prev[i];
          diagonal -= 2.f * v_prev[i] * wi;
        }
        float norm = sqrtf(alpha * alpha + part);
        bool active = norm > 0.f;
        float beta = (alpha >= 0.f) ? -norm : norm;
        shared_tau = active ? (beta - alpha) / beta : 0.f;
        shared_inverse = active ? 1.f / (alpha - beta) : 0.f;
        d[i] = diagonal;
        e[i] = active ? beta : alpha;
      }
    }
    __syncthreads();
    const float tau = shared_tau;
    const float inverse = shared_inverse;
    tail_store_reflector<M, HALF_STATE>(
        v, V, output_base, column, row, i, tau, inverse);
    __syncthreads();

    float x_value = 0.f;
    if (row < M) {
      if (pending)
        x_value = tail_row_update_dot<M, STRIDE, HALF_STATE, true>(
            matrix_state, v_prev, x_prev, v, row, i + 1, gamma, tau);
      else
        x_value = tail_row_update_dot<M, STRIDE, HALF_STATE, false>(
            matrix_state, v_prev, x_prev, v, row, i + 1, gamma, tau);
    }
    float partial = warp_sum(row < M ? x_value * v[row] : 0.f);
    if (lane == 0) partials[warp] = partial;
    if (row < M) x[row] = x_value;
    __syncthreads();
    float dot = 0.f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) dot += partials[w];
    gamma = 0.5f * tau * dot;
    pending = true;
  }
  if (tid == 0) {
    float *v_prev = ((M - 1) & 1) ? v0 : v1;
    float *x_prev = ((M - 1) & 1) ? x0 : x1;
    const int row = M - 1;
    d[row] = tail_load_state<HALF_STATE>(
                 matrix_state, (size_t)row * STRIDE + row) -
             2.f * v_prev[row] * (x_prev[row] - gamma * v_prev[row]);
  }
}

void latrd_tail(const at::Tensor &A, at::Tensor &V, at::Tensor &d, at::Tensor &e) {
  const int batch = static_cast<int>(A.size(0));
  const int n = static_cast<int>(A.size(1));
  const int m = static_cast<int>(V.size(1));
  const int p0 = n - m;
  const bool half_v = V.dtype() == at::kHalf;
  auto launch = [&](auto kernel, int threads, bool half_state) {
    const int stride = half_state ? (((m + 15) & ~15) | 8) : (((m + 11) & ~7) | 4);
    size_t smem_bytes = (size_t)m * stride * (half_state ? sizeof(__half) : sizeof(float));
    smem_bytes += (4 * (m + (half_state ? 8 : 4)) + threads / 32 + m) * sizeof(float);
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    kernel<<<batch, threads, smem_bytes, current_stream()>>>(
        A.data_ptr<float>(), V.data_ptr(), d.data_ptr<float>(), e.data_ptr<float>(), n, p0);
  };
  if (m == 128 && half_v)
    launch(latrd_tail_kernel<128, 256, true>, 256, true);
  else if (m == 160 && half_v)
    launch(latrd_tail_kernel<160, 192, true>, 192, true);
  else if (m == 288 && half_v)
    launch(latrd_tail_kernel<288, 288, true>, 288, true);
  else if (m == 176 && !half_v)
    launch(latrd_tail_kernel<176, 256, false>, 256, false);
  else
    launch(latrd_tail_kernel<192, 256, false>, 256, false);
}

template <int K> __global__ void build_t_kernel(const float *__restrict__ G_in,
                                                float *__restrict__ T_out) {
  const int batch = blockIdx.x, lane = threadIdx.x;
  G_in += (size_t)batch * K * K;
  T_out += (size_t)batch * K * K;
  __shared__ float G[K * K];
  __shared__ float T[K * K];
  for (int index = lane; index < K * K; index += 32) G[index] = G_in[index];
  __syncwarp();
  float tau = (lane < K && G[lane * K + lane] > 0.f) ? 2.f / G[lane * K + lane] : 0.f;
  for (int j = 0; j < K; ++j) {
    float tau_j = __shfl_sync(FULL_MASK, tau, j);
    int row = lane;
    if (row < j) {
      float z = 0.f;
      for (int k = row; k < j; ++k) z += T[row * K + k] * G[k * K + j];
      T[row * K + j] = -tau_j * z;
    }
    if (row == j) T[j * K + j] = tau_j;
    __syncwarp();
  }
  for (int index = lane; index < K * K; index += 32) {
    int row = index / K, column = index - row * K;
    T_out[index] = row <= column ? T[index] : 0.f;
  }
}
void build_t(const at::Tensor &G, at::Tensor &T) {
  const int batch = static_cast<int>(G.size(0));
  const int k = static_cast<int>(G.size(1));
  if (k == 16)
    build_t_kernel<16><<<batch, 32, 0, current_stream()>>>(G.data_ptr<float>(), T.data_ptr<float>());
  else
    build_t_kernel<32><<<batch, 32, 0, current_stream()>>>(G.data_ptr<float>(), T.data_ptr<float>());
}
} // namespace tridiag

__device__ __forceinline__ unsigned smem_u32(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(void *p) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(p)));
}
__device__ __forceinline__ void mbar_init(void *p, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(p)), "r"(count));
}
__device__ __forceinline__ void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;"); }
__device__ __forceinline__ void mbar_expect_tx(void *p, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;" ::"r"(smem_u32(p)),
               "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void mbar_wait(void *p, int phase) {
  asm volatile("{\n\t.reg .pred P;\n\tLwt_cltma:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P, [%0], %1, 0x989680;\n\t"
               "@!P bra Lwt_cltma;\n\t}" ::"r"(smem_u32(p)),
               "r"(phase));
}
__device__ __forceinline__ unsigned map_shared_rank(unsigned saddr, int rank) {
  unsigned r;
  asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(saddr), "r"(rank));
  return r;
}
__device__ __forceinline__ void st_async_f32(unsigned dst, float value, unsigned mbar) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(dst), "f"(value),
               "r"(mbar)
               : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(unsigned mbar) {
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(mbar) : "memory");
}
__device__ __forceinline__ void tma_2d(void *dst, const CUtensorMap *map, int col, int row, void *mbar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3}], [%4];" ::"r"(smem_u32(dst)),
               "l"(map), "r"(col), "r"(row), "r"(smem_u32(mbar))
               : "memory");
}
__device__ __forceinline__ void tma_2d_evict_first(void *dst, const CUtensorMap *map, int col, int row, void *mbar) {
  float fraction = 0.55f;
  asm volatile("{\n\t.reg .b64 policy;\n\t"
               "createpolicy.fractional.L2::evict_first.b64 policy, %5;\n\t"
               "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%2, %3}], [%4], policy;\n\t}" ::"r"(smem_u32(dst)),
               "l"(map), "r"(col), "r"(row), "r"(smem_u32(mbar)), "f"(fraction)
               : "memory");
}
__device__ __forceinline__ float fma_f16(unsigned short a, unsigned short b, float c) {
  float r;
  asm("{.reg .b16 ha, hb;\n\t"
      "mov.b16 ha, %1;\n\t"
      "mov.b16 hb, %2;\n\t"
      "fma.rn.f32.f16 %0, ha, hb, %3;}\n"
      : "=f"(r)
      : "h"(a), "h"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float fma_f16x2(__half2 a, __half2 b, float c) {
  unsigned int au = *reinterpret_cast<unsigned int *>(&a);
  unsigned int bu = *reinterpret_cast<unsigned int *>(&b);
  c = fma_f16((unsigned short)au, (unsigned short)bu, c);
  return fma_f16((unsigned short)(au >> 16), (unsigned short)(bu >> 16), c);
}
template <bool BATCHED_LOADS, int ROWS_PER_WARP, int HALF_WORDS, int COLS, int WARPS>
__device__ __forceinline__ void symv_f16_tile_dot(
    float *acc, const __half *tile, const __half2 *vh, int warp, int lane) {
  if constexpr (!BATCHED_LOADS) {
    #pragma unroll
    for (int q = 0; q < ROWS_PER_WARP; ++q) {
      const __half2 *row =
          reinterpret_cast<const __half2 *>(tile + (size_t)(warp + q * WARPS) * COLS) + lane;
      float dot = 0.f;
      #pragma unroll
      for (int t = 0; t < HALF_WORDS; ++t) dot = fma_f16x2(row[32 * t], vh[t], dot);
      acc[q] += dot;
    }
  } else {
    float dot[ROWS_PER_WARP];
    #pragma unroll
    for (int q = 0; q < ROWS_PER_WARP; ++q) dot[q] = 0.f;
    #pragma unroll
    for (int t = 0; t < HALF_WORDS; ++t) {
      __half2 word[ROWS_PER_WARP];
      #pragma unroll
      for (int q = 0; q < ROWS_PER_WARP; ++q)
        word[q] = (reinterpret_cast<const __half2 *>(
                       tile + (size_t)(warp + q * WARPS) * COLS) + lane)[32 * t];
      #pragma unroll
      for (int q = 0; q < ROWS_PER_WARP; ++q) dot[q] = fma_f16x2(word[q], vh[t], dot[q]);
    }
    #pragma unroll
    for (int q = 0; q < ROWS_PER_WARP; ++q) acc[q] += dot[q];
  }
}
namespace latrd {
struct __align__(4) PanelPair {
  __half v, w;
};

struct __align__(8) ProjectionPair {
  float v, w;
};

__device__ __forceinline__ unsigned panel_pair_bits(const PanelPair *panel, size_t index) {
  return reinterpret_cast<const unsigned *>(panel)[index];
}

template <int N, int K, int THREADS, int CLUSTER_SIZE, int STAGES,
          int ROWS, int COLS, int MIN_BLOCKS, bool HALF_STATE, bool PREISSUE,
          bool BATCHED_LOADS, bool EVICT_FIRST = false>
__global__ __launch_bounds__(THREADS, MIN_BLOCKS) void tma_panel_kernel(
    const float *__restrict__ A, const __half *__restrict__ Ah,
    void *V, void *W, float *__restrict__ d, float *__restrict__ e, int p0,
    const __grid_constant__ CUtensorMap map) {
  cudaGridDependencySynchronize();
  static_assert(CLUSTER_SIZE == 1 || CLUSTER_SIZE == 2 || CLUSTER_SIZE == 3 || CLUSTER_SIZE == 8);
  constexpr int WARPS = THREADS / 32;
  constexpr int ROWS_PER_WARP = ROWS / WARPS;
  constexpr int K_STRIDE = K + 1;
  constexpr bool HALF_OUTPUT = N >= 512;
  constexpr bool CLUSTERED = CLUSTER_SIZE > 1, PACKED_STATE = HALF_STATE && CLUSTERED;
  constexpr int BARRIER_COUNT = STAGES + (CLUSTERED ? 2 : 0);
  static_assert(ROWS % WARPS == 0);
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int batch = blockIdx.x / CLUSTER_SIZE;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int m = N - p0;
  const int rows_per_rank = (m + CLUSTER_SIZE - 1) / CLUSTER_SIZE;
  const int row_begin = rank * rows_per_rank;
  const int row_end = min((rank + 1) * rows_per_rank, m);
  const float *A0 = A + (size_t)batch * N * N + (size_t)p0 * N + p0;
  const size_t output_base = (size_t)batch * m * K;
  d += (size_t)batch * N + p0;
  e += (size_t)batch * (N - 1) + p0;
  extern __shared__ char shared_bytes[];
  __half *tile_buffer = reinterpret_cast<__half *>(shared_bytes);
  unsigned long long *barriers = reinterpret_cast<unsigned long long *>(
      tile_buffer + (size_t)STAGES * ROWS * COLS);
  float *rank_partials = reinterpret_cast<float *>(barriers + BARRIER_COUNT);
  PanelPair *panel_state = reinterpret_cast<PanelPair *>(
      rank_partials + (PACKED_STATE ? 2 * cdiv(CLUSTER_SIZE, 2) : m + 4));
  float *current_column = reinterpret_cast<float *>(panel_state + (size_t)m * K_STRIDE);
  float *current_reflector = PACKED_STATE ? current_column : current_column + m;
  float *matrix_vector = current_reflector + m;
  float *warp_sums = matrix_vector + m;
  ProjectionPair *projections = reinterpret_cast<ProjectionPair *>(warp_sums + WARPS);
  __half *half_reflector = reinterpret_cast<__half *>(projections + K);
  if (rank == 0) {
    const int rows = min(m, K);
    for (int idx = tid; idx < rows * K; idx += THREADS) {
      int r = idx / K, c = idx - r * K;
      if (r <= c) store_scalar<HALF_OUTPUT>(V, output_base + idx, 0.f);
    }
  }
  if constexpr (HALF_STATE)
    for (int idx = m + tid; idx < m + COLS; idx += THREADS)
      half_reflector[idx] = __float2half(0.f);
  for (int idx = tid; idx < STAGES; idx += THREADS) mbar_init(&barriers[idx]);
  if constexpr (CLUSTERED) {
    if (tid == 0) {
      mbar_init(&barriers[STAGES]);
      mbar_init(&barriers[STAGES + 1], CLUSTER_SIZE - 1);
    }
  }
  mbar_init_fence();
  __syncthreads();
  const unsigned seam_data = CLUSTERED ? smem_u32(&barriers[STAGES]) : 0u;
  const unsigned seam_done = CLUSTERED ? smem_u32(&barriers[STAGES + 1]) : 0u;
  const unsigned seam_scalar = CLUSTERED ? smem_u32(&rank_partials[rank]) : 0u;
  int data_phase = 0, done_phase = 0;
  if constexpr (CLUSTERED) {
    cluster.sync();
    if (tid == 0) {
      int begin = max(row_begin, 1);
      int local_rows = max(row_end - begin, 0);
      int remote_rows = max((m - 1) - local_rows, 0);
      mbar_expect_tx(&barriers[STAGES], 4 * remote_rows + 4 * CLUSTER_SIZE);
      #pragma unroll
      for (int peer_rank = 0; peer_rank < CLUSTER_SIZE; ++peer_rank)
        if (peer_rank != rank) mbar_arrive_remote(map_shared_rank(seam_done, peer_rank));
    }
  }
  int tile_sequence = 0;
  int preissued = 0;
  for (int i = 0; i < K; ++i) {
    float norm_part = 0.f;
    if constexpr (HALF_STATE) {
      if (CLUSTER_SIZE == 2 && m <= THREADS) {
        for (int r = tid; r < m; r += THREADS) {
          float correction = 0.f;
          #pragma unroll 4
          for (int k = 0; k < i; ++k) {
            unsigned current = panel_pair_bits(panel_state, i * K_STRIDE + k);
            unsigned row = panel_pair_bits(panel_state, r * K_STRIDE + k);
            correction = fma_f16((unsigned short)row, (unsigned short)(current >> 16), correction);
            correction = fma_f16((unsigned short)(row >> 16), (unsigned short)current, correction);
          }
          float value = A0[(size_t)i * N + r] - correction;
          current_column[r] = value;
          if (r >= i + 2) norm_part += value * value;
        }
      } else {
        constexpr int ITEMS = PACKED_STATE && K == 16 ? 4 : 2;
        for (int r0 = tid; r0 < m; r0 += ITEMS * THREADS) {
          int rows[ITEMS];
          float values[ITEMS], corrections[ITEMS] = {0.f, 0.f};
          #pragma unroll
          for (int u = 0; u < ITEMS; ++u) {
            int r = r0 + u * THREADS;
            rows[u] = r < m ? r : m - 1;
            values[u] = A0[(size_t)i * N + rows[u]];
          }
          #pragma unroll 4
          for (int k = 0; k < i; ++k) {
            unsigned current = panel_pair_bits(panel_state, i * K_STRIDE + k);
            #pragma unroll
            for (int u = 0; u < ITEMS; ++u) {
              unsigned row = panel_pair_bits(panel_state, rows[u] * K_STRIDE + k);
              corrections[u] = fma_f16((unsigned short)row, (unsigned short)(current >> 16), corrections[u]);
              corrections[u] = fma_f16((unsigned short)(row >> 16), (unsigned short)current, corrections[u]);
            }
          }
          #pragma unroll
          for (int u = 0; u < ITEMS; ++u) {
            int r = r0 + u * THREADS;
            if (r < m) {
              float corrected = values[u] - corrections[u];
              current_column[r] = corrected;
              if (r >= i + 2) norm_part += corrected * corrected;
            }
          }
        }
      }
      norm_part = warp_sum(norm_part);
      if (lane == 0) warp_sums[warp] = norm_part;
    } else {
      for (int r = tid; r < m; r += THREADS) {
        float value = A0[(size_t)i * N + r];
        #pragma unroll 4
        for (int k = 0; k < i; ++k) {
          PanelPair row = panel_state[r * K_STRIDE + k], current = panel_state[i * K_STRIDE + k];
          value -= __half2float(row.v) * __half2float(current.w) + __half2float(row.w) * __half2float(current.v);
        }
        current_column[r] = value;
      }
    }
    __syncthreads();
    if (tid == 0 && rank == 0) d[i] = current_column[i];
    const int tail_length = m - i - 1;
    if (tail_length <= 0) {
      __syncthreads();
      continue;
    }
    const float alpha = current_column[i + 1];
    if (tail_length == 1) {
      if (tid == 0 && rank == 0) {
        e[i] = alpha;
        store_scalar<HALF_OUTPUT>(V, output_base + (i + 1) * K + i, 0.f);
        store_scalar<HALF_OUTPUT>(W, output_base + (i + 1) * K + i, 0.f);
      }
      __syncthreads();
      continue;
    }
    const int row_start = max(row_begin, i + 1);
    const int column_start = (i + 1) & ~7;
    const int column_tiles = (m - column_start + COLS - 1) / COLS;
    const int owned_rows = row_end - row_start;
    const int row_tiles = (owned_rows + ROWS - 1) / ROWS;
    const int tile_count = (owned_rows > 0) ? row_tiles * column_tiles : 0;
    const int tma_row = batch * N + p0 + row_start;
    const int tma_col = p0 + column_start;
    auto issue = [&](int j, int buffer_index) {
      if (tid == 0) {
        int row_tile = j / column_tiles, column_tile = j - row_tile * column_tiles;
        mbar_expect_tx(&barriers[buffer_index], ROWS * COLS * 2);
        if constexpr (CLUSTER_SIZE == 2 || EVICT_FIRST)
          tma_2d_evict_first(
              tile_buffer + (size_t)buffer_index * ROWS * COLS,
              &map, tma_col + column_tile * COLS,
              tma_row + row_tile * ROWS, &barriers[buffer_index]);
        else
          tma_2d(tile_buffer + (size_t)buffer_index * ROWS * COLS,
                 &map, tma_col + column_tile * COLS,
                 tma_row + row_tile * ROWS, &barriers[buffer_index]);
      }
    };
    #pragma unroll
    for (int stage = 0; stage < STAGES; ++stage)
      if (stage >= preissued && stage < tile_count)
        issue(stage, (tile_sequence + stage) % STAGES);
    preissued = 0;
    if constexpr (!HALF_STATE) {
      float part = 0.f;
      for (int r = i + 2 + tid; r < m; r += THREADS) {
        float value = current_column[r];
        part += value * value;
      }
      part = warp_sum(part);
      if (lane == 0) warp_sums[warp] = part;
      __syncthreads();
    }
    float tail = 0.f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) tail += warp_sums[w];
    float norm = sqrtf(alpha * alpha + tail);
    bool has_tail = norm > 0.f;
    float beta = alpha >= 0.f ? -norm : norm;
    float tau = has_tail ? (beta - alpha) / beta : 0.f;
    float inverse = has_tail ? 1.f / (alpha - beta) : 0.f;
    if (tid == 0 && rank == 0) e[i] = has_tail ? beta : alpha;
    if (tid == 0) {
      float head = has_tail ? 1.f : 0.f;
      current_reflector[i + 1] = head;
      if constexpr (HALF_STATE) {
        half_reflector[i] = __float2half(0.f);
        half_reflector[i + 1] = __float2half(head);
      }
      panel_state[(i + 1) * K_STRIDE + i].v = __float2half(head);
    }
    for (int r = i + 2 + tid; r < m; r += THREADS) {
      float value = current_column[r] * inverse;
      current_reflector[r] = value;
      if constexpr (HALF_STATE) half_reflector[r] = __float2half(value);
      panel_state[r * K_STRIDE + i].v = __float2half(value);
      if (r >= row_begin && r < row_end)
        store_scalar<HALF_OUTPUT>(V, output_base + (size_t)r * K + i, value);
    }
    if (tid == 0 && i + 1 >= row_begin && i + 1 < row_end)
      store_scalar<HALF_OUTPUT>(V,
                                output_base + (size_t)(i + 1) * K + i,
                                has_tail ? 1.f : 0.f);
    __syncthreads();
    if (tile_count > 0) {
      float acc[ROWS_PER_WARP];
      #pragma unroll
      for (int q = 0; q < ROWS_PER_WARP; ++q) acc[q] = 0.f;
      for (int j = 0; j < tile_count; ++j) {
        int sequence = tile_sequence + j, buffer_index = sequence % STAGES;
        mbar_wait(&barriers[buffer_index], (sequence / STAGES) & 1);
        int row_tile = j / column_tiles, column_tile = j - row_tile * column_tiles;
        int column_base = column_start + column_tile * COLS;
        const __half *tile = tile_buffer + (size_t)buffer_index * ROWS * COLS;
        if constexpr (HALF_STATE) {
          const __half2 *vrow = reinterpret_cast<const __half2 *>(half_reflector + column_base);
          __half2 vh[COLS / 64];
          #pragma unroll
          for (int t = 0; t < COLS / 64; ++t) vh[t] = vrow[lane + 32 * t];
          symv_f16_tile_dot<BATCHED_LOADS, ROWS_PER_WARP, COLS / 64, COLS, WARPS>(
              acc, tile, vh, warp, lane);
        } else {
          float vchunk[COLS / 32];
          #pragma unroll
          for (int t = 0; t < COLS / 32; ++t) {
            int c = column_base + lane + 32 * t;
            vchunk[t] = (c >= i + 1 && c < m) ? current_reflector[c] : 0.f;
          }
          #pragma unroll
          for (int q = 0; q < ROWS_PER_WARP; ++q) {
            const __half *row = tile + (size_t)(warp + q * WARPS) * COLS;
            float dot = 0.f;
            #pragma unroll
            for (int t = 0; t < COLS / 32; ++t)
              dot += __half2float(row[lane + 32 * t]) * vchunk[t];
            acc[q] += dot;
          }
        }
        if (column_tile == column_tiles - 1) {
          #pragma unroll
          for (int q = 0; q < ROWS_PER_WARP; ++q) {
            int row = row_start + row_tile * ROWS + warp + q * WARPS;
            float sum = warp_sum(acc[q]);
            if (lane == 0 && row < row_end) matrix_vector[row] = sum;
            acc[q] = 0.f;
          }
        }
        __syncthreads();
        int next = j + STAGES;
        if (next < tile_count) issue(next, buffer_index);
      }
      tile_sequence += tile_count;
    } else {
      __syncthreads();
    }
    if constexpr (PREISSUE) {
      const int next_tail = m - i - 2;
      if (i + 1 < K && next_tail >= 2) {
        const int next_row_start = max(row_begin, i + 2);
        const int next_column_start = (i + 2) & ~7;
        const int next_column_tiles = (m - next_column_start + COLS - 1) / COLS;
        const int next_rows = row_end - next_row_start;
        const int next_row_tiles = (next_rows + ROWS - 1) / ROWS;
        const int next_tiles = next_rows > 0 ? next_row_tiles * next_column_tiles : 0;
        const int preissue_count = min(next_tiles, STAGES);
        if (lane == 0 && warp < preissue_count) {
          const int row_tile = warp / next_column_tiles;
          const int column_tile = warp - row_tile * next_column_tiles;
          const int buffer_index = (tile_sequence + warp) % STAGES;
          mbar_expect_tx(&barriers[buffer_index], ROWS * COLS * 2);
          if constexpr (EVICT_FIRST)
            tma_2d_evict_first(
                tile_buffer + (size_t)buffer_index * ROWS * COLS,
                &map, p0 + next_column_start + column_tile * COLS,
                batch * N + p0 + next_row_start + row_tile * ROWS,
                &barriers[buffer_index]);
          else
            tma_2d(tile_buffer + (size_t)buffer_index * ROWS * COLS,
                   &map, p0 + next_column_start + column_tile * COLS,
                   batch * N + p0 + next_row_start + row_tile * ROWS,
                   &barriers[buffer_index]);
        }
        preissued = preissue_count;
      }
    }
    if constexpr (HALF_STATE) {
      if constexpr ((K == 32 && CLUSTER_SIZE <= 2) ||
                    (PACKED_STATE && K == 16 && WARPS == 8)) {
        for (int k0 = warp; k0 < i; k0 += 2 * WARPS) {
          int k1 = k0 + WARPS;
          float v_dot0 = 0.f, w_dot0 = 0.f;
          if (k1 < i) {
            float v_dot1 = 0.f, w_dot1 = 0.f;
            for (int r = i + 1 + lane; r < m; r += 32) {
              unsigned short vh = *reinterpret_cast<unsigned short *>(&half_reflector[r]);
              unsigned pair0 = panel_pair_bits(panel_state, r * K_STRIDE + k0);
              unsigned pair1 = panel_pair_bits(panel_state, r * K_STRIDE + k1);
              v_dot0 = fma_f16((unsigned short)pair0, vh, v_dot0);
              w_dot0 = fma_f16((unsigned short)(pair0 >> 16), vh, w_dot0);
              v_dot1 = fma_f16((unsigned short)pair1, vh, v_dot1);
              w_dot1 = fma_f16((unsigned short)(pair1 >> 16), vh, w_dot1);
            }
            v_dot1 = warp_sum(v_dot1);
            w_dot1 = warp_sum(w_dot1);
            if (lane == 0) projections[k1] = {v_dot1, w_dot1};
          } else {
            for (int r = i + 1 + lane; r < m; r += 32) {
              unsigned short vh = *reinterpret_cast<unsigned short *>(&half_reflector[r]);
              unsigned pair = panel_pair_bits(panel_state, r * K_STRIDE + k0);
              v_dot0 = fma_f16((unsigned short)pair, vh, v_dot0);
              w_dot0 = fma_f16((unsigned short)(pair >> 16), vh, w_dot0);
            }
          }
          v_dot0 = warp_sum(v_dot0);
          w_dot0 = warp_sum(w_dot0);
          if (lane == 0) projections[k0] = {v_dot0, w_dot0};
        }
      } else {
        for (int k = warp; k < i; k += WARPS) {
          float v_dot = 0.f, w_dot = 0.f;
          for (int r = i + 1 + lane; r < m; r += 32) {
            unsigned short vh = *reinterpret_cast<unsigned short *>(&half_reflector[r]);
            unsigned pair = panel_pair_bits(panel_state, r * K_STRIDE + k);
            v_dot = fma_f16((unsigned short)pair, vh, v_dot);
            w_dot = fma_f16((unsigned short)(pair >> 16), vh, w_dot);
          }
          v_dot = warp_sum(v_dot);
          w_dot = warp_sum(w_dot);
          if (lane == 0) projections[k] = {v_dot, w_dot};
        }
      }
    } else {
      for (int k = warp; k < i; k += WARPS) {
        float v_dot = 0.f, w_dot = 0.f;
        for (int r = i + 1 + lane; r < m; r += 32) {
          float vr = current_reflector[r];
          PanelPair pair = panel_state[r * K_STRIDE + k];
          v_dot += __half2float(pair.v) * vr;
          w_dot += __half2float(pair.w) * vr;
        }
        v_dot = warp_sum(v_dot);
        w_dot = warp_sum(w_dot);
        if (lane == 0) projections[k] = {v_dot, w_dot};
      }
    }
    __syncthreads();
    float reflector_dot = 0.f;
    if constexpr (HALF_STATE && CLUSTERED) {
      int row = row_start + tid;
      float corrected = 0.f;
      if (row < row_end) {
        float value = matrix_vector[row];
        #pragma unroll 4
        for (int k = 0; k < i; ++k) {
          PanelPair pair = panel_state[row * K_STRIDE + k];
          ProjectionPair projection = projections[k];
          value -= __half2float(pair.w) * projection.v + __half2float(pair.v) * projection.w;
        }
        corrected = value * tau;
      }
      mbar_wait(&barriers[STAGES + 1], done_phase);
      done_phase ^= 1;
      if (row < row_end) {
        matrix_vector[row] = corrected;
        unsigned addr = smem_u32(&matrix_vector[row]);
        #pragma unroll
        for (int peer_rank = 0; peer_rank < CLUSTER_SIZE; ++peer_rank)
          if (peer_rank != rank)
            st_async_f32(map_shared_rank(addr, peer_rank), corrected,
                         map_shared_rank(seam_data, peer_rank));
        reflector_dot = corrected * current_reflector[row];
      }
    } else {
      if constexpr (CLUSTERED) {
        mbar_wait(&barriers[STAGES + 1], done_phase);
        done_phase ^= 1;
      }
      for (int r = row_start + tid; r < row_end; r += THREADS) {
        float value = matrix_vector[r];
        #pragma unroll 4
        for (int k = 0; k < i; ++k) {
          PanelPair pair = panel_state[r * K_STRIDE + k];
          ProjectionPair projection = projections[k];
          value -= __half2float(pair.w) * projection.v + __half2float(pair.v) * projection.w;
        }
        value *= tau;
        matrix_vector[r] = value;
        if constexpr (CLUSTERED) {
          unsigned addr = smem_u32(&matrix_vector[r]);
          #pragma unroll
          for (int peer_rank = 0; peer_rank < CLUSTER_SIZE; ++peer_rank)
            if (peer_rank != rank)
              st_async_f32(map_shared_rank(addr, peer_rank), value,
                           map_shared_rank(seam_data, peer_rank));
        }
        if constexpr (HALF_STATE) reflector_dot += value * current_reflector[r];
      }
      if constexpr (!HALF_STATE) {
        __syncthreads();
        for (int r = row_start + tid; r < row_end; r += THREADS)
          reflector_dot += matrix_vector[r] * current_reflector[r];
      }
    }
    reflector_dot = warp_sum(reflector_dot);
    if (lane == 0) warp_sums[warp] = reflector_dot;
    __syncthreads();
    if constexpr (CLUSTERED) {
      if (tid == 0) {
        float partial = 0.f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) partial += warp_sums[w];
        #pragma unroll
        for (int peer_rank = 0; peer_rank < CLUSTER_SIZE; ++peer_rank)
          st_async_f32(map_shared_rank(seam_scalar, peer_rank), partial,
                       map_shared_rank(seam_data, peer_rank));
      }
      mbar_wait(&barriers[STAGES], data_phase);
      data_phase ^= 1;
      float dot = 0.f;
      #pragma unroll
      for (int peer_rank = 0; peer_rank < CLUSTER_SIZE; ++peer_rank)
        dot += rank_partials[peer_rank];
      float coefficient = .5f * tau * dot;
      for (int r = i + 1 + tid; r < m; r += THREADS) {
        float value = matrix_vector[r] - coefficient * current_reflector[r];
        panel_state[r * K_STRIDE + i].w = __float2half(value);
        if (r >= row_begin && r < row_end)
          store_scalar<HALF_OUTPUT>(W, output_base + (size_t)r * K + i, value);
      }
      __syncthreads();
      if (tid == 0) {
        int next = i + 1;
        int begin = max(row_begin, next + 1);
        int local_rows = max(row_end - begin, 0);
        int remote_rows = max((m - next - 1) - local_rows, 0);
        mbar_expect_tx(&barriers[STAGES], 4 * remote_rows + 4 * CLUSTER_SIZE);
        #pragma unroll
        for (int peer_rank = 0; peer_rank < CLUSTER_SIZE; ++peer_rank)
          if (peer_rank != rank)
            mbar_arrive_remote(map_shared_rank(seam_done, peer_rank));
      }
    } else {
      float dot = 0.f;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) dot += warp_sums[w];
      float coefficient = .5f * tau * dot;
      for (int r = row_start + tid; r < row_end; r += THREADS) {
        float value = matrix_vector[r] - coefficient * current_reflector[r];
        store_scalar<HALF_OUTPUT>(W, output_base + (size_t)r * K + i, value);
        panel_state[r * K_STRIDE + i].w = __float2half(value);
      }
      __syncthreads();
    }
  }
  if constexpr (CLUSTERED) cluster.sync();
  if (tid == 0) cudaTriggerProgrammaticLaunchCompletion();
}
struct PanelArgs {
  const float *A;
  const __half *Ah;
  void *V, *W;
  float *d, *e;
  int batch, n, p0;
};

template <int N, int K, int THREADS, int CLUSTER_SIZE, int STAGES,
          int ROWS, int COLS, int MIN_BLOCKS, bool HALF_STATE, bool PREISSUE,
          bool BATCHED_LOADS, bool EVICT_FIRST = false>
void launch_schedule(const PanelArgs &args, PFN_cuTensorMapEncodeTiled_v12000 encode_tiled) {
  const int m = args.n - args.p0;
  constexpr bool PACKED_STATE = HALF_STATE && CLUSTER_SIZE > 1;
  CUtensorMap map;
  uint64_t dims[2] = {(uint64_t)args.n, (uint64_t)args.batch * (uint64_t)args.n};
  uint64_t strides[1] = {(uint64_t)args.n * sizeof(__half)};
  uint32_t box[2] = {(uint32_t)COLS, (uint32_t)ROWS};
  uint32_t element_strides[2] = {1, 1};
  encode_tiled(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2, const_cast<__half *>(args.Ah),
               dims, strides, box, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  const size_t smem_bytes =
      (size_t)(PACKED_STATE ? 2 * cdiv(CLUSTER_SIZE, 2) : m + 4) * sizeof(float) +
      (size_t)2 * m * (K + 1) * sizeof(__half) +
      ((size_t)(PACKED_STATE ? 2 : 3) * m + THREADS / 32 + 2 * K) * sizeof(float) +
      (size_t)STAGES * ROWS * COLS * sizeof(__half) +
      (size_t)STAGES * sizeof(unsigned long long) +
      (HALF_STATE ? (size_t)(m + COLS) * sizeof(__half) : 0) +
      (CLUSTER_SIZE > 1 ? 2 * sizeof(unsigned long long) : 0);
  launch_clustered<true>(
      tma_panel_kernel<N, K, THREADS, CLUSTER_SIZE, STAGES,
                       ROWS, COLS, MIN_BLOCKS, HALF_STATE, PREISSUE,
                       BATCHED_LOADS, EVICT_FIRST>,
      args.batch, CLUSTER_SIZE, THREADS, smem_bytes, args.A, args.Ah,
      args.V, args.W, args.d, args.e, args.p0, map);
}

void launch_panel(const float *A, const __half *Ah, void *V, void *W, float *d, float *e, int batch, int n,
                  int p0, int k) {
#define LAUNCH_PANEL(...) return launch_schedule<__VA_ARGS__>(args, encode_tiled)
  static PFN_cuTensorMapEncodeTiled_v12000 encode_tiled = [] {
    PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", reinterpret_cast<void **>(&fn), cudaEnableDefault, nullptr);
    return fn;
  }();
  const int m = n - p0;
  const PanelArgs args{A, Ah, V, W, d, e, batch, n, p0};
  if (n == 352 && k == 32)
    LAUNCH_PANEL(352, 32, 512, 3, 3, 48, 256, 1, false, false, false, false);
  if (n == 512 && k == 32) {
    if (m == 416) LAUNCH_PANEL(512, 32, 256, 1, 2, 48, 256, 2, true, true, false, true);
    if (m >= 448) LAUNCH_PANEL(512, 32, 256, 1, 4, 48, 256, 2, true, true, true, false);
    LAUNCH_PANEL(512, 32, 256, 1, 2, 48, 256, 2, true, true, false, false);
  }
  if (n == 1024 && k == 32)
    LAUNCH_PANEL(1024, 32, 512, 2, 3, 48, 256, 1, true, true, false, false);
  if (n == 2048 && k == 16)
    LAUNCH_PANEL(2048, 16, 256, 8, 2, 64, 256, 1, true, false, false, false);
  if (n == 2048 && k == 32)
    LAUNCH_PANEL(2048, 32, 512, 8, 2, 64, 256, 1, true, false, false, false);
#undef LAUNCH_PANEL
}
} // namespace latrd

auto dc_merge(const at::Tensor &D, const at::Tensor &Q, const at::Tensor &rho,
              double deflation_multiplier, bool half_v) {
  const int problems = static_cast<int>(D.size(0));
  const int m = 2 * static_cast<int>(D.size(2));
  constexpr int sm_count = 148;
  constexpr int max_cluster_size = 8;
  int cluster_size = problems < sm_count ? 2 * sm_count / problems : 1;
  if (cluster_size > max_cluster_size) cluster_size = max_cluster_size;
  if (cluster_size == 5) cluster_size = 4;
  if (cluster_size == 7) cluster_size = 6;

  const int64_t elements = static_cast<int64_t>(problems) * m;
  auto fp64_storage = at::empty({4 * elements + problems}, D.options());
  auto i32_storage = at::empty({3 * elements + 2 * problems}, D.options().dtype(at::kInt));
  dc::MergeWorkspace workspace(fp64_storage.data_ptr<double>(), i32_storage.data_ptr<int>(), elements, problems);
  auto V = at::empty({problems, m, m}, D.options().dtype(half_v ? at::kHalf : at::kFloat));
  auto L = at::empty({problems, m}, D.options());
  dc::launch_dc_prep(D, Q, rho, workspace, deflation_multiplier);
  if (half_v)
    dc::launch_merge_build<__half>(workspace, V, L, problems, m, cluster_size);
  else
    dc::launch_merge_build<float>(workspace, V, L, problems, m, cluster_size);
  return std::make_tuple(V, L);
}

at::Tensor panel_step(at::Tensor &A, at::Tensor &Ah, at::Tensor &d,
                      at::Tensor &e, const c10::optional<at::Tensor> &packed,
                      int64_t panel_start, int64_t panel_width,
                      int64_t fp32_rows) {
  const int batch = static_cast<int>(A.size(0));
  const int n = static_cast<int>(A.size(1));
  const int p0 = static_cast<int>(panel_start);
  const int k = static_cast<int>(panel_width);
  const int m = n - p0;
  const bool half_v = n >= 512;
  auto options = A.options().dtype(half_v ? at::kHalf : at::kFloat);
  auto V = at::empty({batch, m, k}, options);
  auto W = at::empty_like(V);
  void *V_data = V.data_ptr();
  void *W_data = W.data_ptr();
  PackedPanel packed_panel =
      packed ? PackedPanel{packed->data_ptr(), packed->stride(0), packed->stride(1),
                           static_cast<int>(packed->size(1) - m)}
             : PackedPanel{nullptr, 0, 0, -1};
  latrd::launch_panel(
      A.data_ptr<float>(), reinterpret_cast<const __half *>(Ah.data_ptr<at::Half>()),
      V_data, W_data, d.data_ptr<float>(), e.data_ptr<float>(), batch, n, p0, k);
  const int trailing = m - k;
  const int trailing_start = p0 + k;
  float *A_data = A.data_ptr<float>();
  __half *Ah_data = reinterpret_cast<__half *>(Ah.data_ptr<at::Half>());
  if (half_v)
    launch_trail_update<__half, true>(
        A_data, Ah_data, static_cast<const __half *>(V_data),
        static_cast<const __half *>(W_data), packed_panel, batch, n,
        trailing_start, trailing, m, k, static_cast<int>(fp32_rows));
  else
    launch_trail_update<float, false>(
        A_data, Ah_data, static_cast<const float *>(V_data),
        static_cast<const float *>(W_data), packed_panel, batch, n,
        trailing_start, trailing, m, k, 0);
  return V;
}

TORCH_LIBRARY_FRAGMENT(eigh_prod_ops, m) {
  m.def("syevd_block(Tensor input) -> (Tensor, Tensor)", &syevd_block);
  m.def("dc_leaf_solve(Tensor diagonal, Tensor off_diagonal) -> (Tensor, Tensor, Tensor)", &dc_leaf_solve);
  m.def("prescale(Tensor input) -> (Tensor, Tensor, Tensor)", &prescale);
  m.def("dc_merge(Tensor values, Tensor vectors, Tensor coupling, float deflation_multiplier, bool half_output) "
        "-> (Tensor, Tensor)",
        &dc_merge);
  m.def("panel_step(Tensor(a!) matrix, Tensor(b!) half_matrix, Tensor(c!) diagonal, Tensor(d!) off_diagonal, "
        "Tensor? packed, int panel_start, int k, int fp32_rows) -> Tensor",
        &panel_step);
  m.def("latrd_tail(Tensor matrix, Tensor(a!) reflectors, Tensor(b!) diagonal, Tensor(c!) off_diagonal) -> ()",
        &tridiag::latrd_tail);
  m.def("build_t(Tensor gram, Tensor(a!) factor) -> ()", &tridiag::build_t);
}
"""
BUILD_DIR = Path(__file__).resolve().parent / ".build"
BUILD_DIR.mkdir(exist_ok=True)
load_inline(
    "eigh_prod_ext",
    cpp_sources="",
    cuda_sources=CUDA_SRC,
    is_python_module=False,
    no_implicit_headers=True,
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3", "-use_fast_math", "-arch=sm_100a"],
    build_directory=str(BUILD_DIR),
)
_DEFLATION = 1.0e8
_LARGE_DEFLATION = 1.0e9


def _dc_merge(Dpair, Qpair, rho, deflation, carry_fp16):
    P, _, h, _ = Qpair.shape
    m = 2 * h
    Qhalf = Qpair if Qpair.dtype == torch.float16 else Qpair.half()
    Vchild, Lam = torch.ops.eigh_prod_ops.dc_merge(Dpair, Qpair, rho, deflation, carry_fp16)
    Qnew = torch.empty(P, m, m, device=Qpair.device, dtype=Vchild.dtype)
    out = Qnew.reshape(2 * P, h, m)
    Vh = Vchild if carry_fp16 else Vchild.half()
    Qh = Qhalf.reshape(2 * P, h, h)
    Vh = Vh.reshape(2 * P, h, m)
    if carry_fp16:
        torch.bmm(Qh, Vh, out=out)
    else:
        torch.bmm(Qh, Vh, out_dtype=torch.float32, out=out)
    return Qnew, Lam


def _apply_compact_factor(Z, V, U):
    projection = torch.bmm(V.transpose(1, 2), Z)
    Z.baddbmm_(U, projection, beta=1.0, alpha=-1.0)


def _dc_eigh(d, e, deflation, carry_fp16, factors=()):
    B, n = d.shape
    D, Q, e = torch.ops.eigh_prod_ops.dc_leaf_solve(d, e)
    factors = list(factors)

    h = Q.shape[-1]
    blocks = Q.shape[0] // B
    while blocks > 1:
        next_blocks = blocks // 2
        P = B * next_blocks
        m = 2 * h
        Dpair = D.reshape(P, 2, h)
        Qpair = Q.reshape(P, 2, h, h)
        Q, D = _dc_merge(Dpair, Qpair, e[:, h - 1 :], deflation, carry_fp16)
        h = m
        blocks = next_blocks
        while factors and factors[-1][0] == n - h:
            _, V, U = factors.pop()
            bottom = Q.reshape(B, blocks, h, h)[:, -1]
            _apply_compact_factor(bottom, V, U)

    return Q.reshape(B, n, n), D.reshape(B, n).to(torch.float32), factors


def _tridiagonalize(A, Ah, route: "_Route"):
    base_width, late_width = route.width, route.late_width
    group_size, tail_size = route.panels_per_group, route.tail_size
    b, n, _ = A.shape
    packed_half = not route.full_precision_vectors
    d = torch.empty(b, n, device=A.device, dtype=torch.float32)
    e = torch.empty(b, n - 1, device=A.device, dtype=torch.float32)
    panel_dtype = torch.float16 if group_size else torch.float32
    stop = n - tail_size
    refl, pending = [], []
    packed_group = None
    group_start = 0
    p0 = 0
    fp32_rows = max(base_width, late_width, tail_size) if group_size else 0
    while p0 < stop:
        m = n - p0
        width = late_width if (late_width and m <= 1024) else base_width
        if group_size and packed_group is None:
            packed_group = torch.zeros(
                b,
                m,
                group_size * width,
                device=A.device,
                dtype=panel_dtype,
            )
            group_start = p0
        V = torch.ops.eigh_prod_ops.panel_step(
            A,
            Ah,
            d,
            e,
            packed_group,
            p0,
            width,
            fp32_rows,
        )
        if group_size:
            if p0 + width - group_start == group_size * width:
                refl.append((group_start, packed_group, width))
                packed_group = None
        else:
            pending.append((p0, V))
        p0 += width

    Vfull = torch.empty(b, tail_size, tail_size, device=A.device, dtype=panel_dtype)
    torch.ops.eigh_prod_ops.latrd_tail(A, Vfull, d, e)
    if group_size:
        used = (p0 - group_start) // width
        count = min(group_size - used, tail_size // width)
        packed_width, row = count * width, p0 - group_start
        packed_group[:, row:, row : row + packed_width] = Vfull[:, :, :packed_width]
        refl.append((group_start, packed_group, width))
        if packed_width < tail_size:
            refl.append(
                (
                    p0 + packed_width,
                    Vfull[:, packed_width:, packed_width:].contiguous(),
                    width,
                )
            )
    else:
        pending.extend(
            (p0 + offset, Vfull[:, offset:, offset : offset + base_width])
            for offset in range(0, tail_size, base_width)
        )

    if pending:
        panels = len(pending)
        mmax = pending[0][1].shape[1]
        Vpad = torch.zeros(panels * b, mmax, base_width, device=A.device)
        for index, (_, V) in enumerate(pending):
            Vpad[index * b : (index + 1) * b, : V.shape[1], :] = V
        G = torch.bmm(Vpad.transpose(1, 2), Vpad)
        T = torch.zeros_like(G)
        torch.ops.eigh_prod_ops.build_t(G, T)
        if packed_half:
            Vpad = Vpad.half()
        U = torch.bmm(Vpad, T.half() if packed_half else T)
        refl.extend(
            (
                pp,
                Vpad[index * b : (index + 1) * b, : V.shape[1]] if packed_half else V,
                U[index * b : (index + 1) * b, : V.shape[1]],
            )
            for index, (pp, V) in enumerate(pending)
        )

    return d, e, refl


def _back_transform(Z, refl):
    for r0, V, U in reversed(refl):
        _apply_compact_factor(Z[:, r0:, :], V, U)
    Z = Z.half()
    b, n, _ = Z.shape
    G = torch.empty_like(Z)
    torch.baddbmm(G, Z.transpose(1, 2), Z, beta=0.0, alpha=-0.5, out=G)
    G.diagonal(dim1=1, dim2=2).add_(1.5)
    Qout = torch.empty(b, n, n, device=Z.device, dtype=torch.float32)
    torch.bmm(Z, G, out_dtype=torch.float32, out=Qout)  # Q @ (1.5 I - 0.5 G)
    return Qout


@dataclass
class _PanelGroup:
    r0: int
    V: torch.Tensor
    M: torch.Tensor
    T: torch.Tensor


def _factor_panel_groups(reflectors):
    groups = []
    buckets = {}
    for r0, V, width in reflectors:
        M = torch.bmm(V.transpose(1, 2), V, out_dtype=torch.float32)
        group = _PanelGroup(r0, V, M, torch.zeros_like(M))
        groups.append(group)
        buckets.setdefault(width, []).append(group)

    for width, bucket in buckets.items():
        b, columns, _ = bucket[0].M.shape
        starts = range(0, columns, width)
        diagonal_blocks = [
            group.M[:, start : start + width, start : start + width]
            for group in bucket
            for start in starts
        ]
        grams = torch.cat(diagonal_blocks)
        factors = torch.empty_like(grams)
        torch.ops.eigh_prod_ops.build_t(grams, factors)
        blocks = columns // width
        for group_index, group in enumerate(bucket):
            for block_index, start in enumerate(starts):
                factor_start = (group_index * blocks + block_index) * b
                group.T[:, start : start + width, start : start + width] = factors[factor_start : factor_start + b]

    for width, bucket in buckets.items():
        b, columns, _ = bucket[0].T.shape
        count = len(bucket)
        M = torch.stack([group.M for group in bucket]).reshape(count * b, columns, columns)
        T = torch.stack([group.T for group in bucket]).reshape(count * b, columns, columns)
        for start in range(width, columns, width):
            T[:, :start, start : start + width] = -torch.bmm(
                torch.bmm(T[:, :start, :start], M[:, :start, start : start + width]),
                T[:, start : start + width, start : start + width],
            )
        T = T.reshape(count, b, columns, columns)
        for index, group in enumerate(bucket):
            group.T = T[index]

    return [(group.r0, group.V, torch.bmm(group.V, group.T.half())) for group in groups]


@dataclass(frozen=True)
class _Route:
    width: int
    panels_per_group: int = 0
    deflation_multiplier: float = 1.0
    late_width: int = 0
    tail_size: int = 0
    full_precision_vectors: bool = False


_ROUTES = {
    176: _Route(width=16, tail_size=176, full_precision_vectors=True),
    352: _Route(width=32, tail_size=192),
    512: _Route(width=32, panels_per_group=4, deflation_multiplier=_DEFLATION, tail_size=160),
    1024: _Route(width=32, panels_per_group=8, deflation_multiplier=_DEFLATION, tail_size=288),
    2048: _Route(
        width=16,
        panels_per_group=8,
        deflation_multiplier=_LARGE_DEFLATION,
        late_width=32,
        tail_size=128,
    ),
}
SUPPORTED_SIZES = (32, *_ROUTES)


def _eigh_composed(data: torch.Tensor, route: _Route):
    A, Ah, scale = torch.ops.eigh_prod_ops.prescale(data)
    d, e, refl = _tridiagonalize(A, Ah, route)
    if route.panels_per_group:
        refl = _factor_panel_groups(refl)
    W, L, refl = _dc_eigh(d, e, route.deflation_multiplier, not route.full_precision_vectors, refl)
    Q = _back_transform(W, refl)
    L.mul_(scale.unsqueeze(1))
    return Q, L


def custom_kernel(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return column eigenvectors and ascending eigenvalues for a FP32 batch."""
    with torch.cuda.device(data.device):
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            data = data.contiguous()
            n = data.shape[1]
            if n == 32:
                return torch.ops.eigh_prod_ops.syevd_block(data)
            route = _ROUTES[n]
            if torch.is_autocast_enabled("cuda"):
                with torch.autocast("cuda", enabled=False):
                    return _eigh_composed(data, route)
            return _eigh_composed(data, route)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
