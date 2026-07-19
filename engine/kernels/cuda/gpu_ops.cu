// gpu_ops.cu — CUDA execution backend (compiled only with -DAGA_CUDA=ON).
//
// STATUS: V2 milestone. This provides device management + a working FP32 GEMV
// and the plumbing to move an expert's weights VRAM<->RAM, mirroring the CPU
// kernels in engine/kernels/cpu/ops_cpu.cpp. The full quantized Tensor-Core
// path (INT4 dequant -> WMMA) and fused MoE routing are tracked in ROADMAP.md.
//
// It is intentionally self-contained so the CPU build never depends on CUDA.
#include <cuda_runtime.h>

#include <cstdio>

#include "aga/ops.hpp"

namespace aga {
namespace cuda {

#define AGA_CUDA_CHECK(expr)                                                  \
  do {                                                                        \
    cudaError_t _e = (expr);                                                  \
    if (_e != cudaSuccess) {                                                  \
      std::fprintf(stderr, "[aga cuda] %s: %s\n", #expr, cudaGetErrorString(_e)); \
    }                                                                         \
  } while (0)

bool available() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

void* device_alloc(size_t bytes) {
  void* p = nullptr;
  AGA_CUDA_CHECK(cudaMalloc(&p, bytes));
  return p;
}
void device_free(void* p) { if (p) AGA_CUDA_CHECK(cudaFree(p)); }

void upload(void* dst, const void* src, size_t bytes, cudaStream_t s) {
  AGA_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s));
}
void download(void* dst, const void* src, size_t bytes, cudaStream_t s) {
  AGA_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s));
}

// y[rows] = W[rows,cols] @ x[cols], FP32. One warp reduces one output row.
__global__ void gemv_f32_kernel(const float* __restrict__ W, const float* __restrict__ x,
                                float* __restrict__ y, int rows, int cols) {
  int row = blockIdx.x;
  if (row >= rows) return;
  const float* w = W + static_cast<long long>(row) * cols;
  float partial = 0.0f;
  for (int k = threadIdx.x; k < cols; k += blockDim.x) partial += w[k] * x[k];
  // warp/block reduction
  __shared__ float sdata[256];
  sdata[threadIdx.x] = partial;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) sdata[threadIdx.x] += sdata[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0) y[row] = sdata[0];
}

// Device-pointer GEMV entry point. Host orchestration (staging an expert to
// VRAM, choosing a stream) lives in the ExecutionBackend, wired up in V2.
void gemv_f32(const float* dW, const float* dx, float* dy, int rows, int cols,
              cudaStream_t stream) {
  const int threads = 256;
  gemv_f32_kernel<<<rows, threads, 0, stream>>>(dW, dx, dy, rows, cols);
}

}  // namespace cuda
}  // namespace aga
