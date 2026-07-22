// moe_gpu.cu — GPU offload for the MoE expert FFN (built with -DAGA_CUDA=ON).
//
// Modular & GPU-agnostic: it sizes a VRAM cache of int4 experts from whatever
// cudaMemGetInfo reports, so a 12 GB card caches a few hundred experts and an
// 80 GB card caches thousands — same code. Experts are kept int4 in VRAM (max
// capacity) and dequantized on the fly by a fused gemv. A cache hit skips the
// PCIe upload, which is what makes bigger GPUs progressively faster; a miss
// streams the ~28 MB expert from host RAM. Registers itself as the MoE backend;
// enabled at runtime with AGA_GPU=1. Any CUDA error => returns false => CPU path.
//
// Not compiled/tested on the build host used to write this — validate on the GPU
// box (AGA_GPU=1 vs the CPU default should agree; see AGA_NO_SIMD for the CPU ref).
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <list>
#include <mutex>
#include <unordered_map>

#include "aga/dtype.hpp"
#include "aga/log.hpp"
#include "aga/moe_backend.hpp"

namespace aga {
namespace {

bool cuda_ok(cudaError_t e) { return e == cudaSuccess; }

// One expert resident in VRAM (int4 packed data + f32 scales/zeros per matrix).
struct DevMat {
  uint8_t* data = nullptr;
  float* scales = nullptr;
  float* zeros = nullptr;
  int rows = 0, cols = 0, gs = 0, ng = 0;
  size_t bytes = 0;
};
struct DevExpert { DevMat gate, up, down; std::list<const void*>::iterator lru; };

__global__ void gemv_i4(const uint8_t* w, const float* scales, const float* zeros,
                        const float* x, float* y, int rows, int cols, int gs, int ng) {
  int row = blockIdx.x;
  if (row >= rows) return;
  const uint8_t* wr = w + (long long)row * ((cols + 1) / 2);
  const float* sc = scales + (long long)row * ng;
  const float* ze = zeros ? zeros + (long long)row * ng : nullptr;
  float partial = 0.0f;
  for (int k = threadIdx.x; k < cols; k += blockDim.x) {
    uint8_t byte = wr[k >> 1];
    uint8_t code = (k & 1) ? (byte >> 4) : (byte & 0x0F);
    int g = k / gs;
    float zp = ze ? ze[g] : 0.0f;
    partial += (static_cast<float>(code) - zp) * sc[g] * x[k];
  }
  __shared__ float sh[256];
  sh[threadIdx.x] = partial;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
    __syncthreads();
  }
  if (threadIdx.x == 0) y[row] = sh[0];
}

__global__ void silu_mul(const float* g, const float* u, float* h, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float v = g[i]; h[i] = (v / (1.0f + expf(-v))) * u[i]; }
}
__global__ void axpy(float* acc, const float* v, float s, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) acc[i] += s * v[i];
}

class GpuMoe {
 public:
  static GpuMoe& instance() { static GpuMoe g; return g; }

  bool enabled() {
    std::call_once(once_, [&] { init(); });
    return ok_;
  }

  bool run(const WeightRef* gate, const WeightRef* up, const WeightRef* down,
           const float* w, int n, const float* x, float* out, int64_t inter, int64_t hidden) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!ok_) return false;
    const int H = (int)hidden, I = (int)inter;
    if (!ensure_scratch(I, H)) return false;

    cudaMemcpy(d_x_, x, sizeof(float) * H, cudaMemcpyHostToDevice);
    cudaMemset(d_out_, 0, sizeof(float) * H);

    for (int e = 0; e < n; ++e) {
      DevExpert* ex = fetch(gate[e], up[e], down[e]);
      if (!ex) return false;  // cache/upload failure -> CPU fallback
      gemv_i4<<<I, 256>>>(ex->gate.data, ex->gate.scales, ex->gate.zeros, d_x_, d_g_, I, H,
                          ex->gate.gs, ex->gate.ng);
      gemv_i4<<<I, 256>>>(ex->up.data, ex->up.scales, ex->up.zeros, d_x_, d_u_, I, H,
                          ex->up.gs, ex->up.ng);
      silu_mul<<<(I + 255) / 256, 256>>>(d_g_, d_u_, d_h_, I);
      gemv_i4<<<H, 256>>>(ex->down.data, ex->down.scales, ex->down.zeros, d_h_, d_od_, H, I,
                          ex->down.gs, ex->down.ng);
      axpy<<<(H + 255) / 256, 256>>>(d_out_, d_od_, w[e], H);
    }
    cudaMemcpy(out, d_out_, sizeof(float) * H, cudaMemcpyDeviceToHost);
    return cuda_ok(cudaDeviceSynchronize());
  }

 private:
  void init() {
    // Automatic when built with CUDA and a GPU is present; AGA_GPU=0 disables it.
    if (const char* g = std::getenv("AGA_GPU"))
      if (g[0] == '0' || g[0] == 'n' || g[0] == 'N' || g[0] == 'f' || g[0] == 'F') return;
    int cnt = 0;
    if (!cuda_ok(cudaGetDeviceCount(&cnt)) || cnt == 0) return;
    cudaSetDevice(0);
    size_t freeb = 0, total = 0;
    cudaMemGetInfo(&freeb, &total);
    vram_budget_ = static_cast<size_t>(freeb * 0.80);  // scales to the actual card
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, 0);
    AGA_INFO("GPU MoE offload enabled: %s, VRAM budget %.1f GB", p.name, vram_budget_ / 1e9);
    ok_ = true;
  }

  bool ensure_scratch(int I, int H) {
    if (d_x_) return true;
    bool ok = cuda_ok(cudaMalloc(&d_x_, sizeof(float) * H)) &&
              cuda_ok(cudaMalloc(&d_out_, sizeof(float) * H)) &&
              cuda_ok(cudaMalloc(&d_od_, sizeof(float) * H)) &&
              cuda_ok(cudaMalloc(&d_g_, sizeof(float) * I)) &&
              cuda_ok(cudaMalloc(&d_u_, sizeof(float) * I)) &&
              cuda_ok(cudaMalloc(&d_h_, sizeof(float) * I));
    return ok;
  }

  static size_t scale_count(const WeightRef& m) {
    int ng = m.group_size > 0 ? (int)((m.cols + m.group_size - 1) / m.group_size) : 1;
    return (size_t)m.rows * ng;
  }

  // Upload one matrix to VRAM, de-interleaving the gate/up row layout on the fly.
  // Inkling fuses gate/up interleaved (row_stride=2: gate=even rows, up=odd rows),
  // so a plain memcpy would grab the wrong bytes. A strided cudaMemcpy2D copies
  // every row_stride-th row into a contiguous device buffer; the kernel then reads
  // it densely (row_stride==1 in VRAM). Scales/zeros are de-interleaved the same way.
  bool upload_mat(const WeightRef& src, DevMat& d) {
    d.rows = (int)src.rows; d.cols = (int)src.cols;
    d.gs = src.group_size > 0 ? src.group_size : (int)src.cols;
    d.ng = (int)((src.cols + d.gs - 1) / d.gs);
    const int64_t rs = src.row_stride > 0 ? src.row_stride : 1;
    const size_t row_bytes = dtype_storage_bytes(src.dtype, (size_t)src.cols);
    const size_t data_bytes = row_bytes * (size_t)src.rows;
    const size_t nsc = scale_count(src);
    d.bytes = data_bytes + nsc * sizeof(float) * (src.zeros ? 2 : 1);
    if (!cuda_ok(cudaMalloc(&d.data, data_bytes))) return false;
    if (rs == 1) {
      cudaMemcpy(d.data, src.data, data_bytes, cudaMemcpyHostToDevice);
    } else {  // strided: pick every rs-th source row into the dense device buffer
      cudaMemcpy2D(d.data, row_bytes, src.data, row_bytes * (size_t)rs,
                   row_bytes, (size_t)src.rows, cudaMemcpyHostToDevice);
    }
    const size_t sc_row = (size_t)d.ng * sizeof(float);  // bytes per row of scales
    if (src.scales) {
      cudaMalloc(&d.scales, nsc * sizeof(float));
      if (rs == 1) cudaMemcpy(d.scales, src.scales, nsc * sizeof(float), cudaMemcpyHostToDevice);
      else cudaMemcpy2D(d.scales, sc_row, src.scales, sc_row * (size_t)rs, sc_row,
                        (size_t)src.rows, cudaMemcpyHostToDevice);
    }
    if (src.zeros) {
      cudaMalloc(&d.zeros, nsc * sizeof(float));
      if (rs == 1) cudaMemcpy(d.zeros, src.zeros, nsc * sizeof(float), cudaMemcpyHostToDevice);
      else cudaMemcpy2D(d.zeros, sc_row, src.zeros, sc_row * (size_t)rs, sc_row,
                        (size_t)src.rows, cudaMemcpyHostToDevice);
    }
    return true;
  }
  void free_mat(DevMat& d) {
    if (d.data) cudaFree(d.data);
    if (d.scales) cudaFree(d.scales);
    if (d.zeros) cudaFree(d.zeros);
    d = DevMat{};
  }

  // VRAM cache keyed by the expert's host gate pointer (stable mmap address).
  DevExpert* fetch(const WeightRef& g, const WeightRef& u, const WeightRef& d) {
    const void* key = g.data;
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      lru_.erase(it->second.lru);
      lru_.push_front(key);
      it->second.lru = lru_.begin();
      return &it->second;
    }
    DevExpert ex;
    if (!upload_mat(g, ex.gate) || !upload_mat(u, ex.up) || !upload_mat(d, ex.down)) {
      free_mat(ex.gate); free_mat(ex.up); free_mat(ex.down);
      return nullptr;
    }
    used_ += ex.gate.bytes + ex.up.bytes + ex.down.bytes;
    lru_.push_front(key);
    ex.lru = lru_.begin();
    auto res = cache_.emplace(key, ex);
    evict_locked();
    return &res.first->second;
  }
  void evict_locked() {
    while (used_ > vram_budget_ && !lru_.empty()) {
      const void* victim = lru_.back();
      lru_.pop_back();
      auto it = cache_.find(victim);
      if (it == cache_.end()) continue;
      used_ -= it->second.gate.bytes + it->second.up.bytes + it->second.down.bytes;
      free_mat(it->second.gate); free_mat(it->second.up); free_mat(it->second.down);
      cache_.erase(it);
    }
  }

  std::once_flag once_;
  std::mutex mu_;
  bool ok_ = false;
  size_t vram_budget_ = 0, used_ = 0;
  std::unordered_map<const void*, DevExpert> cache_;
  std::list<const void*> lru_;
  float* d_x_ = nullptr; float* d_out_ = nullptr; float* d_od_ = nullptr;
  float* d_g_ = nullptr; float* d_u_ = nullptr; float* d_h_ = nullptr;
};

bool moe_experts_gpu(const WeightRef* gate, const WeightRef* up, const WeightRef* down,
                     const float* w, int n, const float* x, float* out,
                     int64_t inter, int64_t hidden) {
  auto& g = GpuMoe::instance();
  if (!g.enabled()) return false;
  // Only int4 experts are offloaded (the quantized-serving case). Others -> CPU.
  // Interleaved gate/up (row_stride==2) are de-interleaved during upload_mat.
  for (int e = 0; e < n; ++e)
    if (gate[e].dtype != DType::I4 || up[e].dtype != DType::I4 || down[e].dtype != DType::I4)
      return false;
  return g.run(gate, up, down, w, n, x, out, inter, hidden);
}

struct Register {
  Register() { register_moe_backend(&moe_experts_gpu); }
} g_register;

}  // namespace
}  // namespace aga
