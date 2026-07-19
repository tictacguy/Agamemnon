// cuda_engine.cu — device-resident CUDA inference backend.
//
// Realizes the three-tier hierarchy on GPU:
//     VRAM  — fp16 weight cache: all non-expert weights + a hot-expert LRU
//     RAM   — quantized experts held by ExpertManager (mmap page cache)
//     SSD   — mmap-backed source, faulted on demand
//
// Activations and the KV cache live on device; a decode step never round-trips
// through host memory except for the token id in and the logits out. Weights are
// stored fp16 (dequantized once at stage time), matmuls use custom fp16-in /
// fp32-accumulate GEMV kernels — correct and dependency-free. Swapping in
// cuBLAS / CUTLASS Tensor-Core GEMMs is a drop-in optimization (see ROADMAP).
//
// Build: cmake -DAGA_CUDA=ON. Validate on the GPU host: aga-run --self-check.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "aga/config.hpp"
#include "aga/engine.hpp"
#include "aga/expert_manager.hpp"
#include "aga/log.hpp"
#include "aga/ops.hpp"
#include "aga/weights_io.hpp"

namespace aga {

static void cuda_check(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("cuda error: ") + what + ": " + cudaGetErrorString(e));
}
#define CK(expr) cuda_check((expr), #expr)

// NF4 lookup, device constant.
__constant__ float d_nf4[16] = {
    -1.0f, -0.6961928f, -0.5250730f, -0.3949175f, -0.2844416f, -0.1848922f,
    -0.0910038f, 0.0f, 0.0795803f, 0.1609302f, 0.2461123f, 0.3379152f,
    0.4407098f, 0.5626170f, 0.7229568f, 1.0f};

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
// Dequantize a packed weight (any supported dtype) -> fp16 [rows, cols].
// dtype codes match aga::DType. Group scales handled for int4/nf4.
__global__ void dequant_to_half(const uint8_t* __restrict__ src,
                                const float* __restrict__ scales,
                                const float* __restrict__ zeros,
                                __half* __restrict__ dst, int rows, int cols,
                                int dtype, int group_size) {
  long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  long long total = (long long)rows * cols;
  if (idx >= total) return;
  int r = idx / cols;
  int c = idx % cols;
  float val = 0.0f;
  switch (dtype) {
    case 0: {  // F32
      val = reinterpret_cast<const float*>(src)[idx];
    } break;
    case 1: {  // F16
      val = __half2float(reinterpret_cast<const __half*>(src)[idx]);
    } break;
    case 2: {  // BF16
      uint16_t h = reinterpret_cast<const uint16_t*>(src)[idx];
      unsigned bits = (unsigned)h << 16;
      val = __int_as_float(bits);
    } break;
    case 4: {  // I8, per-row scale
      int8_t q = reinterpret_cast<const int8_t*>(src)[idx];
      val = q * (scales ? scales[r] : 1.0f);
    } break;
    case 5:    // I4
    case 6: {  // NF4
      int gs = group_size > 0 ? group_size : cols;
      int n_groups = (cols + gs - 1) / gs;
      long long byte_i = (long long)r * ((cols + 1) / 2) + (c >> 1);
      uint8_t code = (c & 1) ? (src[byte_i] >> 4) : (src[byte_i] & 0x0F);
      int g = c / gs;
      float scale = scales ? scales[(long long)r * n_groups + g] : 1.0f;
      if (dtype == 6) {
        val = d_nf4[code] * scale;
      } else {
        float zp = zeros ? zeros[(long long)r * n_groups + g] : 0.0f;
        val = (code - zp) * scale;
      }
    } break;
    default: val = 0.0f;
  }
  dst[idx] = __float2half(val);
}

// y[rows] = W[rows,cols](fp16) @ x[cols](fp32). One block reduces one row.
__global__ void gemv_half(const __half* __restrict__ W, const float* __restrict__ x,
                          float* __restrict__ y, int rows, int cols, float beta) {
  int row = blockIdx.x;
  if (row >= rows) return;
  const __half* w = W + (long long)row * cols;
  float acc = 0.0f;
  for (int k = threadIdx.x; k < cols; k += blockDim.x)
    acc += __half2float(w[k]) * x[k];
  __shared__ float s[256];
  s[threadIdx.x] = acc;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) s[threadIdx.x] += s[threadIdx.x + o];
    __syncthreads();
  }
  if (threadIdx.x == 0) y[row] = beta * y[row] + s[0];
}

__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ out, int dim, float eps) {
  __shared__ float ssum;
  float local = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) local += x[i] * x[i];
  __shared__ float red[256];
  red[threadIdx.x] = local;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
    __syncthreads();
  }
  if (threadIdx.x == 0) ssum = rsqrtf(red[0] / dim + eps);
  __syncthreads();
  for (int i = threadIdx.x; i < dim; i += blockDim.x) out[i] = x[i] * ssum * w[i];
}

__global__ void rope_kernel(float* __restrict__ v, int n_heads, int head_dim,
                            long long pos, float theta) {
  int h = blockIdx.x;
  int i = threadIdx.x;
  int half = head_dim / 2;
  if (h >= n_heads || i >= half) return;
  float* vh = v + (long long)h * head_dim;
  float freq = powf(theta, (-2.0f * i) / head_dim);
  float ang = pos * freq;
  float c = cosf(ang), s = sinf(ang);
  float x0 = vh[i], x1 = vh[i + half];
  vh[i] = x0 * c - x1 * s;
  vh[i + half] = x0 * s + x1 * c;
}

// One block per query head: attention over cached positions [0, T).
__global__ void attention_kernel(const float* __restrict__ q, const float* __restrict__ Kc,
                                 const float* __restrict__ Vc, float* __restrict__ out,
                                 int n_heads, int n_kv, int head_dim, int kv_dim,
                                 int start, int T, float scale) {
  int h = blockIdx.x;
  if (h >= n_heads) return;
  int group = n_heads / n_kv;
  int kvh = h / group;
  const int W = T - start;  // sliding-window layers attend to [start, T)
  const float* qh = q + (long long)h * head_dim;
  extern __shared__ float sc[];  // W scores, indexed by (t - start)
  for (int j = threadIdx.x; j < W; j += blockDim.x) {
    const float* k = Kc + (long long)(start + j) * kv_dim + kvh * head_dim;
    float d = 0.0f;
    for (int i = 0; i < head_dim; ++i) d += qh[i] * k[i];
    sc[j] = d * scale;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float mx = -1e30f;
    for (int j = 0; j < W; ++j) mx = fmaxf(mx, sc[j]);
    float sum = 0.0f;
    for (int j = 0; j < W; ++j) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
    float inv = 1.0f / sum;
    for (int j = 0; j < W; ++j) sc[j] *= inv;
  }
  __syncthreads();
  float* oh = out + (long long)h * head_dim;
  for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
    float acc = 0.0f;
    for (int j = 0; j < W; ++j)
      acc += sc[j] * Vc[(long long)(start + j) * kv_dim + kvh * head_dim + i];
    oh[i] = acc;
  }
}

__global__ void silu_mul_kernel(const float* g, const float* u, float* h, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { float x = g[i]; h[i] = (x / (1.0f + expf(-x))) * u[i]; }
}
__global__ void axpy_kernel(float* a, const float* b, float s, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += s * b[i];
}
__global__ void copy_half_row_to_float(const __half* src, float* dst, long long off, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[off + i]);
}
__global__ void add_bias_select(float* sel, const float* bias, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) sel[i] += bias[i];
}
__global__ void sigmoid_kernel(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = 1.0f / (1.0f + expf(-in[i]));
}

// ---------------------------------------------------------------------------
// Device weight (fp16) + helpers
// ---------------------------------------------------------------------------
struct DHalf {
  __half* data = nullptr;
  int rows = 0, cols = 0;
  size_t bytes() const { return (size_t)rows * cols * sizeof(__half); }
};

static int grid(long long n, int block) { return static_cast<int>((n + block - 1) / block); }

static size_t scales_count(const WeightRef& w) {
  if (w.dtype == DType::I8) return w.rows;
  if (w.dtype == DType::I4 || w.dtype == DType::NF4) {
    int gs = w.group_size > 0 ? w.group_size : (int)w.cols;
    int ng = (w.cols + gs - 1) / gs;
    return (size_t)w.rows * ng;
  }
  return 0;
}

// Upload a (possibly quantized) host weight and dequantize to device fp16.
static DHalf upload_dequant(const WeightRef& w) {
  DHalf out;
  out.rows = (int)w.rows;
  out.cols = (int)w.cols;
  const size_t data_bytes = dtype_storage_bytes(w.dtype, (size_t)w.rows * w.cols);

  uint8_t* d_src = nullptr;
  float* d_scales = nullptr;
  float* d_zeros = nullptr;
  CK(cudaMalloc(&d_src, data_bytes));
  CK(cudaMemcpy(d_src, w.data, data_bytes, cudaMemcpyHostToDevice));
  const size_t nsc = scales_count(w);
  if (w.scales && nsc) {
    CK(cudaMalloc(&d_scales, nsc * sizeof(float)));
    CK(cudaMemcpy(d_scales, w.scales, nsc * sizeof(float), cudaMemcpyHostToDevice));
  }
  if (w.zeros && nsc) {
    CK(cudaMalloc(&d_zeros, nsc * sizeof(float)));
    CK(cudaMemcpy(d_zeros, w.zeros, nsc * sizeof(float), cudaMemcpyHostToDevice));
  }
  CK(cudaMalloc(&out.data, out.bytes()));
  long long total = (long long)out.rows * out.cols;
  dequant_to_half<<<grid(total, 256), 256>>>(d_src, d_scales, d_zeros, out.data,
                                             out.rows, out.cols,
                                             (int)w.dtype, w.group_size);
  CK(cudaGetLastError());
  cudaFree(d_src);
  if (d_scales) cudaFree(d_scales);
  if (d_zeros) cudaFree(d_zeros);
  return out;
}

static float* upload_norm(const WeightRef& w) {
  // 1-D norm/bias -> device fp32.
  std::vector<float> host(w.rows);
  for (int64_t i = 0; i < w.rows; ++i) dequant_row(w, i, &host[i]);
  float* d = nullptr;
  CK(cudaMalloc(&d, host.size() * sizeof(float)));
  CK(cudaMemcpy(d, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}

// ---------------------------------------------------------------------------
// CudaEngine
// ---------------------------------------------------------------------------
namespace {

struct LayerDev {
  DHalf q, k, v, o, router;
  float* input_norm = nullptr;
  float* post_norm = nullptr;
  float* router_bias = nullptr;  // device fp32, optional
  bool moe = false;
  DHalf shared_gate, shared_up, shared_down; bool has_shared = false;
  DHalf ffn_gate, ffn_up, ffn_down;  // dense layers
  float* kcache = nullptr;
  float* vcache = nullptr;
};

class CudaEngine : public InferenceEngine {
 public:
  explicit CudaEngine(const std::string& model_dir) : dir_(model_dir) {
    cfg_ = ModelConfig::from_json_file(model_dir + "/model.json");
    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    AGA_INFO("CUDA engine on GPU0: %s", prop.name);

    experts_ = std::make_unique<ExpertManager>(model_dir, cfg_);
    load_host_and_upload();
    expert_cache_capacity_ = choose_vram_expert_capacity();
    AGA_INFO("CUDA VRAM expert cache: %zu experts", expert_cache_capacity_);
  }

  ~CudaEngine() override {
    for (auto& l : layers_) {
      freeh(l.q); freeh(l.k); freeh(l.v); freeh(l.o); freeh(l.router);
      freeh(l.shared_gate); freeh(l.shared_up); freeh(l.shared_down);
      freeh(l.ffn_gate); freeh(l.ffn_up); freeh(l.ffn_down);
      cudaFree(l.input_norm); cudaFree(l.post_norm);
      if (l.router_bias) cudaFree(l.router_bias);
      cudaFree(l.kcache); cudaFree(l.vcache);
    }
    freeh(embed_);
    if (!tied_lm_head_) freeh(lm_head_);  // shares embed_ when tied
    cudaFree(final_norm_);
    for (auto& [k, e] : vram_experts_) { freeh(e.gate); freeh(e.up); freeh(e.down); }
    cudaFree(d_x_); cudaFree(d_xb_); cudaFree(d_xb2_); cudaFree(d_q_); cudaFree(d_k_);
    cudaFree(d_v_); cudaFree(d_att_); cudaFree(d_moe_); cudaFree(d_g_); cudaFree(d_u_);
    cudaFree(d_router_); cudaFree(d_sel_); cudaFree(d_logits_);
  }

  const ModelConfig& config() const override { return cfg_; }
  const char* device() const override { return "cuda"; }
  int64_t position() const override { return pos_; }
  int64_t max_context() const override { return max_ctx_; }
  ExpertManagerStats expert_stats() const override { return experts_->stats(); }

  void reset(int64_t max_ctx) override {
    max_ctx_ = max_ctx;
    pos_ = 0;
    const int64_t kv = cfg_.kv_dim();
    for (auto& l : layers_) {
      if (l.kcache) { cudaFree(l.kcache); cudaFree(l.vcache); }
      CK(cudaMalloc(&l.kcache, sizeof(float) * max_ctx * kv));
      CK(cudaMalloc(&l.vcache, sizeof(float) * max_ctx * kv));
    }
  }

  void forward(int64_t token, float* logits) override;

 private:
  static void freeh(DHalf& d) { if (d.data) { cudaFree(d.data); d.data = nullptr; } }

  size_t choose_vram_expert_capacity() {
    size_t freeb = 0, totalb = 0;
    cudaMemGetInfo(&freeb, &totalb);
    size_t per = (size_t)3 * cfg_.moe_intermediate * cfg_.hidden_size * sizeof(__half);
    size_t cap = per ? (freeb * 7 / 10) / per : 8;
    size_t floor = (size_t)(cfg_.n_active_experts + cfg_.n_shared_experts + 2) * 2;
    return std::max(floor, cap);
  }

  void load_host_and_upload();
  struct VExpert { DHalf gate, up, down; std::list<int64_t>::iterator it; };
  VExpert& acquire_vram_expert(int64_t layer, int64_t e);
  void moe_layer(int64_t layer, const float* d_hnorm);
  void dense_layer(int64_t layer, const float* d_hnorm);
  void attention(int64_t layer, const float* d_hnorm, float* d_out);

  std::string dir_;
  ModelConfig cfg_;
  std::unique_ptr<ExpertManager> experts_;

  std::unique_ptr<TensorFile> model_file_;
  std::vector<TensorFile> layer_files_;
  std::vector<LayerDev> layers_;
  DHalf embed_, lm_head_;
  float* final_norm_ = nullptr;
  bool tied_lm_head_ = false;

  // VRAM expert LRU (fp16). key = layer*n_experts + e.
  std::unordered_map<int64_t, VExpert> vram_experts_;
  std::list<int64_t> vram_lru_;
  size_t expert_cache_capacity_ = 8;
  bool prefetch_ = true;

  // Activation scratch (device).
  float* d_x_ = nullptr; float* d_xb_ = nullptr; float* d_xb2_ = nullptr;
  float* d_q_ = nullptr; float* d_k_ = nullptr; float* d_v_ = nullptr;
  float* d_att_ = nullptr; float* d_moe_ = nullptr; float* d_g_ = nullptr; float* d_u_ = nullptr;
  float* d_router_ = nullptr; float* d_sel_ = nullptr; float* d_logits_ = nullptr;

  int64_t pos_ = 0, max_ctx_ = 0;
};

const WeightRef& must(const TensorFile& f, const char* name) {
  const WeightRef* w = f.get(name);
  if (!w) throw std::runtime_error(std::string("cuda: missing tensor ") + name);
  return *w;
}

void CudaEngine::load_host_and_upload() {
  model_file_ = std::make_unique<TensorFile>();
  if (!model_file_->open(dir_ + "/weights/model.bin"))
    throw std::runtime_error("cuda: cannot open weights/model.bin");
  embed_ = upload_dequant(must(*model_file_, "embed_tokens"));
  final_norm_ = upload_norm(must(*model_file_, "final_norm"));
  if (const WeightRef* lh = model_file_->get("lm_head")) lm_head_ = upload_dequant(*lh);
  else { lm_head_ = embed_; tied_lm_head_ = true; }

  const int H = (int)cfg_.hidden_size;
  layer_files_.resize(cfg_.n_layers);
  layers_.resize(cfg_.n_layers);
  for (int64_t l = 0; l < cfg_.n_layers; ++l) {
    char p[64];
    std::snprintf(p, sizeof(p), "/weights/layer_%03lld/layer.bin", (long long)l);
    if (!layer_files_[l].open(dir_ + p))
      throw std::runtime_error("cuda: cannot open " + std::string(p));
    TensorFile& f = layer_files_[l];
    LayerDev& d = layers_[l];
    d.input_norm = upload_norm(must(f, "input_norm"));
    d.post_norm = upload_norm(must(f, "post_attn_norm"));
    d.q = upload_dequant(must(f, "q_proj"));
    d.k = upload_dequant(must(f, "k_proj"));
    d.v = upload_dequant(must(f, "v_proj"));
    d.o = upload_dequant(must(f, "o_proj"));
    d.moe = cfg_.layer_is_moe(l) && f.has("router");
    if (d.moe) {
      d.router = upload_dequant(must(f, "router"));
      if (cfg_.router_has_bias && f.has("router_bias")) d.router_bias = upload_norm(*f.get("router_bias"));
      if (f.has("shared_gate")) {
        d.has_shared = true;
        d.shared_gate = upload_dequant(must(f, "shared_gate"));
        d.shared_up = upload_dequant(must(f, "shared_up"));
        d.shared_down = upload_dequant(must(f, "shared_down"));
      }
    } else {
      d.ffn_gate = upload_dequant(must(f, "ffn_gate"));
      d.ffn_up = upload_dequant(must(f, "ffn_up"));
      d.ffn_down = upload_dequant(must(f, "ffn_down"));
    }
  }
  (void)H;

  const int64_t inter = std::max(cfg_.moe_intermediate, cfg_.dense_intermediate);
  auto alloc = [](float** p, size_t n) { CK(cudaMalloc(p, n * sizeof(float))); };
  alloc(&d_x_, H); alloc(&d_xb_, H); alloc(&d_xb2_, H);
  alloc(&d_q_, cfg_.q_dim()); alloc(&d_k_, cfg_.kv_dim()); alloc(&d_v_, cfg_.kv_dim());
  alloc(&d_att_, cfg_.q_dim()); alloc(&d_moe_, H);
  alloc(&d_g_, inter); alloc(&d_u_, inter);
  alloc(&d_router_, cfg_.n_routed_experts); alloc(&d_sel_, cfg_.n_routed_experts);
  alloc(&d_logits_, cfg_.vocab_size);
}

CudaEngine::VExpert& CudaEngine::acquire_vram_expert(int64_t layer, int64_t e) {
  int64_t key = layer * cfg_.n_routed_experts + e;
  auto it = vram_experts_.find(key);
  if (it != vram_experts_.end()) {
    vram_lru_.erase(it->second.it);
    vram_lru_.push_front(key);
    it->second.it = vram_lru_.begin();
    return it->second;
  }
  // Evict if full.
  while (vram_experts_.size() >= expert_cache_capacity_ && !vram_lru_.empty()) {
    int64_t victim = vram_lru_.back();
    vram_lru_.pop_back();
    auto vi = vram_experts_.find(victim);
    if (vi != vram_experts_.end()) { freeh(vi->second.gate); freeh(vi->second.up); freeh(vi->second.down); vram_experts_.erase(vi); }
  }
  ExpertHandle h = experts_->acquire(layer, e);  // host (RAM/SSD tier)
  if (!h.valid()) throw std::runtime_error("cuda: expert acquire failed");
  VExpert ve;
  ve.gate = upload_dequant(h.gate);
  ve.up = upload_dequant(h.up);
  ve.down = upload_dequant(h.down);
  vram_lru_.push_front(key);
  ve.it = vram_lru_.begin();
  auto res = vram_experts_.emplace(key, ve);
  return res.first->second;
}

void CudaEngine::attention(int64_t layer, const float* d_hnorm, float* d_out) {
  LayerDev& d = layers_[layer];
  const int head_dim = (int)cfg_.head_dim, n_heads = (int)cfg_.n_heads, n_kv = (int)cfg_.n_kv_heads;
  const int kv_dim = (int)cfg_.kv_dim();
  gemv_half<<<d.q.rows, 256>>>(d.q.data, d_hnorm, d_q_, d.q.rows, d.q.cols, 0.0f);
  gemv_half<<<d.k.rows, 256>>>(d.k.data, d_hnorm, d_k_, d.k.rows, d.k.cols, 0.0f);
  gemv_half<<<d.v.rows, 256>>>(d.v.data, d_hnorm, d_v_, d.v.rows, d.v.cols, 0.0f);

  if (cfg_.positional == "rope") {
    rope_kernel<<<n_heads, head_dim / 2>>>(d_q_, n_heads, head_dim, pos_, (float)cfg_.rope_theta);
    rope_kernel<<<n_kv, head_dim / 2>>>(d_k_, n_kv, head_dim, pos_, (float)cfg_.rope_theta);
  }

  CK(cudaMemcpy(d.kcache + pos_ * kv_dim, d_k_, sizeof(float) * kv_dim, cudaMemcpyDeviceToDevice));
  CK(cudaMemcpy(d.vcache + pos_ * kv_dim, d_v_, sizeof(float) * kv_dim, cudaMemcpyDeviceToDevice));

  const int T = (int)pos_ + 1;
  const int start = cfg_.layer_is_sliding(layer)
                        ? std::max<int64_t>(0, pos_ - cfg_.sliding_window + 1) : 0;
  const float scale = 1.0f / sqrtf((float)head_dim);
  attention_kernel<<<n_heads, 128, (T - start) * sizeof(float)>>>(
      d_q_, d.kcache, d.vcache, d_att_, n_heads, n_kv, head_dim, kv_dim, start, T, scale);
  gemv_half<<<d.o.rows, 256>>>(d.o.data, d_att_, d_out, d.o.rows, d.o.cols, 0.0f);
}

void CudaEngine::dense_layer(int64_t layer, const float* d_hnorm) {
  LayerDev& d = layers_[layer];
  const int inter = d.ffn_gate.rows, H = (int)cfg_.hidden_size;
  gemv_half<<<inter, 256>>>(d.ffn_gate.data, d_hnorm, d_g_, inter, d.ffn_gate.cols, 0.0f);
  gemv_half<<<inter, 256>>>(d.ffn_up.data, d_hnorm, d_u_, inter, d.ffn_up.cols, 0.0f);
  silu_mul_kernel<<<grid(inter, 256), 256>>>(d_g_, d_u_, d_g_, inter);
  gemv_half<<<H, 256>>>(d.ffn_down.data, d_g_, d_moe_, H, inter, 0.0f);
}

void CudaEngine::moe_layer(int64_t layer, const float* d_hnorm) {
  LayerDev& d = layers_[layer];
  const int n_exp = (int)cfg_.n_routed_experts, H = (int)cfg_.hidden_size;
  const int inter = (int)cfg_.moe_intermediate;

  gemv_half<<<n_exp, 256>>>(d.router.data, d_hnorm, d_router_, n_exp, d.router.cols, 0.0f);
  // gate weights on host (routing is tiny; keeps selection logic identical to CPU).
  std::vector<float> logits(n_exp);
  CK(cudaMemcpy(logits.data(), d_router_, sizeof(float) * n_exp, cudaMemcpyDeviceToHost));

  std::vector<float> gate(n_exp), sel(n_exp);
  if (cfg_.scoring_func == "sigmoid") {
    for (int e = 0; e < n_exp; ++e) gate[e] = 1.0f / (1.0f + std::exp(-logits[e]));
  } else {
    float mx = logits[0]; for (int e = 1; e < n_exp; ++e) mx = std::max(mx, logits[e]);
    float sum = 0; for (int e = 0; e < n_exp; ++e) { gate[e] = std::exp(logits[e] - mx); sum += gate[e]; }
    for (int e = 0; e < n_exp; ++e) gate[e] /= sum;
  }
  sel = gate;
  if (d.router_bias) {
    std::vector<float> bias(n_exp);
    CK(cudaMemcpy(bias.data(), d.router_bias, sizeof(float) * n_exp, cudaMemcpyDeviceToHost));
    for (int e = 0; e < n_exp; ++e) sel[e] += bias[e];
  }
  // top-k selection (grouped top-k omitted on GPU path for now; see ROADMAP).
  std::vector<int> idx(n_exp);
  for (int e = 0; e < n_exp; ++e) idx[e] = e;
  const int k = (int)cfg_.n_active_experts;
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return sel[a] > sel[b]; });
  idx.resize(k);
  float wsum = 0; for (int e : idx) wsum += gate[e];
  float norm = (cfg_.norm_topk_prob && wsum > 0) ? 1.0f / wsum : 1.0f;

  CK(cudaMemset(d_moe_, 0, sizeof(float) * H));
  for (int e : idx) {
    VExpert& ve = acquire_vram_expert(layer, e);
    float w = gate[e] * norm * (float)cfg_.routed_scaling;
    gemv_half<<<inter, 256>>>(ve.gate.data, d_hnorm, d_g_, inter, ve.gate.cols, 0.0f);
    gemv_half<<<inter, 256>>>(ve.up.data, d_hnorm, d_u_, inter, ve.up.cols, 0.0f);
    silu_mul_kernel<<<grid(inter, 256), 256>>>(d_g_, d_u_, d_g_, inter);
    // down: d_moe_ += w * (down @ h)   — use d_xb2_ as temp then axpy
    gemv_half<<<H, 256>>>(ve.down.data, d_g_, d_xb2_, H, inter, 0.0f);
    axpy_kernel<<<grid(H, 256), 256>>>(d_moe_, d_xb2_, w, H);
    if (prefetch_ && layer + 1 < cfg_.n_layers && cfg_.layer_is_moe(layer + 1))
      experts_->prefetch(layer + 1, e);
  }
  if (d.has_shared) {
    gemv_half<<<inter, 256>>>(d.shared_gate.data, d_hnorm, d_g_, inter, d.shared_gate.cols, 0.0f);
    gemv_half<<<inter, 256>>>(d.shared_up.data, d_hnorm, d_u_, inter, d.shared_up.cols, 0.0f);
    silu_mul_kernel<<<grid(inter, 256), 256>>>(d_g_, d_u_, d_g_, inter);
    gemv_half<<<H, 256>>>(d.shared_down.data, d_g_, d_xb2_, H, inter, 0.0f);
    axpy_kernel<<<grid(H, 256), 256>>>(d_moe_, d_xb2_, 1.0f, H);
  }
}

void CudaEngine::forward(int64_t token, float* logits) {
  const int H = (int)cfg_.hidden_size;
  // embedding lookup: copy row `token` of embed_ (fp16) -> d_x_ (fp32)
  copy_half_row_to_float<<<grid(H, 256), 256>>>(embed_.data, d_x_, (long long)token * H, H);

  for (int64_t l = 0; l < cfg_.n_layers; ++l) {
    LayerDev& d = layers_[l];
    rmsnorm_kernel<<<1, 256>>>(d_x_, d.input_norm, d_xb_, H, (float)cfg_.rms_norm_eps);
    attention(l, d_xb_, d_xb2_);
    axpy_kernel<<<grid(H, 256), 256>>>(d_x_, d_xb2_, 1.0f, H);

    rmsnorm_kernel<<<1, 256>>>(d_x_, d.post_norm, d_xb_, H, (float)cfg_.rms_norm_eps);
    if (d.moe) moe_layer(l, d_xb_);
    else dense_layer(l, d_xb_);
    axpy_kernel<<<grid(H, 256), 256>>>(d_x_, d_moe_, 1.0f, H);
  }
  rmsnorm_kernel<<<1, 256>>>(d_x_, final_norm_, d_xb_, H, (float)cfg_.rms_norm_eps);
  gemv_half<<<lm_head_.rows, 256>>>(lm_head_.data, d_xb_, d_logits_, lm_head_.rows, lm_head_.cols, 0.0f);
  CK(cudaGetLastError());
  CK(cudaMemcpy(logits, d_logits_, sizeof(float) * cfg_.vocab_size, cudaMemcpyDeviceToHost));
  CK(cudaDeviceSynchronize());
  pos_++;
}

}  // namespace

std::unique_ptr<InferenceEngine> make_cuda_engine(const std::string& model_dir) {
  return std::make_unique<CudaEngine>(model_dir);
}

}  // namespace aga
