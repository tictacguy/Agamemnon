#include "aga/model.hpp"
#include <functional>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "aga/device.hpp"
#include "aga/log.hpp"
#include "aga/ops.hpp"
#include "aga/resource_plan.hpp"
#include "aga/threadpool.hpp"

namespace aga {

// Debug toggles to bisect the reconstructed Inkling ops on the real model:
//   AGA_NO_SCONV=1   skip the short convolutions
//   AGA_NO_QKNORM=1  skip QK-norm
//   AGA_POS=none|rope|relative|alibi  override the positional scheme
// Whichever one, when disabled, makes the output coherent is the wrong reconstruction.
static bool g_no_sconv = false, g_no_qknorm = false, g_norm_plus1 = false, g_dump = false;
static bool g_pilot = true;  // cross-layer router-pilot prefetch (AGA_NO_PILOT disables)
static std::string g_pos_override;
// Active-expert reduction: run fewer than the trained top-k routed experts per
// token, streaming fewer experts from disk (faster, at some quality cost).
//   AGA_TOPK=N  hard cap (e.g. 3 → ~20B active instead of ~40B)
//   AGA_TOPP=p  adaptive: keep the smallest set of top experts whose combined
//               gate weight reaches p (e.g. 0.9) — per-token, decode path.
// The combining softmax renormalizes over whatever is kept, so the gate stays a
// valid distribution. 0/unset => the trained k (no change). Measure with evaluate.
static int64_t g_topk = 0;
static double g_topp = 0.0;
static bool g_topk_on = false;  // fast path: skip effective_topk entirely when unset
// Research knobs for the reduced-k path (see Model::route). Off by default.
static bool g_order_weight = false;  // AGA_TOPK_ORDER=weight
static int64_t g_norm_k2 = 0;        // AGA_TOPK_NORM=k2
static void load_debug_flags() {
  g_no_sconv = std::getenv("AGA_NO_SCONV") != nullptr;
  g_no_qknorm = std::getenv("AGA_NO_QKNORM") != nullptr;
  g_norm_plus1 = std::getenv("AGA_NORM_PLUS1") != nullptr;  // RMSNorm as x*(1+w) (Gemma-style)
  g_dump = std::getenv("AGA_DUMP") != nullptr;              // dump per-layer activations (pos 0)
  g_pilot = std::getenv("AGA_NO_PILOT") == nullptr;
  if (const char* p = std::getenv("AGA_POS")) g_pos_override = p;
  if (const char* k = std::getenv("AGA_TOPK")) { long v = std::atol(k); if (v > 0) g_topk = v; }
  if (const char* p = std::getenv("AGA_TOPP")) { double v = std::atof(p); if (v > 0 && v < 1) g_topp = v; }
  g_topk_on = (g_topk > 0 || g_topp > 0.0);
  if (const char* o = std::getenv("AGA_TOPK_ORDER")) g_order_weight = std::string(o) == "weight";
  if (const char* n = std::getenv("AGA_TOPK_NORM")) { long v = std::atol(n); if (v > 0) g_norm_k2 = v; }
}

// logsigmoid, used both for the combining weights and the adaptive-k cutoff.
static inline float aga_logsig(float x) {
  return x >= 0 ? -std::log1p(std::exp(-x)) : x - std::log1p(std::exp(x));
}
// Decide how many of the top-k routed experts (idx, in the order Model::route
// lists them) to actually run. `logit(i)` returns the raw router logit of the i-th kept
// expert. Returns keff in [1, k].
static int64_t effective_topk(int64_t k, const std::function<float(int64_t)>& logit) {
  if (g_topk > 0) return std::max<int64_t>(1, std::min<int64_t>(k, g_topk));
  if (g_topp > 0.0) {
    std::vector<double> w(k); double mx = -1e30;
    for (int64_t i = 0; i < k; ++i) { w[i] = aga_logsig(logit(i)); if (w[i] > mx) mx = w[i]; }
    double Z = 0.0; for (auto& v : w) { v = std::exp(v - mx); Z += v; }
    double cum = 0.0;
    for (int64_t i = 0; i < k; ++i) { cum += w[i] / Z; if (cum >= g_topp) return i + 1; }
  }
  return k;
}

void Model::set_active_reduction(int64_t topk, double topp) {
  g_topk = topk > 0 ? topk : 0;
  g_topp = (topp > 0.0 && topp < 1.0) ? topp : 0.0;
  g_topk_on = (g_topk > 0 || g_topp > 0.0);
}

// Activation dump for cross-checking against a reference implementation.
static void dump_vec(const char* tag, const float* v, int64_t n) {
  double s = 0, s2 = 0;
  for (int64_t i = 0; i < n; ++i) { s += v[i]; s2 += (double)v[i] * v[i]; }
  double mean = s / n, var = s2 / n - mean * mean;
  std::fprintf(stderr, "[dump] %-14s mean=%+.5f std=%.5f  v[0..4]=% .5f % .5f % .5f % .5f % .5f\n",
               tag, mean, std::sqrt(var < 0 ? 0 : var), v[0], v[1], v[2], v[3], v[4]);
}

// ---------------------------------------------------------------------------
// SequenceState
// ---------------------------------------------------------------------------
SequenceState::SequenceState(const ModelConfig& cfg, int64_t max_context)
    : cfg_(&cfg), max_ctx_(max_context) {
  const int64_t hidden = cfg.hidden_size;
  const int64_t q_dim = cfg.q_dim();
  const int64_t inter = std::max<int64_t>(cfg.moe_intermediate, cfg.dense_intermediate);

  int64_t max_kv = 0;
  kv_dims_.resize(cfg.n_layers);
  for (int64_t l = 0; l < cfg.n_layers; ++l) {
    kv_dims_[l] = cfg.kv_heads_for(l) * cfg.head_dim;
    max_kv = std::max(max_kv, kv_dims_[l]);
  }
  k_cache_.resize(cfg.n_layers);
  v_cache_.resize(cfg.n_layers);
  for (int64_t l = 0; l < cfg.n_layers; ++l) {
    k_cache_[l].assign(max_context * kv_dims_[l], 0.0f);
    v_cache_[l].assign(max_context * kv_dims_[l], 0.0f);
  }

  x_.assign(hidden, 0.0f); xb_.assign(hidden, 0.0f); xb2_.assign(hidden, 0.0f);
  q_.assign(q_dim, 0.0f); k_.assign(max_kv, 0.0f); v_.assign(max_kv, 0.0f);
  att_.assign(q_dim, 0.0f); moe_.assign(hidden, 0.0f);
  ffn_g_.assign(inter, 0.0f); ffn_u_.assign(inter, 0.0f);
  // router emits n_routed + n_shared logits (gate.weight rows).
  router_logits_.assign(std::max<int64_t>(1, cfg.n_routed_experts + cfg.n_shared_experts), 0.0f);
  rel_q_.assign(cfg.n_heads * std::max<int64_t>(1, cfg.d_rel), 0.0f);
  const int64_t kt = cfg.n_active_experts + cfg.n_shared_experts;
  expert_h_.assign(kt * std::max<int64_t>(1, cfg.moe_intermediate), 0.0f);
  expert_out_.assign(kt * hidden, 0.0f);
  shared_out_.assign(hidden, 0.0f);

  if (cfg.use_sconv && cfg.sconv_kernel > 1) {
    const int64_t K1 = cfg.sconv_kernel - 1;
    conv_attn_.assign(cfg.n_layers, std::vector<float>(K1 * hidden, 0.0f));
    conv_mlp_.assign(cfg.n_layers, std::vector<float>(K1 * hidden, 0.0f));
    conv_k_.resize(cfg.n_layers);
    conv_v_.resize(cfg.n_layers);
    for (int64_t l = 0; l < cfg.n_layers; ++l) {
      conv_k_[l].assign(K1 * kv_dims_[l], 0.0f);
      conv_v_[l].assign(K1 * kv_dims_[l], 0.0f);
    }
  }
  route_hist_.assign(cfg.n_layers, {});
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
static void dequant_1d(const WeightRef& w, std::vector<float>& out) {
  out.resize(w.rows);
  for (int64_t i = 0; i < w.rows; ++i) dequant_row(w, i, &out[i]);
}

// Dequantize a norm weight, applying the (1 + w) convention when requested
// (AGA_NORM_PLUS1) — some architectures store RMSNorm gains centered at 0.
static void dequant_norm(const WeightRef& w, std::vector<float>& out) {
  dequant_1d(w, out);
  if (g_norm_plus1) for (float& v : out) v += 1.0f;
}

// Split a fused gate+up weight [2*inter, cols] into gate [inter, cols] and
// up [inter, cols] (no copy). inter is derived from the tensor's row count.
// Causal depthwise short convolution over the sequence (Inkling `*_sconv`).
// weight [dim, K] per channel; `hist` holds the previous K-1 inputs (oldest
// first) and is updated in place. out may not alias in.
static void sconv_apply(std::vector<float>& hist, int K, int64_t dim,
                        const WeightRef& w, const float* in, float* out) {
  std::vector<float> wr(K);
  for (int64_t c = 0; c < dim; ++c) {
    dequant_row(w, c, wr.data());  // K taps for channel c (w[K-1]=current, w[0]=oldest)
    float acc = wr[K - 1] * in[c];
    for (int i = 0; i < K - 1; ++i) acc += wr[i] * hist[(size_t)i * dim + c];
    out[c] = in[c] + acc;  // InklingShortConvolution adds the input back (residual)
  }
  for (int i = 0; i < K - 2; ++i)
    for (int64_t c = 0; c < dim; ++c) hist[(size_t)i * dim + c] = hist[(size_t)(i + 1) * dim + c];
  if (K >= 2) for (int64_t c = 0; c < dim; ++c) hist[(size_t)(K - 2) * dim + c] = in[c];
}

// Per-head RMSNorm applied to a [n_heads, head_dim] block (Inkling QK-norm).
static void qk_norm(float* vec, int64_t n_heads, int64_t head_dim,
                    const std::vector<float>& w, double eps) {
  for (int64_t h = 0; h < n_heads; ++h)
    rmsnorm(vec + h * head_dim, vec + h * head_dim, w.data(), head_dim, eps);
}

// Slice one expert (index e) out of a pair of fused tensors [E, 2*inter, hidden]
// (gate+up) and [E, hidden, inter] (down), honoring int4/int8 quantization with
// per-expert scales/zeros. Shared by routed and shared experts.
// `interleaved` selects the fused gate/up layout: block ([gate...|up...], the
// routed-expert chunk(2) convention) vs interleaved (row 2i=gate[i],
// 2i+1=up[i], the separate gate_proj/up_proj convention used by the dense MLP
// and the shared experts). Interleaved uses row_stride=2 with `up` starting one
// (data + scale) row in.
static ExpertHandle slice_fused(const SafeTensors& st, const std::string& w13n,
                                const std::string& w2n, int64_t e,
                                int64_t inter, int64_t hidden, bool interleaved = false) {
  ExpertHandle h;
  const SafeTensors::View* w13 = st.find(w13n);
  const SafeTensors::View* w2 = st.find(w2n);
  if (!w13 || !w2) return h;
  const DType qt = st.expert_quant_dtype();
  if (qt == DType::Unknown) {
    const DType dt = w13->dtype;
    const int bits = dtype_bits(dt);
    const uint8_t* w13b = w13->data + (2 * inter * hidden * e * bits) / 8;
    const uint8_t* w2b = w2->data + (hidden * inter * e * bits) / 8;
    const int64_t up_row_off = interleaved ? (hidden * bits) / 8 : (inter * hidden * bits) / 8;
    const int64_t rs = interleaved ? 2 : 1;
    h.gate = {w13b, nullptr, nullptr, inter, hidden, 0, dt, rs};
    h.up = {w13b + up_row_off, nullptr, nullptr, inter, hidden, 0, dt, rs};
    h.down = {w2b, nullptr, nullptr, hidden, inter, 0, w2->dtype, 1};
    return h;
  }
  const int gs = st.expert_group_size();
  const int bits = dtype_bits(qt);
  const bool grouped = (qt == DType::I4 || qt == DType::NF4 || qt == DType::I2 || qt == DType::VQ2);
  const SafeTensors::View* w13s = st.find(w13n + ".scale");
  const SafeTensors::View* w2s = st.find(w2n + ".scale");
  const SafeTensors::View* w13z = st.find(w13n + ".zero");
  const SafeTensors::View* w2z = st.find(w2n + ".zero");
  if (!w13s || !w2s) return h;
  const int64_t ng13 = grouped ? (hidden + gs - 1) / gs : 1;
  const int64_t ng2 = grouped ? (inter + gs - 1) / gs : 1;
  const uint8_t* w13b = w13->data + (2 * inter * hidden * e * bits) / 8;
  const uint8_t* w2b = w2->data + (hidden * inter * e * bits) / 8;
  const float* w13sc = reinterpret_cast<const float*>(w13s->data) + e * 2 * inter * ng13;
  const float* w2sc = reinterpret_cast<const float*>(w2s->data) + e * hidden * ng2;
  const float* w13ze = w13z ? reinterpret_cast<const float*>(w13z->data) + e * 2 * inter * ng13 : nullptr;
  const float* w2ze = w2z ? reinterpret_cast<const float*>(w2z->data) + e * hidden * ng2 : nullptr;
  const int g = grouped ? gs : 0;
  const int64_t up_row_off = interleaved ? (hidden * bits) / 8 : (inter * hidden * bits) / 8;
  const int64_t up_sc_off = interleaved ? ng13 : inter * ng13;  // one scale-row vs one block
  const int64_t rs = interleaved ? 2 : 1;
  h.gate = {w13b, w13sc, w13ze, inter, hidden, g, qt, rs};
  h.up = {w13b + up_row_off, w13sc + up_sc_off,
          w13ze ? w13ze + up_sc_off : nullptr, inter, hidden, g, qt, rs};
  h.down = {w2b, w2sc, w2ze, hidden, inter, g, qt, 1};
  if (qt == DType::I2 || qt == DType::VQ2) {  // per-expert codebook (4 or 256*4 floats)
    const int64_t ncb = qt == DType::VQ2 ? 256 * 4 : 4;
    if (const SafeTensors::View* cb = st.find(w13n + ".codebook")) {
      const float* c = reinterpret_cast<const float*>(cb->data) + e * ncb;
      h.gate.codebook = c; h.up.codebook = c;
    }
    if (const SafeTensors::View* cb = st.find(w2n + ".codebook"))
      h.down.codebook = reinterpret_cast<const float*>(cb->data) + e * ncb;
  }
  return h;
}

// Inkling's dense `mlp.w13_dn` fuses gate/up INTERLEAVED by output row
// (row 2i = gate[i], row 2i+1 = up[i]) -- transformers de-interleaves it into
// separate gate_proj/up_proj at load. We represent that with row_stride=2 so
// linear() reads the even rows for gate and the odd rows for up (verified
// against the real model: gate[i] == w13[2i], up[i] == w13[2i+1]).
static void split_gate_up(const WeightRef& w13, WeightRef& gate, WeightRef& up) {
  const int64_t inter = w13.rows / 2;
  const int bits = dtype_bits(w13.dtype);
  gate = w13; gate.rows = inter; gate.row_stride = 2;
  up = w13; up.rows = inter; up.row_stride = 2;
  up.data = w13.data + (w13.cols * bits) / 8;  // start at row 1 (first up channel)
}

std::string Model::layer_name(int64_t layer, const char* suffix) const {
  char b[128];
  std::snprintf(b, sizeof(b), "model.llm.layers.%lld.%s", (long long)layer, suffix);
  return b;
}

WeightRef Model::stw(const std::string& name) const {
  WeightRef w = st_.weight(name);
  if (!w.valid()) throw std::runtime_error("missing tensor: " + name);
  return w;
}

WeightRef Model::attn_w(int64_t layer, const char* which) const {
  // Accept both standard (q_proj) and Inkling (wq_du) names.
  const char* std_suf = which[0] == 'q' ? "attn.q_proj.weight"
                        : which[0] == 'k' ? "attn.k_proj.weight"
                        : which[0] == 'v' ? "attn.v_proj.weight" : "attn.o_proj.weight";
  const char* ink_suf = which[0] == 'q' ? "attn.wq_du.weight"
                        : which[0] == 'k' ? "attn.wk_dv.weight"
                        : which[0] == 'v' ? "attn.wv_dv.weight" : "attn.wo_ud.weight";
  std::string a = layer_name(layer, std_suf);
  if (st_.has(a)) return stw(a);
  return stw(layer_name(layer, ink_suf));
}

void Model::validate_weights() const {
  const ModelConfig& cfg = cfg_;
  const int64_t H = cfg.hidden_size, q_dim = cfg.n_heads * cfg.head_dim;
  auto fail = [](const std::string& name, const std::string& why) {
    throw std::runtime_error("tensor " + name + ": " + why);
  };
  // 2-D view as used by linear()/dequant_row(): rows = shape[0], cols = rest.
  auto expect = [&](const std::string& name, int64_t rows, int64_t cols) {
    const SafeTensors::View* v = st_.find(name);
    if (!v) fail(name, "missing");
    if (v->dtype != DType::F32 && v->dtype != DType::F16 && v->dtype != DType::BF16 &&
        v->dtype != DType::F8_E4M3)
      fail(name, "dense weights must be F32, F16, BF16 or F8_E4M3");
    const WeightRef w = st_.weight(name);
    if (w.rows != rows || w.cols != cols)
      fail(name, "shape [" + std::to_string(w.rows) + ", " + std::to_string(w.cols) +
                 "], expected [" + std::to_string(rows) + ", " + std::to_string(cols) + "]");
  };
  auto expect_vec = [&](const std::string& name, int64_t n) { expect(name, n, 1); };
  auto expect_min = [&](const std::string& name, int64_t n) {
    const SafeTensors::View* v = st_.find(name);
    if (v && v->numel < n) fail(name, "needs at least " + std::to_string(n) + " values");
  };

  expect(embed_name_, cfg.vocab_size, H);
  if (!tied_lm_head_) expect(lm_head_name_, cfg.vocab_size, H);
  expect_vec(final_norm_name_, H);
  if (st_.has(embed_norm_name_)) expect_vec(embed_norm_name_, H);

  const bool sconv = cfg.use_sconv && cfg.sconv_kernel > 1;
  for (int64_t l = 0; l < cfg.n_layers; ++l) {
    const int64_t kv = cfg.kv_heads_for(l) * cfg.head_dim;
    auto has = [&](const char* suffix) { return st_.has(layer_name(l, suffix)); };
    auto name = [&](const char* std_suf, const char* ink_suf) {
      return has(std_suf) ? layer_name(l, std_suf) : layer_name(l, ink_suf);
    };
    expect_vec(layer_name(l, "attn_norm.weight"), H);
    expect_vec(layer_name(l, "mlp_norm.weight"), H);
    expect(name("attn.q_proj.weight", "attn.wq_du.weight"), q_dim, H);
    expect(name("attn.k_proj.weight", "attn.wk_dv.weight"), kv, H);
    expect(name("attn.v_proj.weight", "attn.wv_dv.weight"), kv, H);
    expect(name("attn.o_proj.weight", "attn.wo_ud.weight"), H, q_dim);
    if (has("attn.q_norm.weight")) expect_vec(layer_name(l, "attn.q_norm.weight"), cfg.head_dim);
    if (has("attn.k_norm.weight")) expect_vec(layer_name(l, "attn.k_norm.weight"), cfg.head_dim);
    if (sconv) {
      for (const char* s : {"attn.k_sconv.weight", "attn.v_sconv.weight"})
        if (has(s)) expect(layer_name(l, s), kv, cfg.sconv_kernel);
      for (const char* s : {"attn_sconv.weight", "mlp_sconv.weight"})
        if (has(s)) expect(layer_name(l, s), H, cfg.sconv_kernel);
    }
    if (has("attn.wr_du.weight") && has("attn.rel_logits_proj.proj")) {
      // rel_q_ holds n_heads * max(1, d_rel) values; the proj is [d_rel, span].
      const int64_t d_rel = std::max<int64_t>(1, cfg.d_rel);
      expect(layer_name(l, "attn.wr_du.weight"), cfg.n_heads * d_rel, H);
      const WeightRef proj = st_.weight(layer_name(l, "attn.rel_logits_proj.proj"));
      expect(layer_name(l, "attn.rel_logits_proj.proj"), d_rel, std::max<int64_t>(1, proj.cols));
    }
    if (cfg.layer_is_moe(l)) {
      expect(layer_name(l, "mlp.gate.weight"), cfg.n_routed_experts + cfg.n_shared_experts, H);
      expect_min(layer_name(l, "mlp.gate.global_scale"), 1);
      const std::string sw13 = layer_name(l, "mlp.shared_experts.shared_w13_weight");
      const std::string sw2 = layer_name(l, "mlp.shared_experts.shared_w2_weight");
      if (cfg.n_shared_experts > 0 && st_.has(sw13) && st_.has(sw2)) {
        const std::string err = check_fused_experts(
            st_, sw13, sw2, cfg.n_shared_experts, st_.expert_quant_dtype(),
            st_.expert_group_size(), cfg.moe_intermediate, H, /*allow_fse=*/false);
        if (!err.empty()) throw std::runtime_error("layer " + std::to_string(l) + " shared experts: " + err);
      }
    } else {
      const std::string w13 = layer_name(l, "mlp.w13_dn.weight");
      const WeightRef g = st_.weight(w13);
      if (!g.valid() || g.rows % 2 != 0) fail(w13, "missing or odd number of rows");
      expect(w13, g.rows, H);
      expect(layer_name(l, "mlp.w2_md.weight"), H, g.rows / 2);
      expect_min(layer_name(l, "mlp.global_scale"), 1);
    }
  }
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------
std::unique_ptr<Model> Model::load(const std::string& model_dir) {
  auto m = std::unique_ptr<Model>(new Model());
  m->dir_ = model_dir;
  load_debug_flags();
  if (g_no_sconv || g_no_qknorm || !g_pos_override.empty())
    AGA_INFO("debug toggles: no_sconv=%d no_qknorm=%d pos_override='%s'",
             g_no_sconv, g_no_qknorm, g_pos_override.c_str());
  if (!m->st_.open_dir(model_dir)) throw std::runtime_error("safetensors: " + m->st_.error());
  m->cfg_ = ModelConfig::from_hf_config(model_dir);
  const ModelConfig& cfg = m->cfg_;

  AGA_INFO("loading '%s' natively: %lld layers, %lld experts (top-%lld), hidden=%lld, positional=%s",
           cfg.name.c_str(), (long long)cfg.n_layers, (long long)cfg.n_routed_experts,
           (long long)cfg.n_active_experts, (long long)cfg.hidden_size, cfg.positional.c_str());

  m->embed_name_ = "model.llm.embed.weight";
  m->final_norm_name_ = "model.llm.norm.weight";
  m->embed_norm_name_ = "model.llm.embed_norm.weight";
  m->lm_head_name_ = "model.llm.unembed.weight";
  if (!m->st_.has(m->embed_name_)) throw std::runtime_error("missing " + m->embed_name_);
  if (!m->st_.has(m->lm_head_name_)) { m->lm_head_name_ = m->embed_name_; m->tied_lm_head_ = true; }

  m->validate_weights();
  m->experts_ = std::make_unique<ExpertManager>(&m->st_, cfg);

  // FSE experts live in decoded slabs (reused buffers) — pointers aren't stable,
  // so the pointer-keyed GPU MoE cache can't be used. Force the CPU path.
  if (m->st_.experts_fse()) {
    setenv("AGA_GPU", "0", 1);
    AGA_INFO("fse: routed experts rANS-compressed; GPU offload disabled (CPU decode path)");
  }

  // Adapt to the host and tell the user the plan (cache sizing, I/O vs compute,
  // whether int4 would help).
  ResourcePlan plan = plan_resources(cfg, detect_topology(), m->st_.total_bytes(),
                                     m->st_.expert_quant_dtype());
  for (const std::string& line : plan.report()) AGA_INFO("%s", line.c_str());
  return m;
}

// ---------------------------------------------------------------------------
// Attention (GQA + RoPE/ALiBi, per-layer KV heads, sliding-window)
// ---------------------------------------------------------------------------
static float alibi_slope(int64_t head, int64_t n_heads) {
  auto ratio = [](int64_t n) { return std::pow(2.0, -std::pow(2.0, -(std::log2((double)n) - 3.0))); };
  int64_t closest = 1; while (closest * 2 <= n_heads) closest *= 2;
  double base = ratio(closest);
  if (head < closest) return (float)std::pow(base, head + 1);
  return (float)std::pow(ratio(2 * closest), 2 * (head - closest) + 1);
}

void Model::attention(SequenceState& seq, int64_t layer, const float* h_norm, float* out) {
  const ModelConfig& cfg = cfg_;
  const int64_t head_dim = cfg.head_dim, n_heads = cfg.n_heads;
  const int64_t n_kv = cfg.kv_heads_for(layer);
  const int64_t kv_dim = n_kv * head_dim;
  const int64_t group = n_heads / n_kv;
  const int64_t pos = seq.pos_;

  linear(attn_w(layer, "q"), h_norm, seq.q_.data());
  linear(attn_w(layer, "k"), h_norm, seq.k_.data());
  linear(attn_w(layer, "v"), h_norm, seq.v_.data());

  const std::string& pos_mode = g_pos_override.empty() ? cfg.positional : g_pos_override;

  // Short-conv on K and V (Inkling attn.k_sconv / attn.v_sconv): causal
  // depthwise conv over the sequence, applied after projection.
  const int sK = (int)cfg.sconv_kernel;
  if (cfg.use_sconv && !g_no_sconv && sK > 1) {
    std::string ks = layer_name(layer, "attn.k_sconv.weight");
    std::string vs = layer_name(layer, "attn.v_sconv.weight");
    std::vector<float> tmp(kv_dim);
    if (st_.has(ks)) { sconv_apply(seq.conv_k_[layer], sK, kv_dim, stw(ks), seq.k_.data(), tmp.data()); std::copy(tmp.begin(), tmp.end(), seq.k_.begin()); }
    if (st_.has(vs)) { sconv_apply(seq.conv_v_[layer], sK, kv_dim, stw(vs), seq.v_.data(), tmp.data()); std::copy(tmp.begin(), tmp.end(), seq.v_.begin()); }
  }

  // QK-norm: per-head RMSNorm on q and k (Inkling attn.q_norm / attn.k_norm).
  std::string qn = layer_name(layer, "attn.q_norm.weight");
  std::string kn = layer_name(layer, "attn.k_norm.weight");
  if (!g_no_qknorm && st_.has(qn)) { std::vector<float> w; dequant_norm(stw(qn), w); qk_norm(seq.q_.data(), n_heads, head_dim, w, cfg.rms_norm_eps); }
  if (!g_no_qknorm && st_.has(kn)) { std::vector<float> w; dequant_norm(stw(kn), w); qk_norm(seq.k_.data(), n_kv, head_dim, w, cfg.rms_norm_eps); }

  if (pos_mode == "rope") {
    rope_apply(seq.q_.data(), n_heads, head_dim, pos, cfg.rope_theta);
    rope_apply(seq.k_.data(), n_kv, head_dim, pos, cfg.rope_theta);
  }

  // Relative positional attention (Inkling): a content-dependent, per-head bias
  // over relative distance. rel_q = wr_du @ h  ->  [n_heads, d_rel]; the shared
  // proj [d_rel, span] turns it into rel_logits[h][distance]. span = the layer's
  // attention span (sliding_window for local layers, rel_extent for global).
  std::vector<float> rel;  // [n_heads * span]
  int64_t span = 0;
  if (pos_mode == "relative") {
    std::string wr_name = layer_name(layer, "attn.wr_du.weight");
    std::string rp_name = layer_name(layer, "attn.rel_logits_proj.proj");
    if (st_.has(wr_name) && st_.has(rp_name)) {
      WeightRef wr = stw(wr_name);           // [n_heads*d_rel, hidden]
      const int64_t d_rel = wr.rows / n_heads;
      linear(wr, h_norm, seq.rel_q_.data());  // [n_heads*d_rel]
      WeightRef proj = stw(rp_name);          // [d_rel, span]
      span = proj.cols;
      std::vector<float> pj(d_rel * span);
      for (int64_t r = 0; r < d_rel; ++r) dequant_row(proj, r, &pj[r * span]);
      rel.assign(n_heads * span, 0.0f);
      for (int64_t h = 0; h < n_heads; ++h)
        for (int64_t j = 0; j < span; ++j) {
          float acc = 0.0f;
          for (int64_t r = 0; r < d_rel; ++r) acc += seq.rel_q_[h * d_rel + r] * pj[r * span + j];
          rel[h * span + j] = acc;
        }
    }
  }

  float* krow = seq.k_cache_[layer].data() + pos * kv_dim;
  float* vrow = seq.v_cache_[layer].data() + pos * kv_dim;
  std::copy(seq.k_.begin(), seq.k_.begin() + kv_dim, krow);
  std::copy(seq.v_.begin(), seq.v_.begin() + kv_dim, vrow);

  // Inkling scales by 1/head_dim (not 1/sqrt): QK-norm makes q,k unit-RMS so the
  // dot grows ~head_dim, and 1/head_dim normalizes it. Using 1/sqrt saturates
  // the softmax and collapses attention.
  float scale = 1.0f / (float)head_dim;
  const int64_t start = cfg.layer_is_sliding(layer)
                            ? std::max<int64_t>(0, pos - cfg.sliding_window + 1) : 0;
  const int64_t T = pos + 1;
  // Length-dependent attention log-scaling (Inkling log_scaling_*): grows the
  // logit scale for contexts beyond n_floor to preserve sharpness at ~1M tokens.
  if (cfg.log_scaling_n_floor > 0 && T > cfg.log_scaling_n_floor)
    scale *= 1.0f + (float)(cfg.log_scaling_alpha * std::log((double)T / cfg.log_scaling_n_floor));

  parallel_for((size_t)n_heads, [&](size_t hb, size_t he) {
    std::vector<float> scores(T);
    for (size_t h = hb; h < he; ++h) {
      const int64_t kvh = (int64_t)h / group;
      const float* q = seq.q_.data() + h * head_dim;
      const float slope = alibi_slope((int64_t)h, n_heads);
      const float* relh = (span > 0) ? &rel[h * span] : nullptr;
      for (int64_t t = start; t < T; ++t) {
        const float* k = seq.k_cache_[layer].data() + t * kv_dim + kvh * head_dim;
        float s = dot(q, k, head_dim) * scale;
        if (relh) { int64_t d = pos - t; if (d < span) s += relh[d]; }  // relative bias, 0 beyond rel_extent
        else if (pos_mode == "alibi") s += slope * (float)(-(pos - t));
        scores[t] = s;
      }
      softmax(scores.data() + start, T - start);
      float* o = seq.att_.data() + h * head_dim;
      for (int64_t d = 0; d < head_dim; ++d) o[d] = 0.0f;
      for (int64_t t = start; t < T; ++t) {
        const float* v = seq.v_cache_[layer].data() + t * kv_dim + kvh * head_dim;
        const float w = scores[t];
        for (int64_t d = 0; d < head_dim; ++d) o[d] += w * v[d];
      }
    }
  });

  linear(attn_w(layer, "o"), seq.att_.data(), out);
}

void Model::enable_imatrix() {
  collect_imatrix_ = true;
  imatrix_.assign(cfg_.n_layers, std::vector<double>(cfg_.hidden_size, 0.0));
}

void Model::dump_imatrix(const std::string& path) const {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return;
  std::fprintf(f, "{\"hidden\":%lld,\"layers\":{", (long long)cfg_.hidden_size);
  bool first = true;
  for (int64_t l = 0; l < (int64_t)imatrix_.size(); ++l) {
    // only MoE layers carry routed experts worth an imatrix
    if (!cfg_.layer_is_moe(l)) continue;
    std::fprintf(f, "%s\"%lld\":[", first ? "" : ",", (long long)l);
    first = false;
    for (int64_t c = 0; c < cfg_.hidden_size; ++c)
      std::fprintf(f, "%s%.6g", c ? "," : "", imatrix_[l][c]);
    std::fprintf(f, "]");
  }
  std::fprintf(f, "}}\n");
  std::fclose(f);
}

// The routing decision for one token at one MoE layer, shared by decode, the
// batched prefill/verify pass and the pilot prefetcher so they always agree.
// Selection ranks experts by `sel` (sigmoid + aux-loss-free bias); combining
// weights are a softmax over logsigmoid of the RAW logits of the selected routed
// experts plus the shared experts, times `scale` (route_scale * global_scale).
// Returns the routed experts to run and, if `with_weights`, their weights
// followed by the shared experts' weights.
//
// Two research knobs change only the reduced-k path (AGA_TOPK / AGA_TOPP), and
// are off by default:
//   AGA_TOPK_ORDER=weight  when dropping experts, drop the smallest combining
//                          weights instead of the smallest selection scores;
//   AGA_TOPK_NORM=k2       normalize by the mass of the top-k2 experts (by
//                          selection score, k2 >= k) instead of only the kept
//                          ones, so what is kept keeps the weight it has at full
//                          k (arXiv 2609.04575 for the k2 idea).
Model::Route Model::route(const float* logits, const std::vector<float>& sel, float scale,
                          bool with_weights) const {
  const int64_t n_exp = cfg_.n_routed_experts, k = cfg_.n_active_experts;
  const int64_t n_shared = cfg_.n_shared_experts;
  const int64_t k2 = (g_topk_on && g_norm_k2 > 0)
                         ? std::min<int64_t>(n_exp, std::max<int64_t>(k, g_norm_k2)) : 0;
  std::vector<int64_t> idx(n_exp);
  for (int64_t i = 0; i < n_exp; ++i) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + std::max(k, k2), idx.end(),
                    [&](int64_t a, int64_t b) { return sel[a] > sel[b]; });
  if (g_topk_on && g_order_weight)  // same top-k set, ranked by combining weight
    std::stable_sort(idx.begin(), idx.begin() + k,
                     [&](int64_t a, int64_t b) { return logits[a] > logits[b]; });
  // Optionally run fewer experts (AGA_TOPK / AGA_TOPP), streaming fewer per token.
  const int64_t kr = g_topk_on ? effective_topk(k, [&](int64_t i) { return logits[idx[i]]; }) : k;

  Route r;
  r.idx.assign(idx.begin(), idx.begin() + kr);
  if (!with_weights) return r;
  std::vector<float> lp;
  lp.reserve(kr + n_shared);
  for (int64_t i = 0; i < kr; ++i) lp.push_back(aga_logsig(logits[idx[i]]));
  for (int64_t j = 0; j < n_shared; ++j) lp.push_back(aga_logsig(logits[n_exp + j]));
  std::vector<float> extra;  // top-k2 experts that do not run, normalization only
  for (int64_t i = kr; i < k2; ++i) extra.push_back(aga_logsig(logits[idx[i]]));
  float mx = *std::max_element(lp.begin(), lp.end());
  for (float v : extra) mx = std::max(mx, v);
  double Z = 0.0;
  for (float v : lp) Z += std::exp(v - mx);
  for (float v : extra) Z += std::exp(v - mx);
  r.w.resize(lp.size());
  for (size_t i = 0; i < lp.size(); ++i) r.w[i] = (float)(std::exp(lp[i] - mx) / Z) * scale;
  return r;
}

bool Model::enable_route_trace(const std::string& path) {
  trace_.reset(std::fopen(path.c_str(), "w"));
  pilot_pred_.assign(cfg_.n_layers, {});
  return trace_ != nullptr;
}

// One JSON line: position, layer, batched (prefill/verify) or single-token
// decode, how many routed experts ran (kr), the top kTrace experts by selection
// score with their raw logits, the shared-expert logits, the experts that ran
// (in weight order) and the pilot's guess.
void Model::trace_route(int64_t pos, int64_t layer, bool batched, const float* logits,
                        const std::vector<float>& sel, const std::vector<int64_t>& run) {
  const int64_t kr = (int64_t)run.size();
  constexpr int64_t kTrace = 16;
  const int64_t n_exp = cfg_.n_routed_experts, top = std::min(kTrace, n_exp);
  std::vector<int64_t> idx(n_exp);
  for (int64_t i = 0; i < n_exp; ++i) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + top, idx.end(),
                    [&](int64_t a, int64_t b) { return sel[a] > sel[b]; });
  std::FILE* f = trace_.get();
  std::fprintf(f, "{\"pos\":%lld,\"l\":%lld,\"b\":%d,\"kr\":%lld,\"top\":[",
               (long long)pos, (long long)layer, batched ? 1 : 0, (long long)kr);
  for (int64_t i = 0; i < top; ++i) std::fprintf(f, "%s%lld", i ? "," : "", (long long)idx[i]);
  std::fprintf(f, "],\"lg\":[");
  for (int64_t i = 0; i < top; ++i) std::fprintf(f, "%s%.5g", i ? "," : "", logits[idx[i]]);
  std::fprintf(f, "],\"sh\":[");
  for (int64_t j = 0; j < cfg_.n_shared_experts; ++j)
    std::fprintf(f, "%s%.5g", j ? "," : "", logits[n_exp + j]);
  std::fprintf(f, "],\"run\":[");
  for (int64_t i = 0; i < kr; ++i) std::fprintf(f, "%s%lld", i ? "," : "", (long long)run[i]);
  std::fprintf(f, "],\"pilot\":[");
  auto& pg = pilot_pred_[layer];
  for (size_t i = 0; i < pg.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", pg[i]);
  std::fprintf(f, "]}\n");
  std::fflush(f);  // keep the trace usable if a long run is interrupted
  pg.clear();
}

// ---------------------------------------------------------------------------
// MoE (sigmoid/softmax gate + selection bias + shared experts, fused-expert stream)
// ---------------------------------------------------------------------------
void Model::moe_layer(SequenceState& seq, int64_t layer, const float* h_norm, float* out) {
  const ModelConfig& cfg = cfg_;
  if (collect_imatrix_) {  // activation-energy per input column (gate/up input)
    auto& row = imatrix_[layer];
    for (int64_t c = 0; c < cfg.hidden_size; ++c) row[c] += (double)h_norm[c] * h_norm[c];
  }
  const int64_t n_exp = cfg.n_routed_experts;

  const int64_t n_shared = cfg.n_shared_experts;
  float* logits = seq.router_logits_.data();
  linear(stw(layer_name(layer, "mlp.gate.weight")), h_norm, logits);  // n_exp + n_shared raw logits

  float gscale = 1.0f;
  { std::string gsn = layer_name(layer, "mlp.gate.global_scale");
    if (cfg.use_global_scale && st_.has(gsn)) dequant_row(stw(gsn), 0, &gscale); }

  // Selection scores: sigmoid(routed logit) + aux-loss-free correction bias.
  std::vector<float> sel(n_exp);
  for (int64_t e = 0; e < n_exp; ++e) sel[e] = 1.0f / (1.0f + std::exp(-logits[e]));
  { std::string bn = layer_name(layer, "mlp.gate.bias");
    if (cfg.router_has_bias && st_.has(bn)) {
      std::vector<float> bias; dequant_1d(stw(bn), bias);
      for (int64_t e = 0; e < n_exp && e < (int64_t)bias.size(); ++e) sel[e] += bias[e];
    } }
  const Route rt = route(logits, sel, (float)cfg.routed_scaling * gscale, /*with_weights=*/true);
  const std::vector<int64_t>& idx = rt.idx;
  const std::vector<float>& wts = rt.w;      // routed (kr) then shared
  const int64_t kr = (int64_t)idx.size();  // routed experts actually run this token
  if (trace_) trace_route(seq.pos_, layer, /*batched=*/false, logits, sel, idx);

  // The moment the router picks, kick the async load of this token's routed
  // experts so their I/O overlaps the shared-expert compute below.
  if (prefetch_enabled_) for (int64_t e : idx) experts_->prefetch(layer, e);

  const int64_t inter = cfg.moe_intermediate, hidden = cfg.hidden_size;

  // Shared experts first — always resident, so computing them here overlaps the
  // background load of the routed experts kicked off above.
  std::string sw13n = layer_name(layer, "mlp.shared_experts.shared_w13_weight");
  std::string sw2n = layer_name(layer, "mlp.shared_experts.shared_w2_weight");
  bool have_shared = false;
  if (n_shared > 0 && st_.has(sw13n) && st_.has(sw2n)) {
    std::vector<WeightRef> sg, su, sd; std::vector<float> sw;
    for (int64_t j = 0; j < n_shared; ++j) {
      ExpertHandle sh = slice_fused(st_, sw13n, sw2n, j, inter, hidden, /*interleaved=*/true);
      if (!sh.valid()) break;
      sg.push_back(sh.gate); su.push_back(sh.up); sd.push_back(sh.down); sw.push_back(wts[kr + j]);
    }
    if (!sg.empty()) {
      have_shared = true;
      moe_experts(sg.data(), su.data(), sd.data(), sw.data(), (int)sg.size(), h_norm,
                  seq.shared_out_.data(), inter, hidden, seq.expert_h_.data(), seq.expert_out_.data());
    }
  }

  // Routed experts (now warmed by the overlapped prefetch), into `out`.
  std::vector<WeightRef> g_w, u_w, d_w;
  std::vector<float> w_w;
  g_w.reserve(kr);
  for (int64_t i = 0; i < kr; ++i) {
    ExpertHandle h = experts_->acquire(layer, idx[i]);
    if (!h.valid()) throw std::runtime_error("expert acquire failed");
    g_w.push_back(h.gate); u_w.push_back(h.up); d_w.push_back(h.down);
    w_w.push_back(wts[i]);
  }
  moe_experts(g_w.data(), u_w.data(), d_w.data(), w_w.data(), (int)g_w.size(), h_norm, out,
              inter, hidden, seq.expert_h_.data(), seq.expert_out_.data());

  if (have_shared) for (int64_t j = 0; j < hidden; ++j) out[j] += seq.shared_out_[j];

  // Record this token's picks so the next token's whole-forward prefetch (in
  // Model::forward) can fault these experts in ahead of compute.
  seq.route_hist_[layer].assign(idx.begin(), idx.end());
}

void Model::dense_ffn(int64_t layer, const float* h_norm, float* out) {
  std::fill(out, out + cfg_.hidden_size, 0.0f);
  WeightRef g, u; split_gate_up(stw(layer_name(layer, "mlp.w13_dn.weight")), g, u);
  std::vector<float> tg(g.rows), tu(g.rows);
  swiglu_ffn(g, u, stw(layer_name(layer, "mlp.w2_md.weight")), h_norm, out, 1.0f,
             tg.data(), tu.data());
  // InklingMLP scales the output by a learned global_scale.
  std::string gsn = layer_name(layer, "mlp.global_scale");
  if (st_.has(gsn)) { float gs = 1.0f; dequant_row(stw(gsn), 0, &gs); scale_inplace(out, gs, cfg_.hidden_size); }
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------
void Model::forward(SequenceState& seq, int64_t token, float* logits) {
  const ModelConfig& cfg = cfg_;
  if (seq.pos_ >= seq.max_ctx_) throw std::runtime_error("exceeded max context");

  if (token < 0 || token >= cfg.vocab_size) throw std::runtime_error("token id out of range");
  dequant_row(stw(embed_name_), token, seq.x_.data());
  const bool dump = g_dump && seq.pos_ == 0;
  if (dump) { std::fprintf(stderr, "[dump] token=%lld\n", (long long)token);
              dump_vec("embed", seq.x_.data(), cfg.hidden_size); }
  if (cfg.use_embed_norm && st_.has(embed_norm_name_)) {
    std::vector<float> w; dequant_norm(stw(embed_norm_name_), w);
    rmsnorm(seq.x_.data(), seq.x_.data(), w.data(), cfg.hidden_size, cfg.rms_norm_eps);
  }
  if (dump) dump_vec("embed_norm", seq.x_.data(), cfg.hidden_size);

  // Whole-forward prefetch: kick async reads for the experts this token will
  // most likely need (same per-layer picks as the previous token) so their disk
  // I/O overlaps the entire forward pass instead of stalling each layer.
  if (prefetch_enabled_)
    for (int64_t l = 0; l < cfg.n_layers; ++l)
      for (int32_t e : seq.route_hist_[l]) experts_->prefetch(l, e);

  std::vector<float> anorm(cfg.hidden_size), mnorm(cfg.hidden_size), ctmp(cfg.hidden_size);
  const int sK = (int)cfg.sconv_kernel;
  for (int64_t l = 0; l < cfg.n_layers; ++l) {
    dequant_norm(stw(layer_name(l, "attn_norm.weight")), anorm);
    dequant_norm(stw(layer_name(l, "mlp_norm.weight")), mnorm);

    // Attention branch: norm -> attn -> sconv(on the OUTPUT) -> residual add.
    rmsnorm(seq.xb_.data(), seq.x_.data(), anorm.data(), cfg.hidden_size, cfg.rms_norm_eps);
    attention(seq, l, seq.xb_.data(), seq.xb2_.data());
    if (dump && l == 0) dump_vec("L0.attn", seq.xb2_.data(), cfg.hidden_size);
    if (cfg.use_sconv && !g_no_sconv && sK > 1 && st_.has(layer_name(l, "attn_sconv.weight"))) {
      sconv_apply(seq.conv_attn_[l], sK, cfg.hidden_size, stw(layer_name(l, "attn_sconv.weight")),
                  seq.xb2_.data(), ctmp.data());
      std::copy(ctmp.begin(), ctmp.end(), seq.xb2_.begin());
    }
    add_inplace(seq.x_.data(), seq.xb2_.data(), cfg.hidden_size);

    // Pilot: while this layer's MLP/MoE is about to run, warm the NEXT MoE
    // layer's likely experts in the background (a layer of lead time).
    if (g_pilot && prefetch_enabled_) {
      int64_t nl = l + 1;
      while (nl < cfg.n_layers && !cfg.layer_is_moe(nl)) ++nl;
      if (nl < cfg.n_layers) pilot_prefetch(nl, seq.x_.data());
    }

    // MLP/MoE branch: norm -> ffn -> sconv(on the OUTPUT) -> residual add.
    rmsnorm(seq.xb_.data(), seq.x_.data(), mnorm.data(), cfg.hidden_size, cfg.rms_norm_eps);
    if (cfg.layer_is_moe(l)) moe_layer(seq, l, seq.xb_.data(), seq.moe_.data());
    else dense_ffn(l, seq.xb_.data(), seq.moe_.data());
    if (dump && l == 0) dump_vec("L0.mlp", seq.moe_.data(), cfg.hidden_size);
    if (cfg.use_sconv && !g_no_sconv && sK > 1 && st_.has(layer_name(l, "mlp_sconv.weight"))) {
      sconv_apply(seq.conv_mlp_[l], sK, cfg.hidden_size, stw(layer_name(l, "mlp_sconv.weight")),
                  seq.moe_.data(), ctmp.data());
      std::copy(ctmp.begin(), ctmp.end(), seq.moe_.begin());
    }
    add_inplace(seq.x_.data(), seq.moe_.data(), cfg.hidden_size);
    if (dump && (l < 2 || l == cfg.n_layers - 1)) {
      char t[24]; std::snprintf(t, sizeof(t), "L%lld", (long long)l);
      dump_vec(t, seq.x_.data(), cfg.hidden_size);
    }
  }

  // Final norm + vocab projection only when logits are wanted. During prefill
  // (logits == nullptr) we skip the 201024x6144 lm_head — a large saving.
  if (logits) {
    std::vector<float> fnw; dequant_norm(stw(final_norm_name_), fnw);
    rmsnorm(seq.xb_.data(), seq.x_.data(), fnw.data(), cfg.hidden_size, cfg.rms_norm_eps);
    linear(stw(lm_head_name_), seq.xb_.data(), logits);
    if (cfg.logits_mup > 1.0) scale_inplace(logits, 1.0f / (float)cfg.logits_mup, cfg.vocab_size);
    if (dump) {
      int64_t am = 0; for (int64_t i = 1; i < cfg.vocab_size; ++i) if (logits[i] > logits[am]) am = i;
      double mean = 0, var = 0;
      for (int64_t i = 0; i < cfg.vocab_size; ++i) mean += logits[i];
      mean /= cfg.vocab_size;
      for (int64_t i = 0; i < cfg.vocab_size; ++i) var += (logits[i]-mean)*(logits[i]-mean);
      std::fprintf(stderr, "[dump] logits       mean=%+.5f std=%.5f argmax=%lld maxval=%+.4f\n",
                   mean, std::sqrt(var/cfg.vocab_size), (long long)am, logits[am]);
    }
  }

  seq.pos_++;
}

// Cross-layer pilot prefetch: approximate the next MoE layer's router on the
// current hidden state (a proxy for that layer's true input) and warm its likely
// experts in the background while the current layer still computes — a whole
// layer of lead time, so the resident cache can stay small. Best-effort; wrong
// guesses only waste some prefetch bandwidth, never affect correctness.
void Model::pilot_prefetch(int64_t layer, const float* hidden) {
  const ModelConfig& cfg = cfg_;
  const int64_t n_exp = cfg.n_routed_experts;
  std::vector<float> mn(cfg.hidden_size), nrm;
  dequant_norm(stw(layer_name(layer, "mlp_norm.weight")), nrm);
  rmsnorm(mn.data(), hidden, nrm.data(), cfg.hidden_size, cfg.rms_norm_eps);
  std::vector<float> logits(n_exp + cfg.n_shared_experts);
  linear(stw(layer_name(layer, "mlp.gate.weight")), mn.data(), logits.data());
  std::vector<float> sel(n_exp);
  for (int64_t e = 0; e < n_exp; ++e) sel[e] = 1.0f / (1.0f + std::exp(-logits[e]));
  { std::string bn = layer_name(layer, "mlp.gate.bias");
    if (cfg.router_has_bias && st_.has(bn)) {
      std::vector<float> bias; dequant_1d(stw(bn), bias);
      for (int64_t e = 0; e < n_exp && e < (int64_t)bias.size(); ++e) sel[e] += bias[e];
    } }
  // Prefetch only what the router will actually run (respects AGA_TOPK/TOPP).
  const Route rt = route(logits.data(), sel, 1.0f, /*with_weights=*/false);
  for (int64_t e : rt.idx) experts_->prefetch(layer, e);
  if (trace_) pilot_pred_[layer].assign(rt.idx.begin(), rt.idx.end());
}

// ---------------------------------------------------------------------------
// Batched MoE (prefill): route every token, bucket by expert, then run each
// expert once over all the batch tokens that picked it (weights reused across
// the bucket). The caller only takes this path for int4 checkpoints; experts
// that are not plain int4 (mixed int4/int2) fall back to per-token compute.
// ---------------------------------------------------------------------------
void Model::moe_batch(SequenceState& seq, int64_t layer, const float* const* mn,
                      float* const* out, int n) {
  const ModelConfig& cfg = cfg_;
  const int64_t n_exp = cfg.n_routed_experts, n_shared = cfg.n_shared_experts;
  const int64_t hidden = cfg.hidden_size, inter = cfg.moe_intermediate;
  for (int t = 0; t < n; ++t) std::fill(out[t], out[t] + hidden, 0.0f);

  // int8-quantize every token's MoE input once (shared across all experts).
  const int gs_g = st_.expert_group_size() > 0 ? st_.expert_group_size() : (int)hidden;
  const int64_t ng_g = (hidden + gs_g - 1) / gs_g;
  std::vector<int8_t> xq((size_t)n * hidden);
  std::vector<int32_t> gsum((size_t)n * ng_g);
  std::vector<float> xscale(n);
  for (int t = 0; t < n; ++t)
    xscale[t] = quantize_activation_i8_pub(mn[t], hidden, gs_g, xq.data() + (size_t)t * hidden,
                                           gsum.data() + (size_t)t * ng_g);

  // Router (same math as moe_layer), per token, into per-expert buckets.
  float gscale = 1.0f;
  { std::string gsn = layer_name(layer, "mlp.gate.global_scale");
    if (cfg.use_global_scale && st_.has(gsn)) dequant_row(stw(gsn), 0, &gscale); }
  std::vector<float> bias;
  { std::string bn = layer_name(layer, "mlp.gate.bias");
    if (cfg.router_has_bias && st_.has(bn)) dequant_1d(stw(bn), bias); }
  WeightRef gate_w = stw(layer_name(layer, "mlp.gate.weight"));

  std::vector<std::vector<int>> tok_of(n_exp);
  std::vector<std::vector<float>> w_of(n_exp);
  std::vector<std::vector<float>> shared_w(n_shared, std::vector<float>(n, 0.0f));
  std::vector<float> logits(n_exp + n_shared), sel(n_exp);
  for (int t = 0; t < n; ++t) {
    linear(gate_w, mn[t], logits.data());
    for (int64_t e = 0; e < n_exp; ++e) {
      sel[e] = 1.0f / (1.0f + std::exp(-logits[e]));
      if (e < (int64_t)bias.size()) sel[e] += bias[e];
    }
    const Route rt = route(logits.data(), sel, (float)cfg.routed_scaling * gscale, true);
    const int64_t kr = (int64_t)rt.idx.size();
    // The caller set seq.pos_ to the batch's last position while running attention.
    if (trace_) trace_route(seq.pos_ - (n - 1) + t, layer, /*batched=*/true, logits.data(), sel, rt.idx);
    for (int64_t i = 0; i < kr; ++i) {
      tok_of[rt.idx[i]].push_back(t);
      w_of[rt.idx[i]].push_back(rt.w[i]);
    }
    for (int64_t j = 0; j < n_shared; ++j) shared_w[j][t] = rt.w[kr + j];
    if (t == n - 1) seq.route_hist_[layer].assign(rt.idx.begin(), rt.idx.end());
  }

  // Kernel scratch (sized to the whole batch; buckets are <= n).
  const int gs_d = st_.expert_group_size() > 0 ? st_.expert_group_size() : (int)inter;
  const int64_t ng_d = (inter + gs_d - 1) / gs_d;
  std::vector<float> h_buf((size_t)n * inter), hxs(n);
  std::vector<int8_t> hq((size_t)n * inter);
  std::vector<int32_t> hgsum((size_t)n * ng_d);

  // The int8 x int4 kernel decodes 4-bit codes and indexes the activation group
  // sums with gs_g, so it is only valid for int4 weights grouped like the
  // activations. Any other expert (the int2 cold tier of a mixed checkpoint, a
  // different group size) runs token by token through the dtype-generic
  // moe_experts, the same kernel the per-token forward uses.
  auto groups = [](const WeightRef& w) { return w.group_size > 0 ? (int64_t)w.group_size : w.cols; };
  auto batchable = [&](const ExpertHandle& h) {
    return h.gate.dtype == DType::I4 && h.up.dtype == DType::I4 && h.down.dtype == DType::I4 &&
           groups(h.gate) == gs_g && groups(h.up) == gs_g;
  };
  std::vector<float> tok_out(hidden);
  auto run_bucket = [&](const ExpertHandle& h, const int* tok, const float* w, int nt) {
    if (batchable(h)) {
      expert_ffn_batch_i4(h.gate, h.up, h.down, xq.data(), gsum.data(), xscale.data(), ng_g, tok, w,
                          nt, out, inter, hidden, h_buf.data(), hq.data(), hgsum.data(), hxs.data());
      return;
    }
    for (int p = 0; p < nt; ++p) {
      moe_experts(&h.gate, &h.up, &h.down, &w[p], 1, mn[tok[p]], tok_out.data(), inter, hidden,
                  seq.expert_h_.data(), seq.expert_out_.data());
      add_inplace(out[tok[p]], tok_out.data(), hidden);
    }
  };

  // Routed experts: each acquired + computed once over its bucket.
  for (int64_t e = 0; e < n_exp; ++e) {
    if (tok_of[e].empty()) continue;
    ExpertHandle h = experts_->acquire(layer, e);
    if (!h.valid()) throw std::runtime_error("expert acquire failed");
    run_bucket(h, tok_of[e].data(), w_of[e].data(), (int)tok_of[e].size());
  }
  // Shared experts: active for every token in the batch.
  std::string sw13n = layer_name(layer, "mlp.shared_experts.shared_w13_weight");
  std::string sw2n = layer_name(layer, "mlp.shared_experts.shared_w2_weight");
  if (n_shared > 0 && st_.has(sw13n) && st_.has(sw2n)) {
    std::vector<int> alltok(n); for (int t = 0; t < n; ++t) alltok[t] = t;
    for (int64_t j = 0; j < n_shared; ++j) {
      ExpertHandle sh = slice_fused(st_, sw13n, sw2n, j, inter, hidden, /*interleaved=*/true);
      if (!sh.valid()) break;
      run_bucket(sh, alltok.data(), shared_w[j].data(), n);
    }
  }
}

// ---------------------------------------------------------------------------
// Batched prefill: process n tokens layer-by-layer. Attention runs per token
// (KV cache + short-conv state stay in sequence order, exactly as the per-token
// forward), while the MoE is computed expert-major (moe_batch). Falls back to
// the per-token forward if the experts are not plain int4.
// ---------------------------------------------------------------------------
void Model::forward_batch(SequenceState& seq, const int* tokens, int n, float* last_logits) {
  forward_batch_impl(seq, tokens, n, last_logits, nullptr);
}

void Model::forward_batch_all(SequenceState& seq, const int* tokens, int n, float* all_logits) {
  forward_batch_impl(seq, tokens, n, nullptr, all_logits);
}

void Model::forward_batch_impl(SequenceState& seq, const int* tokens, int n,
                               float* last_logits, float* all_logits) {
  const ModelConfig& cfg = cfg_;
  if (n <= 1 || st_.expert_quant_dtype() != DType::I4) {
    // Per-token fallback: forward() writes the logits for whichever position the
    // caller asked for (all positions, or just the last).
    for (int i = 0; i < n; ++i) {
      float* lg = all_logits ? all_logits + (size_t)i * cfg.vocab_size
                             : (i + 1 == n ? last_logits : nullptr);
      forward(seq, tokens[i], lg);
    }
    return;
  }
  const int64_t hidden = cfg.hidden_size;
  const int64_t base = seq.pos_;
  if (base + n > seq.max_ctx_) throw std::runtime_error("exceeded max context");

  std::vector<std::vector<float>> X(n, std::vector<float>(hidden));
  {
    std::vector<float> w; const bool en = cfg.use_embed_norm && st_.has(embed_norm_name_);
    if (en) dequant_norm(stw(embed_norm_name_), w);
    for (int t = 0; t < n; ++t) {
      if (tokens[t] < 0 || tokens[t] >= cfg_.vocab_size) throw std::runtime_error("token id out of range");
      dequant_row(stw(embed_name_), tokens[t], X[t].data());
      if (en) rmsnorm(X[t].data(), X[t].data(), w.data(), hidden, cfg.rms_norm_eps);
    }
  }
  std::vector<float> anorm(hidden), mnorm(hidden), ctmp(hidden);
  const int sK = (int)cfg.sconv_kernel;
  std::vector<std::vector<float>> MN(n, std::vector<float>(hidden)), MO(n, std::vector<float>(hidden));
  std::vector<const float*> mnp(n); std::vector<float*> mop(n);

  for (int64_t l = 0; l < cfg.n_layers; ++l) {
    dequant_norm(stw(layer_name(l, "attn_norm.weight")), anorm);
    dequant_norm(stw(layer_name(l, "mlp_norm.weight")), mnorm);
    const bool asc = cfg.use_sconv && !g_no_sconv && sK > 1 && st_.has(layer_name(l, "attn_sconv.weight"));
    const bool msc = cfg.use_sconv && !g_no_sconv && sK > 1 && st_.has(layer_name(l, "mlp_sconv.weight"));

    for (int t = 0; t < n; ++t) {  // attention per token (sequence-ordered state)
      seq.pos_ = base + t;
      rmsnorm(seq.xb_.data(), X[t].data(), anorm.data(), hidden, cfg.rms_norm_eps);
      attention(seq, l, seq.xb_.data(), seq.xb2_.data());
      if (asc) {
        sconv_apply(seq.conv_attn_[l], sK, hidden, stw(layer_name(l, "attn_sconv.weight")),
                    seq.xb2_.data(), ctmp.data());
        std::copy(ctmp.begin(), ctmp.end(), seq.xb2_.begin());
      }
      add_inplace(X[t].data(), seq.xb2_.data(), hidden);
    }

    if (cfg.layer_is_moe(l)) {
      for (int t = 0; t < n; ++t) {
        rmsnorm(MN[t].data(), X[t].data(), mnorm.data(), hidden, cfg.rms_norm_eps);
        mnp[t] = MN[t].data(); mop[t] = MO[t].data();
      }
      moe_batch(seq, l, mnp.data(), mop.data(), n);
      for (int t = 0; t < n; ++t) {
        if (msc) {
          sconv_apply(seq.conv_mlp_[l], sK, hidden, stw(layer_name(l, "mlp_sconv.weight")),
                      MO[t].data(), ctmp.data());
          std::copy(ctmp.begin(), ctmp.end(), MO[t].begin());
        }
        add_inplace(X[t].data(), MO[t].data(), hidden);
      }
    } else {
      for (int t = 0; t < n; ++t) {
        rmsnorm(seq.xb_.data(), X[t].data(), mnorm.data(), hidden, cfg.rms_norm_eps);
        dense_ffn(l, seq.xb_.data(), seq.moe_.data());
        if (msc) {
          sconv_apply(seq.conv_mlp_[l], sK, hidden, stw(layer_name(l, "mlp_sconv.weight")),
                      seq.moe_.data(), ctmp.data());
          std::copy(ctmp.begin(), ctmp.end(), seq.moe_.begin());
        }
        add_inplace(X[t].data(), seq.moe_.data(), hidden);
      }
    }
  }
  seq.pos_ = base + n;

  // Project to vocab. all_logits => every position (speculative verify);
  // last_logits => only the final token (prefill). At most one is non-null.
  if (last_logits || all_logits) {
    std::vector<float> fnw; dequant_norm(stw(final_norm_name_), fnw);
    const int lo = all_logits ? 0 : n - 1;
    for (int t = lo; t < n; ++t) {
      float* out = all_logits ? all_logits + (size_t)t * cfg.vocab_size : last_logits;
      rmsnorm(seq.xb_.data(), X[t].data(), fnw.data(), hidden, cfg.rms_norm_eps);
      linear(stw(lm_head_name_), seq.xb_.data(), out);
      if (cfg.logits_mup > 1.0) scale_inplace(out, 1.0f / (float)cfg.logits_mup, cfg.vocab_size);
    }
  }
}

}  // namespace aga
