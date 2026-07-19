#include <cstdint>
#include <memory>
#include "aga/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "aga/log.hpp"
#include "aga/ops.hpp"
#include "aga/threadpool.hpp"

namespace aga {

// ---------------------------------------------------------------------------
// SequenceState
// ---------------------------------------------------------------------------
SequenceState::SequenceState(const ModelConfig& cfg, int64_t max_context)
    : cfg_(&cfg), max_ctx_(max_context) {
  const int64_t hidden = cfg.hidden_size;
  const int64_t kv_dim = cfg.kv_dim();
  const int64_t q_dim = cfg.q_dim();
  const int64_t inter = std::max<int64_t>(cfg.moe_intermediate, cfg.dense_intermediate);

  k_cache_.assign(cfg.n_layers, std::vector<float>(max_context * kv_dim, 0.0f));
  v_cache_.assign(cfg.n_layers, std::vector<float>(max_context * kv_dim, 0.0f));

  x_.assign(hidden, 0.0f);
  xb_.assign(hidden, 0.0f);
  xb2_.assign(hidden, 0.0f);
  q_.assign(q_dim, 0.0f);
  k_.assign(kv_dim, 0.0f);
  v_.assign(kv_dim, 0.0f);
  att_.assign(q_dim, 0.0f);
  moe_.assign(hidden, 0.0f);
  ffn_g_.assign(inter, 0.0f);
  ffn_u_.assign(inter, 0.0f);
  router_logits_.assign(std::max<int64_t>(1, cfg.n_routed_experts), 0.0f);
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------
static void dequant_1d(const WeightRef& w, std::vector<float>& out) {
  const int64_t n = w.rows;  // 1-D tensors are stored as [n, 1]
  out.resize(n);
  for (int64_t i = 0; i < n; ++i) dequant_row(w, i, &out[i]);
}

const WeightRef& Model::req(const TensorFile& f, const char* name, int64_t layer) const {
  const WeightRef* w = f.get(name);
  if (!w) {
    throw std::runtime_error("missing tensor '" + std::string(name) + "' in layer " +
                             std::to_string(layer) + " (" + f.path() + ")");
  }
  return *w;
}

std::unique_ptr<Model> Model::load(const std::string& model_dir) {
  auto m = std::unique_ptr<Model>(new Model());
  m->dir_ = model_dir;
  m->cfg_ = ModelConfig::from_json_file(model_dir + "/model.json");
  const ModelConfig& cfg = m->cfg_;

  AGA_INFO("loading model '%s': %lld layers, %lld experts (top-%lld), hidden=%lld",
           cfg.name.c_str(), (long long)cfg.n_layers, (long long)cfg.n_routed_experts,
           (long long)cfg.n_active_experts, (long long)cfg.hidden_size);

  if (!m->model_file_.open(model_dir + "/weights/model.bin")) {
    throw std::runtime_error("cannot open weights/model.bin: " + m->model_file_.error());
  }
  m->embed_ = m->model_file_.get("embed_tokens");
  m->final_norm_ = m->model_file_.get("final_norm");
  m->lm_head_ = m->model_file_.get("lm_head");
  if (!m->embed_) throw std::runtime_error("weights/model.bin missing 'embed_tokens'");
  if (!m->final_norm_) throw std::runtime_error("weights/model.bin missing 'final_norm'");
  if (!m->lm_head_) {
    AGA_INFO("no lm_head tensor: using tied embedding weights");
    m->lm_head_ = m->embed_;  // weight tying
  }

  m->layer_files_.resize(cfg.n_layers);
  for (int64_t l = 0; l < cfg.n_layers; ++l) {
    char path[64];
    std::snprintf(path, sizeof(path), "/weights/layer_%03lld/layer.bin", (long long)l);
    if (!m->layer_files_[l].open(model_dir + path)) {
      throw std::runtime_error("cannot open " + std::string(path) + ": " +
                               m->layer_files_[l].error());
    }
    m->layer_files_[l].pin();  // attention/router weights are small; keep resident
  }

  m->experts_ = std::make_unique<ExpertManager>(model_dir, cfg);
  AGA_INFO("model loaded; expert working set managed by ExpertManager");
  return m;
}

// Standard ALiBi per-head slope (geometric sequence). Used when
// positional == "alibi".
static float alibi_slope(int64_t head, int64_t n_heads) {
  auto ratio = [](int64_t n) { return std::pow(2.0, -std::pow(2.0, -(std::log2((double)n) - 3.0))); };
  // Nearest power of two <= n_heads gives the base geometric sequence.
  int64_t closest = 1;
  while (closest * 2 <= n_heads) closest *= 2;
  double base = ratio(closest);
  if (head < closest) return static_cast<float>(std::pow(base, head + 1));
  // Interpolate remaining heads (non-power-of-two head counts).
  double base2 = ratio(2 * closest);
  return static_cast<float>(std::pow(base2, 2 * (head - closest) + 1));
}

// ---------------------------------------------------------------------------
// Attention (GQA + RoPE/ALiBi, causal, sliding-window, streaming KV cache)
// ---------------------------------------------------------------------------
void Model::attention(SequenceState& seq, int64_t layer, const float* h_norm, float* out) {
  const ModelConfig& cfg = cfg_;
  const TensorFile& f = layer_files_[layer];
  const int64_t head_dim = cfg.head_dim;
  const int64_t n_heads = cfg.n_heads;
  const int64_t n_kv = cfg.n_kv_heads;
  const int64_t kv_dim = cfg.kv_dim();
  const int64_t group = n_heads / n_kv;
  const int64_t pos = seq.pos_;

  linear(req(f, "q_proj", layer), h_norm, seq.q_.data());
  linear(req(f, "k_proj", layer), h_norm, seq.k_.data());
  linear(req(f, "v_proj", layer), h_norm, seq.v_.data());

  // Rotary is applied only when the model uses RoPE. Inkling uses relative
  // positional attention (see positional_bias below), so RoPE is skipped there.
  if (cfg.positional == "rope") {
    rope_apply(seq.q_.data(), n_heads, head_dim, pos, cfg.rope_theta);
    rope_apply(seq.k_.data(), n_kv, head_dim, pos, cfg.rope_theta);
  }

  // Append K/V for this position into the cache.
  float* krow = seq.k_cache_[layer].data() + pos * kv_dim;
  float* vrow = seq.v_cache_[layer].data() + pos * kv_dim;
  std::copy(seq.k_.begin(), seq.k_.end(), krow);
  std::copy(seq.v_.begin(), seq.v_.end(), vrow);

  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  // Sliding-window layers only attend to the last `sliding_window` positions.
  const int64_t start = (cfg.layer_is_sliding(layer))
                            ? std::max<int64_t>(0, pos - cfg.sliding_window + 1)
                            : 0;
  const int64_t T = pos + 1;

  // One query head per parallel task; attends over cached positions [start, T).
  parallel_for(static_cast<size_t>(n_heads), [&](size_t hb, size_t he) {
    std::vector<float> scores(T);
    for (size_t h = hb; h < he; ++h) {
      const int64_t kvh = static_cast<int64_t>(h) / group;
      const float* q = seq.q_.data() + h * head_dim;
      const float slope = alibi_slope(static_cast<int64_t>(h), n_heads);
      for (int64_t t = start; t < T; ++t) {
        const float* k = seq.k_cache_[layer].data() + t * kv_dim + kvh * head_dim;
        float s = dot(q, k, head_dim) * scale;
        // Relative positional bias. ALiBi is implemented; a learned/bucketed
        // relative bias (Inkling's exact scheme, TBD) plugs in here.
        if (cfg.positional == "alibi") s += slope * static_cast<float>(-(pos - t));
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

  linear(req(f, "o_proj", layer), seq.att_.data(), out);
}

// ---------------------------------------------------------------------------
// MoE FFN (router top-k + routed experts + optional shared experts)
// ---------------------------------------------------------------------------
void Model::moe_layer(SequenceState& seq, int64_t layer, const float* h_norm, float* out) {
  const ModelConfig& cfg = cfg_;
  const TensorFile& f = layer_files_[layer];
  const int64_t n_exp = cfg.n_routed_experts;
  const int64_t k = cfg.n_active_experts;

  // Router logits -> per-expert affinity scores.
  float* logits = seq.router_logits_.data();
  linear(req(f, "router", layer), h_norm, logits);

  // `gate[e]` is the weight used to combine expert outputs; `sel[e]` is the
  // score used to *select* the top-k (may include a correction bias).
  std::vector<float> gate(n_exp), sel(n_exp);
  if (cfg.scoring_func == "sigmoid") {
    for (int64_t e = 0; e < n_exp; ++e) gate[e] = 1.0f / (1.0f + std::exp(-logits[e]));
  } else {
    for (int64_t e = 0; e < n_exp; ++e) gate[e] = logits[e];
    softmax(gate.data(), n_exp);
  }
  sel = gate;
  if (cfg.router_has_bias && f.has("router_bias")) {
    std::vector<float> bias;
    dequant_1d(req(f, "router_bias", layer), bias);
    for (int64_t e = 0; e < n_exp && e < (int64_t)bias.size(); ++e) sel[e] += bias[e];
  }

  // Optional grouped top-k (DeepSeek-V3): keep only experts in the strongest
  // `topk_group` of `n_group` groups before the per-expert selection.
  std::vector<char> masked(n_exp, 0);
  if (cfg.n_group > 1 && cfg.topk_group > 0 && (n_exp % cfg.n_group == 0)) {
    const int64_t gsz = n_exp / cfg.n_group;
    std::vector<std::pair<float, int64_t>> gscore(cfg.n_group);
    for (int64_t g = 0; g < cfg.n_group; ++g) {
      // Group score = sum of the two best expert scores in the group.
      float b0 = -1e30f, b1 = -1e30f;
      for (int64_t j = 0; j < gsz; ++j) {
        float s = sel[g * gsz + j];
        if (s > b0) { b1 = b0; b0 = s; } else if (s > b1) { b1 = s; }
      }
      gscore[g] = {b0 + b1, g};
    }
    std::partial_sort(gscore.begin(), gscore.begin() + cfg.topk_group, gscore.end(),
                      [](auto& a, auto& b) { return a.first > b.first; });
    std::vector<char> keep(cfg.n_group, 0);
    for (int64_t g = 0; g < cfg.topk_group; ++g) keep[gscore[g].second] = 1;
    for (int64_t e = 0; e < n_exp; ++e) if (!keep[e / gsz]) masked[e] = 1;
  }

  // Select top-k experts by selection score (excluding masked groups).
  std::vector<int64_t> idx;
  idx.reserve(n_exp);
  for (int64_t e = 0; e < n_exp; ++e) if (!masked[e]) idx.push_back(e);
  const int64_t kk = std::min<int64_t>(k, static_cast<int64_t>(idx.size()));
  std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                    [&](int64_t a, int64_t b) { return sel[a] > sel[b]; });
  idx.resize(kk);

  float wsum = 0.0f;
  for (int64_t e : idx) wsum += gate[e];
  const float norm = (cfg.norm_topk_prob && wsum > 0) ? 1.0f / wsum : 1.0f;

  std::fill(out, out + cfg.hidden_size, 0.0f);

  for (int64_t e : idx) {
    ExpertHandle h = experts_->acquire(layer, e);
    if (!h.valid()) throw std::runtime_error("failed to acquire expert");
    const float w = gate[e] * norm * static_cast<float>(cfg.routed_scaling);
    swiglu_ffn(h.gate, h.up, h.down, h_norm, out, w, seq.ffn_g_.data(), seq.ffn_u_.data());
  }

  // Always-on shared experts (DeepSeek-style), if present.
  if (cfg.n_shared_experts > 0 && f.has("shared_gate")) {
    swiglu_ffn(req(f, "shared_gate", layer), req(f, "shared_up", layer),
               req(f, "shared_down", layer), h_norm, out, 1.0f,
               seq.ffn_g_.data(), seq.ffn_u_.data());
  }

  // Predictive prefetch: warm the same expert ids on the next layer while this
  // token keeps computing. Expert selection is correlated across layers, so this
  // is a cheap, model-agnostic warming heuristic.
  if (prefetch_enabled_ && layer + 1 < cfg.n_layers && cfg_.layer_is_moe(layer + 1)) {
    for (int64_t e : idx) experts_->prefetch(layer + 1, e);
  }
}

void Model::dense_ffn(int64_t layer, const float* h_norm, float* out) {
  const TensorFile& f = layer_files_[layer];
  std::fill(out, out + cfg_.hidden_size, 0.0f);
  // Dense layers reuse the swiglu kernel; they are few, so local scratch is fine.
  std::vector<float> g(cfg_.dense_intermediate), u(cfg_.dense_intermediate);
  swiglu_ffn(req(f, "ffn_gate", layer), req(f, "ffn_up", layer), req(f, "ffn_down", layer),
             h_norm, out, 1.0f, g.data(), u.data());
}

// ---------------------------------------------------------------------------
// Full forward step
// ---------------------------------------------------------------------------
void Model::forward(SequenceState& seq, int64_t token, float* logits) {
  const ModelConfig& cfg = cfg_;
  if (seq.pos_ >= seq.max_ctx_) {
    throw std::runtime_error("sequence exceeded max context " + std::to_string(seq.max_ctx_));
  }

  // Embedding lookup.
  dequant_row(*embed_, token, seq.x_.data());

  std::vector<float> in_norm_w(cfg.hidden_size), post_norm_w(cfg.hidden_size);

  for (int64_t l = 0; l < cfg.n_layers; ++l) {
    const TensorFile& f = layer_files_[l];
    dequant_1d(req(f, "input_norm", l), in_norm_w);
    dequant_1d(req(f, "post_attn_norm", l), post_norm_w);

    // Attention block (pre-norm + residual).
    rmsnorm(seq.xb_.data(), seq.x_.data(), in_norm_w.data(), cfg.hidden_size, cfg.rms_norm_eps);
    attention(seq, l, seq.xb_.data(), seq.xb2_.data());
    add_inplace(seq.x_.data(), seq.xb2_.data(), cfg.hidden_size);

    // FFN / MoE block (pre-norm + residual).
    rmsnorm(seq.xb_.data(), seq.x_.data(), post_norm_w.data(), cfg.hidden_size, cfg.rms_norm_eps);
    if (cfg.layer_is_moe(l)) {
      moe_layer(seq, l, seq.xb_.data(), seq.moe_.data());
    } else {
      dense_ffn(l, seq.xb_.data(), seq.moe_.data());
    }
    add_inplace(seq.x_.data(), seq.moe_.data(), cfg.hidden_size);
  }

  // Final norm + LM head projection to vocab logits.
  std::vector<float> fnw;
  dequant_1d(*final_norm_, fnw);
  rmsnorm(seq.xb_.data(), seq.x_.data(), fnw.data(), cfg.hidden_size, cfg.rms_norm_eps);
  linear(*lm_head_, seq.xb_.data(), logits);

  seq.pos_++;
}

}  // namespace aga
