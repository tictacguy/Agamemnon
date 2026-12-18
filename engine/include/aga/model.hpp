// model.hpp — MoE transformer that reads a model's NATIVE safetensors directly.
//
// No conversion step: weights are read in place from the .safetensors shards
// (dense/attention/router kept resident; the 256 experts per layer streamed by
// slice through ExpertManager). Reuses the CPU/CUDA kernels, which dequantize
// bf16 on the fly. Per-request state (KV cache, position) lives in SequenceState.
#pragma once
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "aga/config.hpp"
#include "aga/expert_manager.hpp"
#include "aga/safetensors.hpp"

namespace aga {

class SequenceState {
 public:
  SequenceState(const ModelConfig& cfg, int64_t max_context);
  int64_t position() const { return pos_; }
  void reset() { pos_ = 0; }
  int64_t max_context() const { return max_ctx_; }
  // Rewind the write cursor after a rejected speculative batch. Only lowers the
  // position; stale KV beyond `p` is harmless (attention reads only [0, pos_)).
  // NOTE: correct only when the model has no short-conv state to unwind — the
  // caller (speculative decode) is gated on !use_sconv for exactly this reason.
  void truncate(int64_t p) { if (p >= 0 && p < pos_) pos_ = p; }

 private:
  friend class Model;
  const ModelConfig* cfg_;
  int64_t max_ctx_;
  int64_t pos_ = 0;
  std::vector<std::vector<float>> k_cache_;  // per layer, [max_ctx * kv_dim(layer)]
  std::vector<std::vector<float>> v_cache_;
  std::vector<int64_t> kv_dims_;             // kv_dim of each layer
  std::vector<float> x_, xb_, xb2_, q_, k_, v_, att_, moe_, ffn_g_, ffn_u_, router_logits_;
  std::vector<float> rel_q_;  // relative-attention query [n_heads * d_rel]
  // Batched-expert scratch: all active experts computed in 2 big parallel
  // regions per MoE layer (not 3 per expert) to amortize thread-pool overhead.
  std::vector<float> expert_h_;    // [(k+shared) * moe_intermediate]
  std::vector<float> expert_out_;  // [(k+shared) * hidden]
  std::vector<float> shared_out_;  // [hidden] shared-expert output (overlap buffer)
  // Short-conv history: per layer, (K-1) recent inputs (oldest first) for the
  // attn-input, MLP-input, K and V conv sites. Empty unless use_sconv.
  std::vector<std::vector<float>> conv_attn_, conv_mlp_, conv_k_, conv_v_;
  // Per-layer routed-expert ids chosen for the PREVIOUS token. Decode routes
  // similarly across adjacent tokens, so these drive an accurate whole-forward
  // prefetch that overlaps expert I/O with compute.
  std::vector<std::vector<int32_t>> route_hist_;
};

class Model {
 public:
  // Loads Inkling (or any compatible model) straight from its HF directory:
  // config.json + *.safetensors. Throws std::runtime_error on failure.
  static std::unique_ptr<Model> load(const std::string& model_dir);

  const ModelConfig& config() const { return cfg_; }
  ExpertManager& experts() { return *experts_; }
  const SafeTensors& tensors() const { return st_; }

  void forward(SequenceState& seq, int64_t token, float* logits);
  // Prefill a batch of tokens through the whole model layer-by-layer, with the
  // MoE computed expert-major (each expert's weights read once for all the
  // batch's tokens that route to it). Falls back to per-token forward if the
  // experts are not plain int4. Logits written only for the last token.
  void forward_batch(SequenceState& seq, const int* tokens, int n, float* last_logits);
  // Same batched pass, but write logits for EVERY position: all_logits is
  // [n * vocab], where all_logits[j*vocab..] is the distribution predicting the
  // token that follows tokens[j]. Used by speculative decode to verify a whole
  // drafted continuation in one expert-major pass.
  void forward_batch_all(SequenceState& seq, const int* tokens, int n, float* all_logits);
  void set_prefetch_enabled(bool on) { prefetch_enabled_ = on; }
  // Override the active-expert reduction at runtime (autotune sweeps this):
  // topk>0 caps experts/token; topp in (0,1) is the adaptive gate-mass variant;
  // (0,0) restores the trained top-k. Same effect as AGA_TOPK / AGA_TOPP.
  void set_active_reduction(int64_t topk, double topp);

  // Importance-matrix calibration: accumulate per-layer sum(x^2) over the expert
  // FFN input (post mlp_norm) across tokens. The quantizer weights its codebook
  // and scale fit by this so bits are spent on the columns inference actually
  // uses (activation-aware, llama.cpp imatrix idea) — quantize-time only.
  void enable_imatrix();
  void dump_imatrix(const std::string& path) const;

  // Routing trace (research, off by default): one JSON line per (token, MoE
  // layer) with the top experts by selection score, their raw router logits,
  // the shared-expert logits, how many routed experts actually ran and the
  // pilot's guess for that layer. Read by bench/route_sim.py to replay cache
  // and prefetch policies offline. Returns false if the file cannot be opened.
  bool enable_route_trace(const std::string& path);

 private:
  Model() = default;
  void attention(SequenceState& seq, int64_t layer, const float* h_norm, float* out);
  void moe_layer(SequenceState& seq, int64_t layer, const float* h_norm, float* out);
  void moe_batch(SequenceState& seq, int64_t layer, const float* const* mn,
                 float* const* out, int n);
  // Shared body for forward_batch / forward_batch_all. Exactly one of last_logits
  // / all_logits is non-null (last_logits => only tokens[n-1]; all_logits => all).
  void forward_batch_impl(SequenceState& seq, const int* tokens, int n,
                          float* last_logits, float* all_logits);
  void pilot_prefetch(int64_t layer, const float* hidden);  // cross-layer expert lookahead
  void dense_ffn(int64_t layer, const float* h_norm, float* out);
  struct Route {
    std::vector<int64_t> idx;  // routed experts to run
    std::vector<float> w;      // combining weights: idx.size() routed, then shared
  };
  Route route(const float* logits, const std::vector<float>& sel, float scale,
              bool with_weights) const;
  void trace_route(int64_t pos, int64_t layer, bool batched, const float* logits,
                   const std::vector<float>& sel, const std::vector<int64_t>& run);

  WeightRef stw(const std::string& name) const;        // required tensor -> WeightRef
  WeightRef attn_w(int64_t layer, const char* which) const;  // q/k/v/o with name fallback
  // Load-time check that every tensor the forward reads has the shape the
  // config implies (throws). The forward then trusts the shapes.
  void validate_weights() const;
  std::string layer_name(int64_t layer, const char* suffix) const;

  ModelConfig cfg_;
  std::string dir_;
  SafeTensors st_;
  std::unique_ptr<ExpertManager> experts_;

  std::string embed_name_, lm_head_name_, final_norm_name_, embed_norm_name_;
  bool tied_lm_head_ = false;
  bool prefetch_enabled_ = true;
  bool collect_imatrix_ = false;
  mutable std::vector<std::vector<double>> imatrix_;  // [layer][hidden] sum(x^2)
  std::unique_ptr<std::FILE, int (*)(std::FILE*)> trace_{nullptr, &std::fclose};
  std::vector<std::vector<int32_t>> pilot_pred_;  // [layer] latest pilot guess (trace only)
};

}  // namespace aga
