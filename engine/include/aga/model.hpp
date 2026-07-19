// model.hpp — MoE transformer weights + forward pass.
//
// Model is read-only shared state (weights, config, expert manager). Per-request
// mutable state (KV cache, position, scratch) lives in SequenceState so many
// sequences can be decoded concurrently against one Model.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "aga/config.hpp"
#include "aga/expert_manager.hpp"
#include "aga/weights_io.hpp"

namespace aga {

// Per-sequence decoding state.
class SequenceState {
 public:
  SequenceState(const ModelConfig& cfg, int64_t max_context);

  int64_t position() const { return pos_; }
  void reset() { pos_ = 0; }
  int64_t max_context() const { return max_ctx_; }

 private:
  friend class Model;
  const ModelConfig* cfg_;
  int64_t max_ctx_;
  int64_t pos_ = 0;

  // KV cache: per layer, [max_ctx * kv_dim] contiguous.
  std::vector<std::vector<float>> k_cache_;
  std::vector<std::vector<float>> v_cache_;

  // Reusable scratch for one forward step.
  std::vector<float> x_, xb_, xb2_, q_, k_, v_, att_, moe_, ffn_g_, ffn_u_;
  std::vector<float> router_logits_;
};

class Model {
 public:
  // Loads a model from a directory produced by the converter (contains
  // model.json + weights/). Throws std::runtime_error on failure.
  static std::unique_ptr<Model> load(const std::string& model_dir);

  const ModelConfig& config() const { return cfg_; }
  ExpertManager& experts() { return *experts_; }

  // Runs one decode step for `token` at the sequence's current position and
  // writes vocab_size logits into `logits`. Advances the sequence position.
  void forward(SequenceState& seq, int64_t token, float* logits);

  // Predictive prefetch hook: given the router's current top-k experts for this
  // layer, warm the experts likely needed next. Called internally; exposed for
  // benchmarking.
  void set_prefetch_enabled(bool on) { prefetch_enabled_ = on; }

 private:
  Model() = default;
  void attention(SequenceState& seq, int64_t layer, const float* h_norm, float* out);
  void moe_layer(SequenceState& seq, int64_t layer, const float* h_norm, float* out);
  void dense_ffn(int64_t layer, const float* h_norm, float* out);

  const WeightRef& req(const TensorFile& f, const char* name, int64_t layer) const;

  ModelConfig cfg_;
  std::string dir_;

  TensorFile model_file_;                 // embed_tokens, final_norm, lm_head
  std::vector<TensorFile> layer_files_;   // per-layer attention/norm/router/shared
  std::unique_ptr<ExpertManager> experts_;

  const WeightRef* embed_ = nullptr;
  const WeightRef* final_norm_ = nullptr;
  const WeightRef* lm_head_ = nullptr;    // may alias embed_ if tied

  bool prefetch_enabled_ = true;
};

}  // namespace aga
