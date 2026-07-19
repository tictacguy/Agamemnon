// config.hpp — architecture-independent model description parsed from model.json.
//
// This is the abstraction layer: the engine never branches on "is this Inkling".
// Any MoE transformer (Mixtral, DeepSeek-MoE, Qwen-MoE, Inkling, ...) is
// described by the same fields, so adding a model is a data change, not a code
// change.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "aga/dtype.hpp"

namespace aga {

struct ModelConfig {
  // Identity
  std::string architecture = "moe_transformer";
  std::string name = "unknown";

  // Transformer dimensions
  int64_t hidden_size = 0;          // model / residual width
  int64_t n_layers = 0;
  int64_t n_heads = 0;              // query heads
  int64_t n_kv_heads = 0;          // key/value heads (GQA); == n_heads for MHA
  int64_t head_dim = 0;            // usually hidden_size / n_heads
  int64_t vocab_size = 0;
  int64_t max_seq_len = 8192;
  double  rms_norm_eps = 1e-6;
  double  rope_theta = 10000.0;

  // Positional encoding + hybrid attention (Inkling: relative pos, sliding/global
  // alternation for long context). positional: "rope" | "alibi" | "relative".
  std::string positional = "rope";
  int64_t sliding_window = 0;         // 0 => all layers attend globally
  int64_t global_attn_every_n = 0;    // every Nth layer is global; rest sliding

  // Mixture-of-Experts
  bool    is_moe = true;
  int64_t n_routed_experts = 0;    // experts per MoE layer
  int64_t n_active_experts = 0;    // top-k selected per token
  int64_t n_shared_experts = 0;    // always-on experts (DeepSeek-style), 0 if none
  int64_t moe_intermediate = 0;    // FFN hidden dim of a single expert
  int64_t dense_intermediate = 0;  // FFN dim for dense (non-MoE) layers, if any
  int64_t first_k_dense = 0;       // first N layers are dense FFN, rest are MoE
  bool    norm_topk_prob = true;   // renormalize the top-k router weights
  double  routed_scaling = 1.0;    // multiplier applied to routed expert output

  // Router scoring (DeepSeek-V3 / large-MoE style). "softmax" (Mixtral) or
  // "sigmoid" (aux-loss-free routing with a per-expert selection bias).
  std::string scoring_func = "softmax";
  bool    router_has_bias = false; // a "router_bias" tensor biases *selection* only
  int64_t n_group = 0;             // expert groups for grouped top-k (0 => disabled)
  int64_t topk_group = 0;          // groups kept before per-expert top-k

  // Inkling-specific: hybrid attention KV heads differ by layer type; experts
  // are fused into one [E, ...] tensor per layer (streamed by slice); relative
  // positional attention; short convs; attention log-scaling; µP logit scale.
  int64_t n_kv_heads_sliding = 0;  // KV heads on sliding layers (swa); 0 => same as global
  std::vector<int64_t> local_layer_ids;  // layers using sliding-window attention
  bool    fused_experts = false;   // experts stored as fused [E, ...] safetensors
  int64_t d_rel = 0;               // relative-attention dim (0 => none)
  int64_t rel_extent = 0;          // relative-distance clamp
  double  log_scaling_n_floor = 0; // 0 => attention log-scaling disabled
  double  log_scaling_alpha = 0;
  double  logits_mup = 1.0;        // divide final logits by this (µP)
  bool    use_embed_norm = false;  // RMSNorm on embeddings before layer 0
  bool    use_sconv = false;       // short (depthwise causal) convolution
  int64_t sconv_kernel = 0;
  bool    use_global_scale = false;// µP scalar on router logits
  bool    shared_expert_sink = false;

  // Numerics
  DType   dtype = DType::BF16;         // compute/reference dtype
  DType   weight_dtype = DType::BF16;  // on-disk expert/weight storage dtype
  int64_t quant_group_size = 0;        // group size for int4/nf4 (0 => per-row)

  // Tokenizer
  std::string tokenizer = "bpe";   // "bpe" (tokenizer.json) or "bytes" (tiny)
  int64_t bos_token_id = -1;
  int64_t eos_token_id = -1;

  // Derived / convenience
  bool layer_is_moe(int64_t layer) const {
    return is_moe && n_routed_experts > 0 && layer >= first_k_dense;
  }
  int64_t kv_dim() const { return n_kv_heads * head_dim; }
  int64_t q_dim() const { return n_heads * head_dim; }

  // Whether `layer` uses local (sliding-window) attention. Prefers an explicit
  // `local_layer_ids` list (Inkling); else falls back to global_attn_every_n.
  bool layer_is_sliding(int64_t layer) const {
    if (!local_layer_ids.empty()) {
      for (int64_t id : local_layer_ids) if (id == layer) return true;
      return false;
    }
    if (sliding_window <= 0) return false;
    if (global_attn_every_n <= 0) return true;
    return ((layer + 1) % global_attn_every_n) != 0;
  }
  // KV heads for a given layer (sliding layers may use a different count).
  int64_t kv_heads_for(int64_t layer) const {
    return (layer_is_sliding(layer) && n_kv_heads_sliding > 0) ? n_kv_heads_sliding : n_kv_heads;
  }

  // Load / validate.
  static ModelConfig from_json_file(const std::string& path);      // agamemnon model.json
  static ModelConfig from_hf_config(const std::string& model_dir);  // native HF config.json
  std::string to_json() const;
  void validate() const;  // throws std::runtime_error on inconsistency
};

}  // namespace aga
