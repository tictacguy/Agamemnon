#include "aga/config.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

#include "aga/json.hpp"

namespace aga {

static std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

ModelConfig ModelConfig::from_json_file(const std::string& path) {
  Json j = Json::parse(read_file(path));
  ModelConfig c;

  c.architecture = j.get_string("architecture", c.architecture);
  c.name = j.get_string("name", c.name);

  c.hidden_size = j.get_int("hidden_size", c.hidden_size);
  c.n_layers = j.get_int("layers", j.get_int("n_layers", c.n_layers));
  c.n_heads = j.get_int("n_heads", j.get_int("num_attention_heads", c.n_heads));
  c.n_kv_heads = j.get_int("n_kv_heads", j.get_int("num_key_value_heads", c.n_heads));
  c.vocab_size = j.get_int("vocab_size", c.vocab_size);
  c.max_seq_len = j.get_int("max_seq_len", c.max_seq_len);
  c.head_dim = j.get_int("head_dim", c.n_heads ? c.hidden_size / c.n_heads : 0);
  c.rms_norm_eps = j.get_double("rms_norm_eps", c.rms_norm_eps);
  c.rope_theta = j.get_double("rope_theta", c.rope_theta);
  c.positional = j.get_string("positional", "rope");
  c.sliding_window = j.get_int("sliding_window", 0);
  c.global_attn_every_n = j.get_int("global_attn_every_n", 0);

  c.is_moe = j.get_bool("is_moe", true) || j.contains("experts") ||
             j.contains("n_routed_experts");
  c.n_routed_experts = j.get_int("experts", j.get_int("n_routed_experts", 0));
  c.n_active_experts = j.get_int("active_experts", j.get_int("n_active_experts", 0));
  c.n_shared_experts = j.get_int("shared_experts", j.get_int("n_shared_experts", 0));
  c.moe_intermediate = j.get_int("moe_intermediate", j.get_int("moe_intermediate_size", 0));
  c.dense_intermediate = j.get_int("intermediate_size", j.get_int("dense_intermediate", 0));
  c.first_k_dense = j.get_int("first_k_dense_replace", j.get_int("first_k_dense", 0));
  c.norm_topk_prob = j.get_bool("norm_topk_prob", true);
  c.routed_scaling = j.get_double("routed_scaling_factor", j.get_double("routed_scaling", 1.0));
  c.scoring_func = j.get_string("scoring_func", "softmax");
  c.router_has_bias = j.get_bool("router_has_bias", c.scoring_func == "sigmoid");
  c.n_group = j.get_int("n_group", 0);
  c.topk_group = j.get_int("topk_group", 0);

  c.dtype = dtype_from_string(j.get_string("dtype", "bf16"));
  c.weight_dtype = dtype_from_string(
      j.get_string("weight_dtype", j.get_string("quantization", "bf16")));
  if (c.weight_dtype == DType::Unknown) c.weight_dtype = c.dtype;
  c.quant_group_size = j.get_int("quant_group_size", 0);

  c.tokenizer = j.get_string("tokenizer", "bpe");
  c.bos_token_id = j.get_int("bos_token_id", -1);
  c.eos_token_id = j.get_int("eos_token_id", -1);

  if (c.head_dim == 0 && c.n_heads > 0) c.head_dim = c.hidden_size / c.n_heads;
  if (c.n_kv_heads == 0) c.n_kv_heads = c.n_heads;

  c.validate();
  return c;
}

ModelConfig ModelConfig::from_hf_config(const std::string& model_dir) {
  Json top = Json::parse(read_file(model_dir + "/config.json"));
  // Multimodal checkpoints nest the language model under "text_config".
  const Json& t = top.contains("text_config") ? top["text_config"] : top;
  ModelConfig c;

  c.architecture = "inkling";
  c.name = "inkling";
  c.hidden_size = t.get_int("hidden_size", 0);
  c.n_layers = t.get_int("num_hidden_layers", 0);
  c.n_heads = t.get_int("num_attention_heads", 0);
  c.n_kv_heads = t.get_int("num_key_value_heads", c.n_heads);
  c.n_kv_heads_sliding = t.get_int("swa_num_key_value_heads", 0);
  c.head_dim = t.get_int("head_dim", c.n_heads ? c.hidden_size / c.n_heads : 0);
  c.vocab_size = t.get_int("vocab_size", 0);
  c.max_seq_len = t.get_int("model_max_length", t.get_int("max_position_embeddings", 8192));
  c.rms_norm_eps = t.get_double("rms_norm_eps", 1e-6);

  // MoE
  c.is_moe = true;
  c.n_routed_experts = t.get_int("n_routed_experts", t.get_int("num_experts", 0));
  c.n_active_experts = t.get_int("num_experts_per_tok", 0);
  c.n_shared_experts = t.get_int("n_shared_experts", 0);
  c.moe_intermediate = t.get_int("moe_intermediate_size", t.get_int("intermediate_size", 0));
  c.dense_intermediate = t.get_int("dense_intermediate_size", 0);
  c.first_k_dense = t.get_int("dense_mlp_idx", 0);
  c.routed_scaling = t.get_double("route_scale", t.get_double("routed_scaling_factor", 1.0));
  c.scoring_func = t.get_string("gate_activation", "softmax");
  c.router_has_bias = t.get_bool("use_gate_bias", c.scoring_func == "sigmoid");
  c.norm_topk_prob = t.get_bool("norm_after_topk", true);
  c.fused_experts = true;

  // Hybrid attention + Inkling positional/conv/scaling.
  c.sliding_window = t.get_int("sliding_window_size", t.get_int("sliding_window", 0));
  if (t.contains("local_layer_ids") && t["local_layer_ids"].is_array())
    for (const auto& v : t["local_layer_ids"].items()) c.local_layer_ids.push_back(v.as_int());
  c.d_rel = t.get_int("d_rel", 0);
  c.rel_extent = t.get_int("rel_extent", 0);
  c.positional = c.d_rel > 0 ? "relative" : "rope";
  c.log_scaling_n_floor = t.get_double("log_scaling_n_floor", 0);
  c.log_scaling_alpha = t.get_double("log_scaling_alpha", 0);
  c.logits_mup = t.get_double("logits_mup_width_multiplier", 1.0);
  c.use_embed_norm = t.get_bool("use_embed_norm", false);
  c.use_sconv = t.get_bool("use_sconv", false);
  c.sconv_kernel = t.get_int("sconv_kernel_size", 0);
  c.use_global_scale = t.get_bool("use_global_scale", false);
  c.shared_expert_sink = t.get_bool("shared_expert_sink", false);

  // Numerics: native BF16 weights, streamed and dequantized on the fly.
  c.dtype = DType::BF16;
  c.weight_dtype = dtype_from_string(t.get_string("torch_dtype", "bf16"));
  if (c.weight_dtype == DType::Unknown) c.weight_dtype = DType::BF16;

  c.tokenizer = "tiktoken";
  c.eos_token_id = top.get_int("eos_token_id", t.get_int("eos_token_id", -1));
  c.bos_token_id = top.get_int("bos_token_id", t.get_int("bos_token_id", -1));

  if (c.head_dim == 0 && c.n_heads > 0) c.head_dim = c.hidden_size / c.n_heads;
  c.validate();
  return c;
}

void ModelConfig::validate() const {
  auto require = [](bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("model config invalid: " + msg);
  };
  // config.json is untrusted input. The upper bounds are far above any real
  // model and keep every size product the engine computes inside int64_t.
  auto in = [](int64_t v, int64_t lo, int64_t hi) { return v >= lo && v <= hi; };
  require(in(hidden_size, 1, 1 << 20), "hidden_size must be in [1, 2^20]");
  require(in(n_layers, 1, 1 << 14), "layers must be in [1, 2^14]");
  require(in(n_heads, 1, 1 << 14), "n_heads must be in [1, 2^14]");
  require(in(vocab_size, 1, 1 << 24), "vocab_size must be in [1, 2^24]");
  require(in(head_dim, 1, 1 << 14), "head_dim must be in [1, 2^14]");
  require(in(max_seq_len, 1, 1 << 24), "max_seq_len must be in [1, 2^24]");
  require(in(n_kv_heads, 1, n_heads) && n_heads % n_kv_heads == 0,
          "n_kv_heads must divide n_heads");
  require(n_kv_heads_sliding == 0 || (in(n_kv_heads_sliding, 1, n_heads) && n_heads % n_kv_heads_sliding == 0),
          "n_kv_heads_sliding must divide n_heads");
  require(in(sliding_window, 0, 1 << 24), "sliding_window must be in [0, 2^24]");
  require(in(sconv_kernel, 0, 64), "sconv_kernel must be in [0, 64]");
  require(in(d_rel, 0, 1 << 14), "d_rel must be in [0, 2^14]");
  require(in(dense_intermediate, 0, 1 << 20), "intermediate_size must be in [0, 2^20]");
  require(in(first_k_dense, 0, n_layers), "first_k_dense must be in [0, layers]");
  for (int64_t id : local_layer_ids) require(in(id, 0, n_layers - 1), "local_layer_ids out of range");
  if (is_moe) {
    require(in(n_routed_experts, 1, 1 << 16), "MoE model needs experts in [1, 2^16]");
    require(n_active_experts > 0 && n_active_experts <= n_routed_experts,
            "active_experts must be in [1, experts]");
    require(in(n_shared_experts, 0, 1 << 10), "shared_experts must be in [0, 2^10]");
    require(in(moe_intermediate, 1, 1 << 20), "moe_intermediate must be in [1, 2^20]");
  }
}

std::string ModelConfig::to_json() const {
  Json j = Json::object();
  j["architecture"] = architecture;
  j["name"] = name;
  j["hidden_size"] = hidden_size;
  j["layers"] = n_layers;
  j["n_heads"] = n_heads;
  j["n_kv_heads"] = n_kv_heads;
  j["head_dim"] = head_dim;
  j["vocab_size"] = vocab_size;
  j["max_seq_len"] = max_seq_len;
  j["rms_norm_eps"] = rms_norm_eps;
  j["rope_theta"] = rope_theta;
  j["positional"] = positional;
  j["sliding_window"] = sliding_window;
  j["global_attn_every_n"] = global_attn_every_n;
  j["is_moe"] = is_moe;
  j["experts"] = n_routed_experts;
  j["active_experts"] = n_active_experts;
  j["shared_experts"] = n_shared_experts;
  j["moe_intermediate"] = moe_intermediate;
  j["intermediate_size"] = dense_intermediate;
  j["first_k_dense"] = first_k_dense;
  j["norm_topk_prob"] = norm_topk_prob;
  j["routed_scaling"] = routed_scaling;
  j["scoring_func"] = scoring_func;
  j["router_has_bias"] = router_has_bias;
  j["n_group"] = n_group;
  j["topk_group"] = topk_group;
  j["dtype"] = std::string(dtype_to_string(dtype));
  j["weight_dtype"] = std::string(dtype_to_string(weight_dtype));
  j["quant_group_size"] = quant_group_size;
  j["tokenizer"] = tokenizer;
  j["bos_token_id"] = bos_token_id;
  j["eos_token_id"] = eos_token_id;
  return j.dump(2);
}

}  // namespace aga
