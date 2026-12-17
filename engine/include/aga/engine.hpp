// engine.hpp — the inference engine interface shared by the CPU and CUDA paths.
//
// The generation loop and the server talk to this, not to a concrete backend,
// so selecting CPU vs GPU is a one-line change and the rest of the stack is
// identical. Each engine owns one decoding sequence's state (KV cache + pos);
// the server serializes requests, so a single active sequence is enough today.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "aga/config.hpp"
#include "aga/expert_manager.hpp"

namespace aga {

class InferenceEngine {
 public:
  virtual ~InferenceEngine() = default;

  virtual const ModelConfig& config() const = 0;

  // Start a fresh sequence with room for `max_ctx` tokens (clears KV cache).
  virtual void reset(int64_t max_ctx) = 0;

  // Decode one token at the current position; write vocab logits (host memory)
  // and advance the position.
  virtual void forward(int64_t token, float* logits) = 0;

  virtual int64_t position() const = 0;
  virtual int64_t max_context() const = 0;
  virtual ExpertManagerStats expert_stats() const = 0;
  virtual const char* device() const = 0;  // "cpu" | "cuda"

  // Pin the N hottest experts so a burst of cold reads can't evict the working
  // set the conversation keeps reusing. No-op on backends without paging.
  virtual void pin_hot_experts(size_t /*n*/) {}

  // Prefill a batch of tokens at once (expert-major MoE: each weight row is read
  // once and reused across all the batch's tokens routed to that expert). Writes
  // logits only for the last token. Default: fall back to a per-token loop.
  virtual void forward_batch(const int* tokens, int n, float* last_logits) {
    for (int i = 0; i < n; ++i) forward(tokens[i], i + 1 == n ? last_logits : nullptr);
  }

  // Batched forward writing logits for EVERY position (logits_per_pos is
  // [n * vocab]). Used by speculative decode to verify a drafted continuation in
  // one expert-major pass. Default: a per-token loop (no I/O amortization).
  virtual void forward_batch_logits(const int* tokens, int n, float* logits_per_pos) {
    const int64_t v = config().vocab_size;
    for (int i = 0; i < n; ++i) forward(tokens[i], logits_per_pos + (size_t)i * v);
  }

  // Rewind the KV write cursor to `new_pos` after a partially-rejected
  // speculative batch (stale KV beyond it is overwritten on the next forward).
  virtual void rewind(int64_t /*new_pos*/) {}

  // True if batched verify actually amortizes expert I/O (int4 experts, no
  // short-conv state to unwind) — i.e. speculative decode is worth enabling.
  virtual bool spec_capable() const { return false; }

  // Dump per-expert selection counts (for the mixed-precision calibrator).
  virtual void dump_expert_frequencies(const std::string& /*path*/) {}

  // Live per-(layer,expert) heat grid for the terminal heatmap (chat --watch).
  virtual std::vector<std::vector<uint32_t>> expert_heat() const { return {}; }

  // Override active-expert reduction at runtime (used by `--autotune` to sweep
  // experts/token). topk>0 caps; topp in (0,1) adaptive; (0,0) = trained k.
  virtual void set_active_reduction(int64_t /*topk*/, double /*topp*/) {}

  // Importance-matrix calibration (activation-aware quantization).
  virtual void enable_imatrix() {}
  virtual void dump_imatrix(const std::string& /*path*/) {}

  // Per-token routing trace for offline cache/prefetch analysis (research).
  virtual bool enable_route_trace(const std::string& /*path*/) { return false; }

  // Loads a model and picks a backend. `device` is "cpu", "cuda", or "auto"
  // (CUDA if built with -DAGA_CUDA and a GPU is present, else CPU).
  static std::unique_ptr<InferenceEngine> load(const std::string& model_dir,
                                               const std::string& device = "auto");
};

}  // namespace aga
