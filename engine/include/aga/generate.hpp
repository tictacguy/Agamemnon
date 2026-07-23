// generate.hpp — autoregressive generation loop over a Model + Tokenizer.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "aga/engine.hpp"
#include "aga/sampler.hpp"
#include "aga/tokenizer.hpp"

namespace aga {

struct GenerationOptions {
  int max_tokens = 256;
  bool add_bos = true;
  SamplingParams sampling;
  std::vector<int> stop_tokens;  // extra stop ids beyond eos
};

struct GenerationResult {
  int prompt_tokens = 0;
  int completion_tokens = 0;
  std::string text;
  std::string finish_reason = "stop";  // "stop" | "length"

  // Benchmark telemetry (populated by generate(); used by `agamemnon evaluate`).
  double prefill_s = 0.0;              // wall time to prefill the prompt
  double decode_s = 0.0;              // wall time to generate the completion
  double decode_p50_ms = 0.0, decode_p90_ms = 0.0, decode_p99_ms = 0.0;  // per-forward latency
  double expert_hit_rate = 1.0;       // fraction of expert acquires served from cache
  double decode_gb_streamed = 0.0;    // GB read from disk during decode
  double spec_accept_rate = 0.0;      // fraction of speculative drafts accepted
  double tokens_per_forward = 1.0;    // decode tokens per model forward (>1 = speculative win)
};

// Streams decoded text deltas to `on_piece` (return false to stop early). The
// callback may be empty. Returns aggregate result.
GenerationResult generate(InferenceEngine& engine, const Tokenizer& tok,
                          const std::vector<int>& prompt_ids,
                          const GenerationOptions& opts,
                          const std::function<bool(const std::string&)>& on_piece);

}  // namespace aga
