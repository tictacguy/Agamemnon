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
};

// Streams decoded text deltas to `on_piece` (return false to stop early). The
// callback may be empty. Returns aggregate result.
GenerationResult generate(InferenceEngine& engine, const Tokenizer& tok,
                          const std::vector<int>& prompt_ids,
                          const GenerationOptions& opts,
                          const std::function<bool(const std::string&)>& on_piece);

}  // namespace aga
