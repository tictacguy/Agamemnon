// sampler.hpp — logit -> token id sampling (greedy / temperature / top-k / top-p).
#pragma once
#include <cstdint>
#include <random>
#include <vector>

namespace aga {

struct SamplingParams {
  float    temperature = 0.7f;   // 0 => greedy/argmax
  int      top_k = 40;           // 0 => disabled
  float    top_p = 0.95f;        // 1 => disabled
  float    repeat_penalty = 1.1f;
  int      repeat_last_n = 64;   // window for the repetition penalty
  uint64_t seed = 0;             // 0 => random device
};

class Sampler {
 public:
  explicit Sampler(const SamplingParams& p);

  // Selects a token id from `logits` (length n). `history` holds previously
  // generated ids for the repetition penalty. Mutates `logits` in place.
  int sample(float* logits, int n, const std::vector<int>& history);

 private:
  SamplingParams p_;
  std::mt19937_64 rng_;
};

}  // namespace aga
