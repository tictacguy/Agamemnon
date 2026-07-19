#include <cstdint>
#include "aga/sampler.hpp"

#include <algorithm>
#include <cmath>

namespace aga {

Sampler::Sampler(const SamplingParams& p) : p_(p) {
  if (p_.seed == 0) {
    std::random_device rd;
    rng_.seed((static_cast<uint64_t>(rd()) << 32) ^ rd());
  } else {
    rng_.seed(p_.seed);
  }
}

int Sampler::sample(float* logits, int n, const std::vector<int>& history) {
  // Repetition penalty over the recent window.
  if (p_.repeat_penalty != 1.0f && p_.repeat_last_n > 0) {
    int start = std::max(0, static_cast<int>(history.size()) - p_.repeat_last_n);
    for (int i = start; i < static_cast<int>(history.size()); ++i) {
      int t = history[i];
      if (t < 0 || t >= n) continue;
      logits[t] = logits[t] > 0 ? logits[t] / p_.repeat_penalty
                                : logits[t] * p_.repeat_penalty;
    }
  }

  // Greedy path.
  if (p_.temperature <= 0.0f) {
    int best = 0;
    for (int i = 1; i < n; ++i) if (logits[i] > logits[best]) best = i;
    return best;
  }

  // Build (prob, id) candidates with temperature scaling.
  std::vector<std::pair<float, int>> cand(n);
  float mx = logits[0];
  for (int i = 1; i < n; ++i) mx = std::max(mx, logits[i]);
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    float p = std::exp((logits[i] - mx) / p_.temperature);
    cand[i] = {p, i};
    sum += p;
  }
  for (auto& c : cand) c.first = static_cast<float>(c.first / sum);

  // top-k
  int k = p_.top_k > 0 ? std::min(p_.top_k, n) : n;
  std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                    [](auto& a, auto& b) { return a.first > b.first; });
  cand.resize(k);

  // top-p (nucleus)
  if (p_.top_p < 1.0f) {
    float cum = 0.0f;
    size_t keep = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
      cum += cand[i].first;
      if (cum >= p_.top_p) { keep = i + 1; break; }
    }
    cand.resize(keep);
  }

  // Renormalize and sample.
  double z = 0.0;
  for (auto& c : cand) z += c.first;
  std::uniform_real_distribution<double> dist(0.0, z);
  double r = dist(rng_);
  double acc = 0.0;
  for (auto& c : cand) {
    acc += c.first;
    if (r <= acc) return c.second;
  }
  return cand.back().second;
}

}  // namespace aga
