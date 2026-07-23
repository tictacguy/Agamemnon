#include <cstdint>
#include "aga/generate.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>

#include "aga/log.hpp"

namespace aga {

GenerationResult generate(InferenceEngine& engine, const Tokenizer& tok,
                          const std::vector<int>& prompt_ids,
                          const GenerationOptions& opts,
                          const std::function<bool(const std::string&)>& on_piece) {
  const ModelConfig& cfg = engine.config();
  GenerationResult result;

  const int64_t need = static_cast<int64_t>(prompt_ids.size()) + opts.max_tokens + 1;
  const int64_t max_ctx = std::min<int64_t>(cfg.max_seq_len, std::max<int64_t>(need, 16));
  engine.reset(max_ctx);

  std::vector<float> logits(cfg.vocab_size);
  std::vector<int> history = prompt_ids;

  // Prefill: run every prompt token, but compute logits only for the last one
  // (skips the big lm_head projection on all the others). Progress is logged so
  // long cold-cache prefills are visible in the server log.
  using clock = std::chrono::steady_clock;
  const size_t N = prompt_ids.size();
  AGA_INFO("prefill: %zu prompt tokens", N);
  auto t0 = clock::now();
  // Batched prefill: process the prompt in chunks, computing each chunk's MoE
  // expert-major (each expert's weights read once for all the chunk's tokens
  // that route to it). Chunk size bounds the batch scratch. The engine falls
  // back to per-token internally when the batched path doesn't apply.
  // Hardware-driven chunk: bound the batch scratch (~per-token bytes = SwiGLU
  // buffers over the intermediate dim + int8 activations) to a modest budget, and
  // clamp to [32, 512]. Bigger chunks amortize expert weight reads better; the cap
  // keeps scratch small vs RAM. AGA_PREFILL_CHUNK overrides.
  size_t chunk;
  {
    const int64_t per_tok = cfg.moe_intermediate * 6 + cfg.hidden_size * 2 + 4096;  // bytes/token
    const size_t budget = 512ull << 20;  // 512 MB of batch scratch
    size_t cap = per_tok > 0 ? static_cast<size_t>(budget / per_tok) : 128;
    cap = std::min<size_t>(512, std::max<size_t>(32, cap));
    chunk = cap;
    if (const char* c = std::getenv("AGA_PREFILL_CHUNK")) { long v = std::atol(c); if (v > 0) chunk = (size_t)v; }
    AGA_INFO("prefill chunk = %zu tokens (batched expert-major)", chunk);
  }
  for (size_t i = 0; i < N; i += chunk) {
    const size_t m = std::min(chunk, N - i);
    auto tt = clock::now();
    engine.forward_batch(&prompt_ids[i], (int)m, (i + m == N) ? logits.data() : nullptr);
    double dt = std::chrono::duration<double>(clock::now() - tt).count();
    AGA_INFO("prefill %zu/%zu (%.2fs/tok, batch=%zu)", i + m, N, dt / m, m);
  }
  AGA_INFO("prefill done in %.1fs; generating...",
           std::chrono::duration<double>(clock::now() - t0).count());
  result.prompt_tokens = static_cast<int>(N);

  // Pin the hot working set established by the prompt so streaming cold experts
  // can't evict it (protects ~60% of the cache; the rest stays free to churn).
  engine.pin_hot_experts(engine.expert_stats().capacity * 6 / 10);

  auto is_stop = [&](int id) {
    if (id == tok.eos_id()) return true;
    if (cfg.eos_token_id >= 0 && id == static_cast<int>(cfg.eos_token_id)) return true;
    return std::find(opts.stop_tokens.begin(), opts.stop_tokens.end(), id) !=
           opts.stop_tokens.end();
  };

  Sampler sampler(opts.sampling);
  result.finish_reason = "length";

  auto gt0 = clock::now();
  auto st_before = engine.expert_stats();
  std::vector<double> step_ms;  // per-token decode latency, for the tail detector
  for (int step = 0; step < opts.max_tokens; ++step) {
    int next = sampler.sample(logits.data(), cfg.vocab_size, history);
    if (is_stop(next)) { result.finish_reason = "stop"; break; }

    std::string piece = tok.decode_token(next);
    result.text += piece;
    result.completion_tokens++;
    history.push_back(next);

    if (on_piece && !on_piece(piece)) { result.finish_reason = "stop"; break; }

    if (engine.position() >= engine.max_context() - 1) { result.finish_reason = "length"; break; }
    auto tt = clock::now();
    engine.forward(next, logits.data());
    double dt = std::chrono::duration<double>(clock::now() - tt).count();
    step_ms.push_back(dt * 1e3);
    AGA_INFO("decode %d/%d (%.2fs/tok)", step + 1, opts.max_tokens, dt);
  }
  double gs = std::chrono::duration<double>(clock::now() - gt0).count();
  AGA_INFO("generated %d tokens in %.1fs (%.2f tok/s)", result.completion_tokens, gs,
           result.completion_tokens / (gs > 0 ? gs : 1));

  // I/O telemetry for the decode phase: is it stalling on cold expert loads, and
  // are the streamed reads overlapping compute?
  if (!step_ms.empty()) {
    std::vector<double> s = step_ms;
    std::sort(s.begin(), s.end());
    auto pct = [&](double p) { return s[std::min(s.size() - 1, (size_t)(p * s.size()))]; };
    auto sa = engine.expert_stats();
    const int nt = result.completion_tokens > 0 ? result.completion_tokens : 1;
    const uint64_t loads = sa.misses - st_before.misses;
    const uint64_t acqs = sa.acquires - st_before.acquires;
    const uint64_t hits = sa.hits - st_before.hits;
    const double gb = (double)(sa.bytes_streamed - st_before.bytes_streamed) / 1e9;
    AGA_INFO("decode latency ms: p50=%.0f p90=%.0f p99=%.0f max=%.0f%s",
             pct(0.50), pct(0.90), pct(0.99), s.back(),
             pct(0.99) > 3 * pct(0.50) ? "  (cold-load tail — warm up / raise the cache / pin)" : "");
    AGA_INFO("decode experts: hit %.0f%% (%llu/%llu) | %.1f loads/tok | %.2f GB streamed (%.1f MB/tok)",
             acqs ? 100.0 * hits / acqs : 100.0, (unsigned long long)hits, (unsigned long long)acqs,
             (double)loads / nt, gb, gb * 1e3 / nt);
  }
  return result;
}

}  // namespace aga
