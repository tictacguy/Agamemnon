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
  result.prefill_s = std::chrono::duration<double>(clock::now() - t0).count();
  AGA_INFO("prefill done in %.1fs; generating...", result.prefill_s);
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

  // Speculative decode: draft a short continuation cheaply (prompt-lookup over
  // the context), then VERIFY it in one expert-major batched pass. Each expert's
  // weights are read once for the whole batch, so K+1 tokens' worth of decode
  // share a single round of expert I/O — the win on an I/O-bound MoE. It is
  // exact: a draft is accepted only when it equals the token the model itself
  // samples at that position (verified against a copy of the raw logits, since
  // Sampler mutates in place), so the output is bit-identical to plain decode for
  // greedy and distribution-identical for sampling. Gated on spec_capable()
  // (int4 experts, no short-conv state to unwind); AGA_NO_SPEC disables it.
  // OPT-IN (AGA_SPEC=1): each round runs a batched forward of K+1 tokens with a
  // per-position lm_head, and rejected drafts stream extra experts — so it only
  // pays off when acceptance is high (repetitive/structured text) AND decode is
  // I/O-bound. On free-form prose or compute-bound decode it is a net slowdown,
  // so it is OFF by default; enable it and measure with `agamemnon evaluate`.
  const bool spec = engine.spec_capable() && std::getenv("AGA_SPEC");
  int spec_k = 4;  // drafted tokens per round
  if (const char* c = std::getenv("AGA_SPEC_K")) { int v = std::atoi(c); if (v >= 0) spec_k = v; }
  const int max_ng = 3;  // longest context n-gram to match for the draft
  if (spec) AGA_INFO("decode: speculative on (k=%d)", spec_k);

  auto gt0 = clock::now();
  auto st_before = engine.expert_stats();
  std::vector<double> step_ms;  // per model-forward latency, for the tail detector
  uint64_t drafted = 0, accepted_toks = 0, rounds = 0, model_pos = 0;

  // Prompt-lookup draft: find the most recent earlier occurrence of the last
  // n-gram in `history` and propose the tokens that followed it. No draft model;
  // strong on the repetitive/structured spans where decode I/O hurts most.
  auto draft_lookup = [&](std::vector<int>& out, int k) {
    out.clear();
    const int H = (int)history.size();
    for (int ng = std::min(max_ng, H - 1); ng >= 1 && out.empty(); --ng) {
      for (int i = H - ng - 1; i >= 0; --i) {              // most-recent match first
        bool eq = true;
        for (int j = 0; j < ng; ++j) if (history[i + j] != history[H - ng + j]) { eq = false; break; }
        if (!eq) continue;
        for (int j = 0; j < k && i + ng + j < H; ++j) out.push_back(history[i + ng + j]);
        break;
      }
    }
  };

  std::vector<float> probe(cfg.vocab_size);   // scratch: verify against a copy
  std::vector<float> all_logits;              // [B * vocab]
  std::vector<int> draft, batch;
  bool done = false;

  // Adaptive throttle: a rejected draft still streams the experts its wrong
  // tokens route to, so speculating on unpredictable text can COST I/O. Track an
  // EMA of the per-round acceptance fraction and pause drafting when it falls
  // below the floor (re-probing every 16th round so we re-engage the moment the
  // text turns repetitive again). Free when it doesn't help, big win when it does.
  double accept_ema = 1.0;
  const double kSpecFloor = 0.15;

  // Emit one token (decode text, stream, count, stop-checks). Returns false when
  // generation should end; records finish_reason.
  auto emit = [&](int id) -> bool {
    std::string piece = tok.decode_token(id);
    result.text += piece;
    result.completion_tokens++;
    history.push_back(id);
    if (on_piece && !on_piece(piece)) { result.finish_reason = "stop"; return false; }
    if (result.completion_tokens >= opts.max_tokens) { result.finish_reason = "length"; return false; }
    if (engine.position() >= engine.max_context() - 1) { result.finish_reason = "length"; return false; }
    return true;
  };

  while (!done && result.completion_tokens < opts.max_tokens) {
    // Sample the real next token from the distribution we currently hold.
    int next = sampler.sample(logits.data(), cfg.vocab_size, history);
    if (is_stop(next)) { result.finish_reason = "stop"; break; }
    if (!emit(next)) break;

    // Draft a continuation; if we have one, verify it in a single batch. Skip
    // drafting when the rolling acceptance is poor (but re-probe periodically).
    const bool warm = accept_ema >= kSpecFloor || (rounds % 16 == 0);
    const int room = (int)(engine.max_context() - 1 - engine.position());  // KV slots left
    const int k = (spec && warm) ? std::min(spec_k, std::max(0, room - 1)) : 0;
    if (k > 0) draft_lookup(draft, k); else draft.clear();

    if (draft.empty()) {
      auto tt = clock::now();
      engine.forward(next, logits.data());        // ordinary single step
      step_ms.push_back(std::chrono::duration<double>(clock::now() - tt).count() * 1e3);
      model_pos += 1;
      continue;
    }

    const int m = (int)draft.size();
    const int B = m + 1;                           // [next, draft_0 .. draft_{m-1}]
    batch.clear(); batch.push_back(next);
    batch.insert(batch.end(), draft.begin(), draft.end());
    all_logits.assign((size_t)B * cfg.vocab_size, 0.0f);

    const int64_t base = engine.position();        // pos before running the batch
    auto tt = clock::now();
    engine.forward_batch_logits(batch.data(), B, all_logits.data());
    step_ms.push_back(std::chrono::duration<double>(clock::now() - tt).count() * 1e3);
    model_pos += B; rounds++; drafted += m;

    // all_logits[j] predicts the token AFTER batch[j]: j=0 follows `next` (→
    // compare draft[0]); j=a follows draft[a-1] (→ compare draft[a]).
    int acc = 0;
    for (; acc < m; ++acc) {
      std::copy_n(&all_logits[(size_t)acc * cfg.vocab_size], cfg.vocab_size, probe.data());
      int t = sampler.sample(probe.data(), cfg.vocab_size, history);  // sample from a COPY
      if (t != draft[acc]) break;                  // model would pick t, not draft[acc]
      accepted_toks++;
      if (is_stop(draft[acc])) { result.finish_reason = "stop"; done = true; break; }
      if (!emit(draft[acc])) { done = true; break; }
    }
    accept_ema = 0.9 * accept_ema + 0.1 * ((double)acc / m);  // rolling draft quality
    if (done) break;

    // Carry the RAW (unmutated) distribution for the next round's first sample —
    // all_logits[acc] is the divergence point (or the bonus, when acc==m). On a
    // partial accept, rewind the KV cursor to drop the rejected drafts.
    if (acc < m) engine.rewind(base + 1 + acc);
    std::copy_n(&all_logits[(size_t)acc * cfg.vocab_size], cfg.vocab_size, logits.data());
  }
  double gs = std::chrono::duration<double>(clock::now() - gt0).count();
  AGA_INFO("generated %d tokens in %.1fs (%.2f tok/s)", result.completion_tokens, gs,
           result.completion_tokens / (gs > 0 ? gs : 1));
  if (spec && rounds > 0) {
    // tokens-per-model-forward > 1 means we emitted more tokens than we paid
    // expert-I/O rounds for — the speculative win. accept% is draft quality.
    AGA_INFO("decode speculative: %.0f%% drafts accepted (%llu/%llu) | %.2f tokens/forward over %llu rounds",
             drafted ? 100.0 * accepted_toks / drafted : 0.0,
             (unsigned long long)accepted_toks, (unsigned long long)drafted,
             model_pos ? (double)result.completion_tokens / model_pos : 1.0,
             (unsigned long long)rounds);
  }
  result.decode_s = gs;
  result.spec_accept_rate = drafted ? (double)accepted_toks / drafted : 0.0;
  result.tokens_per_forward = model_pos ? (double)result.completion_tokens / model_pos : 1.0;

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
    result.decode_p50_ms = pct(0.50); result.decode_p90_ms = pct(0.90); result.decode_p99_ms = pct(0.99);
    result.expert_hit_rate = acqs ? (double)hits / acqs : 1.0;
    result.decode_gb_streamed = gb;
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
