// aga-run — load a model and generate from a prompt, streaming to stdout.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
#include <fcntl.h>
#include <dirent.h>
#include <sys/ioctl.h>
#include <sys/stat.h>

#include "aga/engine.hpp"
#include "aga/generate.hpp"
#include "aga/log.hpp"
#include "aga/sampler.hpp"
#include "aga/tokenizer.hpp"

using namespace aga;

int run_self_check(const std::string& model_dir);  // defined in selfcheck.cpp

// A braille spinner on stderr, shown while the engine loads and prefills (which
// are otherwise silent once the INFO logs are hidden) — cleared on the first
// generated token. Active only on a TTY in quiet mode.
namespace {
class Spinner {
 public:
  Spinner(const char* label, bool active) : active_(active) {
    if (!active_) return;
    th_ = std::thread([this, label] {
      static const char* fr[] = {"⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"};
      for (int i = 0; !stop_.load(std::memory_order_relaxed); ++i) {
        std::fprintf(stderr, "\r\033[K\033[38;2;0;159;227m%s\033[0m %s", fr[i % 10], label);
        std::fflush(stderr);
        std::this_thread::sleep_for(std::chrono::milliseconds(90));
      }
    });
  }
  void done() {
    if (!active_) return;
    active_ = false;
    stop_.store(true, std::memory_order_relaxed);
    if (th_.joinable()) th_.join();
    std::fprintf(stderr, "\r\033[K"); std::fflush(stderr);
  }
  ~Spinner() { done(); }
 private:
  std::atomic<bool> stop_{false};
  std::thread th_;
  bool active_;
};
}  // namespace

// A serving profile is a bundle of runtime knobs; explicit env always wins.
static void apply_profile(const std::string& profile, std::string& device) {
  // The full CUDA *engine* is still a stub; GPU acceleration comes from the MoE
  // offload seam (AGA_GPU=1), which runs on top of the CPU engine. So profiles
  // pin the CPU engine (an explicit --device cuda still overrides) and only turn
  // on the offload + tune the cache.
  if (device == "auto") device = "cpu";
  auto set_default = [](const char* k, const char* v) { if (!std::getenv(k)) setenv(k, v, 1); };
  // NB: GPU MoE offload (AGA_GPU) is NOT auto-enabled — the CUDA kernel does not
  // yet handle interleaved gate/up and is unvalidated, so it would corrupt output.
  // Set AGA_GPU=1 yourself only when the GPU path has been validated.
  if (profile == "fullspeed") {
    set_default("AGA_RAM_FRACT", "0.95");
  } else {  // balanced / fullquality
    set_default("AGA_RAM_FRACT", "0.90");
  }
}

static int term_cols() {
  struct winsize ws;
  if (ioctl(STDERR_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) return ws.ws_col;
  if (const char* c = std::getenv("COLUMNS")) { int v = std::atoi(c); if (v > 0) return v; }
  return 80;
}

// Live MoE routing heatmap for the chat REPL: a GitHub-contribution-style grid
// (rows = MoE layers used so far, columns = experts, shaded by how often each was
// routed to). Redraws from the engine's running heat, so it shows the routing
// schema *evolve* across the conversation. Rendered to stderr (the reply is on
// stdout). Colors via ANSI truecolor; columns auto-binned to the terminal width.
static void render_live_heatmap(const InferenceEngine& engine) {
  auto grid = engine.expert_heat();
  // Thematic depth regions (same as `inspect`): early=teal, middle=blue(#009fe3),
  // late=violet. Cell HUE = the layer's region; brightness = how hot the expert is.
  static const int BR[3] = {78, 0, 197}, BG[3] = {201, 159, 134}, BB[3] = {176, 227, 224};
  uint32_t mx = 0; unsigned long long total = 0;
  std::vector<int> moe;
  for (int l = 0; l < (int)grid.size(); ++l) {
    uint32_t s = 0;
    for (uint32_t v : grid[l]) { s += v; if (v > mx) mx = v; }
    if (s > 0) { moe.push_back(l); total += s; }
  }
  if (moe.empty() || mx == 0) { std::fprintf(stderr, "  [no routing recorded yet]\n"); return; }
  const int nexp = (int)grid[0].size();
  const int label_w = 5;
  const int avail = std::max(8, term_cols() - label_w - 2);
  const int binsz = std::max(1, (nexp + avail - 1) / avail);
  const int ncols = (nexp + binsz - 1) / binsz;
  auto cell = [&](uint32_t v, int band) -> std::string {
    if (v == 0) return "\033[38;5;236m·\033[0m";
    double f = std::log1p((double)v) / std::log1p((double)mx);   // 0..1
    double br = 0.45 + 0.55 * f;                                  // min-brightness floor
    char b[48];
    std::snprintf(b, sizeof b, "\033[38;2;%d;%d;%dm■\033[0m",
                  (int)(BR[band] * br), (int)(BG[band] * br), (int)(BB[band] * br));
    return b;
  };
  std::fprintf(stderr, "\n  expert routing heatmap — depth regions:  ");
  const char* nm[3] = {"early", "middle", "late"};
  for (int i = 0; i < 3; ++i)
    std::fprintf(stderr, "\033[38;2;%d;%d;%dm■\033[0m %s  ", BR[i], BG[i], BB[i], nm[i]);
  std::fprintf(stderr, "%s\n", binsz > 1 ? " (cells binned; brightness = usage)" : " (brightness = usage)");
  for (size_t r = 0; r < moe.size(); ++r) {
    const int l = moe[r];
    const int band = (int)(3.0 * r / moe.size());  // 0/1/2 by depth position
    std::string row;
    for (int c = 0; c < ncols; ++c) {
      uint32_t v = 0;
      for (int e = c * binsz; e < std::min(nexp, (c + 1) * binsz); ++e) v = std::max(v, grid[l][e]);
      row += cell(v, band < 3 ? band : 2);
    }
    std::fprintf(stderr, "  L%-3d %s\n", l, row.c_str());
  }
  std::vector<uint32_t> vals;
  for (int l : moe) for (uint32_t v : grid[l]) if (v > 0) vals.push_back(v);
  std::sort(vals.begin(), vals.end(), std::greater<uint32_t>());
  size_t kk = std::max<size_t>(1, vals.size() * 15 / 100);
  unsigned long long top = 0; for (size_t i = 0; i < kk && i < vals.size(); ++i) top += vals[i];
  std::fprintf(stderr, "  %llu routed selections \xc2\xb7 top 15%% of experts handled %.0f%% of routing\n\n",
               total, total ? 100.0 * top / total : 0.0);
}

// ---------------------------------------------------------------------------
// Interactive chat REPL: loads the model once, keeps the KV cache across turns
// (only the new turn's tokens are prefilled), streams the reply, and prints
// prefill/decode timing + throughput after each answer.
// ---------------------------------------------------------------------------
static int chat_repl(InferenceEngine& engine, const Tokenizer& tok,
                     const GenerationOptions& opts, const std::string& effort,
                     const std::string& profile, bool watch, bool quiet) {
  using clock = std::chrono::steady_clock;
  const ModelConfig& cfg = engine.config();
  const int64_t max_ctx = std::min<int64_t>(cfg.max_seq_len, 8192);
  engine.reset(max_ctx);
  std::vector<float> logits(cfg.vocab_size);
  std::vector<int> history;
  Sampler sampler(opts.sampling);
  const bool tty = isatty(fileno(stderr));

  auto is_stop = [&](int id) {
    return id == tok.eos_id() || (cfg.eos_token_id >= 0 && id == (int)cfg.eos_token_id);
  };
  // Feed a token sequence into the KV cache; logits only for the final token.
  // With a live heartbeat (elapsed time) so a slow I/O-bound prefill never looks
  // hung — the number ticking up is proof it's progressing.
  auto feed = [&](const std::vector<int>& ids, bool want_logits, bool show_prefill) {
    auto f0 = clock::now();
    for (size_t i = 0; i < ids.size(); ++i) {
      bool last = (i + 1 == ids.size());
      engine.forward(ids[i], (last && want_logits) ? logits.data() : nullptr);
      history.push_back(ids[i]);
      if (show_prefill && tty)
        std::fprintf(stderr, "\r\033[K  prefill %zu/%zu  (%.1fs)", i + 1, ids.size(),
                     std::chrono::duration<double>(clock::now() - f0).count()), std::fflush(stderr);
    }
    if (show_prefill && tty) std::fprintf(stderr, "\r\033[K");
  };

  std::fprintf(stderr,
      "\nagamemnon chat  [profile: %s | backend: %s]\n"
      "  type your message and press enter; '/reset' clears context, '/map' shows the\n"
      "  live expert routing heatmap%s, '/exit' quits.\n\n",
      profile.c_str(), engine.device(), watch ? " (auto after each turn)" : "");

  std::string line;
  bool first = true;
  while (true) {
    std::fprintf(stderr, "you> "); std::fflush(stderr);
    if (!std::getline(std::cin, line)) break;
    if (line == "/exit" || line == "/quit") break;
    if (line == "/reset") { engine.reset(max_ctx); history.clear(); first = true;
                            std::fprintf(stderr, "  [context cleared]\n\n"); continue; }
    if (line == "/map") { render_live_heatmap(engine); continue; }
    if (line.empty()) continue;

    // Build this turn's template fragment (BOS + effort system only on turn 1).
    std::string frag;
    if (first)
      frag += "<|message_system|><|content_text|>Thinking effort level: " + effort + "<|end_message|>";
    frag += "<|message_user|><|content_text|>" + line + "<|end_message|><|message_model|>";
    std::vector<int> ids = tok.encode(frag, /*add_bos=*/first);
    first = false;

    if (engine.position() + (int64_t)ids.size() + opts.max_tokens >= max_ctx) {
      std::fprintf(stderr, "  [context full — use /reset]\n"); continue;
    }

    // Prefill only the new tokens (prior turns stay in the KV cache).
    auto tp0 = clock::now();
    Spinner think("Inkling is thinking…", quiet && tty);  // spins through prefill (quiet)
    feed(ids, /*want_logits=*/true, /*show_prefill=*/!(quiet && tty));  // heartbeat (verbose)
    double prefill_s = std::chrono::duration<double>(clock::now() - tp0).count();
    // Protect the hot working set built up so far from eviction by cold streaming.
    engine.pin_hot_experts(engine.expert_stats().capacity * 6 / 10);

    // Stream the reply. The spinner clears the moment the first token is ready.
    int gen = 0; std::string reply; bool first_tok = true;
    auto es0 = engine.expert_stats();  // to report decode expert-I/O below
    auto td0 = clock::now();
    for (int step = 0; step < opts.max_tokens; ++step) {
      int next = sampler.sample(logits.data(), cfg.vocab_size, history);
      if (is_stop(next)) break;
      std::string piece = tok.decode_token(next);
      if (first_tok) { think.done(); std::fprintf(stderr, "Inkling> "); std::fflush(stderr); first_tok = false; }
      std::fputs(piece.c_str(), stdout); std::fflush(stdout);
      reply += piece; history.push_back(next); ++gen;
      if (engine.position() >= engine.max_context() - 1) break;
      engine.forward(next, logits.data());
    }
    think.done();  // if we produced no tokens (immediate stop), clear the spinner
    double decode_s = std::chrono::duration<double>(clock::now() - td0).count();
    // Close the assistant turn in the KV cache so the next turn is well-formed.
    { std::vector<int> close = tok.encode("<|end_message|><|content_model_end_sampling|>", false);
      feed(close, false, false); }

    std::fputc('\n', stdout); std::fflush(stdout);
    // Expert-I/O for this turn's decode — the number that explains decode speed:
    // low hit% + high GB/tok = streaming cold experts from disk (I/O-bound).
    auto es1 = engine.expert_stats();
    const uint64_t acq = es1.acquires - es0.acquires, hit = es1.hits - es0.hits;
    const double gb = (double)(es1.bytes_streamed - es0.bytes_streamed) / 1e9;
    std::fprintf(stderr,
        "  --- %d prompt tok in %.1fs (%.2f tok/s prefill) | %d gen tok in %.1fs "
        "(%.2f tok/s) | ctx %lld/%lld\n"
        "      experts: %.0f%% cache hit · %.2f GB streamed (%.2f MB/tok)%s ---\n\n",
        (int)ids.size(), prefill_s, ids.size() / (prefill_s > 0 ? prefill_s : 1),
        gen, decode_s, gen / (decode_s > 0 ? decode_s : 1),
        (long long)engine.position(), (long long)max_ctx,
        acq ? 100.0 * hit / acq : 100.0, gb, gen ? gb * 1e3 / gen : 0.0,
        (acq && 100.0 * hit / acq < 80.0) ? "  ← I/O-bound: try int4-fse / AGA_TOPK=3 / int2" : "");
    if (watch) render_live_heatmap(engine);  // show the routing schema evolve
  }
  std::fprintf(stderr, "\n  bye.\n");
  return 0;
}

// ---------------------------------------------------------------------------
// score — teacher-forced scoring of a fixed text, for quality comparisons that
// go beyond the 96-token perplexity of `evaluate`. Feeds the text in chunks
// through the batched forward (expert-major, so each expert is read once per
// chunk) and writes one JSON line per predicted position: the true next token,
// its log-probability, and the top kTop log-probabilities. bench/score_compare.py
// turns two such files into perplexity, KL(reference || candidate) and top-1
// agreement. AGA_SCORE_CHUNK sets the chunk size (default 128).
// ---------------------------------------------------------------------------
static int score_text(InferenceEngine& engine, const Tokenizer& tok, const std::string& text_path,
                      const std::string& out_path) {
  constexpr int kTop = 16;
  std::FILE* in = std::fopen(text_path.c_str(), "rb");
  if (!in) { std::fprintf(stderr, "cannot read %s\n", text_path.c_str()); return 1; }
  std::string text;
  char buf[1 << 16];
  for (size_t got; (got = std::fread(buf, 1, sizeof(buf), in)) > 0;) text.append(buf, got);
  std::fclose(in);
  std::FILE* out = std::fopen(out_path.c_str(), "w");
  if (!out) { std::fprintf(stderr, "cannot write %s\n", out_path.c_str()); return 1; }

  const std::vector<int> ids = tok.encode(text, /*add_bos=*/true);
  const int N = (int)ids.size();
  const int64_t V = engine.config().vocab_size;
  int chunk = 128;
  if (const char* c = std::getenv("AGA_SCORE_CHUNK")) chunk = std::max(1, std::atoi(c));
  engine.reset(N + 1);
  std::vector<float> logits;
  double nll = 0.0;
  int scored = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (int start = 0; start + 1 < N; start += chunk) {
    // Positions start .. start+n-1 are fed; each predicts the following token.
    const int n = std::min(chunk, N - 1 - start);
    logits.resize((size_t)n * V);
    engine.forward_batch_logits(ids.data() + start, n, logits.data());
    for (int j = 0; j < n; ++j) {
      const float* L = logits.data() + (size_t)j * V;
      double mx = L[0];
      for (int64_t v = 1; v < V; ++v) mx = std::max(mx, (double)L[v]);
      double se = 0.0;
      for (int64_t v = 0; v < V; ++v) se += std::exp((double)L[v] - mx);
      const double lse = mx + std::log(se);
      std::vector<int> top(kTop);
      std::vector<int> order(V);
      for (int64_t v = 0; v < V; ++v) order[v] = (int)v;
      std::partial_sort(order.begin(), order.begin() + kTop, order.end(),
                        [&](int a, int b) { return L[a] > L[b]; });
      const int truth = ids[start + j + 1];
      const double lp = (double)L[truth] - lse;
      nll -= lp;
      ++scored;
      std::fprintf(out, "{\"i\":%d,\"t\":%d,\"lp\":%.6f,\"top\":[", start + j + 1, truth, lp);
      for (int r = 0; r < kTop; ++r)
        std::fprintf(out, "%s[%d,%.6f]", r ? "," : "", order[r], (double)L[order[r]] - lse);
      std::fprintf(out, "]}\n");
    }
    std::fflush(out);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[score] %d/%d tokens, ppl so far %.3f, %.2f tok/s\n", scored, N - 1,
                 std::exp(nll / scored), scored / (secs > 0 ? secs : 1));
  }
  std::fclose(out);
  std::printf("score: %d tokens, perplexity %.4f\n", scored, scored ? std::exp(nll / scored) : 0.0);
  return 0;
}

// ---------------------------------------------------------------------------
// evaluate — a self-contained benchmark suite users can run to see how Inkling
// performs on THEIR hardware: quality (perplexity on a fixed passage, comparable
// across quantization levels) + throughput (prefill/decode tok/s, per-token
// latency percentiles, expert-cache hit rate, GB streamed, speculative gain).
// ---------------------------------------------------------------------------
static int evaluate(InferenceEngine& engine, const Tokenizer& tok,
                    const std::string& model_dir, int decode_tokens) {
  using clock = std::chrono::steady_clock;
  const ModelConfig& cfg = engine.config();

  // Neutral English prose — fixed so perplexity is comparable run-to-run and
  // across quantization levels of the same model (lower = the quant kept more of
  // the model's predictive quality). It is NOT comparable across different models.
  static const char* kPassage =
      "The history of science is the study of how the natural world has been "
      "understood over the centuries. Early astronomers charted the motions of the "
      "planets long before anyone could explain why they moved as they did. The "
      "invention of the telescope and the microscope opened realms that unaided "
      "senses could never reach, and each new instrument reshaped what people "
      "believed to be true. Progress rarely followed a straight line: ideas were "
      "proposed, tested, discarded, and revived, and a theory was only as good as "
      "the evidence that supported it. What endures is the method itself, patient "
      "and self-correcting, turning careful observation into durable knowledge.";

  std::vector<int> ids = tok.encode(kPassage, /*add_bos=*/true);
  const int ppl_cap = 96;                       // bound teacher-forcing on slow HW
  if ((int)ids.size() > ppl_cap) ids.resize(ppl_cap);
  const int N = (int)ids.size();
  if (N < 4) { std::fprintf(stderr, "[eval] passage tokenized too short\n"); return 1; }

  // Each section is printed the moment it's ready (stdout), and a live counter
  // streams to stderr while the slow phases run — so on an I/O-bound box the user
  // sees continuous progress instead of a multi-minute silent hang.
  const bool tty = isatty(fileno(stderr));
  std::printf("\n┌─ agamemnon evaluate ────────────────────────────────────────\n");
  std::printf("│ model      %s\n", model_dir.c_str());
  std::printf("│ backend    %s\n", engine.device());
  std::printf("│ arch       %lld layers · hidden %lld · %lld routed experts (top-%lld) + %lld shared\n",
              (long long)cfg.n_layers, (long long)cfg.hidden_size,
              (long long)cfg.n_routed_experts, (long long)cfg.n_active_experts,
              (long long)cfg.n_shared_experts);
  std::printf("├─ quality ───────────────────────────────────────────────────\n");
  std::fflush(stdout);

  // --- Quality: perplexity via teacher forcing (feed the true tokens) ---
  const int64_t ctx = std::min<int64_t>(cfg.max_seq_len, N + decode_tokens + 8);
  engine.reset(ctx);
  std::vector<float> logits(cfg.vocab_size);
  double nll = 0.0; int cnt = 0;
  auto pt0 = clock::now();
  for (int i = 0; i < N; ++i) {
    engine.forward(ids[i], logits.data());
    if (i + 1 < N) {
      const float* L = logits.data();
      double m = L[0];
      for (int v = 1; v < cfg.vocab_size; ++v) if (L[v] > m) m = L[v];
      double se = 0.0;
      for (int v = 0; v < cfg.vocab_size; ++v) se += std::exp((double)L[v] - m);
      nll += (m + std::log(se)) - (double)L[ids[i + 1]];  // -log p(true next)
      ++cnt;
      double secs = std::chrono::duration<double>(clock::now() - pt0).count();
      std::fprintf(stderr, "%s  perplexity  %d/%d tokens  (ppl so far %.2f, %.2f tok/s)%s",
                   tty ? "\r\033[K" : "", i + 1, N - 1, std::exp(nll / cnt),
                   secs > 0 ? (i + 1) / secs : 0.0, tty ? "" : "\n");
      std::fflush(stderr);
    }
  }
  double ppl = cnt ? std::exp(nll / cnt) : 0.0;
  if (tty) std::fprintf(stderr, "\r\033[K");
  std::printf("│ perplexity %.3f   (fixed passage; lower is better; compare across quant)\n", ppl);
  std::printf("├─ throughput ────────────────────────────────────────────────\n");
  std::fflush(stdout);

  // --- Throughput: real decode path (batched prefill + speculative decode). It
  // logs its own prefill/decode progress to stderr via the INFO logger. ---
  GenerationOptions g;
  g.max_tokens = decode_tokens;
  g.sampling.temperature = 0.0f;   // greedy: deterministic, comparable
  auto r = generate(engine, tok, ids, g, nullptr);

  const auto st = engine.expert_stats();
  const double prefill_tps = r.prefill_s > 0 ? N / r.prefill_s : 0.0;
  const double decode_tps = r.decode_s > 0 ? r.completion_tokens / r.decode_s : 0.0;
  const size_t total_experts =
      (size_t)(cfg.n_layers - cfg.first_k_dense) * cfg.n_routed_experts;
  std::printf("│ prefill    %.2f tok/s   (%d tokens in %.2fs, batched expert-major)\n",
              prefill_tps, N, r.prefill_s);
  std::printf("│ decode     %.2f tok/s   (%d tokens in %.2fs)\n",
              decode_tps, r.completion_tokens, r.decode_s);
  std::printf("│ latency    p50 %.0f ms · p90 %.0f ms · p99 %.0f ms  per model forward\n",
              r.decode_p50_ms, r.decode_p90_ms, r.decode_p99_ms);
  std::printf("│ speculative %.0f%% drafts accepted · %.2f tokens/forward%s\n",
              100.0 * r.spec_accept_rate, r.tokens_per_forward,
              r.tokens_per_forward > 1.05 ? "  (amortizing expert I/O)" : "");
  std::printf("│ expert I/O %.0f%% cache hit · %.2f GB streamed during decode\n",
              100.0 * r.expert_hit_rate, r.decode_gb_streamed);
  std::printf("│ resident   %zu / %zu experts cached (%.0f%%)%s\n",
              std::min(st.resident, total_experts), total_experts,
              total_experts ? 100.0 * std::min(st.resident, total_experts) / total_experts : 100.0,
              st.resident >= total_experts ? "  — full set fits (compute-bound)" : "  — streams the rest (I/O-bound)");
  std::printf("└──────────────────────────────────────────────────────────────\n");
  std::fflush(stdout);
  return 0;
}

// ---------------------------------------------------------------------------
// autotune — pick the number of active experts/token that hits a throughput
// target on THIS hardware, losing the least precision. Decode is I/O-bound, so
// time/token ≈ a + b·(experts/token): measure at full-k and half-k, fit the
// line, solve for the target, and keep the LARGEST expert count that reaches it
// (dropping only the lowest-gate-weight experts). Writes AGA_TOPK to `tune_out`
// so `agamemnon chat/serve` apply it automatically.
// ---------------------------------------------------------------------------
// Write the tune result (or a full-precision marker) that chat/serve source.
static void write_tune(const std::string& path, int64_t rec, int64_t k) {
  if (path.empty()) return;
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return;
  if (rec >= k || rec < 1) std::fprintf(f, "# autotune: full precision (no expert cap)\n");
  else std::fprintf(f, "AGA_TOPK=%lld\n", (long long)rec);
  std::fclose(f);
}

static int autotune(InferenceEngine& engine, const Tokenizer& tok,
                    double target, double size_gb, const std::string& tune_out) {
  using clock = std::chrono::steady_clock;
  const ModelConfig& cfg = engine.config();
  const int64_t k = cfg.n_active_experts;
  if (k <= 1) {
    std::fprintf(stderr, "[autotune] model runs %lld expert(s)/token — nothing to size.\n", (long long)k);
    return 0;
  }

  // Active-parameter model (config only): the expert part scales with experts/tok;
  // attention + dense + embedding are ALWAYS active (the floor you can't shrink by
  // routing fewer experts).
  const double per_expert = 3.0 * cfg.moe_intermediate * cfg.hidden_size;   // w13 + w2
  const double nmoe = (double)std::max<int64_t>(0, cfg.n_layers - cfg.first_k_dense);
  const double fixed = (double)cfg.n_layers * 2.0 * cfg.hidden_size * (cfg.q_dim() + cfg.kv_dim())
                     + (double)cfg.first_k_dense * 3.0 * cfg.dense_intermediate * cfg.hidden_size
                     + (double)cfg.vocab_size * cfg.hidden_size;
  auto activeB = [&](int64_t ke) { return (fixed + (double)(ke + cfg.n_shared_experts) * per_expert * nmoe) / 1e9; };
  const double fullB = activeB(k);
  // QUALITY FLOOR: the model was trained top-k; dropping to 1-2 experts produces
  // word-salad (only the highest-gate experts carry coherent signal). Never auto-
  // recommend below ~half of k — that keeps most of the gate mass. This is a
  // heuristic; verify quality with `agamemnon evaluate` (perplexity).
  const int64_t keff_floor = std::max<int64_t>(2, (k + 1) / 2);
  const double qminB = activeB(keff_floor);

  // --- size mode: pick experts/token for a target active-parameter budget.
  // Instant (pure arithmetic, no measurement).
  if (size_gb > 0) {
    int64_t want = (size_gb >= fullB) ? k
                 : (int64_t)std::llround((size_gb * 1e9 - fixed) / (per_expert * nmoe)) - cfg.n_shared_experts;
    int64_t rec = std::max<int64_t>(keff_floor, std::min<int64_t>(k, want));
    std::printf("\n┌─ agamemnon autotune (size) ─────────────────────────────────\n");
    std::printf("│ requested   ~%.0fB active\n", size_gb);
    std::printf("│ full model  %lld experts/token (~%.0fB active)\n", (long long)k, fullB);
    std::printf("│ quality min %lld experts/token (~%.0fB active — below this it degrades badly)\n",
                (long long)keff_floor, qminB);
    std::printf("├──────────────────────────────────────────────────────────────\n");
    std::printf("│ → Inkling ~%.0fB active   %lld experts/token\n", activeB(rec), (long long)rec);
    if (want < keff_floor)
      std::printf("│ NOTIFY      ~%.0fB would need top-%lld, which wrecks quality — clamped to top-%lld (~%.0fB).\n"
                  "│             Fewer experts cuts I/O but the experts still STREAM from the %s-GB bank on\n"
                  "│             disk (active params change every token). For a genuinely smaller/faster model\n"
                  "│             that fits RAM, QUANTIZE (int2/mixed) — fewer bytes per expert, not fewer experts.\n",
                  size_gb, (long long)std::max<int64_t>(1, want), (long long)keff_floor, qminB, "550");
    write_tune(tune_out, rec, k);
    if (rec < k) std::printf("│ saved       AGA_TOPK=%lld → applied by chat/serve\n", (long long)rec);
    std::printf("└──────────────────────────────────────────────────────────────\n");
    std::fflush(stdout);
    return 0;
  }

  static const char* P = "The quick brown fox explains, step by step, how a mixture-of-experts "
                         "transformer routes each token to a handful of experts and why that helps.";
  std::vector<int> ids = tok.encode(P, /*add_bos=*/true);
  if ((int)ids.size() > 32) ids.resize(32);
  const int64_t ctx = std::min<int64_t>(cfg.max_seq_len, (int64_t)ids.size() + 80);

  std::vector<float> logits(cfg.vocab_size);
  auto argmax = [&]() { int b = 0; for (int v = 1; v < cfg.vocab_size; ++v) if (logits[v] > logits[b]) b = v; return b; };
  auto decode_median_ms = [&](int64_t keff, int M) -> double {
    engine.set_active_reduction(keff, 0.0);
    std::vector<double> ms;
    for (int i = 0; i < M && engine.position() < engine.max_context() - 1; ++i) {
      int nx = argmax();
      auto t0 = clock::now();
      engine.forward(nx, logits.data());
      ms.push_back(std::chrono::duration<double>(clock::now() - t0).count() * 1e3);
    }
    if (ms.empty()) return 0.0;
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];  // median: robust to a cold outlier
  };

  std::fprintf(stderr, "[autotune] target %.1f tok/s — prefilling %zu tokens + warming up "
               "(one-time; can take a couple of minutes on large models)...\n", target, ids.size());
  engine.reset(ctx);
  for (size_t i = 0; i < ids.size(); ++i)
    engine.forward(ids[i], (i + 1 == ids.size()) ? logits.data() : nullptr);
  engine.set_active_reduction(k, 0.0);
  for (int i = 0; i < 3 && engine.position() < engine.max_context() - 1; ++i) { int nx = argmax(); engine.forward(nx, logits.data()); }

  const int M = 6;
  std::fprintf(stderr, "[autotune] measuring %lld experts/token...\n", (long long)k);
  const double tA = decode_median_ms(k, M);
  const int64_t kB = std::max<int64_t>(1, k / 2);
  std::fprintf(stderr, "[autotune] measuring %lld experts/token...\n", (long long)kB);
  const double tB = decode_median_ms(kB, M);
  engine.set_active_reduction(0, 0.0);  // restore full precision

  const double Ttar = 1000.0 / target;  // target ms/token
  int64_t rec = k; double proj_ms = tA; std::string verdict; bool reachable = true;
  if (kB < k && tA > 0 && tB > 0 && tA != tB) {
    double b = (tA - tB) / double(k - kB);      // ms per expert
    double a = tA - b * k;                        // fixed ms (compute/shared/attention)
    if (b <= 0) { rec = k; verdict = "fewer experts didn't speed it up (compute-bound) — keep full precision"; }
    else {
      double keff = (Ttar - a) / b;
      if (keff >= k)      { rec = k; verdict = "target already met at full precision"; }
      else if (keff < 1)  { rec = 1; proj_ms = a + b * 1; reachable = (1000.0 / proj_ms >= target * 0.9);
                            verdict = "unreachable even at 1 expert/token — the fixed cost alone is too high"; }
      else { rec = (int64_t)std::llround(keff); if (rec >= k) rec = k - 1; if (rec < 1) rec = 1;
             proj_ms = a + b * rec; verdict = "reduce experts/token"; }
    }
  } else {  // single usable point → time ∝ experts through the origin
    double toksA = tA > 0 ? 1000.0 / tA : 0.0;
    double keff = toksA > 0 ? k * toksA / target : k;
    if (keff >= k)     { rec = k; verdict = "target already met at full precision"; }
    else if (keff < 1) { rec = 1; proj_ms = tA * (double)k / 1; reachable = false;
                         verdict = "unreachable even at 1 expert/token — the fixed cost alone is too high"; }
    else { rec = (int64_t)std::llround(keff); proj_ms = tA * (double)k / rec; verdict = "reduce experts/token"; }
  }
  // Enforce the quality floor: never drop below ~half of k (word-salad territory).
  // If hitting the target needed fewer than that, the target is out of reach at
  // acceptable quality — say so and don't persist a quality-wrecking cap.
  bool quality_capped = false;
  if (rec < keff_floor) { rec = keff_floor; quality_capped = true; reachable = false; proj_ms = 0.0; }
  const double proj_toks = proj_ms > 0 ? 1000.0 / proj_ms : 0.0;
  if (rec < k && !quality_capped && proj_toks < target * 0.9) reachable = false;

  std::printf("\n┌─ agamemnon autotune ────────────────────────────────────────\n");
  std::printf("│ target      %.1f tok/s\n", target);
  std::printf("│ measured    %lld experts/tok → %.2f tok/s   ·   %lld → %.2f tok/s\n",
              (long long)k, tA > 0 ? 1000.0 / tA : 0.0, (long long)kB, tB > 0 ? 1000.0 / tB : 0.0);
  std::printf("│ full model  %lld experts/token (~%.0fB active)\n", (long long)k, activeB(k));
  std::printf("├──────────────────────────────────────────────────────────────\n");
  if (rec >= k) {
    std::printf("│ → Inkling ~%.0fB   keep all %lld experts/token — %s\n",
                activeB(k), (long long)k, verdict.c_str());
  } else {
    std::printf("│ → Inkling ~%.0fB   %lld experts/token   (~%.2f tok/s projected)\n",
                activeB(rec), (long long)rec, proj_toks);
    std::printf("│             %s\n", verdict.c_str());
  }
  // Persist only a reduction that actually helps AND keeps quality — never
  // silently drop below the quality floor.
  write_tune(tune_out, (reachable ? rec : k), k);
  if (rec < k && reachable) std::printf("│ saved       AGA_TOPK=%lld → applied automatically by chat/serve\n", (long long)rec);
  if (!reachable) {
    std::printf("│ NOTIFY      can't hit %.1f tok/s without dropping below top-%lld (~%.0fB), which\n"
                "│             wrecks quality. Reducing experts cuts I/O but they still STREAM from the\n"
                "│             disk bank (active params change every token) — that's why it's slow even\n"
                "│             at a small active size, unlike a dense model that fits RAM.\n"
                "│             For real speed at quality, shrink the BYTES: build int4-fse (lossless,\n"
                "│             -27%% I/O) and/or int2 / mixed so the expert bank fits RAM.\n",
                target, (long long)keff_floor, qminB);
  }
  std::printf("└──────────────────────────────────────────────────────────────\n");
  std::fflush(stdout);
  return 0;
}

// ---------------------------------------------------------------------------
// doctor — a bounded, instrumented micro-run to diagnose "why is it slow / is it
// even progressing?" on a specific box. Prints: cold disk bandwidth, then a
// timed prefill + decode (per-token, GB streamed, cache hit%), then a verdict.
// Everything is capped so it always finishes — paste the output to get help.
// ---------------------------------------------------------------------------
static int doctor(InferenceEngine& engine, const Tokenizer& tok, const std::string& model_dir) {
  using clock = std::chrono::steady_clock;
  auto dur = [](clock::time_point t) { return std::chrono::duration<double>(clock::now() - t).count(); };
  const ModelConfig& cfg = engine.config();

  std::printf("\n┌─ agamemnon doctor ──────────────────────────────────────────\n");
  std::printf("│ model    %s\n", model_dir.c_str());
  auto st0 = engine.expert_stats();
  std::printf("│ experts  %zu resident / %zu cache capacity  (%.0f%%)\n",
              st0.resident, st0.capacity, st0.capacity ? 100.0 * st0.resident / st0.capacity : 0.0);

  // 1) Cold sequential disk read: biggest shard, drop from cache, pread ≤1 GB.
  std::string big; size_t bigsz = 0;
  if (DIR* d = opendir(model_dir.c_str())) {
    struct dirent* e;
    while ((e = readdir(d))) {
      std::string n = e->d_name;
      if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") {
        struct stat s{};
        if (stat((model_dir + "/" + n).c_str(), &s) == 0 && (size_t)s.st_size > bigsz) { bigsz = s.st_size; big = model_dir + "/" + n; }
      }
    }
    closedir(d);
  }
  double mbps = 0;
  if (!big.empty()) {
    std::fprintf(stderr, "  measuring cold disk read…\r");
    int fd = ::open(big.c_str(), O_RDONLY);
    if (fd >= 0) {
      const size_t cap = std::min<size_t>(bigsz, 1ull << 30);  // up to 1 GB
#ifdef POSIX_FADV_DONTNEED
      posix_fadvise(fd, 0, cap, POSIX_FADV_DONTNEED);  // force it off the page cache
#endif
      std::vector<char> buf(4u << 20);
      auto t = clock::now(); size_t got = 0; ssize_t r;
      while (got < cap && (r = pread(fd, buf.data(), std::min(buf.size(), cap - got), got)) > 0) got += r;
      double s = dur(t);
      mbps = s > 0 ? (got / 1e6) / s : 0.0;
      ::close(fd);
    }
    std::fprintf(stderr, "\r\033[K");
  }
  std::printf("│ disk     %.0f MB/s cold read  (%.1f GB shard sampled)\n", mbps, bigsz / 1e9);
  std::printf("├──────────────────────────────────────────────────────────────\n");

  // 2) Timed prefill + decode (bounded), with live per-token heartbeat.
  std::vector<int> ids = tok.encode("The quick brown fox jumps over the lazy dog and keeps running.", true);
  if ((int)ids.size() > 8) ids.resize(8);
  engine.reset((int64_t)ids.size() + 8);
  std::vector<float> logits(cfg.vocab_size);
  auto p0 = clock::now();
  for (size_t i = 0; i < ids.size(); ++i) {
    engine.forward(ids[i], (i + 1 == ids.size()) ? logits.data() : nullptr);
    std::fprintf(stderr, "  prefill %zu/%zu  (%.1fs)\r", i + 1, ids.size(), dur(p0)); std::fflush(stderr);
  }
  const double prefill_s = dur(p0);
  std::fprintf(stderr, "\r\033[K");
  std::printf("│ prefill  %zu tokens in %.1fs  (%.2f tok/s)\n", ids.size(), prefill_s,
              prefill_s > 0 ? ids.size() / prefill_s : 0.0);

  auto argmax = [&]() { int b = 0; for (int v = 1; v < cfg.vocab_size; ++v) if (logits[v] > logits[b]) b = v; return b; };
  auto sd = engine.expert_stats();
  const int DEC = 5;
  auto d0 = clock::now();
  for (int i = 0; i < DEC && engine.position() < engine.max_context() - 1; ++i) {
    int nx = argmax();
    auto tt = clock::now();
    engine.forward(nx, logits.data());
    std::fprintf(stderr, "  decode %d/%d  (%.1fs/tok)\r", i + 1, DEC, dur(tt)); std::fflush(stderr);
  }
  const double dec_s = dur(d0);
  std::fprintf(stderr, "\r\033[K");
  auto sd1 = engine.expert_stats();
  const uint64_t acq = sd1.acquires - sd.acquires, hit = sd1.hits - sd.hits;
  const double gb = (double)(sd1.bytes_streamed - sd.bytes_streamed) / 1e9;
  const double toks = dec_s > 0 ? DEC / dec_s : 0.0;
  const double hitpct = acq ? 100.0 * hit / acq : 100.0;
  const double eff_bw = dec_s > 0 ? gb * 1e3 / dec_s : 0.0;  // MB/s effective during decode
  std::printf("│ decode   %.2f tok/s  ·  %.0f%% cache hit  ·  %.2f GB streamed (%.2f GB/tok)\n",
              toks, hitpct, gb, DEC ? gb / DEC : 0.0);
  std::printf("│ eff. I/O %.0f MB/s during decode\n", eff_bw);
  std::printf("├──────────────────────────────────────────────────────────────\n");

  const bool io_bound = hitpct < 80.0 || (DEC && gb / DEC > 1.0);
  if (io_bound) {
    std::printf("│ VERDICT  I/O-bound — decode streams cold experts from disk.\n");
    std::printf("│          %.2f GB/token at %.0f MB/s ⇒ ~%.2f tok/s is the disk ceiling here.\n",
                DEC ? gb / DEC : 0.0, mbps > 0 ? mbps : eff_bw,
                (DEC && gb > 0) ? (mbps > 0 ? mbps : eff_bw) / (gb / DEC * 1e3) : toks);
    std::printf("│          Fix = stream FEWER bytes: build int2 / mixed (fit RAM) or int4-fse,\n");
    std::printf("│          and/or AGA_TOPK to run fewer experts. It is NOT hung — just slow.\n");
  } else {
    std::printf("│ VERDICT  compute-bound — the working set fits; this is about as fast as it gets.\n");
  }
  std::printf("└──────────────────────────────────────────────────────────────\n");
  std::fflush(stdout);
  return 0;
}

static void usage() {
  std::fprintf(stderr,
      "Usage: aga-run --model DIR (--prompt TEXT | --chat) [options]\n"
      "  --model DIR        model directory (native Inkling checkpoint)\n"
      "  --prompt TEXT      one-shot prompt text\n"
      "  --chat             interactive multi-turn chat REPL (streams + per-turn stats)\n"
      "  --watch            in chat, show the live expert routing heatmap each turn\n"
      "  --quiet / -q       hide the INFO logs; show a spinner until the first token\n"
      "  --verbose / -v     keep the INFO startup + resource-plan logs\n"
      "  --evaluate         run the benchmark suite (perplexity + throughput scorecard)\n"
      "  --doctor           diagnose speed on this box (disk BW + timed prefill/decode)\n"
      "  --autotune         size experts/token for --target tok/s (writes --tune-out)\n"
      "  --target F         autotune throughput target in tok/s (default 5)\n"
      "  --size F           autotune to ~F billion active params (instant, no measure)\n"
      "  --profile P        fullspeed | balanced | fullquality (tunes RAM/GPU/prefetch)\n"
      "  --effort F         chat thinking-effort level 0..0.99 (default 0.7)\n"
      "  --max-tokens N     max new tokens (default 128, chat 512)\n"
      "  --temp F           temperature (default 0.7, 0 = greedy)\n"
      "  --top-k N          top-k (default 40)\n"
      "  --top-p F          nucleus top-p (default 0.95)\n"
      "  --seed N           RNG seed (default random)\n"
      "  --no-bos           do not prepend BOS token\n"
      "  --device D         cpu | cuda | auto (default auto)\n"
      "  --self-check       validate the CUDA backend against CPU, then exit\n"
      "  --stats            print expert-manager stats at the end\n"
      "  --trace-out FILE   write a per-token routing trace (JSON lines, research)\n"
      "  --score FILE       teacher-force FILE and write per-token log-probs to --score-out\n");
}

static const char* arg(int argc, char** argv, int& i) {
  if (i + 1 >= argc) { usage(); std::exit(2); }
  return argv[++i];
}

int main(int argc, char** argv) {
  std::string model_dir, prompt, device = "auto", token_ids, profile, effort = "0.7", freq_out, imatrix_out, tune_out, trace_out, score_in, score_out;
  GenerationOptions opts;
  opts.max_tokens = 128;
  bool show_stats = false, self_check = false, chat = false, max_tokens_set = false, do_eval = false, watch = false, do_tune = false, do_doctor = false;
  double tune_target = 5.0, tune_size = 0.0;
  int quiet_flag = -1;  // -1 = auto (quiet on a TTY), 0 = verbose, 1 = quiet

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model") model_dir = arg(argc, argv, i);
    else if (a == "--token-ids") token_ids = arg(argc, argv, i);
    else if (a == "--prompt") prompt = arg(argc, argv, i);
    else if (a == "--chat") chat = true;
    else if (a == "--watch") watch = true;  // live routing heatmap in chat
    else if (a == "--quiet" || a == "-q") quiet_flag = 1;   // hide INFO logs + spinner
    else if (a == "--verbose" || a == "-v") quiet_flag = 0;  // keep the INFO logs
    else if (a == "--evaluate") do_eval = true;
    else if (a == "--autotune") do_tune = true;
    else if (a == "--doctor") do_doctor = true;
    else if (a == "--target") tune_target = std::atof(arg(argc, argv, i));
    else if (a == "--size") tune_size = std::atof(arg(argc, argv, i));  // target ~B active
    else if (a == "--tune-out") tune_out = arg(argc, argv, i);
    else if (a == "--profile") profile = arg(argc, argv, i);
    else if (a == "--effort") effort = arg(argc, argv, i);
    else if (a == "--max-tokens") { opts.max_tokens = std::atoi(arg(argc, argv, i)); max_tokens_set = true; }
    else if (a == "--temp") opts.sampling.temperature = std::atof(arg(argc, argv, i));
    else if (a == "--top-k") opts.sampling.top_k = std::atoi(arg(argc, argv, i));
    else if (a == "--top-p") opts.sampling.top_p = std::atof(arg(argc, argv, i));
    else if (a == "--seed") opts.sampling.seed = std::strtoull(arg(argc, argv, i), nullptr, 10);
    else if (a == "--no-bos") opts.add_bos = false;
    else if (a == "--device") device = arg(argc, argv, i);
    else if (a == "--self-check") self_check = true;
    else if (a == "--freq-out") freq_out = arg(argc, argv, i);  // calibration: dump expert usage
    else if (a == "--imatrix-out") imatrix_out = arg(argc, argv, i);  // calibration: activation energy
    else if (a == "--trace-out") trace_out = arg(argc, argv, i);  // research: per-token routing trace
    else if (a == "--score") score_in = arg(argc, argv, i);          // research: teacher-forced scoring
    else if (a == "--score-out") score_out = arg(argc, argv, i);
    else if (a == "--stats") show_stats = true;
    else if (a == "-h" || a == "--help") { usage(); return 0; }
    else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); usage(); return 2; }
  }
  if (model_dir.empty()) { usage(); return 2; }
  if (self_check) return run_self_check(model_dir);
  if (!profile.empty()) apply_profile(profile, device);
  else profile = "balanced";
  if (!score_in.empty() && score_out.empty()) { std::fprintf(stderr, "--score needs --score-out\n"); return 2; }
  if (!chat && !do_eval && !do_tune && !do_doctor && score_in.empty() && prompt.empty() && token_ids.empty()) { usage(); return 2; }
  if (chat && !max_tokens_set) opts.max_tokens = 512;  // longer replies by default in chat
  if (do_eval && !max_tokens_set) opts.max_tokens = 64;  // modest decode run for the benchmark

  // Quiet by default on an interactive terminal (hide the INFO startup logs and
  // show a spinner); --verbose keeps them; AGA_LOG_LEVEL still overrides.
  const bool tty_err = isatty(fileno(stderr));
  const bool quiet = quiet_flag == 1 || (quiet_flag == -1 && tty_err && !std::getenv("AGA_LOG_LEVEL"));
  if (quiet) set_log_level(LogLevel::Warn);

  try {
    std::unique_ptr<InferenceEngine> engine;
    std::unique_ptr<Tokenizer> tok;
    { Spinner sp("loading Inkling…", quiet && tty_err);
      engine = InferenceEngine::load(model_dir, device);
      tok = Tokenizer::load(model_dir, engine->config()); }
    if (!trace_out.empty() && !engine->enable_route_trace(trace_out)) {
      std::fprintf(stderr, "cannot write routing trace to %s (CPU backend only)\n", trace_out.c_str());
      return 1;
    }
    if (do_doctor) return doctor(*engine, *tok, model_dir);
    if (do_tune) return autotune(*engine, *tok, tune_target, tune_size, tune_out);
    if (do_eval) return evaluate(*engine, *tok, model_dir, opts.max_tokens);
    if (!score_in.empty()) return score_text(*engine, *tok, score_in, score_out);
    if (!imatrix_out.empty()) engine->enable_imatrix();  // calibrate activation energy
    if (chat) return chat_repl(*engine, *tok, opts, effort, profile, watch, quiet);

    std::vector<int> prompt_ids;
    if (!token_ids.empty()) {  // raw ids, bypass tokenizer (exact reference debugging)
      std::stringstream ss(token_ids); std::string t;
      while (std::getline(ss, t, ',')) if (!t.empty()) prompt_ids.push_back(std::atoi(t.c_str()));
    } else {
      prompt_ids = tok->encode(prompt, opts.add_bos);
    }
    if (!quiet) std::fprintf(stderr, "[aga] prompt: %zu tokens\n", prompt_ids.size());

    auto t0 = std::chrono::steady_clock::now();
    Spinner think("Inkling is thinking…", quiet && tty_err);
    auto result = generate(*engine, *tok, prompt_ids, opts, [&](const std::string& piece) {
      think.done();  // clear the spinner on the first streamed token
      std::fputs(piece.c_str(), stdout);
      std::fflush(stdout);
      return true;
    });
    think.done();
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();

    std::fputc('\n', stdout);
    std::fprintf(stderr, "[aga] %d tokens in %.2fs (%.2f tok/s), finish=%s\n",
                 result.completion_tokens, secs,
                 result.completion_tokens / (secs > 0 ? secs : 1), result.finish_reason.c_str());

    if (!freq_out.empty()) {
      engine->dump_expert_frequencies(freq_out);
      std::fprintf(stderr, "[aga] expert frequencies -> %s\n", freq_out.c_str());
    }
    if (!imatrix_out.empty()) {
      engine->dump_imatrix(imatrix_out);
      std::fprintf(stderr, "[aga] importance matrix -> %s\n", imatrix_out.c_str());
    }

    if (show_stats) {
      auto s = engine->expert_stats();
      std::fprintf(stderr,
          "[aga] experts: acquires=%llu hits=%llu misses=%llu evictions=%llu "
          "prefetches=%llu resident=%zu/%zu (%.2f GB) pinned=%zu\n",
          (unsigned long long)s.acquires, (unsigned long long)s.hits,
          (unsigned long long)s.misses, (unsigned long long)s.evictions,
          (unsigned long long)s.prefetches, s.resident, s.capacity,
          s.resident_bytes / 1e9, s.pinned);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[aga] error: %s\n", e.what());
    return 1;
  }
  return 0;
}
