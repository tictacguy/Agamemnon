// aga-run — load a model and generate from a prompt, streaming to stdout.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>

#include "aga/engine.hpp"
#include "aga/generate.hpp"
#include "aga/log.hpp"
#include "aga/tokenizer.hpp"

using namespace aga;

int run_self_check(const std::string& model_dir);  // defined in selfcheck.cpp

static void usage() {
  std::fprintf(stderr,
      "Usage: aga-run --model DIR --prompt TEXT [options]\n"
      "  --model DIR        model directory (model.json + weights/)\n"
      "  --prompt TEXT      prompt text\n"
      "  --max-tokens N     max new tokens (default 128)\n"
      "  --temp F           temperature (default 0.7, 0 = greedy)\n"
      "  --top-k N          top-k (default 40)\n"
      "  --top-p F          nucleus top-p (default 0.95)\n"
      "  --seed N           RNG seed (default random)\n"
      "  --no-bos           do not prepend BOS token\n"
      "  --device D         cpu | cuda | auto (default auto)\n"
      "  --self-check       validate the CUDA backend against CPU, then exit\n"
      "  --stats            print expert-manager stats at the end\n");
}

static const char* arg(int argc, char** argv, int& i) {
  if (i + 1 >= argc) { usage(); std::exit(2); }
  return argv[++i];
}

int main(int argc, char** argv) {
  std::string model_dir, prompt, device = "auto", token_ids;
  GenerationOptions opts;
  opts.max_tokens = 128;
  bool show_stats = false, self_check = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--model") model_dir = arg(argc, argv, i);
    else if (a == "--token-ids") token_ids = arg(argc, argv, i);
    else if (a == "--prompt") prompt = arg(argc, argv, i);
    else if (a == "--max-tokens") opts.max_tokens = std::atoi(arg(argc, argv, i));
    else if (a == "--temp") opts.sampling.temperature = std::atof(arg(argc, argv, i));
    else if (a == "--top-k") opts.sampling.top_k = std::atoi(arg(argc, argv, i));
    else if (a == "--top-p") opts.sampling.top_p = std::atof(arg(argc, argv, i));
    else if (a == "--seed") opts.sampling.seed = std::strtoull(arg(argc, argv, i), nullptr, 10);
    else if (a == "--no-bos") opts.add_bos = false;
    else if (a == "--device") device = arg(argc, argv, i);
    else if (a == "--self-check") self_check = true;
    else if (a == "--stats") show_stats = true;
    else if (a == "-h" || a == "--help") { usage(); return 0; }
    else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); usage(); return 2; }
  }
  if (model_dir.empty()) { usage(); return 2; }
  if (self_check) return run_self_check(model_dir);
  if (prompt.empty() && token_ids.empty()) { usage(); return 2; }

  try {
    auto engine = InferenceEngine::load(model_dir, device);
    auto tok = Tokenizer::load(model_dir, engine->config());

    std::vector<int> prompt_ids;
    if (!token_ids.empty()) {  // raw ids, bypass tokenizer (exact reference debugging)
      std::stringstream ss(token_ids); std::string t;
      while (std::getline(ss, t, ',')) if (!t.empty()) prompt_ids.push_back(std::atoi(t.c_str()));
    } else {
      prompt_ids = tok->encode(prompt, opts.add_bos);
    }
    std::fprintf(stderr, "[aga] prompt: %zu tokens\n", prompt_ids.size());

    auto t0 = std::chrono::steady_clock::now();
    auto result = generate(*engine, *tok, prompt_ids, opts, [](const std::string& piece) {
      std::fputs(piece.c_str(), stdout);
      std::fflush(stdout);
      return true;
    });
    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();

    std::fputc('\n', stdout);
    std::fprintf(stderr, "[aga] %d tokens in %.2fs (%.2f tok/s), finish=%s\n",
                 result.completion_tokens, secs,
                 result.completion_tokens / (secs > 0 ? secs : 1), result.finish_reason.c_str());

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
