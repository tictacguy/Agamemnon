#include <cstdint>
#include "aga/generate.hpp"

#include <algorithm>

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

  // Prefill: run every prompt token; keep the last token's logits.
  for (size_t i = 0; i < prompt_ids.size(); ++i) {
    engine.forward(prompt_ids[i], logits.data());
  }
  result.prompt_tokens = static_cast<int>(prompt_ids.size());

  auto is_stop = [&](int id) {
    if (id == tok.eos_id()) return true;
    if (cfg.eos_token_id >= 0 && id == static_cast<int>(cfg.eos_token_id)) return true;
    return std::find(opts.stop_tokens.begin(), opts.stop_tokens.end(), id) !=
           opts.stop_tokens.end();
  };

  Sampler sampler(opts.sampling);
  result.finish_reason = "length";

  for (int step = 0; step < opts.max_tokens; ++step) {
    int next = sampler.sample(logits.data(), cfg.vocab_size, history);
    if (is_stop(next)) { result.finish_reason = "stop"; break; }

    std::string piece = tok.decode_token(next);
    result.text += piece;
    result.completion_tokens++;
    history.push_back(next);

    if (on_piece && !on_piece(piece)) { result.finish_reason = "stop"; break; }

    if (engine.position() >= engine.max_context() - 1) { result.finish_reason = "length"; break; }
    engine.forward(next, logits.data());
  }
  return result;
}

}  // namespace aga
