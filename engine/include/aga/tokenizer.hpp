// tokenizer.hpp — text <-> token id conversion.
//
// Two implementations behind one interface:
//   * BpeTokenizer   — GPT-2/Llama-style byte-level BPE loaded from a HF
//                      tokenizer.json (vocab + merges). Covers Mixtral, Qwen,
//                      DeepSeek and most modern MoE models.
//   * BytesTokenizer — trivial 1-byte-per-token scheme used by the tiny test
//                      model so the whole pipeline runs without a real vocab.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "aga/config.hpp"

namespace aga {

class Tokenizer {
 public:
  virtual ~Tokenizer() = default;

  // Encodes text; special-token strings in `text` (e.g. "<|end_message|>") map
  // to their ids. Use for trusted template text only.
  virtual std::vector<int> encode(const std::string& text, bool add_bos) const = 0;
  // Encodes untrusted text as ordinary text: special-token strings are NOT
  // recognized, so user content cannot forge role or control markers.
  virtual std::vector<int> encode_plain(const std::string& text) const = 0;
  // Raw text of a token; special tokens come back as their marker string.
  virtual std::string decode_token(int id) const = 0;
  // True for control tokens (role and channel markers, bos/eos): they are not
  // part of the reply text.
  virtual bool is_special(int id) const = 0;
  // Text to show a user: like decode_token, but special tokens render as "".
  std::string decode_text(int id) const { return is_special(id) ? std::string() : decode_token(id); }
  std::string decode(const std::vector<int>& ids) const {
    std::string out;
    for (int id : ids) out += decode_token(id);
    return out;
  }

  virtual int vocab_size() const = 0;
  virtual int bos_id() const = 0;
  virtual int eos_id() const = 0;

  // Chooses an implementation based on cfg.tokenizer and files present in
  // model_dir (tokenizer.json). Throws std::runtime_error on failure.
  static std::unique_ptr<Tokenizer> load(const std::string& model_dir, const ModelConfig& cfg);
};

}  // namespace aga
