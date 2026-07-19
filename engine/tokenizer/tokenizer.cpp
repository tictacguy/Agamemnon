#include <memory>
#include "aga/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "aga/json.hpp"
#include "aga/log.hpp"

namespace aga {

// ---------------------------------------------------------------------------
// GPT-2 byte<->unicode table. Maps every byte to a printable unicode code point
// so BPE can operate on strings without embedded control/space bytes.
// ---------------------------------------------------------------------------
static const std::array<std::string, 256>& byte_to_unicode() {
  static const std::array<std::string, 256> table = [] {
    std::array<std::string, 256> t;
    std::vector<int> bs;
    for (int i = '!'; i <= '~'; ++i) bs.push_back(i);
    for (int i = 0xA1; i <= 0xAC; ++i) bs.push_back(i);
    for (int i = 0xAE; i <= 0xFF; ++i) bs.push_back(i);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
        bs.push_back(b);
        cs.push_back(256 + n);
        ++n;
      }
    }
    auto encode_cp = [](int cp) {
      std::string s;
      if (cp < 0x80) s.push_back(static_cast<char>(cp));
      else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      } else {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
      }
      return s;
    };
    for (size_t i = 0; i < bs.size(); ++i) t[bs[i]] = encode_cp(cs[i]);
    return t;
  }();
  return table;
}

// ---------------------------------------------------------------------------
// Byte-level BPE tokenizer (loads HF tokenizer.json)
// ---------------------------------------------------------------------------
namespace {
class BpeTokenizer : public Tokenizer {
 public:
  BpeTokenizer(const std::string& tokenizer_json_path, const ModelConfig& cfg) {
    bos_ = static_cast<int>(cfg.bos_token_id);
    eos_ = static_cast<int>(cfg.eos_token_id);

    std::ifstream f(tokenizer_json_path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + tokenizer_json_path);
    std::ostringstream ss; ss << f.rdbuf();
    Json j = Json::parse(ss.str());

    const Json& model = j["model"];
    const Json& vocab = model["vocab"];
    if (!vocab.is_object()) throw std::runtime_error("tokenizer.json: model.vocab missing");
    for (const auto& [tok, id] : vocab.members()) {
      int tid = static_cast<int>(id.as_int());
      token_to_id_[tok] = tid;
      if (tid >= static_cast<int>(id_to_token_.size())) id_to_token_.resize(tid + 1);
      id_to_token_[tid] = tok;
    }
    const Json& merges = model["merges"];
    if (merges.is_array()) {
      int rank = 0;
      for (const auto& m : merges.items()) {
        std::string a, b;
        if (m.is_string()) {
          const std::string& s = m.as_string();
          auto sp = s.find(' ');
          a = s.substr(0, sp); b = s.substr(sp + 1);
        } else if (m.is_array() && m.size() == 2) {
          a = m.items()[0].as_string(); b = m.items()[1].as_string();
        }
        merge_rank_[a + "\x01" + b] = rank++;
      }
    }
    // Added/special tokens map straight from string to id.
    if (j.contains("added_tokens")) {
      for (const auto& t : j["added_tokens"].items()) {
        std::string content = t.get_string("content", "");
        int id = static_cast<int>(t.get_int("id", -1));
        if (id >= 0 && !content.empty()) {
          token_to_id_[content] = id;
          if (id >= static_cast<int>(id_to_token_.size())) id_to_token_.resize(id + 1);
          id_to_token_[id] = content;
        }
      }
    }
    vocab_size_ = static_cast<int>(id_to_token_.size());
    AGA_INFO("BPE tokenizer: %d tokens, %zu merges", vocab_size_, merge_rank_.size());
  }

  std::vector<int> encode(const std::string& text, bool add_bos) const override {
    std::vector<int> out;
    if (add_bos && bos_ >= 0) out.push_back(bos_);
    for (const std::string& piece : pretokenize(text)) {
      // Map raw bytes of the piece to the byte-level unicode alphabet.
      std::vector<std::string> symbols;
      const auto& b2u = byte_to_unicode();
      for (unsigned char c : piece) symbols.push_back(b2u[c]);
      bpe_merge(symbols);
      for (const std::string& s : symbols) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) out.push_back(it->second);
        // Unknown symbols are dropped; a well-formed vocab covers all bytes.
      }
    }
    return out;
  }

  std::string decode_token(int id) const override {
    if (id < 0 || id >= static_cast<int>(id_to_token_.size())) return "";
    // Reverse the byte-level unicode mapping back to raw bytes.
    return unmap_bytes(id_to_token_[id]);
  }

  int vocab_size() const override { return vocab_size_; }
  int bos_id() const override { return bos_; }
  int eos_id() const override { return eos_; }

 private:
  std::vector<std::string> pretokenize(const std::string& text) const {
    // GPT-2 pattern (ASCII-focused). Good enough for most inputs; exotic unicode
    // segmentation may differ from the reference tokenizer.
    static const std::regex pat(
        R"('s|'t|'re|'ve|'m|'ll|'d| ?[[:alpha:]]+| ?[[:digit:]]+| ?[^\s[:alpha:][:digit:]]+|\s+)");
    std::vector<std::string> pieces;
    auto begin = std::sregex_iterator(text.begin(), text.end(), pat);
    auto end = std::sregex_iterator();
    for (auto it = begin; it != end; ++it) pieces.push_back(it->str());
    if (pieces.empty() && !text.empty()) pieces.push_back(text);
    return pieces;
  }

  void bpe_merge(std::vector<std::string>& sym) const {
    if (sym.size() < 2) return;
    while (true) {
      int best_rank = INT32_MAX;
      size_t best_i = 0;
      for (size_t i = 0; i + 1 < sym.size(); ++i) {
        auto it = merge_rank_.find(sym[i] + "\x01" + sym[i + 1]);
        if (it != merge_rank_.end() && it->second < best_rank) {
          best_rank = it->second;
          best_i = i;
        }
      }
      if (best_rank == INT32_MAX) break;
      sym[best_i] = sym[best_i] + sym[best_i + 1];
      sym.erase(sym.begin() + best_i + 1);
    }
  }

  std::string unmap_bytes(const std::string& mapped) const {
    static const std::unordered_map<std::string, unsigned char> u2b = [] {
      std::unordered_map<std::string, unsigned char> m;
      const auto& b2u = byte_to_unicode();
      for (int b = 0; b < 256; ++b) m[b2u[b]] = static_cast<unsigned char>(b);
      return m;
    }();
    std::string out;
    size_t i = 0;
    while (i < mapped.size()) {
      // Decode one UTF-8 code point.
      size_t len = 1;
      unsigned char c = mapped[i];
      if ((c & 0xE0) == 0xC0) len = 2;
      else if ((c & 0xF0) == 0xE0) len = 3;
      else if ((c & 0xF8) == 0xF0) len = 4;
      std::string cp = mapped.substr(i, len);
      auto it = u2b.find(cp);
      if (it != u2b.end()) out.push_back(static_cast<char>(it->second));
      else out += cp;  // added/special token text: emit verbatim
      i += len;
    }
    return out;
  }

  std::unordered_map<std::string, int> token_to_id_;
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int> merge_rank_;
  int vocab_size_ = 0;
  int bos_ = -1, eos_ = -1;
};

// ---------------------------------------------------------------------------
// Trivial byte tokenizer (tiny test model). One token per byte, ids 0..255,
// with bos/eos taken from the config (placed above 255).
// ---------------------------------------------------------------------------
class BytesTokenizer : public Tokenizer {
 public:
  explicit BytesTokenizer(const ModelConfig& cfg)
      : bos_(static_cast<int>(cfg.bos_token_id)),
        eos_(static_cast<int>(cfg.eos_token_id)),
        vocab_(static_cast<int>(cfg.vocab_size)) {}

  std::vector<int> encode(const std::string& text, bool add_bos) const override {
    std::vector<int> out;
    if (add_bos && bos_ >= 0) out.push_back(bos_);
    for (unsigned char c : text) out.push_back(c);
    return out;
  }
  std::string decode_token(int id) const override {
    if (id >= 0 && id < 256) return std::string(1, static_cast<char>(id));
    return "";  // specials render as nothing
  }
  int vocab_size() const override { return vocab_; }
  int bos_id() const override { return bos_; }
  int eos_id() const override { return eos_; }

 private:
  int bos_, eos_, vocab_;
};
}  // namespace

std::unique_ptr<Tokenizer> Tokenizer::load(const std::string& model_dir,
                                           const ModelConfig& cfg) {
  if (cfg.tokenizer == "bytes") {
    return std::make_unique<BytesTokenizer>(cfg);
  }
  const std::string path = model_dir + "/tokenizer.json";
  std::ifstream probe(path);
  if (!probe) {
    AGA_WARN("no tokenizer.json found; falling back to byte tokenizer");
    return std::make_unique<BytesTokenizer>(cfg);
  }
  return std::make_unique<BpeTokenizer>(path, cfg);
}

}  // namespace aga
