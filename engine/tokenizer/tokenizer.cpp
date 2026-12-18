#include <memory>
#include "aga/tokenizer.hpp"

#include <dirent.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <functional>
#include <queue>
#include <tuple>
#include <unordered_set>
#include <cstdint>
#include <cstdlib>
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
          if (t.get_bool("special", false)) special_ids_.insert(id);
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
  std::vector<int> encode_plain(const std::string& text) const override {
    return encode(text, /*add_bos=*/false);  // added tokens are never matched in text here
  }

  std::string decode_token(int id) const override {
    if (id < 0 || id >= static_cast<int>(id_to_token_.size())) return "";
    // Reverse the byte-level unicode mapping back to raw bytes.
    return unmap_bytes(id_to_token_[id]);
  }
  bool is_special(int id) const override {
    return id == bos_ || id == eos_ || special_ids_.count(id) > 0;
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
  std::unordered_set<int> special_ids_;  // added tokens flagged "special"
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
  std::vector<int> encode_plain(const std::string& text) const override {
    return encode(text, /*add_bos=*/false);  // bytes only, no specials
  }
  std::string decode_token(int id) const override {
    if (id >= 0 && id < 256) return std::string(1, static_cast<char>(id));
    return "";  // specials render as nothing
  }
  bool is_special(int id) const override { return id < 0 || id >= 256; }
  int vocab_size() const override { return vocab_; }
  int bos_id() const override { return bos_; }
  int eos_id() const override { return eos_; }

 private:
  int bos_, eos_, vocab_;
};

// ---------------------------------------------------------------------------
// tiktoken tokenizer (Inkling). Byte-level BPE where merge priority is the token
// *rank* read from a .tiktoken file (`<base64 bytes> <rank>` per line). Special
// chat tokens come from tokenizer_config.json and are matched before BPE.
//
// The pretokenization regex is an o200k-style approximation; exotic unicode
// segmentation may differ from the reference, but ranks/specials are exact.
// ---------------------------------------------------------------------------
static int b64val(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}
static std::string b64decode(const std::string& in) {
  std::string out;
  int val = 0, bits = -8;
  for (char c : in) {
    if (c == '=') break;
    int d = b64val(c);
    if (d < 0) continue;
    val = (val << 6) | d;
    bits += 6;
    if (bits >= 0) { out.push_back(static_cast<char>((val >> bits) & 0xFF)); bits -= 8; }
  }
  return out;
}

class TiktokenTokenizer : public Tokenizer {
 public:
  TiktokenTokenizer(const std::string& tiktoken_path, const std::string& model_dir,
                    const ModelConfig& cfg) {
    bos_ = static_cast<int>(cfg.bos_token_id);
    eos_ = static_cast<int>(cfg.eos_token_id);

    std::ifstream f(tiktoken_path);
    if (!f) throw std::runtime_error("cannot open " + tiktoken_path);
    std::string line;
    int max_id = 0;
    while (std::getline(f, line)) {
      auto sp = line.find(' ');
      if (sp == std::string::npos) continue;
      std::string bytes = b64decode(line.substr(0, sp));
      int rank = std::atoi(line.c_str() + sp + 1);
      ranks_[bytes] = rank;
      if (rank >= (int)id_to_bytes_.size()) id_to_bytes_.resize(rank + 1);
      id_to_bytes_[rank] = bytes;
      max_id = std::max(max_id, rank);
    }
    load_special_tokens(model_dir);
    vocab_size_ = std::max(max_id + 1, (int)cfg.vocab_size);
    AGA_INFO("tiktoken tokenizer: %zu ranks, %zu special tokens, vocab=%d",
             ranks_.size(), id_to_special_.size(), vocab_size_);
  }

  std::vector<int> encode(const std::string& text, bool add_bos) const override {
    std::vector<int> out;
    if (add_bos && bos_ >= 0) out.push_back(bos_);
    size_t i = 0;
    while (i < text.size()) {
      int sid; size_t slen;
      if (match_special(text, i, sid, slen)) { out.push_back(sid); i += slen; continue; }
      // accumulate normal text up to the next special token
      size_t j = i;
      while (j < text.size()) { int s; size_t l; if (match_special(text, j, s, l)) break; ++j; }
      encode_ordinary(text.substr(i, j - i), out);
      i = j;
    }
    return out;
  }
  std::vector<int> encode_plain(const std::string& text) const override {
    std::vector<int> out;
    encode_ordinary(text, out);
    return out;
  }

  std::string decode_token(int id) const override {
    auto it = id_to_special_.find(id);
    if (it != id_to_special_.end()) return it->second;
    if (id >= 0 && id < (int)id_to_bytes_.size()) return id_to_bytes_[id];
    return "";
  }
  bool is_special(int id) const override {
    return id == bos_ || id == eos_ || special_ids_.count(id) > 0;
  }

  int vocab_size() const override { return vocab_size_; }
  int bos_id() const override { return bos_; }
  int eos_id() const override { return eos_; }

 private:
  void load_special_tokens(const std::string& model_dir) {
    std::ifstream cf(model_dir + "/tokenizer_config.json");
    if (!cf) return;
    std::ostringstream ss; ss << cf.rdbuf();
    Json j;
    std::string err;
    if (!Json::try_parse(ss.str(), j, err)) return;
    const Json& dec = j["added_tokens_decoder"];
    if (dec.is_object()) {
      for (const auto& [id_str, tok] : dec.members()) {
        int id = std::atoi(id_str.c_str());
        std::string content = tok.get_string("content", "");
        if (!content.empty()) { special_to_id_[content] = id; id_to_special_[id] = content; }
        if (!content.empty() && tok.get_bool("special", true)) special_ids_.insert(id);
      }
    }
    for (const auto& kv : special_to_id_) special_lens_.push_back(kv.first.size());
    std::sort(special_lens_.rbegin(), special_lens_.rend());
    special_lens_.erase(std::unique(special_lens_.begin(), special_lens_.end()), special_lens_.end());
  }

  bool match_special(const std::string& text, size_t pos, int& id, size_t& len) const {
    // Specials look like "<|...|>"; only attempt a match at that marker. One
    // hash lookup per distinct special length (longest first), not per special.
    if (text[pos] != '<') return false;
    for (size_t l : special_lens_) {
      if (l > text.size() - pos) continue;
      auto it = special_to_id_.find(text.substr(pos, l));
      if (it != special_to_id_.end()) { id = it->second; len = l; return true; }
    }
    return false;
  }

  // std::regex recursion grows with the match length and BPE work with the
  // piece length, so long inputs are pretokenized in bounded chunks, cut only
  // where no pretoken can span:
  //  - where a whitespace run starts after a non-space byte (pretokens hold
  //    whitespace only as a single leading space), or
  //  - where a run of 2+ whitespace bytes ends (\s+ takes the whole run).
  // Ordinary text therefore tokenizes exactly as in one pass. Only a stretch
  // of more than kChunk bytes without such a point is cut at a UTF-8 boundary.
  static constexpr size_t kChunk = 4096;
  static bool is_space(char c) { return std::isspace(static_cast<unsigned char>(c)) != 0; }
  static bool safe_cut(const std::string& t, size_t k) {
    if (is_space(t[k])) return !is_space(t[k - 1]);
    return k >= 2 && is_space(t[k - 1]) && is_space(t[k - 2]);
  }

  void encode_ordinary(const std::string& text, std::vector<int>& out) const {
    size_t i = 0;
    while (i < text.size()) {
      size_t n = text.size() - i;
      if (n > kChunk) {
        n = kChunk;
        size_t cut = 0;
        for (size_t k = i + n; k > i; --k)
          if (safe_cut(text, k)) { cut = k; break; }
        if (cut > i) n = cut - i;
        else while (n > 1 && (static_cast<unsigned char>(text[i + n]) & 0xC0) == 0x80) --n;
      }
      encode_chunk(text.substr(i, n), out);
      i += n;
    }
  }

  void encode_chunk(const std::string& text, std::vector<int>& out) const {
    static const std::regex pat(
        R"('s|'t|'re|'ve|'m|'ll|'d| ?[[:alpha:]]+| ?[[:digit:]]+| ?[^\s[:alpha:][:digit:]]+|\s+)");
    auto begin = std::sregex_iterator(text.begin(), text.end(), pat);
    auto end = std::sregex_iterator();
    if (begin == end && !text.empty()) { bpe(text, out); return; }
    for (auto it = begin; it != end; ++it) bpe(it->str(), out);
  }

  // Byte-level BPE by rank: repeatedly merge the adjacent pair with the lowest
  // rank (leftmost on ties) until no ranked merge remains; emit each part's
  // rank. Parts are byte ranges [i, next[i]) in a linked list, and candidate
  // merges sit in a min-heap keyed by (rank, left start); entries made stale
  // by an earlier merge are skipped. Same merges as the naive loop, O(n log n).
  void bpe(const std::string& piece, std::vector<int>& out) const {
    if (piece.empty()) return;
    auto whole = ranks_.find(piece);
    if (whole != ranks_.end()) { out.push_back(whole->second); return; }
    const int n = static_cast<int>(piece.size());
    std::vector<int> next(n), prev(n);
    std::vector<char> alive(n, 1);
    for (int i = 0; i < n; ++i) { next[i] = i + 1; prev[i] = i - 1; }
    using Cand = std::tuple<int, int, int, int>;  // rank, left, right, end of right
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> heap;
    auto push = [&](int i) {
      if (i < 0 || next[i] >= n) return;
      const int j = next[i];
      auto r = ranks_.find(piece.substr(i, next[j] - i));
      if (r != ranks_.end()) heap.emplace(r->second, i, j, next[j]);
    };
    for (int i = 0; i + 1 < n; ++i) push(i);
    while (!heap.empty()) {
      const auto [rank, i, j, end] = heap.top();
      heap.pop();
      (void)rank;
      if (!alive[i] || next[i] != j || !alive[j] || next[j] != end) continue;  // stale
      alive[j] = 0;
      next[i] = end;
      if (end < n) prev[end] = i;
      push(prev[i]);
      push(i);
    }
    for (int i = 0; i < n; i = next[i]) {
      const std::string p = piece.substr(i, next[i] - i);
      auto r = ranks_.find(p);
      if (r != ranks_.end()) out.push_back(r->second);
      else for (unsigned char c : p) { auto rb = ranks_.find(std::string(1, (char)c)); if (rb != ranks_.end()) out.push_back(rb->second); }
    }
  }

  std::unordered_map<std::string, int> ranks_;
  std::vector<std::string> id_to_bytes_;
  std::unordered_map<std::string, int> special_to_id_;
  std::unordered_map<int, std::string> id_to_special_;
  std::unordered_set<int> special_ids_;  // marked "special" in added_tokens_decoder
  std::vector<size_t> special_lens_;  // distinct special lengths, longest first
  int vocab_size_ = 0, bos_ = -1, eos_ = -1;
};

// Search model_dir (and a tiktoken/ subdir) for a *.tiktoken vocab file.
static std::string find_tiktoken_file(const std::string& model_dir) {
  // Inkling ships it as tiktoken/tokenizer.model; also accept *.tiktoken.
  std::ifstream probe(model_dir + "/tiktoken/tokenizer.model");
  if (probe) return model_dir + "/tiktoken/tokenizer.model";
  for (const std::string& sub : {std::string(), std::string("/tiktoken")}) {
    std::string dir = model_dir + sub;
    DIR* d = opendir(dir.c_str());
    if (!d) continue;
    struct dirent* e;
    std::string found;
    while ((e = readdir(d))) {
      std::string n = e->d_name;
      if ((n.size() > 9 && n.substr(n.size() - 9) == ".tiktoken") ||
          n == "tokenizer.model") { found = dir + "/" + n; break; }
    }
    closedir(d);
    if (!found.empty()) return found;
  }
  return "";
}
}  // namespace

std::unique_ptr<Tokenizer> Tokenizer::load(const std::string& model_dir,
                                           const ModelConfig& cfg) {
  if (cfg.tokenizer == "bytes") {
    return std::make_unique<BytesTokenizer>(cfg);
  }
  // Inkling ships a tiktoken vocab; prefer it.
  if (cfg.tokenizer == "tiktoken" || cfg.tokenizer.empty()) {
    std::string tt = find_tiktoken_file(model_dir);
    if (!tt.empty()) return std::make_unique<TiktokenTokenizer>(tt, model_dir, cfg);
  }
  const std::string path = model_dir + "/tokenizer.json";
  std::ifstream probe(path);
  if (probe) return std::make_unique<BpeTokenizer>(path, cfg);
  AGA_WARN("no tiktoken/tokenizer.json found; falling back to byte tokenizer");
  return std::make_unique<BytesTokenizer>(cfg);
}

}  // namespace aga
