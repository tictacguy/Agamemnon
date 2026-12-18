// decode_ids: test helper for tests/special_tokens.sh. Loads the tokenizer of a
// model directory and prints, for each token id given on the command line,
// whether it is special and the hex bytes of decode_token and decode_text.
//
//   decode_ids <model-dir> <id>...
//   -> "<id> special=<0|1> token=<hex> text=<hex>" per id
#include <cstdio>
#include <cstdlib>
#include <string>

#include "aga/config.hpp"
#include "aga/tokenizer.hpp"

static std::string hex(const std::string& s) {
  std::string out;
  char b[4];
  for (unsigned char c : s) { std::snprintf(b, sizeof(b), "%02x", c); out += b; }
  return out.empty() ? "-" : out;
}

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: decode_ids <model-dir> <id>...\n"); return 2; }
  const aga::ModelConfig cfg = aga::ModelConfig::from_hf_config(argv[1]);
  const auto tok = aga::Tokenizer::load(argv[1], cfg);
  for (int i = 2; i < argc; ++i) {
    const int id = std::atoi(argv[i]);
    std::printf("%d special=%d token=%s text=%s\n", id, tok->is_special(id) ? 1 : 0,
                hex(tok->decode_token(id)).c_str(), hex(tok->decode_text(id)).c_str());
  }
  return 0;
}
