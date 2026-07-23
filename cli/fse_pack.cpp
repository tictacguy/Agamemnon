// aga-fse-pack — losslessly compress an int4 checkpoint's expert weights with
// the rANS codec, so each expert streams as ~27% fewer bytes off disk. The
// packed weight tensor `X.weight` (dtype U8, shape [E, ebytes]) becomes:
//   X.weight.fse      U8  [total]     — per-expert rANS streams, concatenated
//   X.weight.fse_off  I64 [E+1]       — prefix-sum offsets into the blob
// Everything else (scales, zeros, codebooks, attention/norm/embed, config,
// tokenizer) is copied verbatim. Adds "fse":1 to quant.json. Shard structure is
// preserved. The engine decodes each expert into its resident slab on load.
//
//   ./build/aga-fse-pack models/inkling-int4 models/inkling-int4-fse
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include "aga/json.hpp"
#include "aga/rans.hpp"

using namespace aga;

// Expert weight tensors we compress (fused [E, ebytes], one rANS stream/expert).
static bool is_expert_weight(const std::string& n) {
  auto ends = [&](const char* s) {
    size_t l = std::strlen(s);
    return n.size() >= l && n.compare(n.size() - l, l, s) == 0;
  };
  // Routed experts only (streamed via ExpertManager). Shared experts are few and
  // always resident, and they bypass the ExpertManager, so they stay raw.
  return ends("mlp.experts.w13_weight") || ends("mlp.experts.w2_weight") ||
         ends("mlp.experts.w13_weight.hot") || ends("mlp.experts.w13_weight.cold") ||
         ends("mlp.experts.w2_weight.hot") || ends("mlp.experts.w2_weight.cold");
}

static std::vector<uint8_t> read_file(const std::string& p) {
  FILE* f = std::fopen(p.c_str(), "rb");
  if (!f) return {};
  std::fseek(f, 0, SEEK_END); long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> b(n > 0 ? n : 0);
  if (n > 0 && std::fread(b.data(), 1, n, f) != (size_t)n) b.clear();
  std::fclose(f);
  return b;
}

static void write_all(const std::string& p, const void* d, size_t n) {
  FILE* f = std::fopen(p.c_str(), "wb");
  if (!f) { std::fprintf(stderr, "cannot write %s\n", p.c_str()); return; }
  std::fwrite(d, 1, n, f);
  std::fclose(f);
}

// Repack one safetensors file, compressing expert-weight tensor payloads.
static void pack_shard(const std::string& in, const std::string& out) {
  std::vector<uint8_t> buf = read_file(in);
  if (buf.size() < 8) return;
  uint64_t hlen; std::memcpy(&hlen, buf.data(), 8);
  std::string hdr((const char*)buf.data() + 8, hlen);
  const uint8_t* data0 = buf.data() + 8 + hlen;
  Json h = Json::parse(hdr);

  // Build the new header + concatenated data, tensor by tensor (preserve order
  // is not required; safetensors is keyed by name).
  Json nh = Json::object();
  std::vector<uint8_t> outdata;
  auto emit = [&](const std::string& name, const std::string& dtype,
                  const std::vector<int64_t>& shape, const uint8_t* src, size_t nbytes) {
    Json t = Json::object();
    t["dtype"] = dtype;
    Json sh = Json::array(); for (int64_t d : shape) sh.push_back((int64_t)d);
    t["shape"] = sh;
    Json off = Json::array(); off.push_back((int64_t)outdata.size());
    outdata.insert(outdata.end(), src, src + nbytes);
    off.push_back((int64_t)outdata.size());
    t["data_offsets"] = off;
    nh[name] = t;
  };

  for (const auto& [name, meta] : h.members()) {
    if (name == "__metadata__") { nh[name] = meta; continue; }
    const auto& dofs = meta.at("data_offsets");
    int64_t a = dofs.items()[0].as_int(), b = dofs.items()[1].as_int();
    const uint8_t* src = data0 + a;
    const size_t nbytes = (size_t)(b - a);
    std::vector<int64_t> shape;
    for (const auto& d : meta.at("shape").items()) shape.push_back(d.as_int());
    const std::string dtype = meta.get_string("dtype", "U8");

    if (is_expert_weight(name) && dtype == "U8" && shape.size() == 2) {
      const int64_t E = shape[0], ebytes = shape[1];
      std::vector<uint8_t> blob;
      std::vector<int64_t> offs; offs.reserve(E + 1); offs.push_back(0);
      for (int64_t e = 0; e < E; ++e) {
        std::vector<uint8_t> c = rans::compress(src + (size_t)e * ebytes, (size_t)ebytes);
        blob.insert(blob.end(), c.begin(), c.end());
        offs.push_back((int64_t)blob.size());
      }
      emit(name + ".fse", "U8", {(int64_t)blob.size()}, blob.data(), blob.size());
      emit(name + ".fse_off", "I64", {E + 1},
           reinterpret_cast<const uint8_t*>(offs.data()), offs.size() * sizeof(int64_t));
    } else {
      emit(name, dtype, shape, src, nbytes);
    }
  }

  std::string nhs = nh.dump();
  uint64_t nl = nhs.size();
  std::vector<uint8_t> outbuf;
  outbuf.insert(outbuf.end(), (uint8_t*)&nl, (uint8_t*)&nl + 8);
  outbuf.insert(outbuf.end(), nhs.begin(), nhs.end());
  outbuf.insert(outbuf.end(), outdata.begin(), outdata.end());
  write_all(out, outbuf.data(), outbuf.size());
}

// Recursively delete a path (file or directory).
static void rm_rf(const std::string& p) {
  DIR* d = opendir(p.c_str());
  if (d) {
    struct dirent* e;
    while ((e = readdir(d))) {
      std::string n = e->d_name;
      if (n != "." && n != "..") rm_rf(p + "/" + n);
    }
    closedir(d);
    rmdir(p.c_str());
  } else {
    unlink(p.c_str());
  }
}

// Recursively copy a directory verbatim (used for the tokenizer subdir etc.).
static void copy_tree(const std::string& src, const std::string& dst) {
  mkdir(dst.c_str(), 0755);
  DIR* d = opendir(src.c_str());
  if (!d) return;
  struct dirent* e;
  while ((e = readdir(d))) {
    std::string n = e->d_name;
    if (n == "." || n == "..") continue;
    std::string s = src + "/" + n, t = dst + "/" + n;
    struct stat st{};
    if (stat(s.c_str(), &st) != 0) continue;
    if (S_ISDIR(st.st_mode)) copy_tree(s, t);
    else if (S_ISREG(st.st_mode)) { auto b = read_file(s); write_all(t, b.data(), b.size()); }
  }
  closedir(d);
}

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: aga-fse-pack IN_DIR OUT_DIR\n"); return 2; }
  std::string in = argv[1], real_out = argv[2];
  // Pack into a .partial dir and rename on success, so an interrupted pack (e.g.
  // an SSH/VPN drop) never leaves a half-written checkpoint that looks valid.
  std::string out = real_out + ".partial";
  rm_rf(out);
  mkdir(out.c_str(), 0755);

  DIR* d = opendir(in.c_str());
  if (!d) { std::fprintf(stderr, "cannot open %s\n", in.c_str()); return 1; }
  struct dirent* e;
  int shards = 0;
  while ((e = readdir(d))) {
    std::string n = e->d_name;
    if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") {
      pack_shard(in + "/" + n, out + "/" + n);
      std::fprintf(stderr, "  packed %s\r", n.c_str());
      ++shards;
    } else if (n != "." && n != "..") {
      // Copy sidecars verbatim — config.json, chat_template, AND subdirectories
      // like tiktoken/ where the tokenizer lives (previously skipped → byte
      // tokenizer fallback + broken loads).
      struct stat stt{};
      if (stat((in + "/" + n).c_str(), &stt) != 0) continue;
      if (S_ISDIR(stt.st_mode)) {
        copy_tree(in + "/" + n, out + "/" + n);
      } else if (S_ISREG(stt.st_mode)) {
        std::vector<uint8_t> b = read_file(in + "/" + n);
        write_all(out + "/" + n, b.data(), b.size());
      }
    }
  }
  closedir(d);
  std::fprintf(stderr, "\n");

  // Rewrite quant.json with fse:1 (keep expert_qtype/group_size).
  std::vector<uint8_t> qj = read_file(in + "/quant.json");
  Json q = qj.empty() ? Json::object() : Json::parse(std::string((char*)qj.data(), qj.size()));
  q["fse"] = (int64_t)1;
  std::string qs = q.dump();
  write_all(out + "/quant.json", qs.data(), qs.size());

  // Finalize atomically: only now does the real output dir appear complete.
  rm_rf(real_out);
  if (rename(out.c_str(), real_out.c_str()) != 0) {
    std::fprintf(stderr, "aga-fse-pack: could not finalize %s (rename failed)\n", real_out.c_str());
    return 1;
  }
  std::fprintf(stderr, "aga-fse-pack: %d shards -> %s (experts rANS-compressed)\n", shards, real_out.c_str());
  return 0;
}
