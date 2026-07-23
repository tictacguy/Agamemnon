#include "aga/safetensors.hpp"

#include <dirent.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>

#include "aga/json.hpp"
#include "aga/log.hpp"

namespace aga {

static DType st_dtype(const std::string& s) {
  if (s == "BF16") return DType::BF16;
  if (s == "F16") return DType::F16;
  if (s == "F32") return DType::F32;
  if (s == "F8_E4M3" || s == "F8E4M3") return DType::F8_E4M3;
  if (s == "I8" || s == "U8") return DType::I8;   // raw quantized bytes
  if (s == "I4" || s == "U4") return DType::I4;
  return DType::Unknown;
}

const SafeTensors::View* SafeTensors::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

bool SafeTensors::open_dir(const std::string& dir) {
  dir_ = dir;
  std::vector<std::string> files;
  DIR* d = opendir(dir.c_str());
  if (!d) { error_ = "cannot open dir " + dir; return false; }
  struct dirent* e;
  while ((e = readdir(d))) {
    std::string n = e->d_name;
    if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") files.push_back(dir + "/" + n);
  }
  closedir(d);
  if (files.empty()) { error_ = "no *.safetensors in " + dir; return false; }
  std::sort(files.begin(), files.end());

  shards_.reserve(files.size());
  for (size_t i = 0; i < files.size(); ++i) {
    int shard = static_cast<int>(shards_.size());
    // index_file mmaps and reads the header; keep the mapping alive in shards_.
    auto map = std::make_unique<MmapFile>();
    if (!map->open(files[i])) { error_ = map->error(); return false; }
    shards_.push_back(std::move(map));
    if (!index_shard(shard)) return false;
  }
  // Optional quantization manifest (produced by tools/quantize.py).
  {
    std::ifstream qf(dir + "/quant.json");
    if (qf) {
      std::ostringstream ss; ss << qf.rdbuf();
      Json q; std::string err;
      if (Json::try_parse(ss.str(), q, err)) {
        eq_dtype_ = dtype_from_string(q.get_string("expert_qtype", "unknown"));
        eq_group_ = static_cast<int>(q.get_int("group_size", 0));
        eq_fse_ = q.get_int("fse", 0) != 0;
        AGA_INFO("safetensors: experts quantized to %s (group_size=%d)%s",
                 dtype_to_string(eq_dtype_), eq_group_, eq_fse_ ? " + rANS (fse)" : "");
      }
    }
  }
  AGA_INFO("safetensors: indexed %zu tensors across %zu shards in %s",
           tensors_.size(), shards_.size(), dir.c_str());
  return true;
}

// Index tensors from an already-mapped shard (shards_[shard]).
bool SafeTensors::index_shard(int shard) {
  const MmapFile& map = *shards_[shard];
  const uint8_t* base = map.data();
  const size_t fsz = map.size();
  if (fsz < 8) { error_ = "shard too small"; return false; }
  uint64_t hlen = 0;
  std::memcpy(&hlen, base, 8);
  if (hlen > fsz - 8) { error_ = "bad safetensors header length"; return false; }
  std::string header(reinterpret_cast<const char*>(base + 8), hlen);
  Json root;
  std::string jerr;
  if (!Json::try_parse(header, root, jerr) || !root.is_object()) {
    error_ = "safetensors header parse error: " + jerr;
    return false;
  }
  const int64_t data_start = 8 + static_cast<int64_t>(hlen);
  for (const auto& [name, meta] : root.members()) {
    if (name == "__metadata__") continue;
    const Json& dt = meta["dtype"];
    const Json& off = meta["data_offsets"];
    const Json& shp = meta["shape"];
    if (!dt.is_string() || !off.is_array() || off.size() < 2 || !shp.is_array()) continue;
    int64_t a0 = off.items()[0].as_int();
    int64_t b0 = off.items()[1].as_int();
    if (a0 < 0 || b0 < a0 || data_start + b0 > static_cast<int64_t>(fsz)) {
      error_ = "tensor '" + name + "' offsets out of bounds";
      return false;
    }
    View v;
    v.dtype = st_dtype(dt.as_string());
    v.nbytes = b0 - a0;
    v.data = base + data_start + a0;
    v.shard = shard;
    v.numel = 1;
    for (const auto& dd : shp.items()) { v.shape.push_back(dd.as_int()); v.numel *= dd.as_int(); }
    tensors_[name] = std::move(v);
  }
  return true;
}

WeightRef SafeTensors::weight(const std::string& name) const {
  WeightRef w;
  const View* v = find(name);
  if (!v) return w;
  w.data = v->data;
  w.dtype = v->dtype;
  if (v->shape.size() >= 2) {
    w.rows = v->shape[0];
    w.cols = 1;
    for (size_t i = 1; i < v->shape.size(); ++i) w.cols *= v->shape[i];
  } else if (v->shape.size() == 1) {
    w.rows = v->shape[0];
    w.cols = 1;
  }
  return w;
}

WeightRef SafeTensors::expert_slice(const std::string& name, int64_t e,
                                    int64_t rows, int64_t cols) const {
  WeightRef w;
  const View* v = find(name);
  if (!v) return w;
  const int bits = dtype_bits(v->dtype);
  const int64_t per_expert_elems = rows * cols;
  const int64_t byte_off = (per_expert_elems * e * bits) / 8;
  w.data = v->data + byte_off;
  w.dtype = v->dtype;
  w.rows = rows;
  w.cols = cols;
  return w;
}

void SafeTensors::prefetch(const std::string& name) const {
  const View* v = find(name);
  if (v && v->shard >= 0) {
    const MmapFile& m = *shards_[v->shard];
    m.advise_willneed(static_cast<size_t>(v->data - m.data()), v->nbytes);
  }
}
void SafeTensors::evict(const std::string& name) const {
  const View* v = find(name);
  if (v && v->shard >= 0) {
    const MmapFile& m = *shards_[v->shard];
    m.advise_dontneed(static_cast<size_t>(v->data - m.data()), v->nbytes);
  }
}

void SafeTensors::advise_range(const std::string& name, int64_t byte_off, int64_t nbytes,
                               bool willneed) const {
  const View* v = find(name);
  if (!v || v->shard < 0 || byte_off < 0 || byte_off + nbytes > v->nbytes) return;
  const MmapFile& m = *shards_[v->shard];
  const size_t off = static_cast<size_t>(v->data - m.data()) + static_cast<size_t>(byte_off);
  if (willneed) m.advise_willneed(off, nbytes);
  else m.advise_dontneed(off, nbytes);
}

void SafeTensors::warm_range(const std::string& name, int64_t byte_off, int64_t nbytes) const {
  const View* v = find(name);
  if (!v || v->shard < 0 || byte_off < 0 || byte_off + nbytes > v->nbytes) return;
  const MmapFile& m = *shards_[v->shard];
  m.warm(static_cast<size_t>(v->data - m.data()) + static_cast<size_t>(byte_off),
         static_cast<size_t>(nbytes));
}

}  // namespace aga
