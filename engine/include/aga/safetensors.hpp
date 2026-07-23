// safetensors.hpp — read a model's native *.safetensors directly (no conversion).
//
// Inspired by colibri's st.h: index every tensor across all shards by name and
// serve zero-copy views into the mmap'd files. Crucially, a *fused* expert
// tensor of shape [E, ...] (Inkling stores all 256 experts' gate+up in one
// tensor) is sliced by offset — we point a WeightRef at expert e's sub-range and
// never copy or split the model into per-expert files.
//
// This is what lets agamemnon run Inkling straight from the HuggingFace download:
// read config.json + the safetensors shards as they are, stream experts on demand.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "aga/dtype.hpp"
#include "aga/mmap_file.hpp"
#include "aga/ops.hpp"

namespace aga {

class SafeTensors {
 public:
  struct View {
    const uint8_t* data = nullptr;  // zero-copy pointer into the mmap'd shard
    int64_t nbytes = 0;
    int64_t numel = 0;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    int shard = -1;                 // which mapped file this lives in
  };

  // Index every *.safetensors file in `dir` (HF snapshot layout). Returns false
  // and sets error() on failure.
  bool open_dir(const std::string& dir);

  bool ok() const { return !tensors_.empty(); }
  const std::string& error() const { return error_; }
  size_t tensor_count() const { return tensors_.size(); }
  size_t total_bytes() const {  // sum of all mapped shard sizes
    size_t s = 0; for (auto& m : shards_) s += m->size(); return s;
  }

  bool has(const std::string& name) const { return tensors_.count(name) > 0; }
  const View* find(const std::string& name) const;

  // Expert quantization (from an optional quant.json in the model dir). When set,
  // the fused expert tensors are packed int4/int8 with sibling ".scale"/".zero"
  // tensors; ExpertManager slices data + scales together. Unknown => bf16.
  DType expert_quant_dtype() const { return eq_dtype_; }
  int expert_group_size() const { return eq_group_; }
  bool experts_fse() const { return eq_fse_; }  // routed-expert weights rANS-compressed

  // Directory this was opened from (for sibling manifests like hot_map.json).
  const std::string& dir() const { return dir_; }

  // Build a WeightRef for a 2-D tensor [rows, cols].
  WeightRef weight(const std::string& name) const;

  // Build a WeightRef for expert `e` of a fused tensor whose leading dim is the
  // expert index: shape [E, rows, cols] (or [E, rows*cols]). Points straight at
  // that expert's slice — no copy.
  WeightRef expert_slice(const std::string& name, int64_t e, int64_t rows, int64_t cols) const;

  // Residency hints for the mmap tier (best-effort).
  void prefetch(const std::string& name) const;  // MADV_WILLNEED over the tensor
  void evict(const std::string& name) const;      // MADV_DONTNEED over the tensor

  // Ranged residency hints, keyed by byte offset within the tensor's data.
  // Used to fault in / drop a single expert's slice of a fused [E, ...] tensor.
  void advise_range(const std::string& name, int64_t byte_off, int64_t nbytes,
                    bool willneed) const;

  // Actively warm [byte_off, byte_off+nbytes) of a tensor into the page cache
  // via pread (see MmapFile::warm). Used by the background expert prefetcher.
  void warm_range(const std::string& name, int64_t byte_off, int64_t nbytes) const;

 private:
  bool index_shard(int shard);  // parse header of shards_[shard], register tensors

  std::vector<std::unique_ptr<MmapFile>> shards_;
  std::map<std::string, View> tensors_;
  std::string error_;
  std::string dir_;
  DType eq_dtype_ = DType::Unknown;
  int eq_group_ = 0;
  bool eq_fse_ = false;
};

}  // namespace aga
