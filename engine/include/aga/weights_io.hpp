// weights_io.hpp — parse an mmap'd weight file into named WeightRefs.
#pragma once
#include <map>
#include <memory>
#include <string>

#include "aga/mmap_file.hpp"
#include "aga/ops.hpp"

namespace aga {

// Opens a weight file and exposes its tensors as zero-copy WeightRefs pointing
// into the mmap. The file stays mapped for the lifetime of this object.
class TensorFile {
 public:
  bool open(const std::string& path);   // false + error() on failure
  bool ok() const { return map_.ok(); }
  const std::string& error() const { return error_; }
  const std::string& path() const { return path_; }

  // Returns a pointer to the named tensor's WeightRef, or nullptr if absent.
  const WeightRef* get(const std::string& name) const;
  bool has(const std::string& name) const { return get(name) != nullptr; }

  size_t byte_size() const { return map_.size(); }
  const MmapFile& map() const { return map_; }

  // Prefetch / pin the whole mapped file (best-effort).
  void advise_willneed() const { map_.advise_willneed(0, map_.size()); }
  void advise_dontneed() const { map_.advise_dontneed(0, map_.size()); }
  bool pin() const { return map_.pin(0, map_.size()); }
  bool unpin() const { return map_.unpin(0, map_.size()); }

 private:
  MmapFile map_;
  std::map<std::string, WeightRef> tensors_;
  std::string path_;
  std::string error_;
};

}  // namespace aga
