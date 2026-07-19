#include <cstdint>
#include "aga/weights_io.hpp"

#include <cstring>

#include "aga/weights_format.hpp"

namespace aga {

bool TensorFile::open(const std::string& path) {
  path_ = path;
  if (!map_.open(path)) { error_ = map_.error(); return false; }
  // Random access is the norm for weights; hint the kernel accordingly.
  map_.advise_random();

  const uint8_t* base = map_.data();
  const size_t size = map_.size();
  size_t off = 0;
  while (off + kTensorHeaderSize <= size) {
    TensorRecordHeader hdr;
    std::memcpy(&hdr, base + off, sizeof(hdr));
    if (std::memcmp(hdr.magic, kTensorMagic, 4) != 0) {
      error_ = "bad tensor magic at offset " + std::to_string(off);
      return false;
    }
    off += kTensorHeaderSize;

    WeightRef w;
    w.dtype = static_cast<DType>(hdr.dtype);
    w.group_size = static_cast<int>(hdr.group_size);
    w.rows = hdr.ndim >= 1 ? static_cast<int64_t>(hdr.dims[0]) : 1;
    w.cols = hdr.ndim >= 2 ? static_cast<int64_t>(hdr.dims[1]) : 1;
    // 1-D tensors (norms, biases, embedding rows) are exposed as [n, 1] so
    // callers can still treat data() as a flat float array.
    if (hdr.ndim == 1) { w.rows = static_cast<int64_t>(hdr.dims[0]); w.cols = 1; }

    w.data = base + off;
    off += hdr.data_bytes;
    if (hdr.flags & kFlagHasScales) {
      w.scales = reinterpret_cast<const float*>(base + off);
      off += hdr.scales_bytes;
    }
    if (hdr.flags & kFlagHasZeros) {
      w.zeros = reinterpret_cast<const float*>(base + off);
      off += hdr.zeros_bytes;
    }
    if (off > size) { error_ = "tensor record overruns file"; return false; }

    char name[33] = {0};
    std::memcpy(name, hdr.name, 32);
    tensors_[name] = w;
  }
  return true;
}

const WeightRef* TensorFile::get(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

}  // namespace aga
