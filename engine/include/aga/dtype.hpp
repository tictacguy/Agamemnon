// dtype.hpp — data types supported by the agamemnon runtime and their metadata.
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <string_view>

namespace aga {

// Storage dtypes. Quantized formats keep their scale/zero-point in the tensor
// header (see ExpertTensor / TensorMeta), never inline per element.
enum class DType : uint8_t {
  F32,
  F16,
  BF16,
  F8_E4M3,  // 1-4-3 float8
  I8,       // symmetric int8 (per-tensor or per-row scale)
  I4,       // packed int4, two per byte (per-group scale)
  I2,       // packed int2, four per byte (per-group scale + zero)
  VQ2,      // vector-quantized 2-bit: 1 byte indexes a 256-entry codebook of
            // 4-weight tuples (per-tensor codebook) + per-group scale
  NF4,      // 4-bit normal-float (QLoRA-style), packed two per byte
  Unknown
};

// Number of *logical* elements that share one storage byte is < 1 for 4-bit
// formats, so we express sizes as (bits per element) to stay exact.
inline int dtype_bits(DType d) {
  switch (d) {
    case DType::F32:     return 32;
    case DType::F16:     return 16;
    case DType::BF16:    return 16;
    case DType::F8_E4M3: return 8;
    case DType::I8:      return 8;
    case DType::I4:      return 4;
    case DType::I2:      return 2;
    case DType::VQ2:     return 2;
    case DType::NF4:     return 4;
    default:             return 0;
  }
}

inline bool dtype_is_quantized(DType d) {
  return d == DType::F8_E4M3 || d == DType::I8 || d == DType::I4 || d == DType::I2 ||
         d == DType::VQ2 || d == DType::NF4;
}

// Bytes needed to store `n` elements of dtype `d` (rounds 4-bit up to whole bytes).
inline size_t dtype_storage_bytes(DType d, size_t n) {
  const size_t bits = static_cast<size_t>(dtype_bits(d)) * n;
  return (bits + 7) / 8;
}

DType        dtype_from_string(std::string_view s);
const char*  dtype_to_string(DType d);

}  // namespace aga
