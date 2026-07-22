#include "aga/dtype.hpp"

namespace aga {

DType dtype_from_string(std::string_view s) {
  if (s == "f32" || s == "float32" || s == "fp32") return DType::F32;
  if (s == "f16" || s == "float16" || s == "fp16") return DType::F16;
  if (s == "bf16" || s == "bfloat16") return DType::BF16;
  if (s == "f8_e4m3" || s == "fp8" || s == "f8") return DType::F8_E4M3;
  if (s == "i8" || s == "int8") return DType::I8;
  if (s == "i4" || s == "int4") return DType::I4;
  if (s == "i2" || s == "int2") return DType::I2;
  if (s == "vq2") return DType::VQ2;
  if (s == "nf4") return DType::NF4;
  return DType::Unknown;
}

const char* dtype_to_string(DType d) {
  switch (d) {
    case DType::F32:     return "f32";
    case DType::F16:     return "f16";
    case DType::BF16:    return "bf16";
    case DType::F8_E4M3: return "f8_e4m3";
    case DType::I8:      return "i8";
    case DType::I4:      return "i4";
    case DType::I2:      return "i2";
    case DType::VQ2:     return "vq2";
    case DType::NF4:     return "nf4";
    default:             return "unknown";
  }
}

}  // namespace aga
