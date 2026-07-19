// weights_format.hpp — on-disk container for agamemnon weight tensors.
//
// A weight file is a flat sequence of TensorRecords. Each record is a fixed
// 128-byte header followed by: raw data, then optional f32 scales, then optional
// f32 zero-points. Multiple named tensors live in one file (e.g. an expert file
// holds "gate", "up", "down"). The Python converter writes the exact same
// layout — keep the two in sync.
#pragma once
#include <cstdint>

namespace aga {

constexpr char kTensorMagic[4] = {'A', 'G', 'T', 'N'};
constexpr uint32_t kTensorHeaderSize = 128;
constexpr uint32_t kMaxDims = 6;

// Flags
constexpr uint32_t kFlagHasScales = 1u << 0;
constexpr uint32_t kFlagHasZeros = 1u << 1;

#pragma pack(push, 1)
struct TensorRecordHeader {
  char     magic[4];            // "AGTN"
  char     name[32];            // null-padded tensor name
  uint32_t dtype;               // aga::DType
  uint32_t group_size;          // quant group size (0 => per-row / none)
  uint32_t flags;               // kFlag*
  uint32_t ndim;                // number of valid dims
  uint64_t dims[kMaxDims];      // logical shape
  uint64_t data_bytes;          // length of raw weight payload
  uint64_t scales_bytes;        // length of f32 scales (0 if none)
  uint64_t zeros_bytes;         // length of f32 zeros (0 if none)
  // total: 4 + 32 + 16 + 48 + 24 = 124; padded to 128 below.
  uint8_t  reserved[4];
};
#pragma pack(pop)

static_assert(sizeof(TensorRecordHeader) == kTensorHeaderSize,
              "TensorRecordHeader must be exactly 128 bytes");

}  // namespace aga
