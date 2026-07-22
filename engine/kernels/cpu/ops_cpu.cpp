// ops_cpu.cpp — reference CPU implementation of the runtime kernels.
//
// Correctness-first, but row-parallel and with fused dequant+dot so a quantized
// expert is never fully expanded in memory. The CUDA backend mirrors these
// semantics (see engine/kernels/cuda/).
#include <cstdint>
#include "aga/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "aga/moe_backend.hpp"
#include "aga/threadpool.hpp"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace aga {

// SIMD kernels can be disabled at runtime for A/B validation: AGA_NO_SIMD=1.
static bool simd_enabled() {
  static bool v = (std::getenv("AGA_NO_SIMD") == nullptr);
  return v;
}

#if defined(__AVX2__)
static inline float hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  lo = _mm_add_ps(lo, hi);
  __m128 sh = _mm_movehl_ps(lo, lo);
  lo = _mm_add_ps(lo, sh);
  sh = _mm_shuffle_ps(lo, lo, 0x1);
  lo = _mm_add_ss(lo, sh);
  return _mm_cvtss_f32(lo);
}

// AVX2 int4 (asymmetric, per-group) row·x. Unpacks 8 nibbles from 4 bytes per
// iteration, dequantizes ((code-zp)*scale) and FMAs against x. Group-major so
// scale/zero are hoisted. Falls to scalar for the <8 tail of a group.
static float i4_row_dot_avx2(const uint8_t* w, const float* scales, const float* zeros,
                             int64_t cols, int gs, const float* x) {
  double acc = 0.0;
  const int64_t ng = (cols + gs - 1) / gs;
  const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
  const __m256i mask = _mm256_set1_epi32(0xF);
  for (int64_t g = 0; g < ng; ++g) {
    const int64_t lo = g * gs, hi = std::min<int64_t>(cols, lo + gs);
    const float scale = scales ? scales[g] : 1.0f;
    const float zp = zeros ? zeros[g] : 0.0f;
    const __m256 vzp = _mm256_set1_ps(zp);
    __m256 vacc = _mm256_setzero_ps();
    int64_t k = lo;
    const uint8_t* wp = w + (lo >> 1);  // lo is a multiple of gs (even) => byte-aligned
    for (; k + 8 <= hi; k += 8, wp += 4) {
      uint32_t packed;
      std::memcpy(&packed, wp, 4);
      __m256i codes = _mm256_and_si256(
          _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(packed)), shifts), mask);
      __m256 f = _mm256_sub_ps(_mm256_cvtepi32_ps(codes), vzp);
      __m256 vx = _mm256_loadu_ps(x + k);
      vacc = _mm256_fmadd_ps(f, vx, vacc);
    }
    double gacc = hsum256(vacc);
    for (; k < hi; ++k) {  // scalar tail (<8 elements)
      uint8_t byte = w[k >> 1];
      uint8_t code = (k & 1) ? (byte >> 4) : (byte & 0x0F);
      gacc += (static_cast<float>(code) - zp) * x[k];
    }
    acc += gacc * scale;
  }
  return static_cast<float>(acc);
}
static inline int32_t hsum_i32(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  lo = _mm_add_epi32(lo, hi);
  lo = _mm_hadd_epi32(lo, lo);
  lo = _mm_hadd_epi32(lo, lo);
  return _mm_cvtsi128_si32(lo);
}
#endif  // __AVX2__

// ---------------------------------------------------------------------------
// Integer int8×int4 dot (the fast expert path). The activation is quantized to
// int8 once per projection (per-vector absmax scale) and dotted against the
// int4 weight codes in the integer domain, with the per-group zero-point folded
// out: dot_g = scale_g * xscale * ( Σ code·xq − zp_g · Σxq_g ). This turns the
// hot loop into wide integer MACs instead of fp32 FMAs. Disable with AGA_NO_SIMD.
// ---------------------------------------------------------------------------

// Quantize x[cols] -> int8 xq[] + per-group sums gsum[]; returns the scale.
static float quantize_activation_i8(const float* x, int64_t cols, int gs,
                                    int8_t* xq, int32_t* gsum) {
  float amax = 0.0f;
  for (int64_t i = 0; i < cols; ++i) { float a = std::fabs(x[i]); if (a > amax) amax = a; }
  const float xscale = amax > 0.0f ? amax / 127.0f : 1.0f;
  const float inv = 1.0f / xscale;
  const int64_t ng = (cols + gs - 1) / gs;
  for (int64_t g = 0; g < ng; ++g) {
    const int64_t lo = g * gs, hi = std::min<int64_t>(cols, lo + gs);
    int32_t s = 0;
    for (int64_t k = lo; k < hi; ++k) {
      int q = static_cast<int>(std::lround(x[k] * inv));
      q = q > 127 ? 127 : (q < -127 ? -127 : q);
      xq[k] = static_cast<int8_t>(q);
      s += q;
    }
    gsum[g] = s;
  }
  return xscale;
}

// int4 weight row (rr, interleaved-aware) · int8 activation. Scalar reference.
static inline float i4_dot_i8_scalar(const uint8_t* w, const float* scales, const float* zeros,
                                     int64_t cols, int gs, const int8_t* xq,
                                     const int32_t* gsum, float xscale) {
  const int64_t ng = (cols + gs - 1) / gs;
  double acc = 0.0;
  for (int64_t g = 0; g < ng; ++g) {
    const int64_t lo = g * gs, hi = std::min<int64_t>(cols, lo + gs);
    const float sc = scales ? scales[g] : 1.0f;
    const float zp = zeros ? zeros[g] : 0.0f;
    int32_t raw = 0;
    for (int64_t k = lo; k < hi; ++k) {
      uint8_t byte = w[k >> 1];
      uint8_t code = (k & 1) ? (byte >> 4) : (byte & 0x0F);
      raw += static_cast<int>(code) * static_cast<int>(xq[k]);
    }
    acc += static_cast<double>(sc) * xscale * (static_cast<double>(raw) - static_cast<double>(zp) * gsum[g]);
  }
  return static_cast<float>(acc);
}

#if defined(__AVX2__)
// AVX2 int8×int4: unpack 32 nibbles (16 bytes) into element order, maddubs with
// 32 int8 activations, accumulate int32. ~4x the fp32-lane throughput.
static float i4_dot_i8_avx2(const uint8_t* w, const float* scales, const float* zeros,
                            int64_t cols, int gs, const int8_t* xq,
                            const int32_t* gsum, float xscale) {
  const int64_t ng = (cols + gs - 1) / gs;
  const __m128i lowmask = _mm_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);
  double acc = 0.0;
  for (int64_t g = 0; g < ng; ++g) {
    const int64_t lo = g * gs, hi = std::min<int64_t>(cols, lo + gs);
    const float sc = scales ? scales[g] : 1.0f;
    const float zp = zeros ? zeros[g] : 0.0f;
    const uint8_t* wp = w + (lo >> 1);
    __m256i iacc = _mm256_setzero_si256();
    int64_t k = lo;
    for (; k + 32 <= hi; k += 32, wp += 16) {
      __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp));
      __m128i lo4 = _mm_and_si128(bytes, lowmask);                        // even-element codes
      __m128i hi4 = _mm_and_si128(_mm_srli_epi16(bytes, 4), lowmask);     // odd-element codes
      __m256i codes = _mm256_set_m128i(_mm_unpackhi_epi8(lo4, hi4),
                                       _mm_unpacklo_epi8(lo4, hi4));      // element order
      __m256i xqv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + k));
      __m256i prod = _mm256_maddubs_epi16(codes, xqv);   // u8·s8 -> int16 pairs
      iacc = _mm256_add_epi32(iacc, _mm256_madd_epi16(prod, ones16));
    }
    int32_t raw = hsum_i32(iacc);
    for (; k < hi; ++k) {
      uint8_t byte = w[k >> 1];
      uint8_t code = (k & 1) ? (byte >> 4) : (byte & 0x0F);
      raw += static_cast<int>(code) * static_cast<int>(xq[k]);
    }
    acc += static_cast<double>(sc) * xscale * (static_cast<double>(raw) - static_cast<double>(zp) * gsum[g]);
  }
  return static_cast<float>(acc);
}
#endif

// int4 row · int8-activation, honoring interleaved row_stride. Picks SIMD if built.
static inline float i4_dot_i8(const WeightRef& W, int64_t r, const int8_t* xq,
                              const int32_t* gsum, float xscale) {
  const int64_t cols = W.cols;
  const int gs = W.group_size > 0 ? W.group_size : static_cast<int>(cols);
  const int64_t rr = r * (W.row_stride > 0 ? W.row_stride : 1);
  const int64_t ng = (cols + gs - 1) / gs;
  const uint8_t* w = W.data + rr * ((cols + 1) / 2);
  const float* sc = W.scales ? W.scales + rr * ng : nullptr;
  const float* ze = W.zeros ? W.zeros + rr * ng : nullptr;
#if defined(__AVX2__)
  if (simd_enabled() && (gs % 32 == 0))
    return i4_dot_i8_avx2(w, sc, ze, cols, gs, xq, gsum, xscale);
#endif
  return i4_dot_i8_scalar(w, sc, ze, cols, gs, xq, gsum, xscale);
}

// ---------------------------------------------------------------------------
// Scalar dtype decoders
// ---------------------------------------------------------------------------
float f16_to_f32(uint16_t h) {
  uint32_t sign = (h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x3FF;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      // subnormal: normalize
      exp = 127 - 15 + 1;
      while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
      mant &= 0x3FF;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 0x1F) {
    bits = sign | 0x7F800000u | (mant << 13);  // inf/nan
  } else {
    bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

float bf16_to_f32(uint16_t b) {
  uint32_t bits = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

float f8_e4m3_to_f32(uint8_t v) {
  uint32_t sign = (v & 0x80u) << 24;
  uint32_t exp = (v >> 3) & 0x0F;
  uint32_t mant = v & 0x07;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) { bits = sign; }
    else {
      int e = -6;
      while ((mant & 0x08) == 0) { mant <<= 1; e--; }
      mant &= 0x07;
      bits = sign | static_cast<uint32_t>((e + 127)) << 23 | (mant << 20);
    }
  } else if (exp == 0x0F && mant == 0x07) {
    bits = sign | 0x7F800000u;  // treat as inf (E4M3 has no inf; nan pattern)
  } else {
    bits = sign | ((exp - 7 + 127) << 23) | (mant << 20);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

// NF4 code -> normalized float (QLoRA lookup table).
static const float kNF4[16] = {
    -1.0f,          -0.6961928f,   -0.5250730f,   -0.3949175f,
    -0.2844416f,    -0.1848922f,   -0.0910038f,    0.0f,
     0.0795803f,     0.1609302f,    0.2461123f,    0.3379152f,
     0.4407098f,     0.5626170f,    0.7229568f,    1.0f};

// I2 code -> level: the MSE-optimal (Lloyd-Max) 4-level quantizer for a unit
// Gaussian. Weights are ~Gaussian, so scaling this by a per-group std beats a
// uniform min-max grid at 2 bits (~34% vs ~49% mean recon error). The quantizer
// (tools/quantize.py) must use the matching decision boundaries {-.9816,0,.9816}.
static const float kI2[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};

// ---------------------------------------------------------------------------
// Fused dequant + dot: returns dot(W.row(r), x)
// ---------------------------------------------------------------------------
static inline float row_dot(const WeightRef& W, int64_t r, const float* x) {
  const int64_t cols = W.cols;
  const int64_t rr = r * (W.row_stride > 0 ? W.row_stride : 1);  // storage row (interleaved-aware)
  double acc = 0.0;
  switch (W.dtype) {
    case DType::F32: {
      const float* w = reinterpret_cast<const float*>(W.data) + rr * cols;
      for (int64_t k = 0; k < cols; ++k) acc += static_cast<double>(w[k]) * x[k];
      break;
    }
    case DType::F16: {
      const uint16_t* w = reinterpret_cast<const uint16_t*>(W.data) + rr * cols;
      for (int64_t k = 0; k < cols; ++k) acc += f16_to_f32(w[k]) * x[k];
      break;
    }
    case DType::BF16: {
      const uint16_t* w = reinterpret_cast<const uint16_t*>(W.data) + rr * cols;
      for (int64_t k = 0; k < cols; ++k) acc += bf16_to_f32(w[k]) * x[k];
      break;
    }
    case DType::F8_E4M3: {
      const uint8_t* w = W.data + rr * cols;
      for (int64_t k = 0; k < cols; ++k) acc += f8_e4m3_to_f32(w[k]) * x[k];
      break;
    }
    case DType::I8: {
      const int8_t* w = reinterpret_cast<const int8_t*>(W.data) + rr * cols;
      const float scale = W.scales ? W.scales[rr] : 1.0f;
      for (int64_t k = 0; k < cols; ++k) acc += (static_cast<float>(w[k]) * scale) * x[k];
      break;
    }
    case DType::I4:
    case DType::NF4: {
      // Two 4-bit codes per byte: element 2k in low nibble, 2k+1 in high nibble.
      // Group-major loop: the scale/zero and the group index are hoisted out of
      // the inner loop (the per-element `k/gs` division and scale lookup were the
      // int4 hot-path bottleneck), and two nibbles are unpacked per byte.
      const uint8_t* w = W.data + rr * ((cols + 1) / 2);
      const int gs = W.group_size > 0 ? W.group_size : static_cast<int>(cols);
      const int64_t n_groups = (cols + gs - 1) / gs;
      const float* scales = W.scales ? W.scales + rr * n_groups : nullptr;
      const float* zeros = W.zeros ? W.zeros + rr * n_groups : nullptr;
      const bool nf4 = (W.dtype == DType::NF4);
#if defined(__AVX2__)
      // Vectorized path for int4 (the expert hot path). NF4 (lookup table) and
      // odd group sizes stay on the scalar path below.
      if (!nf4 && simd_enabled() && (gs % 8 == 0)) {
        return i4_row_dot_avx2(w, scales, zeros, cols, gs, x);
      }
#endif
      for (int64_t g = 0; g < n_groups; ++g) {
        const int64_t lo = g * gs, hi = std::min<int64_t>(cols, lo + gs);
        const float scale = scales ? scales[g] : 1.0f;
        const float zp = zeros ? zeros[g] : 0.0f;
        double gacc = 0.0;
        int64_t k = lo;
        if (k & 1) {  // leading odd element (only if group starts mid-byte)
          uint8_t c = w[k >> 1] >> 4;
          gacc += (nf4 ? kNF4[c] : (static_cast<float>(c) - zp)) * x[k];
          ++k;
        }
        for (; k + 1 < hi; k += 2) {
          uint8_t byte = w[k >> 1];
          uint8_t c0 = byte & 0x0F, c1 = byte >> 4;
          float v0 = nf4 ? kNF4[c0] : (static_cast<float>(c0) - zp);
          float v1 = nf4 ? kNF4[c1] : (static_cast<float>(c1) - zp);
          gacc += v0 * x[k] + v1 * x[k + 1];
        }
        if (k < hi) {  // odd tail
          uint8_t byte = w[k >> 1];
          uint8_t c = (k & 1) ? (byte >> 4) : (byte & 0x0F);
          gacc += (nf4 ? kNF4[c] : (static_cast<float>(c) - zp)) * x[k];
        }
        acc += gacc * scale;
      }
      break;
    }
    case DType::I2: {
      // Four 2-bit codes per byte; non-uniform NF2 codebook + per-group scale.
      const uint8_t* w = W.data + rr * ((cols + 3) / 4);
      const int gs = W.group_size > 0 ? W.group_size : static_cast<int>(cols);
      const int64_t n_groups = (cols + gs - 1) / gs;
      const float* scales = W.scales ? W.scales + rr * n_groups : nullptr;
      const float* cb = W.codebook ? W.codebook : kI2;  // per-tensor adaptive, else fixed NF2
      for (int64_t g = 0; g < n_groups; ++g) {
        const int64_t lo = g * gs, hi = std::min<int64_t>(cols, lo + gs);
        const float scale = scales ? scales[g] : 1.0f;
        double gacc = 0.0;
        for (int64_t k = lo; k < hi; ++k) {
          uint8_t code = (w[k >> 2] >> (2 * (k & 3))) & 0x3;
          gacc += cb[code] * x[k];
        }
        acc += gacc * scale;
      }
      break;
    }
    case DType::VQ2: {
      // 1 byte per 4-weight tuple indexes a 256-entry codebook of 4-vectors.
      const uint8_t* w = W.data + rr * ((cols + 3) / 4);
      const int gs = W.group_size > 0 ? W.group_size : static_cast<int>(cols);
      const int64_t n_groups = (cols + gs - 1) / gs;
      const float* scales = W.scales ? W.scales + rr * n_groups : nullptr;
      const float* cb = W.codebook;  // [256][4]
      for (int64_t g = 0; g < n_groups; ++g) {
        const int64_t lo = g * gs, hi = std::min<int64_t>(cols, lo + gs);
        const float scale = scales ? scales[g] : 1.0f;
        double gacc = 0.0;
        for (int64_t k = lo; k < hi; ++k)
          gacc += cb[(size_t)w[k >> 2] * 4 + (k & 3)] * x[k];
        acc += gacc * scale;
      }
      break;
    }
    default:
      break;
  }
  return static_cast<float>(acc);
}

// ---------------------------------------------------------------------------
// linear
// ---------------------------------------------------------------------------
void linear_bias(const WeightRef& W, const float* x, const float* bias, float* y) {
  parallel_for(static_cast<size_t>(W.rows), [&](size_t begin, size_t end) {
    for (size_t r = begin; r < end; ++r) {
      float v = row_dot(W, static_cast<int64_t>(r), x);
      if (bias) v += bias[r];
      y[r] = v;
    }
  });
}

void linear(const WeightRef& W, const float* x, float* y) {
  linear_bias(W, x, nullptr, y);
}

void dequant_row(const WeightRef& W, int64_t r, float* out) {
  const int64_t cols = W.cols;
  const int64_t rr = r * (W.row_stride > 0 ? W.row_stride : 1);  // storage row (interleaved-aware)
  switch (W.dtype) {
    case DType::F32: {
      const float* w = reinterpret_cast<const float*>(W.data) + rr * cols;
      std::memcpy(out, w, sizeof(float) * cols);
      break;
    }
    case DType::F16: {
      const uint16_t* w = reinterpret_cast<const uint16_t*>(W.data) + rr * cols;
      for (int64_t k = 0; k < cols; ++k) out[k] = f16_to_f32(w[k]);
      break;
    }
    case DType::BF16: {
      const uint16_t* w = reinterpret_cast<const uint16_t*>(W.data) + rr * cols;
      for (int64_t k = 0; k < cols; ++k) out[k] = bf16_to_f32(w[k]);
      break;
    }
    case DType::F8_E4M3: {
      const uint8_t* w = W.data + rr * cols;
      for (int64_t k = 0; k < cols; ++k) out[k] = f8_e4m3_to_f32(w[k]);
      break;
    }
    case DType::I8: {
      const int8_t* w = reinterpret_cast<const int8_t*>(W.data) + rr * cols;
      const float scale = W.scales ? W.scales[rr] : 1.0f;
      for (int64_t k = 0; k < cols; ++k) out[k] = static_cast<float>(w[k]) * scale;
      break;
    }
    case DType::I4:
    case DType::NF4: {
      const uint8_t* w = W.data + rr * ((cols + 1) / 2);
      const int gs = W.group_size > 0 ? W.group_size : static_cast<int>(cols);
      const int64_t n_groups = (cols + gs - 1) / gs;
      const float* scales = W.scales ? W.scales + rr * n_groups : nullptr;
      const float* zeros = W.zeros ? W.zeros + rr * n_groups : nullptr;
      for (int64_t k = 0; k < cols; ++k) {
        uint8_t byte = w[k >> 1];
        uint8_t code = (k & 1) ? (byte >> 4) : (byte & 0x0F);
        const int g = static_cast<int>(k / gs);
        const float scale = scales ? scales[g] : 1.0f;
        if (W.dtype == DType::NF4) {
          out[k] = kNF4[code] * scale;
        } else {
          const float zp = zeros ? zeros[g] : 0.0f;
          out[k] = (static_cast<float>(code) - zp) * scale;
        }
      }
      break;
    }
    case DType::I2: {
      const uint8_t* w = W.data + rr * ((cols + 3) / 4);
      const int gs = W.group_size > 0 ? W.group_size : static_cast<int>(cols);
      const int64_t n_groups = (cols + gs - 1) / gs;
      const float* scales = W.scales ? W.scales + rr * n_groups : nullptr;
      const float* cb = W.codebook ? W.codebook : kI2;
      for (int64_t k = 0; k < cols; ++k) {
        uint8_t code = (w[k >> 2] >> (2 * (k & 3))) & 0x3;
        const int g = static_cast<int>(k / gs);
        const float scale = scales ? scales[g] : 1.0f;
        out[k] = cb[code] * scale;
      }
      break;
    }
    case DType::VQ2: {
      const uint8_t* w = W.data + rr * ((cols + 3) / 4);
      const int gs = W.group_size > 0 ? W.group_size : static_cast<int>(cols);
      const int64_t n_groups = (cols + gs - 1) / gs;
      const float* scales = W.scales ? W.scales + rr * n_groups : nullptr;
      const float* cb = W.codebook;
      for (int64_t k = 0; k < cols; ++k) {
        const int g = static_cast<int>(k / gs);
        const float scale = scales ? scales[g] : 1.0f;
        out[k] = cb[(size_t)w[k >> 2] * 4 + (k & 3)] * scale;
      }
      break;
    }
    default:
      for (int64_t k = 0; k < cols; ++k) out[k] = 0.0f;
      break;
  }
}

// ---------------------------------------------------------------------------
// norms / activations
// ---------------------------------------------------------------------------
void rmsnorm(float* out, const float* x, const float* weight, int64_t dim, double eps) {
  double ss = 0.0;
  for (int64_t i = 0; i < dim; ++i) ss += static_cast<double>(x[i]) * x[i];
  const float inv = static_cast<float>(1.0 / std::sqrt(ss / dim + eps));
  for (int64_t i = 0; i < dim; ++i) out[i] = x[i] * inv * weight[i];
}

void softmax(float* x, int64_t n) {
  if (n <= 0) return;
  float mx = x[0];
  for (int64_t i = 1; i < n; ++i) mx = std::max(mx, x[i]);
  double sum = 0.0;
  for (int64_t i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mx); sum += x[i]; }
  const float inv = static_cast<float>(1.0 / sum);
  for (int64_t i = 0; i < n; ++i) x[i] *= inv;
}

static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

void swiglu_ffn(const WeightRef& gate, const WeightRef& up, const WeightRef& down,
                const float* x, float* out, float scale,
                float* tmp_gate, float* tmp_up) {
  const int64_t inter = gate.rows;
  // gate/up projections in parallel over their shared row space.
  parallel_for(static_cast<size_t>(inter), [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      float g = row_dot(gate, static_cast<int64_t>(i), x);
      float u = row_dot(up, static_cast<int64_t>(i), x);
      tmp_gate[i] = silu(g) * u;
    }
  });
  (void)tmp_up;
  // down projection: out[j] += scale * sum_i down[j,i] * h[i]
  parallel_for(static_cast<size_t>(down.rows), [&](size_t begin, size_t end) {
    for (size_t j = begin; j < end; ++j) {
      float v = row_dot(down, static_cast<int64_t>(j), tmp_gate);
      out[j] += scale * v;
    }
  });
}

// Fast all-int4 expert path: int8 activations + integer dot, router weight
// folded into the SwiGLU output, down projection accumulated straight into out
// (parallel over hidden rows — no serial weighted fold, no out_scratch).
static void moe_experts_i8(const WeightRef* gate, const WeightRef* up, const WeightRef* down,
                           const float* weights, int n, const float* x, float* out,
                           int64_t inter, int64_t hidden, float* h_scratch) {
  const int gs_g = gate[0].group_size > 0 ? gate[0].group_size : static_cast<int>(hidden);
  const int64_t ng_g = (hidden + gs_g - 1) / gs_g;
  std::vector<int8_t> xq(hidden);
  std::vector<int32_t> gsum(ng_g);
  const float xscale = quantize_activation_i8(x, hidden, gs_g, xq.data(), gsum.data());

  parallel_for(static_cast<size_t>(n) * inter, [&](size_t b, size_t e2) {
    for (size_t i = b; i < e2; ++i) {
      const int64_t e = static_cast<int64_t>(i) / inter, r = static_cast<int64_t>(i) % inter;
      const float g = i4_dot_i8(gate[e], r, xq.data(), gsum.data(), xscale);
      const float u = i4_dot_i8(up[e], r, xq.data(), gsum.data(), xscale);
      h_scratch[i] = silu(g) * u * weights[e];  // router weight folded in here
    }
  });

  const int gs_d = down[0].group_size > 0 ? down[0].group_size : static_cast<int>(inter);
  const int64_t ng_d = (inter + gs_d - 1) / gs_d;
  std::vector<int8_t> hq(static_cast<size_t>(n) * inter);
  std::vector<int32_t> hgsum(static_cast<size_t>(n) * ng_d);
  std::vector<float> hxs(n);
  parallel_for(static_cast<size_t>(n), [&](size_t b, size_t e2) {
    for (size_t e = b; e < e2; ++e)
      hxs[e] = quantize_activation_i8(h_scratch + e * inter, inter, gs_d,
                                      hq.data() + e * inter, hgsum.data() + e * ng_d);
  });

  parallel_for(static_cast<size_t>(hidden), [&](size_t b, size_t e2) {
    for (size_t j = b; j < e2; ++j) {
      float acc = 0.0f;
      for (int e = 0; e < n; ++e)
        acc += i4_dot_i8(down[e], static_cast<int64_t>(j), hq.data() + static_cast<size_t>(e) * inter,
                         hgsum.data() + static_cast<size_t>(e) * ng_d, hxs[e]);
      out[j] = acc;
    }
  });
}

void moe_experts(const WeightRef* gate, const WeightRef* up, const WeightRef* down,
                 const float* weights, int n, const float* x, float* out,
                 int64_t inter, int64_t hidden, float* h_scratch, float* out_scratch) {
  if (n <= 0) { std::fill(out, out + hidden, 0.0f); return; }
  // Offload to an accelerator backend (e.g. GPU) if one is registered and it
  // accepts the work; otherwise fall through to the CPU path.
  if (MoeExpertsFn fn = moe_backend()) {
    if (fn(gate, up, down, weights, n, x, out, inter, hidden)) return;
  }
  // Fast path: every active expert is int4 -> int8-activation integer dot.
  // (Mixed hot-int4/cold-int2 sets fall through to the generic path.)
  static const bool i8_off = std::getenv("AGA_NO_I8ACT") != nullptr;
  if (!i8_off) {
    bool all_i4 = true;
    for (int e = 0; e < n; ++e)
      if (gate[e].dtype != DType::I4 || up[e].dtype != DType::I4 || down[e].dtype != DType::I4) {
        all_i4 = false; break;
      }
    if (all_i4) { moe_experts_i8(gate, up, down, weights, n, x, out, inter, hidden, h_scratch); return; }
  }
  // Region A: all experts' gate+up, over the flattened [n * inter] row space.
  parallel_for(static_cast<size_t>(n) * inter, [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      const int64_t e = static_cast<int64_t>(i) / inter;
      const int64_t r = static_cast<int64_t>(i) % inter;
      float g = row_dot(gate[e], r, x);
      float u = row_dot(up[e], r, x);
      h_scratch[i] = silu(g) * u;
    }
  });
  // Region B: all experts' down projection, over [n * hidden].
  parallel_for(static_cast<size_t>(n) * hidden, [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      const int64_t e = static_cast<int64_t>(i) / hidden;
      const int64_t j = static_cast<int64_t>(i) % hidden;
      out_scratch[i] = row_dot(down[e], j, h_scratch + e * inter);
    }
  });
  // Weighted accumulation into out.
  std::fill(out, out + hidden, 0.0f);
  for (int e = 0; e < n; ++e) {
    const float w = weights[e];
    const float* eo = out_scratch + static_cast<size_t>(e) * hidden;
    for (int64_t j = 0; j < hidden; ++j) out[j] += w * eo[j];
  }
}

float quantize_activation_i8_pub(const float* x, int64_t cols, int gs, int8_t* xq, int32_t* gsum) {
  return quantize_activation_i8(x, cols, gs, xq, gsum);
}

void expert_ffn_batch_i4(const WeightRef& gate, const WeightRef& up, const WeightRef& down,
                         const int8_t* xq_all, const int32_t* gsum_all, const float* xscale_all,
                         int64_t ng_g, const int* tok, const float* w, int nt,
                         float* const* out_all, int64_t inter, int64_t hidden,
                         float* h_buf, int8_t* hq_buf, int32_t* hgsum_buf, float* hxs_buf) {
  // gate/up: weight row loaded once, reused across all nt bucket tokens (L2 reuse).
  parallel_for(static_cast<size_t>(inter), [&](size_t rb, size_t re) {
    for (size_t r = rb; r < re; ++r) {
      for (int p = 0; p < nt; ++p) {
        const int8_t* xqt = xq_all + static_cast<size_t>(tok[p]) * hidden;
        const int32_t* gst = gsum_all + static_cast<size_t>(tok[p]) * ng_g;
        const float g = i4_dot_i8(gate, static_cast<int64_t>(r), xqt, gst, xscale_all[tok[p]]);
        const float u = i4_dot_i8(up, static_cast<int64_t>(r), xqt, gst, xscale_all[tok[p]]);
        h_buf[static_cast<size_t>(p) * inter + r] = silu(g) * u * w[p];  // router weight folded
      }
    }
  });
  const int gs_d = down.group_size > 0 ? down.group_size : static_cast<int>(inter);
  const int64_t ng_d = (inter + gs_d - 1) / gs_d;
  for (int p = 0; p < nt; ++p)
    hxs_buf[p] = quantize_activation_i8(h_buf + static_cast<size_t>(p) * inter, inter, gs_d,
                                        hq_buf + static_cast<size_t>(p) * inter,
                                        hgsum_buf + static_cast<size_t>(p) * ng_d);
  // down: weight row loaded once, accumulated into each bucket token's output.
  parallel_for(static_cast<size_t>(hidden), [&](size_t jb, size_t je) {
    for (size_t j = jb; j < je; ++j)
      for (int p = 0; p < nt; ++p)
        out_all[tok[p]][j] += i4_dot_i8(down, static_cast<int64_t>(j),
                                        hq_buf + static_cast<size_t>(p) * inter,
                                        hgsum_buf + static_cast<size_t>(p) * ng_d, hxs_buf[p]);
  });
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------
void rope_apply(float* vec, int64_t n_heads, int64_t head_dim, int64_t pos, double theta) {
  const int64_t half = head_dim / 2;
  for (int64_t h = 0; h < n_heads; ++h) {
    float* v = vec + h * head_dim;
    for (int64_t i = 0; i < half; ++i) {
      double freq = 1.0 / std::pow(theta, (2.0 * i) / head_dim);
      double angle = pos * freq;
      float c = static_cast<float>(std::cos(angle));
      float s = static_cast<float>(std::sin(angle));
      float x0 = v[i];
      float x1 = v[i + half];
      v[i]        = x0 * c - x1 * s;
      v[i + half] = x0 * s + x1 * c;
    }
  }
}

// ---------------------------------------------------------------------------
// elementwise
// ---------------------------------------------------------------------------
void add_inplace(float* a, const float* b, int64_t n) {
  for (int64_t i = 0; i < n; ++i) a[i] += b[i];
}
void scale_inplace(float* a, float s, int64_t n) {
  for (int64_t i = 0; i < n; ++i) a[i] *= s;
}
float dot(const float* a, const float* b, int64_t n) {
  double acc = 0.0;
  for (int64_t i = 0; i < n; ++i) acc += static_cast<double>(a[i]) * b[i];
  return static_cast<float>(acc);
}

}  // namespace aga
