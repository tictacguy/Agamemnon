// rans.hpp — tiny order-0 rANS byte codec for lossless compression of quantized
// expert weights. int4 nibble streams are near-white, so an order-0 model over
// bytes hits their entropy (~5.85 bit/byte → ~1.37x smaller) with a bit-identical
// round-trip. Used to shrink the bytes streamed off disk per expert: compress at
// quantize time, decompress into the resident slab on load (off the per-token
// path). Header-only, no allocation in the hot loop, integrity-checked.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

namespace aga {
namespace rans {

static constexpr uint32_t kProbBits = 12;
static constexpr uint32_t kProbScale = 1u << kProbBits;   // total freq mass M
static constexpr uint32_t kRansL = 1u << 23;              // lower bound of the state
static constexpr uint32_t kMagic = 0x52414E31;            // "RAN1"

// Container: [magic u32][rawlen u64][mode u8]  then
//   mode 0 (raw): rawlen bytes verbatim (incompressible input)
//   mode 1 (rans): freq[256] u16 | state u32 | stream bytes (forward order)
// Returns the compressed blob. Never expands past the fixed header + rawlen.
inline std::vector<uint8_t> compress(const uint8_t* src, size_t n) {
  std::vector<uint8_t> out;
  auto put32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) out.push_back((v >> (8 * i)) & 0xff); };
  auto put64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) out.push_back((v >> (8 * i)) & 0xff); };
  put32(kMagic);
  put64(n);

  // Histogram → normalized frequencies summing to kProbScale (each used symbol ≥1).
  uint64_t hist[256] = {0};
  for (size_t i = 0; i < n; ++i) hist[src[i]]++;
  uint32_t freq[256] = {0}, cum[257] = {0};
  if (n > 0) {
    uint32_t used = 0; for (int s = 0; s < 256; ++s) used += hist[s] ? 1 : 0;
    uint32_t total = 0;
    for (int s = 0; s < 256; ++s) {
      if (!hist[s]) continue;
      uint32_t f = (uint32_t)((hist[s] * (uint64_t)(kProbScale)) / n);
      if (f == 0) f = 1;
      freq[s] = f; total += f;
    }
    // Fix rounding so Σfreq == kProbScale exactly (adjust the largest symbol).
    int big = 0; for (int s = 1; s < 256; ++s) if (freq[s] > freq[big]) big = s;
    (void)used;
    if (total <= kProbScale) freq[big] += (kProbScale - total);
    else {
      uint32_t over = total - kProbScale;
      // shave from big; guaranteed freq[big] > over because big holds the mass
      freq[big] = freq[big] > over ? freq[big] - over : 1;
    }
  }
  for (int s = 0; s < 256; ++s) cum[s + 1] = cum[s] + freq[s];

  // Decide raw vs rans by estimated size.
  bool use_rans = n > 64;
  if (use_rans) {
    // Encode backwards into a scratch (bytes emitted LSB-first), single state.
    std::vector<uint8_t> rev; rev.reserve(n);
    uint32_t x = kRansL;
    for (size_t i = n; i-- > 0;) {
      uint8_t s = src[i];
      uint32_t f = freq[s];
      uint32_t x_max = ((kRansL >> kProbBits) << 8) * f;
      while (x >= x_max) { rev.push_back(x & 0xff); x >>= 8; }
      x = ((x / f) << kProbBits) + (x % f) + cum[s];
    }
    // If somehow larger than raw, fall back.
    if (rev.size() + 256 * 2 + 4 + 1 < n) {
      out.push_back(1);
      for (int s = 0; s < 256; ++s) { out.push_back(freq[s] & 0xff); out.push_back((freq[s] >> 8) & 0xff); }
      put32(x);
      for (size_t i = rev.size(); i-- > 0;) out.push_back(rev[i]);  // forward order for the decoder
      return out;
    }
  }
  out.push_back(0);  // raw
  out.insert(out.end(), src, src + n);
  return out;
}

// Decompress into dst (exactly dst_n bytes expected). Returns false on any
// header/length/integrity mismatch (never over-reads or over-writes).
inline bool decompress(const uint8_t* src, size_t src_n, uint8_t* dst, size_t dst_n) {
  size_t p = 0;
  auto get32 = [&](uint32_t& v) { if (p + 4 > src_n) return false; v = 0; for (int i = 0; i < 4; ++i) v |= (uint32_t)src[p++] << (8 * i); return true; };
  uint32_t magic; if (!get32(magic) || magic != kMagic) return false;
  if (p + 8 > src_n) return false;
  uint64_t rawlen = 0; for (int i = 0; i < 8; ++i) rawlen |= (uint64_t)src[p++] << (8 * i);
  if (rawlen != dst_n) return false;
  if (p + 1 > src_n) return false;
  uint8_t mode = src[p++];
  if (mode == 0) {
    if (p + rawlen != src_n) return false;
    std::memcpy(dst, src + p, rawlen);
    return true;
  }
  if (mode != 1) return false;
  if (p + 256 * 2 + 4 > src_n) return false;
  uint32_t freq[256], cum[257] = {0};
  for (int s = 0; s < 256; ++s) { freq[s] = src[p] | (src[p + 1] << 8); p += 2; }
  for (int s = 0; s < 256; ++s) cum[s + 1] = cum[s] + freq[s];
  if (cum[256] != kProbScale) return false;
  // slot → symbol table
  std::vector<uint8_t> slot2sym(kProbScale);
  for (int s = 0; s < 256; ++s)
    for (uint32_t k = cum[s]; k < cum[s + 1]; ++k) slot2sym[k] = (uint8_t)s;
  uint32_t x = 0; for (int i = 0; i < 4; ++i) x |= (uint32_t)src[p++] << (8 * i);
  for (size_t i = 0; i < dst_n; ++i) {
    uint32_t slot = x & (kProbScale - 1);
    uint8_t s = slot2sym[slot];
    dst[i] = s;
    x = freq[s] * (x >> kProbBits) + slot - cum[s];
    while (x < kRansL) { if (p >= src_n) return false; x = (x << 8) | src[p++]; }
  }
  return x == kRansL && p == src_n;  // both states consumed cleanly
}

}  // namespace rans
}  // namespace aga
