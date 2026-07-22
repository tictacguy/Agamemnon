// ops.hpp — numeric kernels used by the transformer forward pass.
//
// Weights are described by WeightRef: a read-only, possibly-quantized view that
// usually points straight into an mmap'd expert file. Kernels dequantize on the
// fly so we never materialize a full BF16 copy of a cold expert.
#pragma once
#include <cstdint>

#include "aga/dtype.hpp"

namespace aga {

// A 2-D weight matrix stored row-major as [rows, cols], matching torch
// nn.Linear.weight (out_features, in_features): y[rows] = W @ x[cols].
//
// Quantization scheme:
//   F32/F16/BF16/F8 : `data` only, no scales.
//   I8              : per-row symmetric scale (scales[row]), zeros unused.
//   I4/NF4          : per-group scale along the input dim. group_size columns
//                     share one scale; scales has rows * ceil(cols/group_size)
//                     entries, row-major. zeros optional (asymmetric int4).
struct WeightRef {
  const uint8_t* data = nullptr;
  const float* scales = nullptr;
  const float* zeros = nullptr;
  int64_t rows = 0;
  int64_t cols = 0;
  int group_size = 0;   // 0 => per-row scale
  DType dtype = DType::F32;
  int64_t row_stride = 1;  // storage rows to advance per logical row (2 => interleaved gate/up)
  const float* codebook = nullptr;  // optional per-tensor code->level table (I2 adaptive); null => fixed

  bool valid() const { return data != nullptr && rows > 0 && cols > 0; }
};

// Decode a single stored value to float (scalar helpers, used by kernels/tests).
float f16_to_f32(uint16_t h);
float bf16_to_f32(uint16_t b);
float f8_e4m3_to_f32(uint8_t v);

// y[rows] = W @ x[cols]. Parallelized across rows; dequantizes W per row.
void linear(const WeightRef& W, const float* x, float* y);

// y[rows] = W @ x + bias (bias may be null).
void linear_bias(const WeightRef& W, const float* x, const float* bias, float* y);

// Dequantize a single row of W into out[cols] (used for embedding lookups).
void dequant_row(const WeightRef& W, int64_t r, float* out);

// RMSNorm: out[i] = x[i] / rms(x) * weight[i]. weight length == dim.
void rmsnorm(float* out, const float* x, const float* weight, int64_t dim, double eps);

// In-place softmax over the first `n` elements.
void softmax(float* x, int64_t n);

// SwiGLU FFN activation for one expert:
//   h = silu(gate @ x) * (up @ x);  out += scale * (down @ h)
// `tmp_gate` and `tmp_up` are scratch of length intermediate.
void swiglu_ffn(const WeightRef& gate, const WeightRef& up, const WeightRef& down,
                const float* x, float* out, float scale,
                float* tmp_gate, float* tmp_up);

// Batched MoE experts: out[hidden] = sum_e weights[e] * down_e(silu(gate_e@x)*(up_e@x)).
// All `n` experts are computed in just two large parallel regions (gate+up, then
// down) to amortize thread-pool overhead — the key to using many cores well.
// h_scratch must hold n*inter floats, out_scratch n*hidden floats.
void moe_experts(const WeightRef* gate, const WeightRef* up, const WeightRef* down,
                 const float* weights, int n, const float* x, float* out,
                 int64_t inter, int64_t hidden, float* h_scratch, float* out_scratch);

// Expert-major batched FFN (prefill): accumulate one int4 expert's weighted
// SwiGLU FFN over the `nt` tokens listed in tok[] into out[tok[p]][hidden]. Each
// weight row is loaded once and dotted against all the bucket's tokens (L2
// reuse), amortizing per-token weight traffic across the batch. xq_all/gsum_all/
// xscale_all are the whole batch's int8-quantized MoE inputs (hidden dim, ng_g
// groups); tok[] indexes into them and into out_all[]. w[p] is token tok[p]'s
// combining weight. Scratch: h_buf[nt*inter], hq_buf[nt*inter],
// hgsum_buf[nt*ceil(inter/gs)], hxs_buf[nt].
void expert_ffn_batch_i4(const WeightRef& gate, const WeightRef& up, const WeightRef& down,
                         const int8_t* xq_all, const int32_t* gsum_all, const float* xscale_all,
                         int64_t ng_g, const int* tok, const float* w, int nt,
                         float* const* out_all, int64_t inter, int64_t hidden,
                         float* h_buf, int8_t* hq_buf, int32_t* hgsum_buf, float* hxs_buf);

// Quantize a vector to int8 (per-vector absmax) + per-group sums. Returns scale.
float quantize_activation_i8_pub(const float* x, int64_t cols, int gs, int8_t* xq, int32_t* gsum);

// Rotary position embedding applied in place to a [n_heads, head_dim] block for
// one token at absolute position `pos`. Uses the standard rotate-half layout.
void rope_apply(float* vec, int64_t n_heads, int64_t head_dim, int64_t pos, double theta);

// Elementwise helpers.
void add_inplace(float* a, const float* b, int64_t n);         // a += b
void scale_inplace(float* a, float s, int64_t n);               // a *= s
float dot(const float* a, const float* b, int64_t n);

}  // namespace aga
