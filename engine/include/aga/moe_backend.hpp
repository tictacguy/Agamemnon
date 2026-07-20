// moe_backend.hpp — pluggable backend for the MoE expert FFN (the compute bulk).
//
// The expert FFN is the one op worth offloading to a GPU: it's ~75% of the
// FLOPs and its weights (int4 experts) are already streamed to RAM. This is the
// modular seam — a CUDA (or any) accelerator registers an implementation at
// startup; if none is registered (or it declines), the CPU path runs. Nothing
// is GPU-model-specific: an accelerator sizes itself from whatever VRAM it finds.
#pragma once
#include <cstdint>

#include "aga/ops.hpp"

namespace aga {

// Compute out[hidden] = sum_e w[e]*down_e(silu(gate_e@x)*(up_e@x)) for n experts.
// Return true if handled; false to fall back to the CPU implementation.
using MoeExpertsFn = bool (*)(const WeightRef* gate, const WeightRef* up, const WeightRef* down,
                              const float* weights, int n, const float* x, float* out,
                              int64_t inter, int64_t hidden);

// Registered by an accelerator module (e.g. engine/cuda/moe_gpu.cu). Thread-safe
// to set once at startup before inference begins.
void register_moe_backend(MoeExpertsFn fn);
MoeExpertsFn moe_backend();  // nullptr => CPU only

}  // namespace aga
