// cuda_engine.cu — CUDA backend entrypoint.
//
// The device-resident forward is being re-ported onto the native-safetensors
// loader (the CPU path was rewired first: it streams fused experts straight from
// the model's .safetensors, no conversion). Until that port lands, requesting
// device=cuda raises a clear error so callers fall back to the CPU backend —
// which is the right backend for the 12 GB-VRAM / large-RAM target anyway
// (experts stream from RAM/SSD, not VRAM). See docs/ROADMAP.md.
#include <memory>
#include <stdexcept>
#include <string>

#include "aga/engine.hpp"

namespace aga {

std::unique_ptr<InferenceEngine> make_cuda_engine(const std::string& /*model_dir*/) {
  throw std::runtime_error(
      "CUDA backend is being re-ported to the native safetensors loader; "
      "use --device cpu (the intended backend for small-VRAM + large-RAM hosts).");
}

}  // namespace aga
