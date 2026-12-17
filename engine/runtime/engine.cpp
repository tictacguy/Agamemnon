#include <cstdint>
#include <memory>
#include "aga/engine.hpp"

#include <stdexcept>

#include "aga/device.hpp"
#include "aga/log.hpp"
#include "aga/model.hpp"

namespace aga {

// ---------------------------------------------------------------------------
// CPU engine: wraps Model + a single SequenceState.
// ---------------------------------------------------------------------------
namespace {
class CpuEngine : public InferenceEngine {
 public:
  explicit CpuEngine(std::unique_ptr<Model> m) : model_(std::move(m)) {}

  const ModelConfig& config() const override { return model_->config(); }
  void reset(int64_t max_ctx) override {
    seq_ = std::make_unique<SequenceState>(model_->config(), max_ctx);
  }
  void forward(int64_t token, float* logits) override {
    if (!seq_) reset(model_->config().max_seq_len);
    model_->forward(*seq_, token, logits);
  }
  void forward_batch(const int* tokens, int n, float* last_logits) override {
    if (!seq_) reset(model_->config().max_seq_len);
    model_->forward_batch(*seq_, tokens, n, last_logits);
  }
  void forward_batch_logits(const int* tokens, int n, float* logits_per_pos) override {
    if (!seq_) reset(model_->config().max_seq_len);
    model_->forward_batch_all(*seq_, tokens, n, logits_per_pos);
  }
  void rewind(int64_t new_pos) override { if (seq_) seq_->truncate(new_pos); }
  bool spec_capable() const override {
    return model_->tensors().expert_quant_dtype() == DType::I4 && !model_->config().use_sconv;
  }
  int64_t position() const override { return seq_ ? seq_->position() : 0; }
  int64_t max_context() const override { return seq_ ? seq_->max_context() : 0; }
  ExpertManagerStats expert_stats() const override { return model_->experts().stats(); }
  const char* device() const override { return "cpu"; }
  void pin_hot_experts(size_t n) override { model_->experts().pin_hot_experts(n); }
  void dump_expert_frequencies(const std::string& path) override {
    model_->experts().dump_frequencies(path);
  }
  std::vector<std::vector<uint32_t>> expert_heat() const override {
    return model_->experts().heat_grid();
  }
  void set_active_reduction(int64_t topk, double topp) override {
    model_->set_active_reduction(topk, topp);
  }
  void enable_imatrix() override { model_->enable_imatrix(); }
  void dump_imatrix(const std::string& path) override { model_->dump_imatrix(path); }
  bool enable_route_trace(const std::string& path) override {
    return model_->enable_route_trace(path);
  }

 private:
  std::unique_ptr<Model> model_;
  std::unique_ptr<SequenceState> seq_;
};
}  // namespace

// Provided by engine/cuda/cuda_engine.cu when built with -DAGA_CUDA.
#if defined(AGA_HAVE_CUDA)
std::unique_ptr<InferenceEngine> make_cuda_engine(const std::string& model_dir);
#endif

std::unique_ptr<InferenceEngine> InferenceEngine::load(const std::string& model_dir,
                                                       const std::string& device) {
  std::string want = device;
#if defined(AGA_HAVE_CUDA)
  const bool cuda_built = true;
#else
  const bool cuda_built = false;
#endif
  bool gpu_present = detect_topology().has_cuda();
  (void)cuda_built; (void)gpu_present;

  // The CUDA backend is being re-ported to the native safetensors loader, so
  // "auto" resolves to CPU for now (the right backend for small-VRAM hosts:
  // experts stream from RAM/SSD, not VRAM). Pass --device cuda to force it.
  if (want == "auto") want = "cpu";

  if (want == "cuda") {
#if defined(AGA_HAVE_CUDA)
    if (!gpu_present) throw std::runtime_error("device=cuda requested but no GPU detected");
    AGA_INFO("engine: CUDA backend");
    return make_cuda_engine(model_dir);
#else
    throw std::runtime_error("device=cuda requested but binary was built without -DAGA_CUDA");
#endif
  }

  AGA_INFO("engine: CPU backend");
  return std::make_unique<CpuEngine>(Model::load(model_dir));
}

}  // namespace aga
