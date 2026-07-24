#include "aga/resource_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <thread>

#include "aga/threadpool.hpp"

namespace aga {

static std::string human(size_t bytes) {
  char b[32];
  double g = bytes / 1e9;
  if (g >= 1000) std::snprintf(b, sizeof(b), "%.1f TB", g / 1000);
  else if (g >= 1) std::snprintf(b, sizeof(b), "%.1f GB", g);
  else std::snprintf(b, sizeof(b), "%.0f MB", bytes / 1e6);
  return b;
}

ResourcePlan plan_resources(const ModelConfig& cfg, const DeviceTopology& topo,
                            size_t model_disk_bytes, DType expert_dtype) {
  ResourcePlan p;
  p.host_ram = topo.host_ram;
  p.total_vram = topo.total_vram();
  p.cores = static_cast<int>(std::thread::hardware_concurrency());
  p.threads = thread_count();
  p.model_disk_bytes = model_disk_bytes;

  const int64_t inter = cfg.moe_intermediate, hidden = cfg.hidden_size;
  // Use the ACTUAL expert precision (int4/int2/…) so GB/token reflects what's
  // really streamed, not the bf16 size (that was a 4× overestimate on int4).
  const DType edt = expert_dtype == DType::Unknown ? cfg.weight_dtype : expert_dtype;
  p.expert_bytes = dtype_storage_bytes(edt, (size_t)3 * inter * hidden);
  p.moe_layers = cfg.n_layers - cfg.first_k_dense;
  p.active_experts_per_tok = cfg.n_active_experts + cfg.n_shared_experts;
  p.active_bytes_per_tok = (size_t)p.active_experts_per_tok * p.moe_layers * p.expert_bytes;
  p.total_experts = cfg.n_routed_experts * p.moe_layers;
  p.total_expert_bytes = (size_t)p.total_experts * p.expert_bytes;

  const size_t budget = (size_t)(p.host_ram * 0.60);
  p.experts_in_ram = p.expert_bytes ? budget / p.expert_bytes : 0;
  p.expert_cache = std::max<size_t>(p.active_experts_per_tok * 4, p.experts_in_ram);

  // I/O-bound when the full expert set cannot stay resident in RAM.
  p.io_bound = p.total_expert_bytes > p.host_ram;

  // int4 shrinks each expert ~4x (bf16 -> 4-bit): more of the set fits in the
  // page cache and every fault reads ~4x less. Only recommend it when the experts
  // are STILL high-bit — never suggest "quantize to int4" on an int4/int2 checkpoint.
  const bool is_highbits = dtype_bits(edt) >= 16;
  p.recommend_int4 = p.io_bound && is_highbits;
  const size_t int4_expert_bytes = dtype_storage_bytes(DType::I4, (size_t)3 * inter * hidden);
  p.int4_experts_in_ram = int4_expert_bytes ? (double)budget / int4_expert_bytes : 0;
  return p;
}

std::vector<std::string> ResourcePlan::report() const {
  std::vector<std::string> out;
  char b[256];

  std::snprintf(b, sizeof(b), "resource plan:");
  out.push_back(b);
  std::snprintf(b, sizeof(b), "  host: %s RAM, %d cores (%d threads), VRAM %s",
                human(host_ram).c_str(), cores, threads,
                total_vram ? human(total_vram).c_str() : "none");
  out.push_back(b);
  std::snprintf(b, sizeof(b), "  model: %s on disk, %lld MoE layers, %lld experts/layer, %s each",
                human(model_disk_bytes).c_str(), (long long)moe_layers,
                (long long)(total_experts / std::max<int64_t>(1, moe_layers)),
                human(expert_bytes).c_str());
  out.push_back(b);
  std::snprintf(b, sizeof(b), "  per token: %lld active experts x %lld layers = %s streamed",
                (long long)active_experts_per_tok, (long long)moe_layers,
                human(active_bytes_per_tok).c_str());
  out.push_back(b);
  double pct = total_experts ? 100.0 * experts_in_ram / total_experts : 100.0;
  std::snprintf(b, sizeof(b), "  page cache holds ~%zu of %lld experts (%.0f%%) -> %s",
                std::min<size_t>(experts_in_ram, (size_t)total_experts), (long long)total_experts,
                std::min(100.0, pct),
                io_bound ? "working set > RAM, disk-streaming (I/O bound)"
                         : "working set fits RAM after warmup");
  out.push_back(b);
  std::snprintf(b, sizeof(b), "  expert cache: %zu resident; threads: %d", expert_cache, threads);
  out.push_back(b);
  if (total_vram > 0) {
    std::snprintf(b, sizeof(b),
                  "  GPU present (%s VRAM): with a -DAGA_CUDA=ON build the expert FFN is "
                  "offloaded automatically (VRAM-cached int4, scales with the card; AGA_GPU=0 to disable).",
                  human(total_vram).c_str());
    out.push_back(b);
  }
  if (recommend_int4) {
    std::snprintf(b, sizeof(b),
                  "  RECOMMENDATION: quantize experts to int4 for ~4x less I/O "
                  "(~%.0f experts would fit in RAM vs %zu now):",
                  int4_experts_in_ram, experts_in_ram);
    out.push_back(b);
    out.push_back("    python3 tools/quantize.py --src <model> --out <model>-int4 --dtype auto");
  }
  return out;
}

}  // namespace aga
