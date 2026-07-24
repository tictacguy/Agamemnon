// resource_plan.hpp — measure the host and derive a runtime plan for the model.
//
// agamemnon adapts to the machine instead of assuming one: from RAM / cores /
// VRAM / model size it works out how much of the expert set fits in the page
// cache, whether decoding will be I/O- or compute-bound, and whether quantizing
// to int4 would help — then reports the plan so the choice is explicit.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "aga/config.hpp"
#include "aga/device.hpp"

namespace aga {

struct ResourcePlan {
  size_t host_ram = 0;
  size_t total_vram = 0;
  int cores = 0;
  int threads = 0;

  size_t model_disk_bytes = 0;      // full checkpoint on disk
  size_t expert_bytes = 0;          // one expert (gate+up+down)
  int64_t moe_layers = 0;
  int64_t active_experts_per_tok = 0;
  size_t active_bytes_per_tok = 0;  // expert bytes streamed per token
  int64_t total_experts = 0;
  size_t total_expert_bytes = 0;
  size_t experts_in_ram = 0;        // how many experts the page cache can hold
  size_t expert_cache = 0;          // resident-expert bound
  bool io_bound = false;
  bool recommend_int4 = false;
  double int4_experts_in_ram = 0;

  std::vector<std::string> report() const;  // human-readable lines
};

// `expert_dtype` is the ACTUAL on-disk expert precision (int4/int2/…); pass
// DType::Unknown to fall back to the model's native weight dtype. Getting this
// right is what makes "GB/token" reflect the quantized size, not bf16.
ResourcePlan plan_resources(const ModelConfig& cfg, const DeviceTopology& topo,
                            size_t model_disk_bytes, DType expert_dtype = DType::Unknown);

}  // namespace aga
