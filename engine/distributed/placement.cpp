#include <cstdint>
#include "aga/distributed.hpp"

#include "aga/log.hpp"

namespace aga {

ParallelConfig plan_parallelism(const DeviceTopology& topo, const ModelConfig& cfg) {
  ParallelConfig pc;
  const int ngpu = static_cast<int>(topo.gpus.size());
  if (ngpu <= 1) {
    // Single device (or CPU): everything on one rank. Experts still tier across
    // VRAM/RAM/SSD via the ExpertManager — no cross-device collectives needed.
    return pc;
  }
  // Default policy for a single multi-GPU node: pure expert parallelism, which
  // is what MoE benefits from most (each GPU owns a disjoint expert slice, the
  // router gathers/scatters tokens). Tensor/pipeline parallel are opt-in for
  // very wide dense matrices or extreme depth.
  pc.expert_parallel = ngpu;
  pc.tensor_parallel = 1;
  pc.pipeline_parallel = 1;
  pc.world_size = ngpu;
  pc.rank = 0;
  AGA_INFO("parallel plan: expert_parallel=%d across %d GPUs (%lld experts/GPU)",
           pc.expert_parallel, ngpu,
           (long long)(cfg.n_routed_experts / (pc.expert_parallel ? pc.expert_parallel : 1)));
  return pc;
}

int Placement::expert_owner(int64_t layer, int64_t expert) const {
  if (pc_.expert_parallel <= 1) return 0;
  // Interleave (layer, expert) so no single rank gets a hot layer's whole set.
  int64_t global = layer * cfg_.n_routed_experts + expert;
  return static_cast<int>(global % pc_.expert_parallel);
}

int Placement::layer_owner(int64_t layer) const {
  if (pc_.pipeline_parallel <= 1) return 0;
  const int64_t per_stage = (cfg_.n_layers + pc_.pipeline_parallel - 1) / pc_.pipeline_parallel;
  return static_cast<int>(layer / per_stage);
}

// ---------------------------------------------------------------------------
// Collectives — single-node no-ops (a NCCL build overrides these).
// ---------------------------------------------------------------------------
namespace collective {

#if defined(AGA_NCCL)
// Real NCCL/MPI implementation would live here (V4). Kept out of the default
// build so there is zero dependency on GPU networking libraries.
#error "AGA_NCCL backend not yet implemented — see ROADMAP.md V4"
#else
void init(const ParallelConfig& pc) {
  if (pc.is_distributed())
    AGA_WARN("distributed plan requested but built without NCCL; running single-rank");
}
void all_reduce_sum(float*, size_t) {}
void broadcast(float*, size_t, int) {}
void barrier() {}
void shutdown() {}
bool distributed_available() { return false; }
#endif

}  // namespace collective
}  // namespace aga
