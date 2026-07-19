// distributed.hpp — placement plan for scaling one MoE model across devices.
//
// STATUS: single-node implementation today; the multi-GPU/multi-node collective
// paths (NCCL / InfiniBand) are the V4 milestone. The *plan* is defined now so
// the rest of the engine is written against a stable interface: the scheduler
// asks "which rank owns expert (layer, id)?" and "where do I run this layer?"
// and gets an answer whether there is 1 device or 64.
//
// Three orthogonal parallelisms, matching the design doc:
//   * Tensor parallel   — shard each weight matrix across GPUs (dense math).
//   * Expert parallel   — shard experts across GPUs (the MoE win).
//   * Pipeline parallel — shard layers across GPUs (fit depth).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "aga/config.hpp"
#include "aga/device.hpp"

namespace aga {

struct ParallelConfig {
  int tensor_parallel = 1;    // GPUs cooperating on one matrix
  int expert_parallel = 1;    // GPUs each owning a slice of experts
  int pipeline_parallel = 1;  // GPUs each owning a slice of layers
  int world_size = 1;         // total ranks = tp * ep * pp
  int rank = 0;               // this process's rank

  bool is_distributed() const { return world_size > 1; }
};

// Resolves a placement plan from the detected hardware and model. On a single
// machine this returns a 1-rank plan; the engine runs exactly as before.
ParallelConfig plan_parallelism(const DeviceTopology& topo, const ModelConfig& cfg);

// Ownership queries used by the scheduler / expert manager.
class Placement {
 public:
  Placement(ParallelConfig pc, ModelConfig cfg) : pc_(pc), cfg_(std::move(cfg)) {}

  // Rank that stores expert (layer, expert). Round-robins experts across the
  // expert-parallel group. With ep==1 everything is local (returns rank 0).
  int expert_owner(int64_t layer, int64_t expert) const;

  // Rank responsible for executing `layer` (pipeline stage). pp==1 => rank 0.
  int layer_owner(int64_t layer) const;

  bool is_local_expert(int64_t layer, int64_t expert) const {
    return expert_owner(layer, expert) == pc_.rank;
  }
  bool is_local_layer(int64_t layer) const { return layer_owner(layer) == pc_.rank; }

  const ParallelConfig& config() const { return pc_; }

 private:
  ParallelConfig pc_;
  ModelConfig cfg_;
};

// Collective ops used by the parallel paths. The single-node build links a
// no-op implementation; a NCCL build (AGA_NCCL) overrides these.
namespace collective {
void init(const ParallelConfig& pc);
void all_reduce_sum(float* data, size_t n);            // tensor-parallel reduce
void broadcast(float* data, size_t n, int root);
void barrier();
void shutdown();
bool distributed_available();
}  // namespace collective

}  // namespace aga
