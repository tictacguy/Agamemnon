// expert_manager.hpp — streams MoE experts straight from the model's native
// safetensors, one expert slice at a time.
//
// Inkling stores all 256 experts of a layer in two fused tensors (w13 = gate+up,
// w2 = down). We never copy or split them: acquire(layer, e) points WeightRefs
// at expert e's byte slice and advises the kernel to fault those pages in. The
// OS page cache is the RAM tier; cold experts fall back to SSD. On top we keep
// heat counters (LFRU), pin the hottest experts, and prefetch the next layer's
// likely experts so I/O overlaps compute — the throughput levers for running a
// ~975B model out of ~250 GB of RAM.
#pragma once
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "aga/config.hpp"
#include "aga/ops.hpp"
#include "aga/safetensors.hpp"

namespace aga {

enum class Location : uint8_t { SSD = 0, RAM = 1, GPU = 2 };

struct ExpertHandle {
  WeightRef gate;
  WeightRef up;
  WeightRef down;
  bool valid() const { return gate.valid() && up.valid() && down.valid(); }
};

struct ExpertManagerStats {
  uint64_t acquires = 0;
  uint64_t hits = 0;      // already faulted-in (resident)
  uint64_t misses = 0;    // first touch this layer step
  uint64_t evictions = 0;
  uint64_t prefetches = 0;
  size_t   resident = 0;
  size_t   capacity = 0;
  size_t   pinned = 0;
  size_t   resident_bytes = 0;
};

class ExpertManager {
 public:
  // `st` must outlive the manager. `max_resident` bounds how many expert slices
  // are advised-resident at once (0 => auto-size from RAM).
  ExpertManager(const SafeTensors* st, const ModelConfig& cfg, size_t max_resident = 0);

  // Point WeightRefs at expert e's slice and fault it in. Cheap: no copy.
  ExpertHandle acquire(int64_t layer, int64_t expert);

  // Predictive warm: advise the expert's pages WILLNEED without touching state.
  void prefetch(int64_t layer, int64_t expert);

  void set_pinned(int64_t layer, int64_t expert, bool pinned);
  void pin_hot_experts(size_t top_n);

  ExpertManagerStats stats() const;
  const ModelConfig& config() const { return cfg_; }

 private:
  int64_t key(int64_t l, int64_t e) const { return l * cfg_.n_routed_experts + e; }
  std::string w13_name(int64_t layer) const;
  std::string w2_name(int64_t layer) const;
  ExpertHandle slice(int64_t layer, int64_t expert) const;  // pure, no I/O
  void advise(int64_t layer, int64_t expert, bool willneed) const;
  void evict_if_needed_locked();

  const SafeTensors* st_;
  ModelConfig cfg_;
  int64_t inter_, hidden_;
  size_t capacity_;

  struct Slot { uint32_t heat = 0; uint32_t last = 0; bool resident = false; bool pinned = false; };
  mutable std::mutex mu_;
  std::unordered_map<int64_t, Slot> slots_;
  uint32_t clock_ = 0;
  mutable ExpertManagerStats stats_;
};

}  // namespace aga
