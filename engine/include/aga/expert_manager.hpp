// expert_manager.hpp — the memory-hierarchy manager for MoE experts.
//
// Experts vastly outnumber what fits in fast memory (Inkling: 96*512 experts),
// so we treat them as a paged working set across three tiers:
//
//     GPU VRAM  (fastest, tiny)   <- hottest experts, CUDA build only
//     Host RAM  (page cache)      <- recently used, mmap-resident
//     SSD/NVMe  (mmap-backed)     <- cold, faulted in on demand
//
// Each expert is one mmap'd file (gate/up/down tensors). "Loading" an expert is
// mapping it + advising the kernel to fault its pages in; "evicting" is
// dropping the mapping under an LRU bound. Popularity counters let us pin the
// hottest experts so they never leave RAM. Prefetch requests run on a
// background thread so the router's next-token predictions can warm experts
// while the GPU/CPU is busy with the current token.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "aga/config.hpp"
#include "aga/weights_io.hpp"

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
  uint64_t hits = 0;         // already resident
  uint64_t misses = 0;       // faulted from SSD
  uint64_t evictions = 0;
  uint64_t prefetches = 0;
  size_t   resident = 0;     // experts currently mapped
  size_t   capacity = 0;
  size_t   pinned = 0;
  size_t   resident_bytes = 0;
};

class ExpertManager {
 public:
  // `max_resident_experts` bounds how many experts stay mapped at once. Pass 0
  // to auto-size from available RAM and the config's expert byte size.
  ExpertManager(std::string model_dir, const ModelConfig& cfg,
                size_t max_resident_experts = 0);
  ~ExpertManager();

  // Map (if needed) and return the three weight matrices for one expert.
  // Touches LRU and popularity counters. The returned refs stay valid until the
  // expert is evicted, which cannot happen for experts touched in the current
  // layer step as long as capacity > experts-per-layer (always true).
  ExpertHandle acquire(int64_t layer, int64_t expert);

  // Queue an asynchronous prefetch (predictive warming) for an expert. Cheap;
  // returns immediately. The background thread maps + faults it in.
  void prefetch(int64_t layer, int64_t expert);

  // Pin/unpin an expert so it is never evicted (and mlock'd if the OS allows).
  void set_pinned(int64_t layer, int64_t expert, bool pinned);

  // Pin the top-N most frequently routed experts seen so far.
  void pin_hot_experts(size_t top_n);

  Location location_of(int64_t layer, int64_t expert) const;
  ExpertManagerStats stats() const;
  const ModelConfig& config() const { return cfg_; }

 private:
  int64_t key(int64_t layer, int64_t expert) const { return layer * cfg_.n_routed_experts + expert; }
  std::string expert_path(int64_t layer, int64_t expert) const;

  struct Entry {
    std::unique_ptr<TensorFile> file;
    ExpertHandle handle;
    Location location = Location::SSD;
    bool pinned = false;
    bool in_lru = false;                  // whether lru_it is valid
    uint64_t uses = 0;
    std::list<int64_t>::iterator lru_it;  // position in lru_ (valid when in_lru)
  };

  // Loads an expert into `entry` (must hold mutex). Returns false on I/O error.
  bool load_locked(int64_t k, int64_t layer, int64_t expert, Entry& entry);
  void touch_lru_locked(int64_t k, Entry& entry);
  void evict_if_needed_locked();

  void prefetch_worker();

  std::string model_dir_;
  ModelConfig cfg_;
  size_t capacity_;

  mutable std::mutex mu_;
  std::unordered_map<int64_t, Entry> entries_;
  std::list<int64_t> lru_;                 // front = most recent
  std::unordered_map<int64_t, uint64_t> popularity_;

  // Prefetch queue + worker.
  std::deque<int64_t> prefetch_q_;
  std::mutex pf_mu_;
  std::condition_variable pf_cv_;
  std::thread pf_thread_;
  std::atomic<bool> stop_{false};

  // Stats (guarded by mu_ except atomics).
  mutable ExpertManagerStats stats_;
};

}  // namespace aga
