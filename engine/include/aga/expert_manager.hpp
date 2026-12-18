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
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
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
  uint64_t bytes_streamed = 0;  // expert bytes pread by the prefetch pool
};

// Checks, before any expert is sliced, that the fused tensors `w13n`
// [count, 2*inter, hidden] and `w2n` [count, hidden, inter] hold `count`
// experts in dtype `qt` (Unknown: the tensors' own float dtype), with the
// .scale/.zero/.codebook siblings the slicer reads, or a consistent
// .fse/.fse_off pair when `allow_fse`. Returns "" if valid, else the problem.
std::string check_fused_experts(const SafeTensors& st, const std::string& w13n,
                                const std::string& w2n, int64_t count, DType qt, int gs,
                                int64_t inter, int64_t hidden, bool allow_fse);

class ExpertManager {
 public:
  // `st` must outlive the manager. `max_resident` bounds how many expert slices
  // are advised-resident at once (0 => auto-size from RAM).
  ExpertManager(const SafeTensors* st, const ModelConfig& cfg, size_t max_resident = 0);
  ~ExpertManager();

  // Point WeightRefs at expert e's slice and fault it in. Cheap: no copy.
  ExpertHandle acquire(int64_t layer, int64_t expert);

  // Predictive warm: advise the expert's pages WILLNEED without touching state.
  void prefetch(int64_t layer, int64_t expert);

  void set_pinned(int64_t layer, int64_t expert, bool pinned);
  void pin_hot_experts(size_t top_n);

  // Write per-(layer,expert) selection counts (heat) as JSON for the mixed-
  // precision quantizer to decide which experts deserve higher precision.
  void dump_frequencies(const std::string& path) const;

  // Dense per-(layer,expert) heat grid [n_layers][n_routed_experts] for the live
  // terminal heatmap (`agamemnon chat --watch` / `/map`). Untouched = 0.
  std::vector<std::vector<uint32_t>> heat_grid() const;

  ExpertManagerStats stats() const;
  const ModelConfig& config() const { return cfg_; }

 private:
  int64_t key(int64_t l, int64_t e) const { return l * cfg_.n_routed_experts + e; }
  std::string w13_name(int64_t layer) const;
  std::string w2_name(int64_t layer) const;
  ExpertHandle slice(int64_t layer, int64_t expert) const;  // pure, no I/O
  // Slice expert `idx` from a tier's tensors (name+suffix), with the tier's dtype
  // and group size. suffix "" is the plain checkpoint; ".hot"/".cold" are the
  // mixed-precision tiers.
  ExpertHandle slice_tier(int64_t layer, const char* suffix, int64_t idx,
                          DType qt, int gs) const;
  // Resolve (layer,expert) -> (suffix, tier index, dtype, gs). Handles both the
  // uniform checkpoint and the mixed hot/cold split.
  void tier_of(int64_t layer, int64_t expert, const char*& suffix, int64_t& idx,
               DType& qt, int& gs) const;
  void advise(int64_t layer, int64_t expert, bool willneed) const;
  void warm_expert(int64_t layer, int64_t expert) const;  // pread the expert's bytes into page cache

  // FSE: decode expert `idx`'s rANS-compressed w13/w2 into a resident slab
  // (bounded LRU). Returns the entry (raw int4 bytes), valid until evicted.
  //   may_evict=true  (compute path): always returns an entry, evicting the LRU
  //                   if the slab is full — never null.
  //   may_evict=false (background prefetch): fills the slab only when there's
  //                   spare capacity and returns null when full, so a background
  //                   decode can NEVER evict a slab entry the compute thread is
  //                   still reading (the pointers live in `g_w` across the FFN).
  // used = recency clock (LRU tiebreak); freq = decode-hit count (LFU primary),
  // so the slab evicts frequency-aware like the resident tier, not pure LRU.
  struct Decoded { std::vector<uint8_t> w13, w2; uint32_t used = 0; uint32_t freq = 0; };
  const Decoded* decode_expert(const std::string& n13, const std::string& n2, int64_t idx,
                               int64_t w13_bytes, int64_t w2_bytes, bool may_evict = true) const;
  mutable std::unordered_map<std::string, Decoded> dslab_;
  mutable std::mutex dslab_mu_;
  mutable uint32_t dclock_ = 0;
  void evict_if_needed_locked();
  void load_hot_map();
  void validate() const;  // throws if any tier's tensors cannot hold its experts

  // Background prefetch pool: predicted experts are pread-warmed here so their
  // I/O overlaps the forward's compute instead of stalling the compute threads
  // on synchronous page faults.
  void prefetch_worker();
  std::vector<std::thread> pf_threads_;
  std::deque<int64_t> pf_queue_;  // key(l,e) jobs
  mutable std::mutex pf_mu_;
  std::condition_variable pf_cv_;
  bool pf_stop_ = false;
  mutable std::atomic<uint64_t> bytes_streamed_{0};

  const SafeTensors* st_;
  ModelConfig cfg_;
  int64_t inter_, hidden_;
  size_t capacity_;

  // Mixed-precision-by-popularity: hot experts kept at hi_dtype_, the cold tail
  // at base_dtype_ (from hot_map.json). Empty => uniform checkpoint.
  bool mixed_ = false;
  DType hi_dtype_ = DType::Unknown, base_dtype_ = DType::Unknown;
  int hi_gs_ = 0, base_gs_ = 0;
  std::unordered_map<int64_t, int> hot_idx_, cold_idx_;  // key(l,e) -> index within its tier

  struct Slot { uint32_t heat = 0; uint32_t last = 0; bool resident = false; bool pinned = false; };
  mutable std::mutex mu_;
  std::unordered_map<int64_t, Slot> slots_;
  uint32_t clock_ = 0;
  mutable ExpertManagerStats stats_;
};

}  // namespace aga
