#include "aga/expert_manager.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "aga/log.hpp"

#if defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <unistd.h>
#endif

namespace aga {

static size_t host_ram_bytes() {
#if defined(__APPLE__)
  int mib[2] = {CTL_HW, HW_MEMSIZE};
  uint64_t mem = 0; size_t len = sizeof(mem);
  return sysctl(mib, 2, &mem, &len, nullptr, 0) == 0 ? mem : (size_t(8) << 30);
#else
  long p = sysconf(_SC_PHYS_PAGES), ps = sysconf(_SC_PAGE_SIZE);
  return (p > 0 && ps > 0) ? static_cast<size_t>(p) * ps : (size_t(8) << 30);
#endif
}

ExpertManager::ExpertManager(const SafeTensors* st, const ModelConfig& cfg, size_t max_resident)
    : st_(st), cfg_(cfg), inter_(cfg.moe_intermediate), hidden_(cfg.hidden_size) {
  if (max_resident == 0) {
    if (const char* e = std::getenv("AGA_EXPERT_CACHE")) {
      long v = std::atol(e);
      if (v > 0) max_resident = static_cast<size_t>(v);
    }
  }
  if (max_resident == 0) {
    // Bytes per expert (w13 gate+up + w2 down), then ~60% of RAM as the budget.
    const size_t per = dtype_storage_bytes(cfg.weight_dtype,
                                           static_cast<size_t>(3) * inter_ * hidden_);
    const size_t budget = static_cast<size_t>(host_ram_bytes() * 0.60);
    max_resident = std::max<size_t>(cfg.n_active_experts * 4, per ? budget / per : 1024);
  }
  const size_t floor = static_cast<size_t>(cfg.n_active_experts + cfg.n_shared_experts + 4) * 2;
  capacity_ = std::max(floor, max_resident);
  stats_.capacity = capacity_;
  AGA_INFO("ExpertManager(safetensors): capacity=%zu experts, %.1f MB/expert",
           capacity_,
           dtype_storage_bytes(cfg.weight_dtype, (size_t)3 * inter_ * hidden_) / 1e6);
}

std::string ExpertManager::w13_name(int64_t layer) const {
  char b[96];
  std::snprintf(b, sizeof(b), "model.llm.layers.%lld.mlp.experts.w13_weight", (long long)layer);
  return b;
}
std::string ExpertManager::w2_name(int64_t layer) const {
  char b[96];
  std::snprintf(b, sizeof(b), "model.llm.layers.%lld.mlp.experts.w2_weight", (long long)layer);
  return b;
}

// Build the three weight refs for expert e by slicing the fused tensors.
// w13: [E, 2*inter, hidden]  -> gate = rows[0,inter), up = rows[inter,2inter)
// w2 : [E, hidden, inter]    -> down
ExpertHandle ExpertManager::slice(int64_t layer, int64_t e) const {
  ExpertHandle h;
  const SafeTensors::View* w13 = st_->find(w13_name(layer));
  const SafeTensors::View* w2 = st_->find(w2_name(layer));
  if (!w13 || !w2) return h;
  const DType dt = w13->dtype;
  const int bits = dtype_bits(dt);
  const int64_t gate_up_elems = 2 * inter_ * hidden_;
  const int64_t down_elems = hidden_ * inter_;
  const uint8_t* w13_base = w13->data + (gate_up_elems * e * bits) / 8;
  const uint8_t* w2_base = w2->data + (down_elems * e * bits) / 8;

  h.gate.data = w13_base;
  h.gate.dtype = dt; h.gate.rows = inter_; h.gate.cols = hidden_;
  h.up.data = w13_base + (inter_ * hidden_ * bits) / 8;
  h.up.dtype = dt; h.up.rows = inter_; h.up.cols = hidden_;
  h.down.data = w2_base;
  h.down.dtype = w2->dtype; h.down.rows = hidden_; h.down.cols = inter_;
  return h;
}

void ExpertManager::advise(int64_t layer, int64_t e, bool willneed) const {
  const int bits = dtype_bits(cfg_.weight_dtype);
  const int64_t w13_elems = 2 * inter_ * hidden_;
  const int64_t w2_elems = hidden_ * inter_;
  st_->advise_range(w13_name(layer), (w13_elems * e * bits) / 8, (w13_elems * bits) / 8, willneed);
  st_->advise_range(w2_name(layer), (w2_elems * e * bits) / 8, (w2_elems * bits) / 8, willneed);
}

void ExpertManager::evict_if_needed_locked() {
  size_t resident = 0;
  for (auto& [k, s] : slots_) if (s.resident) ++resident;
  while (resident > capacity_) {
    // LFRU: evict the coldest non-pinned resident (freq primary, recency tiebreak).
    int64_t victim = -1;
    uint64_t worst = UINT64_MAX;
    for (auto& [k, s] : slots_) {
      if (!s.resident || s.pinned) continue;
      uint32_t age = clock_ - s.last, recent = age < 255 ? 255 - age : 0;
      uint64_t score = (static_cast<uint64_t>(s.heat) << 8) | recent;
      if (score < worst) { worst = score; victim = k; }
    }
    if (victim < 0) break;  // all resident experts are pinned
    Slot& s = slots_[victim];
    advise(victim / cfg_.n_routed_experts, victim % cfg_.n_routed_experts, /*willneed=*/false);
    s.resident = false;
    ++stats_.evictions;
    --resident;
  }
}

ExpertHandle ExpertManager::acquire(int64_t layer, int64_t expert) {
  ExpertHandle h = slice(layer, expert);  // pure, cheap
  std::lock_guard<std::mutex> lock(mu_);
  ++stats_.acquires;
  Slot& s = slots_[key(layer, expert)];
  s.heat++;
  s.last = clock_++;
  if (s.resident) {
    ++stats_.hits;
  } else {
    ++stats_.misses;
    advise(layer, expert, /*willneed=*/true);  // fault the slice in
    s.resident = true;
    evict_if_needed_locked();
  }
  return h;
}

void ExpertManager::prefetch(int64_t layer, int64_t expert) {
  std::lock_guard<std::mutex> lock(mu_);
  Slot& s = slots_[key(layer, expert)];
  if (s.resident) return;
  advise(layer, expert, /*willneed=*/true);
  s.resident = true;
  ++stats_.prefetches;
  evict_if_needed_locked();
}

void ExpertManager::set_pinned(int64_t layer, int64_t expert, bool pinned) {
  std::lock_guard<std::mutex> lock(mu_);
  Slot& s = slots_[key(layer, expert)];
  s.pinned = pinned;
  if (pinned && !s.resident) { advise(layer, expert, true); s.resident = true; }
}

void ExpertManager::pin_hot_experts(size_t top_n) {
  std::vector<std::pair<uint32_t, int64_t>> ranked;
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& [k, s] : slots_) ranked.emplace_back(s.heat, k);
  }
  std::partial_sort(ranked.begin(), ranked.begin() + std::min(top_n, ranked.size()),
                    ranked.end(), std::greater<>());
  for (size_t i = 0; i < std::min(top_n, ranked.size()); ++i)
    set_pinned(ranked[i].second / cfg_.n_routed_experts,
               ranked[i].second % cfg_.n_routed_experts, true);
}

ExpertManagerStats ExpertManager::stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  ExpertManagerStats s = stats_;
  s.resident = 0; s.pinned = 0;
  for (auto& [k, sl] : slots_) { if (sl.resident) ++s.resident; if (sl.pinned) ++s.pinned; }
  const size_t per = dtype_storage_bytes(cfg_.weight_dtype, (size_t)3 * inter_ * hidden_);
  s.resident_bytes = s.resident * per;
  return s;
}

}  // namespace aga
