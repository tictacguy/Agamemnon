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
  const DType wdt = st->expert_quant_dtype() == DType::Unknown ? cfg.weight_dtype
                                                               : st->expert_quant_dtype();
  const size_t per = dtype_storage_bytes(wdt, static_cast<size_t>(3) * inter_ * hidden_);
  if (max_resident == 0) {
    // Fraction of RAM to spend on the resident expert set. Default 0.85 (a
    // dedicated inference box); lower it with AGA_RAM_FRACT if the host is shared.
    double fract = 0.85;
    if (const char* f = std::getenv("AGA_RAM_FRACT")) { double v = std::atof(f); if (v > 0 && v < 1) fract = v; }
    const size_t budget = static_cast<size_t>(host_ram_bytes() * fract);
    max_resident = std::max<size_t>(cfg.n_active_experts * 4, per ? budget / per : 1024);
  }
  const size_t floor = static_cast<size_t>(cfg.n_active_experts + cfg.n_shared_experts + 4) * 2;
  capacity_ = std::max(floor, max_resident);
  stats_.capacity = capacity_;
  const size_t total_experts = (size_t)(cfg.n_layers - cfg.first_k_dense) * cfg.n_routed_experts;
  AGA_INFO("ExpertManager(safetensors): capacity=%zu / %zu experts (%.0f%% resident), %.1f MB/expert (%s)",
           capacity_, total_experts,
           total_experts ? 100.0 * std::min(capacity_, total_experts) / total_experts : 100.0,
           per / 1e6, dtype_to_string(wdt));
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
// w13: [E, 2*inter, hidden] fused gate/up INTERLEAVED by row (2i=gate[i],
//   2i+1=up[i]) -- the same convention as the dense MLP; row_stride=2 selects
//   the even/odd rows without materializing.
// w2 : [E, hidden, inter]    -> down
ExpertHandle ExpertManager::slice(int64_t layer, int64_t e) const {
  ExpertHandle h;
  const SafeTensors::View* w13 = st_->find(w13_name(layer));
  const SafeTensors::View* w2 = st_->find(w2_name(layer));
  if (!w13 || !w2) return h;

  const DType qt = st_->expert_quant_dtype();
  if (qt == DType::Unknown) {  // bf16 (native) path
    const DType dt = w13->dtype;
    const int bits = dtype_bits(dt);
    const uint8_t* w13b = w13->data + (2 * inter_ * hidden_ * e * bits) / 8;
    const uint8_t* w2b = w2->data + (hidden_ * inter_ * e * bits) / 8;
    h.gate = {w13b, nullptr, nullptr, inter_, hidden_, 0, dt, 2};
    h.up = {w13b + (hidden_ * bits) / 8, nullptr, nullptr, inter_, hidden_, 0, dt, 2};
    h.down = {w2b, nullptr, nullptr, hidden_, inter_, 0, w2->dtype, 1};
    return h;
  }

  // Quantized (int4/int8) path: slice packed data + per-expert scales/zeros.
  const int gs = st_->expert_group_size();
  const int bits = dtype_bits(qt);
  const bool grouped = (qt == DType::I4 || qt == DType::NF4 || qt == DType::I2);
  const SafeTensors::View* w13s = st_->find(w13_name(layer) + ".scale");
  const SafeTensors::View* w2s = st_->find(w2_name(layer) + ".scale");
  const SafeTensors::View* w13z = st_->find(w13_name(layer) + ".zero");
  const SafeTensors::View* w2z = st_->find(w2_name(layer) + ".zero");
  if (!w13s || !w2s) return h;

  const int64_t ng13 = grouped ? (hidden_ + gs - 1) / gs : 1;  // groups along hidden
  const int64_t ng2 = grouped ? (inter_ + gs - 1) / gs : 1;    // groups along inter
  const uint8_t* w13b = w13->data + (2 * inter_ * hidden_ * e * bits) / 8;
  const uint8_t* w2b = w2->data + (hidden_ * inter_ * e * bits) / 8;
  const float* w13sc = reinterpret_cast<const float*>(w13s->data) + e * 2 * inter_ * ng13;
  const float* w2sc = reinterpret_cast<const float*>(w2s->data) + e * hidden_ * ng2;
  const float* w13ze = w13z ? reinterpret_cast<const float*>(w13z->data) + e * 2 * inter_ * ng13 : nullptr;
  const float* w2ze = w2z ? reinterpret_cast<const float*>(w2z->data) + e * hidden_ * ng2 : nullptr;
  const int g = grouped ? gs : 0;

  // Interleaved: up starts one (data + scale) row in, both stride by 2.
  h.gate = {w13b, w13sc, w13ze, inter_, hidden_, g, qt, 2};
  h.up = {w13b + (hidden_ * bits) / 8, w13sc + ng13,
          w13ze ? w13ze + ng13 : nullptr, inter_, hidden_, g, qt, 2};
  h.down = {w2b, w2sc, w2ze, hidden_, inter_, g, qt, 1};
  return h;
}

void ExpertManager::advise(int64_t layer, int64_t e, bool willneed) const {
  DType qt = st_->expert_quant_dtype();
  const int bits = dtype_bits(qt == DType::Unknown ? cfg_.weight_dtype : qt);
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

// Keep EXACTLY the top-N hottest experts pinned (protected from eviction).
// Re-pinnable: experts that cool off get unpinned so the hot set can shift as
// the conversation's topic moves.
void ExpertManager::pin_hot_experts(size_t top_n) {
  std::vector<std::pair<uint32_t, int64_t>> ranked;
  {
    std::lock_guard<std::mutex> lock(mu_);
    ranked.reserve(slots_.size());
    for (auto& [k, s] : slots_) { ranked.emplace_back(s.heat, k); s.pinned = false; }
  }
  const size_t n = std::min(top_n, ranked.size());
  std::partial_sort(ranked.begin(), ranked.begin() + n, ranked.end(), std::greater<>());
  for (size_t i = 0; i < n; ++i)
    set_pinned(ranked[i].second / cfg_.n_routed_experts,
               ranked[i].second % cfg_.n_routed_experts, true);
}

ExpertManagerStats ExpertManager::stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  ExpertManagerStats s = stats_;
  s.resident = 0; s.pinned = 0;
  for (auto& [k, sl] : slots_) { if (sl.resident) ++s.resident; if (sl.pinned) ++s.pinned; }
  const DType wdt = st_->expert_quant_dtype() == DType::Unknown ? cfg_.weight_dtype
                                                                : st_->expert_quant_dtype();
  const size_t per = dtype_storage_bytes(wdt, (size_t)3 * inter_ * hidden_);
  s.resident_bytes = s.resident * per;
  return s;
}

}  // namespace aga
