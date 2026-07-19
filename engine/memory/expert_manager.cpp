#include <cstdint>
#include <memory>
#include "aga/expert_manager.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "aga/log.hpp"

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#else
#include <unistd.h>
#endif

namespace aga {

static size_t host_ram_bytes() {
#if defined(__APPLE__)
  int mib[2] = {CTL_HW, HW_MEMSIZE};
  uint64_t mem = 0;
  size_t len = sizeof(mem);
  if (sysctl(mib, 2, &mem, &len, nullptr, 0) == 0) return mem;
  return size_t(8) << 30;
#else
  long pages = sysconf(_SC_PHYS_PAGES);
  long page_size = sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && page_size > 0) return static_cast<size_t>(pages) * page_size;
  return size_t(8) << 30;
#endif
}

// Approximate the on-disk byte size of one expert (gate+up+down) for sizing.
static size_t expert_byte_estimate(const ModelConfig& cfg) {
  const int64_t inter = cfg.moe_intermediate;
  const int64_t hidden = cfg.hidden_size;
  const int64_t elems = 3 * inter * hidden;  // gate, up, down
  return dtype_storage_bytes(cfg.weight_dtype, static_cast<size_t>(elems));
}

ExpertManager::ExpertManager(std::string model_dir, const ModelConfig& cfg,
                             size_t max_resident_experts)
    : model_dir_(std::move(model_dir)), cfg_(cfg) {
  if (max_resident_experts == 0) {
    if (const char* e = std::getenv("AGA_EXPERT_CACHE")) {
      long v = std::atol(e);
      if (v > 0) max_resident_experts = static_cast<size_t>(v);
    }
  }
  if (max_resident_experts == 0) {
    // Use up to ~60% of RAM for the resident expert working set.
    const size_t budget = static_cast<size_t>(host_ram_bytes() * 0.60);
    const size_t per = std::max<size_t>(1, expert_byte_estimate(cfg));
    max_resident_experts = std::max<size_t>(cfg.n_active_experts * 4, budget / per);
  }
  // Never smaller than a couple of layers' worth of active experts, so a single
  // layer step can never evict an expert it is about to use.
  const size_t floor = static_cast<size_t>(cfg.n_active_experts + cfg.n_shared_experts + 4) * 2;
  capacity_ = std::max(floor, max_resident_experts);
  stats_.capacity = capacity_;

  AGA_INFO("ExpertManager: capacity=%zu experts (~%.1f GB), est %.1f MB/expert",
           capacity_,
           capacity_ * expert_byte_estimate(cfg) / 1e9,
           expert_byte_estimate(cfg) / 1e6);

  pf_thread_ = std::thread([this] { prefetch_worker(); });
}

ExpertManager::~ExpertManager() {
  // Set stop_ while holding pf_mu_ so the worker cannot decide to wait after we
  // notify (that lost-wakeup would deadlock the join below).
  {
    std::lock_guard<std::mutex> lock(pf_mu_);
    stop_.store(true);
  }
  pf_cv_.notify_all();
  if (pf_thread_.joinable()) pf_thread_.join();
}

std::string ExpertManager::expert_path(int64_t layer, int64_t expert) const {
  char buf[64];
  std::snprintf(buf, sizeof(buf), "weights/layer_%03lld/expert_%03lld.bin",
                static_cast<long long>(layer), static_cast<long long>(expert));
  return model_dir_ + "/" + buf;
}

bool ExpertManager::load_locked(int64_t /*k*/, int64_t layer, int64_t expert, Entry& entry) {
  auto file = std::make_unique<TensorFile>();
  const std::string path = expert_path(layer, expert);
  if (!file->open(path)) {
    AGA_ERROR("failed to load expert L%lld E%lld from %s: %s",
              (long long)layer, (long long)expert, path.c_str(), file->error().c_str());
    return false;
  }
  const WeightRef* g = file->get("gate");
  const WeightRef* u = file->get("up");
  const WeightRef* d = file->get("down");
  if (!g || !u || !d) {
    AGA_ERROR("expert %s missing gate/up/down tensors", path.c_str());
    return false;
  }
  entry.handle = {*g, *u, *d};
  file->advise_willneed();
  entry.file = std::move(file);
  entry.location = Location::RAM;
  return true;
}

void ExpertManager::touch_lru_locked(int64_t k, Entry& entry) {
  if (entry.in_lru) lru_.erase(entry.lru_it);
  lru_.push_front(k);
  entry.lru_it = lru_.begin();
  entry.in_lru = true;
}

void ExpertManager::evict_if_needed_locked() {
  size_t resident = 0;
  for (auto& [k, e] : entries_) if (e.file) ++resident;
  while (resident > capacity_ && !lru_.empty()) {
    // Walk from the back (least recent) to find an unpinned victim.
    auto it = lru_.end();
    bool evicted = false;
    while (it != lru_.begin()) {
      --it;
      int64_t vk = *it;
      auto ei = entries_.find(vk);
      if (ei == entries_.end() || !ei->second.file || ei->second.pinned) continue;
      Entry& victim = ei->second;
      victim.file->advise_dontneed();
      victim.file.reset();
      victim.location = Location::SSD;
      lru_.erase(it);
      victim.in_lru = false;
      ++stats_.evictions;
      --resident;
      evicted = true;
      break;
    }
    if (!evicted) break;  // everything remaining is pinned
  }
}

ExpertHandle ExpertManager::acquire(int64_t layer, int64_t expert) {
  const int64_t k = key(layer, expert);
  std::lock_guard<std::mutex> lock(mu_);
  ++stats_.acquires;
  ++popularity_[k];

  Entry& e = entries_[k];
  ++e.uses;
  if (e.file) {
    ++stats_.hits;
    touch_lru_locked(k, e);
    return e.handle;
  }
  // Miss: fault in from SSD.
  ++stats_.misses;
  if (!load_locked(k, layer, expert, e)) {
    entries_.erase(k);
    return ExpertHandle{};  // invalid handle signals load failure
  }
  touch_lru_locked(k, e);
  evict_if_needed_locked();
  return e.handle;
}

void ExpertManager::prefetch(int64_t layer, int64_t expert) {
  const int64_t k = key(layer, expert);
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = entries_.find(k);
    if (it != entries_.end() && it->second.file) return;  // already resident
  }
  {
    std::lock_guard<std::mutex> lock(pf_mu_);
    if (prefetch_q_.size() < 4096) prefetch_q_.push_back(k);
  }
  pf_cv_.notify_one();
}

void ExpertManager::prefetch_worker() {
  while (!stop_.load()) {
    int64_t k;
    {
      std::unique_lock<std::mutex> lock(pf_mu_);
      pf_cv_.wait(lock, [&] { return stop_.load() || !prefetch_q_.empty(); });
      if (stop_.load()) return;
      k = prefetch_q_.front();
      prefetch_q_.pop_front();
    }
    const int64_t layer = k / cfg_.n_routed_experts;
    const int64_t expert = k % cfg_.n_routed_experts;
    std::lock_guard<std::mutex> lock(mu_);
    Entry& e = entries_[k];
    if (e.file) continue;
    if (load_locked(k, layer, expert, e)) {
      touch_lru_locked(k, e);
      evict_if_needed_locked();
      ++stats_.prefetches;
    } else {
      entries_.erase(k);
    }
  }
}

void ExpertManager::set_pinned(int64_t layer, int64_t expert, bool pinned) {
  const int64_t k = key(layer, expert);
  std::lock_guard<std::mutex> lock(mu_);
  Entry& e = entries_[k];
  if (pinned && !e.file) {
    if (!load_locked(k, layer, expert, e)) { entries_.erase(k); return; }
    touch_lru_locked(k, e);
  }
  e.pinned = pinned;
  if (e.file) {
    if (pinned) e.file->pin();
    else e.file->unpin();
  }
}

void ExpertManager::pin_hot_experts(size_t top_n) {
  std::vector<std::pair<uint64_t, int64_t>> ranked;
  {
    std::lock_guard<std::mutex> lock(mu_);
    ranked.reserve(popularity_.size());
    for (auto& [k, c] : popularity_) ranked.emplace_back(c, k);
  }
  std::partial_sort(ranked.begin(),
                    ranked.begin() + std::min(top_n, ranked.size()),
                    ranked.end(), std::greater<>());
  for (size_t i = 0; i < std::min(top_n, ranked.size()); ++i) {
    int64_t k = ranked[i].second;
    set_pinned(k / cfg_.n_routed_experts, k % cfg_.n_routed_experts, true);
  }
}

Location ExpertManager::location_of(int64_t layer, int64_t expert) const {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = entries_.find(key(layer, expert));
  if (it == entries_.end() || !it->second.file) return Location::SSD;
  return it->second.location;
}

ExpertManagerStats ExpertManager::stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  ExpertManagerStats s = stats_;
  s.resident = 0;
  s.pinned = 0;
  s.resident_bytes = 0;
  for (auto& [k, e] : entries_) {
    if (e.file) {
      ++s.resident;
      s.resident_bytes += e.file->byte_size();
      if (e.pinned) ++s.pinned;
    }
  }
  return s;
}

}  // namespace aga
