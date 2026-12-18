#include "aga/expert_manager.hpp"

#include <algorithm>
#include <stdexcept>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>

#include "aga/json.hpp"
#include "aga/log.hpp"
#include "aga/rans.hpp"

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
  load_hot_map();
  validate();  // before the prefetch threads exist, so a throw leaves nothing running

  // Spin up the background prefetch pool (env AGA_PREFETCH_THREADS, default 8,
  // 0 disables). These threads pread-warm predicted experts so their I/O
  // overlaps compute — the fix for synchronous mmap faults stalling the workers.
  int pf = 8;
  if (const char* e = std::getenv("AGA_PREFETCH_THREADS")) { int v = std::atoi(e); if (v >= 0) pf = v; }
  for (int i = 0; i < pf; ++i) pf_threads_.emplace_back([this] { prefetch_worker(); });
#if defined(AGA_HAVE_URING)
  const char* how = std::getenv("AGA_URING") ? "io_uring async, depth 16 (AGA_URING)" : "pread warm";
#else
  const char* how = "pread warm";
#endif
  if (pf > 0) AGA_INFO("ExpertManager: %d background prefetch threads (%s)", pf, how);
}

ExpertManager::~ExpertManager() {
  { std::lock_guard<std::mutex> lk(pf_mu_); pf_stop_ = true; }
  pf_cv_.notify_all();
  for (auto& t : pf_threads_) if (t.joinable()) t.join();
}

// Pull an expert's fused-weight bytes into the page cache (both tiers of a
// mixed checkpoint handled via tier_of). Scales are tiny and left to fault.
void ExpertManager::warm_expert(int64_t layer, int64_t e) const {
  const char* suffix; int64_t idx; DType qt; int gs;
  tier_of(layer, e, suffix, idx, qt, gs);
  const int bits = dtype_bits(qt == DType::Unknown ? cfg_.weight_dtype : qt);
  const int64_t w13b = 2 * inter_ * hidden_ * bits / 8;
  const int64_t w2b = hidden_ * inter_ * bits / 8;
  const std::string n13 = w13_name(layer) + suffix, n2 = w2_name(layer) + suffix;
  // FSE: decode into the slab here (in the background) so acquire() is a hit and
  // the rANS decode is OFF the per-token critical path. Reading the compressed
  // blob also warms its pages. may_evict=false so a background decode can never
  // evict an entry the compute thread is still reading. Non-FSE: just warm bytes.
  if (st_->experts_fse() && qt != DType::Unknown && st_->has(n13 + ".fse")) {
    decode_expert(n13, n2, idx, w13b, w2b, /*may_evict=*/false);
  } else {
    st_->warm_range(n13, w13b * idx, w13b);
    st_->warm_range(n2, w2b * idx, w2b);
  }
  bytes_streamed_.fetch_add((uint64_t)(w13b + w2b), std::memory_order_relaxed);
}

void ExpertManager::prefetch_worker() {
  for (;;) {
    int64_t job;
    {
      std::unique_lock<std::mutex> lk(pf_mu_);
      pf_cv_.wait(lk, [this] { return pf_stop_ || !pf_queue_.empty(); });
      if (pf_stop_ && pf_queue_.empty()) return;
      job = pf_queue_.front();
      pf_queue_.pop_front();
    }
    warm_expert(job / cfg_.n_routed_experts, job % cfg_.n_routed_experts);
  }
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

// Mixed-precision manifest: {hi_qtype, hi_group_size, base_qtype, base_group_size,
// layers:{L:[hot expert ids]}}. Hot ids -> .hot tensor index; the rest -> .cold.
void ExpertManager::load_hot_map() {
  std::ifstream f(st_->dir() + "/hot_map.json");
  if (!f) return;
  std::ostringstream ss; ss << f.rdbuf();
  Json j; std::string err;
  if (!Json::try_parse(ss.str(), j, err) || !j.contains("layers")) return;
  hi_dtype_ = dtype_from_string(j.get_string("hi_qtype", "int4"));
  base_dtype_ = dtype_from_string(j.get_string("base_qtype", "int2"));
  hi_gs_ = static_cast<int>(j.get_int("hi_group_size", 128));
  base_gs_ = static_cast<int>(j.get_int("base_group_size", 128));
  const int64_t E = cfg_.n_routed_experts;
  for (const auto& [lk, arr] : j["layers"].members()) {
    const int64_t L = std::atoll(lk.c_str());
    std::vector<char> is_hot(E, 0);
    int hi = 0;
    for (const auto& e : arr.items()) {
      int64_t id = e.as_int();
      if (id >= 0 && id < E) { hot_idx_[key(L, id)] = hi++; is_hot[id] = 1; }
    }
    int cold = 0;  // cold experts keep ascending-id order in the .cold tensor
    for (int64_t id = 0; id < E; ++id)
      if (!is_hot[id]) cold_idx_[key(L, id)] = cold++;
  }
  mixed_ = true;
  AGA_INFO("mixed precision: hot=%s cold=%s (%zu hot experts across %zu layers)",
           dtype_to_string(hi_dtype_), dtype_to_string(base_dtype_),
           hot_idx_.size(), j["layers"].members().size());
}

std::string check_fused_experts(const SafeTensors& st, const std::string& w13n,
                                const std::string& w2n, int64_t count, DType qt, int gs,
                                int64_t inter, int64_t hidden, bool allow_fse) {
  // Sizes are in bytes; config bounds (ModelConfig::validate) keep them in int64.
  auto need = [&](const std::string& name, int64_t bytes, bool f32) -> std::string {
    const SafeTensors::View* v = st.find(name);
    if (!v) return "missing tensor " + name;
    if (f32 && v->dtype != DType::F32) return name + " must be F32";
    if (v->nbytes < bytes)
      return name + " holds " + std::to_string(v->nbytes) + " bytes, needs " + std::to_string(bytes);
    return "";
  };
  auto bits_bytes = [](int64_t elems, int bits) { return (elems * bits + 7) / 8; };
  const int64_t e13 = 2 * inter * hidden, e2 = hidden * inter;  // elements per expert

  if (qt == DType::Unknown) {  // native float experts, sliced with their own dtype
    for (const std::string& n : {w13n, w2n}) {
      const SafeTensors::View* v = st.find(n);
      if (!v) return "missing tensor " + n;
      if (v->dtype != DType::F32 && v->dtype != DType::F16 && v->dtype != DType::BF16 &&
          v->dtype != DType::F8_E4M3)
        return n + ": expert weights need a float dtype or a quantization manifest";
    }
    std::string e = need(w13n, bits_bytes(count * e13, dtype_bits(st.find(w13n)->dtype)), false);
    if (e.empty()) e = need(w2n, bits_bytes(count * e2, dtype_bits(st.find(w2n)->dtype)), false);
    return e;
  }

  const int bits = dtype_bits(qt);
  if (bits == 0) return "unsupported expert dtype";
  const bool grouped = qt == DType::I4 || qt == DType::NF4 || qt == DType::I2 || qt == DType::VQ2;
  if (grouped && gs <= 0) return "group_size must be > 0 for " + std::string(dtype_to_string(qt));
  const int64_t ng13 = grouped ? (hidden + gs - 1) / gs : 1;
  const int64_t ng2 = grouped ? (inter + gs - 1) / gs : 1;

  const bool fse = allow_fse && st.experts_fse() && st.has(w13n + ".fse");
  for (const auto& [n, elems] : {std::pair<std::string, int64_t>{w13n, e13}, {w2n, e2}}) {
    std::string e;
    if (fse) {
      // Per-expert rANS streams: offsets must be in order and inside the blob.
      e = need(n + ".fse", 0, false);
      if (e.empty()) e = need(n + ".fse_off", (count + 1) * 8, false);
      if (!e.empty()) return e;
      const SafeTensors::View* blob = st.find(n + ".fse");
      const SafeTensors::View* offs = st.find(n + ".fse_off");
      int64_t prev = 0;
      for (int64_t i = 0; i <= count; ++i) {
        int64_t o;
        std::memcpy(&o, offs->data + i * 8, 8);
        if (o < prev || o > blob->nbytes) return n + ".fse_off is not a valid offset table";
        prev = o;
      }
    } else {
      e = need(n, bits_bytes(count * elems, bits), false);
    }
    if (e.empty()) {
      const int64_t rows = n == w13n ? 2 * inter : hidden;
      const int64_t sc_bytes = count * rows * (n == w13n ? ng13 : ng2) * 4;
      e = need(n + ".scale", sc_bytes, true);
      if (e.empty() && st.has(n + ".zero")) e = need(n + ".zero", sc_bytes, true);
      if (e.empty() && (qt == DType::I2 || qt == DType::VQ2))
        e = need(n + ".codebook", count * (qt == DType::VQ2 ? 256 * 4 : 4) * 4, true);
    }
    if (!e.empty()) return e;
  }
  return "";
}

// Every (layer, expert) resolves to a tier tensor and an index in it; each tier
// must hold as many experts as the highest index that maps into it.
void ExpertManager::validate() const {
  struct Tier { int64_t count = 0; DType qt = DType::Unknown; int gs = 0; };
  for (int64_t l = 0; l < cfg_.n_layers; ++l) {
    if (!cfg_.layer_is_moe(l)) continue;
    std::map<std::string, Tier> tiers;
    for (int64_t e = 0; e < cfg_.n_routed_experts; ++e) {
      const char* suffix; int64_t idx; DType qt; int gs;
      tier_of(l, e, suffix, idx, qt, gs);
      Tier& t = tiers[suffix];
      t.count = std::max(t.count, idx + 1);
      t.qt = qt;
      t.gs = gs;
    }
    for (const auto& [suffix, t] : tiers) {
      const std::string err = check_fused_experts(*st_, w13_name(l) + suffix, w2_name(l) + suffix,
                                                  t.count, t.qt, t.gs, inter_, hidden_, true);
      if (!err.empty())
        throw std::runtime_error("layer " + std::to_string(l) + " experts: " + err);
    }
  }
}

void ExpertManager::tier_of(int64_t layer, int64_t e, const char*& suffix, int64_t& idx,
                            DType& qt, int& gs) const {
  if (mixed_) {
    auto it = hot_idx_.find(key(layer, e));
    if (it != hot_idx_.end()) { suffix = ".hot"; idx = it->second; qt = hi_dtype_; gs = hi_gs_; return; }
    auto ic = cold_idx_.find(key(layer, e));
    suffix = ".cold"; idx = ic == cold_idx_.end() ? e : ic->second; qt = base_dtype_; gs = base_gs_;
    return;
  }
  suffix = ""; idx = e; qt = st_->expert_quant_dtype(); gs = st_->expert_group_size();
}

// Slice expert `idx` from one tier's fused tensors. gate/up are interleaved by
// row (2i=gate, 2i+1=up), so row_stride=2 picks the even/odd rows.
ExpertHandle ExpertManager::slice_tier(int64_t layer, const char* suffix, int64_t e,
                                       DType qt, int gs) const {
  ExpertHandle h;
  const std::string n13 = w13_name(layer) + suffix, n2 = w2_name(layer) + suffix;
  // FSE: the raw weight tensor is replaced by a rANS blob; decode into a slab.
  const bool fse = st_->experts_fse() && qt != DType::Unknown && st_->has(n13 + ".fse");
  const SafeTensors::View* w13 = fse ? nullptr : st_->find(n13);
  const SafeTensors::View* w2 = fse ? nullptr : st_->find(n2);
  if (!fse && (!w13 || !w2)) return h;

  if (qt == DType::Unknown) {  // bf16 (native) path — never FSE
    const DType dt = w13->dtype;
    const int bits = dtype_bits(dt);
    const uint8_t* w13b = w13->data + (2 * inter_ * hidden_ * e * bits) / 8;
    const uint8_t* w2b = w2->data + (hidden_ * inter_ * e * bits) / 8;
    h.gate = {w13b, nullptr, nullptr, inter_, hidden_, 0, dt, 2};
    h.up = {w13b + (hidden_ * bits) / 8, nullptr, nullptr, inter_, hidden_, 0, dt, 2};
    h.down = {w2b, nullptr, nullptr, hidden_, inter_, 0, w2->dtype, 1};
    return h;
  }

  const int bits = dtype_bits(qt);
  const bool grouped = (qt == DType::I4 || qt == DType::NF4 || qt == DType::I2 || qt == DType::VQ2);
  const SafeTensors::View* w13s = st_->find(n13 + ".scale");
  const SafeTensors::View* w2s = st_->find(n2 + ".scale");
  const SafeTensors::View* w13z = st_->find(n13 + ".zero");
  const SafeTensors::View* w2z = st_->find(n2 + ".zero");
  if (!w13s || !w2s) return h;

  const int64_t ng13 = grouped ? (hidden_ + gs - 1) / gs : 1;
  const int64_t ng2 = grouped ? (inter_ + gs - 1) / gs : 1;
  const uint8_t* w13b;
  const uint8_t* w2b;
  if (fse) {  // decoded slab holds exactly this expert (offset 0)
    const Decoded* ds = decode_expert(n13, n2, e, (2 * inter_ * hidden_ * bits) / 8,
                                      (hidden_ * inter_ * bits) / 8);  // may_evict: never null
    w13b = ds->w13.data(); w2b = ds->w2.data();
  } else {
    w13b = w13->data + (2 * inter_ * hidden_ * e * bits) / 8;
    w2b = w2->data + (hidden_ * inter_ * e * bits) / 8;
  }
  const float* w13sc = reinterpret_cast<const float*>(w13s->data) + e * 2 * inter_ * ng13;
  const float* w2sc = reinterpret_cast<const float*>(w2s->data) + e * hidden_ * ng2;
  const float* w13ze = w13z ? reinterpret_cast<const float*>(w13z->data) + e * 2 * inter_ * ng13 : nullptr;
  const float* w2ze = w2z ? reinterpret_cast<const float*>(w2z->data) + e * hidden_ * ng2 : nullptr;
  const int g = grouped ? gs : 0;

  h.gate = {w13b, w13sc, w13ze, inter_, hidden_, g, qt, 2};
  h.up = {w13b + (hidden_ * bits) / 8, w13sc + ng13,
          w13ze ? w13ze + ng13 : nullptr, inter_, hidden_, g, qt, 2};
  h.down = {w2b, w2sc, w2ze, hidden_, inter_, g, qt, 1};
  if (qt == DType::I2 || qt == DType::VQ2) {  // per-expert codebook (4 or 256*4 floats)
    const int64_t ncb = qt == DType::VQ2 ? 256 * 4 : 4;
    if (const SafeTensors::View* cb = st_->find(n13 + ".codebook")) {
      const float* c = reinterpret_cast<const float*>(cb->data) + e * ncb;
      h.gate.codebook = c; h.up.codebook = c;
    }
    if (const SafeTensors::View* cb = st_->find(n2 + ".codebook"))
      h.down.codebook = reinterpret_cast<const float*>(cb->data) + e * ncb;
  }
  return h;
}

// Decompress expert `idx`'s rANS streams into a resident slab (LRU, capacity_).
const ExpertManager::Decoded* ExpertManager::decode_expert(
    const std::string& n13, const std::string& n2, int64_t idx,
    int64_t w13_bytes, int64_t w2_bytes, bool may_evict) const {
  const std::string key = n13 + "#" + std::to_string(idx);

  // 1) Fast path under a SHORT lock: already decoded? (touch LFU/LRU and return.)
  {
    std::lock_guard<std::mutex> lk(dslab_mu_);
    auto it = dslab_.find(key);
    if (it != dslab_.end()) { it->second.used = ++dclock_; ++it->second.freq; return &it->second; }
    if (!may_evict && dslab_.size() >= capacity_) return nullptr;  // background: no room
  }

  // 2) rANS-decompress OUTSIDE the lock. This is the expensive part; holding the
  // mutex across it serialized every decode onto one core (the compute thread and
  // all prefetch threads), which crushed FSE throughput on a many-core box. The
  // mmap reads + rANS decode are thread-safe, so let them run in parallel.
  Decoded d;
  auto load = [&](const std::string& base, int64_t nbytes, std::vector<uint8_t>& dst) {
    dst.resize(nbytes);
    const SafeTensors::View* blob = st_->find(base + ".fse");
    const SafeTensors::View* offs = st_->find(base + ".fse_off");
    if (!blob || !offs) { std::fill(dst.begin(), dst.end(), 0); return; }
    const int64_t* off = reinterpret_cast<const int64_t*>(offs->data);
    const int64_t a = off[idx], b = off[idx + 1];
    if (!rans::decompress(blob->data + a, (size_t)(b - a), dst.data(), (size_t)nbytes))
      std::fill(dst.begin(), dst.end(), 0);  // integrity failure -> zeros (audible as garbage)
  };
  load(n13, w13_bytes, d.w13);
  load(n2, w2_bytes, d.w2);

  // 3) Insert under a SHORT lock. Re-check in case another thread decoded it while
  // we were working (then discard ours), and evict LFRU with the recency guard so
  // a same-token decode never frees an entry the compute path still holds in g_w.
  std::lock_guard<std::mutex> lk(dslab_mu_);
  auto it = dslab_.find(key);
  if (it != dslab_.end()) { it->second.used = ++dclock_; ++it->second.freq; return &it->second; }
  if (dslab_.size() >= capacity_) {
    if (!may_evict) return nullptr;
    const uint32_t guard = (uint32_t)(cfg_.n_active_experts + cfg_.n_shared_experts) + 8;
    auto score = [](const Decoded& s) { return ((uint64_t)s.freq << 32) | s.used; };
    while (dslab_.size() >= capacity_) {
      auto victim = dslab_.end();
      for (auto j = dslab_.begin(); j != dslab_.end(); ++j) {
        if (j->second.used + guard > dclock_) continue;  // in-use working set: skip
        if (victim == dslab_.end() || score(j->second) < score(victim->second)) victim = j;
      }
      if (victim == dslab_.end()) break;  // all entries are recent — grow briefly
      dslab_.erase(victim);
    }
  }
  d.used = ++dclock_;
  d.freq = 1;
  auto res = dslab_.emplace(key, std::move(d));
  return &res.first->second;
}

ExpertHandle ExpertManager::slice(int64_t layer, int64_t e) const {
  const char* suffix; int64_t idx; DType qt; int gs;
  tier_of(layer, e, suffix, idx, qt, gs);
  return slice_tier(layer, suffix, idx, qt, gs);
}

void ExpertManager::advise(int64_t layer, int64_t e, bool willneed) const {
  const char* suffix; int64_t idx; DType qt; int gs;
  tier_of(layer, e, suffix, idx, qt, gs);
  const int bits = dtype_bits(qt == DType::Unknown ? cfg_.weight_dtype : qt);
  const int64_t w13_elems = 2 * inter_ * hidden_;
  const int64_t w2_elems = hidden_ * inter_;
  st_->advise_range(w13_name(layer) + suffix, (w13_elems * idx * bits) / 8, (w13_elems * bits) / 8, willneed);
  st_->advise_range(w2_name(layer) + suffix, (w2_elems * idx * bits) / 8, (w2_elems * bits) / 8, willneed);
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
  {
    std::lock_guard<std::mutex> lock(mu_);
    Slot& s = slots_[key(layer, expert)];
    if (s.resident) return;  // already loaded/queued -> nothing to do
    s.resident = true;       // reserve the slot (also dedups re-enqueues)
    ++stats_.prefetches;
    evict_if_needed_locked();
  }
  // Hand the actual load to the background pool (pread warm). If the pool is
  // disabled, fall back to a madvise hint so behavior degrades gracefully.
  if (!pf_threads_.empty()) {
    std::lock_guard<std::mutex> lk(pf_mu_);
    if (pf_queue_.size() < 4096) pf_queue_.push_back(key(layer, expert));
    pf_cv_.notify_one();
  } else {
    advise(layer, expert, /*willneed=*/true);
  }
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

void ExpertManager::dump_frequencies(const std::string& path) const {
  std::lock_guard<std::mutex> lock(mu_);
  std::map<int64_t, std::map<int64_t, uint32_t>> by_layer;
  for (auto& [k, s] : slots_)
    by_layer[k / cfg_.n_routed_experts][k % cfg_.n_routed_experts] = s.heat;
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return;
  std::fprintf(f, "{\n");
  bool first_l = true;
  for (auto& [L, m] : by_layer) {
    std::fprintf(f, "%s  \"%lld\": {", first_l ? "" : ",\n", (long long)L);
    first_l = false;
    bool first_e = true;
    for (auto& [e, h] : m) {
      std::fprintf(f, "%s\"%lld\":%u", first_e ? "" : ",", (long long)e, h);
      first_e = false;
    }
    std::fprintf(f, "}");
  }
  std::fprintf(f, "\n}\n");
  std::fclose(f);
}

std::vector<std::vector<uint32_t>> ExpertManager::heat_grid() const {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<std::vector<uint32_t>> g(cfg_.n_layers,
                                       std::vector<uint32_t>(cfg_.n_routed_experts, 0));
  for (auto& [k, s] : slots_) {
    int64_t L = k / cfg_.n_routed_experts, e = k % cfg_.n_routed_experts;
    if (L >= 0 && L < cfg_.n_layers && e >= 0 && e < cfg_.n_routed_experts) g[L][e] = s.heat;
  }
  return g;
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
  s.bytes_streamed = bytes_streamed_.load(std::memory_order_relaxed);
  return s;
}

}  // namespace aga
