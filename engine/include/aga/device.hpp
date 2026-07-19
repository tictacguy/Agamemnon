// device.hpp — hardware discovery used to auto-configure placement.
//
// The runtime is meant to run unchanged from a 12 GB laptop GPU to an 8xH100
// node. It does that by *measuring* the machine at startup and sizing the
// expert working set / placement plan accordingly, instead of hard-coding.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace aga {

struct GpuInfo {
  int index = 0;
  std::string name;
  size_t total_vram = 0;
  size_t free_vram = 0;
};

struct DeviceTopology {
  size_t host_ram = 0;               // physical RAM bytes
  std::vector<GpuInfo> gpus;         // empty on CPU-only builds/hosts
  bool has_cuda() const { return !gpus.empty(); }
  size_t total_vram() const {
    size_t s = 0; for (auto& g : gpus) s += g.total_vram; return s;
  }
};

// Probes the machine. On CPU-only builds `gpus` is always empty.
DeviceTopology detect_topology();

// Human-readable summary for logs / the wizard.
std::string describe(const DeviceTopology& t);

}  // namespace aga
