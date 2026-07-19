#include <cstdint>
#include "aga/device.hpp"

#include <cstdio>
#include <sstream>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#else
#include <unistd.h>
#endif

#if defined(AGA_HAVE_CUDA)
#include <cuda_runtime.h>
#endif

namespace aga {

static size_t host_ram() {
#if defined(__APPLE__)
  int mib[2] = {CTL_HW, HW_MEMSIZE};
  uint64_t mem = 0; size_t len = sizeof(mem);
  return sysctl(mib, 2, &mem, &len, nullptr, 0) == 0 ? mem : 0;
#else
  long p = sysconf(_SC_PHYS_PAGES), s = sysconf(_SC_PAGE_SIZE);
  return (p > 0 && s > 0) ? static_cast<size_t>(p) * s : 0;
#endif
}

DeviceTopology detect_topology() {
  DeviceTopology t;
  t.host_ram = host_ram();
#if defined(AGA_HAVE_CUDA)
  int n = 0;
  if (cudaGetDeviceCount(&n) == cudaSuccess) {
    for (int i = 0; i < n; ++i) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
      GpuInfo g;
      g.index = i;
      g.name = prop.name;
      size_t freeb = 0, totalb = 0;
      cudaSetDevice(i);
      cudaMemGetInfo(&freeb, &totalb);
      g.total_vram = totalb;
      g.free_vram = freeb;
      t.gpus.push_back(std::move(g));
    }
  }
#endif
  return t;
}

std::string describe(const DeviceTopology& t) {
  std::ostringstream os;
  os << "host RAM " << (t.host_ram >> 30) << " GB";
  if (t.gpus.empty()) {
    os << ", no CUDA GPUs (CPU backend)";
  } else {
    os << ", " << t.gpus.size() << " GPU(s):";
    for (auto& g : t.gpus)
      os << " [" << g.index << ":" << g.name << " " << (g.total_vram >> 30) << "GB]";
  }
  return os.str();
}

}  // namespace aga
