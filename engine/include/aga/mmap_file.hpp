// mmap_file.hpp — read-only memory-mapped file.
//
// This is the backbone of agamemnon's RAM<->SSD tiering: expert weights live on
// disk and are mapped into the address space. The OS page cache transparently
// keeps hot pages resident in RAM and evicts cold ones back to SSD, which gives
// us a working two-level (RAM/SSD) hierarchy for free. We add advisory hints
// (willneed/dontneed) and optional mlock pinning on top.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace aga {

class MmapFile {
 public:
  MmapFile() = default;
  ~MmapFile();
  MmapFile(const MmapFile&) = delete;
  MmapFile& operator=(const MmapFile&) = delete;
  MmapFile(MmapFile&& o) noexcept { *this = std::move(o); }
  MmapFile& operator=(MmapFile&& o) noexcept;

  // Maps `path` read-only. Returns false and sets error() on failure.
  bool open(const std::string& path);
  void close();

  bool          ok() const { return data_ != nullptr; }
  const uint8_t* data() const { return static_cast<const uint8_t*>(data_); }
  size_t        size() const { return size_; }
  const std::string& path() const { return path_; }
  const std::string& error() const { return error_; }

  // Advise the kernel about an access pattern over [offset, offset+len).
  // `willneed` triggers readahead into the page cache (prefetch); `dontneed`
  // hints that the range can be evicted (demote). Best-effort, never fatal.
  void advise_willneed(size_t offset, size_t len) const;
  void advise_dontneed(size_t offset, size_t len) const;
  void advise_random() const;
  void advise_sequential() const;

  // Actively pull [offset, offset+len) into the OS page cache with large
  // sequential `pread`s (into a throwaway buffer). Unlike madvise(WILLNEED),
  // this is synchronous and saturates the device queue when run from several
  // threads at once — the basis of the background expert prefetcher. A later
  // mmap access by the compute threads then hits RAM instead of faulting.
  void warm(size_t offset, size_t len) const;

  // Pin/unpin a range in physical RAM (mlock/munlock). Used to keep the hottest
  // experts resident regardless of page-cache pressure. Returns false if the
  // OS refused (e.g. RLIMIT_MEMLOCK); callers should treat that as non-fatal.
  bool pin(size_t offset, size_t len) const;
  bool unpin(size_t offset, size_t len) const;

 private:
  void*       data_ = nullptr;
  size_t      size_ = 0;
  int         fd_ = -1;
  std::string path_;
  std::string error_;
};

}  // namespace aga
