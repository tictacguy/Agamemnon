#include "aga/mmap_file.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#if defined(AGA_HAVE_URING)
#include <liburing.h>
#endif

namespace aga {

#if defined(AGA_HAVE_URING)
namespace {
// One io_uring per thread, lazily created and kept alive for reuse. The
// background prefetch pool has a fixed set of threads, so this is a small,
// bounded number of rings.
constexpr unsigned kUringDepth = 16;         // reads kept in flight per thread
constexpr size_t   kUringChunk = 512u << 10; // 512 KiB per read

struct Ring {
  io_uring ring{};
  bool ok = false;
  Ring() { ok = (io_uring_queue_init(kUringDepth, &ring, 0) == 0); }
  ~Ring() { if (ok) io_uring_queue_exit(&ring); }
};
thread_local Ring t_ring;

// Warm [offset, offset+len) into the page cache by keeping up to kUringDepth
// reads in flight at once (into throwaway per-thread buffers) so the device sees
// a deep queue. Returns false if the ring can't be used (caller falls back).
bool warm_uring(int fd, size_t offset, size_t len) {
  if (!t_ring.ok) return false;
  io_uring* ring = &t_ring.ring;
  static thread_local std::vector<std::vector<char>> bufs;
  if (bufs.size() < kUringDepth) {
    bufs.resize(kUringDepth);
    for (auto& b : bufs) if (b.size() < kUringChunk) b.resize(kUringChunk);
  }
  size_t next_off = 0;     // next byte offset (relative to `offset`) to submit
  unsigned inflight = 0;
  // Tag each read with the index of the buffer it writes; reuse a buffer only
  // once its read has completed (completions arrive out of order), so no two
  // in-flight reads ever target the same buffer.
  auto submit_one = [&](unsigned use_buf) -> bool {
    io_uring_sqe* sqe = io_uring_get_sqe(ring);
    if (!sqe) return false;
    size_t want = std::min(kUringChunk, len - next_off);
    io_uring_prep_read(sqe, fd, bufs[use_buf].data(), (unsigned)want, (off_t)(offset + next_off));
    io_uring_sqe_set_data64(sqe, use_buf);
    next_off += want; inflight++;
    return true;
  };
  for (unsigned b = 0; b < kUringDepth && next_off < len; ++b) submit_one(b);
  if (inflight == 0) return false;             // couldn't queue anything
  io_uring_submit(ring);
  while (inflight > 0) {
    io_uring_cqe* cqe = nullptr;
    if (io_uring_wait_cqe(ring, &cqe) < 0) return false;  // ring broke; give up
    unsigned freed = (unsigned)io_uring_cqe_get_data64(cqe);
    io_uring_cqe_seen(ring, cqe);
    inflight--;
    if (next_off < len && submit_one(freed)) io_uring_submit(ring);  // refill the queue
  }
  return true;
}
}  // namespace
#endif  // AGA_HAVE_URING

// macOS spells some madvise flags differently / lacks a few Linux ones.
#ifndef MADV_DONTNEED
#define MADV_DONTNEED 0
#endif

static size_t page_align_down(size_t x) {
  static const size_t pg = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  return x & ~(pg - 1);
}

MmapFile::~MmapFile() { close(); }

MmapFile& MmapFile::operator=(MmapFile&& o) noexcept {
  if (this != &o) {
    close();
    data_ = o.data_; size_ = o.size_; fd_ = o.fd_;
    path_ = std::move(o.path_); error_ = std::move(o.error_);
    o.data_ = nullptr; o.size_ = 0; o.fd_ = -1;
  }
  return *this;
}

bool MmapFile::open(const std::string& path) {
  close();
  path_ = path;
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) { error_ = "open failed: " + std::string(std::strerror(errno)); return false; }

  struct stat st{};
  if (fstat(fd_, &st) != 0) {
    error_ = "fstat failed: " + std::string(std::strerror(errno));
    ::close(fd_); fd_ = -1; return false;
  }
  size_ = static_cast<size_t>(st.st_size);
  if (size_ == 0) { error_ = "empty file"; ::close(fd_); fd_ = -1; return false; }

  data_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (data_ == MAP_FAILED) {
    data_ = nullptr;
    error_ = "mmap failed: " + std::string(std::strerror(errno));
    ::close(fd_); fd_ = -1; return false;
  }
  return true;
}

void MmapFile::close() {
  if (data_) { munmap(data_, size_); data_ = nullptr; }
  if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
  size_ = 0;
}

void MmapFile::advise_willneed(size_t offset, size_t len) const {
  if (!data_ || offset >= size_) return;
  size_t start = page_align_down(offset);
  len = std::min(len + (offset - start), size_ - start);
  madvise(static_cast<char*>(data_) + start, len, MADV_WILLNEED);
}

void MmapFile::advise_dontneed(size_t offset, size_t len) const {
  if (!data_ || offset >= size_ || MADV_DONTNEED == 0) return;
  size_t start = page_align_down(offset);
  len = std::min(len + (offset - start), size_ - start);
  madvise(static_cast<char*>(data_) + start, len, MADV_DONTNEED);
}

void MmapFile::warm(size_t offset, size_t len) const {
  if (fd_ < 0 || offset >= size_) return;
  if (offset + len > size_) len = size_ - offset;
#if defined(AGA_HAVE_URING)
  // Deep-queue async path (Linux). OPT-IN (AGA_URING=1): a deep io_uring queue
  // (up to 128 concurrent reads across the prefetch pool) can pipeline a fast
  // NVMe drive, but can also THRASH a RAID/HDD array vs sequential pread — so the
  // proven pread path is the default; enable io_uring only where it's a measured win.
  static const bool uring_on = std::getenv("AGA_URING") != nullptr;
  if (uring_on && warm_uring(fd_, offset, len)) return;
#endif
  static thread_local std::vector<char> buf;
  constexpr size_t kChunk = 1u << 20;  // 1 MiB sequential reads
  if (buf.size() < kChunk) buf.resize(kChunk);
  size_t pos = 0;
  while (pos < len) {
    size_t want = std::min(kChunk, len - pos);
    ssize_t n = pread(fd_, buf.data(), want, static_cast<off_t>(offset + pos));
    if (n <= 0) break;  // EOF/error: best-effort, give up quietly
    pos += static_cast<size_t>(n);
  }
}

void MmapFile::advise_random() const {
  if (data_) madvise(data_, size_, MADV_RANDOM);
}
void MmapFile::advise_sequential() const {
  if (data_) madvise(data_, size_, MADV_SEQUENTIAL);
}

bool MmapFile::pin(size_t offset, size_t len) const {
  if (!data_ || offset >= size_) return false;
  size_t start = page_align_down(offset);
  len = std::min(len + (offset - start), size_ - start);
  return mlock(static_cast<char*>(data_) + start, len) == 0;
}

bool MmapFile::unpin(size_t offset, size_t len) const {
  if (!data_ || offset >= size_) return false;
  size_t start = page_align_down(offset);
  len = std::min(len + (offset - start), size_ - start);
  return munlock(static_cast<char*>(data_) + start, len) == 0;
}

}  // namespace aga
