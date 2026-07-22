#include "aga/mmap_file.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <utility>
#include <vector>

namespace aga {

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
