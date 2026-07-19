// threadpool.hpp — persistent worker pool + parallel_for over an index range.
#pragma once
#include <cstddef>
#include <functional>

namespace aga {

// Number of worker threads (env AGA_THREADS, else hardware concurrency).
int thread_count();

// Splits [0, n) into contiguous chunks and runs `fn(begin, end)` on each in
// parallel across the pool, blocking until all chunks finish. Falls back to a
// direct call for small n.
void parallel_for(size_t n, const std::function<void(size_t, size_t)>& fn);

}  // namespace aga
