#include "aga/threadpool.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace aga {

int thread_count() {
  static int n = [] {
    if (const char* e = std::getenv("AGA_THREADS")) {
      int v = std::atoi(e);
      if (v > 0) return v;
    }
    unsigned hc = std::thread::hardware_concurrency();
    return hc ? static_cast<int>(hc) : 4;
  }();
  return n;
}

namespace {
// Standard task-queue thread pool. Each parallel_for pushes N independent,
// one-shot tasks; workers pop and run them. The calling thread also drains the
// queue while waiting, which makes nested parallel_for deadlock-free (a worker
// blocked inside a parallel region still makes progress on its own subtasks).
class Pool {
 public:
  static Pool& instance() {
    static Pool p(thread_count());
    return p;
  }

  void run(size_t n_chunks, const std::function<void(size_t)>& body) {
    auto remaining = std::make_shared<std::atomic<size_t>>(n_chunks);
    auto dm = std::make_shared<std::mutex>();
    auto dcv = std::make_shared<std::condition_variable>();

    {
      std::lock_guard<std::mutex> lk(qm_);
      for (size_t c = 0; c < n_chunks; ++c) {
        tasks_.push([&body, c, remaining, dm, dcv] {
          body(c);
          if (remaining->fetch_sub(1) == 1) {
            std::lock_guard<std::mutex> l(*dm);
            dcv->notify_all();
          }
        });
      }
    }
    qcv_.notify_all();

    // Calling thread helps drain the queue.
    while (true) {
      std::function<void()> task;
      {
        std::lock_guard<std::mutex> lk(qm_);
        if (tasks_.empty()) break;
        task = std::move(tasks_.front());
        tasks_.pop();
      }
      task();
    }

    std::unique_lock<std::mutex> lk(*dm);
    dcv->wait(lk, [&] { return remaining->load() == 0; });
  }

 private:
  explicit Pool(int nthreads) {
    for (int i = 1; i < nthreads; ++i) threads_.emplace_back([this] { worker_loop(); });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(qm_);
      stop_ = true;
    }
    qcv_.notify_all();
    for (auto& t : threads_) t.join();
  }

  void worker_loop() {
    while (true) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lk(qm_);
        qcv_.wait(lk, [&] { return stop_ || !tasks_.empty(); });
        if (stop_ && tasks_.empty()) return;
        task = std::move(tasks_.front());
        tasks_.pop();
      }
      task();
    }
  }

  std::vector<std::thread> threads_;
  std::mutex qm_;
  std::condition_variable qcv_;
  std::queue<std::function<void()>> tasks_;
  bool stop_ = false;
};
}  // namespace

void parallel_for(size_t n, const std::function<void(size_t, size_t)>& fn) {
  if (n == 0) return;
  const int nt = thread_count();
  if (nt <= 1 || n == 1) { fn(0, n); return; }

  const size_t target_chunks = static_cast<size_t>(nt) * 4;
  const size_t chunk = std::max<size_t>(1, (n + target_chunks - 1) / target_chunks);
  const size_t n_chunks = (n + chunk - 1) / chunk;

  Pool::instance().run(n_chunks, [&](size_t c) {
    size_t begin = c * chunk;
    size_t end = std::min(n, begin + chunk);
    fn(begin, end);
  });
}

}  // namespace aga
