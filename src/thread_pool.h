#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace engine {

// Threads that stay alive between jobs. One token needs hundreds of short jobs, so a
// waiting thread first spins for a moment and only then goes to sleep.
class ThreadPool {
 public:
  explicit ThreadPool(size_t threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  size_t threads() const { return workers_.size() + 1; }

  // Calls f(from, to) for pieces that together cover 0 to count, and returns when all are
  // done. The caller works too. f must not throw and must not call run() itself.
  template <class F>
  void run(size_t count, F&& f) {
    using Plain = std::remove_reference_t<F>;
    start(count, [](void* context, size_t from, size_t to) { (*static_cast<Plain*>(context))(from, to); }, const_cast<std::remove_const_t<Plain>*>(&f));
  }

 private:
  using Call = void (*)(void*, size_t, size_t);
  void start(size_t count, Call call, void* context);
  void work();
  void worker();

  std::mutex one_job_;
  Call call_ = nullptr;
  void* context_ = nullptr;
  size_t count_ = 0, piece_ = 1;
  bool stop_ = false;
  alignas(64) std::atomic<uint32_t> job_{0};
  alignas(64) std::atomic<size_t> next_{0};
  alignas(64) std::atomic<size_t> busy_{0};
  std::vector<std::thread> workers_;
};

}  // namespace engine
