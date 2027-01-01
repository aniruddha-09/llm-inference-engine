#include "thread_pool.h"

#include <algorithm>
#include <stdexcept>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace engine {
namespace {

constexpr int kSpins = 4000;

void breathe() {
#if defined(__x86_64__)
  _mm_pause();
#endif
}

}  // namespace

ThreadPool::ThreadPool(size_t threads) {
  if (threads == 0 || threads > 1024) throw std::invalid_argument("the number of threads must be between 1 and 1024");
  for (size_t i = 1; i < threads; ++i) workers_.emplace_back([this] { worker(); });
}

ThreadPool::~ThreadPool() {
  stop_ = true;
  job_.fetch_add(1, std::memory_order_release);
  job_.notify_all();
  for (std::thread& t : workers_) t.join();
}

void ThreadPool::start(size_t count, Call call, void* context) {
  if (count == 0) return;
  if (workers_.empty() || count == 1) return call(context, 0, count);
  const std::lock_guard lock(one_job_);
  call_ = call;
  context_ = context;
  count_ = count;
  piece_ = std::max<size_t>(1, count / (threads() * 4));  // small pieces, because some cores are slower than others
  next_.store(0, std::memory_order_relaxed);
  busy_.store(workers_.size(), std::memory_order_relaxed);
  job_.fetch_add(1, std::memory_order_release);
  job_.notify_all();
  work();
  for (int i = 0; busy_.load(std::memory_order_acquire) != 0; ++i) i < kSpins ? breathe() : std::this_thread::yield();
}

void ThreadPool::work() {
  for (size_t from; (from = next_.fetch_add(piece_, std::memory_order_relaxed)) < count_;) call_(context_, from, std::min(from + piece_, count_));
}

void ThreadPool::worker() {
  for (uint32_t seen = 0;;) {
    for (int i = 0; i < kSpins && job_.load(std::memory_order_relaxed) == seen; ++i) breathe();
    job_.wait(seen, std::memory_order_acquire);
    // No job starts before this one is finished by everybody, so none can be missed.
    ++seen;
    if (stop_) return;
    work();
    busy_.fetch_sub(1, std::memory_order_release);
  }
}

}  // namespace engine
