#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "model.h"
#include "sampler.h"

namespace engine {

struct Generation {
  std::vector<int32_t> prompt;
  size_t max_tokens = 0;
  Sampling sampling;
};

// One request on its way through the scheduler. Tokens wait here until somebody takes
// them, so a slow reader never holds up the model.
class Job {
 public:
  enum class End { kStop, kLength, kCancelled, kFailed };
  struct Next { std::optional<int32_t> token; std::optional<End> end; };  // neither, if nothing came in time

  explicit Job(Generation g) : generation_(std::move(g)) {}
  Next next(std::chrono::milliseconds patience);
  void cancel() { cancelled_ = true; }

 private:
  friend class Scheduler;
  void push(int32_t token);
  void finish(End end);

  const Generation generation_;
  std::atomic<bool> cancelled_ = false;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<int32_t> tokens_;
  std::optional<End> end_;
};

// Owns the thread that uses the model. For now it works on one request at a time.
class Scheduler {
 public:
  // At most max_waiting requests may queue behind the one that is running.
  Scheduler(const Model& model, size_t context, size_t max_waiting);
  ~Scheduler();

  // Null if too many are waiting. The prompt and max_tokens together must fit into context().
  std::shared_ptr<Job> submit(Generation generation);
  size_t context() const { return cache_.capacity(); }

 private:
  void loop();
  Job::End run(Job& job);

  const Model& model_;
  Cache cache_;
  const size_t max_waiting_;
  std::atomic<bool> stop_ = false;
  bool running_ = false;
  std::mutex mutex_;
  std::condition_variable work_;
  std::deque<std::shared_ptr<Job>> waiting_;
  std::thread thread_;
};

}  // namespace engine
