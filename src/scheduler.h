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

// Owns the thread that uses the model, and works on many requests together. It goes in steps.
// In each one, every request that is writing gets one token, and requests that are new read
// a piece of their prompt beside them. Nobody waits for a whole answer of somebody else.
class Scheduler {
 public:
  struct Limits {
    size_t context = 2048;  // most tokens of one request, with its answer
    size_t together = 8;    // requests that are worked on at once
    size_t waiting = 16;    // requests in line behind them
  };
  Scheduler(const Model& model, ThreadPool& pool, Limits limits);
  ~Scheduler();

  // Null if too many are waiting. The prompt and max_tokens together must fit into context().
  std::shared_ptr<Job> submit(Generation generation);
  size_t context() const { return limits_.context; }

 private:
  struct Running {
    std::shared_ptr<Job> job;
    Cache cache;
    Sampler sampler;
    size_t made = 0;
    int32_t last = 0;  // the newest token, which the model has not read yet
    std::optional<Job::End> end;
    bool reading() const { return cache.size() < job->generation_.prompt.size(); }
  };
  void loop();
  bool admit();  // false when it is time to stop
  void step();

  const Model& model_;
  ThreadPool& pool_;
  const Limits limits_;
  std::vector<std::unique_ptr<Running>> running_;  // only for the thread
  std::mutex mutex_;  // for everything below
  std::condition_variable work_;
  bool stop_ = false;
  size_t busy_ = 0;  // how many are running
  std::deque<std::shared_ptr<Job>> waiting_;
  std::thread thread_;
};

}  // namespace engine
