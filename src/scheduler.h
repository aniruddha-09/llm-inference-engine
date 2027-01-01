#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#include "model.h"
#include "sampler.h"
#include "thread_pool.h"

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
  // How much of the prompt was known already. Right once the first token is there.
  size_t saved() const { return saved_; }

 private:
  friend class Scheduler;
  void push(int32_t token);
  void finish(End end);

  const Generation generation_;
  std::atomic<bool> cancelled_ = false;
  std::atomic<size_t> saved_ = 0;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::deque<int32_t> tokens_;
  std::optional<End> end_;
};

// Looks for the last few tokens further up in the text, and returns up to `most` of those that came
// next. Texts repeat themselves more than one might think: names, code, and everything that is quoted.
std::vector<int32_t> guess_next(std::span<const int32_t> text, size_t most);

// Owns the thread that uses the model, and works on many requests together. It goes in steps.
// In each one, every request that is writing gets one token, and requests that are new read
// a piece of their prompt beside them. Nobody waits for a whole answer of somebody else.
//
// Memory is handed out as it is needed. When there is none left, the newest request steps
// back. Later it reads its text again and goes on, and its answer is the same as without that.
//
// It also guesses ahead. The model checks several guesses in one step, for little more than the
// price of one token. Only what it would have written anyway is kept, so the answer stays the same.
class Scheduler {
 public:
  struct Limits {
    size_t context = 2048;  // most tokens of one request, with its answer
    size_t together = 8;    // requests that are worked on at once
    size_t waiting = 16;    // requests in line behind them
    size_t blocks = 256;    // of cache memory, for everybody
    bool share = true;      // the memory of texts that begin the same
    size_t guesses = 8;     // most tokens that are guessed ahead, 0 for none
  };
  struct Stats {
    size_t running = 0, waiting = 0, blocks = 0, blocks_in_use = 0, blocks_kept = 0;
    uint64_t prompt_tokens = 0, prompt_tokens_saved = 0, tokens = 0, stepped_back = 0, guesses = 0, guesses_right = 0;
  };
  Scheduler(const Model& model, ThreadPool& pool, Limits limits);
  ~Scheduler();

  // Null if too many are waiting. The prompt and max_tokens together must fit into context().
  std::shared_ptr<Job> submit(Generation generation);
  size_t context() const { return limits_.context; }
  Stats stats() const;

 private:
  struct Running {
    Running(std::shared_ptr<Job> j, uint64_t n, BlockPool& blocks) : job(std::move(j)), number(n), text(job->generation_.prompt), cache(blocks), sampler(job->generation_.sampling) {}
    std::shared_ptr<Job> job;
    uint64_t number;            // in the order of arrival
    std::vector<int32_t> text;  // the prompt, and then the answer
    Cache cache;
    Sampler sampler;
    size_t made = 0, saved = 0;
    std::optional<Job::End> end;
    size_t bold = 4;  // how many tokens to guess. Grows when they are right
    size_t pause = 0;  // no guesses for this many tokens, because they were wrong
    size_t guessed = 0;  // tokens at the end of the text that are only guesses, during a step
    size_t unread() const { return text.size() - cache.size(); }
  };
  using Runners = std::deque<std::unique_ptr<Running>>;
  void loop();
  bool admit();  // false when it is time to stop
  bool start(std::unique_ptr<Running>& r);
  void step_back();
  void show();  // brings stats() up to date
  void step();
  void guess(Running& r);
  bool same_ahead(const Running& r) const;

  const Model& model_;
  ThreadPool& pool_;
  const Limits limits_;
  // These are only for the thread.
  BlockPool blocks_;
  Runners running_, next_;  // in the order of arrival. Those in next_ wait for memory
  uint64_t arrived_ = 0;
  Stats counts_;

  mutable std::mutex mutex_;  // for everything below
  std::condition_variable work_;
  bool stop_ = false;
  Stats stats_;
  std::deque<std::shared_ptr<Job>> waiting_;
  std::thread thread_;
};

}  // namespace engine
