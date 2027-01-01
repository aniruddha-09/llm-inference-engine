#include "scheduler.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace engine {

Job::Next Job::next(std::chrono::milliseconds patience) {
  std::unique_lock lock(mutex_);
  changed_.wait_for(lock, patience, [&] { return !tokens_.empty() || end_; });
  if (tokens_.empty()) return {std::nullopt, end_};
  const int32_t token = tokens_.front();
  tokens_.pop_front();
  return {token, std::nullopt};
}

void Job::push(int32_t token) {
  const std::lock_guard lock(mutex_);
  tokens_.push_back(token);
  changed_.notify_one();
}

void Job::finish(End end) {
  const std::lock_guard lock(mutex_);
  end_ = end;
  changed_.notify_one();
}

Scheduler::Scheduler(const Model& model, size_t context, size_t max_waiting)
    : model_(model), cache_(model.config(), context), max_waiting_(max_waiting), thread_([this] { loop(); }) {}

Scheduler::~Scheduler() {
  {
    const std::lock_guard lock(mutex_);
    stop_ = true;
    work_.notify_one();
  }
  thread_.join();
  for (const auto& job : waiting_) job->finish(Job::End::kCancelled);
}

std::shared_ptr<Job> Scheduler::submit(Generation g) {
  if (g.prompt.empty() || g.max_tokens == 0 || g.prompt.size() > context() || g.max_tokens > context() - g.prompt.size())
    throw std::invalid_argument("the request does not fit into the context");
  auto job = std::make_shared<Job>(std::move(g));
  const std::lock_guard lock(mutex_);
  std::erase_if(waiting_, [](const auto& j) { return j->cancelled_.load(); });
  if (stop_ || waiting_.size() >= max_waiting_ + (running_ ? 0 : 1)) return nullptr;
  waiting_.push_back(job);
  work_.notify_one();
  return job;
}

void Scheduler::loop() {
  for (;;) {
    std::shared_ptr<Job> job;
    {
      std::unique_lock lock(mutex_);
      work_.wait(lock, [&] { return stop_ || !waiting_.empty(); });
      if (stop_) return;
      job = std::move(waiting_.front());
      waiting_.pop_front();
      running_ = true;
    }
    Job::End end = Job::End::kFailed;
    try {
      end = run(*job);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "A request failed: %s\n", e.what());
    }
    {
      const std::lock_guard lock(mutex_);
      running_ = false;
    }
    job->finish(end);
  }
}

Job::End Scheduler::run(Job& job) {
  constexpr size_t kPiece = 128;  // a long prompt is read in pieces, so that it can be cancelled in between
  const Generation& g = job.generation_;
  const auto& stops = model_.config().stop_ids;
  const auto cancelled = [&] { return job.cancelled_ || stop_; };
  cache_.truncate(0);
  std::vector<float> logits;
  for (size_t at = 0; at < g.prompt.size(); at += kPiece) {
    if (cancelled()) return Job::End::kCancelled;
    logits = model_.next_logits(std::span(g.prompt).subspan(at, std::min(kPiece, g.prompt.size() - at)), cache_);
  }
  Sampler sampler(g.sampling);
  for (size_t made = 1;; ++made) {
    const int32_t token = sampler.pick(logits);
    if (std::find(stops.begin(), stops.end(), token) != stops.end()) return Job::End::kStop;
    job.push(token);
    if (made == g.max_tokens) return Job::End::kLength;
    if (cancelled()) return Job::End::kCancelled;
    logits = model_.next_logits({&token, 1}, cache_);
  }
}

}  // namespace engine
