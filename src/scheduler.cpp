#include "scheduler.h"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <new>
#include <stdexcept>
#include <string>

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

Scheduler::Scheduler(const Model& model, ThreadPool& pool, Limits limits) : model_(model), pool_(pool), limits_(limits) {
  if (limits.context < 2 || limits.context > model.config().max_positions) throw std::invalid_argument("the context must be between 2 and " + std::to_string(model.config().max_positions));
  if (limits.together == 0 || limits.together > 1024) throw std::invalid_argument("between 1 and 1024 requests can run together");
  thread_ = std::thread([this] { loop(); });
}

Scheduler::~Scheduler() {
  {
    const std::lock_guard lock(mutex_);
    stop_ = true;
    work_.notify_one();
  }
  thread_.join();
  for (const auto& r : running_) r->job->finish(Job::End::kCancelled);
  for (const auto& job : waiting_) job->finish(Job::End::kCancelled);
}

std::shared_ptr<Job> Scheduler::submit(Generation g) {
  if (g.prompt.empty() || g.max_tokens == 0 || g.prompt.size() > context() || g.max_tokens > context() - g.prompt.size())
    throw std::invalid_argument("the request does not fit into the context");
  auto job = std::make_shared<Job>(std::move(g));
  const std::lock_guard lock(mutex_);
  std::erase_if(waiting_, [](const auto& j) { return j->cancelled_.load(); });
  if (stop_ || waiting_.size() >= limits_.waiting + limits_.together - busy_) return nullptr;
  waiting_.push_back(job);
  work_.notify_one();
  return job;
}

void Scheduler::loop() {
  while (admit()) {
    try {
      step();
    } catch (const std::exception& e) {  // no single request is to blame, for example when memory runs out
      std::fprintf(stderr, "A step failed: %s\n", e.what());
      for (const auto& r : running_) r->end = Job::End::kFailed;
    }
    // First the place is free, and only then the client hears about it. It may ask again at once.
    const auto done = std::stable_partition(running_.begin(), running_.end(), [](const auto& r) { return !r->end; });
    const std::vector<std::unique_ptr<Running>> ended(std::make_move_iterator(done), std::make_move_iterator(running_.end()));
    running_.erase(done, running_.end());
    {
      const std::lock_guard lock(mutex_);
      busy_ = running_.size();
    }
    for (const auto& r : ended) r->job->finish(*r->end);
  }
}

bool Scheduler::admit() {
  std::erase_if(running_, [](const auto& r) { return r->job->cancelled_.load(); });
  std::unique_lock lock(mutex_);
  busy_ = running_.size();
  work_.wait(lock, [&] { return stop_ || !waiting_.empty() || !running_.empty(); });
  while (!stop_ && !waiting_.empty() && running_.size() < limits_.together) {
    const std::shared_ptr<Job> job = std::move(waiting_.front());
    waiting_.pop_front();
    const Generation& g = job->generation_;
    try {
      running_.push_back(std::unique_ptr<Running>(new Running{job, {model_.config(), g.prompt.size() + g.max_tokens}, Sampler(g.sampling), 0, 0, {}}));
    } catch (const std::bad_alloc&) { job->finish(Job::End::kFailed); }
  }
  busy_ = running_.size();
  return !stop_;
}

void Scheduler::step() {
  // Reading a prompt makes the step longer for those who are writing, so then it goes in smaller
  // pieces. New requests share them evenly, so a short prompt is not stuck behind a long one.
  constexpr size_t kAlone = 128, kBeside = 32;
  const auto readers = static_cast<size_t>(std::count_if(running_.begin(), running_.end(), [](const auto& r) { return r->reading(); }));
  const size_t piece = std::max<size_t>(1, (readers == running_.size() ? kAlone : kBeside) / std::max<size_t>(1, readers));

  std::vector<Model::Part> parts;
  std::vector<Running*> choosing;
  for (const auto& r : running_) {
    const std::span<const int32_t> prompt = r->job->generation_.prompt;
    const size_t at = r->cache.size(), n = std::min(piece, prompt.size() - std::min(at, prompt.size()));
    const bool done = at + n >= prompt.size();  // with the prompt
    parts.push_back({r->reading() ? prompt.subspan(at, n) : std::span<const int32_t>(&r->last, 1), &r->cache, done});
    if (done) choosing.push_back(r.get());
  }
  if (parts.empty()) return;
  const std::vector<float> logits = model_.forward(parts);

  const size_t vocab = model_.config().vocab;
  pool_.run(choosing.size(), [&](size_t from, size_t to) {
    for (; from < to; ++from) choosing[from]->last = choosing[from]->sampler.pick({&logits[from * vocab], vocab});
  });
  const auto& stops = model_.config().stop_ids;
  for (Running* r : choosing) {
    if (std::find(stops.begin(), stops.end(), r->last) != stops.end()) { r->end = Job::End::kStop; continue; }
    r->job->push(r->last);
    if (++r->made == r->job->generation_.max_tokens) r->end = Job::End::kLength;
  }
}

}  // namespace engine
