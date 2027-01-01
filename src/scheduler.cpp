#include "scheduler.h"

#include <algorithm>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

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

std::vector<int32_t> guess_next(std::span<const int32_t> text, size_t most) {
  constexpr size_t kLeast = 2, kEnough = 8;
  size_t best = kLeast - 1, from = 0;
  for (size_t end = text.size() - std::min<size_t>(text.size(), 1); end > 0; --end) {  // the same tokens, ending before here
    size_t n = 0;
    while (n < kEnough && n < end && text[end - 1 - n] == text[text.size() - 1 - n]) ++n;
    if (n > best) { best = n; from = end; }  // the newest of the longest
    if (best == kEnough) break;
  }
  if (from == 0) return {};
  const auto part = text.subspan(from, std::min(most, text.size() - from));
  return {part.begin(), part.end()};
}

Scheduler::Scheduler(const Model& model, ThreadPool& pool, Limits limits) : model_(model), pool_(pool), limits_(limits), blocks_(model, limits.blocks, limits.share) {
  if (limits.context < 2 || limits.context > model.config().max_positions) throw std::invalid_argument("the context must be between 2 and " + std::to_string(model.config().max_positions));
  if (limits.together == 0 || limits.together > 1024) throw std::invalid_argument("between 1 and 1024 requests can run together");
  // Then the oldest request can always finish, whatever the others do.
  if (BlockPool::blocks_for(limits.context) > limits.blocks) throw std::invalid_argument("the cache is too small for the context: " + std::to_string(limits.context) + " tokens need " + std::to_string(BlockPool::blocks_for(limits.context)) + " blocks, and there are " + std::to_string(limits.blocks));
  counts_.blocks = stats_.blocks = limits.blocks;
  thread_ = std::thread([this] { loop(); });
}

Scheduler::~Scheduler() {
  {
    const std::lock_guard lock(mutex_);
    stop_ = true;
    work_.notify_one();
  }
  thread_.join();
  for (const Runners* list : {&running_, &next_})
    for (const auto& r : *list) r->job->finish(Job::End::kCancelled);
  for (const auto& job : waiting_) job->finish(Job::End::kCancelled);
}

std::shared_ptr<Job> Scheduler::submit(Generation g) {
  if (g.prompt.empty() || g.max_tokens == 0 || g.prompt.size() > context() || g.max_tokens > context() - g.prompt.size())
    throw std::invalid_argument("the request does not fit into the context");
  auto job = std::make_shared<Job>(std::move(g));
  const std::lock_guard lock(mutex_);
  std::erase_if(waiting_, [](const auto& j) { return j->cancelled_.load(); });
  if (stop_ || waiting_.size() + stats_.running >= limits_.waiting + limits_.together) return nullptr;
  waiting_.push_back(job);
  work_.notify_one();
  return job;
}

Scheduler::Stats Scheduler::stats() const {
  const std::lock_guard lock(mutex_);
  Stats s = stats_;
  s.waiting = waiting_.size();
  return s;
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
    std::vector<std::pair<std::shared_ptr<Job>, Job::End>> ended;
    for (const auto& r : running_)
      if (r->end) ended.emplace_back(r->job, *r->end);
    std::erase_if(running_, [](const auto& r) { return r->end.has_value(); });
    {
      const std::lock_guard lock(mutex_);
      show();
    }
    for (const auto& [job, end] : ended) job->finish(end);
  }
}

void Scheduler::show() {
  counts_.running = running_.size() + next_.size();
  counts_.blocks_kept = blocks_.kept();
  counts_.blocks_in_use = blocks_.size() - blocks_.available();
  stats_ = counts_;
}

bool Scheduler::admit() {
  for (Runners* list : {&running_, &next_}) std::erase_if(*list, [](const auto& r) { return r->job->cancelled_.load(); });
  std::unique_lock lock(mutex_);
  show();
  work_.wait(lock, [&] { return stop_ || !waiting_.empty() || !running_.empty() || !next_.empty(); });
  while (!stop_ && running_.size() < limits_.together) {
    if (next_.empty()) {
      if (waiting_.empty()) break;
      next_.push_back(std::make_unique<Running>(std::move(waiting_.front()), arrived_++, blocks_));
      waiting_.pop_front();
    }
    if (!start(next_.front())) break;  // the others stay behind it, or a large request would never get its turn
    next_.pop_front();
  }
  show();
  return !stop_;
}

// Gives a request memory for all it has to read, if there is enough.
bool Scheduler::start(std::unique_ptr<Running>& r) {
  const size_t saved = r->cache.borrow(r->text);
  // Those who are writing get some room to go on. Otherwise somebody would have to step back at once.
  const size_t need = BlockPool::blocks_for(r->unread()) + (running_.empty() ? 0 : running_.size() + 1);
  if (need > blocks_.available() || !r->cache.reserve(r->unread())) {
    r->cache.truncate(0);
    return false;
  }
  if (r->made == 0) r->saved = saved;
  const auto place = std::find_if(running_.begin(), running_.end(), [&](const auto& o) { return o->number > r->number; });
  running_.insert(place, std::move(r));
  return true;
}

void Scheduler::step_back() {
  ++counts_.stepped_back;
  running_.back()->cache.truncate(0);
  next_.push_front(std::move(running_.back()));
  running_.pop_back();
}

// Whether somebody who came earlier is reading the same block right now. Then it is better to wait for it.
bool Scheduler::same_ahead(const Running& r) const {
  constexpr size_t kTokens = BlockPool::kTokens;
  const size_t at = r.cache.size();
  if (!limits_.share || at % kTokens || at + kTokens >= r.text.size()) return false;
  const auto block = r.text.begin() + static_cast<std::ptrdiff_t>(at);
  return std::any_of(running_.begin(), running_.end(), [&](const auto& o) {
    return o->number < r.number && o->unread() > 1 && o->cache.size() / kTokens == at / kTokens && o->cache.before() == r.cache.before() && o->text.size() >= at + kTokens &&
           std::equal(block, block + kTokens, o->text.begin() + static_cast<std::ptrdiff_t>(at));
  });
}

void Scheduler::guess(Running& r) {
  r.guessed = 0;
  if (r.pause > 0) { --r.pause; return; }
  const size_t left = r.job->generation_.max_tokens - r.made - 1, most = std::min({limits_.guesses, r.bold, left});
  // Guesses are a luxury. Nobody steps back for them.
  if (most == 0 || blocks_.available() < running_.size() + BlockPool::blocks_for(most)) return;
  const std::vector<int32_t> next = guess_next(r.text, most);
  if (next.empty() || !r.cache.reserve(1 + next.size())) return;
  r.text.insert(r.text.end(), next.begin(), next.end());
  r.guessed = next.size();
}

void Scheduler::step() {
  for (size_t i = 0; i < running_.size(); ++i) {
    Running& r = *running_[i];
    if (r.unread() > 1) {
      const size_t saved = r.cache.borrow(r.text);  // somebody may have read on in the meantime
      if (r.made == 0) r.saved += saved;
    }
    while (i < running_.size() && !r.cache.reserve(1)) step_back();  // in the end it is this one's own turn
  }

  // Reading a prompt makes the step longer for those who are writing, so then it goes in smaller
  // pieces. New requests share them evenly, so a short prompt is not stuck behind a long one.
  const Model::Pace pace = model_.pace();
  std::vector<Running*> reading, writing;
  for (const auto& r : running_) {
    if (r->unread() == 1) { writing.push_back(r.get()); guess(*r); }
    else if (!same_ahead(*r)) reading.push_back(r.get());
  }
  const size_t piece = std::max<size_t>(1, (writing.empty() ? pace.alone : pace.beside) / std::max<size_t>(1, reading.size()));
  std::vector<Model::Part> parts;
  std::vector<Running*> choosing;
  for (const auto& list : {writing, reading})
    for (Running* r : list) {
      const size_t n = r->guessed ? 1 + r->guessed : std::min(piece, r->unread());
      const bool done = n == r->unread();
      parts.push_back({std::span(r->text).subspan(r->cache.size(), n), &r->cache, done ? 1 + r->guessed : 0});
      if (done) choosing.push_back(r);
    }
  if (parts.empty()) return;
  const std::vector<float> logits = model_.forward(parts);

  const size_t vocab = model_.config().vocab;
  const auto& stops = model_.config().stop_ids;
  const auto is_stop = [&](int32_t t) { return std::find(stops.begin(), stops.end(), t) != stops.end(); };
  std::vector<std::vector<int32_t>> chosen(choosing.size());
  std::vector<size_t> rows;
  for (size_t at = 0; const Running* r : choosing) { rows.push_back(at); at += 1 + r->guessed; }
  pool_.run(choosing.size(), [&](size_t from, size_t to) {
    for (; from < to; ++from) {
      Running& r = *choosing[from];
      const size_t first = r.text.size() - r.guessed;
      // The next scores only count if the guess before them is what was chosen.
      for (size_t i = 0;; ++i) {
        const int32_t token = r.sampler.pick({&logits[(rows[from] + i) * vocab], vocab});
        chosen[from].push_back(token);
        if (i == r.guessed || is_stop(token) || token != r.text[first + i]) break;
      }
    }
  });
  for (size_t i = 0; i < choosing.size(); ++i) {
    Running& r = *choosing[i];
    if (r.made == 0) {
      r.job->saved_ = r.saved;
      counts_.prompt_tokens += r.text.size();
      counts_.prompt_tokens_saved += r.saved;
    }
    const size_t right = chosen[i].size() - 1;
    if (r.guessed) {
      counts_.guesses += r.guessed;
      counts_.guesses_right += right;
      if (right == r.guessed) r.bold = std::min(2 * r.bold, std::max<size_t>(1, limits_.guesses));
      else if (right == 0 && (r.bold /= 2) == 0) { r.bold = 1; r.pause = 8; }
      r.text.resize(r.text.size() - r.guessed);
      r.cache.truncate(r.text.size() + right);
      r.guessed = 0;
    }
    for (const int32_t token : chosen[i]) {
      if (is_stop(token)) { r.end = Job::End::kStop; break; }
      r.text.push_back(token);
      r.job->push(token);
      ++counts_.tokens;
      if (++r.made == r.job->generation_.max_tokens) { r.end = Job::End::kLength; break; }
    }
  }
}

}  // namespace engine
