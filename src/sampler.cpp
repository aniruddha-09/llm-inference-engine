#include "sampler.h"

#include <algorithm>
#include <cmath>

namespace engine {

int32_t Sampler::pick(std::span<const float> logits) {
  const auto best = std::max_element(logits.begin(), logits.end());
  if (sampling_.temperature <= 0) return static_cast<int32_t>(best - logits.begin());

  choices_.clear();
  for (size_t i = 0; i < logits.size(); ++i) choices_.push_back({logits[i], static_cast<int32_t>(i)});
  // Of two equal scores the lower id comes first, so the order is always the same.
  const auto better = [](const Choice& a, const Choice& b) { return a.score != b.score ? a.score > b.score : a.id < b.id; };
  if (const size_t k = static_cast<size_t>(std::max(sampling_.top_k, 0)); k > 0 && k < choices_.size()) {
    std::nth_element(choices_.begin(), choices_.begin() + static_cast<std::ptrdiff_t>(k), choices_.end(), better);
    choices_.resize(k);
  }
  const float top = *best;
  double total = 0;
  for (Choice& c : choices_) total += c.score = std::exp((c.score - top) / sampling_.temperature);

  const double share = static_cast<double>(random_() >> 11) * 0x1p-53;  // from 0 up to, but never, 1
  if (sampling_.top_p < 1) {
    // Take the likeliest ones off a heap until they reach the share. Mostly that is only a few.
    const auto worse = [&](const Choice& a, const Choice& b) { return better(b, a); };
    std::make_heap(choices_.begin(), choices_.end(), worse);
    double kept = 0;
    auto end = choices_.end();
    do {
      std::pop_heap(choices_.begin(), end, worse);
      kept += (--end)->score;
    } while (end != choices_.begin() && kept < sampling_.top_p * total);
    choices_.erase(choices_.begin(), end);
    total = kept;
  }
  std::sort(choices_.begin(), choices_.end(), better);
  double left = share * total;
  for (const Choice& c : choices_)
    if ((left -= c.score) < 0) return c.id;
  return choices_.front().id;  // only if rounding leaves something over
}

}  // namespace engine
