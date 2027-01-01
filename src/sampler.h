#pragma once
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace engine {

struct Sampling {
  float temperature = 0;  // 0 always takes the best token
  float top_p = 1;        // only the likeliest tokens that together reach this share
  int32_t top_k = 0;      // only this many of the likeliest tokens, 0 for all
  uint64_t seed = 0;
};

// Picks the next token. The same seed and scores give the same choice on every machine.
class Sampler {
 public:
  explicit Sampler(const Sampling& sampling) : sampling_(sampling), random_(sampling.seed) {}
  int32_t pick(std::span<const float> logits);

 private:
  struct Choice { float score; int32_t id; };
  Sampling sampling_;
  std::mt19937_64 random_;
  std::vector<Choice> choices_;  // kept, so that its memory is used again
};

}  // namespace engine
