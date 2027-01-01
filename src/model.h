#pragma once
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "cache.h"
#include "matrix.h"
#include "sampler.h"
#include "thread_pool.h"

namespace engine {

struct Config {
  size_t vocab = 0, hidden = 0, intermediate = 0, layers = 0;
  size_t heads = 0, kv_heads = 0, head_dim = 0, max_positions = 0;
  float norm_eps = 0;
  double rope_theta = 0;
  bool tied_embeddings = false;
  std::vector<int32_t> stop_ids;
  Sampling sampling;  // what the makers of the model recommend

  // Reads config.json, and generation_config.json if there is one. Throws on
  // anything this engine would silently compute wrongly.
  static Config load(const std::string& dir);
};

// Qwen3. The model itself never changes, so one can serve many caches.
class Model {
 public:
  // The pool must live longer than the model.
  Model(const std::string& dir, Format format, ThreadPool& pool);
  const Config& config() const { return config_; }
  size_t bytes() const;  // of all weights

  // Reads tokens that follow the ones in the cache, and adds them to it. Returns the scores
  // for the token after the last one, one for each token of the vocabulary.
  // If the tokens are refused, the cache stays as it was.
  std::vector<float> next_logits(std::span<const int32_t> ids, Cache& cache) const;
  // Reads the next tokens of several texts at once, each with its own cache. Weights come
  // from memory once for all of them, which is what makes this faster than one by one. Returns
  // one row of scores for each part that wants them. They are the same to the last bit as alone.
  struct Part { std::span<const int32_t> ids; Cache* cache; bool wants_logits = true; };
  std::vector<float> forward(std::span<const Part> parts) const;
  // Scores for every new position of one text, one row after another.
  std::vector<float> all_logits(std::span<const int32_t> ids, Cache& cache) const;

 private:
  struct Layer {
    std::vector<float> attention_norm, q_norm, k_norm, mlp_norm;
    Matrix q, k, v, o, gate, up, down;
  };
  std::vector<float> hidden_states(std::span<const Part> parts) const;
  void attention(size_t index, std::vector<float>& x, size_t count, std::span<const Part> parts, std::span<const float> turns) const;
  void feed_forward(const Layer& layer, std::vector<float>& x, size_t count) const;

  Config config_;
  ThreadPool& pool_;
  std::vector<float> norm_;
  Matrix embeddings_, output_;  // output_ is empty if the embeddings are used again
  std::vector<Layer> layers_;
  std::vector<float> frequencies_;
};

}  // namespace engine
