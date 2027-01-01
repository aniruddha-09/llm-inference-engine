#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "cache.h"
#include "safetensors.h"
#include "sampler.h"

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

// The weights of a model, as they were published.
class ModelFile {
 public:
  explicit ModelFile(const std::string& dir);
  std::vector<float> load(const std::string& name, const std::vector<size_t>& shape) const;

 private:
  SafeTensors file_;
};

// The cosines, then the sines, of the angles by which each position turns a head. One row for each position.
std::vector<float> rope_turns(const Config& config);

// Qwen3, wherever it runs. The model itself never changes, so one can serve many caches.
class Model {
 public:
  explicit Model(Config config) : config_(std::move(config)) {}
  virtual ~Model() = default;
  const Config& config() const { return config_; }
  virtual size_t bytes() const = 0;  // of all weights
  virtual std::string where() const = 0;  // what it runs on, for people
  // Memory for keys and values, where this model can reach it.
  virtual std::unique_ptr<BlockMemory> new_memory(size_t blocks) const = 0;
  virtual size_t block_bytes() const = 0;

  // How many tokens of prompts to read in one step: if nobody waits for a next word, and if somebody does.
  struct Pace { size_t alone = 128, beside = 32; };
  virtual Pace pace() const { return {}; }

  // Reads the next tokens of several texts at once, each with its own cache, and adds them to
  // it. Weights come from memory once for all of them, which is what makes this faster than one
  // by one. Returns one row of scores for each of the last `scores` tokens of each part. If
  // something is refused, the texts in the caches stay as they were.
  struct Part { std::span<const int32_t> ids; Cache* cache; size_t scores = 1; };
  virtual std::vector<float> forward(std::span<const Part> parts) const = 0;

  // Scores for the token after the last one, one for each token of the vocabulary.
  std::vector<float> next_logits(std::span<const int32_t> ids, Cache& cache) const;
  // The same for every new position, one row after another.
  std::vector<float> all_logits(std::span<const int32_t> ids, Cache& cache) const;

 protected:
  // Checks everything and gets the memory. Returns how many tokens there are in all.
  size_t prepare(std::span<const Part> parts) const;

 private:
  const Config config_;
};

}  // namespace engine
