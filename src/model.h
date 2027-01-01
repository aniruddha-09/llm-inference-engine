#pragma once
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace engine {

struct Config {
  size_t vocab = 0, hidden = 0, intermediate = 0, layers = 0;
  size_t heads = 0, kv_heads = 0, head_dim = 0, max_positions = 0;
  float norm_eps = 0;
  double rope_theta = 0;
  bool tied_embeddings = false;
  std::vector<int32_t> stop_ids;

  // Reads config.json, and generation_config.json if there is one. Throws on
  // anything this engine would silently compute wrongly.
  static Config load(const std::string& dir);
};

// Qwen3, in 32-bit floats. This is the plain version: every call works through the
// whole text again. It is what the faster versions are checked against.
class Model {
 public:
  explicit Model(const std::string& dir);
  const Config& config() const { return config_; }

  // Scores for the token after the last one, one for each token of the vocabulary.
  std::vector<float> next_logits(std::span<const int32_t> ids) const;
  // The same for every position, one row after another.
  std::vector<float> all_logits(std::span<const int32_t> ids) const;

 private:
  struct Layer {
    std::vector<float> attention_norm, q, k, v, o, q_norm, k_norm;
    std::vector<float> mlp_norm, gate, up, down;
  };
  std::vector<float> hidden_states(std::span<const int32_t> ids) const;
  void attention(const Layer& layer, std::vector<float>& x, size_t count) const;
  void feed_forward(const Layer& layer, std::vector<float>& x, size_t count) const;
  void rotate(std::span<float> head, size_t position) const;

  Config config_;
  std::vector<float> embeddings_, norm_, output_;  // output_ is empty if the embeddings are used again
  std::vector<Layer> layers_;
  std::vector<float> frequencies_;
};

}  // namespace engine
