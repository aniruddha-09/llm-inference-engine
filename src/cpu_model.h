#pragma once
#include "matrix.h"
#include "model.h"
#include "thread_pool.h"

namespace engine {

// The model on the processor. What it answers to one text never depends on the others
// that are read with it, nor on the number of threads, to the last bit.
class CpuModel : public Model {
 public:
  // The pool must live longer than the model.
  CpuModel(const std::string& dir, Format format, ThreadPool& pool);
  size_t bytes() const override;
  std::string where() const override;
  std::unique_ptr<BlockMemory> new_memory(size_t blocks) const override;
  size_t block_bytes() const override;
  std::vector<float> forward(std::span<const Part> parts) const override;

 private:
  struct Layer {
    std::vector<float> attention_norm, q_norm, k_norm, mlp_norm;
    Matrix q, k, v, o, gate, up, down;
  };
  void attention(size_t index, std::vector<float>& x, size_t count, std::span<const Part> parts, std::span<const float> turns) const;
  void feed_forward(const Layer& layer, std::vector<float>& x, size_t count) const;

  ThreadPool& pool_;
  std::vector<float> norm_;
  Matrix embeddings_, output_;  // output_ is empty if the embeddings are used again
  std::vector<Layer> layers_;
  std::vector<float> turns_;  // for every position
};

}  // namespace engine
