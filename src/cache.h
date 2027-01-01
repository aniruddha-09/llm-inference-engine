#pragma once
#include <cstddef>

namespace engine {

struct Config;

// The keys and values of every token that was read, for every layer. With them a new
// token only has to be worked out itself, and not the whole text again.
class Cache {
 public:
  // All memory is reserved here, so reading text never has to move it. The system only hands
  // it over when it is used, and gets it back at the end, so a large capacity costs nothing by itself.
  Cache(const Config& config, size_t capacity);
  ~Cache();
  Cache(const Cache&) = delete;
  Cache& operator=(const Cache&) = delete;

  size_t size() const { return size_; }
  size_t capacity() const { return capacity_; }
  size_t bytes() const { return 2 * layers_ * kv_heads_ * capacity_ * head_dim_ * sizeof(float); }
  // Forgets everything after the first `size` tokens.
  void truncate(size_t size);

 private:
  friend class Model;
  // Positions of one head lie next to each other, because attention walks along them.
  float* keys(size_t layer, size_t head, size_t position) { return memory_ + ((2 * layer * kv_heads_ + head) * capacity_ + position) * head_dim_; }
  float* values(size_t layer, size_t head, size_t position) { return keys(layer, kv_heads_ + head, position); }
  bool fits(const Config& config) const;

  size_t layers_, kv_heads_, head_dim_, capacity_, size_ = 0;
  float* memory_;
};

}  // namespace engine
