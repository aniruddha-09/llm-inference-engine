#include "cache.h"

#include <new>
#include <stdexcept>
#include <string>

#include "model.h"

namespace engine {

Cache::Cache(const Config& c, size_t capacity) : kv_heads_(c.kv_heads), head_dim_(c.head_dim), capacity_(capacity) {
  if (capacity == 0 || capacity > c.max_positions) throw std::invalid_argument("the cache must hold between 1 and " + std::to_string(c.max_positions) + " tokens");
  const auto reserve = [](size_t n) {
    Memory m(static_cast<float*>(std::calloc(n, sizeof(float))));
    if (!m) throw std::bad_alloc();
    return m;
  };
  const size_t numbers = kv_heads_ * capacity_ * head_dim_;
  for (size_t i = 0; i < c.layers; ++i) layers_.push_back({reserve(numbers), reserve(numbers)});
}

void Cache::truncate(size_t size) {
  if (size > size_) throw std::invalid_argument("the cache does not hold that many tokens");
  size_ = size;
}

bool Cache::fits(const Config& c) const { return layers_.size() == c.layers && kv_heads_ == c.kv_heads && head_dim_ == c.head_dim; }

}  // namespace engine
