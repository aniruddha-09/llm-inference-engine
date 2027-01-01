#include "cache.h"

#include <sys/mman.h>

#include <new>
#include <stdexcept>
#include <string>

#include "model.h"

namespace engine {

Cache::Cache(const Config& c, size_t capacity) : layers_(c.layers), kv_heads_(c.kv_heads), head_dim_(c.head_dim), capacity_(capacity) {
  if (capacity == 0 || capacity > c.max_positions) throw std::invalid_argument("the cache must hold between 1 and " + std::to_string(c.max_positions) + " tokens");
  void* p = ::mmap(nullptr, bytes(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) throw std::bad_alloc();
  memory_ = static_cast<float*>(p);
}

Cache::~Cache() { ::munmap(memory_, bytes()); }

void Cache::truncate(size_t size) {
  if (size > size_) throw std::invalid_argument("the cache does not hold that many tokens");
  size_ = size;
}

bool Cache::fits(const Config& c) const { return layers_ == c.layers && kv_heads_ == c.kv_heads && head_dim_ == c.head_dim; }

}  // namespace engine
