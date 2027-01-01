#include "cache.h"

#include <sys/mman.h>

#include <algorithm>
#include <new>
#include <random>
#include <stdexcept>
#include <string>

#include "model.h"

namespace engine {

size_t BlockPool::Hash::operator()(const Key& k) const {
  // People choose the tokens, so the seed is random. Otherwise they could make all of them collide.
  uint64_t h = seed ^ k.before;
  const auto mix = [&](uint64_t v) {
    h = (h ^ v) * 0x9E3779B97F4A7C15u;
    h ^= h >> 32;
  };
  mix(k.before);
  for (const int32_t t : k.tokens) mix(uint32_t(t));
  return h;
}

size_t BlockPool::block_bytes(const Config& c) { return 2 * c.layers * c.kv_heads * c.head_dim * kTokens * sizeof(float); }

BlockPool::BlockPool(const Config& c, size_t blocks, bool share)
    : layers_(c.layers), kv_heads_(c.kv_heads), head_dim_(c.head_dim), max_positions_(c.max_positions), numbers_(block_bytes(c) / sizeof(float)), share_(share),
      index_(16, Hash{uint64_t(std::random_device{}()) << 32 | std::random_device{}()}) {
  if (blocks == 0 || blocks > UINT32_MAX) throw std::invalid_argument("the cache needs at least one block");
  blocks_.resize(blocks);
  for (size_t i = blocks; i-- > 0;) free_.push_back(static_cast<uint32_t>(i));
  void* p = ::mmap(nullptr, blocks * numbers_ * sizeof(float), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) throw std::bad_alloc();
  memory_ = static_cast<float*>(p);
}

BlockPool::~BlockPool() { ::munmap(memory_, blocks_.size() * numbers_ * sizeof(float)); }

std::optional<uint32_t> BlockPool::take() {
  uint32_t b;
  if (!free_.empty()) {
    b = free_.back();
    free_.pop_back();
  } else if (!idle_.empty()) {
    b = idle_.front();
    idle_.pop_front();
    index_.erase(blocks_[b].key);
    blocks_[b].id = 0;
  } else {
    return std::nullopt;
  }
  blocks_[b].users = 1;
  return b;
}

std::optional<uint32_t> BlockPool::find(const Key& key) const {
  const auto it = index_.find(key);
  return it == index_.end() ? std::nullopt : std::optional(it->second);
}

void BlockPool::use(uint32_t b) {
  if (blocks_[b].users++ == 0) idle_.erase(blocks_[b].idle);
}

void BlockPool::release(uint32_t b) {
  if (--blocks_[b].users > 0) return;
  if (blocks_[b].id) blocks_[b].idle = idle_.insert(idle_.end(), b);
  else free_.push_back(b);
}

void BlockPool::publish(uint32_t b, const Key& key) {
  index_.emplace(key, b);
  blocks_[b].key = key;
  blocks_[b].id = next_id_++;  // never used twice, so a block cannot be found behind one that is gone
}

Cache::Cache(BlockPool& pool, size_t capacity) : pool_(&pool), kv_heads_(pool.kv_heads_), head_dim_(pool.head_dim_), capacity_(std::min(capacity, pool.max_positions_)) {
  if (capacity_ == 0) throw std::invalid_argument("the cache must hold at least one token");
}

Cache::Cache(const Config& c, size_t capacity) : own_(std::make_unique<BlockPool>(c, BlockPool::blocks_for(capacity), false)), pool_(own_.get()), kv_heads_(c.kv_heads), head_dim_(c.head_dim), capacity_(capacity) {
  if (capacity > c.max_positions) throw std::invalid_argument("the cache can hold at most " + std::to_string(c.max_positions) + " tokens");
}

Cache::~Cache() { truncate(0); }

void Cache::truncate(size_t size) {
  if (size > tokens_.size()) throw std::invalid_argument("the cache does not hold that many tokens");
  tokens_.resize(size);
  // The end goes first. So it is also thrown away first, and never leaves something behind it that cannot be found.
  for (; blocks_.size() > BlockPool::blocks_for(size); blocks_.pop_back()) pool_->release(blocks_.back());
}

bool Cache::reserve(size_t count) {
  constexpr size_t kTokens = BlockPool::kTokens;
  const size_t want = BlockPool::blocks_for(size() + count), have = blocks_.size();
  // Somebody else may use a full block, so after a truncate() we go on in a copy.
  const size_t tail = size() / kTokens;
  const bool copy = count > 0 && size() % kTokens != 0 && pool_->blocks_[blocks_[tail]].id != 0;
  if ((want > have ? want - have : 0) + copy > pool_->available()) return false;
  if (copy) {
    const uint32_t old = blocks_[tail], fresh = *pool_->take();
    std::copy_n(pool_->data(old), pool_->numbers_, pool_->data(fresh));
    blocks_[tail] = fresh;
    pool_->release(old);
  }
  while (blocks_.size() < want) blocks_.push_back(*pool_->take());
  return true;
}

uint64_t Cache::before() const {
  const size_t full = size() / BlockPool::kTokens;
  return full ? pool_->blocks_[blocks_[full - 1]].id : 0;
}

size_t Cache::borrow(std::span<const int32_t> text) {
  constexpr size_t kTokens = BlockPool::kTokens;
  const size_t start = size();
  if (!pool_->share_ || start % kTokens) return 0;
  while (size() + kTokens < text.size() && size() + kTokens <= capacity_) {
    BlockPool::Key key{before(), {}};
    std::copy_n(text.begin() + static_cast<std::ptrdiff_t>(size()), kTokens, key.tokens.begin());
    const auto found = pool_->find(key);
    if (!found) break;
    pool_->use(*found);
    if (const size_t i = size() / kTokens; i < blocks_.size()) {
      pool_->release(blocks_[i]);  // it was reserved and is still empty
      blocks_[i] = *found;
    } else {
      blocks_.push_back(*found);
    }
    tokens_.insert(tokens_.end(), key.tokens.begin(), key.tokens.end());
  }
  return size() - start;
}

void Cache::add(std::span<const int32_t> ids) {
  constexpr size_t kTokens = BlockPool::kTokens;
  for (const int32_t id : ids) {
    const uint64_t behind = pool_->share_ && size() % kTokens == kTokens - 1 ? before() : 0;
    tokens_.push_back(id);
    if (!pool_->share_ || size() % kTokens) continue;
    const size_t i = size() / kTokens - 1;
    BlockPool::Key key{behind, {}};
    std::copy_n(tokens_.end() - kTokens, kTokens, key.tokens.begin());
    if (const auto same = pool_->find(key)) {  // somebody was faster with the same text
      pool_->use(*same);
      pool_->release(blocks_[i]);
      blocks_[i] = *same;
    } else {
      pool_->publish(blocks_[i], key);
    }
  }
}

bool Cache::fits(const Config& c) const { return pool_->layers_ == c.layers && kv_heads_ == c.kv_heads && head_dim_ == c.head_dim; }

}  // namespace engine
