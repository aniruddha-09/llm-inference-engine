#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace engine {

struct Config;

// Memory for keys and values, cut into blocks of 16 tokens that hold all layers. A block that
// is full never changes again, so texts that begin the same can use the same ones. When nobody
// needs a full block any more it stays, in case the same text comes back, until its place is needed.
//
// Nothing here is locked: a pool and its caches belong to one thread.
class BlockPool {
 public:
  static constexpr size_t kTokens = 16;

  // The system only hands the memory over when it is used for the first time.
  BlockPool(const Config& config, size_t blocks, bool share = true);
  ~BlockPool();
  BlockPool(const BlockPool&) = delete;
  BlockPool& operator=(const BlockPool&) = delete;

  static size_t blocks_for(size_t tokens) { return (tokens + kTokens - 1) / kTokens; }
  static size_t block_bytes(const Config& config);
  size_t size() const { return blocks_.size(); }
  size_t available() const { return free_.size() + idle_.size(); }  // also counts those that are only kept
  size_t kept() const { return idle_.size(); }
  bool shares() const { return share_; }

 private:
  friend class Cache;
  using Tokens = std::array<int32_t, kTokens>;
  struct Key {  // the tokens alone are not enough: what came before them matters too
    uint64_t before;
    Tokens tokens;
    bool operator==(const Key&) const = default;
  };
  struct Hash {
    uint64_t seed;
    size_t operator()(const Key& k) const;
  };
  struct Block {
    uint32_t users = 0;
    uint64_t id = 0;  // of a full block that can be found again, otherwise 0
    Key key{};
    std::list<uint32_t>::iterator idle{};
  };

  std::optional<uint32_t> take();
  std::optional<uint32_t> find(const Key& key) const;
  void use(uint32_t block);
  void release(uint32_t block);
  void publish(uint32_t block, const Key& key);
  float* data(uint32_t block) const { return memory_ + block * numbers_; }

  const size_t layers_, kv_heads_, head_dim_, max_positions_, numbers_;  // the last one is for one block
  const bool share_;
  uint64_t next_id_ = 1;
  float* memory_;
  std::vector<Block> blocks_;
  std::vector<uint32_t> free_;
  std::list<uint32_t> idle_;  // the one that was used longest ago comes first
  std::unordered_map<Key, uint32_t, Hash> index_;
};

// What the model remembers of one text. With it a new token only has to be worked out
// itself, and not the whole text again.
class Cache {
 public:
  explicit Cache(BlockPool& pool, size_t capacity = SIZE_MAX);
  Cache(const Config& config, size_t capacity);  // with a pool of its own
  ~Cache();
  Cache(const Cache&) = delete;
  Cache& operator=(const Cache&) = delete;

  size_t size() const { return tokens_.size(); }
  size_t capacity() const { return capacity_; }
  // Forgets everything after the first `size` tokens.
  void truncate(size_t size);
  // Gets memory for this many more tokens. False, and nothing has changed, if there is not enough.
  bool reserve(size_t count);
  // Takes over what other texts have worked out already, as long as `text` goes on the same.
  // At least one token is left to read, because its scores are needed. Returns how many were saved.
  size_t borrow(std::span<const int32_t> text);
  // Two texts with the same one of these are the same up to their last full block.
  uint64_t before() const;

 private:
  friend class Model;
  // Where the numbers of one position are. The rest of its block follows, one position after another.
  float* keys(size_t layer, size_t head, size_t position) const {
    return pool_->data(blocks_[position / BlockPool::kTokens]) + ((2 * layer * kv_heads_ + head) * BlockPool::kTokens + position % BlockPool::kTokens) * head_dim_;
  }
  float* values(size_t layer, size_t head, size_t position) const { return keys(layer, kv_heads_ + head, position); }
  bool fits(const Config& config) const;
  void add(std::span<const int32_t> ids);  // their keys and values have been written

  std::unique_ptr<BlockPool> own_;
  BlockPool* pool_;
  size_t kv_heads_, head_dim_, capacity_;
  std::vector<int32_t> tokens_;
  std::vector<uint32_t> blocks_;
};

}  // namespace engine
