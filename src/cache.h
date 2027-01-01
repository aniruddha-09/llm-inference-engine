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

class Model;

// The memory itself, which may be on a graphics card.
struct BlockMemory {
  virtual ~BlockMemory() = default;
  virtual void copy(uint32_t from, uint32_t to) = 0;
};

// Memory for keys and values, cut into blocks of 16 tokens that hold all layers. A block that
// is full never changes again, so texts that begin the same can use the same ones. When nobody
// needs a full block any more it stays, in case the same text comes back, until its place is needed.
//
// Nothing here is locked: a pool and its caches belong to one thread.
class BlockPool {
 public:
  static constexpr size_t kTokens = 16;

  // The model must live longer than the pool.
  BlockPool(const Model& model, size_t blocks, bool share = true);
  BlockPool(const BlockPool&) = delete;
  BlockPool& operator=(const BlockPool&) = delete;

  static size_t blocks_for(size_t tokens) { return (tokens + kTokens - 1) / kTokens; }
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

  const Model& model_;
  const bool share_;
  uint64_t next_id_ = 1;
  const std::unique_ptr<BlockMemory> memory_;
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
  Cache(const Model& model, size_t capacity);  // with a pool of its own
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


  // For the model, which writes the keys and values of new tokens into the blocks.
  bool belongs_to(const Model& model) const { return &pool_->model_ == &model; }
  BlockMemory& memory() const { return *pool_->memory_; }
  std::span<const uint32_t> blocks() const { return blocks_; }
  void add(std::span<const int32_t> ids);  // when it is done

 private:
  std::unique_ptr<BlockPool> own_;
  BlockPool* pool_;
  size_t capacity_;
  std::vector<int32_t> tokens_;
  std::vector<uint32_t> blocks_;
};

}  // namespace engine
