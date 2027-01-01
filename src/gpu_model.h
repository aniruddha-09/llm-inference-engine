#pragma once
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "gpu_weights.h"
#include "model.h"

namespace engine::gpu {

// The model on a graphics card. Device is the card itself (cuda.cu), or the copy of one that the
// tests use. It has: alloc (filled with zeros), release, put, get, copy, run and name.
template <class Device>
class GpuModel : public Model {
  template <class T>
  class Buffer {
   public:
    Buffer() = default;
    Buffer(Device& device, size_t size) : device_(&device), data_(static_cast<T*>(device.alloc(size * sizeof(T)))), size_(size) {}
    Buffer(Device& device, const std::vector<T>& from) : Buffer(device, from.size()) { put(from.data(), from.size()); }
    Buffer(Buffer&& other) noexcept { swap(other); }
    Buffer& operator=(Buffer&& other) noexcept { swap(other); return *this; }
    ~Buffer() { if (data_) device_->release(data_); }
    void put(const T* from, size_t n) { if (n > 0) device_->put(data_, from, n * sizeof(T)); }
    T* data() const { return data_; }
    size_t size() const { return size_; }
    size_t bytes() const { return size_ * sizeof(T); }

   private:
    void swap(Buffer& other) { std::swap(device_, other.device_); std::swap(data_, other.data_); std::swap(size_, other.size_); }
    Device* device_ = nullptr;
    T* data_ = nullptr;
    size_t size_ = 0;
  };

  struct Loaded {
    Kind kind{};
    uint32_t rows = 0, blocks = 0;
    Buffer<uint32_t> words;
    Buffer<float> scales;
    Weights weights() const { return {words.data(), scales.data(), rows, blocks}; }
  };
  struct Layer {
    Buffer<float> attention_norm, q_norm, k_norm, mlp_norm;
    Loaded qkv, o, gate_up, down;  // what reads the same numbers is one matrix
  };
  struct Blocks : BlockMemory {
    Blocks(Device& d, size_t blocks, size_t n) : device(d), numbers(n), data(d, blocks * n) {}
    void copy(uint32_t from, uint32_t to) override { device.copy(data.data() + to * numbers, data.data() + from * numbers, numbers * sizeof(float)); }
    Device& device;
    size_t numbers;
    Buffer<float> data;
  };

  static constexpr size_t kMost = 512;  // tokens at once. More are read one piece after another
  static constexpr size_t kRows = 32;   // rows of scores at once

 public:
  GpuModel(const std::string& dir, Format format, ThreadPool& pool) : Model(Config::load(dir)) {
    const Config& c = config();
    if (c.head_dim > 128) throw std::runtime_error("the heads are too wide for the graphics card");
    const ModelFile file(dir);
    const auto matrix = [&](std::initializer_list<std::pair<std::string, size_t>> parts, size_t cols, Format f) {
      std::vector<float> all;
      size_t rows = 0;
      for (const auto& [name, n] : parts) {
        std::vector<float> one = file.load(name, {n, cols});
        rows += n;
        if (all.empty()) all = std::move(one);
        else all.insert(all.end(), one.begin(), one.end());
      }
      const Woven w = weave(all, rows, cols, f, pool);
      bytes_ += w.words.size() * 4 + w.scales.size() * 4;
      Loaded out{w.kind, w.rows, w.blocks, {device_, w.words}, {}};
      if (!w.scales.empty()) out.scales = {device_, w.scales};
      return out;
    };
    const auto norm = [&](const std::string& name, size_t n) { bytes_ += n * 4; return Buffer<float>(device_, file.load(name, {n})); };
    const size_t q = c.heads * c.head_dim, kv = c.kv_heads * c.head_dim;
    const Format ends = format == Format::kQ4 ? Format::kQ8 : format;  // as on the processor
    embeddings_ = matrix({{"model.embed_tokens.weight", c.vocab}}, c.hidden, ends);
    if (!c.tied_embeddings) output_ = matrix({{"lm_head.weight", c.vocab}}, c.hidden, ends);
    norm_ = norm("model.norm.weight", c.hidden);
    for (size_t i = 0; i < c.layers; ++i) {
      const std::string p = "model.layers." + std::to_string(i) + ".", a = p + "self_attn.", m = p + "mlp.";
      layers_.push_back({norm(p + "input_layernorm.weight", c.hidden), norm(a + "q_norm.weight", c.head_dim), norm(a + "k_norm.weight", c.head_dim), norm(p + "post_attention_layernorm.weight", c.hidden),
                         matrix({{a + "q_proj.weight", q}, {a + "k_proj.weight", kv}, {a + "v_proj.weight", kv}}, c.hidden, format),
                         matrix({{a + "o_proj.weight", c.hidden}}, q, format),
                         matrix({{m + "gate_proj.weight", c.intermediate}, {m + "up_proj.weight", c.intermediate}}, c.hidden, format),
                         matrix({{m + "down_proj.weight", c.hidden}}, c.intermediate, format)});
    }
    turns_ = {device_, rope_turns(c)};
    const auto rows = [&](size_t width) { return Buffer<float>(device_, kMost * padded(static_cast<uint32_t>(width))); };
    tokens_ = {device_, kMost};
    x_ = rows(c.hidden);
    h_ = rows(c.hidden);
    more_ = rows(c.hidden);
    qkv_ = rows(q + 2 * kv);
    joined_ = rows(q);
    both_ = rows(2 * c.intermediate);
    gated_ = rows(c.intermediate);
    which_ = {device_, kRows};
    scores_ = {device_, kRows * padded(static_cast<uint32_t>(c.vocab))};
  }

  size_t bytes() const override { return bytes_; }
  std::string where() const override { return device_.name(); }
  size_t block_bytes() const override { return 2 * config().layers * config().kv_heads * config().head_dim * kPositions * sizeof(float); }
  std::unique_ptr<BlockMemory> new_memory(size_t blocks) const override { return std::make_unique<Blocks>(device_, blocks, block_bytes() / sizeof(float)); }
  Pace pace() const override { return {kMost, kMost / 4}; }

  std::vector<float> forward(std::span<const Part> parts) const override {
    static_assert(kPositions == BlockPool::kTokens);
    const std::lock_guard lock(mutex_);  // there is one set of buffers
    const size_t vocab = config().vocab, count = prepare(parts);
    std::vector<Token> tokens;
    std::vector<uint32_t> blocks, wanted;  // wanted: the tokens whose scores are asked for
    for (const Part& p : parts) {
      for (size_t j = 0; j < p.ids.size(); ++j) {
        if (j + p.scores >= p.ids.size()) wanted.push_back(static_cast<uint32_t>(tokens.size()));
        tokens.push_back({static_cast<uint32_t>(p.ids[j]), static_cast<uint32_t>(p.cache->size() + j), static_cast<uint32_t>(blocks.size())});
      }
      blocks.insert(blocks.end(), p.cache->blocks().begin(), p.cache->blocks().end());
    }
    if (blocks.size() > blocks_.size()) blocks_ = {device_, 2 * blocks.size()};
    blocks_.put(blocks.data(), blocks.size());

    std::vector<float> out(wanted.size() * vocab);
    // All parts of one model use the same pool nearly always, but nothing forces them to. Those that
    // lie in one memory go together.
    for (size_t at = 0, row = 0; at < count;) {
      size_t n = 0;
      const Blocks& memory = memory_of(parts, at);
      while (n < kMost && at + n < count && &memory_of(parts, at + n) == &memory) ++n;
      tokens_.put(&tokens[at], n);
      layers(static_cast<uint32_t>(n), memory);
      size_t end = row;
      while (end < wanted.size() && wanted[end] < at + n) ++end;
      for (; row < end;) {
        uint32_t which[kRows] = {};
        const size_t some = std::min(kRows, end - row);
        for (size_t i = 0; i < some; ++i) which[i] = wanted[row + i] - static_cast<uint32_t>(at);
        which_.put(which, kRows);
        multiply(output_.rows ? output_ : embeddings_, h_, scores_, static_cast<uint32_t>(some), which_.data());
        device_.get(&out[row * vocab], vocab * sizeof(float), scores_.data(), padded(static_cast<uint32_t>(vocab)) * sizeof(float), some);
        row += some;
      }
      at += n;
    }
    for (const Part& p : parts) p.cache->add(p.ids);
    return out;
  }

 private:
  static const Blocks& memory_of(std::span<const Part> parts, size_t token) {
    size_t i = 0;
    while (token >= parts[i].ids.size()) token -= parts[i++].ids.size();
    return static_cast<const Blocks&>(parts[i].cache->memory());
  }

  // Leaves the finished numbers of every token in h_.
  void layers(uint32_t n, const Blocks& blocks) const {
    const Config& c = config();
    const auto u = [](size_t v) { return static_cast<uint32_t>(v); };
    const uint32_t d = u(c.head_dim), heads = u(c.heads), kv = u(c.kv_heads), hidden = u(c.hidden), width = padded((heads + 2 * kv) * d);
    with_kind(embeddings_.kind, [&]<Kind K>() { device_.run(n, Embed<K>{embeddings_.weights(), tokens_.data(), x_.data(), hidden}); });
    const float* more = nullptr;
    for (uint32_t i = 0; i < c.layers; ++i) {
      const Layer& l = layers_[i];
      const Memory memory{blocks.data.data(), blocks_.data(), blocks.numbers, i, kv, d};
      device_.run(n, AddNorm{x_.data(), more, l.attention_norm.data(), h_.data(), hidden, c.norm_eps});
      multiply(l.qkv, h_, qkv_, n);
      device_.run(n * (heads + kv), Place{tokens_.data(), qkv_.data(), l.q_norm.data(), l.k_norm.data(), turns_.data(), memory, heads, width, c.norm_eps});
      device_.run(n * heads, Attend{tokens_.data(), qkv_.data(), joined_.data(), memory, heads, width, padded(heads * d), 1.0f / std::sqrt(static_cast<float>(d))});
      multiply(l.o, joined_, more_, n);
      more = more_.data();
      device_.run(n, AddNorm{x_.data(), more, l.mlp_norm.data(), h_.data(), hidden, c.norm_eps});
      multiply(l.gate_up, h_, both_, n);
      device_.run(n * whole(u(c.intermediate), Gate::kThreads), Gate{both_.data(), gated_.data(), u(c.intermediate)});
      multiply(l.down, gated_, more_, n);
    }
    device_.run(n, AddNorm{x_.data(), more, norm_.data(), h_.data(), hidden, c.norm_eps});
  }

  template <class F>
  static void with_kind(Kind kind, const F& f) {
    switch (kind) {
      case Kind::kF32: return f.template operator()<Kind::kF32>();
      case Kind::kBF16: return f.template operator()<Kind::kBF16>();
      case Kind::kQ8: return f.template operator()<Kind::kQ8>();
      case Kind::kQ4: return f.template operator()<Kind::kQ4>();
    }
  }

  void multiply(const Loaded& m, const Buffer<float>& x, const Buffer<float>& y, uint32_t n, const uint32_t* which = nullptr) const {
    with_kind(m.kind, [&]<Kind K>() {
      const auto go = [&]<uint32_t T>() {
        // The last group may compute rows that nobody asked for. That costs next to nothing.
        device_.run(m.rows / kBlock * whole(n, T), Multiply<K, T>{m.weights(), x.data(), which, y.data(), m.blocks * kBlock});
      };
      if (n == 1) go.template operator()<1>();
      else if (n == 2) go.template operator()<2>();
      else if (n <= 4) go.template operator()<4>();
      else go.template operator()<8>();
    });
  }

  mutable Device device_;
  mutable std::mutex mutex_;
  size_t bytes_ = 0;
  Loaded embeddings_, output_;
  Buffer<float> norm_, turns_;
  std::vector<Layer> layers_;
  mutable Buffer<Token> tokens_;
  mutable Buffer<uint32_t> blocks_, which_;
  mutable Buffer<float> x_, h_, more_, qkv_, joined_, both_, gated_, scores_;
};

}  // namespace engine::gpu
