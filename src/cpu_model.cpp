#include "cpu_model.h"

#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <new>
#include <stdexcept>

#include "kernels.h"
#include "ops.h"
#include "safetensors.h"

namespace engine {
namespace {

// One block after another. In each one, the keys of a layer come before its values, and the
// positions of a head lie next to each other, because attention walks along them.
struct CpuMemory : BlockMemory {
  CpuMemory(size_t blocks, size_t numbers) : numbers_(numbers), bytes_(blocks * numbers * sizeof(float)) {
    // The system only hands this over when it is used for the first time.
    void* p = ::mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    data_ = static_cast<float*>(p);
  }
  ~CpuMemory() override { ::munmap(data_, bytes_); }
  void copy(uint32_t from, uint32_t to) override { std::copy_n(data_ + from * numbers_, numbers_, data_ + to * numbers_); }

  size_t numbers_, bytes_;  // numbers_ in one block
  float* data_;
};

}  // namespace

CpuModel::CpuModel(const std::string& dir, Format format, ThreadPool& pool) : Model(Config::load(dir)), pool_(pool) {
  const Config& c = config();
  if (!std::filesystem::exists(dir + "/model.safetensors") && std::filesystem::exists(dir + "/model.safetensors.index.json"))
    throw std::runtime_error(dir + ": models in several files are not supported yet");
  const SafeTensors file(dir + "/model.safetensors");
  const auto load = [&](const std::string& name, const std::vector<size_t>& shape) {
    return file.get(name, std::vector<int64_t>(shape.begin(), shape.end())).to_float();
  };
  const auto matrix = [&](const std::string& name, size_t rows, size_t cols, Format f) { return Matrix(load(name, {rows, cols}), rows, cols, f, pool); };
  const size_t q = c.heads * c.head_dim, kv = c.kv_heads * c.head_dim;
  // Every token goes through these twice, so they keep 8 bits when the rest has 4.
  const Format ends = format == Format::kQ4 ? Format::kQ8 : format;
  embeddings_ = matrix("model.embed_tokens.weight", c.vocab, c.hidden, ends);
  norm_ = load("model.norm.weight", {c.hidden});
  if (!c.tied_embeddings) output_ = matrix("lm_head.weight", c.vocab, c.hidden, ends);
  for (size_t i = 0; i < c.layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".", a = p + "self_attn.", m = p + "mlp.";
    layers_.push_back({
        .attention_norm = load(p + "input_layernorm.weight", {c.hidden}),
        .q_norm = load(a + "q_norm.weight", {c.head_dim}),
        .k_norm = load(a + "k_norm.weight", {c.head_dim}),
        .mlp_norm = load(p + "post_attention_layernorm.weight", {c.hidden}),
        .q = matrix(a + "q_proj.weight", q, c.hidden, format),
        .k = matrix(a + "k_proj.weight", kv, c.hidden, format),
        .v = matrix(a + "v_proj.weight", kv, c.hidden, format),
        .o = matrix(a + "o_proj.weight", c.hidden, q, format),
        .gate = matrix(m + "gate_proj.weight", c.intermediate, c.hidden, format),
        .up = matrix(m + "up_proj.weight", c.intermediate, c.hidden, format),
        .down = matrix(m + "down_proj.weight", c.hidden, c.intermediate, format),
    });
  }
  for (size_t i = 0; i < c.head_dim; i += 2)
    frequencies_.push_back(static_cast<float>(std::pow(c.rope_theta, -static_cast<double>(i) / static_cast<double>(c.head_dim))));
}

size_t CpuModel::block_bytes() const { return 2 * config().layers * config().kv_heads * config().head_dim * BlockPool::kTokens * sizeof(float); }

std::unique_ptr<BlockMemory> CpuModel::new_memory(size_t blocks) const { return std::make_unique<CpuMemory>(blocks, block_bytes() / sizeof(float)); }

std::string CpuModel::where() const { return std::to_string(pool_.threads()) + " threads, " + kernel_name(); }

size_t CpuModel::bytes() const {
  size_t n = norm_.size() * sizeof(float) + embeddings_.bytes() + output_.bytes();
  for (const Layer& l : layers_) {
    n += (l.attention_norm.size() + l.q_norm.size() + l.k_norm.size() + l.mlp_norm.size()) * sizeof(float);
    for (const Matrix* m : {&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down}) n += m->bytes();
  }
  return n;
}

namespace {

// Turns pairs of numbers by an angle that grows with the position. That is how
// attention knows how far apart two tokens are. turns has the cosines, then the sines.
void rotate(std::span<float> head, const float* turns) {
  const size_t half = head.size() / 2;
  for (size_t i = 0; i < half; ++i) {
    const float a = head[i], b = head[i + half], c = turns[i], s = turns[i + half];
    head[i] = a * c - b * s;
    head[i + half] = b * c + a * s;
  }
}

}  // namespace

void CpuModel::attention(size_t index, std::vector<float>& x, size_t count, std::span<const Part> parts, std::span<const float> turns) const {
  const Config& c = config();
  const Layer& layer = layers_[index];
  const size_t d = c.head_dim, qn = c.heads * d, kn = c.kv_heads * d, share = c.heads / c.kv_heads;
  std::vector<float> h = x, q(count * qn), k(count * kn), v(count * kn), joined(count * qn);
  for (size_t t = 0; t < count; ++t) rms_norm({&h[t * c.hidden], c.hidden}, layer.attention_norm, c.norm_eps);
  layer.q.multiply(h.data(), count, q.data(), pool_);
  layer.k.multiply(h.data(), count, k.data(), pool_);
  layer.v.multiply(h.data(), count, v.data(), pool_);

  const auto prepare = [&](float* head, size_t t, const std::vector<float>& norm) {
    rms_norm({head, d}, norm, c.norm_eps);
    rotate({head, d}, &turns[t * d]);
  };
  const float scale = 1.0f / std::sqrt(static_cast<float>(d));
  // One head of keys and values of one text, with the query heads that look at it.
  const auto one_head = [&](const Part& part, size_t first, size_t g, std::vector<float>& scores) {
    const Cache& cache = *part.cache;
    const CpuMemory& memory = static_cast<const CpuMemory&>(cache.memory());
    // Where one position is. The rest of its block follows.
    const auto keys_at = [&](size_t head, size_t position) { return memory.data_ + cache.blocks()[position / BlockPool::kTokens] * memory.numbers_ + ((2 * index * c.kv_heads + head) * BlockPool::kTokens + position % BlockPool::kTokens) * d; };
    const auto values_at = [&](size_t head, size_t position) { return keys_at(c.kv_heads + head, position); };
    const size_t past = cache.size(), end = first + part.ids.size();
    for (size_t t = first; t < end; ++t) {
      float* key = &k[t * kn + g * d];
      prepare(key, t, layer.k_norm);
      std::copy_n(key, d, keys_at(g, past + t - first));
      std::copy_n(&v[t * kn + g * d], d, values_at(g, past + t - first));
    }
    constexpr size_t kTokens = BlockPool::kTokens;
    for (size_t i = g * share; i < (g + 1) * share; ++i)
      for (size_t t = first; t < end; ++t) {
        float *query = &q[t * qn + i * d], *out = &joined[t * qn + i * d];
        prepare(query, t, layer.q_norm);
        const size_t seen = past + t - first + 1;  // itself and everything before it
        scores.resize(seen);
        for (size_t s = 0; s < seen; s += kTokens) {
          const float* keys = keys_at(g, s);
          for (size_t j = 0, n = std::min(kTokens, seen - s); j < n; ++j) scores[s + j] = dot(query, keys + j * d, d) * scale;
        }
        softmax(scores);
        for (size_t s = 0; s < seen; ++s) {
          const float* value = values_at(g, s);
          for (size_t j = 0; j < d; ++j) out[j] += scores[s] * value[j];
        }
      }
  };
  std::vector<size_t> starts;
  for (size_t at = 0; const Part& p : parts) { starts.push_back(at); at += p.ids.size(); }
  pool_.run(parts.size() * c.kv_heads, [&](size_t from, size_t to) {
    std::vector<float> scores;
    for (; from < to; ++from) one_head(parts[from / c.kv_heads], starts[from / c.kv_heads], from % c.kv_heads, scores);
  });
  layer.o.multiply(joined.data(), count, h.data(), pool_);
  for (size_t i = 0; i < x.size(); ++i) x[i] += h[i];
}

void CpuModel::feed_forward(const Layer& layer, std::vector<float>& x, size_t count) const {
  const Config& c = config();
  std::vector<float> h = x, gate(count * c.intermediate), up(count * c.intermediate);
  for (size_t t = 0; t < count; ++t) rms_norm({&h[t * c.hidden], c.hidden}, layer.mlp_norm, c.norm_eps);
  layer.gate.multiply(h.data(), count, gate.data(), pool_);
  layer.up.multiply(h.data(), count, up.data(), pool_);
  pool_.run(up.size(), [&](size_t from, size_t to) {
    for (size_t i = from; i < to; ++i) up[i] *= gate[i] / (1.0f + std::exp(-gate[i]));
  });
  layer.down.multiply(up.data(), count, h.data(), pool_);
  for (size_t i = 0; i < x.size(); ++i) x[i] += h[i];
}

std::vector<float> CpuModel::forward(std::span<const Part> parts) const {
  const Config& c = config();
  const size_t count = prepare(parts);
  std::vector<float> x(count * c.hidden), turns(count * c.head_dim);
  const size_t half = c.head_dim / 2;
  size_t t = 0;
  for (const Part& p : parts)
    for (size_t j = 0; j < p.ids.size(); ++j, ++t) {
      embeddings_.copy_row(size_t(p.ids[j]), &x[t * c.hidden]);
      for (size_t i = 0; i < half; ++i) {
        const float angle = static_cast<float>(p.cache->size() + j) * frequencies_[i];
        turns[t * c.head_dim + i] = std::cos(angle);
        turns[t * c.head_dim + half + i] = std::sin(angle);
      }
    }
  for (size_t i = 0; i < c.layers; ++i) {
    attention(i, x, count, parts, turns);
    feed_forward(layers_[i], x, count);
  }
  for (const Part& p : parts) p.cache->add(p.ids);
  for (t = 0; t < count; ++t) rms_norm({&x[t * c.hidden], c.hidden}, norm_, c.norm_eps);

  size_t rows = 0, end = 0;
  for (const Part& p : parts) {  // the tokens whose scores are wanted move to the front
    end += p.ids.size();
    for (size_t i = end - p.scores; i < end; ++i) std::copy_n(&x[i * c.hidden], c.hidden, &x[rows++ * c.hidden]);
  }
  std::vector<float> out(rows * c.vocab);
  (output_.empty() ? embeddings_ : output_).multiply(x.data(), rows, out.data(), pool_);
  return out;
}

}  // namespace engine
