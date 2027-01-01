#include "model.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "json.h"
#include "mapped_file.h"
#include "kernels.h"
#include "ops.h"
#include "safetensors.h"

namespace engine {
namespace {

void read_stop_ids(const Json& json, std::vector<int32_t>& out) {
  const Json* ids = json.find("eos_token_id");
  if (!ids || ids->is_null()) return;
  const auto add = [&](const Json& v) { out.push_back(static_cast<int32_t>(v.integer())); };
  out.clear();
  if (const auto* list = ids->array_or_null()) for (const Json& v : *list) add(v);
  else add(*ids);
}

}  // namespace

Config Config::load(const std::string& dir) {
  const MappedFile file(dir + "/config.json");
  const Json json = Json::parse(file.text());
  const auto refuse = [&](const std::string& why) { throw std::runtime_error(dir + "/config.json: " + why); };
  const auto size = [&](const char* key) {
    const int64_t v = json[key].integer();
    if (v <= 0 || v > 100'000'000) refuse(std::string(key) + " is out of range");
    return static_cast<size_t>(v);
  };
  const auto off = [&](const char* key) {
    const Json* v = json.find(key);
    return !v || v->is_null() || (v->is_boolean() && !v->boolean());
  };
  if (json["model_type"].string() != "qwen3") refuse("only qwen3 models are supported");
  if (json["hidden_act"].string() != "silu") refuse("only the silu activation is supported");
  for (const char* key : {"attention_bias", "rope_scaling", "use_sliding_window"})
    if (!off(key)) refuse(std::string(key) + " is not supported");

  Config c;
  c.vocab = size("vocab_size");
  c.hidden = size("hidden_size");
  c.intermediate = size("intermediate_size");
  c.layers = size("num_hidden_layers");
  c.heads = size("num_attention_heads");
  c.kv_heads = size("num_key_value_heads");
  c.head_dim = size("head_dim");
  c.max_positions = size("max_position_embeddings");
  c.norm_eps = static_cast<float>(json["rms_norm_eps"].number());
  c.rope_theta = json["rope_theta"].number();
  c.tied_embeddings = json["tie_word_embeddings"].boolean();
  if (c.heads % c.kv_heads) refuse("num_attention_heads must be a multiple of num_key_value_heads");
  if (c.head_dim % 2) refuse("head_dim must be even");
  read_stop_ids(json, c.stop_ids);
  if (const std::string path = dir + "/generation_config.json"; std::filesystem::exists(path)) {
    const MappedFile more(path);
    const Json defaults = Json::parse(more.text());
    read_stop_ids(defaults, c.stop_ids);
    if (const Json* v = defaults.find("do_sample"); v && v->boolean()) {
      c.sampling.temperature = 1;
      if (const Json* t = defaults.find("temperature")) c.sampling.temperature = static_cast<float>(t->number());
      if (const Json* p = defaults.find("top_p")) c.sampling.top_p = static_cast<float>(p->number());
      if (const Json* k = defaults.find("top_k")) c.sampling.top_k = static_cast<int32_t>(k->integer());
    }
  }
  return c;
}

Model::Model(const std::string& dir, Format format, ThreadPool& pool) : config_(Config::load(dir)), pool_(pool) {
  const Config& c = config_;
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

size_t Model::bytes() const {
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

void Model::attention(size_t index, std::vector<float>& x, size_t count, std::span<const Part> parts, std::span<const float> turns) const {
  const Config& c = config_;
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
    Cache& cache = *part.cache;
    const size_t past = cache.size(), end = first + part.ids.size();
    for (size_t t = first; t < end; ++t) {
      float* key = &k[t * kn + g * d];
      prepare(key, t, layer.k_norm);
      std::copy_n(key, d, cache.keys(index, g, past + t - first));
      std::copy_n(&v[t * kn + g * d], d, cache.values(index, g, past + t - first));
    }
    constexpr size_t kTokens = BlockPool::kTokens;
    for (size_t i = g * share; i < (g + 1) * share; ++i)
      for (size_t t = first; t < end; ++t) {
        float *query = &q[t * qn + i * d], *out = &joined[t * qn + i * d];
        prepare(query, t, layer.q_norm);
        const size_t seen = past + t - first + 1;  // itself and everything before it
        scores.resize(seen);
        for (size_t s = 0; s < seen; s += kTokens) {
          const float* keys = cache.keys(index, g, s);
          for (size_t j = 0, n = std::min(kTokens, seen - s); j < n; ++j) scores[s + j] = dot(query, keys + j * d, d) * scale;
        }
        softmax(scores);
        for (size_t s = 0; s < seen; ++s) {
          const float* value = cache.values(index, g, s);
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

void Model::feed_forward(const Layer& layer, std::vector<float>& x, size_t count) const {
  const Config& c = config_;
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

std::vector<float> Model::hidden_states(std::span<const Part> parts) const {
  const Config& c = config_;
  size_t count = 0;
  for (size_t i = 0; i < parts.size(); ++i) {  // everything is checked before anything is changed
    const auto& [ids, cache, wants] = parts[i];
    if (ids.empty()) throw std::invalid_argument("there are no tokens");
    if (!cache->fits(c)) throw std::invalid_argument("the cache belongs to another model");
    if (ids.size() > cache->capacity() - cache->size()) throw std::invalid_argument("the text does not fit into the cache");
    for (size_t j = 0; j < i; ++j)
      if (parts[j].cache == cache) throw std::invalid_argument("two texts share a cache");
    for (const int32_t id : ids)
      if (id < 0 || size_t(id) >= c.vocab) throw std::invalid_argument("token " + std::to_string(id) + " is not in the vocabulary");
    count += ids.size();
  }
  for (const Part& p : parts)
    if (!p.cache->reserve(p.ids.size())) throw std::runtime_error("there is no memory left for the cache");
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
  return x;
}

std::vector<float> Model::forward(std::span<const Part> parts) const {
  std::vector<float> x = hidden_states(parts);
  const size_t n = config_.hidden;
  size_t rows = 0, end = 0;
  for (const Part& p : parts) {  // the last token of each text moves to the front
    end += p.ids.size();
    if (p.wants_logits) std::copy_n(&x[(end - 1) * n], n, &x[rows++ * n]);
  }
  std::vector<float> out(rows * config_.vocab);
  (output_.empty() ? embeddings_ : output_).multiply(x.data(), rows, out.data(), pool_);
  return out;
}

std::vector<float> Model::next_logits(std::span<const int32_t> ids, Cache& cache) const {
  const Part part{ids, &cache};
  return forward({&part, 1});
}

std::vector<float> Model::all_logits(std::span<const int32_t> ids, Cache& cache) const {
  const Part part{ids, &cache};
  const std::vector<float> x = hidden_states({&part, 1});
  std::vector<float> out(ids.size() * config_.vocab);
  (output_.empty() ? embeddings_ : output_).multiply(x.data(), ids.size(), out.data(), pool_);
  return out;
}

}  // namespace engine
