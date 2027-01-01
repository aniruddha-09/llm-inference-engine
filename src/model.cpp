#include "model.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "json.h"
#include "mapped_file.h"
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
    read_stop_ids(Json::parse(more.text()), c.stop_ids);
  }
  return c;
}

Model::Model(const std::string& dir) : config_(Config::load(dir)) {
  const Config& c = config_;
  if (!std::filesystem::exists(dir + "/model.safetensors") && std::filesystem::exists(dir + "/model.safetensors.index.json"))
    throw std::runtime_error(dir + ": models in several files are not supported yet");
  const SafeTensors file(dir + "/model.safetensors");
  const auto load = [&](const std::string& name, const std::vector<size_t>& shape) {
    return file.get(name, std::vector<int64_t>(shape.begin(), shape.end())).to_float();
  };
  const size_t q = c.heads * c.head_dim, kv = c.kv_heads * c.head_dim;
  embeddings_ = load("model.embed_tokens.weight", {c.vocab, c.hidden});
  norm_ = load("model.norm.weight", {c.hidden});
  if (!c.tied_embeddings) output_ = load("lm_head.weight", {c.vocab, c.hidden});
  for (size_t i = 0; i < c.layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".", a = p + "self_attn.", m = p + "mlp.";
    layers_.push_back({
        .attention_norm = load(p + "input_layernorm.weight", {c.hidden}),
        .q = load(a + "q_proj.weight", {q, c.hidden}),
        .k = load(a + "k_proj.weight", {kv, c.hidden}),
        .v = load(a + "v_proj.weight", {kv, c.hidden}),
        .o = load(a + "o_proj.weight", {c.hidden, q}),
        .q_norm = load(a + "q_norm.weight", {c.head_dim}),
        .k_norm = load(a + "k_norm.weight", {c.head_dim}),
        .mlp_norm = load(p + "post_attention_layernorm.weight", {c.hidden}),
        .gate = load(m + "gate_proj.weight", {c.intermediate, c.hidden}),
        .up = load(m + "up_proj.weight", {c.intermediate, c.hidden}),
        .down = load(m + "down_proj.weight", {c.hidden, c.intermediate}),
    });
  }
  for (size_t i = 0; i < c.head_dim; i += 2)
    frequencies_.push_back(static_cast<float>(std::pow(c.rope_theta, -static_cast<double>(i) / static_cast<double>(c.head_dim))));
}

// Turns pairs of numbers by an angle that grows with the position. That is how
// attention knows how far apart two tokens are.
void Model::rotate(std::span<float> head, size_t position) const {
  const size_t half = head.size() / 2;
  for (size_t i = 0; i < half; ++i) {
    const float angle = static_cast<float>(position) * frequencies_[i], c = std::cos(angle), s = std::sin(angle);
    const float a = head[i], b = head[i + half];
    head[i] = a * c - b * s;
    head[i + half] = b * c + a * s;
  }
}

void Model::attention(size_t index, std::vector<float>& x, size_t count, Cache& cache) const {
  const Config& c = config_;
  const Layer& layer = layers_[index];
  const size_t d = c.head_dim, qn = c.heads * d, kn = c.kv_heads * d, share = c.heads / c.kv_heads, past = cache.size();
  std::vector<float> h = x, q(count * qn), k(count * kn), v(count * kn), joined(count * qn), scores(past + count);
  for (size_t t = 0; t < count; ++t) rms_norm({&h[t * c.hidden], c.hidden}, layer.attention_norm, c.norm_eps);
  matmul(layer.q.data(), qn, c.hidden, h.data(), count, q.data());
  matmul(layer.k.data(), kn, c.hidden, h.data(), count, k.data());
  matmul(layer.v.data(), kn, c.hidden, h.data(), count, v.data());
  const auto prepare = [&](std::vector<float>& m, size_t heads, const std::vector<float>& norm) {
    for (size_t i = 0; i < count * heads; ++i) {
      const std::span<float> head(&m[i * d], d);
      rms_norm(head, norm, c.norm_eps);
      rotate(head, past + i / heads);
    }
  };
  prepare(q, c.heads, layer.q_norm);
  prepare(k, c.kv_heads, layer.k_norm);
  for (size_t t = 0; t < count; ++t)
    for (size_t i = 0; i < c.kv_heads; ++i) {
      std::copy_n(&k[t * kn + i * d], d, cache.keys(index, i, past + t));
      std::copy_n(&v[t * kn + i * d], d, cache.values(index, i, past + t));
    }

  const float scale = 1.0f / std::sqrt(static_cast<float>(d));
  for (size_t i = 0; i < c.heads; ++i) {
    const float *keys = cache.keys(index, i / share, 0), *values = cache.values(index, i / share, 0);  // several query heads look at the same ones
    for (size_t t = 0; t < count; ++t) {
      const float* query = &q[t * qn + i * d];
      float* out = &joined[t * qn + i * d];
      const size_t seen = past + t + 1;  // itself and everything before it
      for (size_t s = 0; s < seen; ++s) scores[s] = dot(query, keys + s * d, d) * scale;
      softmax({scores.data(), seen});
      for (size_t s = 0; s < seen; ++s)
        for (size_t j = 0; j < d; ++j) out[j] += scores[s] * values[s * d + j];
    }
  }
  matmul(layer.o.data(), c.hidden, qn, joined.data(), count, h.data());
  for (size_t i = 0; i < x.size(); ++i) x[i] += h[i];
}

void Model::feed_forward(const Layer& layer, std::vector<float>& x, size_t count) const {
  const Config& c = config_;
  std::vector<float> h = x, gate(count * c.intermediate), up(count * c.intermediate);
  for (size_t t = 0; t < count; ++t) rms_norm({&h[t * c.hidden], c.hidden}, layer.mlp_norm, c.norm_eps);
  matmul(layer.gate.data(), c.intermediate, c.hidden, h.data(), count, gate.data());
  matmul(layer.up.data(), c.intermediate, c.hidden, h.data(), count, up.data());
  for (size_t i = 0; i < up.size(); ++i) up[i] *= gate[i] / (1.0f + std::exp(-gate[i]));
  matmul(layer.down.data(), c.hidden, c.intermediate, up.data(), count, h.data());
  for (size_t i = 0; i < x.size(); ++i) x[i] += h[i];
}

std::vector<float> Model::hidden_states(std::span<const int32_t> ids, Cache& cache) const {
  const Config& c = config_;
  if (ids.empty()) throw std::invalid_argument("there are no tokens");
  if (!cache.fits(c)) throw std::invalid_argument("the cache belongs to another model");
  if (ids.size() > cache.capacity() - cache.size()) throw std::invalid_argument("the text does not fit into the cache");
  std::vector<float> x;
  x.reserve(ids.size() * c.hidden);
  for (const int32_t id : ids) {
    if (id < 0 || size_t(id) >= c.vocab) throw std::invalid_argument("token " + std::to_string(id) + " is not in the vocabulary");
    const auto row = embeddings_.begin() + static_cast<std::ptrdiff_t>(size_t(id) * c.hidden);
    x.insert(x.end(), row, row + static_cast<std::ptrdiff_t>(c.hidden));
  }
  for (size_t i = 0; i < c.layers; ++i) {
    attention(i, x, ids.size(), cache);
    feed_forward(layers_[i], x, ids.size());
  }
  cache.size_ += ids.size();
  for (size_t t = 0; t < ids.size(); ++t) rms_norm({&x[t * c.hidden], c.hidden}, norm_, c.norm_eps);
  return x;
}

std::vector<float> Model::next_logits(std::span<const int32_t> ids, Cache& cache) const {
  const std::vector<float> x = hidden_states(ids, cache);
  std::vector<float> out(config_.vocab);
  matmul((output_.empty() ? embeddings_ : output_).data(), config_.vocab, config_.hidden, &x[(ids.size() - 1) * config_.hidden], 1, out.data());
  return out;
}

std::vector<float> Model::all_logits(std::span<const int32_t> ids, Cache& cache) const {
  const std::vector<float> x = hidden_states(ids, cache);
  std::vector<float> out(ids.size() * config_.vocab);
  matmul((output_.empty() ? embeddings_ : output_).data(), config_.vocab, config_.hidden, x.data(), ids.size(), out.data());
  return out;
}

}  // namespace engine
