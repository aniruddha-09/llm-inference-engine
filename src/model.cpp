#include "model.h"

#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "json.h"
#include "mapped_file.h"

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

ModelFile::ModelFile(const std::string& dir)
    : file_(!std::filesystem::exists(dir + "/model.safetensors") && std::filesystem::exists(dir + "/model.safetensors.index.json")
                ? throw std::runtime_error(dir + ": models in several files are not supported yet") : dir + "/model.safetensors") {}

std::vector<float> ModelFile::load(const std::string& name, const std::vector<size_t>& shape) const {
  return file_.get(name, std::vector<int64_t>(shape.begin(), shape.end())).to_float();
}

std::vector<float> rope_turns(const Config& c) {
  const size_t half = c.head_dim / 2;
  std::vector<float> out(c.max_positions * c.head_dim);
  for (size_t i = 0; i < half; ++i) {
    const float frequency = static_cast<float>(std::pow(c.rope_theta, -static_cast<double>(2 * i) / static_cast<double>(c.head_dim)));
    for (size_t p = 0; p < c.max_positions; ++p) {
      const float angle = static_cast<float>(p) * frequency;
      out[p * c.head_dim + i] = std::cos(angle);
      out[p * c.head_dim + half + i] = std::sin(angle);
    }
  }
  return out;
}

size_t Model::prepare(std::span<const Part> parts) const {
  size_t count = 0;
  for (size_t i = 0; i < parts.size(); ++i) {  // everything is checked before anything is changed
    const auto& [ids, cache, scores] = parts[i];
    if (ids.empty()) throw std::invalid_argument("there are no tokens");
    if (scores > ids.size()) throw std::invalid_argument("there are fewer tokens than scores");
    if (!cache->belongs_to(*this)) throw std::invalid_argument("the cache belongs to another model");
    if (ids.size() > cache->capacity() - cache->size()) throw std::invalid_argument("the text does not fit into the cache");
    for (size_t j = 0; j < i; ++j)
      if (parts[j].cache == cache) throw std::invalid_argument("two texts share a cache");
    for (const int32_t id : ids)
      if (id < 0 || size_t(id) >= config_.vocab) throw std::invalid_argument("token " + std::to_string(id) + " is not in the vocabulary");
    count += ids.size();
  }
  for (const Part& p : parts)
    if (!p.cache->reserve(p.ids.size())) throw std::runtime_error("there is no memory left for the cache");
  return count;
}

std::vector<float> Model::next_logits(std::span<const int32_t> ids, Cache& cache) const {
  const Part part{ids, &cache};
  return forward({&part, 1});
}

std::vector<float> Model::all_logits(std::span<const int32_t> ids, Cache& cache) const {
  const Part part{ids, &cache, ids.size()};
  return forward({&part, 1});
}

}  // namespace engine
