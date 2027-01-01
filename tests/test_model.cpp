#include <algorithm>
#include <memory>

#include "json.h"
#include "mapped_file.h"
#include "model.h"
#include "ops.h"
#include "test.h"

using namespace engine;

namespace {

ThreadPool pool(3);

std::vector<float> read(const Model& model, const std::vector<int32_t>& ids) {
  Cache cache(model.config(), ids.size());
  return model.all_logits(ids, cache);
}

}  // namespace

TEST("ops: softmax") {
  std::vector<float> p = {1000, 1000, -1000};
  softmax(p);
  CHECK(p[0] == 0.5f && p[1] == 0.5f && p[2] == 0);
}

// A tiny model with random weights, and what the reference computes with it.
TEST("model: the same scores as the reference") {
  for (const char* name : {"/tiny", "/tiny-untied"}) {
    const std::string dir = std::string(TEST_DATA) + name;
    const Model model(dir, Format::kF32, pool);
    const MappedFile file(dir + "/expected.json");
    const Json expected = Json::parse(file.text());
    std::vector<int32_t> ids;
    for (const Json& id : expected["ids"].array()) ids.push_back(static_cast<int32_t>(id.integer()));
    const std::vector<float> got = read(model, ids);
    const auto& want = expected["logits"].array();
    CHECK(got.size() == want.size());
    double worst = 0;
    for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::abs(got[i] - want[i].number()));
    if (!(worst < 2e-5)) fail_test(__FILE__, __LINE__, dir + " is off by " + std::to_string(worst));

    Cache cache(model.config(), ids.size());
    const std::vector<float> last = model.next_logits(ids, cache);
    CHECK(std::equal(last.begin(), last.end(), got.end() - std::ptrdiff_t(last.size())));
  }
}

TEST("model: a later token changes nothing before it") {
  const Model model(TEST_DATA "/tiny", Format::kF32, pool);
  const std::vector<float> a = read(model, {1, 2, 3, 4}), b = read(model, {1, 2, 3, 9});
  const auto three = std::ptrdiff_t(3 * model.config().vocab);
  CHECK(std::equal(a.begin(), a.begin() + three, b.begin()));
  CHECK(!std::equal(a.begin() + three, a.end(), b.begin() + three));
}

TEST("cache: the same scores, however the text is cut up") {
  for (const Format format : {Format::kF32, Format::kQ8, Format::kQ4}) {
    const Model model(TEST_DATA "/tiny", format, pool);
    const std::vector<int32_t> ids = {5, 300, 17, 17, 42, 9, 128, 77, 5, 5, 201, 3};
    const std::vector<float> whole = read(model, ids);
    for (const std::vector<size_t>& cuts : std::vector<std::vector<size_t>>{{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, {7, 5}, {1, 11}, {4, 1, 1, 6}}) {
      Cache cache(model.config(), 20);
      std::vector<float> got;
      for (const size_t n : cuts) {
        const std::vector<float> part = model.all_logits(std::span(ids).subspan(cache.size(), n), cache);
        got.insert(got.end(), part.begin(), part.end());
      }
      CHECK(cache.size() == ids.size());
      CHECK(got == whole);  // to the last bit
    }
  }
}

TEST("cache: what was forgotten leaves no trace") {
  const Model model(TEST_DATA "/tiny", Format::kF32, pool);
  Cache cache(model.config(), 8);
  (void)model.all_logits(std::vector<int32_t>{1, 2, 3, 50, 60, 70}, cache);
  cache.truncate(3);
  const std::vector<float> got = model.next_logits(std::vector<int32_t>{4}, cache), want = read(model, {1, 2, 3, 4});
  CHECK(std::equal(got.begin(), got.end(), want.end() - std::ptrdiff_t(got.size())));
  CHECK_THROWS(cache.truncate(5));
}

TEST("cache: two texts do not touch each other") {
  const Model model(TEST_DATA "/tiny", Format::kF32, pool);
  Cache a(model.config(), 4), b(model.config(), 6);
  std::vector<float> from_a, from_b;
  for (const int32_t id : {1, 2, 3, 4}) {
    from_a = model.next_logits(std::vector<int32_t>{id}, a);
    from_b = model.next_logits(std::vector<int32_t>{id + 100}, b);
  }
  Cache c(model.config(), 4), d(model.config(), 4);
  CHECK(from_a == model.next_logits(std::vector<int32_t>{1, 2, 3, 4}, c));
  CHECK(from_b == model.next_logits(std::vector<int32_t>{101, 102, 103, 104}, d));
}

TEST("model: texts that are read together do not change each other") {
  for (const Format format : {Format::kF32, Format::kQ8, Format::kQ4}) {
    const Model model(TEST_DATA "/tiny", format, pool);
    const std::vector<std::vector<int32_t>> texts = {{5, 300, 17, 17, 42}, {9}, {128, 77, 5, 5, 201, 3, 8, 8}, {1, 2}};
    std::vector<std::unique_ptr<Cache>> caches;
    std::vector<std::vector<float>> got(texts.size());
    for (size_t i = 0; i < texts.size(); ++i) caches.push_back(std::make_unique<Cache>(model.config(), 10 + i));
    for (size_t step = 0; step < 8; ++step) {  // each goes at its own speed
      std::vector<Model::Part> parts;
      std::vector<size_t> who;
      for (size_t i = 0; i < texts.size(); ++i) {
        const size_t at = caches[i]->size(), n = std::min(i % 3 + 1, texts[i].size() - at);
        if (n == 0) continue;
        const bool last = at + n == texts[i].size();
        parts.push_back({std::span(texts[i]).subspan(at, n), caches[i].get(), last});
        if (last) who.push_back(i);
      }
      if (parts.empty()) break;
      const std::vector<float> rows = model.forward(parts);
      const size_t vocab = model.config().vocab;
      CHECK(rows.size() == who.size() * vocab);
      for (size_t r = 0; r < who.size(); ++r) got[who[r]].assign(rows.begin() + std::ptrdiff_t(r * vocab), rows.begin() + std::ptrdiff_t((r + 1) * vocab));
    }
    for (size_t i = 0; i < texts.size(); ++i) {
      Cache cache(model.config(), 10);
      CHECK(got[i] == model.next_logits(texts[i], cache));  // to the last bit
    }
    const Model::Part twice[] = {{texts[1], caches[0].get()}, {texts[1], caches[0].get()}};
    CHECK_THROWS(model.forward(twice));
  }
}

TEST("model: impossible input is refused, and the cache stays as it was") {
  const Model model(TEST_DATA "/tiny", Format::kF32, pool);
  Cache cache(model.config(), 4);
  (void)model.next_logits(std::vector<int32_t>{1, 2}, cache);
  for (const std::vector<int32_t>& bad : std::vector<std::vector<int32_t>>{{}, {-1}, {3, int32_t(model.config().vocab)}, {1, 2, 3}}) CHECK_THROWS(model.next_logits(bad, cache));
  CHECK(cache.size() == 2);
  CHECK(model.next_logits(std::vector<int32_t>{3, 4}, cache).size() == model.config().vocab);
  CHECK_THROWS(Cache(model.config(), 0));
  CHECK_THROWS(Cache(model.config(), model.config().max_positions + 1));
  Config other = model.config();
  other.layers = 1;
  Cache wrong(other, 4);
  CHECK_THROWS(model.next_logits(std::vector<int32_t>{1}, wrong));
}

TEST("model: the number of threads changes nothing") {
  const std::vector<int32_t> ids = {5, 300, 17, 17, 42, 9, 128, 77};
  ThreadPool one(1), many(7);
  for (const Format format : {Format::kF32, Format::kQ8, Format::kQ4}) CHECK(read(Model(TEST_DATA "/tiny", format, one), ids) == read(Model(TEST_DATA "/tiny", format, many), ids));
}

TEST("model: smaller weights stay close") {
  const std::vector<int32_t> ids = {5, 300, 17, 17, 42, 9, 128, 77};
  const Model full(TEST_DATA "/tiny", Format::kF32, pool), q8(TEST_DATA "/tiny", Format::kQ8, pool), q4(TEST_DATA "/tiny", Format::kQ4, pool);
  const auto off = [&](const Model& m) {
    const std::vector<float> a = read(full, ids), b = read(m, ids);
    double wrong = 0, all = 0;
    for (size_t i = 0; i < a.size(); ++i) { wrong += (a[i] - b[i]) * (a[i] - b[i]); all += a[i] * a[i]; }
    return std::sqrt(wrong / all);
  };
  // Random weights make errors grow much more than trained ones. tools/quality.py measures a real model.
  CHECK(off(q8) > 0 && off(q8) < 0.06);
  CHECK(off(q4) > off(q8) && off(q4) < 0.6);
  CHECK(q8.bytes() < full.bytes() && q4.bytes() < q8.bytes());
}
