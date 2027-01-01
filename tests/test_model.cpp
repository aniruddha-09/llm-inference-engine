#include <algorithm>

#include "json.h"
#include "mapped_file.h"
#include "model.h"
#include "ops.h"
#include "test.h"

using namespace engine;

TEST("ops: dot, matmul, softmax") {
  std::vector<float> a(37), b(37);
  float want = 0;
  for (size_t i = 0; i < a.size(); ++i) { a[i] = float(i); b[i] = 2; want += float(i) * 2; }
  CHECK(dot(a.data(), b.data(), a.size()) == want);
  const float w[] = {1, 2, 3, 4, 5, 6}, x[] = {1, 0, 1, 0, 1, 0};
  float out[4];
  matmul(w, 2, 3, x, 2, out);
  CHECK(out[0] == 4 && out[1] == 10 && out[2] == 2 && out[3] == 5);
  std::vector<float> p = {1000, 1000, -1000};
  softmax(p);
  CHECK(p[0] == 0.5f && p[1] == 0.5f && p[2] == 0);
}

// A tiny model with random weights, and what the reference computes with it.
TEST("model: the same scores as the reference") {
  for (const char* name : {"/tiny", "/tiny-untied"}) {
    const std::string dir = std::string(TEST_DATA) + name;
    const Model model(dir);
    const MappedFile file(dir + "/expected.json");
    const Json expected = Json::parse(file.text());
    std::vector<int32_t> ids;
    for (const Json& id : expected["ids"].array()) ids.push_back(static_cast<int32_t>(id.integer()));
    const std::vector<float> got = model.all_logits(ids);
    const auto& want = expected["logits"].array();
    CHECK(got.size() == want.size());
    double worst = 0;
    for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::abs(got[i] - want[i].number()));
    if (!(worst < 2e-5)) fail_test(__FILE__, __LINE__, dir + " is off by " + std::to_string(worst));

    const std::vector<float> last = model.next_logits(ids);
    CHECK(std::equal(last.begin(), last.end(), got.end() - std::ptrdiff_t(last.size())));
  }
}

TEST("model: a later token changes nothing before it") {
  const Model model(TEST_DATA "/tiny");
  const std::vector<float> a = model.all_logits(std::vector<int32_t>{1, 2, 3, 4}), b = model.all_logits(std::vector<int32_t>{1, 2, 3, 9});
  const auto three = std::ptrdiff_t(3 * model.config().vocab);
  CHECK(std::equal(a.begin(), a.begin() + three, b.begin()));
  CHECK(!std::equal(a.begin() + three, a.end(), b.begin() + three));
}

TEST("model: impossible input is refused") {
  const Model model(TEST_DATA "/tiny");
  CHECK_THROWS(model.next_logits(std::vector<int32_t>{}));
  CHECK_THROWS(model.next_logits(std::vector<int32_t>{-1}));
  CHECK_THROWS(model.next_logits(std::vector<int32_t>{int32_t(model.config().vocab)}));
  CHECK_THROWS(model.next_logits(std::vector<int32_t>(model.config().max_positions + 1, 1)));
}
