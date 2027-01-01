#include <algorithm>
#include <memory>
#include <random>

#include "cache.h"
#include "model.h"
#include "test.h"

using namespace engine;

namespace {

std::vector<int32_t> text(size_t n, int32_t seed) {
  std::vector<int32_t> out;
  for (size_t i = 0; i < n; ++i) out.push_back(int32_t((size_t(seed) * 31 + i * 7) % 320));
  return out;
}

struct Setup {
  ThreadPool threads{2};
  Model model{TEST_DATA "/tiny", Format::kF32, threads};
  std::vector<float> fresh(const std::vector<int32_t>& ids) {
    Cache c(model.config(), ids.size());
    return model.next_logits(ids, c);
  }
  // Reads what is not known yet.
  std::vector<float> read(Cache& c, const std::vector<int32_t>& ids) { return model.next_logits(std::span(ids).subspan(c.size()), c); }
};

}  // namespace

TEST("blocks: a text that begins the same uses the same memory") {
  Setup s;
  BlockPool pool(s.model.config(), 8);
  Cache a(pool), b(pool), c(pool);
  std::vector<int32_t> one = text(40, 1), two = one;
  two[35] = 9;
  (void)s.read(a, one);
  CHECK(pool.available() == 5);
  CHECK(b.borrow(two) == 32);
  CHECK(s.read(b, two) == s.fresh(two));  // to the last bit
  CHECK(pool.available() == 4);
  CHECK(c.borrow(std::span(one).first(32)) == 16);  // one token must be left to read
  CHECK(s.read(c, text(40, 2)).empty() == false);
}

TEST("blocks: what is not used any more stays until its place is needed") {
  Setup s;
  BlockPool pool(s.model.config(), 4);
  const auto one = text(33, 1), two = text(33, 2);
  { Cache a(pool); (void)s.read(a, one); }
  CHECK(pool.available() == 4 && pool.kept() == 2);
  {
    Cache b(pool);
    CHECK(b.borrow(one) == 32 && pool.kept() == 0);
    CHECK(s.read(b, one) == s.fresh(one));
  }
  { Cache c(pool); (void)s.read(c, two); }  // takes the two free ones, and the end of the first text
  Cache d(pool);
  CHECK(d.borrow(one) == 16);
  Cache e(pool);
  CHECK(e.borrow(two) == 32);
}

TEST("blocks: full memory is noticed before anything changes") {
  Setup s;
  BlockPool pool(s.model.config(), 3);
  Cache a(pool), b(pool);
  CHECK(a.reserve(33) && !b.reserve(1) && b.reserve(0));
  CHECK_THROWS(s.model.next_logits(text(5, 1), b));
  CHECK(b.size() == 0);
  CHECK(s.read(a, text(33, 1)) == s.fresh(text(33, 1)));
  a.truncate(0);
  CHECK(b.reserve(48) && !b.reserve(49));
}

TEST("blocks: going back never changes what others use") {
  Setup s;
  BlockPool pool(s.model.config(), 8);
  Cache a(pool), b(pool);
  const auto one = text(40, 1);
  (void)s.read(a, one);
  (void)b.borrow(one);
  a.truncate(20);  // in the middle of a block that b uses too
  auto other = one;
  other.resize(20);
  for (const int32_t id : {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19}) other.push_back(id);
  CHECK(s.read(a, other) == s.fresh(other));
  CHECK(s.read(b, one) == s.fresh(one));
}

TEST("blocks: thousands of random steps") {
  Setup s;
  BlockPool pool(s.model.config(), 9);
  std::mt19937 random(3);
  const auto pick = [&](size_t n) { return size_t(random() % n); };
  std::vector<std::unique_ptr<Cache>> caches;
  std::vector<std::vector<int32_t>> texts(4);
  for (size_t i = 0; i < texts.size(); ++i) caches.push_back(std::make_unique<Cache>(pool));
  for (int step = 0; step < 1500; ++step) {
    const size_t i = pick(texts.size());
    Cache& c = *caches[i];
    if (const size_t what = pick(10); what < 2) {
      c.truncate(0);
      texts[i] = text(1 + pick(50), int32_t(pick(3)));  // only three beginnings, so that much is shared
      (void)c.borrow(texts[i]);
    } else if (what == 2) {
      c.truncate(pick(c.size() + 1));
      texts[i].resize(std::max<size_t>(c.size(), 1));
    } else if (texts[i].size() < 60) {
      texts[i].push_back(int32_t(pick(2)));
    }
    if (texts[i].empty() || texts[i].size() == c.size()) continue;
    if (!c.reserve(texts[i].size() - c.size())) { c.truncate(0); continue; }
    const auto got = s.read(c, texts[i]);
    if (step % 5 == 0) CHECK(got == s.fresh(texts[i]));
  }
  for (auto& c : caches) c->truncate(0);
  CHECK(pool.available() == pool.size());
}
