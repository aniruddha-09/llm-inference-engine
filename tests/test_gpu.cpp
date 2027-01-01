#include <algorithm>
#include <chrono>
#include <cstdio>

#include "cpu_model.h"
#include "fake_gpu.h"
#include "scheduler.h"
#include "test.h"
#ifdef ENGINE_CUDA
#include "cuda.h"
#endif

using namespace engine;

namespace {

ThreadPool pool(2);

#ifdef ENGINE_CUDA
bool card() {
  static const bool found = [] {
    std::puts(cuda_found() ? "these tests also run on the graphics card" : "there is no graphics card, so only the copy of one is tested");
    return cuda_found();
  }();
  return found;
}
#endif

// Every test runs on the copy, and on a real card if there is one.
template <class F>
void on_each(const char* name, Format format, const F& f) {
  const std::string dir = std::string(TEST_DATA) + name;
  f(FakeGpuModel(dir, format, pool));
#ifdef ENGINE_CUDA
  if (card()) f(*cuda_model(dir, format, pool));
#endif
}

std::vector<int32_t> text(int seed, size_t n) {
  std::vector<int32_t> ids;
  for (size_t i = 0; i < n; ++i) ids.push_back(static_cast<int32_t>((size_t(seed) * 131 + i * i * 7 + i * 29) % 320));
  return ids;
}

std::vector<float> read(const Model& model, const std::vector<int32_t>& ids) {
  Cache cache(model, ids.size());
  return model.all_logits(ids, cache);
}

float difference(const std::vector<float>& a, const std::vector<float>& b) {
  CHECK(a.size() == b.size());
  float most = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    CHECK(std::isfinite(a[i]));
    most = std::max(most, std::abs(a[i] - b[i]));
  }
  return most;
}

}  // namespace

TEST("gpu: every kind of weights multiplies correctly") {
  constexpr size_t kRows = 70, kCols = 300;
  std::vector<float> numbers(kRows * kCols);
  for (size_t i = 0; i < numbers.size(); ++i) numbers[i] = static_cast<float>(int(i * 7919 % 513) - 256) / 256;  // BF16 holds them
  for (const auto& [format, odd] : {std::pair{Format::kF32, false}, {Format::kF32, true}, {Format::kQ8, false}, {Format::kQ4, false}}) {
    std::vector<float> w = numbers;
    if (odd) w[5] = 0.1f;
    const gpu::Woven woven = gpu::weave(w, kRows, kCols, format, pool);
    CHECK((woven.kind == gpu::Kind::kBF16) == (format == Format::kF32 && !odd));
    const Matrix same(w, kRows, kCols, format, pool);  // to see what the small numbers stand for
    const size_t width = gpu::padded(kCols);
    std::vector<gpu::Four> x(8 * width / 4);
    float* in = x[0].v;
    for (size_t t = 0; t < 8; ++t)
      for (size_t i = 0; i < kCols; ++i) in[t * width + i] = std::sin(static_cast<float>(t * 1000 + i));
    std::vector<float> y(8 * woven.rows, 1), one(woven.rows);
    const gpu::Weights weights{woven.words.data(), woven.scales.empty() ? nullptr : woven.scales.data(), woven.rows, woven.blocks};
    const auto go = [&]<gpu::Kind K>() {
      FakeGpu().run(woven.rows / 32, gpu::Multiply<K, 8>{weights, in, nullptr, y.data(), uint32_t(width)});
      const uint32_t which = 6;
      FakeGpu().run(woven.rows / 32, gpu::Multiply<K, 1>{weights, in, &which, one.data(), uint32_t(width)});
    };
    if (woven.kind == gpu::Kind::kF32) go.operator()<gpu::Kind::kF32>();
    if (woven.kind == gpu::Kind::kBF16) go.operator()<gpu::Kind::kBF16>();
    if (woven.kind == gpu::Kind::kQ8) go.operator()<gpu::Kind::kQ8>();
    if (woven.kind == gpu::Kind::kQ4) go.operator()<gpu::Kind::kQ4>();
    CHECK(std::equal(one.begin(), one.end(), y.begin() + std::ptrdiff_t(6 * woven.rows)));
    for (size_t t = 0; t < 8; ++t)
      for (size_t r = 0; r < woven.rows; ++r) {
        std::vector<float> row(kCols);
        double want = 0;
        if (r < kRows) same.copy_row(r, row.data());
        for (size_t i = 0; i < kCols; ++i) want += double(row[i]) * double(in[t * width + i]);
        CHECK(std::abs(y[t * woven.rows + r] - want) < 1e-4);
      }
  }
}

TEST("gpu: the same scores as the processor") {
  for (const char* name : {"/tiny", "/tiny-untied"}) {
    const CpuModel cpu(std::string(TEST_DATA) + name, Format::kF32, pool);
    const std::vector<float> want = read(cpu, text(1, 60));
    on_each(name, Format::kF32, [&](const Model& m) { CHECK(difference(read(m, text(1, 60)), want) < 2e-4f); });
    // The processor also rounds what it multiplies with, so these are only close. It is 0.77 away itself.
    on_each(name, Format::kQ8, [&](const Model& m) { CHECK(difference(read(m, text(1, 60)), want) < 0.8f); });
  }
}

TEST("gpu: nothing depends on the order of the threads") {
  for (const Format f : {Format::kF32, Format::kQ4}) {
    const FakeGpuModel model(TEST_DATA "/tiny", f, pool);
    const std::vector<float> want = read(model, text(3, 40));
    FakeGpu::backwards = true;
    const std::vector<float> got = read(model, text(3, 40));
    FakeGpu::backwards = false;
    CHECK(got == want);
  }
}

TEST("gpu: a text gets the same scores however it is read") {
  on_each("/tiny", Format::kQ8, [&](const Model& model) {
    BlockPool blocks(model, 40);
    std::vector<std::vector<float>> want;
    for (int i = 0; i < 6; ++i) want.push_back(read(model, text(i, 50)));
    std::vector<std::unique_ptr<Cache>> caches;
    std::vector<std::vector<int32_t>> texts;
    for (int i = 0; i < 6; ++i) { caches.push_back(std::make_unique<Cache>(blocks, 64)); texts.push_back(text(i, 50)); }
    for (size_t round = 0; std::any_of(caches.begin(), caches.end(), [](const auto& c) { return c->size() < 50; }); ++round) {
      std::vector<Model::Part> parts;
      std::vector<const float*> rows;
      for (size_t i = 0; i < 6; ++i) {
        const size_t at = caches[i]->size(), n = std::min<size_t>(50 - at, 1 + (i * 5 + round * 3) % 11);
        if (n == 0 || (i + round) % 4 == 3) continue;
        const size_t scores = (i + round) % (n + 1);
        parts.push_back({std::span(texts[i]).subspan(at, n), caches[i].get(), scores});
        for (size_t s = n - scores; s < n; ++s) rows.push_back(&want[i][(at + s) * 320]);
      }
      if (parts.empty()) continue;
      const std::vector<float> got = model.forward(parts);
      CHECK(got.size() == rows.size() * 320);
      for (size_t r = 0; r < rows.size(); ++r) CHECK(std::equal(rows[r], rows[r] + 320, got.begin() + std::ptrdiff_t(r * 320)));
    }
  });
}

TEST("gpu: answers with shared memory, too little memory and guesses stay the same") {
  on_each("/tiny", Format::kQ8, [&](const Model& model) {
    std::vector<std::vector<int32_t>> first;
    for (const auto& limits : {Scheduler::Limits{64, 1, 100, 40, false, 0}, Scheduler::Limits{64, 5, 100, 40, true, 8}, Scheduler::Limits{64, 5, 100, 7, true, 8}}) {
      Scheduler s(model, pool, limits);
      std::vector<std::shared_ptr<Job>> jobs;
      for (int i = 0; i < 12; ++i) {
        std::vector<int32_t> ids = text(i % 2, 18);
        ids.push_back(i);
        ids.insert(ids.end(), ids.begin() + 4, ids.begin() + 10);
        Generation g;
        g.prompt = ids;
        g.max_tokens = 30;
        g.sampling.temperature = i % 3 ? 0.0f : 0.1f;
        g.sampling.seed = static_cast<uint64_t>(i);
        jobs.push_back(s.submit(g));
      }
      std::vector<std::vector<int32_t>> answers;
      for (const auto& j : jobs) {
        answers.emplace_back();
        for (;;) {
          const Job::Next n = j->next(std::chrono::seconds(20));
          CHECK(n.token || n.end);
          if (n.end) { CHECK(*n.end != Job::End::kFailed); break; }
          answers.back().push_back(*n.token);
        }
      }
      if (first.empty()) first = answers;
      CHECK(answers == first);
      if (limits.guesses) CHECK(s.stats().guesses_right > 0 && s.stats().prompt_tokens_saved > 0);
      if (limits.blocks == 7) CHECK(s.stats().stepped_back > 0);
    }
  });
}
