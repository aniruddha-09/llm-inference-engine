#include <algorithm>
#include <atomic>
#include <numeric>
#include <random>

#include "kernels.h"
#include "matrix.h"
#include "test.h"

using namespace engine;

namespace {

std::vector<float> random_numbers(size_t n, unsigned seed) {
  std::mt19937 r(seed);
  std::normal_distribution<float> d;
  std::vector<float> out(n);
  for (float& v : out) v = d(r);
  return out;
}

bool close(float a, float b, float size) { return std::abs(a - b) <= 1e-5f * size; }

}  // namespace

TEST("threads: every piece is done exactly once") {
  for (const size_t threads : {1, 2, 5}) {
    ThreadPool pool(threads);
    for (const size_t count : {0, 1, 2, 7, 1000})
      for (int again = 0; again < 200; ++again) {
        std::vector<std::atomic<int>> seen(count);
        pool.run(count, [&](size_t from, size_t to) { for (; from < to; ++from) ++seen[from]; });
        CHECK(std::all_of(seen.begin(), seen.end(), [](const auto& n) { return n == 1; }));
      }
  }
  CHECK_THROWS(ThreadPool(0));
}

TEST("threads: two callers take turns") {
  ThreadPool pool(3);
  std::atomic<size_t> sum = 0;
  const auto caller = [&] { for (int i = 0; i < 300; ++i) pool.run(50, [&](size_t from, size_t to) { sum += to - from; }); };
  std::thread other(caller);
  caller();
  other.join();
  CHECK(sum == 30000);
}

TEST("kernels: the fast ones agree with the plain ones") {
  for (const size_t n : {1, 31, 32, 33, 96, 1000}) {
    const auto a = random_numbers(n, 1), b = random_numbers(n, 2);
    CHECK(close(dot(a.data(), b.data(), n), plain::dot(a.data(), b.data(), n), static_cast<float>(n)));
  }
  for (const size_t blocks : {1, 2, 3, 32}) {
    auto a = random_numbers(blocks * kBlock, 3), b = random_numbers(blocks * kBlock, 4);
    for (size_t i = 0; i < kBlock; ++i) { a[i] = i % 2 ? 5.0f : -5.0f; b[i] = 5.0f; }  // as large as it gets
    std::vector<uint8_t> w8(blocks * kBlock), w4(blocks * kBlock / 2);
    std::vector<int8_t> x(blocks * kBlock);
    std::vector<float> s8(blocks), s4(blocks), sx(blocks);
    for (size_t i = 0; i < blocks; ++i) {
      s8[i] = pack_q8(&a[i * kBlock], reinterpret_cast<int8_t*>(&w8[i * kBlock]));
      s4[i] = pack_q4(&a[i * kBlock], &w4[i * kBlock / 2]);
      sx[i] = pack_q8(&b[i * kBlock], &x[i * kBlock]);
    }
    const auto size = static_cast<float>(blocks * kBlock);
    CHECK(close(dot_q8(w8.data(), s8.data(), x.data(), sx.data(), blocks), plain::dot_q8(w8.data(), s8.data(), x.data(), sx.data(), blocks), size));
    CHECK(close(dot_q4(w4.data(), s4.data(), x.data(), sx.data(), blocks), plain::dot_q4(w4.data(), s4.data(), x.data(), sx.data(), blocks), size));
  }
}

TEST("kernels: packed numbers are at most half a step away") {
  const auto in = random_numbers(kBlock, 5);
  int8_t q8[kBlock];
  const float s8 = pack_q8(in.data(), q8);
  for (size_t i = 0; i < kBlock; ++i) CHECK(std::abs(static_cast<float>(q8[i]) * s8 - in[i]) <= 0.5001f * s8);

  float steps[kBlock];  // these fit exactly
  for (size_t i = 0; i < kBlock; ++i) steps[i] = (static_cast<float>(i % 16) - 8.0f) * 0.25f;
  uint8_t q4[kBlock / 2];
  const float s4 = pack_q4(steps, q4);
  for (size_t i = 0; i < kBlock; ++i) CHECK(std::abs(static_cast<float>(q4_at(q4, i)) * s4 - steps[i]) < 1e-6f);

  for (const float small : {0.0f, 1e-44f}) {
    const std::vector<float> none(kBlock, small);
    CHECK(std::abs(pack_q8(none.data(), q8) * static_cast<float>(q8[0])) < 1e-40f);
    CHECK(std::abs(pack_q4(none.data(), q4) * static_cast<float>(q4_at(q4, 0))) < 1e-40f);
  }
}

TEST("matrix: multiply and copy_row in every format") {
  ThreadPool pool(2);
  const size_t rows = 5, cols = 70, count = 3;  // the last block of a row is not full
  const auto m = random_numbers(rows * cols, 6), x = random_numbers(count * cols, 7);
  for (const auto& [format, slack] : {std::pair{Format::kF32, 1e-4f}, {Format::kQ8, 0.3f}, {Format::kQ4, 4.0f}}) {
    const Matrix matrix(m, rows, cols, format, pool);
    std::vector<float> out(rows * count), row(cols);
    matrix.multiply(x.data(), count, out.data(), pool);
    for (size_t t = 0; t < count; ++t)
      for (size_t r = 0; r < rows; ++r) CHECK(std::abs(out[t * rows + r] - plain::dot(&m[r * cols], &x[t * cols], cols)) < slack);
    matrix.copy_row(4, row.data());
    for (size_t i = 0; i < cols; ++i) CHECK(std::abs(row[i] - m[4 * cols + i]) < slack / 10);
  }
  CHECK_THROWS(Matrix(m, rows, cols + 1, Format::kF32, pool));
  CHECK(!format_from("q5"));
}
