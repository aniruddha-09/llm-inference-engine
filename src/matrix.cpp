#include "matrix.h"

#include <algorithm>
#include <stdexcept>

#include "kernels.h"

namespace engine {

std::optional<Format> format_from(std::string_view name) {
  if (name == "f32") return Format::kF32;
  if (name == "q8") return Format::kQ8;
  if (name == "q4") return Format::kQ4;
  return std::nullopt;
}

Matrix::Matrix(std::vector<float> numbers, size_t rows, size_t cols, Format format, ThreadPool& pool) : rows_(rows), cols_(cols), blocks_((cols + kBlock - 1) / kBlock), format_(format) {
  if (numbers.size() != rows * cols) throw std::invalid_argument("the matrix has another size");
  if (format == Format::kF32) { floats_ = std::move(numbers); return; }
  const size_t block_bytes = format == Format::kQ8 ? kBlock : kBlock / 2;
  scales_.resize(rows * blocks_);
  packed_.resize(rows * blocks_ * block_bytes);
  pool.run(rows, [&](size_t from, size_t to) {
    for (size_t b = from * blocks_; b < to * blocks_; ++b) {
      float block[kBlock] = {};  // the end of a row is filled up with zeros
      const size_t row = b / blocks_, col = b % blocks_ * kBlock;
      std::copy_n(&numbers[row * cols_ + col], std::min(kBlock, cols_ - col), block);
      uint8_t* out = &packed_[b * block_bytes];
      scales_[b] = format_ == Format::kQ8 ? pack_q8(block, reinterpret_cast<int8_t*>(out)) : pack_q4(block, out);
    }
  });
}

void Matrix::copy_row(size_t row, float* out) const {
  if (format_ == Format::kF32) { std::copy_n(&floats_[row * cols_], cols_, out); return; }
  for (size_t i = 0; i < cols_; ++i) {
    const size_t b = row * blocks_ + i / kBlock, at = i % kBlock;
    const int q = format_ == Format::kQ8 ? static_cast<int8_t>(packed_[b * kBlock + at]) : q4_at(&packed_[b * kBlock / 2], at);
    out[i] = scales_[b] * static_cast<float>(q);
  }
}

void Matrix::multiply(const float* x, size_t count, float* out, ThreadPool& pool) const {
  // In every format a row is used for all vectors before the next one is fetched from memory.
  if (format_ == Format::kF32) {
    pool.run(rows_, [&](size_t from, size_t to) {
      for (size_t r = from; r < to; ++r)
        for (size_t t = 0; t < count; ++t) out[t * rows_ + r] = dot(&floats_[r * cols_], x + t * cols_, cols_);
    });
    return;
  }
  std::vector<int8_t> q(count * blocks_ * kBlock);
  std::vector<float> scales(count * blocks_);
  pool.run(count, [&](size_t from, size_t to) {
    for (size_t t = from; t < to; ++t)
      for (size_t b = 0; b < blocks_; ++b) {
        float block[kBlock] = {};
        std::copy_n(x + t * cols_ + b * kBlock, std::min(kBlock, cols_ - b * kBlock), block);
        scales[t * blocks_ + b] = pack_q8(block, &q[(t * blocks_ + b) * kBlock]);
      }
  });
  const auto kernel = format_ == Format::kQ8 ? dot_q8 : dot_q4;
  const size_t row_bytes = blocks_ * (format_ == Format::kQ8 ? kBlock : kBlock / 2);
  pool.run(rows_, [&](size_t from, size_t to) {
    for (size_t r = from; r < to; ++r)
      for (size_t t = 0; t < count; ++t) out[t * rows_ + r] = kernel(&packed_[r * row_bytes], &scales_[r * blocks_], &q[t * blocks_ * kBlock], &scales[t * blocks_], blocks_);
  });
}

}  // namespace engine
