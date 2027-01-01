#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "thread_pool.h"

namespace engine {

enum class Format { kF32, kQ8, kQ4 };
std::optional<Format> format_from(std::string_view name);  // f32, q8 or q4

// A matrix of weights. In the small formats every 32 numbers of a row share one scale,
// and each number is a whole number of 8 or 4 bits.
class Matrix {
 public:
  Matrix() = default;
  Matrix(std::vector<float> numbers, size_t rows, size_t cols, Format format, ThreadPool& pool);

  size_t rows() const { return rows_; }
  size_t cols() const { return cols_; }
  size_t bytes() const { return floats_.size() * sizeof(float) + scales_.size() * sizeof(float) + packed_.size(); }
  bool empty() const { return rows_ == 0; }

  void copy_row(size_t row, float* out) const;
  // For each of `count` vectors in x: out = M x. The number of threads never changes the result.
  void multiply(const float* x, size_t count, float* out, ThreadPool& pool) const;

 private:
  size_t rows_ = 0, cols_ = 0, blocks_ = 0;  // blocks_ in one row
  Format format_ = Format::kF32;
  std::vector<float> floats_, scales_;
  std::vector<uint8_t> packed_;
};

}  // namespace engine
