#pragma once
#include <cstddef>
#include <span>

namespace engine {

float dot(const float* a, const float* b, size_t n);

// For each of `count` vectors in x: out = W x. W has `rows` rows of `cols` numbers.
void matmul(const float* w, size_t rows, size_t cols, const float* x, size_t count, float* out);

// Divides by the root of the mean square, then scales each number by its weight.
void rms_norm(std::span<float> x, std::span<const float> weight, float eps);

void softmax(std::span<float> x);

}  // namespace engine
