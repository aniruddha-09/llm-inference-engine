#include "ops.h"

#include <algorithm>
#include <cmath>

namespace engine {

float dot(const float* a, const float* b, size_t n) {
  // Sixteen separate sums let the compiler use wide registers without reordering anything.
  constexpr size_t kLanes = 16;
  float sums[kLanes] = {};
  size_t i = 0;
  for (; i + kLanes <= n; i += kLanes)
    for (size_t j = 0; j < kLanes; ++j) sums[j] += a[i + j] * b[i + j];
  float rest = 0;
  for (; i < n; ++i) rest += a[i] * b[i];
  for (const float s : sums) rest += s;
  return rest;
}

void matmul(const float* w, size_t rows, size_t cols, const float* x, size_t count, float* out) {
  // A row is used for every vector before the next one is fetched from memory.
  for (size_t r = 0; r < rows; ++r)
    for (size_t t = 0; t < count; ++t) out[t * rows + r] = dot(w + r * cols, x + t * cols, cols);
}

void rms_norm(std::span<float> x, std::span<const float> weight, float eps) {
  const float scale = 1.0f / std::sqrt(dot(x.data(), x.data(), x.size()) / static_cast<float>(x.size()) + eps);
  for (size_t i = 0; i < x.size(); ++i) x[i] *= scale * weight[i];
}

void softmax(std::span<float> x) {
  const float top = *std::max_element(x.begin(), x.end());
  float sum = 0;
  for (float& v : x) sum += v = std::exp(v - top);
  for (float& v : x) v /= sum;
}

}  // namespace engine
