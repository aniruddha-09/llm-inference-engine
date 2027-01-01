#include "ops.h"

#include <algorithm>
#include <cmath>

#include "kernels.h"

namespace engine {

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
