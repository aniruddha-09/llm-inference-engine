#pragma once
#include <span>

namespace engine {

// Divides by the root of the mean square, then scales each number by its weight.
void rms_norm(std::span<float> x, std::span<const float> weight, float eps);

void softmax(std::span<float> x);

}  // namespace engine
