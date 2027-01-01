#pragma once
#include <vector>

#include "gpu_kernels.h"
#include "matrix.h"

namespace engine::gpu {

// A matrix in the order the graphics card reads it.
struct Woven {
  Kind kind;
  uint32_t rows, blocks;
  std::vector<uint32_t> words;
  std::vector<float> scales;
};

// f32 takes half the memory if nothing is lost by it, which is so for models that were published as BF16.
Woven weave(const std::vector<float>& numbers, size_t rows, size_t cols, Format format, ThreadPool& pool);

}  // namespace engine::gpu
