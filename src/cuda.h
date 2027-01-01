#pragma once
#include <memory>
#include <string>

#include "matrix.h"
#include "model.h"

namespace engine {

bool cuda_found();  // whether there is a graphics card that CUDA can use
// The pool is only used while it loads.
std::unique_ptr<Model> cuda_model(const std::string& dir, Format format, ThreadPool& pool);

}  // namespace engine
