#pragma once
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "mapped_file.h"

namespace engine {

enum class DType { kF32, kBF16, kF16 };

struct TensorView {
  DType dtype;
  std::vector<int64_t> shape;
  std::span<const std::byte> bytes;  // points into the mapped file

  int64_t elements() const;
  std::vector<float> to_float() const;
};

// Reads the safetensors format: eight bytes with the length of the header, the header as
// JSON, then the numbers. Every offset is checked, because the file comes from elsewhere.
class SafeTensors {
 public:
  explicit SafeTensors(const std::string& path);
  const TensorView* find(const std::string& name) const;
  // Throws if it is missing or has another shape.
  const TensorView& get(const std::string& name, const std::vector<int64_t>& shape) const;
  size_t size() const { return tensors_.size(); }

 private:
  MappedFile file_;
  std::unordered_map<std::string, TensorView> tensors_;
};

}  // namespace engine
