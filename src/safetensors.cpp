#include "safetensors.h"

#include <bit>
#include <cstring>
#include <stdexcept>

#include "json.h"

namespace engine {
namespace {

static_assert(std::endian::native == std::endian::little, "safetensors files are little endian");

std::string text_of(const std::vector<int64_t>& shape) {
  std::string out = "[";
  for (size_t i = 0; i < shape.size(); ++i) out += (i ? ", " : "") + std::to_string(shape[i]);
  return out + "]";
}

float from_half(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000) << 16, exponent = (h >> 10) & 31, rest = h & 1023;
  if (exponent == 31) return std::bit_cast<float>(sign | 0x7F800000u | rest << 13);
  if (exponent == 0) {
    const float v = static_cast<float>(rest) * 0x1p-24f;
    return sign ? -v : v;
  }
  return std::bit_cast<float>(sign | (exponent + 112) << 23 | rest << 13);
}

}  // namespace

int64_t TensorView::elements() const {
  int64_t n = 1;
  for (const int64_t d : shape) n *= d;
  return n;
}

std::vector<float> TensorView::to_float() const {
  std::vector<float> out(static_cast<size_t>(elements()));
  if (dtype == DType::kF32) {
    if (!out.empty()) std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
  }
  for (size_t i = 0; i < out.size(); ++i) {
    uint16_t v;
    std::memcpy(&v, bytes.data() + 2 * i, 2);
    out[i] = dtype == DType::kBF16 ? std::bit_cast<float>(uint32_t(v) << 16) : from_half(v);
  }
  return out;
}

SafeTensors::SafeTensors(const std::string& path) : file_(path) {
  const auto fail = [&](const std::string& why) { throw std::runtime_error(path + ": " + why); };
  uint64_t length = 0;
  if (file_.size() < 8) fail("too short for a safetensors file");
  std::memcpy(&length, file_.data(), 8);
  if (length > file_.size() - 8) fail("the header is longer than the file");
  const Json header = Json::parse(file_.text().substr(8, length));
  const std::span<const std::byte> body(file_.data() + 8 + length, file_.size() - 8 - length);

  for (const auto& [name, info] : header.items()) {
    if (name == "__metadata__") continue;
    TensorView t{};
    const std::string& dtype = info["dtype"].string();
    if (dtype == "F32") t.dtype = DType::kF32;
    else if (dtype == "BF16") t.dtype = DType::kBF16;
    else if (dtype == "F16") t.dtype = DType::kF16;
    else fail(name + " has the type " + dtype + ", which is not supported");

    uint64_t bytes = t.dtype == DType::kF32 ? 4 : 2;
    for (const Json& d : info["shape"].array()) {
      const int64_t n = d.integer();
      if (n < 0 || __builtin_mul_overflow(bytes, static_cast<uint64_t>(n), &bytes)) fail(name + " has an impossible shape");
      t.shape.push_back(n);
    }
    const auto& range = info["data_offsets"].array();
    if (range.size() != 2) fail(name + " has no place in the file");
    const int64_t from = range[0].integer(), to = range[1].integer();
    if (from < 0 || to < from || static_cast<uint64_t>(to) > body.size()) fail(name + " lies outside of the file");
    if (static_cast<uint64_t>(to - from) != bytes) fail(name + " has the wrong length for its shape");
    t.bytes = body.subspan(static_cast<size_t>(from), bytes);
    if (!tensors_.emplace(name, std::move(t)).second) fail(name + " is there twice");
  }
}

const TensorView* SafeTensors::find(const std::string& name) const {
  const auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

const TensorView& SafeTensors::get(const std::string& name, const std::vector<int64_t>& shape) const {
  const TensorView* t = find(name);
  if (!t) throw std::runtime_error("the model has no " + name);
  if (t->shape != shape) throw std::runtime_error(name + " has the shape " + text_of(t->shape) + ", expected " + text_of(shape));
  return *t;
}

}  // namespace engine
