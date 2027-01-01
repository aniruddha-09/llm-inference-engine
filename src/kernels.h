#pragma once
#include <cstddef>
#include <cstdint>

namespace engine {

constexpr size_t kBlock = 32;  // numbers that share a scale

// The innermost loops. Each is written for AVX2, for its newer VNNI instructions, and in
// plain C++ for everything else. The compiler flags decide which one is built.
float dot(const float* a, const float* b, size_t n);
// Sum over blocks of: scale of w * scale of x * sum of w[i] * x[i].
float dot_q8(const uint8_t* w, const float* w_scales, const int8_t* x, const float* x_scales, size_t blocks);
float dot_q4(const uint8_t* w, const float* w_scales, const int8_t* x, const float* x_scales, size_t blocks);

namespace plain {  // always the plain ones, for the tests
float dot(const float* a, const float* b, size_t n);
float dot_q8(const uint8_t* w, const float* w_scales, const int8_t* x, const float* x_scales, size_t blocks);
float dot_q4(const uint8_t* w, const float* w_scales, const int8_t* x, const float* x_scales, size_t blocks);
}  // namespace plain

const char* kernel_name();

// 32 numbers as whole numbers from -127 to 127. Returns the scale.
float pack_q8(const float* in, int8_t* out);
// 32 numbers as -8 to 7, two in each byte: number i next to number i + 16. Returns the scale.
float pack_q4(const float* in, uint8_t* out);
inline int q4_at(const uint8_t* block, size_t i) { return (i < 16 ? block[i] & 15 : block[i - 16] >> 4) - 8; }

}  // namespace engine
