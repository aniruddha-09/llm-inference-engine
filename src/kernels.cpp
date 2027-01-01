#include "kernels.h"

#include <algorithm>
#include <cmath>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define ENGINE_AVX2 1
#endif

namespace engine {
namespace plain {

float dot(const float* a, const float* b, size_t n) {
  // Separate sums let the compiler use wide registers without reordering anything.
  constexpr size_t kLanes = 16;
  float sums[kLanes] = {}, rest = 0;
  size_t i = 0;
  for (; i + kLanes <= n; i += kLanes)
    for (size_t j = 0; j < kLanes; ++j) sums[j] += a[i + j] * b[i + j];
  for (; i < n; ++i) rest += a[i] * b[i];
  for (const float s : sums) rest += s;
  return rest;
}

float dot_q8(const uint8_t* w, const float* w_scales, const int8_t* x, const float* x_scales, size_t blocks) {
  float sum = 0;
  for (size_t b = 0; b < blocks; ++b) {
    int32_t s = 0;
    for (size_t i = 0; i < kBlock; ++i) s += int32_t(static_cast<int8_t>(w[b * kBlock + i])) * x[b * kBlock + i];
    sum += w_scales[b] * x_scales[b] * static_cast<float>(s);
  }
  return sum;
}

float dot_q4(const uint8_t* w, const float* w_scales, const int8_t* x, const float* x_scales, size_t blocks) {
  float sum = 0;
  for (size_t b = 0; b < blocks; ++b) {
    int32_t s = 0;
    for (size_t i = 0; i < kBlock; ++i) s += q4_at(w + b * kBlock / 2, i) * x[b * kBlock + i];
    sum += w_scales[b] * x_scales[b] * static_cast<float>(s);
  }
  return sum;
}

}  // namespace plain

#if ENGINE_AVX2
namespace {

float sum_of(__m256 v) {
  const __m128 four = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)), two = _mm_add_ps(four, _mm_movehl_ps(four, four));
  return _mm_cvtss_f32(_mm_add_ss(two, _mm_movehdup_ps(two)));
}

// Eight sums of four products each. The instructions want one side without signs, so the
// signs of x move over to w. Neither side is ever -128, so nothing can overflow.
__m256 products(__m256i w, __m256i x) {
  const __m256i size = _mm256_sign_epi8(x, x), other = _mm256_sign_epi8(w, x);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
  const __m256i sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), size, other);
#elif defined(__AVXVNNI__)
  const __m256i sums = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), size, other);
#else
  const __m256i sums = _mm256_madd_epi16(_mm256_maddubs_epi16(size, other), _mm256_set1_epi16(1));
#endif
  return _mm256_cvtepi32_ps(sums);
}

__m256i load(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }

__m256i unpack_q4(const uint8_t* p) {
  const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  const __m256i both = _mm256_set_m128i(_mm_srli_epi16(bytes, 4), bytes);
  return _mm256_sub_epi8(_mm256_and_si256(both, _mm256_set1_epi8(15)), _mm256_set1_epi8(8));
}

template <class Weights>
float dot_blocks(Weights weights, const float* w_scales, const int8_t* x, const float* x_scales, size_t blocks) {
  __m256 a = _mm256_setzero_ps(), b = a;
  size_t i = 0;
  for (; i + 2 <= blocks; i += 2) {
    a = _mm256_fmadd_ps(_mm256_set1_ps(w_scales[i] * x_scales[i]), products(weights(i), load(x + i * kBlock)), a);
    b = _mm256_fmadd_ps(_mm256_set1_ps(w_scales[i + 1] * x_scales[i + 1]), products(weights(i + 1), load(x + (i + 1) * kBlock)), b);
  }
  if (i < blocks) a = _mm256_fmadd_ps(_mm256_set1_ps(w_scales[i] * x_scales[i]), products(weights(i), load(x + i * kBlock)), a);
  return sum_of(_mm256_add_ps(a, b));
}

}  // namespace

float dot(const float* a, const float* b, size_t n) {
  __m256 s[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
  size_t i = 0;
  for (; i + 32 <= n; i += 32)
    for (size_t j = 0; j < 4; ++j) s[j] = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8 * j), _mm256_loadu_ps(b + i + 8 * j), s[j]);
  float rest = 0;
  for (; i < n; ++i) rest += a[i] * b[i];
  return rest + sum_of(_mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3])));
}

float dot_q8(const uint8_t* w, const float* w_scales, const int8_t* x, const float* x_scales, size_t blocks) {
  return dot_blocks([w](size_t i) { return load(w + i * kBlock); }, w_scales, x, x_scales, blocks);
}

float dot_q4(const uint8_t* w, const float* w_scales, const int8_t* x, const float* x_scales, size_t blocks) {
  return dot_blocks([w](size_t i) { return unpack_q4(w + i * kBlock / 2); }, w_scales, x, x_scales, blocks);
}

const char* kernel_name() {
#if (defined(__AVX512VNNI__) && defined(__AVX512VL__)) || defined(__AVXVNNI__)
  return "AVX2 with VNNI";
#else
  return "AVX2";
#endif
}
#else
float dot(const float* a, const float* b, size_t n) { return plain::dot(a, b, n); }
float dot_q8(const uint8_t* w, const float* ws, const int8_t* x, const float* xs, size_t blocks) { return plain::dot_q8(w, ws, x, xs, blocks); }
float dot_q4(const uint8_t* w, const float* ws, const int8_t* x, const float* xs, size_t blocks) { return plain::dot_q4(w, ws, x, xs, blocks); }
const char* kernel_name() { return "plain C++"; }
#endif

float pack_q8(const float* in, int8_t* out) {
  float most = 0;
  for (size_t i = 0; i < kBlock; ++i) most = std::max(most, std::abs(in[i]));
  const float scale = most / 127.0f, back = scale > 0 ? 1.0f / scale : 0.0f;
  if (!std::isfinite(back)) { std::fill_n(out, kBlock, int8_t(0)); return 0; }  // too close to zero to matter
  for (size_t i = 0; i < kBlock; ++i) {
    const float v = std::clamp(in[i] * back, -127.0f, 127.0f);
    out[i] = static_cast<int8_t>(static_cast<int>(v + std::copysign(0.5f, v)));
  }
  return scale;
}

float pack_q4(const float* in, uint8_t* out) {
  // The number furthest from zero becomes -8, because there is one more step on that side.
  float top = 0;
  for (size_t i = 0; i < kBlock; ++i)
    if (std::abs(in[i]) > std::abs(top)) top = in[i];
  const auto step = [](float v) { return static_cast<float>(static_cast<int>(std::clamp(v + 8.5f, 0.0f, 15.0f))) - 8.0f; };
  float best_scale = 0, best = 0;
  // That is rarely the best scale. Slightly smaller ones cut the top off and fit the rest better.
  for (int attempt = 0; attempt < 12; ++attempt) {
    const float back = -(8.0f + 0.4f * static_cast<float>(attempt)) / top;
    if (!std::isfinite(back)) break;
    float q[kBlock];
    for (size_t i = 0; i < kBlock; ++i) q[i] = step(in[i] * back);
    const float xq = dot(in, q, kBlock), qq = dot(q, q, kBlock);
    if (qq > 0 && xq * xq > best * qq) { best = xq * xq / qq; best_scale = xq / qq; }  // the best scale for these steps
  }
  uint8_t q[kBlock];
  const float back = best_scale != 0 ? 1.0f / best_scale : 0.0f;
  for (size_t i = 0; i < kBlock; ++i) q[i] = static_cast<uint8_t>(static_cast<int>(step(in[i] * back)) + 8);
  for (size_t i = 0; i < 16; ++i) out[i] = static_cast<uint8_t>(q[i] | q[i + 16] << 4);
  return best_scale;
}

}  // namespace engine
