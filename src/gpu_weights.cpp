#include "gpu_weights.h"

#include <algorithm>
#include <bit>
#include <stdexcept>

#include "kernels.h"

namespace engine::gpu {

Woven weave(const std::vector<float>& numbers, size_t rows, size_t cols, Format format, ThreadPool& pool) {
  static_assert(kBlock == engine::kBlock);
  if (numbers.size() != rows * cols) throw std::invalid_argument("the matrix has another size");
  Woven out{};
  const bool half = format == Format::kF32 && std::all_of(numbers.begin(), numbers.end(), [](float v) { return (std::bit_cast<uint32_t>(v) & 0xffff) == 0; });
  out.kind = format == Format::kQ8 ? Kind::kQ8 : format == Format::kQ4 ? Kind::kQ4 : half ? Kind::kBF16 : Kind::kF32;
  out.rows = padded(static_cast<uint32_t>(rows));
  out.blocks = whole(static_cast<uint32_t>(cols), kBlock);
  const uint32_t per = in_word(out.kind), words = kBlock / per;
  out.words.resize(size_t(out.rows) * out.blocks * words);
  if (format != Format::kF32) out.scales.resize(size_t(out.rows) * out.blocks);
  pool.run(out.rows, [&](size_t from, size_t to) {
    for (size_t r = from; r < to; ++r)
      for (size_t b = 0; b < out.blocks; ++b) {
        float block[kBlock] = {};
        const size_t col = b * kBlock, at = r / kBlock * out.blocks + b, lane = r % kBlock;
        if (r < rows) std::copy_n(&numbers[r * cols + col], std::min<size_t>(kBlock, cols - col), block);
        int8_t q8[kBlock];
        uint8_t q4[kBlock / 2];
        if (out.kind == Kind::kQ8) out.scales[at * kBlock + lane] = pack_q8(block, q8);
        if (out.kind == Kind::kQ4) out.scales[at * kBlock + lane] = pack_q4(block, q4);
        for (uint32_t i = 0; i < kBlock; ++i) {
          const uint32_t bits = std::bit_cast<uint32_t>(block[i]), part = i % per;
          out.words[(at * words + i / per) * kBlock + lane] |=
              out.kind == Kind::kQ8 ? uint32_t(uint8_t(q8[i])) << (8 * part) : out.kind == Kind::kQ4 ? uint32_t(q4_at(q4, i) + 8) << (4 * part)
              : out.kind == Kind::kBF16 ? (bits >> 16) << (16 * part) : bits;
        }
      }
  });
  return out;
}

}  // namespace engine::gpu
