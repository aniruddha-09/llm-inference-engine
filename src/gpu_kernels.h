#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

// Everything the graphics card computes. A kernel is split into phases. All threads of a group
// finish one phase before any of them begins the next, and they share a little fast memory.
// The card runs this, and so does a slow copy of a card in the tests, which needs none.
//
// No result depends on which tokens are computed together. So a text gets the same answer, to
// the last bit, whether it is alone or not.

#ifdef __CUDACC__
#define ENGINE_GPU __host__ __device__
#else
#define ENGINE_GPU
#endif

namespace engine::gpu {

constexpr uint32_t kBlock = 32;      // numbers that share a scale, and rows that lie next to each other
constexpr uint32_t kPositions = 16;  // tokens in one block of the cache

ENGINE_GPU constexpr uint32_t whole(uint32_t n, uint32_t of) { return (n + of - 1) / of; }
ENGINE_GPU constexpr uint32_t padded(uint32_t n) { return whole(n, kBlock) * kBlock; }  // the length of a row in every buffer

enum class Kind { kF32, kBF16, kQ8, kQ4 };
ENGINE_GPU constexpr uint32_t in_word(Kind k) { return k == Kind::kF32 ? 1 : k == Kind::kBF16 ? 2 : k == Kind::kQ8 ? 4 : 8; }

// 32 rows are woven into each other: first the beginning of every row, then how they go on. The
// 32 threads of a team each take one row, so what they need at the same time lies together.
struct Weights {
  const uint32_t* words;
  const float* scales;  // null for the kinds without
  uint32_t rows, blocks;  // both filled up with zeros. blocks in one row
};

template <Kind K>
ENGINE_GPU inline float number(uint32_t word, uint32_t i) {
  if constexpr (K == Kind::kQ8) return static_cast<float>(static_cast<int32_t>(word << (24 - 8 * i)) >> 24);
  if constexpr (K == Kind::kQ4) return static_cast<float>(static_cast<int32_t>((word >> (4 * i)) & 15) - 8);
  if constexpr (K == Kind::kBF16) word = i == 0 ? word << 16 : word & 0xffff0000u;
  float f;
  std::memcpy(&f, &word, sizeof f);
  return f;
}

struct alignas(16) Four { float v[4]; };
struct Nothing {};

// y = W x for many x. T of them share each read of the weights.
template <Kind K, uint32_t T>
struct Multiply {
  static constexpr const char* kName = "multiply";
  static constexpr uint32_t kThreads = 256, kTeams = 8, kPart = 4;  // each team adds up every eighth part of a row, 4 blocks long
  struct Shared { float sums[kTeams][T][kBlock]; };
  using Local = Nothing;
  Weights w;
  const float* x;
  const uint32_t* which;  // which rows of x, or null for all
  float* y;
  uint32_t x_width;

  ENGINE_GPU uint32_t phases(uint32_t) const { return 2; }
  ENGINE_GPU void run(uint32_t phase, uint32_t group, uint32_t thread, Shared& shared, Local&) const {
    const uint32_t tiles = w.rows / kBlock, tile = group % tiles, first = group / tiles * T;
    const uint32_t lane = thread % kBlock, team = thread / kBlock;
    if (phase == 1) {
      if (team >= T) return;
      float sum = 0;
      for (uint32_t i = 0; i < kTeams; ++i) sum += shared.sums[i][team][lane];
      y[size_t(first + team) * w.rows + tile * kBlock + lane] = sum;
      return;
    }
    constexpr uint32_t kWords = kBlock / in_word(K), kFours = in_word(K) < 4 ? 4 / in_word(K) : 1;
    const Four* from[T];
    float sums[T];
    for (uint32_t t = 0; t < T; ++t) {
      from[t] = reinterpret_cast<const Four*>(x + size_t(which ? which[first + t] : first + t) * x_width);
      sums[t] = 0;
    }
    for (uint32_t part = team * kPart; part < w.blocks; part += kTeams * kPart)
      for (uint32_t b = part; b < part + kPart && b < w.blocks; ++b) {
        const size_t at = size_t(tile) * w.blocks + b;
        float block[T];
        for (uint32_t t = 0; t < T; ++t) block[t] = 0;
        // Four numbers of x belong to one, two or four words, or to half a word.
        for (uint32_t i = 0; i < kWords; i += kFours) {
          uint32_t words[kFours];
          for (uint32_t j = 0; j < kFours; ++j) words[j] = w.words[((at * kWords) + i + j) * kBlock + lane];
          for (uint32_t k = 0; k < kFours * in_word(K); k += 4) {
            float q[4];
            for (uint32_t j = 0; j < 4; ++j) q[j] = number<K>(words[(k + j) / in_word(K)], (k + j) % in_word(K));
            for (uint32_t t = 0; t < T; ++t) {
              const Four v = from[t][(b * kBlock + i * in_word(K) + k) / 4];
              for (uint32_t j = 0; j < 4; ++j) block[t] = fmaf(q[j], v.v[j], block[t]);
            }
          }
        }
        const float scale = w.scales ? w.scales[at * kBlock + lane] : 1.0f;
        for (uint32_t t = 0; t < T; ++t) sums[t] = fmaf(scale, block[t], sums[t]);
      }
    for (uint32_t t = 0; t < T; ++t) shared.sums[team][t][lane] = sums[t];
  }
};

struct Token { uint32_t id, position, blocks; };  // blocks: where the list of its text begins

template <Kind K>
struct Embed {  // x = the row of the token
  static constexpr const char* kName = "embed";
  static constexpr uint32_t kThreads = 128;
  using Shared = Nothing;
  using Local = Nothing;
  Weights w;
  const Token* tokens;
  float* x;
  uint32_t size;
  ENGINE_GPU uint32_t phases(uint32_t) const { return 1; }
  ENGINE_GPU void run(uint32_t, uint32_t group, uint32_t thread, Shared&, Local&) const {
    const uint32_t row = tokens[group].id, lane = row % kBlock;
    for (uint32_t c = thread; c < size; c += kThreads) {
      const size_t at = size_t(row / kBlock) * w.blocks + c / kBlock;
      const uint32_t word = w.words[(at * (kBlock / in_word(K)) + c % kBlock / in_word(K)) * kBlock + lane];
      x[size_t(group) * padded(size) + c] = number<K>(word, c % in_word(K)) * (w.scales ? w.scales[at * kBlock + lane] : 1.0f);
    }
  }
};

// Adding up 128 numbers in two steps, always in the same order.
struct Sums { float one[128], some[16]; };
ENGINE_GPU inline void add_some(Sums& s, uint32_t thread) {
  if (thread >= 16) return;
  float sum = 0;
  for (uint32_t i = 0; i < 8; ++i) sum += s.one[thread * 8 + i];
  s.some[thread] = sum;
}
ENGINE_GPU inline float add_all(const Sums& s) {
  float sum = 0;
  for (uint32_t i = 0; i < 16; ++i) sum += s.some[i];
  return sum;
}

struct AddNorm {  // x += more, and out = x divided by the root of its mean square, times the weights
  static constexpr const char* kName = "add and norm";
  static constexpr uint32_t kThreads = 128;
  using Shared = Sums;
  using Local = Nothing;
  float* x;
  const float* more;  // or null
  const float* weight;
  float* out;
  uint32_t size;
  float eps;
  ENGINE_GPU uint32_t phases(uint32_t) const { return 3; }
  ENGINE_GPU void run(uint32_t phase, uint32_t group, uint32_t thread, Shared& s, Local&) const {
    const size_t row = size_t(group) * padded(size);
    if (phase == 1) { add_some(s, thread); return; }
    if (phase == 0) {
      float sum = 0;
      for (uint32_t c = thread; c < size; c += kThreads) {
        float v = x[row + c];
        if (more) x[row + c] = v += more[row + c];
        sum = fmaf(v, v, sum);
      }
      s.one[thread] = sum;
      return;
    }
    const float scale = 1.0f / sqrtf(add_all(s) / static_cast<float>(size) + eps);
    for (uint32_t c = thread; c < size; c += kThreads) out[row + c] = x[row + c] * (scale * weight[c]);
  }
};

// Where the keys and values of one head begin in a block. Keys are woven, so that the threads
// that compare 16 positions read next to each other. Values lie one position after another.
struct Memory {
  float* data;
  const uint32_t* blocks;  // of all texts, one list after another
  size_t numbers;          // in one block
  uint32_t layer, kv_heads, d;
  ENGINE_GPU float* at(const Token& token, uint32_t position, bool values, uint32_t head) const {
    return data + blocks[token.blocks + position / kPositions] * numbers + size_t((2 * layer + (values ? 1 : 0)) * kv_heads + head) * kPositions * d;
  }
};

struct Place {  // gets queries and keys ready, and puts keys and values into the cache
  static constexpr const char* kName = "place";
  static constexpr uint32_t kThreads = 128;
  using Shared = Sums;
  using Local = Nothing;
  const Token* tokens;
  float* qkv;
  const float *q_norm, *k_norm, *turns;
  Memory memory;
  uint32_t heads, width;
  float eps;
  ENGINE_GPU uint32_t phases(uint32_t) const { return 4; }
  ENGINE_GPU void run(uint32_t phase, uint32_t group, uint32_t i, Shared& s, Local&) const {
    const uint32_t d = memory.d, all = heads + memory.kv_heads, head = group % all, t = group / all;
    if (phase == 1) { add_some(s, i); return; }
    if (i >= d) { if (phase == 0) s.one[i] = 0; return; }
    float* from = qkv + size_t(t) * width + size_t(head) * d;
    if (phase == 0) { s.one[i] = from[i] * from[i]; return; }
    if (phase == 2) { s.one[i] = from[i] * ((1.0f / sqrtf(add_all(s) / static_cast<float>(d) + eps)) * (head < heads ? q_norm : k_norm)[i]); return; }
    const Token& token = tokens[t];
    const float* turn = turns + size_t(token.position) * d;
    const uint32_t half = d / 2, pair = i % half;
    const float a = s.one[pair], b = s.one[pair + half], c = turn[pair], sine = turn[pair + half];
    const float turned = i < half ? a * c - b * sine : b * c + a * sine;
    if (head < heads) { from[i] = turned; return; }
    const uint32_t slot = token.position % kPositions;
    memory.at(token, token.position, false, head - heads)[i * kPositions + slot] = turned;
    memory.at(token, token.position, true, head - heads)[slot * d + i] = from[size_t(memory.kv_heads) * d + i];
  }
};

// Each head of each token looks back at its whole text, 128 positions at a time. The highest
// score so far is taken off all others. When a higher one comes, what was added up shrinks.
struct Attend {
  static constexpr const char* kName = "attend";
  static constexpr uint32_t kThreads = 128;
  using Shared = Sums;
  struct Local { float top, sum, out; };
  const Token* tokens;
  const float* qkv;
  float* out;
  Memory memory;
  uint32_t heads, width, out_width;
  float scale;
  ENGINE_GPU uint32_t phases(uint32_t group) const { return 4 * whole(tokens[group / heads].position + 1, kThreads); }
  ENGINE_GPU void run(uint32_t phase, uint32_t group, uint32_t thread, Shared& s, Local& l) const {
    const uint32_t d = memory.d, head = group % heads, t = group / heads, kv = head / (heads / memory.kv_heads);
    const Token& token = tokens[t];
    const uint32_t seen = token.position + 1, first = phase / 4 * kThreads, n = seen - first < kThreads ? seen - first : kThreads;
    if (phase == 0) { l.top = -INFINITY; l.sum = 0; l.out = 0; }
    switch (phase % 4) {
      case 0: {
        if (thread >= n) { s.one[thread] = -INFINITY; return; }
        const float* query = qkv + size_t(t) * width + size_t(head) * d;
        const float* key = memory.at(token, first + thread, false, kv) + (first + thread) % kPositions;
        float sum = 0;
        for (uint32_t i = 0; i < d; ++i) sum = fmaf(query[i], key[i * kPositions], sum);
        s.one[thread] = sum * scale;
        return;
      }
      case 1: {
        if (thread >= 16) return;
        float top = s.one[thread * 8];
        for (uint32_t i = 1; i < 8; ++i) top = fmaxf(top, s.one[thread * 8 + i]);
        s.some[thread] = top;
        return;
      }
      case 2: {
        float top = l.top;
        for (uint32_t i = 0; i < 16; ++i) top = fmaxf(top, s.some[i]);
        const float shrink = expf(l.top - top);
        l.sum *= shrink;
        l.out *= shrink;
        l.top = top;
        s.one[thread] = expf(s.one[thread] - top);
        return;
      }
      default: {
        if (thread >= d) return;
        for (uint32_t p = 0; p < n; p += kPositions) {
          const float* value = memory.at(token, first + p, true, kv) + thread;
          for (uint32_t j = 0; j < kPositions && p + j < n; ++j) {
            const float part = s.one[p + j];
            l.sum += part;
            l.out = fmaf(part, value[j * d], l.out);
          }
        }
        if (first + n == seen) out[size_t(t) * out_width + size_t(head) * d + thread] = l.out / l.sum;
      }
    }
  }
};

struct Gate {  // out = up * silu(gate)
  static constexpr const char* kName = "gate";
  static constexpr uint32_t kThreads = 128;
  using Shared = Nothing;
  using Local = Nothing;
  const float* both;  // gate, then up
  float* out;
  uint32_t size;
  ENGINE_GPU uint32_t phases(uint32_t) const { return 1; }
  ENGINE_GPU void run(uint32_t, uint32_t group, uint32_t thread, Shared&, Local&) const {
    const uint32_t slices = whole(size, kThreads), c = group % slices * kThreads + thread, t = group / slices;
    if (c >= size) return;
    const float* row = both + size_t(t) * padded(2 * size);
    out[size_t(t) * padded(size) + c] = row[size + c] * (row[c] / (1.0f + expf(-row[c])));
  }
};

}  // namespace engine::gpu
