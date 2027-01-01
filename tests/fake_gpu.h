#pragma once
#include <cmath>
#include <cstring>
#include <new>

#include "gpu_model.h"

// Does what a graphics card does, one thread after another. The order of the threads can be turned
// round: if that changes a result, a thread has used something that another one may not have finished.
struct FakeGpu {
  static inline bool backwards = false;
  static inline engine::ThreadPool* helpers = nullptr;
  void* alloc(size_t bytes) { void* p = ::operator new(bytes, std::align_val_t(16)); std::memset(p, 0, bytes); return p; }
  void release(void* p) { ::operator delete(p, std::align_val_t(16)); }
  void put(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
  void copy(void* to, const void* from, size_t bytes) { std::memcpy(to, from, bytes); }
  void get(void* to, size_t bytes, const void* from, size_t stride, size_t rows) {
    for (size_t i = 0; i < rows; ++i) std::memcpy(static_cast<char*>(to) + i * bytes, static_cast<const char*>(from) + i * stride, bytes);
  }
  template <class K>
  void run(uint32_t groups, const K& k) {
    const auto some = [&](size_t from, size_t to) {
      typename K::Shared shared;
      std::vector<typename K::Local> local(K::kThreads);
      for (size_t g = from; g < to; ++g) {
        std::memset(static_cast<void*>(&shared), 0xff, sizeof shared);  // not a number, until somebody writes there
        const uint32_t group = static_cast<uint32_t>(backwards ? groups - 1 - g : g), n = k.phases(group);
        for (uint32_t p = 0; p < n; ++p)
          for (uint32_t t = 0; t < K::kThreads; ++t) {
            const uint32_t thread = backwards ? K::kThreads - 1 - t : t;
            k.run(p, group, thread, shared, local[thread]);
          }
      }
    };
    if (helpers) helpers->run(groups, some);
    else some(0, groups);
  }
  std::string name() const { return "a copy of a graphics card"; }
};
using FakeGpuModel = engine::gpu::GpuModel<FakeGpu>;
