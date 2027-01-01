#include "cuda.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>

#include "gpu_model.h"

namespace engine {
namespace {

void check(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("graphics card: ") + cudaGetErrorString(e));
}

template <class K>
__global__ void kernel(const K k) {
  __shared__ typename K::Shared shared;
  typename K::Local local;
  const uint32_t n = k.phases(blockIdx.x);
  for (uint32_t p = 0; p < n; ++p) {
    k.run(p, blockIdx.x, threadIdx.x, shared, local);
    if (p + 1 < n) __syncthreads();
  }
}

struct Cuda {
  Cuda() = default;
  Cuda(const Cuda&) = delete;
  ~Cuda() {
    if (pinned_) cudaFreeHost(pinned_);
    for (const auto& [what, t] : times_) std::fprintf(stderr, "%-14s %8.1f ms %7zu times\n", what.c_str(), t.first, t.second);
  }

  void* alloc(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
      size_t left = 0, all = 0;
      cudaMemGetInfo(&left, &all);
      throw std::runtime_error("the graphics card has too little memory: " + std::to_string(bytes / 1000000) + " MB more are needed, and " + std::to_string(left / 1000000) + " of " +
                               std::to_string(all / 1000000) + " MB are free. A smaller --cache-mb or --weights may help");
    }
    check(cudaMemset(p, 0, bytes));
    return p;
  }
  void release(void* p) { cudaFree(p); }
  void put(void* to, const void* from, size_t bytes) { check(cudaMemcpy(to, from, bytes, cudaMemcpyHostToDevice)); }
  void copy(void* to, const void* from, size_t bytes) { check(cudaMemcpy(to, from, bytes, cudaMemcpyDeviceToDevice)); }
  // `rows` rows that lie `stride` bytes apart.
  void get(void* to, size_t bytes, const void* from, size_t stride, size_t rows) {
    const size_t all = bytes * rows;
    if (all > pinned_size_) {  // memory that cannot be moved is faster to copy to. WSL does not always give any
      if (pinned_) cudaFreeHost(pinned_);
      pinned_size_ = cudaMallocHost(&pinned_, all) == cudaSuccess ? all : 0;
      if (pinned_size_ == 0) pinned_ = nullptr;
    }
    check(cudaMemcpy2D(pinned_ ? pinned_ : to, bytes, from, stride, bytes, rows, cudaMemcpyDeviceToHost));
    if (pinned_) std::memcpy(to, pinned_, all);
  }
  template <class K>
  void run(uint32_t groups, const K& k) {
    using Clock = std::chrono::steady_clock;
    if (timing_) check(cudaDeviceSynchronize());
    const auto start = Clock::now();
    kernel<K><<<groups, K::kThreads>>>(k);
    check(cudaGetLastError());
    if (!timing_) return;
    check(cudaDeviceSynchronize());
    auto& t = times_[K::kName];
    t.first += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    ++t.second;
  }
  std::string name() const {
    cudaDeviceProp p;
    check(cudaGetDeviceProperties(&p, 0));
    return p.name;
  }

 private:
  // Shows at the end where the time went. Everything is slower meanwhile, because each step is waited for.
  const bool timing_ = std::getenv("ENGINE_GPU_TIMES") != nullptr;
  std::map<std::string, std::pair<double, size_t>> times_;
  void* pinned_ = nullptr;
  size_t pinned_size_ = 0;
};

}  // namespace

bool cuda_found() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

std::unique_ptr<Model> cuda_model(const std::string& dir, Format format, ThreadPool& pool) {
  if (!cuda_found()) throw std::runtime_error("there is no graphics card that CUDA can use");
  return std::make_unique<gpu::GpuModel<Cuda>>(dir, format, pool);
}

}  // namespace engine
