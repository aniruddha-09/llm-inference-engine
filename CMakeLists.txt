cmake_minimum_required(VERSION 3.22)
project(llm_inference_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(ENGINE_ARCH "native" CACHE STRING "Processor to build for, as in -march. native is this machine, x86-64 uses no AVX2")
option(ENGINE_CUDA "Also build for NVIDIA graphics cards" OFF)
set(ENGINE_SANITIZE "" CACHE STRING "address,undefined or thread")

add_library(engine STATIC
  src/api.cpp src/cache.cpp src/cpu_model.cpp src/gpu_weights.cpp src/http.cpp src/json.cpp src/kernels.cpp src/mapped_file.cpp src/matrix.cpp src/model.cpp
  src/ops.cpp src/safetensors.cpp src/sampler.cpp src/scheduler.cpp src/text_stream.cpp src/thread_pool.cpp src/tokenizer.cpp src/unicode.cpp)
find_package(Threads REQUIRED)
# Without this the compiler keeps loops with a limit in them narrow, in case somebody watches for floating point traps.
set_source_files_properties(src/kernels.cpp PROPERTIES COMPILE_OPTIONS "-fno-trapping-math;-fno-math-errno")
target_link_libraries(engine PUBLIC Threads::Threads)
target_include_directories(engine PUBLIC src)
if(ENGINE_CUDA)
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)  # the card in this machine
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  target_sources(engine PRIVATE src/cuda.cu)
  target_compile_definitions(engine PUBLIC ENGINE_CUDA)
endif()
target_compile_options(engine PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wshadow;-Wconversion;-Wno-sign-conversion>")
if(ENGINE_ARCH)
  target_compile_options(engine PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-march=${ENGINE_ARCH}>)
endif()
if(ENGINE_SANITIZE)
  target_compile_options(engine PUBLIC -fsanitize=${ENGINE_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer)
  target_link_options(engine PUBLIC -fsanitize=${ENGINE_SANITIZE})
endif()

add_executable(llm-engine src/main.cpp)
target_link_libraries(llm-engine PRIVATE engine)

enable_testing()
add_executable(engine_tests
  tests/main.cpp tests/test_cache.cpp tests/test_gpu.cpp tests/test_json.cpp tests/test_matrix.cpp tests/test_safetensors.cpp
  tests/test_server.cpp tests/test_tokenizer.cpp tests/test_model.cpp)
target_link_libraries(engine_tests PRIVATE engine)
target_compile_definitions(engine_tests PRIVATE TEST_DATA="${CMAKE_SOURCE_DIR}/tests/data")
add_test(NAME engine_tests COMMAND engine_tests)
