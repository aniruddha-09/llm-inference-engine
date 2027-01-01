cmake_minimum_required(VERSION 3.22)
project(llm_inference_engine CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ENGINE_NATIVE "Use every instruction set of this machine" ON)
option(ENGINE_SANITIZE "Build with address and undefined behaviour sanitizers" OFF)

add_library(engine STATIC
  src/cache.cpp src/json.cpp src/mapped_file.cpp src/model.cpp src/ops.cpp
  src/safetensors.cpp src/tokenizer.cpp src/unicode.cpp)
target_include_directories(engine PUBLIC src)
target_compile_options(engine PUBLIC -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion)
if(ENGINE_NATIVE)
  target_compile_options(engine PUBLIC -march=native)
endif()
if(ENGINE_SANITIZE)
  target_compile_options(engine PUBLIC -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  target_link_options(engine PUBLIC -fsanitize=address,undefined)
endif()

add_executable(llm-engine src/main.cpp)
target_link_libraries(llm-engine PRIVATE engine)

enable_testing()
add_executable(engine_tests
  tests/main.cpp tests/test_json.cpp tests/test_safetensors.cpp
  tests/test_tokenizer.cpp tests/test_model.cpp)
target_link_libraries(engine_tests PRIVATE engine)
target_compile_definitions(engine_tests PRIVATE TEST_DATA="${CMAKE_SOURCE_DIR}/tests/data")
add_test(NAME engine_tests COMMAND engine_tests)
