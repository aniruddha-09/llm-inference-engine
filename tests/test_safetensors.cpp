#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

#include <unistd.h>

#include "safetensors.h"
#include "test.h"

using namespace engine;

namespace {

struct TempFile {
  std::string path = (std::filesystem::temp_directory_path() / ("engine_test_" + std::to_string(::getpid()))).string();
  TempFile(const std::string& header, const std::string& body, uint64_t claimed = 0) {
    const uint64_t length = claimed ? claimed : header.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&length), 8) << header << body;
  }
  ~TempFile() { std::filesystem::remove(path); }
};

std::string halves(std::initializer_list<uint16_t> v) { return {reinterpret_cast<const char*>(v.begin()), v.size() * 2}; }

}  // namespace

TEST("safetensors: every number format") {
  const float f[] = {1.5f, -2.0f};
  const TempFile file(R"({"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"BF16","shape":[1,2],"data_offsets":[8,12]},"c":{"dtype":"F16","shape":[4],"data_offsets":[12,20]}})",
                      std::string(reinterpret_cast<const char*>(f), 8) + halves({0x3F80, 0xC000}) + halves({0x3C00, 0xC000, 0x0001, 0x7C00}));
  const SafeTensors t(file.path);
  CHECK(t.size() == 3);
  CHECK((t.get("a", {2}).to_float() == std::vector<float>{1.5f, -2.0f}));
  CHECK((t.get("b", {1, 2}).to_float() == std::vector<float>{1.0f, -2.0f}));
  CHECK((t.get("c", {4}).to_float() == std::vector<float>{1.0f, -2.0f, 0x1p-24f, INFINITY}));
  CHECK_THROWS(t.get("a", {1, 2}));
  CHECK_THROWS(t.get("z", {2}));
}

TEST("safetensors: a file that lies about itself is refused") {
  const std::string body(8, '\0');
  for (const char* bad : {
           R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,16]}})", R"({"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})",
           R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}})", R"({"a":{"dtype":"F32","shape":[-2],"data_offsets":[0,8]}})",
           R"({"a":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,0]}})", R"({"a":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}})",
           R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0]}})"}) {
    const TempFile file(bad, body);
    CHECK_THROWS(SafeTensors(file.path));
  }
  const TempFile file("{}", "", uint64_t(1) << 62);
  CHECK_THROWS(SafeTensors(file.path));
  CHECK_THROWS(SafeTensors("/does/not/exist"));
}
