#include <cstdio>

#include "test.h"

int main() {
  int failed = 0;
  for (const Test& t : all_tests()) {
    try {
      t.run();
      std::printf("ok    %s\n", t.name.c_str());
    } catch (const std::exception& e) {
      ++failed;
      std::printf("FAIL  %s\n      %s\n", t.name.c_str(), e.what());
    }
  }
  std::printf("%zu tests, %d failed\n", all_tests().size(), failed);
  return failed ? 1 : 0;
}
