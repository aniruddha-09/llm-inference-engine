#pragma once
#include <cmath>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// A very small test runner, so that the project needs nothing else to build.
struct Test {
  std::string name;
  std::function<void()> run;
};
inline std::vector<Test>& all_tests() {
  static std::vector<Test> tests;
  return tests;
}
struct Register {
  Register(const char* name, std::function<void()> run) { all_tests().push_back({name, std::move(run)}); }
};

[[noreturn]] inline void fail_test(const char* file, int line, const std::string& what) {
  std::ostringstream out;
  out << file << ":" << line << ": " << what;
  throw std::runtime_error(out.str());
}

#define JOIN_(a, b) a##b
#define JOIN(a, b) JOIN_(a, b)
#define TEST(name)                                                       \
  static void JOIN(test_, __LINE__)();                                   \
  static const Register JOIN(reg_, __LINE__)(name, JOIN(test_, __LINE__)); \
  static void JOIN(test_, __LINE__)()
#define CHECK(cond) do { if (!(cond)) fail_test(__FILE__, __LINE__, #cond); } while (0)
#define CHECK_THROWS(expr)                                            \
  do {                                                                \
    bool threw = false;                                               \
    try { (void)(expr); } catch (const std::exception&) { threw = true; } \
    if (!threw) fail_test(__FILE__, __LINE__, "no error: " #expr);    \
  } while (0)
