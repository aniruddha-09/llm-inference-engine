#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace engine {

// A small JSON reader for model files. Objects keep their order and are searched
// linearly, so large ones (the vocabulary) should be walked with items().
class Json {
 public:
  using Array = std::vector<Json>;
  using Object = std::vector<std::pair<std::string, Json>>;

  Json() = default;
  // Throws std::runtime_error on anything that is not exactly one JSON value.
  static Json parse(std::string_view text);

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(value_); }
  bool is_string() const { return std::holds_alternative<std::string>(value_); }

  bool is_boolean() const { return std::holds_alternative<bool>(value_); }
  const Array* array_or_null() const { return std::get_if<Array>(&value_); }

  // These throw if the value has another type.
  bool boolean() const { return get<bool>("a boolean"); }
  double number() const { return get<double>("a number"); }
  int64_t integer() const;
  const std::string& string() const { return get<std::string>("a string"); }
  const Array& array() const { return get<Array>("an array"); }
  const Object& items() const { return get<Object>("an object"); }

  const Json* find(std::string_view key) const;       // null if there is no such key
  const Json& operator[](std::string_view key) const;  // throws if there is no such key

 private:
  friend class JsonParser;
  using Value = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;
  explicit Json(Value v) : value_(std::move(v)) {}
  [[noreturn]] static void wrong_type(const char* wanted);
  template <class T>
  const T& get(const char* wanted) const {
    const T* v = std::get_if<T>(&value_);
    if (!v) wrong_type(wanted);
    return *v;
  }
  Value value_ = nullptr;
};

// The text as a JSON string, with the quotes.
std::string quote(std::string_view text);

}  // namespace engine
