#include "json.h"

#include <charconv>
#include <cmath>
#include <stdexcept>

#include "unicode.h"

namespace engine {

class JsonParser {
 public:
  explicit JsonParser(std::string_view s) : s_(s) {}

  Json document() {
    Json v = value(0);
    skip_space();
    if (at_ != s_.size()) fail("text after the end");
    return v;
  }

 private:
  static constexpr int kMaxDepth = 128;

  [[noreturn]] void fail(const std::string& why) const {
    throw std::runtime_error("JSON: " + why + " at byte " + std::to_string(at_));
  }
  void skip_space() {
    while (at_ < s_.size() && (s_[at_] == ' ' || s_[at_] == '\n' || s_[at_] == '\t' || s_[at_] == '\r')) ++at_;
  }
  char peek() const {
    if (at_ >= s_.size()) fail("unexpected end");
    return s_[at_];
  }
  void expect(char c) {
    if (peek() != c) fail(std::string("expected '") + c + "'");
    ++at_;
  }
  bool word(std::string_view w) {
    if (s_.substr(at_, w.size()) != w) return false;
    at_ += w.size();
    return true;
  }

  Json value(int depth) {
    if (depth > kMaxDepth) fail("nested too deeply");
    skip_space();
    switch (peek()) {
      case '{': return object(depth);
      case '[': return array(depth);
      case '"': return Json(Json::Value(string()));
      case 't': if (word("true")) return Json(Json::Value(true)); break;
      case 'f': if (word("false")) return Json(Json::Value(false)); break;
      case 'n': if (word("null")) return Json(); break;
      default: return number();
    }
    fail("unknown word");
  }

  Json object(int depth) {
    Json::Object out;
    expect('{');
    skip_space();
    if (peek() == '}') { ++at_; return Json(Json::Value(std::move(out))); }
    for (;;) {
      skip_space();
      std::string key = string();
      skip_space();
      expect(':');
      out.emplace_back(std::move(key), value(depth + 1));
      skip_space();
      if (peek() == '}') { ++at_; return Json(Json::Value(std::move(out))); }
      expect(',');
    }
  }

  Json array(int depth) {
    Json::Array out;
    expect('[');
    skip_space();
    if (peek() == ']') { ++at_; return Json(Json::Value(std::move(out))); }
    for (;;) {
      out.push_back(value(depth + 1));
      skip_space();
      if (peek() == ']') { ++at_; return Json(Json::Value(std::move(out))); }
      expect(',');
    }
  }

  Json number() {
    // from_chars also takes "inf", "nan" and leading zeros, which JSON does not have.
    const size_t digits = at_ + (peek() == '-');
    if (digits >= s_.size() || s_[digits] < '0' || s_[digits] > '9') fail("unexpected character");
    if (s_[digits] == '0' && digits + 1 < s_.size() && s_[digits + 1] >= '0' && s_[digits + 1] <= '9') fail("leading zero");
    double v = 0;
    const auto [end, error] = std::from_chars(s_.data() + at_, s_.data() + s_.size(), v);
    if (error != std::errc()) fail("bad number");
    at_ = static_cast<size_t>(end - s_.data());
    return Json(Json::Value(v));
  }

  uint32_t hex4() {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i, ++at_) {
      const char c = peek();
      if (c >= '0' && c <= '9') v = v * 16 + uint32_t(c - '0');
      else if (c >= 'a' && c <= 'f') v = v * 16 + uint32_t(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v = v * 16 + uint32_t(c - 'A' + 10);
      else fail("bad \\u escape");
    }
    return v;
  }

  std::string string() {
    std::string out;
    expect('"');
    for (;;) {
      const char c = peek();
      if (static_cast<unsigned char>(c) < 0x20) fail("control character in a string");
      ++at_;
      if (c == '"') return out;
      if (c != '\\') { out += c; continue; }
      const char e = peek();
      ++at_;
      switch (e) {
        case '"': case '\\': case '/': out += e; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          uint32_t cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && word("\\u")) {
            const uint32_t low = hex4();
            if (low < 0xDC00 || low > 0xDFFF) fail("bad surrogate pair");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
          } else if (cp >= 0xD800 && cp < 0xE000) {
            fail("lone surrogate");
          }
          append_utf8(out, cp);
          break;
        }
        default: fail("unknown escape");
      }
    }
  }

  std::string_view s_;
  size_t at_ = 0;
};

Json Json::parse(std::string_view text) { return JsonParser(text).document(); }

int64_t Json::integer() const {
  const double v = number();
  // Above 2^53 a double no longer holds every whole number.
  if (v != std::floor(v) || std::abs(v) > 9007199254740992.0) throw std::runtime_error("JSON: expected a whole number");
  return static_cast<int64_t>(v);
}

const Json* Json::find(std::string_view key) const {
  for (const auto& [k, v] : items())
    if (k == key) return &v;
  return nullptr;
}

const Json& Json::operator[](std::string_view key) const {
  if (const Json* v = find(key)) return *v;
  throw std::runtime_error("JSON: there is no \"" + std::string(key) + "\"");
}

std::string quote(std::string_view text) {
  std::string out = "\"";
  for (const char c : text) {
    if (c == '"' || c == '\\') { out += '\\'; out += c; }
    else if (c == '\n') out += "\\n";
    else if (static_cast<unsigned char>(c) < 0x20) {
      constexpr char kHex[] = "0123456789abcdef";
      out += "\\u00";
      out += kHex[c >> 4];
      out += kHex[c & 15];
    } else out += c;
  }
  return out + '"';
}

void Json::wrong_type(const char* wanted) { throw std::runtime_error(std::string("JSON: expected ") + wanted); }

}  // namespace engine
