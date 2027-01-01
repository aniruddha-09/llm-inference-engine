#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "tokenizer.h"

namespace engine {

// Turns tokens into text that can be shown at once. It holds back half characters, and
// whatever could still become one of the stop texts.
class TextStream {
 public:
  TextStream(const Tokenizer& tokenizer, std::vector<std::string> stops) : tokenizer_(tokenizer), stops_(std::move(stops)) {}
  // Text that is ready after this token. Always valid UTF-8.
  std::string add(int32_t id);
  // What was held back, once there are no more tokens.
  std::string finish();
  bool stopped() const { return stopped_; }  // a stop text came up. It is not part of the text.

 private:
  const Tokenizer& tokenizer_;
  std::vector<std::string> stops_;
  std::string waiting_;
  bool stopped_ = false;
};

}  // namespace engine
