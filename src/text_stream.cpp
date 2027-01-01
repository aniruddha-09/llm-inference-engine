#include "text_stream.h"

#include <algorithm>

#include "unicode.h"

namespace engine {

std::string TextStream::add(int32_t id) {
  if (stopped_ || tokenizer_.is_special(id)) return {};
  waiting_ += tokenizer_.bytes(id);
  size_t ready = waiting_.size() - incomplete_tail(waiting_), first = std::string::npos;
  for (const std::string& s : stops_) first = std::min(first, waiting_.find(s));
  if (first != std::string::npos) {
    stopped_ = true;
    ready = first;
  } else {
    for (const std::string& s : stops_)
      for (size_t n = std::min(s.size() - 1, waiting_.size()); n > 0; --n)
        if (waiting_.ends_with(std::string_view(s).substr(0, n))) { ready = std::min(ready, waiting_.size() - n); break; }
  }
  std::string out = clean_utf8(std::string_view(waiting_).substr(0, ready));
  waiting_.erase(0, stopped_ ? waiting_.size() : ready);
  return out;
}

std::string TextStream::finish() {
  std::string out = clean_utf8(waiting_);
  waiting_.clear();
  return out;
}

}  // namespace engine
