#pragma once
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace engine {

// Byte-level BPE as Qwen uses it, read from tokenizer.json.
class Tokenizer {
 public:
  explicit Tokenizer(const std::string& path);

  // Special tokens such as <|im_end|> are recognised inside the text.
  std::vector<int32_t> encode(std::string_view text) const;
  // The bytes of one token. They may end in the middle of a character.
  std::string_view bytes(int32_t id) const;
  std::string decode(std::span<const int32_t> ids) const;
  bool is_special(int32_t id) const;
  size_t size() const { return tokens_.size(); }

 private:
  struct Merge { int32_t rank, to; };
  struct Added { std::string text; int32_t id; };

  void encode_plain(std::string_view text, std::vector<int32_t>& out) const;
  void encode_word(std::string_view word, std::vector<int32_t>& out) const;

  std::vector<std::string> tokens_;
  std::vector<bool> special_;
  std::vector<Added> added_;
  std::unordered_map<uint64_t, Merge> merges_;
  int32_t byte_ids_[256];
};

// Cuts text into words the way the pattern in Qwen's tokenizer.json does.
// Returns where each word ends.
std::vector<size_t> split_words(std::span<const uint32_t> text);

// One question in the chat format of Qwen3. Without thinking, the model is
// handed an empty thought, so that it answers directly.
std::string chat_prompt(std::string_view user, std::string_view system, bool thinking);

}  // namespace engine
