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

  // Text, of which only the trusted parts may contain special tokens such as <|im_end|>.
  // Elsewhere those are ordinary letters, so nobody can end their own message and speak for another.
  struct Piece { std::string text; bool trusted; };
  std::vector<int32_t> encode(std::span<const Piece> pieces) const;
  std::vector<int32_t> encode(std::string_view text) const;  // all of it is trusted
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

struct Message { std::string role, text; };  // system, user or assistant

// A conversation in the chat format of Qwen3, ready for the answer. Without thinking, the
// model is handed an empty thought, so that it answers directly.
std::vector<Tokenizer::Piece> chat_prompt(std::span<const Message> messages, bool thinking);

}  // namespace engine
