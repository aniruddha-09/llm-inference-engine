#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace engine {

void append_utf8(std::string& out, uint32_t cp);
// Broken bytes become U+FFFD, one for each maximal broken piece.
std::vector<uint32_t> decode_utf8(std::string_view text);
// The same text with every broken piece replaced by U+FFFD, so that it is always valid.
std::string clean_utf8(std::string_view text);
// How many bytes at the end belong to a character that is not complete yet.
size_t incomplete_tail(std::string_view text);

bool is_letter(uint32_t cp);  // \p{L}
bool is_number(uint32_t cp);  // \p{N}
bool is_space(uint32_t cp);   // \s

// Unicode normalization form C: "e" followed by an accent becomes one character.
std::vector<uint32_t> nfc(std::vector<uint32_t> text);

}  // namespace engine
