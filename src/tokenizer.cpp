#include "tokenizer.h"

#include <algorithm>
#include <functional>
#include <queue>
#include <stdexcept>
#include <tuple>

#include "json.h"
#include "mapped_file.h"
#include "unicode.h"

namespace engine {
namespace {

// The exact pattern that split_words() stands for. Another one needs other code.
constexpr std::string_view kPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

uint64_t pair_key(int32_t a, int32_t b) { return uint64_t(uint32_t(a)) << 32 | uint32_t(b); }

// tokenizer.json writes every byte as a printable character. This is the way back.
std::unordered_map<uint32_t, unsigned char> byte_alphabet() {
  std::unordered_map<uint32_t, unsigned char> out;
  uint32_t next = 256;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    out[printable ? b : next++] = static_cast<unsigned char>(b);
  }
  return out;
}

bool is_newline(uint32_t c) { return c == '\r' || c == '\n'; }

// How long 's, 't, 're, 've, 'm, 'll or 'd is at the start of the text, or 0.
size_t contraction(std::span<const uint32_t> s) {
  if (s.size() < 2 || s[0] != '\'') return 0;
  const auto lower = [](uint32_t c) { return c == 0x17F ? uint32_t('s') : c >= 'A' && c <= 'Z' ? c + 32 : c; };  // U+017F is an old form of s
  const uint32_t a = lower(s[1]), b = s.size() > 2 ? lower(s[2]) : 0;
  if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
  return (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') ? 3 : 0;
}

}  // namespace

std::vector<size_t> split_words(std::span<const uint32_t> s) {
  std::vector<size_t> ends;
  const size_t n = s.size();
  const auto symbol = [](uint32_t c) { return !is_space(c) && !is_letter(c) && !is_number(c); };
  for (size_t i = 0; i < n;) {
    size_t e = i;
    if (const size_t k = contraction(s.subspan(i))) {
      e = i + k;
    } else if (is_letter(s[i]) || (!is_newline(s[i]) && !is_number(s[i]) && i + 1 < n && is_letter(s[i + 1]))) {
      for (e = i + 1; e < n && is_letter(s[e]);) ++e;
    } else if (is_number(s[i])) {
      e = i + 1;
    } else if (const size_t j = i + (s[i] == ' '); j < n && symbol(s[j])) {
      for (e = j; e < n && symbol(s[e]);) ++e;
      while (e < n && is_newline(s[e])) ++e;
    } else {
      size_t after_newline = 0;
      for (e = i; e < n && is_space(s[e]); ++e)
        if (is_newline(s[e])) after_newline = e + 1;
      if (after_newline) e = after_newline;
      else if (e < n && e - i > 1) --e;  // the last space belongs to the next word
    }
    ends.push_back(i = e);
  }
  return ends;
}

Tokenizer::Tokenizer(const std::string& path) {
  const MappedFile file(path);
  const Json root = Json::parse(file.text());
  const Json& model = root["model"];
  if (model["type"].string() != "BPE") throw std::runtime_error(path + ": only BPE tokenizers are supported");
  const auto& steps = root["pre_tokenizer"]["pretokenizers"].array();
  if (steps.empty() || steps[0]["pattern"]["Regex"].string() != kPattern || root["normalizer"]["type"].string() != "NFC")
    throw std::runtime_error(path + ": this tokenizer splits text in a way that is not supported");

  const auto set = [&](int64_t id, std::string bytes) {
    if (id < 0 || id > 10'000'000) throw std::runtime_error(path + ": impossible token id");
    if (size_t(id) >= tokens_.size()) { tokens_.resize(size_t(id) + 1); special_.resize(size_t(id) + 1); }
    tokens_[size_t(id)] = std::move(bytes);
  };
  const auto alphabet = byte_alphabet();
  std::unordered_map<std::string_view, int32_t> ids;  // by the text in the file, only needed for the merges
  for (const auto& [text, number] : model["vocab"].items()) {
    std::string raw;
    for (const uint32_t c : decode_utf8(text)) {
      const auto it = alphabet.find(c);
      if (it == alphabet.end()) throw std::runtime_error(path + ": a token is not made of bytes");
      raw += static_cast<char>(it->second);
    }
    const int64_t id = number.integer();
    set(id, std::move(raw));
    ids.emplace(text, static_cast<int32_t>(id));
  }
  std::fill(std::begin(byte_ids_), std::end(byte_ids_), -1);
  for (const auto& [text, id] : ids)
    if (const std::string& b = tokens_[size_t(id)]; b.size() == 1) byte_ids_[static_cast<unsigned char>(b[0])] = id;
  if (std::count(std::begin(byte_ids_), std::end(byte_ids_), -1)) throw std::runtime_error(path + ": not every byte has a token");

  int32_t rank = 0;
  const auto& merges = model["merges"].array();
  merges_.reserve(merges.size());
  for (const Json& m : merges) {
    const auto& parts = m.array();
    if (parts.size() != 2) throw std::runtime_error(path + ": a merge needs two parts");
    const auto a = ids.find(parts[0].string()), b = ids.find(parts[1].string()), both = ids.find(parts[0].string() + parts[1].string());
    if (a == ids.end() || b == ids.end() || both == ids.end()) throw std::runtime_error(path + ": a merge uses an unknown token");
    merges_.emplace(pair_key(a->second, b->second), Merge{rank++, both->second});
  }
  for (const Json& t : root["added_tokens"].array()) {
    const int64_t id = t["id"].integer();
    const std::string& text = t["content"].string();
    if (text.empty()) throw std::runtime_error(path + ": an added token is empty");
    set(id, text);
    special_[size_t(id)] = t["special"].boolean();
    added_.push_back({text, static_cast<int32_t>(id)});
  }
  // Where two of them begin at the same place, the longer one wins.
  std::stable_sort(added_.begin(), added_.end(), [](const Added& a, const Added& b) { return a.text.size() > b.text.size(); });
}

std::vector<int32_t> Tokenizer::encode(std::string_view text) const {
  const Piece all{std::string(text), true};
  return encode({&all, 1});
}

std::vector<int32_t> Tokenizer::encode(std::span<const Piece> pieces) const {
  std::vector<int32_t> out;
  std::string plain;  // goes on from one piece to the next, because a token may reach over the border
  for (const auto& [text, trusted] : pieces) {
    if (!trusted) { plain += text; continue; }
    for (size_t i = 0; i < text.size();) {
      const auto hit = std::find_if(added_.begin(), added_.end(), [&](const Added& a) { return text.compare(i, a.text.size(), a.text) == 0; });
      if (hit == added_.end()) { plain += text[i++]; continue; }
      encode_plain(plain, out);
      plain.clear();
      out.push_back(hit->id);
      i += hit->text.size();
    }
  }
  encode_plain(plain, out);
  return out;
}

void Tokenizer::encode_plain(std::string_view text, std::vector<int32_t>& out) const {
  const std::vector<uint32_t> chars = nfc(decode_utf8(text));
  size_t from = 0;
  std::string word;
  for (const size_t to : split_words(chars)) {
    word.clear();
    for (; from < to; ++from) append_utf8(word, chars[from]);
    encode_word(word, out);
  }
}

// Joins the pair with the lowest rank until no pair is left. The parts form a linked list
// and the pairs wait in a heap, so a very long word costs n log n and not n squared.
void Tokenizer::encode_word(std::string_view word, std::vector<int32_t>& out) const {
  struct Part { int32_t id, prev, next; };
  using Candidate = std::tuple<int32_t, int32_t, int32_t, int32_t>;  // rank, left part, and the two ids it was made for
  const int32_t n = static_cast<int32_t>(word.size());
  std::vector<Part> parts(word.size());
  for (int32_t i = 0; i < n; ++i) parts[size_t(i)] = {byte_ids_[static_cast<unsigned char>(word[size_t(i)])], i - 1, i + 1 < n ? i + 1 : -1};

  std::priority_queue<Candidate, std::vector<Candidate>, std::greater<>> waiting;
  const auto offer = [&](int32_t left) {
    if (left < 0 || parts[size_t(left)].next < 0) return;
    const int32_t a = parts[size_t(left)].id, b = parts[size_t(parts[size_t(left)].next)].id;
    if (const auto m = merges_.find(pair_key(a, b)); m != merges_.end()) waiting.emplace(m->second.rank, left, a, b);
  };
  for (int32_t i = 0; i < n; ++i) offer(i);
  while (!waiting.empty()) {
    const auto [rank, left, a, b] = waiting.top();
    waiting.pop();
    Part& l = parts[size_t(left)];
    if (l.id != a || l.next < 0 || parts[size_t(l.next)].id != b) continue;  // one of them was joined since
    Part& r = parts[size_t(l.next)];
    l.id = merges_.at(pair_key(a, b)).to;
    l.next = r.next;
    r.id = -1;
    if (l.next >= 0) parts[size_t(l.next)].prev = left;
    offer(l.prev);
    offer(left);
  }
  for (int32_t i = n ? 0 : -1; i >= 0; i = parts[size_t(i)].next) out.push_back(parts[size_t(i)].id);
}

std::string_view Tokenizer::bytes(int32_t id) const {
  return id >= 0 && size_t(id) < tokens_.size() ? std::string_view(tokens_[size_t(id)]) : std::string_view();
}

std::string Tokenizer::decode(std::span<const int32_t> ids) const {
  std::string out;
  for (const int32_t id : ids) out += bytes(id);
  return out;
}

bool Tokenizer::is_special(int32_t id) const { return id >= 0 && size_t(id) < special_.size() && special_[size_t(id)]; }

std::vector<Tokenizer::Piece> chat_prompt(std::span<const Message> messages, bool thinking) {
  std::vector<Tokenizer::Piece> out;
  for (const auto& [role, text] : messages) {
    std::string_view shown = text;
    if (role == "assistant")  // earlier thoughts are left out
      if (const size_t end = shown.rfind("</think>"); end != shown.npos) {
        shown.remove_prefix(end + 8);
        shown.remove_prefix(std::min(shown.find_first_not_of('\n'), shown.size()));
      }
    out.push_back({"<|im_start|>" + role + "\n", true});
    out.push_back({std::string(shown), false});
    out.push_back({"<|im_end|>\n", true});
  }
  out.push_back({thinking ? "<|im_start|>assistant\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n", true});
  return out;
}

}  // namespace engine
