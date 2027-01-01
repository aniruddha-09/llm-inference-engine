#include "unicode.h"

#include <algorithm>
#include <iterator>

#include "unicode_tables.inc"

namespace engine {
namespace {

// Hangul syllables are composed by arithmetic and are not in the tables.
constexpr uint32_t kS = 0xAC00, kL = 0x1100, kV = 0x1161, kT = 0x11A7, kLs = 19, kVs = 21, kTs = 28, kSs = kLs * kVs * kTs;

template <size_t N>
bool in_ranges(const Range (&table)[N], uint32_t cp) {
  const Range* r = std::upper_bound(std::begin(table), std::end(table), cp, [](uint32_t c, const Range& x) { return c < x.first; });
  return r != std::begin(table) && cp <= (r - 1)->last;
}

uint8_t combining_class(uint32_t cp) {
  const auto* r = std::lower_bound(std::begin(kClasses), std::end(kClasses), cp, [](const ClassRange& x, uint32_t c) { return x.last < c; });
  return r != std::end(kClasses) && cp >= r->first ? r->value : 0;
}

void decompose(uint32_t cp, std::vector<uint32_t>& out) {
  if (cp >= kS && cp < kS + kSs) {
    const uint32_t s = cp - kS;
    out.push_back(kL + s / (kVs * kTs));
    out.push_back(kV + s % (kVs * kTs) / kTs);
    if (s % kTs) out.push_back(kT + s % kTs);
    return;
  }
  const auto* d = std::lower_bound(std::begin(kDecompositions), std::end(kDecompositions), cp, [](const Decomposition& x, uint32_t c) { return x.from < c; });
  if (d == std::end(kDecompositions) || d->from != cp) { out.push_back(cp); return; }
  decompose(d->a, out);
  if (d->b) out.push_back(d->b);
}

uint32_t compose(uint32_t a, uint32_t b) {
  if (a >= kL && a < kL + kLs && b >= kV && b < kV + kVs) return kS + ((a - kL) * kVs + (b - kV)) * kTs;
  if (a >= kS && a < kS + kSs && (a - kS) % kTs == 0 && b > kT && b < kT + kTs) return a + (b - kT);
  const auto key = [](const Composition& c) { return uint64_t(c.a) << 32 | c.b; };
  const uint64_t want = uint64_t(a) << 32 | b;
  const auto* c = std::lower_bound(std::begin(kCompositions), std::end(kCompositions), want, [&](const Composition& x, uint64_t w) { return key(x) < w; });
  return c != std::end(kCompositions) && key(*c) == want ? c->to : 0;
}

}  // namespace

void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) { out += char(cp); return; }
  if (cp < 0x800) { out += char(0xC0 | cp >> 6); }
  else {
    if (cp < 0x10000) { out += char(0xE0 | cp >> 12); }
    else { out += char(0xF0 | cp >> 18); out += char(0x80 | (cp >> 12 & 63)); }
    out += char(0x80 | (cp >> 6 & 63));
  }
  out += char(0x80 | (cp & 63));
}

// Reads one character. len is how many bytes it takes, or how long the broken piece is.
static bool read_one(std::string_view s, uint32_t& cp, size_t& len, bool& cut) {
  const auto byte = [&](size_t i) { return static_cast<unsigned char>(s[i]); };
  const unsigned char c = byte(0);
  len = 1;
  cut = false;
  if (c < 0x80) { cp = c; return true; }
  const size_t n = c >= 0xC2 && c < 0xE0 ? 2 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xF0 && c < 0xF5 ? 4 : 0;
  if (!n) return false;
  cp = c & (0x7Fu >> n);
  for (size_t i = 1; i < n; ++i) {
    if (i >= s.size()) { cut = true; return false; }
    unsigned char low = 0x80, high = 0xBF;
    if (i == 1) {  // no overlong forms, no surrogates, nothing above U+10FFFF
      if (c == 0xE0) low = 0xA0;
      if (c == 0xED) high = 0x9F;
      if (c == 0xF0) low = 0x90;
      if (c == 0xF4) high = 0x8F;
    }
    if (byte(i) < low || byte(i) > high) return false;
    cp = cp << 6 | (byte(i) & 63u);
    len = i + 1;
  }
  return true;
}

std::vector<uint32_t> decode_utf8(std::string_view text) {
  std::vector<uint32_t> out;
  out.reserve(text.size());
  while (!text.empty()) {
    uint32_t cp = 0;
    size_t len = 0;
    bool cut = false;
    out.push_back(read_one(text, cp, len, cut) ? cp : 0xFFFD);
    text.remove_prefix(len);
  }
  return out;
}

std::string clean_utf8(std::string_view text) {
  std::string out;
  for (const uint32_t cp : decode_utf8(text)) append_utf8(out, cp);
  return out;
}

size_t incomplete_tail(std::string_view text) {
  for (size_t n = 1; n <= 3 && n <= text.size(); ++n) {
    uint32_t cp = 0;
    size_t len = 0;
    bool cut = false;
    const unsigned char c = static_cast<unsigned char>(text[text.size() - n]);
    if ((c & 0xC0) == 0x80) continue;
    read_one(text.substr(text.size() - n), cp, len, cut);
    return cut ? n : 0;
  }
  return 0;
}

bool is_letter(uint32_t cp) {
  if (cp < 0x80) return (cp | 32) >= 'a' && (cp | 32) <= 'z';
  return in_ranges(kLetters, cp);
}

bool is_number(uint32_t cp) {
  if (cp < 0x80) return cp >= '0' && cp <= '9';
  return in_ranges(kNumbers, cp);
}

bool is_space(uint32_t cp) {
  return (cp >= 9 && cp <= 13) || cp == 32 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
         cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

std::vector<uint32_t> nfc(std::vector<uint32_t> text) {
  // Nothing below U+0300 combines with anything, which is nearly all text.
  if (std::none_of(text.begin(), text.end(), [](uint32_t c) { return c >= 0x300; })) return text;
  std::vector<uint32_t> d;
  d.reserve(text.size());
  for (const uint32_t cp : text) decompose(cp, d);

  for (size_t i = 0; i < d.size();) {  // marks on one letter go into a fixed order
    if (!combining_class(d[i])) { ++i; continue; }
    size_t end = i;
    while (end < d.size() && combining_class(d[end])) ++end;
    std::stable_sort(d.begin() + long(i), d.begin() + long(end), [](uint32_t a, uint32_t b) { return combining_class(a) < combining_class(b); });
    i = end;
  }

  std::vector<uint32_t> out;
  out.reserve(d.size());
  size_t starter = SIZE_MAX;
  uint8_t last = 0;
  for (const uint32_t cp : d) {
    const uint8_t c = combining_class(cp);
    if (starter != SIZE_MAX) {
      const bool next_to_it = starter + 1 == out.size(), blocked = !next_to_it && last >= c;
      if (!blocked)
        if (const uint32_t both = compose(out[starter], cp)) { out[starter] = both; continue; }
    }
    if (!c) starter = out.size();
    last = c;
    out.push_back(cp);
  }
  return out;
}

}  // namespace engine
