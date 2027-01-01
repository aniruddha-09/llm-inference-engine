#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>

#include "json.h"
#include "model.h"
#include "tokenizer.h"
#include "unicode.h"

using namespace engine;

namespace {

constexpr const char* kHelp =
    R"(Usage: llm-engine <command> --model <folder> [options]

  generate   Answer a question
      --prompt <text>       The question
      --system <text>       Instructions that come first
      --max-tokens <n>      Stop after this many tokens (default 64)
      --think               Let the model think before it answers
      --no-cache            Read the whole text again for every token, to compare
      --raw                 Continue the text as it is, without the chat format
  tokenize   Read a JSON list of texts from stdin, print the token ids of each
  logits     Write the scores for every position as 32-bit floats
      --ids <1,2,3>         The tokens
      --out <file>          Where to write them
)";

struct Options {
  std::map<std::string, std::string> values;
  const std::string& need(const std::string& key) const {
    const auto it = values.find(key);
    if (it == values.end()) throw std::invalid_argument("--" + key + " is missing");
    return it->second;
  }
  std::string get(const std::string& key, const std::string& otherwise) const { return has(key) ? values.at(key) : otherwise; }
  bool has(const std::string& key) const { return values.contains(key); }
};

Options read_options(int argc, char** argv) {
  Options out;
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto one_of = [&](std::initializer_list<const char*> l) { return std::any_of(l.begin(), l.end(), [&](const char* s) { return arg == s; }); };
    if (one_of({"--think", "--raw", "--no-cache"})) out.values[arg.substr(2)] = "";
    else if (!one_of({"--model", "--prompt", "--system", "--max-tokens", "--ids", "--out"})) throw std::invalid_argument("unknown option " + arg);
    else if (++i >= argc) throw std::invalid_argument(arg + " needs a value");
    else out.values[arg.substr(2)] = argv[i];
  }
  return out;
}

int whole_number(const std::string& text) {
  size_t used = 0;
  int v = -1;
  try { v = std::stoi(text, &used); } catch (const std::exception&) { used = 0; }
  if (text.empty() || used != text.size() || v < 0) throw std::invalid_argument("\"" + text + "\" is not a whole number");
  return v;
}

int generate(const Options& o) {
  using Clock = std::chrono::steady_clock;
  const auto seconds = [](Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); };
  const std::string dir = o.need("model"), prompt = o.need("prompt");
  const int most = whole_number(o.get("max-tokens", "64"));
  const auto start = Clock::now();
  const Tokenizer tokenizer(dir + "/tokenizer.json");
  const Model model(dir);
  std::fprintf(stderr, "Loaded in %.1f s\n", seconds(start));

  std::vector<int32_t> ids = tokenizer.encode(o.has("raw") ? prompt : chat_prompt(prompt, o.get("system", ""), o.has("think")));
  const Config& config = model.config();
  if (ids.size() > config.max_positions) throw std::invalid_argument("the prompt is longer than the model allows");
  Cache cache(config, std::min(ids.size() + static_cast<size_t>(most), config.max_positions));
  const bool again = o.has("no-cache");
  const size_t prompt_size = ids.size();
  std::string waiting;  // the first bytes of a character whose end is still to come
  double reading = 0, writing = 0;
  int made = 0;
  while (made < most) {
    const auto begin = Clock::now();
    if (again) cache.truncate(0);
    const std::vector<float> logits = model.next_logits(std::span(ids).subspan(cache.size()), cache);
    const int32_t next = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    (made++ ? writing : reading) += seconds(begin);
    if (std::find(config.stop_ids.begin(), config.stop_ids.end(), next) != config.stop_ids.end()) break;
    ids.push_back(next);
    if (!tokenizer.is_special(next)) {
      waiting += tokenizer.bytes(next);
      const size_t ready = waiting.size() - incomplete_tail(waiting);
      std::cout << clean_utf8(std::string_view(waiting).substr(0, ready)) << std::flush;
      waiting.erase(0, ready);
    }
    if (ids.size() > cache.capacity()) break;  // the model cannot look further back
  }
  std::cout << clean_utf8(waiting) << std::endl;
  std::fprintf(stderr, "Prompt: %zu tokens, first token after %.2f s\n", prompt_size, reading);
  if (made > 1) std::fprintf(stderr, "Then: %d tokens in %.2f s, %.2f tokens per second\n", made - 1, writing, (made - 1) / std::max(writing, 1e-9));
  std::fprintf(stderr, "Cache: %.1f MB\n", static_cast<double>(cache.bytes()) / 1e6);
  return 0;
}

int tokenize(const Options& o) {
  const Tokenizer tokenizer(o.need("model") + "/tokenizer.json");
  const std::string in{std::istreambuf_iterator<char>(std::cin), {}};
  const Json texts = Json::parse(in);
  for (const Json& text : texts.array()) {
    const char* gap = "";
    for (const int32_t id : tokenizer.encode(text.string())) { std::cout << gap << id; gap = " "; }
    std::cout << '\n';
  }
  return 0;
}

int logits(const Options& o) {
  std::vector<int32_t> ids;
  const std::string& list = o.need("ids");
  for (size_t from = 0; from <= list.size();) {
    const size_t to = std::min(list.find(',', from), list.size());
    ids.push_back(whole_number(list.substr(from, to - from)));
    from = to + 1;
  }
  const std::string& path = o.need("out");
  const Model model(o.need("model"));
  Cache cache(model.config(), ids.size());
  const std::vector<float> out = model.all_logits(ids, cache);
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
  file.close();
  if (!file) throw std::runtime_error("cannot write " + path);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string command = argc > 1 ? argv[1] : "";
  try {
    if (command == "generate") return generate(read_options(argc, argv));
    if (command == "tokenize") return tokenize(read_options(argc, argv));
    if (command == "logits") return logits(read_options(argc, argv));
    const bool asked = command == "help" || command == "--help" || command == "-h";
    std::fputs(kHelp, asked ? stdout : stderr);
    return asked ? 0 : 2;
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "llm-engine: %s\n", e.what());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "llm-engine: %s\n", e.what());
    return 1;
  }
}
