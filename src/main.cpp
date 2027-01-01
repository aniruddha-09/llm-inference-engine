#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

#include "api.h"
#include "json.h"
#include "mapped_file.h"
#include "http.h"
#include "cpu_model.h"
#ifdef ENGINE_CUDA
#include "cuda.h"
#endif
#include "model.h"
#include "scheduler.h"
#include "text_stream.h"
#include "tokenizer.h"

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
  score      Measure how well the model predicts a text. Lower is better
      --file <file>         The text
      --tokens <n>          How much of it to read (default 8192)
      --out <file>          Also write one line for each token: the loss, and the best guess
  serve      Answer over HTTP, in the way of the OpenAI API
      --host <address>      Where to listen (default 127.0.0.1, which is only this computer)
      --port <n>            (default 8080)
      --context <n>         Most tokens of one conversation with its answer (default 2048)
      --together <n>        How many requests are worked on at once (default 8)
      --cache-mb <n>        Memory for what the model remembers, for everybody (default 1024)
      --no-sharing          Keep nothing of a text for others that begin the same
      --guesses <n>         Most tokens to guess ahead, 0 for none (default 8)
      --queue <n>           How many requests may wait (default 16)
      --name <name>         What the model is called (default: the name of its folder)
      If the variable ENGINE_API_KEY is set, every request needs that key
  tokenize   Read a JSON list of texts from stdin, print the token ids of each
      --chat                The list has conversations instead of texts
  logits     Write the scores for every position as 32-bit floats
      --ids <1,2,3>         The tokens
      --out <file>          Where to write them

For every command that uses the model:
      --weights <format>    f32, q8 or q4 (default q8)
      --threads <n>         Default: one for each processor
      --gpu                 Use the graphics card. Needs a build with -DENGINE_CUDA=ON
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
    if (one_of({"--think", "--raw", "--no-cache", "--chat", "--no-sharing", "--gpu"})) out.values[arg.substr(2)] = "";
    else if (!one_of({"--model", "--prompt", "--system", "--max-tokens", "--ids", "--out", "--file", "--tokens", "--weights", "--threads", "--host", "--port", "--context", "--together", "--cache-mb", "--guesses", "--queue", "--name"})) throw std::invalid_argument("unknown option " + arg);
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

struct Engine {
  ThreadPool pool;
  std::unique_ptr<Model> model;
  explicit Engine(const Options& o) : pool(threads(o)), model(load(o, pool)) {}
  static std::unique_ptr<Model> load(const Options& o, ThreadPool& pool) {
#ifdef ENGINE_CUDA
    if (o.has("gpu")) return cuda_model(o.need("model"), format(o), pool);
#else
    if (o.has("gpu")) throw std::invalid_argument("this program was built without -DENGINE_CUDA=ON, so it cannot use a graphics card");
#endif
    return std::make_unique<CpuModel>(o.need("model"), format(o), pool);
  }
  static size_t threads(const Options& o) { return o.has("threads") ? size_t(whole_number(o.get("threads", ""))) : std::max(1u, std::thread::hardware_concurrency()); }
  static Format format(const Options& o) {
    const std::string name = o.get("weights", "q8");
    if (const auto f = format_from(name)) return *f;
    throw std::invalid_argument("--weights must be f32, q8 or q4, not " + name);
  }
};

int generate(const Options& o) {
  using Clock = std::chrono::steady_clock;
  const auto seconds = [](Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); };
  const std::string dir = o.need("model"), prompt = o.need("prompt");
  const int most = whole_number(o.get("max-tokens", "64"));
  const auto start = Clock::now();
  const Tokenizer tokenizer(dir + "/tokenizer.json");
  const Engine engine(o);
  const Model& model = *engine.model;
  std::fprintf(stderr, "Loaded in %.1f s: %.0f MB of weights, %s\n", seconds(start), static_cast<double>(model.bytes()) / 1e6, model.where().c_str());

  std::vector<Message> messages;
  if (o.has("system")) messages.push_back({"system", o.get("system", "")});
  messages.push_back({"user", prompt});
  std::vector<int32_t> ids = o.has("raw") ? tokenizer.encode(prompt) : tokenizer.encode(chat_prompt(messages, o.has("think")));
  const Config& config = model.config();
  if (ids.size() > config.max_positions) throw std::invalid_argument("the prompt is longer than the model allows");
  Cache cache(model, std::min(ids.size() + static_cast<size_t>(most), config.max_positions));
  const bool again = o.has("no-cache");
  const size_t prompt_size = ids.size();
  TextStream stream(tokenizer, {});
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
    std::cout << stream.add(next) << std::flush;
    if (ids.size() > cache.capacity()) break;  // the model cannot look further back
  }
  std::cout << stream.finish() << std::endl;
  std::fprintf(stderr, "Prompt: %zu tokens, first token after %.2f s\n", prompt_size, reading);
  if (made > 1) std::fprintf(stderr, "Then: %d tokens in %.2f s, %.2f tokens per second\n", made - 1, writing, (made - 1) / std::max(writing, 1e-9));
  std::fprintf(stderr, "Cache: %.1f MB\n", static_cast<double>(BlockPool::blocks_for(cache.size()) * model.block_bytes()) / 1e6);
  return 0;
}

int serve(const Options& o) {
  // The signals must be blocked before any thread starts, so that only sigwait() gets them.
  sigset_t signals;
  sigemptyset(&signals);
  sigaddset(&signals, SIGINT);
  sigaddset(&signals, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &signals, nullptr);

  const std::string dir = o.need("model"), host = o.get("host", "127.0.0.1");
  const int port = whole_number(o.get("port", "8080"));
  if (port > 65535) throw std::invalid_argument("--port must be at most 65535");
  const Tokenizer tokenizer(dir + "/tokenizer.json");
  Engine engine(o);
  const Config& config = engine.model->config();
  const char* key = std::getenv("ENGINE_API_KEY");
  const auto folder = std::filesystem::weakly_canonical(dir).filename().string();
  const Scheduler::Limits limits{.context = std::min(size_t(whole_number(o.get("context", "2048"))), config.max_positions), .together = size_t(whole_number(o.get("together", "8"))), .waiting = size_t(whole_number(o.get("queue", "16"))), .blocks = size_t(whole_number(o.get("cache-mb", "1024"))) * 1024 * 1024 / engine.model->block_bytes(), .share = !o.has("no-sharing"), .guesses = size_t(whole_number(o.get("guesses", "8")))};
  Scheduler scheduler(*engine.model, engine.pool, limits);
  Api api(tokenizer, scheduler, {.model_name = o.get("name", folder), .key = key ? key : "", .defaults = config.sampling});
  HttpServer server(host, static_cast<uint16_t>(port), {}, [&](const HttpRequest& request, HttpReply& reply) {
    const auto start = std::chrono::steady_clock::now();
    api.handle(request, reply);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "%s %s %d %.0f ms\n", request.method.c_str(), request.path.c_str(), reply.status(), ms);
  });
  std::fprintf(stderr, "Serving %s on http://%s:%u/v1 (%s%s)\n", o.get("name", folder).c_str(), host.c_str(), server.port(), engine.model->where().c_str(), key && *key ? ", with a key" : "");
  std::fprintf(stderr, "Up to %zu requests at once with %zu tokens each, and cache memory for %zu tokens in all\n", limits.together, limits.context, limits.blocks * BlockPool::kTokens);
  int signal = 0;
  sigwait(&signals, &signal);
  std::fprintf(stderr, "Stopping\n");
  server.stop();
  return 0;
}

int tokenize(const Options& o) {
  const Tokenizer tokenizer(o.need("model") + "/tokenizer.json");
  const std::string in{std::istreambuf_iterator<char>(std::cin), {}};
  const Json texts = Json::parse(in);
  for (const Json& text : texts.array()) {
    const char* gap = "";
    std::vector<int32_t> ids;
    if (o.has("chat")) {
      std::vector<Message> messages;
      for (const Json& m : text.array()) messages.push_back({m["role"].string(), m["content"].string()});
      ids = tokenizer.encode(chat_prompt(messages, o.has("think")));
    } else {
      ids = tokenizer.encode(text.string());
    }
    for (const int32_t id : ids) { std::cout << gap << id; gap = " "; }
    std::cout << '\n';
  }
  return 0;
}

int score(const Options& o) {
  constexpr size_t kWindow = 512;
  const MappedFile text(o.need("file"));
  std::vector<int32_t> ids = Tokenizer(o.need("model") + "/tokenizer.json").encode(text.text());
  ids.resize(std::min(ids.size(), size_t(whole_number(o.get("tokens", "8192")))));
  if (ids.size() < 2) throw std::invalid_argument("the text is too short");
  const Engine engine(o);
  const size_t vocab = engine.model->config().vocab;
  Cache cache(*engine.model, std::min(kWindow, engine.model->config().max_positions));
  std::ofstream out;
  if (o.has("out")) out.open(o.get("out", ""));
  double sum = 0;
  size_t count = 0;
  for (size_t from = 0; from + 1 < ids.size(); from += cache.capacity()) {
    cache.truncate(0);
    const auto part = std::span(ids).subspan(from, std::min(cache.capacity(), ids.size() - from));
    std::vector<float> all = engine.model->all_logits(part, cache);
    for (size_t t = 0; t + 1 < part.size(); ++t) {
      const std::span<float> row(&all[t * vocab], vocab);
      const float top = *std::max_element(row.begin(), row.end());
      double total = 0;
      for (const float v : row) total += std::exp(static_cast<double>(v - top));
      const double loss = std::log(total) - static_cast<double>(row[size_t(part[t + 1])] - top);
      if (out.is_open()) out << loss << ' ' << std::max_element(row.begin(), row.end()) - row.begin() << '\n';
      sum += loss;
      ++count;
    }
  }
  out.close();
  if (o.has("out") && !out) throw std::runtime_error("cannot write " + o.get("out", ""));
  std::printf("%zu tokens, loss %.4f, perplexity %.3f\n", count, sum / static_cast<double>(count), std::exp(sum / static_cast<double>(count)));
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
  const Engine engine(o);
  const Model& model = *engine.model;
  Cache cache(model, ids.size());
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
    if (command == "serve") return serve(read_options(argc, argv));
    if (command == "tokenize") return tokenize(read_options(argc, argv));
    if (command == "score") return score(read_options(argc, argv));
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
