#include "api.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <random>

#include "text_stream.h"

namespace engine {
namespace {

struct ApiError {
  int status;
  std::string message, param, code;
};

std::string error_json(const ApiError& e, std::string_view type) {
  const auto or_null = [](const std::string& s) { return s.empty() ? std::string("null") : quote(s); };
  return R"({"error":{"message":)" + quote(e.message) + R"(,"type":)" + quote(type) + R"(,"param":)" + or_null(e.param) + R"(,"code":)" + or_null(e.code) + "}}";
}

[[noreturn]] void refuse(const char* param, std::string why) { throw ApiError{400, std::string(param) + " " + std::move(why), param, ""}; }

const Json* given(const Json& body, const char* key) {
  const Json* v = body.find(key);
  return v && !v->is_null() ? v : nullptr;
}

// Reads a field, and names it if it has the wrong type.
template <class F>
auto read(const char* key, F f) {
  try { return f(); } catch (const std::runtime_error& e) {
    std::string why = e.what();
    if (why.starts_with("JSON: ")) why.erase(0, 6);
    refuse(key, "is wrong: " + why);
  }
}

double number(const Json& body, const char* key, double low, double high, double otherwise) {
  const Json* v = given(body, key);
  if (!v) return otherwise;
  const double n = read(key, [&] { return v->number(); });
  if (!(n >= low && n <= high)) refuse(key, "is out of range");
  return n;
}

int64_t whole(const Json& body, const char* key, int64_t low, int64_t high, int64_t otherwise) {
  const Json* v = given(body, key);
  if (!v) return otherwise;
  const int64_t n = read(key, [&] { return v->integer(); });
  if (n < low || n > high) refuse(key, "is out of range");
  return n;
}

bool flag(const Json& body, const char* key, bool otherwise) {
  const Json* v = given(body, key);
  return v ? read(key, [&] { return v->boolean(); }) : otherwise;
}

// Either a text, or a list of parts that are all text.
std::string content_of(const Json& message) {
  const Json& content = message["content"];
  if (!content.array_or_null()) return content.string();
  std::string out;
  for (const Json& part : content.array()) {
    if (part["type"].string() != "text") refuse("messages", "may only contain text");
    out += part["text"].string();
  }
  return out;
}

bool same_secret(std::string_view a, std::string_view b) {  // takes as long wherever the first difference is
  unsigned char off = a.size() != b.size();
  for (size_t i = 0; i < a.size(); ++i) off |= static_cast<unsigned char>(a[i] ^ (b.empty() ? 0 : b[i % b.size()]));
  return off == 0;
}

uint64_t random_number() {
  thread_local std::random_device device;
  return uint64_t(device()) << 32 | device();
}

}  // namespace

struct Api::Order {
  Generation generation;
  std::vector<std::string> stops;
  bool stream = false, usage = false;
};

Api::Order Api::read_order(const Json& body, bool chat) const {
  (void)read("body", [&] { return body.items().size(); });
  // Answers that leave these out would look right and be wrong.
  for (const char* key : {"tools", "functions", "logit_bias", "suffix", "audio"})
    if (const Json* v = given(body, key); v && !(v->array_or_null() && v->array_or_null()->empty())) refuse(key, "is not supported");
  for (const char* key : {"presence_penalty", "frequency_penalty"})
    if (number(body, key, -2, 2, 0) != 0) refuse(key, "is not supported");
  for (const char* key : {"n", "best_of"})
    if (whole(body, key, 1, 128, 1) != 1) refuse(key, "can only be 1");
  if (flag(body, "echo", false)) refuse("echo", "is not supported");
  if (const Json* v = given(body, "logprobs"); v && !(v->is_boolean() && !v->boolean())) refuse("logprobs", "is not supported");
  if (const Json* v = given(body, "response_format"); v && read("response_format", [&] { return (*v)["type"].string(); }) != "text") refuse("response_format", "can only be text");
  if (const Json* v = given(body, "model"))
    if (const std::string& name = read("model", [&]() -> const std::string& { return v->string(); }); name != options_.model_name) throw ApiError{404, "There is no model " + name + ", only " + options_.model_name, "model", "model_not_found"};

  Order o;
  o.stream = flag(body, "stream", false);
  if (const Json* v = given(body, "stream_options")) {
    if (!o.stream) refuse("stream_options", "needs stream");
    o.usage = read("stream_options", [&] { return flag(*v, "include_usage", false); });
  }
  if (const Json* v = given(body, "stop")) {
    read("stop", [&] {
      if (v->array_or_null()) for (const Json& s : v->array()) o.stops.push_back(s.string());
      else o.stops.push_back(v->string());
      return 0;
    });
    if (o.stops.size() > 4) refuse("stop", "can have at most 4 texts");
    if (std::any_of(o.stops.begin(), o.stops.end(), [](const auto& s) { return s.empty() || s.size() > 1000; })) refuse("stop", "has a text that is empty or too long");
  }
  Sampling& s = o.generation.sampling = options_.defaults;
  s.temperature = static_cast<float>(number(body, "temperature", 0, 2, s.temperature));
  s.top_p = static_cast<float>(number(body, "top_p", 0, 1, s.top_p));
  s.top_k = static_cast<int32_t>(whole(body, "top_k", -1, 1'000'000, s.top_k));
  s.seed = given(body, "seed") ? static_cast<uint64_t>(whole(body, "seed", -(1LL << 53), 1LL << 53, 0)) : random_number();

  if (chat) {
    std::vector<Message> messages;
    const Json* list = given(body, "messages");
    if (!list) refuse("messages", "is missing");
    read("messages", [&] {
      for (const Json& m : list->array()) {
        std::string role = m["role"].string();
        if (role == "developer") role = "system";
        if (role != "system" && role != "user" && role != "assistant") refuse("messages", "has an unknown role: " + role);
        messages.push_back({role, content_of(m)});
      }
      return 0;
    });
    if (messages.empty() || messages.back().role != "user") refuse("messages", "must end with one from the user");
    bool thinking = false;
    if (const Json* v = given(body, "chat_template_kwargs")) thinking = read("chat_template_kwargs", [&] { return flag(*v, "enable_thinking", false); });
    o.generation.prompt = tokenizer_.encode(chat_prompt(messages, thinking));
  } else {
    const Json* prompt = given(body, "prompt");
    if (!prompt) refuse("prompt", "is missing");
    o.generation.prompt = tokenizer_.encode(read("prompt", [&]() -> std::string_view { return prompt->string(); }));
    if (o.generation.prompt.empty()) refuse("prompt", "is empty");
  }
  const size_t size = o.generation.prompt.size(), context = scheduler_.context();
  if (size >= context) throw ApiError{400, "The prompt has " + std::to_string(size) + " tokens, and there is only room for " + std::to_string(context) + " with the answer", chat ? "messages" : "prompt", "context_length_exceeded"};
  const int64_t room = static_cast<int64_t>(context - size);
  const char* key = given(body, "max_completion_tokens") ? "max_completion_tokens" : "max_tokens";
  o.generation.max_tokens = static_cast<size_t>(std::min(room, whole(body, key, 1, 1LL << 40, chat ? room : 16)));
  return o;
}

void Api::complete(const HttpRequest& request, HttpReply& reply, bool chat) {
  using namespace std::chrono_literals;
  const std::string* type = request.header("content-type");
  // Web pages can send other types to any address without being asked. This one they cannot.
  if (!type || !type->starts_with("application/json")) throw ApiError{415, "Content-Type must be application/json", "", ""};
  Json body;
  try { body = Json::parse(request.body); } catch (const std::runtime_error& e) { throw ApiError{400, e.what(), "", ""}; }
  Order order = read_order(body, chat);
  const size_t prompt_tokens = order.generation.prompt.size();
  const std::shared_ptr<Job> job = scheduler_.submit(std::move(order.generation));
  if (!job) throw ApiError{503, "Too many requests are waiting. Try again in a moment", "", "overloaded"};
  struct Cancel { Job& job; ~Cancel() { job.cancel(); } } const cancel{*job};  // however this function ends

  char id[40];
  std::snprintf(id, sizeof id, "%s-%016llx", chat ? "chatcmpl" : "cmpl", static_cast<unsigned long long>(random_number()));
  const auto start = [&](const char* object) { return std::string(R"({"id":")") + id + R"(","object":")" + object + R"(","created":)" + std::to_string(std::time(nullptr)) + R"(,"model":)" + quote(options_.model_name); };
  const auto usage = [&](size_t made) {
    return R"("usage":{"prompt_tokens":)" + std::to_string(prompt_tokens) + R"(,"completion_tokens":)" + std::to_string(made) + R"(,"total_tokens":)" + std::to_string(prompt_tokens + made) + R"(,"prompt_tokens_details":{"cached_tokens":)" + std::to_string(job->saved()) + "}}";
  };
  const std::string head = start(chat ? "chat.completion.chunk" : "text_completion");
  const auto chunk = [&](const std::string& delta, const char* finish) {
    return reply.event(head + R"(,"choices":[{"index":0,)" + delta + R"(,"logprobs":null,"finish_reason":)" + (finish ? quote(finish) : "null") + "}]" + (order.usage ? R"(,"usage":null})" : "}"));
  };
  const auto delta = [&](const std::string& text) { return chat ? R"("delta":{"content":)" + quote(text) + "}" : R"("text":)" + quote(text); };
  if (order.stream && !(reply.start_events() && (!chat || chunk(R"("delta":{"role":"assistant","content":""})", nullptr)))) return;

  TextStream stream(tokenizer_, order.stops);
  std::string all;
  size_t made = 0;
  const char* finish = nullptr;
  while (!finish) {
    const Job::Next next = job->next(100ms);
    if (reply.client_left()) return;
    std::string text;
    if (next.token) {
      ++made;
      text = stream.add(*next.token);
      if (stream.stopped()) finish = "stop";
    } else if (next.end == Job::End::kStop || next.end == Job::End::kLength) {
      text = stream.finish();
      finish = next.end == Job::End::kStop ? "stop" : "length";
    } else if (next.end) {
      const ApiError e{next.end == Job::End::kFailed ? 500 : 503, next.end == Job::End::kFailed ? "The model failed" : "The server is shutting down", "", ""};
      if (!order.stream) throw e;
      reply.event(error_json(e, "server_error"));
      reply.close_after();
      reply.end_events();
      return;
    }
    if (text.empty()) continue;
    if (!order.stream) all += text;
    else if (!chunk(delta(text), nullptr)) return;
  }
  if (order.stream) {
    chunk(chat ? R"("delta":{})" : R"("text":"")", finish);
    if (order.usage) reply.event(head + R"(,"choices":[],)" + usage(made) + "}");
    reply.event("[DONE]");
    reply.end_events();
    return;
  }
  reply.send(200, start(chat ? "chat.completion" : "text_completion") + R"(,"choices":[{"index":0,)" + (chat ? R"("message":{"role":"assistant","content":)" + quote(all) + R"(,"refusal":null})" : R"("text":)" + quote(all)) +
                      R"(,"logprobs":null,"finish_reason":)" + quote(finish) + "}]," + usage(made) + "}");
}

void Api::handle(const HttpRequest& request, HttpReply& reply) {
  try {
    const auto only = [&](const char* method) {
      if (request.method != method) throw ApiError{405, request.path + " only takes " + method, "", ""};
    };
    if (request.path == "/health") { only("GET"); reply.send(200, R"({"status":"ok"})"); return; }
    if (!options_.key.empty()) {
      const std::string* given_key = request.header("authorization");
      if (!given_key || !same_secret(*given_key, "Bearer " + options_.key)) throw ApiError{401, "The API key is missing or wrong", "", "invalid_api_key"};
    }
    if (request.path == "/stats") {
      only("GET");
      const Scheduler::Stats s = scheduler_.stats();
      std::string out = "{";
      for (const auto& [name, value] : std::initializer_list<std::pair<const char*, uint64_t>>{{"running", s.running}, {"waiting", s.waiting}, {"blocks", s.blocks}, {"blocks_in_use", s.blocks_in_use}, {"blocks_kept", s.blocks_kept},
                                                                                              {"prompt_tokens", s.prompt_tokens}, {"prompt_tokens_saved", s.prompt_tokens_saved}, {"tokens", s.tokens}, {"stepped_back", s.stepped_back}, {"guesses", s.guesses}, {"guesses_right", s.guesses_right}})
        out += (out.size() > 1 ? "," : "") + quote(name) + ":" + std::to_string(value);
      reply.send(200, out + "}");
    } else if (request.path == "/v1/models") {
      only("GET");
      reply.send(200, R"({"object":"list","data":[{"id":)" + quote(options_.model_name) + R"(,"object":"model","created":0,"owned_by":"llm-inference-engine"}]})");
    } else if (request.path == "/v1/chat/completions" || request.path == "/v1/completions") {
      only("POST");
      complete(request, reply, request.path == "/v1/chat/completions");
    } else {
      throw ApiError{404, "There is nothing at " + request.path, "", ""};
    }
  } catch (const ApiError& e) {
    reply.send(e.status, error_json(e, e.status >= 500 ? "server_error" : "invalid_request_error"), e.status == 503 ? "Retry-After: 1\r\n" : "");
  }
}

}  // namespace engine
