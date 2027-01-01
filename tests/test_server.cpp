#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <map>
#include <memory>
#include <thread>

#include "api.h"
#include "cpu_model.h"
#include "http.h"
#include "json.h"
#include "sampler.h"
#include "test.h"
#include "text_stream.h"

using namespace engine;
using namespace std::chrono_literals;

namespace {

const std::string kDir = TEST_DATA "/tiny";

// A real server with the tiny model, on a free port.
struct TestServer {
  ThreadPool pool{2};
  CpuModel model{kDir, Format::kF32, pool};
  Tokenizer tokenizer{kDir + "/tokenizer.json"};
  Scheduler scheduler;
  Api api;
  HttpServer server;
  explicit TestServer(const std::string& key = "", size_t queue = 16, HttpServer::Limits limits = {})
      : scheduler(model, pool, {64, 4, queue, 16}), api(tokenizer, scheduler, {"tiny", key, {}}), server("127.0.0.1", 0, limits, [this](const HttpRequest& q, HttpReply& r) { api.handle(q, r); }) {}
};

struct Client {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  explicit Client(const TestServer& s) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(s.server.port());
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const timeval patience{10, 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &patience, sizeof patience);
    if (::connect(fd, reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0) throw std::runtime_error("cannot connect");
  }
  ~Client() { ::close(fd); }
  Client(const Client&) = delete;
  Client& operator=(const Client&) = delete;
  void send(const std::string& s) { if (::send(fd, s.data(), s.size(), MSG_NOSIGNAL) != ssize_t(s.size())) throw std::runtime_error("cannot send"); }
  std::string until(const std::string& end) {  // or until the server hangs up, if end is empty
    std::string out;
    char c[4096];
    for (ssize_t n; (end.empty() || out.find(end) == out.npos) && (n = ::recv(fd, c, sizeof c, 0)) > 0;) out.append(c, size_t(n));
    return out;
  }
};

std::string post(const std::string& body, const std::string& path = "/v1/completions", const std::string& more = "Connection: close\r\n") {
  return "POST " + path + " HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n" + more + "\r\n" + body;
}
std::string ask(const TestServer& s, const std::string& request) {
  Client c(s);
  c.send(request);
  return c.until("");
}
int status(const std::string& answer) { return answer.size() > 12 ? std::stoi(answer.substr(9, 3)) : 0; }
Json body(const std::string& answer) { return Json::parse(std::string_view(answer).substr(answer.find("\r\n\r\n") + 4)); }

// The events of a chunked stream.
std::vector<std::string> events(const std::string& answer) {
  std::string plain;
  for (size_t at = answer.find("\r\n\r\n") + 4; at < answer.size();) {
    const size_t line = answer.find("\r\n", at), n = std::stoul(answer.substr(at, line - at), nullptr, 16);
    plain += answer.substr(line + 2, n);
    at = line + 4 + n;
  }
  std::vector<std::string> out;
  for (size_t at = 0, end; (end = plain.find("\n\n", at)) != plain.npos; at = end + 2) {
    CHECK(plain.compare(at, 6, "data: ") == 0);
    out.push_back(plain.substr(at + 6, end - at - 6));
  }
  return out;
}

}  // namespace

TEST("json: quote can be read back") {
  const std::string text = std::string("a\"b\\c\n\t\x01/", 9) + '\0' + "\xE0\xA4\xAE";
  CHECK(Json::parse(quote(text)).string() == text);
}

TEST("sampler: greedy, top_k, top_p and the seed") {
  const std::vector<float> logits = {1, 3, 2, 3, -5};
  CHECK(Sampler({}).pick(logits) == 1);
  const auto count = [&](Sampling s) {
    std::map<int32_t, int> out;
    Sampler sampler(s);
    for (int i = 0; i < 20000; ++i) ++out[sampler.pick(logits)];
    return out;
  };
  auto all = count({.temperature = 1, .seed = 1});
  double total = 0;
  for (const float l : logits) total += std::exp(l);
  for (size_t i = 0; i < logits.size(); ++i) CHECK(std::abs(all[int32_t(i)] / 20000.0 - std::exp(logits[i]) / total) < 0.015);
  CHECK(count({.temperature = 1, .top_k = 2, .seed = 2}).size() == 2);
  CHECK(count({.temperature = 1, .top_p = 0.5f, .seed = 3}).size() == 2);  // the first two reach 0.84 together
  CHECK(count({.temperature = 1, .top_p = 0, .seed = 4}).size() == 1);
  CHECK(count({.temperature = 0.7f, .seed = 5}) == count({.temperature = 0.7f, .seed = 5}));
  CHECK(count({.temperature = 0.7f, .seed = 5}) != count({.temperature = 0.7f, .seed = 6}));
}

TEST("text stream: stop texts and half characters are held back") {
  const Tokenizer t(kDir + "/tokenizer.json");
  const auto run = [&](const std::string& text, std::vector<std::string> stops) {
    TextStream s(t, std::move(stops));
    std::string out;
    for (const char c : text) {  // one byte at a time is the hardest way
      for (const int32_t id : std::vector<int32_t>{[&] { for (int32_t i = 0;; ++i) if (!t.is_special(i) && t.bytes(i) == std::string_view(&c, 1)) return i; }()}) out += s.add(id);
      CHECK(out.find("STO") == out.npos || out.find("STOx") != out.npos);
    }
    return std::pair(out + s.finish(), s.stopped());
  };
  CHECK((run("one STOP two", {"STOP"}) == std::pair{std::string("one "), true}));
  CHECK((run("one STOx", {"STOP"}) == std::pair{std::string("one STOx"), false}));
  CHECK((run("aab", {"ab"}) == std::pair{std::string("a"), true}));
  CHECK((run("a b c", {"c", " b"}) == std::pair{std::string("a"), true}));
  CHECK((run("\xE0\xA4\xAE\xE0\xA4", {}) == std::pair{std::string("\xE0\xA4\xAE\xEF\xBF\xBD"), false}));
}

TEST("http: heads and body lengths") {
  const HttpRequest r = parse_head("POST /a?b=c HTTP/1.1\r\nHost: x\r\nX-Thing:  hello \r\nContent-Length: 12");
  CHECK(r.method == "POST" && r.path == "/a" && *r.header("x-thing") == "hello" && r.keep_alive() && body_length(r, 100) == 12);
  const auto code = [](const std::string& head) {
    try { const HttpRequest q = parse_head(head); return int(body_length(q, 100)) * 0; } catch (const HttpError& e) { return e.status; }
  };
  CHECK(code("GET / HTTP/1.1") == 0);
  for (const char* bad : {"", "GET", "GET /", "GET  HTTP/1.1", "GET x HTTP/1.1", "G@T / HTTP/1.1", "GET / HTTP/1.1\r\nA B: c", "GET / HTTP/1.1\r\nA : c", "GET / HTTP/1.1\r\n c", "GET / HTTP/1.1\r\nA: b\nC: d",
                          "POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1", "POST / HTTP/1.1\r\nContent-Length: -1", "POST / HTTP/1.1\r\nContent-Length: 1x", "POST / HTTP/1.1\r\nContent-Length:"}) CHECK(code(bad) == 400);
  CHECK(code("GET / HTTP/2.0") == 505);
  CHECK(code("POST / HTTP/1.1") == 411);
  CHECK(code("POST / HTTP/1.1\r\nContent-Length: 101") == 413);
  CHECK(code("POST / HTTP/1.1\r\nContent-Length: 99999999999999999999999") == 413);
  CHECK(code("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 5") == 501);
}

TEST("server: a completion is what the model says") {
  TestServer s;
  std::vector<int32_t> ids = s.tokenizer.encode("the train");
  Cache cache(s.model, 64);
  TextStream text(s.tokenizer, {});
  std::string want;
  const size_t prompt = ids.size();
  for (int i = 0; i < 10; ++i) {
    const auto logits = s.model.next_logits(std::span(ids).subspan(cache.size()), cache);
    ids.push_back(Sampler({}).pick(logits));
    if (ids.back() == 2) break;
    want += text.add(ids.back());
  }
  want += text.finish();
  const std::string answer = ask(s, post(R"({"model":"tiny","prompt":"the train","max_tokens":10,"temperature":0})"));
  CHECK(status(answer) == 200);
  const Json j = body(answer);
  CHECK(j["choices"].array()[0]["text"].string() == want);
  CHECK(j["usage"]["prompt_tokens"].integer() == int64_t(prompt));

  // The same as a stream, put together again.
  const auto list = events(ask(s, post(R"({"prompt":"the train","max_tokens":10,"temperature":0,"stream":true,"stream_options":{"include_usage":true}})")));
  CHECK(list.back() == "[DONE]");
  std::string together;
  for (size_t i = 0; i + 2 < list.size(); ++i) together += Json::parse(list[i])["choices"].array()[0]["text"].string();
  CHECK(together == want);
  CHECK(Json::parse(list[list.size() - 3])["choices"].array()[0]["finish_reason"].string() == j["choices"].array()[0]["finish_reason"].string());
  CHECK(Json::parse(list[list.size() - 2])["usage"]["completion_tokens"].integer() == j["usage"]["completion_tokens"].integer());
}

TEST("server: chat, and two requests on one connection") {
  TestServer s;
  Client c(s);
  for (int i = 0; i < 2; ++i) {
    c.send(post(R"({"messages":[{"role":"user","content":[{"type":"text","text":"Hi"}]}],"max_tokens":3,"seed":7,"temperature":1})", "/v1/chat/completions", ""));
    const std::string answer = c.until("}}");
    CHECK(status(answer) == 200);
    CHECK(body(answer)["choices"].array()[0]["message"]["role"].string() == "assistant");
  }
}

TEST("server: what it cannot do is refused, with the reason") {
  TestServer s;
  const auto chat = [&](const std::string& b) { return status(ask(s, post(b, "/v1/chat/completions"))); };
  for (const char* bad : {"", "[]", "{", "{}", R"({"messages":[]})", R"({"messages":"hi"})", R"({"messages":[{"role":"robot","content":"x"}]})", R"({"messages":[{"role":"user"}]})", R"({"messages":[{"role":"assistant","content":"x"}]})"}) CHECK(chat(bad) == 400);
  for (const char* more : {R"("n":2)", R"("tools":[{}])", R"("temperature":3)", R"("temperature":"hot")", R"("top_p":-1)", R"("max_tokens":0)", R"("max_tokens":1.5)", R"("stop":[""])", R"("stop":["a","b","c","d","e"])", R"("stream":1)", R"("presence_penalty":1)", R"("logprobs":true)", R"("response_format":{"type":"json_object"})", R"("stream_options":{})"})
    CHECK(chat(std::string(R"({"messages":[{"role":"user","content":"a"}],)") + more + "}") == 400);
  CHECK(chat(R"({"messages":[{"role":"user","content":"a"}],"model":"gpt"})") == 404);
  CHECK(chat(R"({"messages":[{"role":"user","content":")" + std::string(500, 'x') + R"("}]})") == 400);
  CHECK(chat(R"({"messages":[{"role":"user","content":"a"}],"max_tokens":1,"n":1,"tools":[],"stop":null,"user":"me"})") == 200);
  CHECK(status(ask(s, "GET /nothing HTTP/1.1\r\nConnection: close\r\n\r\n")) == 404);
  CHECK(status(ask(s, "GET /v1/completions HTTP/1.1\r\nConnection: close\r\n\r\n")) == 405);
  CHECK(status(ask(s, "POST /v1/completions HTTP/1.1\r\nContent-Type: text/plain\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")) == 415);
  CHECK(status(ask(s, "POST /v1/completions HTTP/1.1\r\nContent-Length: 9999999\r\n\r\n")) == 413);
  CHECK(status(ask(s, "GET / HTTP/1.1\r\nA: " + std::string(20000, 'a') + "\r\n\r\n")) == 431);
  CHECK(status(ask(s, "hello\r\n\r\n")) == 400);
}

TEST("server: the key") {
  TestServer s("secret");
  const auto models = [&](const std::string& h) { return status(ask(s, "GET /v1/models HTTP/1.1\r\n" + h + "Connection: close\r\n\r\n")); };
  CHECK(models("") == 401 && models("Authorization: Bearer secre\r\n") == 401 && models("Authorization: Bearer secrets\r\n") == 401 && models("Authorization: Bearer secret\r\n") == 200);
  CHECK(status(ask(s, "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n")) == 200);
}

TEST("server: a slow request is cut off") {
  HttpServer::Limits limits;
  limits.request = 100ms;
  limits.idle = 100ms;
  TestServer s("", 16, limits);
  CHECK(status(ask(s, "GET / HTT")) == 408);
  CHECK(ask(s, "").empty());
}

TEST("server: many clients at once, and some who leave") {
  TestServer s("", 100);
  std::atomic<int> good = 0;
  std::vector<std::thread> clients;
  for (int i = 0; i < 24; ++i)
    clients.emplace_back([&, i] {
      const std::string q = post(R"({"prompt":"a","max_tokens":20,"temperature":0,"stream":)" + std::string(i % 2 ? "true" : "false") + "}");
      if (i % 3 == 0) { Client c(s); c.send(q); return; }  // hangs up at once
      const std::string a = ask(s, q);
      if (status(a) == 200 && (i % 2 == 0 || a.find("[DONE]") != a.npos)) ++good;
    });
  for (std::thread& t : clients) t.join();
  CHECK(good == 16);
}

namespace {

struct Finished { std::vector<int32_t> tokens; Job::End end; };
Finished collect(Job& job) {
  Finished out{};
  for (;;) {
    const Job::Next n = job.next(10s);
    if (n.end) { out.end = *n.end; return out; }
    if (!n.token) throw std::runtime_error("nothing came for ten seconds");
    out.tokens.push_back(*n.token);
  }
}

// With random weights most tokens are as likely as any other, so nearly nothing stops by itself.
Generation order(int seed, size_t prompt, size_t most) {
  Generation g{{}, most, {.temperature = seed % 3 ? 1.0f : 0.0f, .top_p = 0.9f, .seed = uint64_t(seed)}};
  for (size_t i = 0; i < prompt; ++i) g.prompt.push_back(int32_t(3 + (size_t(seed) * 37 + i * 11) % 300));
  return g;
}

}  // namespace

TEST("scheduler: an answer is the same alone and among others") {
  ThreadPool pool(3);
  const CpuModel model(kDir, Format::kQ8, pool);
  const auto sizes = [](int i) { return std::pair(size_t(1 + i * 7 % 40), size_t(1 + i * 5 % 24)); };
  constexpr int kJobs = 40;
  std::vector<Finished> alone;
  {
    Scheduler one(model, pool, {64, 1, 0, 4, false});
    for (int i = 0; i < kJobs; ++i) alone.push_back(collect(*one.submit(order(i, sizes(i).first, sizes(i).second))));
  }
  ThreadPool other_pool(2);
  Scheduler many(model, other_pool, {64, 7, 1000, 40});
  std::vector<std::shared_ptr<Job>> jobs, leaving;
  for (int i = 0; i < kJobs; ++i) {
    jobs.push_back(many.submit(order(i, sizes(i).first, sizes(i).second)));
    leaving.push_back(many.submit(order(i + 500, 20, 40)));  // some leave in the middle
    if (i % 2) leaving.back()->cancel();
    if (i % 8 == 0) std::this_thread::sleep_for(2ms);
  }
  for (size_t i = 0; i < jobs.size(); ++i) {
    if (i == 10) for (const auto& j : leaving) j->cancel();
    const Finished f = collect(*jobs[i]);
    CHECK(f.tokens == alone[i].tokens && f.end == alone[i].end);
  }
}

TEST("scheduler: with too little memory the answers are the same") {
  ThreadPool pool(3);
  const CpuModel model(kDir, Format::kQ8, pool);
  constexpr int kJobs = 30;
  const auto make = [](int i) {  // some begin the same
    Generation g = order(i, size_t(1 + i * 7 % 20), size_t(30 + i % 10));
    if (i % 3 == 0) g.prompt = order(7, size_t(18 + i % 5), 1).prompt;
    return g;
  };
  std::vector<Finished> alone;
  {
    Scheduler one(model, pool, {64, 1, 0, 4, false});
    for (int i = 0; i < kJobs; ++i) alone.push_back(collect(*one.submit(make(i))));
  }
  for (const bool share : {false, true}) {
    Scheduler tight(model, pool, {64, 6, 100, 7, share});  // six requests need up to 24 blocks
    std::vector<std::shared_ptr<Job>> jobs;
    for (int i = 0; i < kJobs; ++i) jobs.push_back(tight.submit(make(i)));
    for (size_t i = 0; i < jobs.size(); ++i) {
      const Finished f = collect(*jobs[i]);
      CHECK(f.tokens == alone[i].tokens && f.end == alone[i].end);
    }
    const Scheduler::Stats s = tight.stats();
    CHECK(s.stepped_back > 0);
    CHECK(s.blocks_in_use == 0 && s.running == 0);  // everything was given back
    CHECK(share ? s.prompt_tokens_saved > 0 : s.prompt_tokens_saved == 0 && s.blocks_kept == 0);
  }
}

TEST("guesses: what came after the same tokens before") {
  using V = std::vector<int32_t>;
  CHECK((guess_next(V{1, 2, 3, 4, 9, 2, 3}, 2) == V{4, 9}));
  CHECK((guess_next(V{1, 2, 3, 7, 2, 3, 8, 2, 3}, 1) == V{8}));        // the newest
  CHECK((guess_next(V{1, 2, 3, 7, 5, 2, 3, 8, 1, 2, 3}, 1) == V{7}));  // but rather the longest
  CHECK((guess_next(V{5, 5, 5}, 4) == V{5}));
  CHECK(guess_next(V{1, 2, 3}, 4).empty() && guess_next(V{1, 2, 1}, 4).empty() && guess_next(V{1}, 4).empty() && guess_next(V{}, 4).empty());
}

TEST("scheduler: guesses never change an answer") {
  ThreadPool pool(2);
  const CpuModel model(kDir, Format::kQ8, pool);
  const auto make = [](int i) {
    Generation g = order(i, 6, 50);
    g.prompt.insert(g.prompt.end(), g.prompt.begin(), g.prompt.end() - 1);  // says everything twice
    if (i % 2) { g.sampling.temperature = 0.05f; }
    return g;
  };
  uint64_t right = 0;
  for (const size_t blocks : {size_t(40), size_t(7)}) {
    std::vector<std::vector<Finished>> answers;
    for (const size_t guesses : {0, 1, 8}) {
      Scheduler s(model, pool, {64, 5, 100, blocks, true, guesses});
      std::vector<std::shared_ptr<Job>> jobs;
      for (int i = 0; i < 24; ++i) jobs.push_back(s.submit(make(i)));
      answers.emplace_back();
      for (const auto& j : jobs) answers.back().push_back(collect(*j));
      const auto n = s.stats();
      CHECK(guesses ? n.guesses > 0 && n.guesses_right <= n.guesses : n.guesses == 0);
      CHECK(n.blocks_in_use == 0);
      right += n.guesses_right;
    }
    for (size_t k = 1; k < answers.size(); ++k)
      for (size_t i = 0; i < 24; ++i) CHECK(answers[k][i].tokens == answers[0][i].tokens && answers[k][i].end == answers[0][i].end);
  }
  CHECK(right > 0);
}

TEST("scheduler: the same prompt is only read once") {
  ThreadPool pool(1);
  const CpuModel model(kDir, Format::kF32, pool);
  Scheduler s(model, pool, {64, 8, 8, 32});
  const Generation g = order(3, 50, 2);
  std::vector<std::shared_ptr<Job>> jobs;
  for (int i = 0; i < 6; ++i) jobs.push_back(s.submit(g));
  const Finished first = collect(*jobs[0]);
  for (size_t i = 1; i < jobs.size(); ++i) {  // all at once, and still only the first one works for them
    CHECK(collect(*jobs[i]).tokens == first.tokens);
    CHECK(jobs[i]->saved() == 48);
  }
  CHECK(jobs[0]->saved() == 0);
  const auto later = s.submit(g);
  CHECK(collect(*later).tokens == first.tokens && later->saved() == 48);
  Generation other = g;
  other.prompt[20] += 1;  // from here on everything is different, also where the tokens are the same
  const auto changed = s.submit(other);
  (void)collect(*changed);
  CHECK(changed->saved() == 16);
}

TEST("scheduler: a short request does not wait for a long one") {
  ThreadPool pool(2);
  const CpuModel model(kDir, Format::kF32, pool);
  Scheduler s(model, pool, {64, 2, 4, 8});
  Generation g;
  for (int seed = 0; g.prompt.empty(); seed += 3)  // find an answer that does not stop by itself
    if (const auto o = order(seed, 4, 60); collect(*s.submit(o)).tokens.size() == 60) g = o;

  // The tiny model would be done before anybody could ask twice, so somebody else keeps its threads busy.
  std::atomic<bool> stop = false;
  std::thread brake([&] { while (!stop) { pool.run(2, [](size_t, size_t) { std::this_thread::sleep_for(300us); }); std::this_thread::sleep_for(50us); } });
  const auto slow = s.submit(g);
  const bool writing = slow->next(10s).token.has_value();
  (void)collect(*s.submit(order(1, 4, 1)));
  size_t rest = 0;
  while (slow->next(0ms).token) ++rest;
  stop = true;
  brake.join();
  CHECK(writing && rest < 50);  // the short one was done while the long one was still at work
  CHECK(collect(*slow).end == Job::End::kLength);
}

TEST("scheduler: queue, cancel and shutdown") {
  ThreadPool pool(1);
  const CpuModel model(kDir, Format::kF32, pool);
  auto scheduler = std::make_unique<Scheduler>(model, pool, Scheduler::Limits{64, 1, 2, 4});
  CHECK_THROWS(Scheduler(model, pool, {65, 1, 1, 8}));
  CHECK_THROWS(Scheduler(model, pool, {64, 0, 1, 8}));
  CHECK_THROWS(Scheduler(model, pool, {64, 1, 1, 3}));
  CHECK_THROWS(scheduler->submit({{}, 1, {}}));
  CHECK_THROWS(scheduler->submit({{1}, 64, {}}));
  std::vector<std::shared_ptr<Job>> jobs;
  for (int i = 0; i < 2000; ++i)  // much faster than the model
    if (auto j = scheduler->submit({{1, 2, 3}, 60, {}})) jobs.push_back(std::move(j));
  CHECK(jobs.size() >= 3 && jobs.size() < 2000);
  for (const auto& j : jobs) j->cancel();
  const auto last = scheduler->submit({{1, 2, 3}, 5, {}});  // cancelled ones take no place
  CHECK(last != nullptr);
  size_t tokens = 0;
  Job::Next n;
  while (!(n = last->next(10s)).end) ++tokens;
  CHECK((*n.end == Job::End::kLength && tokens == 5) || *n.end == Job::End::kStop);
  const auto open = scheduler->submit({{1, 2, 3}, 60, {}});
  scheduler.reset();
  do n = open->next(1s); while (!n.end);
  CHECK(!open->next(1s).token);
}
