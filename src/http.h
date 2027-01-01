#pragma once
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace engine {

struct HttpRequest {
  std::string method, path, body;
  std::vector<std::pair<std::string, std::string>> headers;  // names in lower case
  bool http11 = true;
  const std::string* header(std::string_view name) const;
  bool keep_alive() const;
};

struct HttpError {
  int status;
  std::string message;
};

// The first line and the headers, without the empty line that ends them. Throws HttpError.
HttpRequest parse_head(std::string_view head);
// How long the body is. Throws HttpError if that is unclear or if it is too long.
size_t body_length(const HttpRequest& request, size_t limit);

// The way back to one client. Each call returns false once the client is gone.
class HttpReply {
 public:
  HttpReply(int fd, const HttpRequest& request) : fd_(fd), http11_(request.http11), keep_(request.keep_alive()) {}
  bool send(int status, std::string_view json, std::string_view more_headers = {});
  bool start_events();               // server-sent events follow
  bool event(std::string_view data);
  bool end_events();
  bool client_left() const;
  int status() const { return status_; }
  bool keep() const { return keep_ && !broken_; }
  void close_after() { keep_ = false; }

 private:
  bool write(std::string_view bytes);
  int fd_, status_ = 0;
  bool http11_, keep_, broken_ = false;
};

// HTTP/1.1, with one thread for each connection.
class HttpServer {
 public:
  using Handler = std::function<void(const HttpRequest&, HttpReply&)>;
  struct Limits {
    size_t connections = 64, head = 16 * 1024, body = 1024 * 1024;
    std::chrono::milliseconds idle{15000}, request{30000}, write{30000};
  };
  // Port 0 takes any free one.
  HttpServer(const std::string& host, uint16_t port, Limits limits, Handler handler);
  ~HttpServer();
  uint16_t port() const { return port_; }
  // Takes no more requests, hangs up, and waits for the handlers to return.
  void stop();

 private:
  void accept_loop();
  void serve(int fd);

  const Limits limits_;
  const Handler handler_;
  int listener_ = -1, wake_ = -1;
  uint16_t port_ = 0;
  std::mutex mutex_;
  std::condition_variable gone_;
  std::set<int> open_;
  bool stopping_ = false;
  std::thread thread_;
};

}  // namespace engine
