#include "http.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <system_error>

#include "json.h"

namespace engine {
namespace {

using Clock = std::chrono::steady_clock;

const char* reason(int status) {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 411: return "Length Required";
    case 413: return "Content Too Large";
    case 415: return "Unsupported Media Type";
    case 431: return "Request Header Fields Too Large";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    case 505: return "HTTP Version Not Supported";
    default: return "Internal Server Error";
  }
}

std::string lower(std::string_view s) {
  std::string out(s);
  for (char& c : out)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
  return out;
}

std::string_view trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  return s;
}

bool is_token(std::string_view s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || std::strchr("!#$%&'*+-.^_`|~", c) != nullptr; }) && s.find('\0') == s.npos;
}

// Adds what has arrived to the buffer. False at the end, on an error, or when the time is over.
enum class Read { kSome, kClosed, kTimeout };
Read read_more(int fd, std::string& buffer, Clock::time_point until) {
  for (;;) {
    const auto left = std::chrono::ceil<std::chrono::milliseconds>(until - Clock::now()).count();
    if (left <= 0) return Read::kTimeout;
    pollfd p{fd, POLLIN, 0};
    const int ready = ::poll(&p, 1, static_cast<int>(left));
    if (ready < 0 && errno != EINTR) return Read::kClosed;
    if (ready <= 0) continue;
    char bytes[16384];
    const ssize_t n = ::recv(fd, bytes, sizeof bytes, 0);
    if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
    if (n <= 0) return Read::kClosed;
    buffer.append(bytes, static_cast<size_t>(n));
    return Read::kSome;
  }
}

}  // namespace

const std::string* HttpRequest::header(std::string_view name) const {
  for (const auto& [k, v] : headers)
    if (k == name) return &v;
  return nullptr;
}

bool HttpRequest::keep_alive() const {
  const std::string* c = header("connection");
  const std::string value = c ? lower(*c) : "";
  return http11 ? value.find("close") == value.npos : value.find("keep-alive") != value.npos;
}

HttpRequest parse_head(std::string_view head) {
  const auto line = [&] {
    const size_t end = std::min(head.find("\r\n"), head.size());
    const std::string_view out = head.substr(0, end);
    head.remove_prefix(std::min(end + 2, head.size()));
    return out;
  };
  HttpRequest r;
  const std::string_view first = line();
  const size_t a = first.find(' '), b = first.rfind(' ');
  if (a == first.npos || a == b) throw HttpError{400, "The first line is not HTTP"};
  const std::string_view target = first.substr(a + 1, b - a - 1), version = first.substr(b + 1);
  if (!is_token(first.substr(0, a)) || target.empty() || target.front() != '/' || std::any_of(target.begin(), target.end(), [](char c) { return c <= ' ' || c == 127; })) throw HttpError{400, "The first line is not HTTP"};
  if (version != "HTTP/1.1" && version != "HTTP/1.0") throw HttpError{505, "Only HTTP/1.1 and HTTP/1.0 are supported"};
  r.method = first.substr(0, a);
  r.path = target.substr(0, target.find('?'));
  r.http11 = version == "HTTP/1.1";
  while (!head.empty()) {
    const std::string_view h = line();
    const size_t colon = h.find(':');
    if (colon == h.npos || !is_token(h.substr(0, colon))) throw HttpError{400, "A header is broken"};
    const std::string_view value = trim(h.substr(colon + 1));
    if (std::any_of(value.begin(), value.end(), [](char c) { return c == '\r' || c == '\n' || c == '\0'; })) throw HttpError{400, "A header is broken"};
    r.headers.emplace_back(lower(h.substr(0, colon)), value);
  }
  return r;
}

size_t body_length(const HttpRequest& r, size_t limit) {
  // Two different answers to this question are how requests get smuggled past a proxy.
  if (r.header("transfer-encoding")) throw HttpError{501, "Send the body with a Content-Length"};
  const auto lengths = std::count_if(r.headers.begin(), r.headers.end(), [](const auto& h) { return h.first == "content-length"; });
  if (lengths > 1) throw HttpError{400, "There is more than one Content-Length"};
  if (lengths == 0) {
    if (r.method == "POST") throw HttpError{411, "Content-Length is missing"};
    return 0;
  }
  const std::string& text = *r.header("content-length");
  uint64_t n = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), n);
  if (text.empty() || end != text.data() + text.size() || error == std::errc::invalid_argument) throw HttpError{400, "Content-Length is not a number"};
  if (error != std::errc() || n > limit) throw HttpError{413, "The body is larger than " + std::to_string(limit) + " bytes"};
  return static_cast<size_t>(n);
}

bool HttpReply::write(std::string_view bytes) {
  while (!broken_ && !bytes.empty()) {
    const ssize_t n = ::send(fd_, bytes.data(), bytes.size(), MSG_NOSIGNAL);
    if (n > 0) bytes.remove_prefix(static_cast<size_t>(n));
    else if (n == 0 || errno != EINTR) broken_ = true;  // also when the client reads nothing for too long
  }
  return !broken_;
}

bool HttpReply::send(int status, std::string_view json, std::string_view more) {
  status_ = status;
  std::string out = "HTTP/1.1 " + std::to_string(status) + " " + reason(status) + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(json.size()) + "\r\n";
  out.append(more).append(keep_ ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n").append(json);
  return write(out);
}

bool HttpReply::start_events() {
  status_ = 200;
  if (!http11_) keep_ = false;  // before 1.1 only the end of the connection can end the answer
  return write(std::string("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n") + (http11_ ? "Transfer-Encoding: chunked\r\n" : "") + (keep_ ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n"));
}

bool HttpReply::event(std::string_view data) {
  const std::string text = "data: " + std::string(data) + "\n\n";
  if (!http11_) return write(text);
  char size[20];
  std::snprintf(size, sizeof size, "%zx\r\n", text.size());
  return write(size + text + "\r\n");
}

bool HttpReply::end_events() { return http11_ ? write("0\r\n\r\n") : !broken_; }

bool HttpReply::client_left() const {
  if (broken_) return true;
  pollfd p{fd_, POLLRDHUP, 0};
  return ::poll(&p, 1, 0) > 0 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR)) != 0;
}

HttpServer::HttpServer(const std::string& host, uint16_t port, Limits limits, Handler handler) : limits_(limits), handler_(std::move(handler)) {
  addrinfo hints{}, *list = nullptr;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_NUMERICSERV;
  if (const int e = ::getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &list)) throw std::runtime_error(host + ": " + ::gai_strerror(e));
  int error = 0;
  for (const addrinfo* a = list; a && listener_ < 0; a = a->ai_next) {
    const int fd = ::socket(a->ai_family, a->ai_socktype | SOCK_CLOEXEC, a->ai_protocol), on = 1;
    if (fd < 0) { error = errno; continue; }
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    if (::bind(fd, a->ai_addr, a->ai_addrlen) == 0 && ::listen(fd, 128) == 0) listener_ = fd;
    else { error = errno; ::close(fd); }
  }
  ::freeaddrinfo(list);
  if (listener_ < 0) throw std::system_error(error, std::generic_category(), "cannot listen on " + host + " port " + std::to_string(port));
  sockaddr_storage where{};
  socklen_t size = sizeof where;
  ::getsockname(listener_, reinterpret_cast<sockaddr*>(&where), &size);
  port_ = ntohs(where.ss_family == AF_INET6 ? reinterpret_cast<const sockaddr_in6&>(where).sin6_port : reinterpret_cast<const sockaddr_in&>(where).sin_port);
  wake_ = ::eventfd(0, EFD_CLOEXEC);
  if (wake_ < 0) { const int e = errno; ::close(listener_); throw std::system_error(e, std::generic_category(), "eventfd"); }
  thread_ = std::thread([this] { accept_loop(); });
}

HttpServer::~HttpServer() { stop(); }

void HttpServer::stop() {
  if (!thread_.joinable()) return;
  {
    const std::lock_guard lock(mutex_);
    stopping_ = true;
    for (const int fd : open_) ::shutdown(fd, SHUT_RDWR);
  }
  const uint64_t one = 1;
  [[maybe_unused]] const ssize_t n = ::write(wake_, &one, sizeof one);
  thread_.join();
  std::unique_lock lock(mutex_);
  gone_.wait(lock, [&] { return open_.empty(); });
  ::close(listener_);
  ::close(wake_);
}

void HttpServer::accept_loop() {
  for (;;) {
    pollfd p[2] = {{listener_, POLLIN, 0}, {wake_, POLLIN, 0}};
    {  // while every place is taken, new clients wait outside
      std::unique_lock lock(mutex_);
      if (stopping_) return;
      if (open_.size() >= limits_.connections) { gone_.wait_for(lock, std::chrono::milliseconds(50)); continue; }
    }
    if (::poll(p, 2, -1) < 0 || !(p[0].revents & POLLIN)) continue;
    const int fd = ::accept4(listener_, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0) {
      if (errno != EINTR && errno != ECONNABORTED) std::this_thread::sleep_for(std::chrono::milliseconds(50));  // out of files, most likely
      continue;
    }
    const int on = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);  // every token leaves at once
    const timeval patience{static_cast<time_t>(limits_.write.count() / 1000), static_cast<suseconds_t>(limits_.write.count() % 1000 * 1000)};
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &patience, sizeof patience);
    const auto leave = [this](int f) {
      const std::lock_guard lock(mutex_);
      open_.erase(f);
      ::close(f);
      gone_.notify_all();
    };
    {
      const std::lock_guard lock(mutex_);
      if (stopping_) { ::close(fd); return; }
      open_.insert(fd);
    }
    try {
      std::thread([this, fd, leave] { serve(fd); leave(fd); }).detach();
    } catch (const std::system_error&) { leave(fd); }
  }
}

void HttpServer::serve(int fd) {
  std::string buffer;
  const auto refuse = [&](const HttpError& e) {
    HttpRequest none;
    HttpReply reply(fd, none);
    reply.close_after();
    reply.send(e.status, R"({"error":{"message":)" + quote(e.message) + R"(,"type":"invalid_request_error","param":null,"code":null}})");
    // Closing with unread bytes would reset the connection, and the client might never see the answer.
    ::shutdown(fd, SHUT_WR);
    const auto until = Clock::now() + std::chrono::seconds(1);
    while (read_more(fd, buffer, until) == Read::kSome) buffer.clear();
  };
  for (;;) {
    HttpRequest request;
    try {
      if (buffer.empty() && read_more(fd, buffer, Clock::now() + limits_.idle) != Read::kSome) return;
      const auto until = Clock::now() + limits_.request;  // for the whole request, so that nobody can send it drop by drop
      const auto more = [&] {
        const Read r = read_more(fd, buffer, until);
        if (r == Read::kTimeout) throw HttpError{408, "The request took too long"};
        return r == Read::kSome;
      };
      size_t end;
      while ((end = buffer.find("\r\n\r\n")) == buffer.npos) {
        if (buffer.size() > limits_.head) throw HttpError{431, "The headers are too long"};
        if (!more()) return;
      }
      if (end > limits_.head) throw HttpError{431, "The headers are too long"};
      request = parse_head(std::string_view(buffer).substr(0, end));
      buffer.erase(0, end + 4);
      const size_t length = body_length(request, limits_.body);
      if (const std::string* e = request.header("expect"); e && lower(*e) == "100-continue" && buffer.size() < length)
        if (::send(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25, MSG_NOSIGNAL) < 0) return;
      while (buffer.size() < length)
        if (!more()) return;
      request.body = buffer.substr(0, length);
      buffer.erase(0, length);
    } catch (const HttpError& e) {
      refuse(e);
      return;
    }
    HttpReply reply(fd, request);
    try {
      handler_(request, reply);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "%s %s failed: %s\n", request.method.c_str(), request.path.c_str(), e.what());
      reply.close_after();
      if (reply.status() == 0) reply.send(500, R"({"error":{"message":"Something went wrong in the server","type":"server_error","param":null,"code":null}})");
    }
    if (!reply.keep()) return;
  }
}

}  // namespace engine
