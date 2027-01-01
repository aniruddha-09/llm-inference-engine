#pragma once
#include <atomic>
#include <string>

#include "http.h"
#include "json.h"
#include "scheduler.h"
#include "tokenizer.h"

namespace engine {

// The part of the OpenAI API that this engine can keep: chat and plain completions,
// whole or as a stream. What it cannot do is refused and never silently ignored.
class Api {
 public:
  struct Options {
    std::string model_name, key;  // without a key everybody who can connect may use it
    Sampling defaults;
  };
  Api(const Tokenizer& tokenizer, Scheduler& scheduler, Options options) : tokenizer_(tokenizer), scheduler_(scheduler), options_(std::move(options)) {}
  void handle(const HttpRequest& request, HttpReply& reply);

 private:
  struct Order;
  Order read_order(const Json& body, bool chat) const;
  void complete(const HttpRequest& request, HttpReply& reply, bool chat);

  const Tokenizer& tokenizer_;
  Scheduler& scheduler_;
  const Options options_;
};

}  // namespace engine
