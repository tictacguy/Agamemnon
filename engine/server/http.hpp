// http.hpp — minimal blocking HTTP/1.1 server (no external dependencies).
//
// Deliberately small: enough to serve a JSON API and Server-Sent-Events streams.
// Each connection is handled on its own thread; responses are close-delimited
// (Connection: close), which keeps SSE streaming trivial.
//
// The request is untrusted input. The server enforces, before any handler runs:
// size and time limits on the request, a cap on concurrent connections, an
// optional bearer token, a Host check when bound to loopback (DNS rebinding),
// JSON-only POST bodies (no CORS "simple" requests), and CORS only when an
// origin is configured.
#pragma once
#include <atomic>
#include <cstddef>
#include <functional>
#include <map>
#include <string>

namespace aga {

struct HttpRequest {
  std::string method;
  std::string path;
  std::string query;
  std::string body;
  std::map<std::string, std::string> headers;  // names lowercased

  std::string header(const std::string& k, const std::string& def = "") const {
    auto it = headers.find(k);
    return it == headers.end() ? def : it->second;
  }
};

struct HttpOptions {
  std::string api_token;        // non-empty: require "Authorization: Bearer <token>"
  std::string cors_origin;      // non-empty: allow this origin ("*" for any)
  size_t max_body_bytes = 4u << 20;
  int max_connections = 64;
  int request_timeout_s = 30;   // whole request (headers + body) must arrive in time
  int send_timeout_s = 60;      // a client that stops reading is dropped
};

// Handed to each handler. Call json()/text()/error() for a one-shot response,
// or begin_stream() + write()/... for SSE.
class ResponseWriter {
 public:
  ResponseWriter(int fd, std::string extra_headers) : fd_(fd), extra_(std::move(extra_headers)) {}

  void json(int status, const std::string& body);
  void text(int status, const std::string& content_type, const std::string& body);
  // OpenAI-style error body: {"error":{"message":..,"type":..}}, safely escaped.
  void error(int status, const std::string& message, const std::string& type = "invalid_request_error");
  void add_header(const std::string& name, const std::string& value);

  // Start a streaming response (SSE). After this, use write()/write_sse().
  void begin_stream(int status = 200,
                    const std::string& content_type = "text/event-stream");
  void write(const std::string& data);          // raw bytes
  void write_sse(const std::string& data);       // "data: <data>\n\n"
  void end_stream();

  bool streaming() const { return streaming_; }
  bool alive() const { return alive_; }

 private:
  void send_all(const char* data, size_t len);
  int fd_;
  std::string extra_;  // pre-formatted "Name: value\r\n" lines
  bool streaming_ = false;
  bool alive_ = true;
};

class HttpServer {
 public:
  using Handler = std::function<void(const HttpRequest&, ResponseWriter&)>;

  explicit HttpServer(HttpOptions opts = {}) : opts_(std::move(opts)) {}

  // `open` routes skip the bearer token check (liveness probes).
  void route(const std::string& method, const std::string& path, Handler h, bool open = false) {
    routes_[method + " " + path] = Route{std::move(h), open};
  }
  void get(const std::string& path, Handler h, bool open = false) {
    route("GET", path, std::move(h), open);
  }
  void post(const std::string& path, Handler h) { route("POST", path, std::move(h)); }

  // Blocks serving forever. Returns false if the address is invalid or the
  // socket could not be bound.
  bool listen(const std::string& host, int port);

  // True for "localhost" and 127.0.0.0/8.
  static bool is_loopback(const std::string& host);

 private:
  struct Route { Handler handler; bool open; };
  void handle_connection(int client_fd);
  bool host_allowed(const std::string& host_header) const;
  HttpOptions opts_;
  std::map<std::string, Route> routes_;
  bool loopback_ = true;
  std::atomic<int> active_{0};
};

}  // namespace aga
