// http.hpp — minimal blocking HTTP/1.1 server (no external dependencies).
//
// Deliberately small: enough to serve a JSON API and Server-Sent-Events streams.
// Each connection is handled on its own thread; responses are close-delimited
// (Connection: close), which keeps SSE streaming trivial.
#pragma once
#include <functional>
#include <map>
#include <string>

namespace aga {

struct HttpRequest {
  std::string method;
  std::string path;
  std::string query;
  std::string body;
  std::map<std::string, std::string> headers;

  std::string header(const std::string& k, const std::string& def = "") const {
    auto it = headers.find(k);
    return it == headers.end() ? def : it->second;
  }
};

// Handed to each handler. Call json()/text() for a one-shot response, or
// begin_stream() + write()/... for SSE.
class ResponseWriter {
 public:
  explicit ResponseWriter(int fd) : fd_(fd) {}

  void json(int status, const std::string& body);
  void text(int status, const std::string& content_type, const std::string& body);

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
  bool streaming_ = false;
  bool headers_sent_ = false;
  bool alive_ = true;
};

class HttpServer {
 public:
  using Handler = std::function<void(const HttpRequest&, ResponseWriter&)>;

  void route(const std::string& method, const std::string& path, Handler h) {
    routes_[method + " " + path] = std::move(h);
  }
  void get(const std::string& path, Handler h) { route("GET", path, std::move(h)); }
  void post(const std::string& path, Handler h) { route("POST", path, std::move(h)); }

  // Blocks serving forever. Returns false if the socket could not be bound.
  bool listen(const std::string& host, int port);

 private:
  void handle_connection(int client_fd);
  std::map<std::string, Handler> routes_;
};

}  // namespace aga
