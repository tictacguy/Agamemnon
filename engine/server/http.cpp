#include <cstdint>
#include "http.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <sstream>
#include <thread>

#include "aga/json.hpp"
#include "aga/log.hpp"

namespace aga {

namespace {

constexpr size_t kMaxHeaderBytes = 64u << 10;

#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;  // a closed peer must not raise SIGPIPE
#else
constexpr int kSendFlags = 0;             // macOS: SO_NOSIGPIPE is set per socket
#endif

const char* reason(int status) {
  switch (status) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 413: return "Payload Too Large";
    case 415: return "Unsupported Media Type";
    case 429: return "Too Many Requests";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    default:  return "Status";
  }
}

std::string lower(std::string s) {
  for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t");
  return s.substr(a, b - a + 1);
}

void set_timeout(int fd, int opt, double seconds) {
  if (seconds < 0.001) seconds = 0.001;
  timeval tv{};
  tv.tv_sec = static_cast<time_t>(seconds);
  tv.tv_usec = static_cast<suseconds_t>((seconds - static_cast<double>(tv.tv_sec)) * 1e6);
  setsockopt(fd, SOL_SOCKET, opt, &tv, sizeof(tv));
}

bool all_digits(const std::string& s, size_t from = 0) {
  if (s.size() <= from) return false;
  return std::all_of(s.begin() + static_cast<std::ptrdiff_t>(from), s.end(),
                     [](char c) { return c >= '0' && c <= '9'; });
}

bool constant_time_equal(const std::string& a, const std::string& b) {
  const size_t n = std::max(a.size(), b.size());
  unsigned char diff = a.size() == b.size() ? 0 : 1;
  for (size_t i = 0; i < n; ++i) {
    unsigned char x = i < a.size() ? static_cast<unsigned char>(a[i]) : 0;
    unsigned char y = i < b.size() ? static_cast<unsigned char>(b[i]) : 0;
    diff |= static_cast<unsigned char>(x ^ y);
  }
  return diff == 0;
}

// Reads one request within the deadline and size limits. Returns 0 on success
// or the HTTP status to answer with (-1: connection gone, answer nothing).
int read_request(int fd, HttpRequest& req, const HttpOptions& o) {
  using clock = std::chrono::steady_clock;
  const auto deadline = clock::now() + std::chrono::seconds(o.request_timeout_s);
  char tmp[4096];
  // recv() with the remaining time as timeout; slow-drip clients hit the deadline.
  auto recv_some = [&](std::string& into) -> int {
    const double left = std::chrono::duration<double>(deadline - clock::now()).count();
    if (left <= 0) return 408;
    set_timeout(fd, SO_RCVTIMEO, left);
    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n > 0) { into.append(tmp, static_cast<size_t>(n)); return 0; }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return 408;
    return -1;
  };

  std::string buf;
  size_t header_end = std::string::npos;
  while (header_end == std::string::npos) {
    if (int rc = recv_some(buf)) return rc;
    header_end = buf.find("\r\n\r\n");
    if (header_end == std::string::npos && buf.size() > kMaxHeaderBytes) return 431;
  }
  if (header_end > kMaxHeaderBytes) return 431;

  std::istringstream hs(buf.substr(0, header_end));
  std::string line;
  std::getline(hs, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  {
    std::istringstream ls(line);
    std::string target, version;
    ls >> req.method >> target >> version;
    if (req.method.empty() || target.empty() || target[0] != '/' ||
        version.rfind("HTTP/1.", 0) != 0)
      return 400;
    auto q = target.find('?');
    if (q == std::string::npos) req.path = target;
    else { req.path = target.substr(0, q); req.query = target.substr(q + 1); }
  }

  bool have_length = false;
  size_t content_length = 0;
  while (std::getline(hs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    auto colon = line.find(':');
    if (colon == std::string::npos || colon == 0) return 400;
    std::string k = lower(line.substr(0, colon));
    std::string v = trim(line.substr(colon + 1));
    if (k == "content-length") {
      // Digits only, bounded, and consistent if repeated (request smuggling).
      if (v.size() > 12 || !all_digits(v)) return 400;
      const size_t n = std::stoull(v);
      if (have_length && n != content_length) return 400;
      have_length = true;
      content_length = n;
    } else if (k == "transfer-encoding") {
      return 501;  // chunked request bodies are not supported
    }
    req.headers[k] = v;
  }
  if (content_length > o.max_body_bytes) return 413;

  std::string body = buf.substr(header_end + 4);
  while (body.size() < content_length) {
    int rc = recv_some(body);
    if (rc == -1) return 400;  // peer closed before sending the declared body
    if (rc) return rc;
  }
  if (body.size() > content_length) body.resize(content_length);  // no pipelining
  req.body = std::move(body);
  return 0;
}

}  // namespace

// ---------------------------------------------------------------------------
// ResponseWriter
// ---------------------------------------------------------------------------
void ResponseWriter::send_all(const char* data, size_t len) {
  while (len > 0 && alive_) {
    ssize_t n = ::send(fd_, data, len, kSendFlags);
    if (n <= 0) { alive_ = false; return; }
    data += n;
    len -= static_cast<size_t>(n);
  }
}

void ResponseWriter::add_header(const std::string& name, const std::string& value) {
  extra_ += name + ": " + value + "\r\n";
}

void ResponseWriter::text(int status, const std::string& content_type,
                          const std::string& body) {
  std::ostringstream os;
  os << "HTTP/1.1 " << status << " " << reason(status) << "\r\n"
     << "Content-Type: " << content_type << "\r\n"
     << "Content-Length: " << body.size() << "\r\n"
     << extra_
     << "Connection: close\r\n\r\n"
     << body;
  std::string s = os.str();
  send_all(s.data(), s.size());
}

void ResponseWriter::json(int status, const std::string& body) {
  text(status, "application/json", body);
}

void ResponseWriter::error(int status, const std::string& message, const std::string& type) {
  Json e = Json::object();
  e["message"] = message;
  e["type"] = type;
  Json root = Json::object();
  root["error"] = e;
  json(status, root.dump());
}

void ResponseWriter::begin_stream(int status, const std::string& content_type) {
  streaming_ = true;
  std::ostringstream os;
  os << "HTTP/1.1 " << status << " " << reason(status) << "\r\n"
     << "Content-Type: " << content_type << "\r\n"
     << "Cache-Control: no-cache\r\n"
     << extra_
     << "Connection: close\r\n\r\n";
  std::string s = os.str();
  send_all(s.data(), s.size());
}

void ResponseWriter::write(const std::string& data) { send_all(data.data(), data.size()); }

void ResponseWriter::write_sse(const std::string& data) {
  std::string frame = "data: " + data + "\n\n";
  send_all(frame.data(), frame.size());
}

void ResponseWriter::end_stream() { /* connection closed by caller */ }

// ---------------------------------------------------------------------------
// HttpServer
// ---------------------------------------------------------------------------
bool HttpServer::is_loopback(const std::string& host) {
  if (host == "localhost") return true;
  in_addr a{};
  if (inet_pton(AF_INET, host.c_str(), &a) != 1) return false;
  return (ntohl(a.s_addr) >> 24) == 127;
}

// When bound to loopback, only accept requests addressed to a loopback name.
// A browser tricked by DNS rebinding sends the attacker's hostname here.
bool HttpServer::host_allowed(const std::string& host_header) const {
  if (!loopback_) return true;
  std::string h = lower(host_header);
  if (h.rfind("[::1]", 0) == 0) {
    h = h.substr(5);
    return h.empty() || (h[0] == ':' && all_digits(h, 1));
  }
  auto colon = h.find(':');
  if (colon != std::string::npos) {
    std::string port = h.substr(colon + 1);
    if (!all_digits(port)) return false;
    h = h.substr(0, colon);
  }
  return is_loopback(h);
}

void HttpServer::handle_connection(int client_fd) {
  std::string extra;
  if (!opts_.cors_origin.empty())
    extra = "Access-Control-Allow-Origin: " + opts_.cors_origin + "\r\nVary: Origin\r\n";
  ResponseWriter rw(client_fd, extra);
  HttpRequest req;

  const int rc = read_request(client_fd, req, opts_);
  if (rc > 0) {
    rw.error(rc, reason(rc));
    return;
  }
  if (rc < 0) return;

  if (!host_allowed(req.header("host"))) {
    rw.error(403, "host not allowed");
    return;
  }
  if (req.method == "OPTIONS") {
    if (opts_.cors_origin.empty()) { rw.error(405, "CORS is not enabled"); return; }
    rw.add_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    rw.add_header("Access-Control-Allow-Headers", "Authorization, Content-Type");
    rw.add_header("Access-Control-Max-Age", "600");
    rw.text(204, "text/plain", "");
    return;
  }

  auto it = routes_.find(req.method + " " + req.path);
  const bool open = it != routes_.end() && it->second.open;
  if (!opts_.api_token.empty() && !open) {
    const std::string auth = req.header("authorization");
    const bool ok = auth.size() > 7 && lower(auth.substr(0, 7)) == "bearer " &&
                    constant_time_equal(trim(auth.substr(7)), opts_.api_token);
    if (!ok) {
      rw.add_header("WWW-Authenticate", "Bearer");
      rw.error(401, "missing or invalid API token", "authentication_error");
      return;
    }
  }
  if (it == routes_.end()) {
    rw.error(404, "not found");
    return;
  }
  if (req.method == "POST") {
    // JSON only: this also rules out CORS "simple" requests from web pages.
    std::string ct = lower(req.header("content-type"));
    ct = trim(ct.substr(0, ct.find(';')));
    if (ct != "application/json") {
      rw.error(415, "Content-Type must be application/json");
      return;
    }
  }
  try {
    it->second.handler(req, rw);
  } catch (const std::exception& e) {
    AGA_ERROR("handler exception on %s %s: %s", req.method.c_str(), req.path.c_str(), e.what());
    if (!rw.streaming()) rw.error(500, "internal error", "server_error");
  }
}

bool HttpServer::listen(const std::string& host, int port) {
  const std::string addr_str = host == "localhost" ? "127.0.0.1" : host;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (port <= 0 || port > 65535 || inet_pton(AF_INET, addr_str.c_str(), &addr.sin_addr) != 1) {
    AGA_ERROR("invalid listen address %s:%d (use an IPv4 address, e.g. 127.0.0.1)", host.c_str(), port);
    return false;
  }
  loopback_ = is_loopback(addr_str);

  int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (server_fd < 0) { AGA_ERROR("socket() failed"); return false; }
  int opt = 1;
  setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  if (bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    AGA_ERROR("bind(%s:%d) failed: %s", host.c_str(), port, std::strerror(errno));
    ::close(server_fd);
    return false;
  }
  if (::listen(server_fd, 64) < 0) { AGA_ERROR("listen() failed"); ::close(server_fd); return false; }

  AGA_INFO("HTTP server listening on %s:%d", addr_str.c_str(), port);
  while (true) {
    int client_fd = ::accept(server_fd, nullptr, nullptr);
    if (client_fd < 0) {
      // EMFILE and friends: back off instead of spinning.
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    int one = 1;
    setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    set_timeout(client_fd, SO_SNDTIMEO, opts_.send_timeout_s);
    if (active_.fetch_add(1) >= opts_.max_connections) {
      active_.fetch_sub(1);
      set_timeout(client_fd, SO_SNDTIMEO, 1);
      ResponseWriter(client_fd, "Retry-After: 5\r\n").error(503, "too many connections", "server_error");
      ::close(client_fd);
      continue;
    }
    std::thread([this, client_fd] {
      handle_connection(client_fd);
      ::close(client_fd);
      active_.fetch_sub(1);
    }).detach();
  }
  ::close(server_fd);
  return true;
}

}  // namespace aga
