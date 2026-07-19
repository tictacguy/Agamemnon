#include <cstdint>
#include "http.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <thread>

#include "aga/log.hpp"

namespace aga {

// ---------------------------------------------------------------------------
// ResponseWriter
// ---------------------------------------------------------------------------
void ResponseWriter::send_all(const char* data, size_t len) {
  while (len > 0 && alive_) {
    ssize_t n = ::send(fd_, data, len, 0);
    if (n <= 0) { alive_ = false; return; }
    data += n;
    len -= static_cast<size_t>(n);
  }
}

void ResponseWriter::text(int status, const std::string& content_type,
                          const std::string& body) {
  std::ostringstream os;
  os << "HTTP/1.1 " << status << " OK\r\n"
     << "Content-Type: " << content_type << "\r\n"
     << "Content-Length: " << body.size() << "\r\n"
     << "Access-Control-Allow-Origin: *\r\n"
     << "Connection: close\r\n\r\n"
     << body;
  std::string s = os.str();
  send_all(s.data(), s.size());
}

void ResponseWriter::json(int status, const std::string& body) {
  text(status, "application/json", body);
}

void ResponseWriter::begin_stream(int status, const std::string& content_type) {
  streaming_ = true;
  headers_sent_ = true;
  std::ostringstream os;
  os << "HTTP/1.1 " << status << " OK\r\n"
     << "Content-Type: " << content_type << "\r\n"
     << "Cache-Control: no-cache\r\n"
     << "Access-Control-Allow-Origin: *\r\n"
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
static bool read_request(int fd, HttpRequest& req) {
  std::string buf;
  char tmp[4096];
  size_t header_end = std::string::npos;
  // Read until we have the full header block.
  while (header_end == std::string::npos) {
    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;
    buf.append(tmp, n);
    header_end = buf.find("\r\n\r\n");
    if (buf.size() > (1u << 20)) return false;  // 1 MB header cap
  }

  std::istringstream hs(buf.substr(0, header_end));
  std::string line;
  std::getline(hs, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  {
    std::istringstream ls(line);
    std::string target;
    ls >> req.method >> target;
    auto q = target.find('?');
    if (q == std::string::npos) req.path = target;
    else { req.path = target.substr(0, q); req.query = target.substr(q + 1); }
  }
  size_t content_length = 0;
  while (std::getline(hs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string k = line.substr(0, colon);
    std::string v = line.substr(colon + 1);
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
    // Lowercase header names for case-insensitive lookup.
    for (auto& c : k) c = static_cast<char>(std::tolower(c));
    req.headers[k] = v;
    if (k == "content-length") content_length = std::strtoul(v.c_str(), nullptr, 10);
  }

  std::string body = buf.substr(header_end + 4);
  while (body.size() < content_length) {
    ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) break;
    body.append(tmp, n);
  }
  req.body = std::move(body);
  return true;
}

void HttpServer::handle_connection(int client_fd) {
  HttpRequest req;
  ResponseWriter rw(client_fd);
  if (read_request(client_fd, req)) {
    if (req.method == "OPTIONS") {
      rw.text(200, "text/plain", "");  // CORS preflight
    } else {
      auto it = routes_.find(req.method + " " + req.path);
      if (it != routes_.end()) {
        try {
          it->second(req, rw);
        } catch (const std::exception& e) {
          if (!rw.streaming())
            rw.json(500, std::string("{\"error\":{\"message\":\"") + e.what() + "\"}}");
          AGA_ERROR("handler exception: %s", e.what());
        }
      } else {
        rw.json(404, "{\"error\":{\"message\":\"not found\"}}");
      }
    }
  }
  ::close(client_fd);
}

bool HttpServer::listen(const std::string& host, int port) {
  int server_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (server_fd < 0) { AGA_ERROR("socket() failed"); return false; }
  int opt = 1;
  setsockopt(server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  addr.sin_addr.s_addr = (host == "0.0.0.0" || host.empty()) ? INADDR_ANY
                                                             : inet_addr(host.c_str());

  if (bind(server_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    AGA_ERROR("bind(%s:%d) failed: %s", host.c_str(), port, std::strerror(errno));
    ::close(server_fd);
    return false;
  }
  if (::listen(server_fd, 64) < 0) { AGA_ERROR("listen() failed"); ::close(server_fd); return false; }

  AGA_INFO("HTTP server listening on %s:%d", host.c_str(), port);
  while (true) {
    int client_fd = ::accept(server_fd, nullptr, nullptr);
    if (client_fd < 0) continue;
    int one = 1;
    setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::thread([this, client_fd] { handle_connection(client_fd); }).detach();
  }
  ::close(server_fd);
  return true;
}

}  // namespace aga
