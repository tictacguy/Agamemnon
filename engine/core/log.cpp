#include <cstdio>
#include "aga/log.hpp"

#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace aga {

namespace {
LogLevel g_level = [] {
  const char* env = std::getenv("AGA_LOG_LEVEL");
  if (!env) return LogLevel::Info;
  if (!std::strcmp(env, "trace")) return LogLevel::Trace;
  if (!std::strcmp(env, "debug")) return LogLevel::Debug;
  if (!std::strcmp(env, "info")) return LogLevel::Info;
  if (!std::strcmp(env, "warn")) return LogLevel::Warn;
  if (!std::strcmp(env, "error")) return LogLevel::Error;
  if (!std::strcmp(env, "off")) return LogLevel::Off;
  return LogLevel::Info;
}();
std::mutex g_mutex;

const char* level_tag(LogLevel l) {
  switch (l) {
    case LogLevel::Trace: return "TRACE";
    case LogLevel::Debug: return "DEBUG";
    case LogLevel::Info:  return "INFO ";
    case LogLevel::Warn:  return "WARN ";
    case LogLevel::Error: return "ERROR";
    default:              return "?????";
  }
}
}  // namespace

LogLevel log_level() { return g_level; }
void set_log_level(LogLevel l) { g_level = l; }

void log_write(LogLevel l, const std::string& msg) {
  if (static_cast<int>(l) < static_cast<int>(g_level)) return;
  std::lock_guard<std::mutex> lock(g_mutex);
  std::fprintf(stderr, "[aga %s] %s\n", level_tag(l), msg.c_str());
}

void log_line(LogLevel l, const char* fmt, ...) {
  if (static_cast<int>(l) < static_cast<int>(g_level)) return;
  char buf[2048];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, args);
  va_end(args);
  log_write(l, buf);
}

}  // namespace aga
