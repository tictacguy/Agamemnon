// log.hpp — tiny leveled logger (stderr), configurable via AGA_LOG_LEVEL.
#pragma once
#include <cstdio>
#include <string>

namespace aga {

enum class LogLevel : int { Trace = 0, Debug = 1, Info = 2, Warn = 3, Error = 4, Off = 5 };

LogLevel log_level();
void     set_log_level(LogLevel l);
void     log_write(LogLevel l, const std::string& msg);

// printf-style helpers. Kept as free functions so call sites read cleanly.
void log_line(LogLevel l, const char* fmt, ...) __attribute__((format(printf, 2, 3)));

#define AGA_TRACE(...) ::aga::log_line(::aga::LogLevel::Trace, __VA_ARGS__)
#define AGA_DEBUG(...) ::aga::log_line(::aga::LogLevel::Debug, __VA_ARGS__)
#define AGA_INFO(...)  ::aga::log_line(::aga::LogLevel::Info,  __VA_ARGS__)
#define AGA_WARN(...)  ::aga::log_line(::aga::LogLevel::Warn,  __VA_ARGS__)
#define AGA_ERROR(...) ::aga::log_line(::aga::LogLevel::Error, __VA_ARGS__)

}  // namespace aga
