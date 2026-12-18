#include <cstdint>
#include "aga/json.hpp"

#include <cmath>
#include <cstdio>
#include <sstream>
#include <stdexcept>

namespace aga {

static const Json kNull;

int64_t Json::as_int(int64_t def) const {
  if (type_ == Type::Int) return int_;
  if (type_ == Type::Double) return static_cast<int64_t>(dbl_);
  if (type_ == Type::Bool) return bool_ ? 1 : 0;
  return def;
}

double Json::as_double(double def) const {
  if (type_ == Type::Double) return dbl_;
  if (type_ == Type::Int) return static_cast<double>(int_);
  return def;
}

const Json& Json::operator[](const std::string& k) const {
  if (type_ != Type::Object) return kNull;
  auto it = obj_.find(k);
  return it == obj_.end() ? kNull : it->second;
}

Json& Json::operator[](const std::string& k) {
  type_ = Type::Object;
  return obj_[k];
}

int64_t Json::get_int(const std::string& k, int64_t def) const {
  const Json& v = (*this)[k];
  return v.is_number() ? v.as_int(def) : def;
}
double Json::get_double(const std::string& k, double def) const {
  const Json& v = (*this)[k];
  return v.is_number() ? v.as_double(def) : def;
}
std::string Json::get_string(const std::string& k, const std::string& def) const {
  const Json& v = (*this)[k];
  return v.is_string() ? v.as_string() : def;
}
bool Json::get_bool(const std::string& k, bool def) const {
  const Json& v = (*this)[k];
  return v.type() == Type::Bool ? v.as_bool() : def;
}

// ----------------------------------------------------------------------------
// Serialization
// ----------------------------------------------------------------------------
static void escape_string(std::string& out, const std::string& s) {
  out.push_back('"');
  for (char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n";  break;
      case '\r': out += "\\r";  break;
      case '\t': out += "\\t";  break;
      case '\b': out += "\\b";  break;
      case '\f': out += "\\f";  break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
  out.push_back('"');
}

void Json::dump_to(std::string& out, int indent, int depth) const {
  const bool pretty = indent > 0;
  auto newline = [&](int d) {
    if (pretty) { out.push_back('\n'); out.append(static_cast<size_t>(indent) * d, ' '); }
  };
  switch (type_) {
    case Type::Null: out += "null"; break;
    case Type::Bool: out += bool_ ? "true" : "false"; break;
    case Type::Int: out += std::to_string(int_); break;
    case Type::Double: {
      if (std::isnan(dbl_) || std::isinf(dbl_)) { out += "null"; break; }
      char buf[32];
      std::snprintf(buf, sizeof(buf), "%.17g", dbl_);
      out += buf;
      break;
    }
    case Type::String: escape_string(out, str_); break;
    case Type::Array: {
      if (arr_.empty()) { out += "[]"; break; }
      out.push_back('[');
      for (size_t i = 0; i < arr_.size(); ++i) {
        if (i) out.push_back(',');
        newline(depth + 1);
        arr_[i].dump_to(out, indent, depth + 1);
      }
      newline(depth);
      out.push_back(']');
      break;
    }
    case Type::Object: {
      if (obj_.empty()) { out += "{}"; break; }
      out.push_back('{');
      bool first = true;
      for (const auto& [k, v] : obj_) {
        if (!first) out.push_back(',');
        first = false;
        newline(depth + 1);
        escape_string(out, k);
        out.push_back(':');
        if (pretty) out.push_back(' ');
        v.dump_to(out, indent, depth + 1);
      }
      newline(depth);
      out.push_back('}');
      break;
    }
  }
}

std::string Json::dump(int indent) const {
  std::string out;
  dump_to(out, indent, 0);
  return out;
}

// ----------------------------------------------------------------------------
// Parsing (recursive descent)
// ----------------------------------------------------------------------------
namespace {
// Nesting limit: the parser is recursive, so untrusted input such as "[[[[..."
// must not be able to exhaust the stack. Real configs nest a few levels.
constexpr int kMaxDepth = 256;

struct Parser {
  const char* p;
  const char* end;
  int depth = 0;

  struct Nest {
    Parser& ps;
    explicit Nest(Parser& q) : ps(q) {
      if (++ps.depth > kMaxDepth) ps.fail("nesting too deep");
    }
    ~Nest() { --ps.depth; }
  };

  [[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("json parse error: " + msg);
  }
  void skip_ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }
  char peek() { return p < end ? *p : '\0'; }

  Json parse_value() {
    skip_ws();
    if (p >= end) fail("unexpected end of input");
    char c = *p;
    switch (c) {
      case '{': return parse_object();
      case '[': return parse_array();
      case '"': return Json(parse_string());
      case 't': case 'f': return parse_bool();
      case 'n': expect_literal("null"); return Json(nullptr);
      default:  return parse_number();
    }
  }

  void expect_literal(const char* lit) {
    for (const char* q = lit; *q; ++q) {
      if (p >= end || *p != *q) fail(std::string("expected literal ") + lit);
      ++p;
    }
  }

  Json parse_bool() {
    if (peek() == 't') { expect_literal("true"); return Json(true); }
    expect_literal("false");
    return Json(false);
  }

  Json parse_number() {
    const char* start = p;
    bool is_double = false;
    if (peek() == '-') ++p;
    while (p < end && (*p >= '0' && *p <= '9')) ++p;
    if (peek() == '.') { is_double = true; ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
    if (peek() == 'e' || peek() == 'E') {
      is_double = true; ++p;
      if (peek() == '+' || peek() == '-') ++p;
      while (p < end && *p >= '0' && *p <= '9') ++p;
    }
    std::string tok(start, p);
    if (tok.empty() || tok == "-") fail("invalid number");
    if (is_double) return Json(std::stod(tok));
    try {
      return Json(static_cast<int64_t>(std::stoll(tok)));
    } catch (...) {
      return Json(std::stod(tok));  // overflow -> keep as double
    }
  }

  std::string parse_string() {
    if (peek() != '"') fail("expected string");
    ++p;
    std::string out;
    while (p < end) {
      char c = *p++;
      if (c == '"') return out;
      if (c == '\\') {
        if (p >= end) fail("bad escape");
        char e = *p++;
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'n': out.push_back('\n'); break;
          case 't': out.push_back('\t'); break;
          case 'r': out.push_back('\r'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'u': {
            if (end - p < 4) fail("bad \\u escape");
            unsigned code = 0;
            for (int i = 0; i < 4; ++i) {
              char h = *p++;
              code <<= 4;
              if (h >= '0' && h <= '9') code |= (h - '0');
              else if (h >= 'a' && h <= 'f') code |= (h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') code |= (h - 'A' + 10);
              else fail("bad hex in \\u");
            }
            // Encode BMP code point as UTF-8 (surrogate pairs not handled).
            if (code < 0x80) {
              out.push_back(static_cast<char>(code));
            } else if (code < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (code >> 6)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (code >> 12)));
              out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
            break;
          }
          default: fail("unknown escape");
        }
      } else {
        out.push_back(c);
      }
    }
    fail("unterminated string");
  }

  Json parse_array() {
    Nest nest(*this);
    Json arr = Json::array();
    ++p;  // [
    skip_ws();
    if (peek() == ']') { ++p; return arr; }
    while (true) {
      arr.push_back(parse_value());
      skip_ws();
      char c = peek();
      if (c == ',') { ++p; continue; }
      if (c == ']') { ++p; break; }
      fail("expected ',' or ']' in array");
    }
    return arr;
  }

  Json parse_object() {
    Nest nest(*this);
    Json obj = Json::object();
    ++p;  // {
    skip_ws();
    if (peek() == '}') { ++p; return obj; }
    while (true) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      if (peek() != ':') fail("expected ':' in object");
      ++p;
      obj[key] = parse_value();
      skip_ws();
      char c = peek();
      if (c == ',') { ++p; continue; }
      if (c == '}') { ++p; break; }
      fail("expected ',' or '}' in object");
    }
    return obj;
  }
};
}  // namespace

Json Json::parse(const std::string& text) {
  Parser parser{text.data(), text.data() + text.size()};
  Json v = parser.parse_value();
  parser.skip_ws();
  if (parser.p != parser.end) throw std::runtime_error("json parse error: trailing data");
  return v;
}

bool Json::try_parse(const std::string& text, Json& out, std::string& err) {
  try {
    out = parse(text);
    return true;
  } catch (const std::exception& e) {
    err = e.what();
    return false;
  }
}

}  // namespace aga
