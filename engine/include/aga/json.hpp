// json.hpp — small, dependency-free JSON value + parser/serializer.
// Sufficient for model.json config and the OpenAI-compatible HTTP API. Not a
// spec-perfect implementation (no \uXXXX surrogate pairs beyond BMP), but
// handles everything the runtime emits and consumes.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace aga {

class Json {
 public:
  enum class Type { Null, Bool, Int, Double, String, Array, Object };

  Json() : type_(Type::Null) {}
  Json(std::nullptr_t) : type_(Type::Null) {}
  Json(bool b) : type_(Type::Bool), bool_(b) {}
  Json(int v) : type_(Type::Int), int_(v) {}
  Json(int64_t v) : type_(Type::Int), int_(v) {}
  Json(size_t v) : type_(Type::Int), int_(static_cast<int64_t>(v)) {}
  Json(double v) : type_(Type::Double), dbl_(v) {}
  Json(const char* s) : type_(Type::String), str_(s) {}
  Json(std::string s) : type_(Type::String), str_(std::move(s)) {}

  static Json array() { Json j; j.type_ = Type::Array; return j; }
  static Json object() { Json j; j.type_ = Type::Object; return j; }

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  bool is_object() const { return type_ == Type::Object; }
  bool is_array() const { return type_ == Type::Array; }
  bool is_string() const { return type_ == Type::String; }
  bool is_number() const { return type_ == Type::Int || type_ == Type::Double; }

  bool        as_bool(bool def = false) const { return type_ == Type::Bool ? bool_ : def; }
  int64_t     as_int(int64_t def = 0) const;
  double      as_double(double def = 0.0) const;
  std::string as_string(const std::string& def = "") const {
    return type_ == Type::String ? str_ : def;
  }

  // Object access. `contains` + operator[] (const) return a static null on miss.
  bool contains(const std::string& k) const {
    return type_ == Type::Object && obj_.find(k) != obj_.end();
  }
  const Json& operator[](const std::string& k) const;
  Json&       operator[](const std::string& k);  // inserts if absent (object)
  const Json& at(const std::string& k) const { return (*this)[k]; }

  // Array access.
  const std::vector<Json>& items() const { return arr_; }
  std::vector<Json>&       items() { return arr_; }
  void push_back(Json v) { type_ = Type::Array; arr_.push_back(std::move(v)); }
  size_t size() const { return type_ == Type::Array ? arr_.size() : obj_.size(); }

  const std::map<std::string, Json>& members() const { return obj_; }

  // Convenience: fetch a typed field with a default.
  int64_t     get_int(const std::string& k, int64_t def) const;
  double      get_double(const std::string& k, double def) const;
  std::string get_string(const std::string& k, const std::string& def) const;
  bool        get_bool(const std::string& k, bool def) const;

  std::string dump(int indent = 0) const;

  static Json parse(const std::string& text);            // throws std::runtime_error
  static bool try_parse(const std::string& text, Json& out, std::string& err);

 private:
  void dump_to(std::string& out, int indent, int depth) const;

  Type type_;
  bool bool_ = false;
  int64_t int_ = 0;
  double dbl_ = 0.0;
  std::string str_;
  std::vector<Json> arr_;
  std::map<std::string, Json> obj_;
};

}  // namespace aga
