// aga-serve — OpenAI-compatible HTTP API in front of the agamemnon runtime.
//
// Endpoints:
//   GET  /health                (no token required)
//   GET  /v1/models
//   POST /v1/chat/completions   (stream + non-stream)
//   POST /v1/completions        (legacy text completion)
//
// Listens on 127.0.0.1 unless --host says otherwise. Set AGA_API_TOKEN to
// require "Authorization: Bearer <token>" on every endpoint but /health.
#include <cstdint>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "aga/device.hpp"
#include "aga/distributed.hpp"
#include "aga/generate.hpp"
#include "aga/json.hpp"
#include "aga/log.hpp"
#include "aga/engine.hpp"
#include "aga/tokenizer.hpp"
#include "http.hpp"

using namespace aga;

namespace {

struct Server {
  std::unique_ptr<InferenceEngine> engine;
  std::unique_ptr<Tokenizer> tok;
  std::string model_id;
  // The CPU kernel thread pool is process-global and not reentrant, so decode
  // requests are serialized. (Continuous batching is a roadmap item.)
  std::mutex infer_mu;
  std::atomic<uint64_t> counter{0};
  // Request limits (flags). A request asking for more is clamped or rejected.
  int max_tokens = 4096;        // completion tokens per request
  int64_t max_context = 32768;  // prompt + completion tokens per request
  int max_queue = 8;            // requests waiting for the engine
  std::atomic<int> waiting{0};
};

// Holds the engine for one request, or reports that the queue is full.
class EngineSlot {
 public:
  explicit EngineSlot(Server& s) : lock_(s.infer_mu, std::try_to_lock) {
    if (lock_.owns_lock()) return;  // engine idle: no queueing
    if (s.waiting.fetch_add(1) >= s.max_queue) { s.waiting.fetch_sub(1); return; }
    lock_.lock();
    s.waiting.fetch_sub(1);
  }
  bool acquired() const { return lock_.owns_lock(); }

 private:
  std::unique_lock<std::mutex> lock_;
};

void reject_busy(ResponseWriter& rw) {
  rw.add_header("Retry-After", "30");
  rw.error(503, "server busy: too many queued requests", "server_error");
}

std::string gen_id(Server& s, const char* prefix) {
  return std::string(prefix) + "-" + std::to_string(std::time(nullptr)) + "-" +
         std::to_string(s.counter.fetch_add(1));
}

// Inkling chat template (from chat_template.jinja): role-tagged messages with a
// leading "thinking effort" system directive, assistant turns closed with an
// end-of-sampling marker, and a trailing generation prompt. The tiktoken
// tokenizer maps these special-token strings to their ids.
std::string effort_string(const Json& body) {
  static const std::map<std::string, double> kMap = {
      {"none", 0.0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7}, {"high", 0.9}, {"max", 0.99}};
  double num = 0.9;
  const Json& e = body["reasoning_effort"];
  if (e.is_string()) { auto it = kMap.find(e.as_string()); if (it != kMap.end()) num = it->second; }
  else if (e.is_number()) num = e.as_double();
  if (num < 0) num = 0; if (num > 0.99) num = 0.99;
  if (num == 0.0) return "0";
  char b[16]; std::snprintf(b, sizeof(b), "%g", num); return b;
}

// Builds the prompt token ids. Template markers are encoded with special
// tokens; message content is untrusted and encoded as plain text, so a client
// cannot inject role or control markers. Returns false on a malformed request.
bool chat_prompt_ids(const Tokenizer& tok, const Json& body, std::vector<int>& ids, std::string& err) {
  const Json& messages = body["messages"];
  if (!messages.is_array() || messages.size() == 0) { err = "'messages' must be a non-empty array"; return false; }
  auto role_token = [](const std::string& r) -> std::string {
    if (r == "assistant") return "<|message_model|>";
    if (r == "system") return "<|message_system|>";
    if (r == "tool") return "<|message_tool|>";
    return "<|message_user|>";
  };
  auto add = [&ids](const std::vector<int>& v) { ids.insert(ids.end(), v.begin(), v.end()); };
  const std::string effort =
      "<|message_system|><|content_text|>Thinking effort level: " + effort_string(body) + "<|end_message|>";

  ids.clear();
  add(tok.encode("", /*add_bos=*/true));
  bool effort_emitted = false;
  for (const auto& m : messages.items()) {
    if (!m.is_object() || (m.contains("content") && !m["content"].is_string() && !m["content"].is_null())) {
      err = "each message must be an object with a string 'content'";
      return false;
    }
    std::string role = m.get_string("role", "user");
    if (!effort_emitted && role != "system") { add(tok.encode(effort, false)); effort_emitted = true; }
    add(tok.encode(role_token(role) + "<|content_text|>", false));
    add(tok.encode_plain(m.get_string("content", "")));
    add(tok.encode(role == "assistant" ? "<|end_message|><|content_model_end_sampling|>" : "<|end_message|>", false));
  }
  if (!effort_emitted) add(tok.encode(effort, false));
  add(tok.encode("<|message_model|>", false));  // generation prompt
  return true;
}

// Reads sampling options. max_tokens is clamped to the server limit; values
// that make no sense are rejected.
bool parse_options(const Server& s, const Json& body, GenerationOptions& o, std::string& err) {
  const int64_t mt = body.get_int("max_tokens", body.get_int("max_completion_tokens", 256));
  const double temperature = body.get_double("temperature", 0.7);
  const double top_p = body.get_double("top_p", 0.95);
  const int64_t top_k = body.get_int("top_k", 40);
  if (mt < 1) { err = "max_tokens must be at least 1"; return false; }
  if (!std::isfinite(temperature) || temperature < 0 || temperature > 100) { err = "temperature must be in [0, 100]"; return false; }
  if (!std::isfinite(top_p) || top_p <= 0 || top_p > 1) { err = "top_p must be in (0, 1]"; return false; }
  if (top_k < 0 || top_k > 1000000) { err = "top_k must be >= 0"; return false; }
  o.max_tokens = static_cast<int>(std::min<int64_t>(mt, s.max_tokens));
  o.sampling.temperature = static_cast<float>(temperature);
  o.sampling.top_p = static_cast<float>(top_p);
  o.sampling.top_k = static_cast<int>(top_k);
  if (body.contains("seed")) o.sampling.seed = static_cast<uint64_t>(body.get_int("seed", 0));
  return true;
}

bool fits_context(const Server& s, size_t prompt_tokens, const GenerationOptions& o, std::string& err) {
  if (static_cast<int64_t>(prompt_tokens) + o.max_tokens <= s.max_context) return true;
  err = "prompt (" + std::to_string(prompt_tokens) + " tokens) plus max_tokens (" +
        std::to_string(o.max_tokens) + ") exceeds the context limit of " +
        std::to_string(s.max_context) + " tokens";
  return false;
}

Json make_usage(const GenerationResult& r) {
  Json u = Json::object();
  u["prompt_tokens"] = r.prompt_tokens;
  u["completion_tokens"] = r.completion_tokens;
  u["total_tokens"] = r.prompt_tokens + r.completion_tokens;
  return u;
}

void handle_chat(Server& s, const HttpRequest& req, ResponseWriter& rw) {
  Json body;
  std::string err;
  if (!Json::try_parse(req.body, body, err) || !body.is_object()) {
    rw.error(400, "request body must be a JSON object");
    return;
  }
  const bool stream = body.get_bool("stream", false);
  GenerationOptions opts;
  std::vector<int> prompt_ids;
  if (!parse_options(s, body, opts, err) || !chat_prompt_ids(*s.tok, body, prompt_ids, err) ||
      !fits_context(s, prompt_ids.size(), opts, err)) {
    rw.error(400, err);
    return;
  }

  EngineSlot slot(s);
  if (!slot.acquired()) { reject_busy(rw); return; }
  const std::string id = gen_id(s, "chatcmpl");
  const long created = static_cast<long>(std::time(nullptr));

  if (!stream) {
    auto result = generate(*s.engine, *s.tok, prompt_ids, opts, nullptr);
    Json choice = Json::object();
    Json msg = Json::object();
    msg["role"] = "assistant";
    msg["content"] = result.text;
    choice["index"] = 0;
    choice["message"] = msg;
    choice["finish_reason"] = result.finish_reason;
    Json resp = Json::object();
    resp["id"] = id;
    resp["object"] = "chat.completion";
    resp["created"] = static_cast<int64_t>(created);
    resp["model"] = s.model_id;
    resp["choices"] = Json::array();
    resp["choices"].push_back(choice);
    resp["usage"] = make_usage(result);
    rw.json(200, resp.dump());
    return;
  }

  // Streaming: emit chat.completion.chunk deltas as SSE.
  rw.begin_stream();
  auto send_chunk = [&](const std::string& delta, const std::string& finish) {
    Json delta_obj = Json::object();
    if (!delta.empty()) delta_obj["content"] = delta;
    Json choice = Json::object();
    choice["index"] = 0;
    choice["delta"] = delta_obj;
    if (!finish.empty()) choice["finish_reason"] = finish;
    Json chunk = Json::object();
    chunk["id"] = id;
    chunk["object"] = "chat.completion.chunk";
    chunk["created"] = static_cast<int64_t>(created);
    chunk["model"] = s.model_id;
    chunk["choices"] = Json::array();
    chunk["choices"].push_back(choice);
    rw.write_sse(chunk.dump());
  };

  // Opening role delta.
  {
    Json choice = Json::object();
    Json delta = Json::object();
    delta["role"] = "assistant";
    choice["index"] = 0;
    choice["delta"] = delta;
    Json chunk = Json::object();
    chunk["id"] = id;
    chunk["object"] = "chat.completion.chunk";
    chunk["created"] = static_cast<int64_t>(created);
    chunk["model"] = s.model_id;
    chunk["choices"] = Json::array();
    chunk["choices"].push_back(choice);
    rw.write_sse(chunk.dump());
  }

  auto result = generate(*s.engine, *s.tok, prompt_ids, opts,
                         [&](const std::string& piece) {
                           send_chunk(piece, "");
                           return rw.alive();
                         });
  send_chunk("", result.finish_reason);
  rw.write("data: [DONE]\n\n");
}

void handle_completions(Server& s, const HttpRequest& req, ResponseWriter& rw) {
  Json body;
  std::string err;
  if (!Json::try_parse(req.body, body, err) || !body.is_object()) {
    rw.error(400, "request body must be a JSON object");
    return;
  }
  if (!body["prompt"].is_string()) {
    rw.error(400, "'prompt' must be a string");
    return;
  }
  // Legacy raw completion: the prompt is used as-is, special tokens included,
  // since the caller writes the whole template. Protect it with AGA_API_TOKEN.
  GenerationOptions opts;
  if (!parse_options(s, body, opts, err)) { rw.error(400, err); return; }
  std::vector<int> ids = s.tok->encode(body.get_string("prompt", ""), true);
  if (!fits_context(s, ids.size(), opts, err)) { rw.error(400, err); return; }

  EngineSlot slot(s);
  if (!slot.acquired()) { reject_busy(rw); return; }
  auto result = generate(*s.engine, *s.tok, ids, opts, nullptr);

  Json choice = Json::object();
  choice["index"] = 0;
  choice["text"] = result.text;
  choice["finish_reason"] = result.finish_reason;
  Json resp = Json::object();
  resp["id"] = gen_id(s, "cmpl");
  resp["object"] = "text_completion";
  resp["created"] = static_cast<int64_t>(std::time(nullptr));
  resp["model"] = s.model_id;
  resp["choices"] = Json::array();
  resp["choices"].push_back(choice);
  resp["usage"] = make_usage(result);
  rw.json(200, resp.dump());
}

void handle_models(Server& s, const HttpRequest&, ResponseWriter& rw) {
  Json m = Json::object();
  m["id"] = s.model_id;
  m["object"] = "model";
  m["owned_by"] = "agamemnon";
  Json resp = Json::object();
  resp["object"] = "list";
  resp["data"] = Json::array();
  resp["data"].push_back(m);
  rw.json(200, resp.dump());
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir, host = "127.0.0.1", device, profile = "balanced";
  int port = 8080;
  HttpOptions http_opts;
  int max_tokens = 4096, max_queue = 8;
  int64_t max_context = 32768;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model") model_dir = next();
    else if (a == "--host") host = next();
    else if (a == "--port") port = std::atoi(next().c_str());
    else if (a == "--device") device = next();
    else if (a == "--profile") profile = next();
    else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
    else if (a == "--max-context") max_context = std::atoll(next().c_str());
    else if (a == "--max-queue") max_queue = std::atoi(next().c_str());
    else if (a == "--cors-origin") http_opts.cors_origin = next();
    else if (a == "-h" || a == "--help") {
      std::fprintf(stderr,
        "Usage: aga-serve --model DIR [--host H] [--port P] [--device cpu|cuda|auto]\n"
        "                 [--profile fullspeed|balanced|fullquality]\n"
        "                 [--max-tokens N] [--max-context N] [--max-queue N] [--cors-origin ORIGIN]\n\n"
        "Network (secure by default):\n"
        "  --host H         listen address (default 127.0.0.1). Use 0.0.0.0 to expose the\n"
        "                   server on the network, together with AGA_API_TOKEN.\n"
        "  AGA_API_TOKEN    env var: require 'Authorization: Bearer <token>' (all but /health)\n"
        "  --cors-origin O  allow browser requests from origin O ('*' for any). Default: none\n"
        "  --max-tokens N   cap on completion tokens per request (default 4096)\n"
        "  --max-context N  cap on prompt + completion tokens per request (default 32768)\n"
        "  --max-queue N    requests allowed to wait for the engine, then 503 (default 8)\n\n"
        "Profiles (tune the RAM cache, GPU use, and expert prefetch):\n"
        "  fullspeed    max throughput: 95%% RAM cache, GPU offload, aggressive prefetch\n"
        "  balanced     int4 experts, 90%% RAM cache, GPU if present (default)\n"
        "  fullquality  point at the bf16 checkpoint for maximum precision\n");
      return 0;
    }
  }
  if (model_dir.empty()) {
    std::fprintf(stderr, "error: --model DIR is required\n");
    return 2;
  }
  if (max_tokens < 1 || max_context < 2 || max_queue < 0) {
    std::fprintf(stderr, "error: --max-tokens and --max-context must be positive, --max-queue >= 0\n");
    return 2;
  }
  if (const char* t = std::getenv("AGA_API_TOKEN")) http_opts.api_token = t;
  if (!HttpServer::is_loopback(host) && http_opts.api_token.empty())
    AGA_WARN("listening on %s without AGA_API_TOKEN: anyone who can reach this port can use "
             "the server. Set AGA_API_TOKEN or listen on 127.0.0.1.", host.c_str());

  // A profile is a bundle of runtime knobs. Explicit flags/env always win.
  auto setenv_default = [](const char* k, const char* v) {
    if (!std::getenv(k)) setenv(k, v, 1);
  };
  // The full CUDA engine is still a stub; GPU acceleration is the MoE offload
  // seam (AGA_GPU=1) on top of the CPU engine — so profiles pin the CPU engine
  // (an explicit --device cuda still overrides).
  if (device.empty()) device = "cpu";
  // GPU MoE offload (AGA_GPU) is NOT auto-enabled: the CUDA kernel does not yet
  // handle interleaved gate/up and is unvalidated (it corrupts output). Enable it
  // explicitly only after the GPU path is validated.
  if (profile == "fullspeed") {
    setenv_default("AGA_RAM_FRACT", "0.95");
  } else if (profile == "fullquality") {
    setenv_default("AGA_RAM_FRACT", "0.90");
  } else {  // balanced (default)
    profile = "balanced";
    setenv_default("AGA_RAM_FRACT", "0.90");
  }
  AGA_INFO("profile '%s': device=%s RAM_FRACT=%s GPU=%s", profile.c_str(), device.c_str(),
           std::getenv("AGA_RAM_FRACT"), std::getenv("AGA_GPU") ? std::getenv("AGA_GPU") : "0");

  DeviceTopology topo = detect_topology();
  AGA_INFO("hardware: %s", describe(topo).c_str());

  Server s;
  try {
    s.engine = InferenceEngine::load(model_dir, device);
    s.tok = Tokenizer::load(model_dir, s.engine->config());
    s.model_id = s.engine->config().name;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "failed to load model: %s\n", e.what());
    return 1;
  }

  s.max_tokens = max_tokens;
  s.max_queue = max_queue;
  s.max_context = std::min<int64_t>(max_context, s.engine->config().max_seq_len);

  ParallelConfig pc = plan_parallelism(topo, s.engine->config());
  collective::init(pc);

  HttpServer http(http_opts);
  http.get("/health", [](const HttpRequest&, ResponseWriter& rw) {
    rw.json(200, "{\"status\":\"ok\"}");
  }, /*open=*/true);
  http.get("/v1/models", [&](const HttpRequest& r, ResponseWriter& rw) { handle_models(s, r, rw); });
  http.post("/v1/chat/completions",
            [&](const HttpRequest& r, ResponseWriter& rw) { handle_chat(s, r, rw); });
  http.post("/v1/completions",
            [&](const HttpRequest& r, ResponseWriter& rw) { handle_completions(s, r, rw); });

  AGA_INFO("agamemnon serving model '%s'", s.model_id.c_str());
  if (!http.listen(host, port)) return 1;
  return 0;
}
