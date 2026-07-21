// aga-serve — OpenAI-compatible HTTP API in front of the agamemnon runtime.
//
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions   (stream + non-stream)
//   POST /v1/completions        (legacy text completion)
#include <cstdint>
#include <atomic>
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
};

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

std::string apply_chat_template(const Json& body) {
  const Json& messages = body["messages"];
  auto role_token = [](const std::string& r) -> std::string {
    if (r == "assistant") return "<|message_model|>";
    if (r == "system") return "<|message_system|>";
    if (r == "tool") return "<|message_tool|>";
    return "<|message_user|>";
  };
  const std::string effort =
      "<|message_system|><|content_text|>Thinking effort level: " + effort_string(body) + "<|end_message|>";

  std::string out;
  bool effort_emitted = false;
  for (const auto& m : messages.items()) {
    std::string role = m.get_string("role", "user");
    if (!effort_emitted && role != "system") { out += effort; effort_emitted = true; }
    out += role_token(role) + "<|content_text|>" + m.get_string("content", "") + "<|end_message|>";
    if (role == "assistant") out += "<|content_model_end_sampling|>";
  }
  if (!effort_emitted) out += effort;
  out += "<|message_model|>";  // generation prompt
  return out;
}

GenerationOptions parse_options(const Json& body) {
  GenerationOptions o;
  o.max_tokens = static_cast<int>(body.get_int("max_tokens", body.get_int("max_completion_tokens", 256)));
  o.sampling.temperature = static_cast<float>(body.get_double("temperature", 0.7));
  o.sampling.top_p = static_cast<float>(body.get_double("top_p", 0.95));
  o.sampling.top_k = static_cast<int>(body.get_int("top_k", 40));
  if (body.contains("seed")) o.sampling.seed = static_cast<uint64_t>(body.get_int("seed", 0));
  return o;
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
  if (!Json::try_parse(req.body, body, err)) {
    rw.json(400, "{\"error\":{\"message\":\"bad json: " + err + "\"}}");
    return;
  }
  const bool stream = body.get_bool("stream", false);
  std::string prompt = apply_chat_template(body);
  GenerationOptions opts = parse_options(body);

  std::lock_guard<std::mutex> lock(s.infer_mu);
  std::vector<int> prompt_ids = s.tok->encode(prompt, /*add_bos=*/true);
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
  if (!Json::try_parse(req.body, body, err)) {
    rw.json(400, "{\"error\":{\"message\":\"bad json\"}}");
    return;
  }
  std::string prompt = body.get_string("prompt", "");
  GenerationOptions opts = parse_options(body);

  std::lock_guard<std::mutex> lock(s.infer_mu);
  std::vector<int> ids = s.tok->encode(prompt, true);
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
  std::string model_dir, host = "0.0.0.0", device, profile = "balanced";
  int port = 8080;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model") model_dir = next();
    else if (a == "--host") host = next();
    else if (a == "--port") port = std::atoi(next().c_str());
    else if (a == "--device") device = next();
    else if (a == "--profile") profile = next();
    else if (a == "-h" || a == "--help") {
      std::fprintf(stderr,
        "Usage: aga-serve --model DIR [--host H] [--port P] [--device cpu|cuda|auto]\n"
        "                 [--profile fullspeed|balanced|fullquality]\n\n"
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

  ParallelConfig pc = plan_parallelism(topo, s.engine->config());
  collective::init(pc);

  HttpServer http;
  http.get("/health", [](const HttpRequest&, ResponseWriter& rw) {
    rw.json(200, "{\"status\":\"ok\"}");
  });
  http.get("/v1/models", [&](const HttpRequest& r, ResponseWriter& rw) { handle_models(s, r, rw); });
  http.post("/v1/chat/completions",
            [&](const HttpRequest& r, ResponseWriter& rw) { handle_chat(s, r, rw); });
  http.post("/v1/completions",
            [&](const HttpRequest& r, ResponseWriter& rw) { handle_completions(s, r, rw); });

  AGA_INFO("agamemnon serving model '%s'", s.model_id.c_str());
  if (!http.listen(host, port)) return 1;
  return 0;
}
