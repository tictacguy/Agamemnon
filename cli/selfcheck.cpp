// selfcheck.cpp — numerically validate the CUDA backend against the CPU backend.
//
// Runs the same tokens through both engines and reports the logit divergence and
// top-1 agreement. This is how you gain confidence in the GPU path on a machine
// this repo could never test at build time — run it once on your server:
//
//     ./build/aga-run --model models/tiny --self-check
//
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "aga/engine.hpp"

using namespace aga;

int run_self_check(const std::string& model_dir) {
  std::unique_ptr<InferenceEngine> cpu, gpu;
  try {
    cpu = InferenceEngine::load(model_dir, "cpu");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[self-check] failed to load CPU engine: %s\n", e.what());
    return 1;
  }
  try {
    gpu = InferenceEngine::load(model_dir, "cuda");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[self-check] CUDA engine unavailable (%s)\n", e.what());
    std::fprintf(stderr, "[self-check] build with -DAGA_CUDA=ON on a GPU host to validate it.\n");
    return 0;  // not a failure on CPU-only builds
  }

  const int V = static_cast<int>(cpu->config().vocab_size);
  const std::vector<int> tokens = {1, 5, 9, 13, 21, 34};
  cpu->reset(64);
  gpu->reset(64);

  std::vector<float> a(V), b(V);
  double worst = 0.0, sum = 0.0;
  int compared = 0, top1_agree = 0;

  for (int t : tokens) {
    int tok = t % V;
    cpu->forward(tok, a.data());
    gpu->forward(tok, b.data());

    int ca = 0, cb = 0;
    for (int i = 0; i < V; ++i) {
      double d = std::fabs(a[i] - b[i]);
      worst = std::max(worst, d);
      sum += d;
      if (a[i] > a[ca]) ca = i;
      if (b[i] > b[cb]) cb = i;
    }
    compared += V;
    if (ca == cb) top1_agree++;
    std::printf("[self-check] token %2d: argmax cpu=%d gpu=%d %s\n",
                tok, ca, cb, ca == cb ? "OK" : "MISMATCH");
  }

  const double mean = sum / std::max(1, compared);
  std::printf("[self-check] max|Δlogit|=%.4g  mean|Δlogit|=%.4g  top1 agreement %d/%zu\n",
              worst, mean, top1_agree, tokens.size());
  const bool pass = (top1_agree == static_cast<int>(tokens.size())) && worst < 1.0;
  std::printf("[self-check] %s\n", pass ? "PASS ✓ CUDA matches CPU" : "FAIL ✗ divergence too large");
  return pass ? 0 : 1;
}
