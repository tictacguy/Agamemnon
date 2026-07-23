#!/usr/bin/env bash
#
# agamemnon setup wizard — from a fresh clone to a running Inkling server.
#
#   ./setup.sh                 # interactive wizard (rich terminal UI)
#   ./setup.sh --help          # options / non-interactive usage
#
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# ---------------------------------------------------------------------------
# Config (env-overridable)
# ---------------------------------------------------------------------------
SRC="${AGA_SRC:-}"                                 # existing HF checkpoint dir
OUT="${AGA_OUT:-models/inkling}"                   # converted model dir
DTYPE="${AGA_DTYPE:-}"                              # bf16 | int8 | int4 | nf4
HF_ID="${AGA_MODEL_ID:-thinkingmachines/Inkling}"  # HF repo to pull if no local SRC
PORT="${AGA_PORT:-31020}"   # exotic default port, override with AGA_PORT
DO_BUILD=1; DO_CONVERT=1

for arg in "$@"; do
  case "$arg" in
    --help|-h)
      cat <<EOF
agamemnon setup wizard

Environment / flags:
  AGA_SRC=DIR        existing HuggingFace Inkling checkpoint (skips download)
  AGA_MODEL_ID=REPO  HF repo to download (default thinkingmachines/Inkling)
  AGA_OUT=DIR        output converted model dir      (default models/inkling)
  AGA_DTYPE=int4     on-disk weight dtype: bf16|int8|int4|nf4
  AGA_PORT=8080      server port
  AGA_YES=1          accept all defaults (non-interactive)
  --skip-build       do not (re)build the engine
  --skip-convert     do not convert weights
EOF
      exit 0 ;;
    --skip-build) DO_BUILD=0 ;;
    --skip-convert) DO_CONVERT=0 ;;
  esac
done

# ---------------------------------------------------------------------------
# UI bootstrap: a venv with rich + rich-pixels so the wizard can paint the
# Agamemnon hero image and styled step cards in the terminal. Degrades to plain
# text if the packages can't be installed (offline, etc.).
# ---------------------------------------------------------------------------
VENV="$ROOT/.venv"
if command -v python3 >/dev/null 2>&1; then
  [ -d "$VENV" ] || python3 -m venv "$VENV" >/dev/null 2>&1 || true
fi
PY="$VENV/bin/python"; [ -x "$PY" ] || PY="python3"
"$PY" -m pip install -q --upgrade pip >/dev/null 2>&1 || true
"$PY" -m pip install -q rich rich-pixels pillow >/dev/null 2>&1 || true

ui() { "$PY" "$ROOT/tools/ui.py" "$@" 2>/dev/null || true; }
ask() { # ask "prompt" "default"
  local p="$1" d="${2:-}" a
  if [ "${AGA_YES:-0}" = "1" ]; then echo "$d"; return; fi
  read -r -p "  $p${d:+ [$d]}: " a || true
  echo "${a:-$d}"
}
die() { ui err "$1"; exit 1; }

ui splash

# ---------------------------------------------------------------------------
ui step "1/6" "Checking toolchain"
# ---------------------------------------------------------------------------
command -v cmake >/dev/null || die "cmake not found (install cmake >= 3.18)"
ui ok "cmake $(cmake --version | head -1 | awk '{print $3}')"
command -v c++ >/dev/null || die "no C++ compiler (install g++/clang++)"
ui ok "c++ compiler present"
command -v python3 >/dev/null || die "python3 not found"
ui ok "python3 $(python3 --version 2>&1 | awk '{print $2}')"

# ---------------------------------------------------------------------------
ui step "2/6" "Detecting hardware"
# ---------------------------------------------------------------------------
OS="$(uname -s)"
if [ "$OS" = "Linux" ]; then
  RAM_GB=$(( $(grep MemTotal /proc/meminfo | awk '{print $2}') / 1024 / 1024 ))
  DISK_GB=$(df -BG "$ROOT" | tail -1 | awk '{gsub("G","",$4); print $4}')
else
  RAM_GB=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
  DISK_GB=$(df -g "$ROOT" | tail -1 | awk '{print $4}')
fi
ui ok "RAM: ${RAM_GB} GB    free disk: ${DISK_GB} GB"

HAVE_CUDA=0; VRAM_GB=0
if command -v nvidia-smi >/dev/null 2>&1; then
  HAVE_CUDA=1
  NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')
  VRAM_GB=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 1024 ))
  ui ok "CUDA: ${NGPU}x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) (${VRAM_GB} GB each)"
  command -v nvcc >/dev/null 2>&1 || ui warn "nvcc not on PATH — CUDA backend build may be skipped"
else
  ui warn "no NVIDIA GPU detected — building the CPU backend (works, just slower)"
fi

# Inkling's BF16 weights (~2 TB) live on SSD and stream on demand; the page
# cache holds the hot working set in RAM. No conversion or quantization needed.
if [ "$DISK_GB" -lt 2200 ]; then
  ui warn "Inkling BF16 is ~2 TB on disk; you have ${DISK_GB} GB free"
fi

# ---------------------------------------------------------------------------
ui step "3/6" "Building the engine"
# ---------------------------------------------------------------------------
if [ "$DO_BUILD" = "1" ]; then
  CUDA_FLAG="-DAGA_CUDA=OFF"
  if [ "$HAVE_CUDA" = "1" ] && command -v nvcc >/dev/null 2>&1; then
    [ "$(ask 'Build the CUDA backend? (y/n)' y)" = "y" ] && CUDA_FLAG="-DAGA_CUDA=ON"
  fi
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release $CUDA_FLAG >/dev/null
  cmake --build build -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" >/dev/null
  ui ok "built ./build/aga-run and ./build/aga-serve ($CUDA_FLAG)"
else
  ui warn "skipping build"
  CUDA_FLAG="$([ -f build/CMakeCache.txt ] && grep -q 'AGA_CUDA:BOOL=ON' build/CMakeCache.txt && echo -DAGA_CUDA=ON || echo -DAGA_CUDA=OFF)"
fi

# Put `agamemnon` on PATH (idempotent) whenever the binaries are present, so
# `agamemnon chat fullspeed` works from anywhere after setup.
if [ -x "$ROOT/build/aga-run" ]; then
  "$ROOT/agamemnon" install 2>&1 | while read -r l; do ui ok "$l"; done || true
fi

# Report whether the GPU / VRAM will actually be used at serve time. VRAM offload
# needs BOTH a CUDA build AND a detected GPU; otherwise it is pure CPU.
if [ "$CUDA_FLAG" = "-DAGA_CUDA=ON" ] && [ "$HAVE_CUDA" = "1" ]; then
  ui ok "VRAM: ENABLED — ${VRAM_GB} GB will cache/offload experts (use --profile fullspeed or AGA_GPU=1)"
elif [ "$HAVE_CUDA" = "1" ]; then
  ui warn "VRAM: NOT USED — GPU present (${VRAM_GB} GB) but engine built CPU-only. Rebuild with the CUDA backend to use it."
else
  ui warn "VRAM: NOT USED — no NVIDIA GPU detected; running CPU-only."
fi

# ---------------------------------------------------------------------------
ui step "4/6" "Python tools environment"
# ---------------------------------------------------------------------------
"$PY" -m pip install -q numpy >/dev/null 2>&1 || true
ui ok "numpy ready (torch/safetensors installed on demand for conversion)"

# ---------------------------------------------------------------------------
ui step "5/6" "Locating Inkling"
# ---------------------------------------------------------------------------
# No conversion: the engine reads Inkling's native config.json + *.safetensors
# directly and streams experts from disk. We only need to point at the checkpoint.
if [ -z "$SRC" ]; then
  "$PY" -m pip install -q huggingface_hub >/dev/null 2>&1 || true
  SRC="$("$PY" "$ROOT/tools/find_inkling.py" "$HF_ID" 2>/dev/null || true)"
  [ -n "$SRC" ] && ui ok "found Inkling: $SRC"
fi
if [ -z "$SRC" ]; then
  ui panel "Download" "Inkling not found locally. Pulling $HF_ID (~2 TB BF16). Set AGA_SRC=/path to skip."
  SRC="$ROOT/hf_download/$(basename "$HF_ID")"
  if command -v hf >/dev/null 2>&1; then
    hf download "$HF_ID" --local-dir "$SRC" || die "download failed"
  else
    "$PY" -c "from huggingface_hub import snapshot_download as d; print(d('$HF_ID', local_dir='$SRC'))" \
      || die "download failed (install huggingface_hub, or set AGA_SRC to a local copy)"
  fi
fi
[ -f "$SRC/config.json" ] || die "no config.json in '$SRC'"
MODEL="$SRC"
ui ok "found native checkpoint (BF16, no conversion needed): $MODEL"

# Offer hardware-driven quantization: only the experts are quantized (they are
# what streams). --dtype auto picks the highest precision that fits your RAM
# (int8 -> int4 -> int2). Each width is a separate one-time checkpoint.
I8DIR="$ROOT/models/inkling-int8"
I4DIR="$ROOT/models/inkling-int4"
I2DIR="$ROOT/models/inkling-int2"
if [ -f "$I4DIR/quant.json" ]; then
  MODEL="$I4DIR"; ui ok "using existing int4 model: $MODEL"
elif [ -f "$I2DIR/quant.json" ]; then
  MODEL="$I2DIR"; ui ok "using existing int2 model: $MODEL"
elif [ "$RAM_GB" -lt 1100 ]; then
  ui panel "Throughput" "Your ${RAM_GB} GB RAM is smaller than Inkling (~1.9 TB bf16). Quantizing the experts makes them fit better and stream less. 'auto' picks the highest precision that fits your RAM (int8/int4/int2)."
  if [ "$(ask 'Quantize experts now (auto width)? (y/n)' y)" = "y" ]; then
    "$PY" tools/quantize.py --src "$MODEL" --out "$I4DIR" --dtype auto
    # auto may have written int8/int2 instead; use whatever now has a quant.json
    for d in "$I4DIR" "$I8DIR" "$I2DIR"; do [ -f "$d/quant.json" ] && MODEL="$d"; done
    ui ok "serving quantized model: $MODEL"
  fi
fi

# Show the explicit per-width commands so users can build any tier on demand
# (e.g. an int2 checkpoint for the fullspeed profile, int8 for max quality).
ui panel "Quantize to any width (one-time each)" \
"# int8  (~2x smaller, best quality)\n$PY tools/quantize.py --src $SRC --out models/inkling-int8 --dtype int8\n# int4  (~4x smaller, balanced; served via the fast integer int8xint4 kernel)\n$PY tools/quantize.py --src $SRC --out models/inkling-int4 --dtype int4\n# int2  (~8x smaller, fits RAM/fastest, lower quality)\n$PY tools/quantize.py --src $SRC --out models/inkling-int2 --dtype int2\n# vq2  (experimental: vector-quantized 2-bit, higher quality than int2, slow to build)\n$PY tools/quantize.py --src $SRC --out models/inkling-vq2 --dtype vq2\n# or let it choose from your RAM:\n$PY tools/quantize.py --src $SRC --out models/inkling-int4 --dtype auto\n\n# runtime speedups are automatic: background pread prefetch (AGA_PREFETCH_THREADS),\n# integer int8xint4 dot (AGA_NO_I8ACT/AGA_NO_SIMD to A/B), expert-major batched\n# prefill (AGA_PREFILL_CHUNK, int4). 'agamemnon chat fullspeed' auto-quantizes int2 if missing."

ui panel "FSE compression (lossless -27% disk I/O on int4, bit-identical)" \
"# rANS-compress the routed experts of an int4 checkpoint (one-time, streaming):\n./build/aga-fse-pack models/inkling-int4 models/inkling-int4-fse\n# then 'agamemnon chat balanced' uses models/inkling-int4-fse automatically —\n# same int4 quality, ~27% fewer bytes read from disk per expert."

ui panel "MIXED precision + imatrix (best quality-at-speed for fullspeed)" \
"# 1) calibrate on representative prompts: expert usage AND activation importance\n./build/aga-run --model $MODEL --prompt \"a few representative sentences...\" --max-tokens 64 --freq-out expert_freq.json --imatrix-out imatrix.json\n# 2) hot(int4)/cold(int2) split by usage + activation-aware (imatrix) int2 fit\n$PY tools/quantize.py --src $SRC --out models/inkling-mixed --mixed --freq expert_freq.json --imatrix imatrix.json --hi-frac 0.15\n# 3) 'agamemnon chat fullspeed' automatically prefers models/inkling-mixed\n# (background pread-prefetch overlaps expert I/O with compute automatically)"

# ---------------------------------------------------------------------------
ui step "6/6" "Ready"
# ---------------------------------------------------------------------------
# $MODEL = fast (quantized if present, else bf16); $SRC = bf16 for fullquality.
ui done "$MODEL" "$PORT" "$SRC"
