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
PORT="${AGA_PORT:-8080}"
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

if [ -z "$DTYPE" ]; then
  # Inkling is ~975B params: the whole expert set lives on SSD (int4 ≈ 488 GB,
  # int8 ≈ 975 GB) while RAM caches the hot working set via mmap. Smaller on-disk
  # dtype => more of it fits the page cache => fewer SSD faults. So prefer int4
  # unless there is enough RAM to keep a large fraction resident.
  if   [ "$RAM_GB" -ge 1100 ]; then DTYPE="bf16"
  elif [ "$RAM_GB" -ge 600 ];  then DTYPE="int8"
  else DTYPE="int4"; fi
  ui ok "recommended on-disk weight dtype for ${RAM_GB} GB RAM: ${DTYPE}"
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
fi

# ---------------------------------------------------------------------------
ui step "4/6" "Python tools environment"
# ---------------------------------------------------------------------------
"$PY" -m pip install -q numpy >/dev/null 2>&1 || true
ui ok "numpy ready (torch/safetensors installed on demand for conversion)"

# ---------------------------------------------------------------------------
ui step "5/6" "Inkling weights"
# ---------------------------------------------------------------------------
if [ "$DO_CONVERT" = "1" ]; then
  if [ -f "$OUT/model.json" ]; then
    ui ok "converted model already present at $OUT — skipping conversion"
  else
    if [ -z "$SRC" ]; then
      ui panel "Download" "Inkling is ~2 TB in BF16. Pulling $HF_ID from the Hub.\nSet AGA_SRC=/path if it is already on disk to skip this."
      command -v huggingface-cli >/dev/null || "$PY" -m pip install -q huggingface_hub >/dev/null 2>&1 || true
      SRC="$ROOT/hf_download/$(basename "$HF_ID")"
      huggingface-cli download "$HF_ID" --local-dir "$SRC" || die "download failed"
    fi
    [ -f "$SRC/config.json" ] || die "no config.json in '$SRC'"
    ui ok "source checkpoint: $SRC"
    if ! "$PY" -c "import torch, safetensors" 2>/dev/null; then
      [ "$(ask 'Install torch + safetensors to convert? (y/n)' y)" = "y" ] && \
        "$PY" -m pip install -q torch safetensors >/dev/null || die "torch/safetensors required"
    fi
    ui ok "converting weights as ${DTYPE} (this takes a while)"
    "$PY" tools/convert_hf.py --src "$SRC" --out "$OUT" --name "$(basename "$OUT")" --dtype "$DTYPE"
    ui ok "converted model written to $OUT"
  fi
else
  ui warn "skipping conversion"
fi

# ---------------------------------------------------------------------------
ui step "6/6" "Ready"
# ---------------------------------------------------------------------------
ui done "$OUT" "$PORT"
