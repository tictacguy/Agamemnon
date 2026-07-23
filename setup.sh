#!/usr/bin/env bash
#
# agamemnon setup — from a fresh clone to a ready CLI, in one command.
#
#   ./setup.sh              bootstrap, then print the command cheat-sheet
#   ./setup.sh --yes        same, fully non-interactive (accept defaults)
#   ./setup.sh --help       options
#
# Run it after every `git clone` or `git pull`. It (re)builds the engine, detects
# your hardware, puts `agamemnon` on your PATH, then prints every `agamemnon`
# command with a one-line description so YOU drive it from there — no menus, no
# step-chain. Each command is self-contained (chat, serve, evaluate, build, ...).
#
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

SRC="${AGA_SRC:-}"                                  # existing HF checkpoint dir
HF_ID="${AGA_MODEL_ID:-thinkingmachines/Inkling}"   # HF repo (informational)
PORT="${AGA_PORT:-31020}"                           # server port shown in the card
YES="${AGA_YES:-0}"                                 # non-interactive
DO_BUILD=1

for arg in "$@"; do
  case "$arg" in
    --help|-h)
      cat <<EOF
agamemnon setup — bootstrap + command cheat-sheet

Usage:
  ./setup.sh              bootstrap (build, detect HW, PATH), then print commands
  ./setup.sh --yes        non-interactive (accept defaults)
  ./setup.sh --skip-build don't (re)build the engine

Environment:
  AGA_SRC=DIR        existing HuggingFace Inkling checkpoint (for build/chat)
  AGA_MODEL_ID=REPO  HF repo id (default $HF_ID)
  AGA_PORT=N         server port shown in the card (default $PORT)
  AGA_YES=1          same as --yes
EOF
      exit 0 ;;
    --yes|-y) YES=1 ;;
    --skip-build) DO_BUILD=0 ;;
    --no-tune) NO_TUNE=1 ;;
    --tune) FORCE_TUNE=1 ;;
  esac
done
NO_TUNE="${NO_TUNE:-${AGA_NO_TUNE:-0}}"
FORCE_TUNE="${FORCE_TUNE:-0}"
TARGET_TOKS="${AGA_TARGET_TOKS:-5}"

# UI venv (rich + rich-pixels for the hero image / styled cards); degrades to
# plain text if the packages can't be installed (offline, etc.).
VENV="$ROOT/.venv"
if command -v python3 >/dev/null 2>&1; then
  [ -d "$VENV" ] || python3 -m venv "$VENV" >/dev/null 2>&1 || true
fi
PY="$VENV/bin/python"; [ -x "$PY" ] || PY="python3"
"$PY" -m pip install -q --upgrade pip >/dev/null 2>&1 || true
"$PY" -m pip install -q rich rich-pixels pillow >/dev/null 2>&1 || true

ui()  { "$PY" "$ROOT/tools/ui.py" "$@" 2>/dev/null || true; }
die() { ui err "$1"; exit 1; }
ask() { # ask "prompt" "default"
  local p="$1" d="${2:-}" a
  if [ "$YES" = "1" ]; then echo "$d"; return; fi
  read -r -p "  $p${d:+ [$d]}: " a </dev/tty || true
  echo "${a:-$d}"
}
AGA="$ROOT/agamemnon"

# ==========================================================================
#  Bootstrap
# ==========================================================================
ui splash

ui step "1/5" "Toolchain"
command -v cmake >/dev/null || die "cmake not found (install cmake >= 3.18)"
ui ok "cmake $(cmake --version | head -1 | awk '{print $3}')"
command -v c++ >/dev/null || die "no C++ compiler (install g++/clang++)"
ui ok "c++ compiler present"
command -v python3 >/dev/null || die "python3 not found"
ui ok "python3 $(python3 --version 2>&1 | awk '{print $2}')"
# io_uring (Linux) gives the expert prefetcher deep-queue async reads (optional).
if [ "$(uname -s)" = "Linux" ]; then
  if [ -f /usr/include/liburing.h ] || ls /usr/lib*/liburing.so* >/dev/null 2>&1; then
    ui ok "liburing present — io_uring available (opt-in: AGA_URING=1; best on NVMe)"
  else
    ui note "liburing not found (optional; io_uring async reads, opt-in AGA_URING=1)"
  fi
fi

ui step "2/5" "Hardware"
OS="$(uname -s)"
if [ "$OS" = "Linux" ]; then
  RAM_GB=$(( $(grep MemTotal /proc/meminfo | awk '{print $2}') / 1024 / 1024 ))
  DISK_GB=$(df -BG "$ROOT" | tail -1 | awk '{gsub("G","",$4); print $4}')
else
  RAM_GB=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
  DISK_GB=$(df -g "$ROOT" | tail -1 | awk '{print $4}')
fi
ui kv "RAM" "${RAM_GB} GB" "free disk ${DISK_GB} GB"

HAVE_CUDA=0; VRAM_GB=0
if command -v nvidia-smi >/dev/null 2>&1; then
  HAVE_CUDA=1
  NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')
  VRAM_GB=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) / 1024 ))
  ui kv "GPU" "${NGPU}x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" "${VRAM_GB} GB VRAM"
else
  ui kv "GPU" "none detected" "CPU backend (works, slower)"
fi
# Recommend a profile from RAM: does the int4 expert set (~230 GB) fit?
if   [ "$RAM_GB" -ge 480 ]; then REC="balanced";  REC_WHY="int4 experts fit — best quality at speed"
elif [ "$RAM_GB" -ge 120 ]; then REC="fullspeed"; REC_WHY="int2/mixed keeps the set resident and fast"
else                             REC="fullspeed"; REC_WHY="smallest experts stream least on tight RAM"; fi
ui kv "recommended" "$REC" "$REC_WHY"

ui step "3/5" "Engine"
if [ "$DO_BUILD" = "1" ]; then
  CUDA_FLAG="-DAGA_CUDA=OFF"
  if [ "$HAVE_CUDA" = "1" ] && command -v nvcc >/dev/null 2>&1; then
    [ "$(ask 'Build the CUDA backend? (y/n)' y)" = "y" ] && CUDA_FLAG="-DAGA_CUDA=ON"
  fi
  # Build to a log; only surface it on failure. The CUDA device linker (nvlink)
  # prints harmless "Skipping incompatible librt/libpthread/libdl" warnings — it's
  # skipping host-only static libs it doesn't need — so we filter those out even
  # from the failure dump to avoid alarming noise.
  BLOG="$ROOT/build.log"
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release $CUDA_FLAG >"$BLOG" 2>&1 || { grep -vE 'nvlink warning : Skipping incompatible' "$BLOG" | tail -30; die "cmake configure failed (see $BLOG)"; }
  if ! cmake --build build -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" >>"$BLOG" 2>&1; then
    grep -vE 'nvlink warning : Skipping incompatible' "$BLOG" | tail -30
    die "build failed (see $BLOG)"
  fi
  ui ok "built aga-run, aga-serve, aga-fse-pack ($CUDA_FLAG)"
else
  ui warn "skipping build"
fi
[ -x "$ROOT/build/aga-run" ] || die "build did not produce ./build/aga-run"
"$AGA" install 2>&1 | while read -r l; do ui ok "$l"; done || true

ui step "4/5" "Python tools"
"$PY" -m pip install -q numpy >/dev/null 2>&1 || true
ui ok "numpy ready (torch/safetensors pulled on demand when quantizing)"

ui step "5/5" "Model"
if [ -z "$SRC" ]; then
  "$PY" -m pip install -q huggingface_hub >/dev/null 2>&1 || true
  SRC="$("$PY" "$ROOT/tools/find_inkling.py" "$HF_ID" 2>/dev/null || true)"
fi
[ -n "$SRC" ] && [ -f "$SRC/config.json" ] && export AGA_SRC="$SRC" || SRC=""
HAVE_MODEL=0
if [ -n "$SRC" ]; then ui ok "bf16 checkpoint: $SRC"; HAVE_MODEL=1; fi
if ls -d "$ROOT"/models/inkling*/config.json >/dev/null 2>&1; then HAVE_MODEL=1; fi
[ "$HAVE_MODEL" = 1 ] || ui warn "no checkpoint found — set AGA_SRC=/path/to/inkling to build/run"
"$AGA" models 2>&1 | while read -r l; do ui note "$l"; done || true

# Size the active experts/token for the throughput target on THIS box (once).
# Decode is I/O-bound, so fewer experts = less streamed = faster; autotune keeps
# the most experts that still hit the target (least precision lost) and saves the
# setting so chat/serve apply it. One-time (skips if already tuned); --tune forces
# a re-run, --no-tune / AGA_NO_TUNE=1 skips, AGA_TARGET_TOKS sets the target.
if [ "$HAVE_MODEL" = 1 ] && [ "$NO_TUNE" != 1 ] && { [ ! -f "$ROOT/.aga-tune" ] || [ "$FORCE_TUNE" = 1 ]; }; then
  ui step "tune" "Sizing active experts for ${TARGET_TOKS} tok/s"
  ui note "measuring your hardware (one-time; a couple of minutes on large models — --no-tune to skip)"
  "$AGA" autotune --target "$TARGET_TOKS" 2>&1 | while read -r l; do ui note "$l"; done || true
elif [ "$HAVE_MODEL" = 1 ] && [ -f "$ROOT/.aga-tune" ]; then
  ui ok "active-expert sizing already tuned (.aga-tune) — re-run: agamemnon autotune"
fi

# ==========================================================================
#  Command cheat-sheet — you drive it from here.
# ==========================================================================
# Pick a representative model path for the card footer.
CARD_MODEL=""
for m in "$ROOT/models/inkling-int4-fse" "$ROOT/models/inkling-int4" \
         "$ROOT/models/inkling-int2" "$ROOT/models/inkling-int8" "$SRC"; do
  [ -n "$m" ] && [ -f "$m/config.json" ] && { CARD_MODEL="$m"; break; }
done
[ -n "$CARD_MODEL" ] || CARD_MODEL="(build one with: agamemnon build int4)"

ui card "$CARD_MODEL" "$PORT" "$REC" "$HAVE_MODEL"
