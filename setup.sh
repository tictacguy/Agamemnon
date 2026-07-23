#!/usr/bin/env bash
#
# agamemnon setup — from a fresh clone to a running Inkling, in one command.
#
#   ./setup.sh              interactive: bootstraps, then an action menu (0→100)
#   ./setup.sh --yes        non-interactive: bootstrap + auto-quantize + ready card
#   ./setup.sh --help       options
#
# Run it after every `git clone` or `git pull`: it (re)builds the engine, puts
# `agamemnon` on your PATH, then hands you a menu. Everything the menu does is a
# plain `agamemnon …` command you can also run yourself — it prints each one.
#
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# --------------------------------------------------------------------------
# Config (env-overridable)
# --------------------------------------------------------------------------
SRC="${AGA_SRC:-}"                                  # existing HF checkpoint dir
HF_ID="${AGA_MODEL_ID:-thinkingmachines/Inkling}"   # HF repo to pull on demand
PORT="${AGA_PORT:-31020}"                           # server port
YES="${AGA_YES:-0}"                                 # non-interactive
DO_BUILD=1

for arg in "$@"; do
  case "$arg" in
    --help|-h)
      cat <<EOF
agamemnon setup — bootstrap + interactive action menu

Usage:
  ./setup.sh              interactive (recommended after every clone/pull)
  ./setup.sh --yes        non-interactive (bootstrap, auto-quantize, print how-to-run)
  ./setup.sh --skip-build don't (re)build the engine

Environment:
  AGA_SRC=DIR        existing HuggingFace Inkling checkpoint (skips download)
  AGA_MODEL_ID=REPO  HF repo to download (default $HF_ID)
  AGA_PORT=N         server port (default $PORT)
  AGA_YES=1          same as --yes
EOF
      exit 0 ;;
    --yes|-y) YES=1 ;;
    --skip-build) DO_BUILD=0 ;;
  esac
done

# --------------------------------------------------------------------------
# UI bootstrap: a venv with rich + rich-pixels so the wizard can paint the hero
# image, menus and styled cards. Degrades to plain text if unavailable (offline).
# --------------------------------------------------------------------------
VENV="$ROOT/.venv"
if command -v python3 >/dev/null 2>&1; then
  [ -d "$VENV" ] || python3 -m venv "$VENV" >/dev/null 2>&1 || true
fi
PY="$VENV/bin/python"; [ -x "$PY" ] || PY="python3"
"$PY" -m pip install -q --upgrade pip >/dev/null 2>&1 || true
"$PY" -m pip install -q rich rich-pixels pillow >/dev/null 2>&1 || true

ui()  { "$PY" "$ROOT/tools/ui.py" "$@" 2>/dev/null || true; }
die() { ui err "$1"; exit 1; }
ask() { # ask "prompt" "default"  -> echoes the answer
  local p="$1" d="${2:-}" a
  if [ "$YES" = "1" ]; then echo "$d"; return; fi
  read -r -p "  $p${d:+ [$d]}: " a </dev/tty || true
  echo "${a:-$d}"
}
# Show and then run an agamemnon command, so the user learns the CLI by watching.
run_aga() { ui note "\$ agamemnon $*"; "$ROOT/agamemnon" "$@"; }

AGA="$ROOT/agamemnon"

# ==========================================================================
#  PART 1 — bootstrap (always runs)
# ==========================================================================
ui splash

ui step "1/5" "Toolchain"
command -v cmake >/dev/null || die "cmake not found (install cmake >= 3.18)"
ui ok "cmake $(cmake --version | head -1 | awk '{print $3}')"
command -v c++ >/dev/null || die "no C++ compiler (install g++/clang++)"
ui ok "c++ compiler present"
command -v python3 >/dev/null || die "python3 not found"
ui ok "python3 $(python3 --version 2>&1 | awk '{print $2}')"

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
  command -v nvcc >/dev/null 2>&1 || ui warn "nvcc not on PATH — CUDA backend build may be skipped"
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
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release $CUDA_FLAG >/dev/null
  cmake --build build -j"$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)" >/dev/null
  ui ok "built aga-run, aga-serve, aga-fse-pack ($CUDA_FLAG)"
else
  ui warn "skipping build"
  CUDA_FLAG="$([ -f build/CMakeCache.txt ] && grep -q 'AGA_CUDA:BOOL=ON' build/CMakeCache.txt && echo -DAGA_CUDA=ON || echo -DAGA_CUDA=OFF)"
fi
[ -x "$ROOT/build/aga-run" ] || die "build did not produce ./build/aga-run"
# Put `agamemnon` on PATH so `agamemnon chat` works from anywhere.
"$AGA" install 2>&1 | while read -r l; do ui ok "$l"; done || true
if [ "$CUDA_FLAG" = "-DAGA_CUDA=ON" ] && [ "$HAVE_CUDA" = "1" ]; then
  ui ok "VRAM offload ENABLED (${VRAM_GB} GB) — experts cache/offload to the GPU"
elif [ "$HAVE_CUDA" = "1" ]; then
  ui warn "GPU present but engine built CPU-only — rebuild with the CUDA backend to use VRAM"
fi

ui step "4/5" "Python tools"
"$PY" -m pip install -q numpy >/dev/null 2>&1 || true
ui ok "numpy ready (torch/safetensors pulled on demand when quantizing)"

ui step "5/5" "Model"
# Locate a bf16 checkpoint locally (no auto-download — that's a menu choice).
if [ -z "$SRC" ]; then
  "$PY" -m pip install -q huggingface_hub >/dev/null 2>&1 || true
  SRC="$("$PY" "$ROOT/tools/find_inkling.py" "$HF_ID" 2>/dev/null || true)"
fi
[ -n "$SRC" ] && [ -f "$SRC/config.json" ] && export AGA_SRC="$SRC" || SRC=""
if [ -n "$SRC" ]; then ui ok "bf16 checkpoint: $SRC"; else ui warn "no local bf16 checkpoint (menu can download it)"; fi
run_aga models 2>&1 | while read -r l; do ui note "$l"; done || true

# --------------------------------------------------------------------------
# Helpers used by the menu
# --------------------------------------------------------------------------
have_servable() { # any checkpoint agamemnon can serve?
  ls -d "$ROOT"/models/inkling*/config.json >/dev/null 2>&1 || { [ -n "$SRC" ]; }
}
download_model() {
  ui panel "Download Inkling" "Pulling $HF_ID (~2 TB BF16). This is large and one-time.\nSet AGA_SRC=/path and re-run to skip."
  [ "$(ask 'Download now? (y/n)' n)" = "y" ] || return 1
  local dest="$ROOT/hf_download/$(basename "$HF_ID")"
  if command -v hf >/dev/null 2>&1; then
    hf download "$HF_ID" --local-dir "$dest" || { ui err "download failed"; return 1; }
  else
    "$PY" -c "from huggingface_hub import snapshot_download as d; print(d('$HF_ID', local_dir='$dest'))" \
      || { ui err "download failed (install huggingface_hub or set AGA_SRC)"; return 1; }
  fi
  SRC="$dest"; export AGA_SRC="$SRC"; ui ok "downloaded: $SRC"
}

menu_chat() {
  ui menu "Chat — talk to Inkling" \
    "1|balanced|int4 (prefers FSE) — the default" \
    "2|fullspeed|int2/mixed — fastest, fits RAM" \
    "3|fullquality|bf16 — max precision, slowest" \
    "b|back|"
  local c; c="$(ask 'profile' 1)"
  case "$c" in 1) run_aga chat balanced ;; 2) run_aga chat fullspeed ;; 3) run_aga chat fullquality ;; *) : ;; esac
}
menu_serve() {
  local p; p="$(ask 'profile (balanced/fullspeed/fullquality)' "$REC")"
  local port; port="$(ask 'port' "$PORT")"
  ui note "\$ agamemnon serve $p --port $port     (Ctrl-C to stop)"
  "$AGA" serve "$p" --port "$port"
}
menu_build() {
  ui menu "Build a quantized checkpoint (one-time each)" \
    "1|int4|~4x smaller, fast integer kernel — balanced default" \
    "2|int8|~2x smaller, best quality" \
    "3|int2|~8x smaller, fits tight RAM, lower quality" \
    "4|vq2|vector-quant 2-bit — better than int2, slow to build" \
    "5|auto|pick the widest width that fits your RAM" \
    "b|back|"
  local c; c="$(ask 'which' 1)"
  case "$c" in
    1) run_aga build int4 ;; 2) run_aga build int8 ;; 3) run_aga build int2 ;;
    4) run_aga build vq2 ;; 5) run_aga build auto ;; *) return ;;
  esac
  ui ok "done — 'agamemnon models' lists it; 'agamemnon chat' will pick it up"
}
menu_fse() {
  ui menu "Add FSE — lossless rANS, ~27% less disk I/O, bit-identical" \
    "1|int4-fse|recommended (balanced uses it automatically)" \
    "2|int8-fse|" \
    "3|int2-fse|" \
    "b|back|"
  local c; c="$(ask 'which' 1)"
  case "$c" in 1) run_aga build int4-fse ;; 2) run_aga build int8-fse ;; 3) run_aga build int2-fse ;; *) return ;; esac
}
menu_advanced() {
  ui panel "Mixed precision + imatrix" \
"Hot experts (by measured usage) stay int4, the cold tail drops to int2, and the\nint2 codebook is fit activation-aware (imatrix). ~int4 quality at ~int2 size —\nthe best lever for the fullspeed profile. Calibration runs automatically."
  [ "$(ask 'Build the mixed checkpoint now? (y/n)' y)" = "y" ] && run_aga build mixed
}
show_commands() {
  ui panel "Every command (all agamemnon-driven)" \
"# talk to it / serve it\nagamemnon chat balanced            # fullspeed | fullquality\nagamemnon serve balanced --port $PORT\n\n# build checkpoints (one-time each)\nagamemnon build int4               # int8 | int2 | vq2 | auto\nagamemnon build int4-fse           # lossless -27% disk I/O\nagamemnon build mixed              # hot int4 / cold int2, activation-aware\n\n# inspect / manage\nagamemnon models                   # list checkpoints (size + kind)\nagamemnon install                  # put agamemnon on PATH\nagamemnon --help"
}

# ==========================================================================
#  PART 2 — non-interactive fast path
# ==========================================================================
if [ "$YES" = "1" ]; then
  HAVE_QUANT=0; ls -d "$ROOT"/models/inkling*/quant.json >/dev/null 2>&1 && HAVE_QUANT=1
  if [ -n "$SRC" ] && [ "$HAVE_QUANT" = "0" ] && [ "$RAM_GB" -lt 1100 ]; then
    ui step "auto" "Quantizing experts (auto width)"
    run_aga build auto >/dev/null || true
  fi
  MODEL=""
  for m in "$ROOT/models/inkling-int4-fse" "$ROOT/models/inkling-int4" \
           "$ROOT/models/inkling-int2" "$ROOT/models/inkling-int8" "$SRC"; do
    [ -n "$m" ] && [ -f "$m/config.json" ] && { MODEL="$m"; break; }
  done
  [ -n "$MODEL" ] || MODEL="${SRC:-models/inkling}"
  ui done "$MODEL" "$PORT" "${SRC:-$MODEL}"
  exit 0
fi

# ==========================================================================
#  PART 3 — interactive action menu (loop until quit)
# ==========================================================================
while true; do
  # Build the menu, nudging first-timers toward the right first step.
  if have_servable; then
    ui menu "What now?  (recommended profile: $REC)" \
      "1|Chat now|talk to Inkling in the terminal" \
      "2|Start the server|OpenAI-compatible HTTP API" \
      "3|Build a checkpoint|int4 / int8 / int2 / vq2 / auto" \
      "4|Add FSE compression|lossless, ~27% less disk I/O" \
      "5|Mixed + imatrix|best quality-at-speed (advanced)" \
      "6|List checkpoints|what's built, size + kind" \
      "7|Show all commands|the agamemnon CLI cheat-sheet" \
      "q|Quit|"
    c="$(ask 'choose' 1)"
  else
    ui warn "no model yet — get one first (option 1), or set AGA_SRC to a local checkpoint"
    ui menu "First, get the model" \
      "1|Download Inkling|~2 TB BF16 from HuggingFace" \
      "7|Show all commands|the agamemnon CLI cheat-sheet" \
      "q|Quit|"
    c="$(ask 'choose' 1)"
    case "$c" in 1) download_model || true; continue ;; 7) show_commands; continue ;; q|Q) break ;; *) continue ;; esac
  fi
  case "$c" in
    1) menu_chat ;;
    2) menu_serve ;;
    3) menu_build ;;
    4) menu_fse ;;
    5) menu_advanced ;;
    6) run_aga models 2>&1 | while read -r l; do ui note "$l"; done ;;
    7) show_commands ;;
    q|Q|"") break ;;
    *) ui warn "pick a number from the menu" ;;
  esac
done

ui ok "bye — re-run ./setup.sh anytime, or use 'agamemnon …' directly"
