#!/usr/bin/env bash
# End-to-end smoke test on tiny generated models (no downloads): bf16, int4,
# int2 and int4+FSE checkpoints must load, generate deterministically with a
# fixed seed, and FSE (lossless) must match int4 exactly. Then the HTTP server
# answers /health and a chat completion.
#
# Usage: tests/smoke.sh <build-dir> [python]   (python needs numpy)
set -euo pipefail
export LC_ALL=C

BUILD=$(cd "$1" && pwd)
PY=${2:-python3}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
SPID=
cleanup() { if [ -n "$SPID" ]; then kill "$SPID" 2>/dev/null || true; wait "$SPID" 2>/dev/null || true; fi; rm -rf "$TMP"; }
trap cleanup EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

"$PY" "$ROOT/tools/make_tiny_model.py" --out "$TMP/bf16" --layers 3 --experts 4 --active 2 \
  --shared 1 --seed 11 > /dev/null
"$PY" "$ROOT/tools/quantize.py" --src "$TMP/bf16" --out "$TMP/int4" --dtype int4 > /dev/null
"$PY" "$ROOT/tools/quantize.py" --src "$TMP/bf16" --out "$TMP/int2" --dtype int2 > /dev/null
"$BUILD/aga-fse-pack" "$TMP/int4" "$TMP/fse" > /dev/null 2>&1

gen() {
  "$BUILD/aga-run" --model "$TMP/$1" --prompt "The quick brown fox" --max-tokens 16 \
    --temp 0 --seed 1 2> "$TMP/$1.err" || { rc=$?; tail -5 "$TMP/$1.err" >&2; fail "$1: aga-run exited $rc"; }
}
for m in bf16 int4 int2 fse; do
  a=$(gen "$m" | od -An -tx1); b=$(gen "$m" | od -An -tx1)
  [ -n "$a" ] || fail "$m: empty output"
  [ "$a" = "$b" ] || fail "$m: output not deterministic"
  echo "ok   $m generates deterministically"
done
[ "$(gen int4 | od -An -tx1)" = "$(gen fse | od -An -tx1)" ] || fail "fse output differs from int4"
echo "ok   fse output equals int4 (lossless)"

PORT=$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
"$BUILD/aga-serve" --model "$TMP/int4" --host 127.0.0.1 --port "$PORT" > "$TMP/serve.log" 2>&1 &
SPID=$!
for _ in $(seq 1 100); do curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && break; sleep 0.1; done
[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")" = 200 ] || { cat "$TMP/serve.log" >&2; fail "server health"; }
code=$(curl -s -o "$TMP/chat" -w '%{http_code}' -m 60 -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0}' \
  "http://127.0.0.1:$PORT/v1/chat/completions")
[ "$code" = 200 ] && grep -q chat.completion "$TMP/chat" || fail "chat completion ($code)"
echo "ok   server health and chat completion"
echo "smoke: all checks passed"
