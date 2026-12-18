#!/usr/bin/env bash
# Regression test for the HTTP server's defaults and limits: loopback bind,
# bearer token, Host/Content-Type/CORS checks, body and nesting limits,
# max_tokens and context caps, special tokens in user content, long inputs,
# and clients that disconnect mid-stream.
#
# Usage: tests/server_limits.sh <build-dir> [python]   (python needs numpy)
set -euo pipefail
export LC_ALL=C  # responses of a random tiny model are not valid UTF-8

BUILD=$(cd "$1" && pwd)
PY=${2:-python3}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
PIDS=()
cleanup() {
  for p in "${PIDS[@]:-}"; do [ -n "$p" ] && { kill "$p" 2>/dev/null; wait "$p" 2>/dev/null; } || true; done
  rm -rf "$TMP"
}
trap cleanup EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }
ok() { echo "ok   $*"; }

# Tiny model with a tiktoken vocab (256 byte tokens + a few merges) and the
# Inkling chat specials, so the special-token path is exercised.
"$PY" "$ROOT/tools/make_tiny_model.py" --out "$TMP/m" --layers 2 --experts 4 --active 2 --seed 3 > /dev/null
mkdir -p "$TMP/m/tiktoken"
"$PY" - "$TMP/m" <<'EOF'
import base64, json, sys
d = sys.argv[1]
lines = [f"{base64.b64encode(bytes([i])).decode()} {i}" for i in range(256)]
for r, m in enumerate([b"aa", b"aaaa", b" a", b"he", b"hel", b"hell", b"hello"], start=256):
    lines.append(f"{base64.b64encode(m).decode()} {r}")
open(d + "/tiktoken/tokenizer.model", "w").write("\n".join(lines) + "\n")
sp = ["<|message_system|>", "<|message_user|>", "<|message_model|>", "<|message_tool|>",
      "<|content_text|>", "<|end_message|>", "<|content_model_end_sampling|>"]
json.dump({"added_tokens_decoder": {str(300 + i): {"content": s} for i, s in enumerate(sp)}},
          open(d + "/tokenizer_config.json", "w"))
EOF

free_port() { "$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])'; }

start() {  # start <logfile> [env...] -- [args...]
  local log=$1; shift
  local envs=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  PORT=$(free_port)
  env ${envs[@]+"${envs[@]}"} "$BUILD/aga-serve" --model "$TMP/m" --port "$PORT" "$@" > "$log" 2>&1 &
  SPID=$!; PIDS+=("$SPID")
  for _ in $(seq 1 100); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" && return 0
    kill -0 "$SPID" 2>/dev/null || { cat "$log" >&2; fail "server did not start"; }
    sleep 0.1
  done
  fail "server not ready"
}
alive() { kill -0 "$SPID" 2>/dev/null || fail "server died ($1)"; }
code() { curl -s -o "$TMP/body" -w '%{http_code}' -m 20 "$@" || true; }
URL() { echo "http://127.0.0.1:$PORT$1"; }
# Tiny-model output is random bytes, not always valid UTF-8: decode leniently.
usage() { "$PY" -c 'import json,sys; print(json.loads(open(sys.argv[1],"rb").read().decode("utf-8","replace"))["usage"][sys.argv[2]])' "$TMP/body" "$1"; }
CHAT='{"messages":[{"role":"user","content":"hello"}],"max_tokens":4}'

# --- defaults -----------------------------------------------------------------
start "$TMP/a.log" -- --max-tokens 8 --max-context 256
grep -q "listening on 127.0.0.1:$PORT" "$TMP/a.log" || fail "default bind is not 127.0.0.1"
ok "binds to 127.0.0.1 by default"

[ "$(code "$(URL /health)")" = 200 ] || fail "health"
[ "$(code -H 'Content-Type: application/json' -d "$CHAT" "$(URL /v1/chat/completions)")" = 200 ] || fail "chat"
grep -q chat.completion "$TMP/body" || { cat "$TMP/body" >&2; fail "chat body"; }
ok "health and chat"

curl -s -D "$TMP/h" -o /dev/null -H 'Content-Type: application/json' -d "$CHAT" "$(URL /v1/chat/completions)"
grep -qi '^access-control-allow-origin' "$TMP/h" && fail "CORS header sent without --cors-origin"
[ "$(code -X OPTIONS "$(URL /v1/chat/completions)")" = 405 ] || fail "OPTIONS without CORS"
[ "$(code -H 'Content-Type: text/plain' -d "$CHAT" "$(URL /v1/chat/completions)")" = 415 ] || fail "text/plain POST"
[ "$(code -H 'Host: attacker.example' "$(URL /health)")" = 403 ] || fail "foreign Host"
[ "$(code -H "Host: localhost:$PORT" "$(URL /health)")" = 200 ] || fail "localhost Host"
ok "no CORS by default, JSON-only POST, Host check"

"$PY" -c "print('['*200000 + ']'*200000)" > "$TMP/deep.json"
[ "$(code -H 'Content-Type: application/json' --data-binary @"$TMP/deep.json" "$(URL /v1/chat/completions)")" = 400 ] || fail "deep JSON"
alive "deep JSON"
ok "deeply nested JSON is rejected"

head -c $((5 << 20)) /dev/zero | tr '\0' 'a' > "$TMP/big"
[ "$(code -H 'Content-Type: application/json' --data-binary @"$TMP/big" "$(URL /v1/chat/completions)")" = 413 ] || fail "body limit"
[ "$(code -H 'Content-Type: application/json' -H 'Transfer-Encoding: chunked' -d "$CHAT" "$(URL /v1/chat/completions)")" = 501 ] || fail "chunked"
alive "body limit"
ok "body size limit, chunked bodies refused"

[ "$(code -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":-1}' "$(URL /v1/chat/completions)")" = 400 ] || fail "negative max_tokens"
[ "$(code -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],"temperature":-2}' "$(URL /v1/chat/completions)")" = 400 ] || fail "bad temperature"
[ "$(code -H 'Content-Type: application/json' -d '{"messages":"x"}' "$(URL /v1/chat/completions)")" = 400 ] || fail "bad messages"
[ "$(code -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":100000,"temperature":0}' "$(URL /v1/chat/completions)")" = 200 ] || fail "large max_tokens"
[ "$(usage completion_tokens)" -le 8 ] || fail "max_tokens not clamped"
[ "$(code -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}' "$(URL /v1/chat/completions)")" = 400 ] || fail "zero max_tokens"
grep -q '"error":{"message":"max_tokens' "$TMP/body" || fail "error body"
ok "option validation, max_tokens clamped"

"$PY" -c "import json; print(json.dumps({'messages':[{'role':'user','content':'a b '*2000}]}))" > "$TMP/long.json"
[ "$(code -H 'Content-Type: application/json' --data-binary @"$TMP/long.json" "$(URL /v1/chat/completions)")" = 400 ] || fail "context limit"
grep -q "context limit" "$TMP/body" || fail "context message"
ok "context limit"

# One 3 MB word: tokenization must stay fast. It was quadratic (300 KB took
# over 60 s, so 3 MB would take hours); now 3 MB takes ~1 s in Release and
# 20-40 s under ASan+Debug, hence the wide 120 s bound and curl timeout.
"$PY" -c "import json; print(json.dumps({'prompt':'a'*(3<<20)}))" > "$TMP/word.json"
t0=$(date +%s)
[ "$(code -H 'Content-Type: application/json' --data-binary @"$TMP/word.json" -m 150 "$(URL /v1/completions)")" = 400 ] || fail "long word"
[ $(( $(date +%s) - t0 )) -le 120 ] || fail "long word took more than 120 s (quadratic tokenization?)"
alive "long word"
ok "long inputs tokenize in bounded time"

# Special-token strings in message content stay plain text: 18 bytes, 18 tokens.
pt() { code -H 'Content-Type: application/json' -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":1}" "$(URL /v1/chat/completions)" > /dev/null
       usage prompt_tokens; }
n0=$(pt ""); n1=$(pt "<|message_system|>")
[ $((n1 - n0)) = 18 ] || fail "special token in content was not encoded as text ($n0 -> $n1)"
ok "special tokens in user content are plain text"

# --- bearer token, CORS opt-in --------------------------------------------------
start "$TMP/b.log" AGA_API_TOKEN=s3cret -- --cors-origin https://app.example
[ "$(code "$(URL /health)")" = 200 ] || fail "health must stay open"
[ "$(code "$(URL /v1/models)")" = 401 ] || fail "no token"
[ "$(code -H 'Authorization: Bearer wrong' "$(URL /v1/models)")" = 401 ] || fail "wrong token"
[ "$(code -H 'Authorization: Bearer s3cret' "$(URL /v1/models)")" = 200 ] || fail "right token"
[ "$(code -H 'Authorization: Bearer s3cret' "$(URL /nope)")" = 404 ] || fail "404 with token"
[ "$(code "$(URL /nope)")" = 401 ] || fail "unknown path without token"
curl -s -D "$TMP/h" -o /dev/null -X OPTIONS "$(URL /v1/chat/completions)"
grep -qi '^access-control-allow-origin: https://app.example' "$TMP/h" || fail "CORS origin"
grep -qi '^access-control-allow-headers: .*authorization' "$TMP/h" || fail "CORS headers"
ok "bearer token and CORS opt-in"

# A client that goes away mid-stream must not take the server down (SIGPIPE).
for _ in 1 2 3; do
  curl -s -N -m 0.2 -H 'Content-Type: application/json' \
    -H 'Authorization: Bearer s3cret' \
    -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":400,"stream":true}' "$(URL /v1/chat/completions)" > /dev/null || true
done
sleep 1; alive "client disconnect"
[ "$(code "$(URL /health)")" = 200 ] || fail "health after disconnects"
ok "client disconnects mid-stream"


# --- exposed without a token: warning ------------------------------------------
start "$TMP/c.log" -- --host 0.0.0.0 --max-queue 0
grep -q "without AGA_API_TOKEN" "$TMP/c.log" || fail "no warning when exposed without token"
[ "$(code -H 'Host: attacker.example' "$(URL /health)")" = 200 ] || fail "Host check must only apply on loopback"
[ "$(code -H 'Content-Type: application/json' -d "$CHAT" "$(URL /v1/chat/completions)")" = 200 ] || fail "--max-queue 0 must still serve an idle engine"
ok "warning when exposed without a token; --max-queue 0 serves an idle engine"

echo "server_limits: all checks passed"
