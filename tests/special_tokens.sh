#!/usr/bin/env bash
# Special tokens must not reach the reply text. For each tokenizer (tiktoken as
# in Inkling, HF tokenizer.json BPE, bytes) a control token decodes to "" with
# decode_text, keeps its marker with decode_token, and ordinary tokens are
# unchanged. Added tokens flagged "special": false stay visible.
#
# Usage: tests/special_tokens.sh <build-dir> [python]   (python needs numpy)
set -euo pipefail
export LC_ALL=C

BUILD=$(cd "$1" && pwd)
PY=${2:-python3}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

"$PY" "$ROOT/tools/make_tiny_model.py" --out "$TMP/base" --layers 2 --experts 4 --active 2 \
  --seed 5 > /dev/null
for t in tiktoken bpe bytes; do cp -R "$TMP/base" "$TMP/$t"; done

"$PY" - "$TMP" <<'EOF'
import base64, json, os, sys
d = sys.argv[1]
os.makedirs(d + "/tiktoken/tiktoken")
lines = [f"{base64.b64encode(bytes([i])).decode()} {i}" for i in range(256)]
open(d + "/tiktoken/tiktoken/tokenizer.model", "w").write("\n".join(lines) + "\n")
dec = {"300": {"content": "<|content_text|>", "special": True},
       "301": {"content": "<|end_message|>"},
       "302": {"content": "<|plain_added|>", "special": False}}
json.dump({"added_tokens_decoder": dec}, open(d + "/tiktoken/tokenizer_config.json", "w"))
tj = {"model": {"type": "BPE", "vocab": {"h": 104, "i": 105}, "merges": []},
      "added_tokens": [{"id": 300, "content": "<|content_text|>", "special": True},
                       {"id": 302, "content": "<|plain_added|>", "special": False}]}
json.dump(tj, open(d + "/bpe/tokenizer.json", "w"))
EOF

# One line per id: "<id> special=<0|1> token=<hex> text=<hex or ->".
expect() {  # model id special token text
  local got
  got=$("$BUILD/decode_ids" "$TMP/$1" "$2" 2> "$TMP/err") || { cat "$TMP/err" >&2; fail "$1: decode_ids exited"; }
  [ "$got" = "$2 special=$3 token=$4 text=$5" ] || fail "$1 id $2: got '$got'"
}
hex() { printf '%s' "$1" | od -An -tx1 | tr -d ' \n'; }
CT=$(hex "<|content_text|>"); EM=$(hex "<|end_message|>"); PA=$(hex "<|plain_added|>")
EOS=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['eos_token_id'])" "$TMP/base/config.json")

expect tiktoken 104 0 68 68
expect tiktoken 300 1 "$CT" -
expect tiktoken 301 1 "$EM" -
expect tiktoken 302 0 "$PA" "$PA"
echo "ok   tiktoken: special tokens hidden, ordinary and non-special added tokens kept"

expect bpe 104 0 68 68
expect bpe 300 1 "$CT" -
expect bpe 302 0 "$PA" "$PA"
echo "ok   bpe: special tokens hidden, ordinary and non-special added tokens kept"

expect bytes 65 0 41 41
expect bytes "$EOS" 1 - -
echo "ok   bytes: eos is special, bytes kept"
echo "special_tokens: all checks passed"
