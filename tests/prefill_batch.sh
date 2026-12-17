#!/usr/bin/env bash
# Batched prefill must give the same generation as token-by-token prefill.
#
# AGA_PREFILL_CHUNK=1 makes every prefill step a single token, which takes the
# per-token forward; the default chunk takes the expert-major batched path
# (Model::moe_batch). Greedy output must match on a plain int4 checkpoint and
# on a mixed int4 (hot) / int2 (cold) one, where the batched path used to read
# int2 experts as int4.
#
# Usage: tests/prefill_batch.sh <build-dir> [python]   (python needs numpy)
set -euo pipefail
export LC_ALL=C

BUILD=$(cd "$1" && pwd)
PY=${2:-python3}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

"$PY" "$ROOT/tools/make_tiny_model.py" --out "$TMP/bf16" --layers 3 --experts 8 --active 2 \
  --shared 1 --seed 11 > /dev/null
"$PY" "$ROOT/tools/quantize.py" --src "$TMP/bf16" --out "$TMP/int4" --dtype int4 > /dev/null
"$PY" "$ROOT/tools/quantize.py" --src "$TMP/bf16" --out "$TMP/mixed" --dtype int4 --mixed \
  --hi-frac 0.5 > /dev/null
[ -f "$TMP/mixed/hot_map.json" ] || fail "quantize --mixed wrote no hot_map.json"

PROMPT="A long prompt so that prefill runs as one batch of many tokens through every layer"
gen() {  # model chunk
  AGA_PREFILL_CHUNK=$2 "$BUILD/aga-run" --model "$TMP/$1" --prompt "$PROMPT" --max-tokens 16 \
    --temp 0 --seed 1 2> "$TMP/$1.$2.err" \
    || { rc=$?; tail -5 "$TMP/$1.$2.err" >&2; fail "$1: aga-run exited $rc"; }
}
for m in int4 mixed; do
  a=$(gen "$m" 1 | od -An -tx1); b=$(gen "$m" 512 | od -An -tx1)
  [ -n "$a" ] || fail "$m: empty output"
  grep -Eq "batch=([2-9]|[1-9][0-9]+)\)" "$TMP/$m.512.err" || fail "$m: batched prefill was not used"
  [ "$a" = "$b" ] || fail "$m: batched prefill output differs from per-token prefill"
  echo "ok   $m: batched prefill equals per-token prefill"
done
echo "prefill_batch: all checks passed"
