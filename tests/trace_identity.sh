#!/usr/bin/env bash
# --trace-out must not change what the engine computes.
#
# Builds the tiny random model (bf16 experts: per-token path) and its int4
# version (batched expert-major prefill path), runs greedy generation with and
# without --trace-out, and requires byte-identical output. Then checks that
# every trace line has the expected fields and covers both paths.
#
# Usage: tests/trace_identity.sh <build-dir> [python]   (python needs numpy)
set -euo pipefail
BUILD=${1:?build dir}
PY=${2:-python3}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

"$PY" "$ROOT/tools/make_tiny_model.py" --out "$TMP/bf16" --layers 4 --experts 8 --active 2 \
  --shared 1 --seed 7 > /dev/null
"$PY" "$ROOT/tools/quantize.py" --src "$TMP/bf16" --out "$TMP/int4" --dtype int4 > /dev/null

fail=0
for m in bf16 int4; do
  args=(--model "$TMP/$m" --device cpu --prompt "hello world, this is a trace test" \
        --max-tokens 24 --temp 0 --quiet)
  AGA_THREADS=2 "$BUILD/aga-run" "${args[@]}" > "$TMP/$m.plain" 2>/dev/null
  AGA_THREADS=2 "$BUILD/aga-run" "${args[@]}" --trace-out "$TMP/$m.trace" > "$TMP/$m.traced" 2>/dev/null
  if cmp -s "$TMP/$m.plain" "$TMP/$m.traced"; then
    echo "ok   $m: output identical with and without --trace-out"
  else
    echo "FAIL $m: output differs with --trace-out"; fail=1
  fi
  "$PY" - "$TMP/$m.trace" "$m" <<'EOF' || fail=1
import json, sys
path, name = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(path)]
need = {"pos", "l", "b", "kr", "top", "lg", "sh", "run", "pilot"}
bad = [r for r in rows if set(r) != need or len(r["top"]) != len(r["lg"]) or len(r["run"]) != r["kr"] or not set(r["run"]) <= set(r["top"])]
assert rows, "empty trace"
assert not bad, f"{len(bad)} malformed rows, e.g. {bad[0]}"
paths = {r["b"] for r in rows}
if name == "int4":
    assert paths == {0, 1}, f"expected batched prefill and decode rows, got b={paths}"
print(f"ok   {name}: {len(rows)} trace rows well formed (paths b={sorted(paths)})")
EOF
done
exit $fail
