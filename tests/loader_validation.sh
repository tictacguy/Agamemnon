#!/usr/bin/env bash
# The checkpoint loader must reject corrupted or inconsistent model files with
# an error message, never crash. Each case corrupts a fresh copy of a tiny
# model and expects aga-run to exit with a plain error (no signal), then a
# fuzz pass mutates safetensors headers at random. Build with -DAGA_ASAN=ON to
# also catch out-of-bounds reads that would not crash.
#
# Usage: tests/loader_validation.sh <build-dir> [python] [fuzz-iterations]
set -euo pipefail
export LC_ALL=C

BUILD=$(cd "$1" && pwd)
PY=${2:-python3}
FUZZ=${3:-200}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

"$PY" "$ROOT/tools/make_tiny_model.py" --out "$TMP/bf16" --layers 3 --experts 4 --active 2 \
  --shared 1 --seed 5 > /dev/null
"$PY" "$ROOT/tools/quantize.py" --src "$TMP/bf16" --out "$TMP/int4" --dtype int4 > /dev/null
"$BUILD/aga-fse-pack" "$TMP/int4" "$TMP/fse" > /dev/null 2>&1

run() {  # run <model-dir>: prints the exit code
  local rc=0
  "$BUILD/aga-run" --model "$1" --prompt "hi" --max-tokens 2 --temp 0 --seed 1 \
    > "$TMP/out" 2> "$TMP/err" || rc=$?
  echo "$rc"
}
for m in bf16 int4 fse; do [ "$(run "$TMP/$m")" = 0 ] || { cat "$TMP/err" >&2; fail "clean $m model"; }; done
echo "ok   clean bf16, int4 and fse models load"

# Header surgery helper: edit.py <shard> <python expression on h (header dict)>
cat > "$TMP/edit.py" <<'EOF'
import json, struct, sys
path, code = sys.argv[1], sys.argv[2]
raw = open(path, "rb").read()
n = struct.unpack("<Q", raw[:8])[0]
h = json.loads(raw[8:8 + n]); data = raw[8 + n:]
exec(code)
hb = h if isinstance(h, bytes) else json.dumps(h).encode()
open(path, "wb").write(struct.pack("<Q", len(hb)) + hb + data)
EOF

case_n=0
expect_error() {  # expect_error <description> <model-dir> <stderr pattern>
  local rc; rc=$(run "$2")
  case_n=$((case_n + 1))
  [ "$rc" -ne 0 ] || fail "$1: accepted"
  [ "$rc" -lt 128 ] || { tail -3 "$TMP/err" >&2; fail "$1: killed by signal $((rc - 128))"; }
  grep -qi -- "$3" "$TMP/err" || { tail -3 "$TMP/err" >&2; fail "$1: no clear error (want /$3/)"; }
  echo "ok   $1"
}
fresh() { rm -rf "$TMP/c"; cp -R "$TMP/$1" "$TMP/c"; }
shard() { ls "$TMP/c"/model-layer-001*.safetensors | head -1; }
holding() {  # holding <tensor-name-suffix>: the shard of $TMP/c that stores it
  "$PY" - "$TMP/c" "$1" <<'EOF'
import json, os, struct, sys
d, suffix = sys.argv[1], sys.argv[2]
for f in sorted(os.listdir(d)):
    if f.endswith(".safetensors"):
        raw = open(os.path.join(d, f), "rb").read(1 << 20)
        n = struct.unpack("<Q", raw[:8])[0]
        if any(k.endswith(suffix) for k in json.loads(raw[8:8 + n])): print(os.path.join(d, f)); break
EOF
}

fresh int4; "$PY" - "$(shard)" <<'EOF'
import struct, sys
p = sys.argv[1]; raw = bytearray(open(p, "rb").read()); raw[:8] = struct.pack("<Q", 1 << 40); open(p, "wb").write(raw)
EOF
expect_error "header length beyond the file" "$TMP/c" "header length"

fresh int4; f=$(shard); "$PY" -c "import os,sys; p=sys.argv[1]; os.truncate(p, os.path.getsize(p) - 64)" "$f"
expect_error "truncated shard" "$TMP/c" "out of bounds"

fresh bf16; "$PY" "$TMP/edit.py" "$(holding embed.weight)" \
  'k = next(k for k in h if k.endswith("embed.weight")); h[k]["shape"][0] *= 2'
expect_error "shape larger than the data" "$TMP/c" "shape and dtype describe"

fresh int4; "$PY" "$TMP/edit.py" "$(shard)" \
  'k = next(k for k in h if k != "__metadata__"); h[k]["shape"] = [-1] + h[k]["shape"][1:]'
expect_error "negative dimension" "$TMP/c" "bad shape"

fresh int4; "$PY" "$TMP/edit.py" "$(shard)" \
  'k = next(k for k in h if k != "__metadata__"); h[k]["dtype"] = "Q9"'
expect_error "unknown dtype" "$TMP/c" "unsupported dtype"

fresh int4; "$PY" "$TMP/edit.py" "$(shard)" 'h = b"[" * 100000 + b"]" * 100000'
expect_error "deeply nested header" "$TMP/c" "parse error"

fresh bf16; "$PY" - "$TMP/c/config.json" <<'EOF'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c["text_config"]["vocab_size"] = 4096; json.dump(c, open(p, "w"))
EOF
expect_error "embedding smaller than the vocabulary" "$TMP/c" "embed.weight"

fresh bf16; "$PY" - "$TMP/c/config.json" <<'EOF'
import json, sys
p = sys.argv[1]; c = json.load(open(p)); c["text_config"]["num_key_value_heads"] = 0; json.dump(c, open(p, "w"))
EOF
expect_error "zero KV heads in config" "$TMP/c" "n_kv_heads"

fresh int4; echo '{"expert_qtype": "int4", "group_size": 0}' > "$TMP/c/quant.json"
expect_error "zero group size" "$TMP/c" "group_size"

fresh int4; "$PY" "$TMP/edit.py" "$(shard)" '
k = next(k for k in h if k.endswith("experts.w2_weight.scale"))
a, b = h[k]["data_offsets"]; h[k]["shape"][0] -= 1
h[k]["data_offsets"] = [a, a + (b - a) // (h[k]["shape"][0] + 1) * h[k]["shape"][0]]'
expect_error "scales for fewer experts than the config" "$TMP/c" "experts:"

fresh fse; "$PY" - "$(shard)" <<'EOF'
import json, struct, sys
p = sys.argv[1]; raw = bytearray(open(p, "rb").read())
n = struct.unpack("<Q", raw[:8])[0]; h = json.loads(raw[8:8 + n])
k = next(k for k in h if k.endswith("w13_weight.fse_off"))
a = 8 + n + h[k]["data_offsets"][0]
raw[a + 8:a + 16] = struct.pack("<q", 1 << 50)  # expert 0 ends far past the blob
open(p, "wb").write(raw)
EOF
expect_error "FSE offsets past the blob" "$TMP/c" "fse_off"

# Fuzz: random byte mutations inside one shard's header must never crash.
"$PY" - "$TMP" "$FUZZ" "$BUILD/aga-run" <<'EOF'
import os, random, shutil, struct, subprocess, sys
tmp, iters, exe = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rng = random.Random(1234)
src = os.path.join(tmp, "int4")
shard = sorted(f for f in os.listdir(src) if f.startswith("model-layer-001"))[0]
crashes = 0
for i in range(iters):
    dst = os.path.join(tmp, "fz"); shutil.rmtree(dst, ignore_errors=True); shutil.copytree(src, dst)
    p = os.path.join(dst, shard); raw = bytearray(open(p, "rb").read())
    n = struct.unpack("<Q", raw[:8])[0]
    for _ in range(rng.randint(1, 8)):
        j = rng.randrange(8, 8 + n)
        raw[j] = rng.choice(b'0123456789-[]{},:" eE.') if rng.random() < 0.7 else rng.randrange(256)
    open(p, "wb").write(raw)
    r = subprocess.run([exe, "--model", dst, "--prompt", "hi", "--max-tokens", "2", "--temp", "0", "--seed", "1"],
                       capture_output=True, timeout=60)
    if r.returncode < 0 or r.returncode >= 128 or b"AddressSanitizer" in r.stderr or b"runtime error" in r.stderr:
        crashes += 1
        print("crash on iteration", i, "rc", r.returncode, r.stderr[-300:].decode("latin1"), file=sys.stderr)
print(f"fuzz: {iters} header mutations, {crashes} crashes")
sys.exit(1 if crashes else 0)
EOF
echo "loader_validation: $case_n corruption cases rejected cleanly"
