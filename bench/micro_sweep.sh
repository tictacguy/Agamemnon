#!/usr/bin/env bash
# Compute-floor micro-benchmark on an Inkling-shaped synthetic model.
#
# The model has Inkling's real layer shapes (hidden 6144, expert FFN 3072,
# top-6 routed + 2 shared, 64 heads / 8 KV heads, relative attention, short
# convs) but only 1 dense + 4 MoE layers with 16 experts each, so it fits in
# RAM and nothing streams from disk. Decode time per token on it is therefore
# the compute cost of 1 dense + 4 MoE layers, which we scale to Inkling's
# 2 dense + 64 MoE layers to get the compute floor of the real model.
#
# Build the model first (numpy only):
#   python3 tools/make_tiny_model.py --out models/ink-shape/bf16 --layers 5 \
#     --dense-layers 1 --experts 16 --active 6 --shared 2 --hidden 6144 \
#     --heads 64 --kv-heads 8 --inter 3072 --dense-inter 24576 --vocab 320 \
#     --qk-norm --sconv 4 --relative 16 --rel-extent 1024 --sliding 512 --seed 0
#   python3 tools/quantize.py --src models/ink-shape/bf16 --out models/ink-shape/int4 --dtype int4
#   python3 tools/quantize.py --src models/ink-shape/bf16 --out models/ink-shape/int2 --dtype int2
#
# Usage: bench/micro_sweep.sh <aga-run> <models/ink-shape> <out.jsonl> [runs]
set -euo pipefail
AGA=$1; M=$2; OUT=$3; RUNS=${4:-3}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}

run() {  # tag model [bench.py args...]
  local tag=$1 model=$2; shift 2
  nice -n 19 "$PY" "$HERE/bench.py" --aga "$AGA" --model "$model" --runs "$RUNS" \
    --max-tokens 32 --tag "$tag" --out "$OUT" "$@"
}

for q in int4 int2; do
  # At most 64 threads: leave cores free for other services on a shared host.
  for t in 8 16 36 64; do
    run "$q-t$t" "$M/$q" --env AGA_THREADS=$t
    run "$q-t$t-interleave" "$M/$q" --env AGA_THREADS=$t --numactl="--interleave=all"
  done
  # One NUMA node only (cores and memory of node 0).
  run "$q-t18-node0" "$M/$q" --env AGA_THREADS=18 --numactl="--cpunodebind=0 --membind=0"
  # fp32 activations instead of the int8 x int4 integer dot.
  run "$q-t36-noi8act" "$M/$q" --env AGA_THREADS=36 --env AGA_NO_I8ACT=1
done
