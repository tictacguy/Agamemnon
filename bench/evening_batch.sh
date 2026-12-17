#!/usr/bin/env bash
# Evening research batch for a SHARED host (see bench/guarded_run.sh).
#
# 1. routing traces: 3 fixed prompts x 128 decode tokens (H2)
# 2. teacher-forced scores of bench/data/eval_text.txt for H1:
#    trained top-6 (reference) and top-3 with every combination of
#    AGA_TOPK_ORDER=weight and AGA_TOPK_NORM=6
# 3. baseline `--evaluate`, 3 runs
# 4. compute-floor micro sweep on the Inkling-shaped synthetic model
#
# Every engine run goes through guarded_run.sh with the same memory cap, so
# the numbers describe agamemnon with a capped page cache, not the whole box.
#
# Usage: bench/evening_batch.sh <aga-run> <model-dir> <synthetic-dir> <out-dir>
# Env:   START_AT=HH:MM (wait until then), WATCH_PID, MEM_HIGH, MEM_MAX,
#        RAM_FRACT, THREADS, PYTHON
set -uo pipefail
AGA=$1; MODEL=$2; SYN=$3; OUT=$4
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
export MEM_HIGH=${MEM_HIGH:-140G} MEM_MAX=${MEM_MAX:-170G} CPU_QUOTA=${CPU_QUOTA:-3200%}
export MIN_AVAIL_GB=${MIN_AVAIL_GB:-8} WATCH_PID=${WATCH_PID:-}
RAM_FRACT=${RAM_FRACT:-0.45}   # of host RAM, kept under MEM_HIGH
THREADS=${THREADS:-32}
mkdir -p "$OUT"
export GUARD_LOG="$OUT/guard.log"

if [ -n "${START_AT:-}" ]; then
  now=$(date +%s); start=$(date -d "today $START_AT" +%s)
  [ "$start" -gt "$now" ] && { echo "waiting until $START_AT"; sleep $((start - now)); }
fi
echo "batch start $(date -Is)" | tee -a "$OUT/batch.log"

g() { "$HERE/guarded_run.sh" "$@"; }
envs="AGA_THREADS=$THREADS AGA_RAM_FRACT=$RAM_FRACT"
stop_if_tripped() {  # the watchdog fired: do not keep loading a degraded host
  if [ "$1" = 137 ]; then echo "watchdog stop, batch aborted" | tee -a "$OUT/batch.log"; exit 137; fi
}

# 1. traces
prompts=(
  "Explain in a few paragraphs why the sky is blue during the day and red at sunset."
  "Write a Python function that merges two sorted lists into one sorted list, with a short docstring and two tests."
  "Write the opening of a short story about a lighthouse keeper who finds a message in a bottle."
)
for i in 0 1 2; do
  TIMEOUT=2400 g env $envs "$PY" "$HERE/bench.py" --aga "$AGA" --model "$MODEL" --runs 1 \
    --tag "trace$i" --out "$OUT/traces.jsonl" --no-residency -- \
    --device cpu --prompt "${prompts[$i]}" --max-tokens 128 --temp 0 --stats \
    --trace-out "$OUT/trace$i.jsonl"
  rc=$?; echo "trace$i rc=$rc" | tee -a "$OUT/batch.log"; stop_if_tripped $rc
done

# 2. H1 scores
score() {  # name, extra env...
  local name=$1; shift
  TIMEOUT=3600 g env $envs AGA_SCORE_CHUNK=1024 "$@" /usr/bin/time -v "$AGA" --model "$MODEL" \
    --device cpu --quiet --score "$HERE/data/eval_text.txt" --score-out "$OUT/score_$name.jsonl" \
    > "$OUT/score_$name.log" 2>&1
  rc=$?; echo "score_$name rc=$rc" | tee -a "$OUT/batch.log"; stop_if_tripped $rc
}
score ref
score k3          AGA_TOPK=3
score k3_weight   AGA_TOPK=3 AGA_TOPK_ORDER=weight
score k3_norm6    AGA_TOPK=3 AGA_TOPK_NORM=6
score k3_both     AGA_TOPK=3 AGA_TOPK_ORDER=weight AGA_TOPK_NORM=6
"$PY" "$HERE/score_compare.py" "$OUT/score_ref.jsonl" "$OUT"/score_k3*.jsonl --md \
  > "$OUT/h1_table.md" 2>&1

# 3. baseline evaluate
TIMEOUT=5400 g env $envs "$PY" "$HERE/bench.py" --aga "$AGA" --model "$MODEL" --runs 3 \
  --max-tokens 64 --tag baseline --out "$OUT/baseline.jsonl" --no-residency
rc=$?; echo "baseline rc=$rc" | tee -a "$OUT/batch.log"; stop_if_tripped $rc

# 4. compute floor (synthetic model in RAM, little disk I/O)
# Up to 64 threads (micro_sweep.sh), leaving cores free for other services.
CPU_QUOTA=6400% TIMEOUT=7200 g env PYTHON="$PY" "$HERE/micro_sweep.sh" "$AGA" "$SYN" "$OUT/micro.jsonl" 3
echo "micro rc=$?" | tee -a "$OUT/batch.log"
echo "batch end $(date -Is)" | tee -a "$OUT/batch.log"
