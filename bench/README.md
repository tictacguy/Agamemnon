# Benchmark and research tooling

Scripts used to measure Agamemnon and to test the research hypotheses. Raw
results go in `bench/results/`, which is not versioned. Write-ups with cleaned
data go in `docs/research/`.

| Script | What it does |
|---|---|
| `bench.py` | Runs `aga-run` several times. Records tok/s, latency percentiles, peak RSS, bytes read from disk, page cache and wall time. |
| `route_sim.py` | Replays routing traces (`aga-run --trace-out`) through cache policies (LRU, LFU, LRFU, Belady). Measures prefetch recall and verify cost. |
| `score_compare.py` | Compares two `aga-run --score` outputs: perplexity, delta NLL, top-1 agreement, KL bound. |
| `micro_sweep.sh` | Compute-only sweep on a small model: quantization, threads, NUMA placement. |
| `guarded_run.sh` | Runs a command in a systemd user scope with memory and CPU limits and a watchdog. Exits 137 when the watchdog fires. |
| `evening_batch.sh` | The full evening run: traces, H1 scores, repeated baseline, micro sweep. |

## Times are server-local

`START_AT=HH:MM` in `evening_batch.sh` is read with the server's clock
(`date -d "today HH:MM"`). The inference server runs on UTC, one hour behind
Italian time (CET), so `START_AT=20:00` starts at 21:00 in Italy. That is
still inside the "after 20:00" window, so it is left as is. Convert the time
when you need a precise start.
