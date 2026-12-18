#!/usr/bin/env python3
"""Reproducible benchmark runner for agamemnon.

Runs `aga-run --evaluate` (or any aga-run arguments) N times and records, for
every run, the scorecard the engine prints plus what the engine cannot see
about itself:

  * bytes actually read from storage (/proc/<pid>/io read_bytes, so page-cache
    hits are excluded) and bytes requested through read()/pread() (rchar);
  * peak resident memory (VmHWM) and wall time;
  * how much of the checkpoint sits in the page cache before and after the run,
    because warm and cold runs are not comparable. Per-file residency uses
    mincore, which Linux (>= 5.2) only answers truthfully for files the caller
    may write; for other files it reports every page as resident. In that case
    the per-file number is recorded as null and only the system-wide `Cached`
    figure from /proc/meminfo is kept, as a coarse proxy.

Only the Python standard library is used. Results are appended as JSON lines.

Example:
  python3 bench/bench.py --aga build-cpu/aga-run --model /path/to/inkling-mixed \
      --runs 3 --max-tokens 32 --tag baseline --out results/baseline.jsonl
  python3 bench/bench.py ... --env AGA_TOPK=4 --tag topk4
"""
import argparse
import ctypes
import ctypes.util
import json
import mmap
import os
import platform
import re
import subprocess
import sys
import threading
import time

PAGE = os.sysconf("SC_PAGE_SIZE")
_libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                       ctypes.c_int, ctypes.c_long]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_LOW_BIT = bytes(i & 1 for i in range(256))


def _file_resident_bytes(path):
    """Bytes of `path` currently in the page cache (mincore on a read-only map)."""
    size = os.path.getsize(path)
    if size == 0:
        return 0, 0
    with open(path, "rb") as f:
        # Map through libc (not Python's mmap) because mincore needs the raw
        # address. Mapping does not read the file, so it does not warm the cache.
        p = _libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, f.fileno(), 0)
        if p in (None, ctypes.c_void_p(-1).value):
            return 0, size
        try:
            vec = (ctypes.c_ubyte * ((size + PAGE - 1) // PAGE))()
            if _libc.mincore(ctypes.c_void_p(p), size, vec) != 0:
                return 0, size
            # Bit 0 of each byte says whether that page is resident.
            low = bytes(vec).translate(_LOW_BIT)
            resident = len(low) - low.count(0)
        finally:
            _libc.munmap(ctypes.c_void_p(p), size)
    return min(resident * PAGE, size), size


def _meminfo_gb(keys=("Cached", "MemAvailable")):
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            if k in keys:
                out[k.lower() + "_gb"] = int(v.split()[0]) * 1024 / 1e9
    return out


def page_cache_residency(model_dir):
    files = [os.path.join(model_dir, n) for n in sorted(os.listdir(model_dir))
             if n.endswith(".safetensors")]
    tot = sum(os.path.getsize(f) for f in files)
    out = {"checkpoint_gb": tot / 1e9, **_meminfo_gb()}
    if all(os.access(f, os.W_OK) for f in files):
        res = sum(_file_resident_bytes(f)[0] for f in files)
        out["resident_gb"] = res / 1e9
        out["resident_frac"] = res / tot if tot else 0.0
    else:
        out["resident_gb"] = out["resident_frac"] = None  # mincore would lie
    return out


def _read_proc(pid):
    io, hwm = {}, None
    try:
        with open(f"/proc/{pid}/io") as f:
            for line in f:
                k, v = line.split(":")
                io[k.strip()] = int(v)
    except OSError:
        pass
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    hwm = int(line.split()[1]) * 1024
    except OSError:
        pass
    return io, hwm


SCORE_PATTERNS = {
    "ppl": r"perplexity\s+([0-9.]+)",
    "prefill_tps": r"prefill\s+([0-9.]+) tok/s",
    "decode_tps": r"decode\s+([0-9.]+) tok/s",
    "p50_ms": r"p50\s+([0-9.]+) ms",
    "p90_ms": r"p90\s+([0-9.]+) ms",
    "p99_ms": r"p99\s+([0-9.]+) ms",
    "spec_accept_pct": r"speculative\s+([0-9.]+)% drafts",
    "tokens_per_forward": r"([0-9.]+) tokens/forward",
    "cache_hit_pct": r"expert I/O\s+([0-9.]+)% cache hit",
    "decode_gb_streamed": r"([0-9.]+) GB streamed during decode",
}


def parse_scorecard(text):
    out = {}
    for k, pat in SCORE_PATTERNS.items():
        m = re.search(pat, text)
        if m:
            out[k] = float(m.group(1))
    return out


def run_once(args, run_idx):
    env = os.environ.copy()
    for kv in args.env:
        k, _, v = kv.partition("=")
        env[k] = v
    cmd = [args.aga, "--model", args.model]
    cmd += args.extra if args.extra else ["--evaluate", "--max-tokens", str(args.max_tokens)]
    if args.numactl:
        cmd = ["numactl"] + args.numactl.split() + cmd

    before = page_cache_residency(args.model) if not args.no_residency else None
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    last_io, peak = {}, 0
    # Poll /proc while the engine runs; the last sample before exit is the total.
    out_chunks, err_chunks = [], []
    t_out = threading.Thread(target=lambda: out_chunks.append(proc.stdout.read()))
    t_err = threading.Thread(target=lambda: err_chunks.append(proc.stderr.read()))
    t_out.start(); t_err.start()
    target = proc.pid
    series = []  # (t, read_bytes, rchar): lets prefill and decode I/O be told apart
    while proc.poll() is None:
        io, hwm = _read_proc(target)
        if io:
            last_io = io
            series.append((round(time.monotonic() - t0, 2), io.get("read_bytes", 0),
                           io.get("rchar", 0)))
        if hwm:
            peak = max(peak, hwm)
        time.sleep(args.poll)
    t_out.join(); t_err.join()
    wall = time.monotonic() - t0
    after = page_cache_residency(args.model) if not args.no_residency else None
    stdout = "".join(out_chunks)
    rec = {
        "tag": args.tag, "run": run_idx, "cmd": cmd, "env": args.env,
        "exit": proc.returncode, "wall_s": wall,
        "disk_read_gb": last_io.get("read_bytes", 0) / 1e9,
        "rchar_gb": last_io.get("rchar", 0) / 1e9,
        "peak_rss_gb": peak / 1e9,
        "page_cache_before": before, "page_cache_after": after,
        "io_series": series,
        "score": parse_scorecard(stdout),
        "stdout_tail": stdout[-3000:],
        "stderr_tail": "".join(err_chunks)[-3000:],
    }
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aga", required=True, help="path to aga-run")
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", required=True, help="JSON lines file to append to")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the engine")
    ap.add_argument("--numactl", default="", help='options for numactl; pass as --numactl="--interleave=all" (argparse rejects a separate value that starts with --)')
    ap.add_argument("--poll", type=float, default=0.5)
    ap.add_argument("--no-residency", action="store_true")
    ap.add_argument("extra", nargs="*", help="aga-run args instead of --evaluate (after --)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta = {"host": platform.node(), "kernel": platform.release(),
            "cpus": os.cpu_count(), "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    for i in range(args.runs):
        rec = run_once(args, i)
        rec["meta"] = meta
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        s = rec["score"]
        print(f"[{args.tag} #{i}] exit={rec['exit']} wall={rec['wall_s']:.0f}s "
              f"decode={s.get('decode_tps')} tok/s prefill={s.get('prefill_tps')} "
              f"ppl={s.get('ppl')} disk={rec['disk_read_gb']:.1f} GB "
              f"rss={rec['peak_rss_gb']:.1f} GB", flush=True)
        if rec["exit"] != 0:
            print(rec["stderr_tail"], file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
