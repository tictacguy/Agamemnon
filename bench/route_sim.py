#!/usr/bin/env python3
"""Offline analysis of an agamemnon routing trace (aga-run --trace-out).

Replays the expert accesses of a real run against several cache policies and
answers, from data, questions that would otherwise need an engine change:

  cache      misses per token for LRU, LFU, LRU+LFU (close to the engine's
             LFRU) and Belady's optimal policy (knows the future, so it is an
             upper bound on what any eviction policy can achieve), for a sweep
             of cache sizes given as a fraction of all routed experts.
  prefetch   recall of the two predictors the engine uses today: the previous
             token's picks for the same layer, and the cross-layer "pilot"
             guess. Recall = fraction of the experts actually run that were
             predicted.
  verify     how many distinct experts a speculative verify of K drafted
             tokens touches per layer, relative to one token. This is the I/O
             price of MTP/n-gram drafts when decode is bound by expert reads.
  weights    combining-weight share of the expert with the smallest weight
             (what skipping or deferring it would drop), and how often
             truncating the top-k by selection score keeps a different set
             than truncating by combining weight.

Only decode accesses (b == 0) are used for prefetch/verify statistics; the
cache replay includes prefill so the cache starts in a realistic state.
Only the Python standard library is used.

Usage: python3 bench/route_sim.py TRACE.jsonl [--experts 256] [--k 6]
           [--fracs 0.05,0.1,0.2,0.4,0.6] [--json out.json]
"""
import argparse
import collections
import heapq
import json
import math
import sys


def load(path):
    recs = [json.loads(line) for line in open(path) if line.strip()]
    recs.sort(key=lambda r: (r["pos"], r["l"]))  # model order: token, then layer
    return recs


def ran(r):
    """Experts that actually ran (traces before the `run` field: first kr of top)."""
    return r["run"] if "run" in r else r["top"][: r["kr"]]


def logsig(x):
    return -math.log1p(math.exp(-x)) if x >= 0 else x - math.log1p(math.exp(x))


def accesses(recs):
    """Expert accesses in execution order.

    A batched pass (prefill or verify) runs layer by layer over all its tokens,
    so its accesses for one layer are the union over those tokens, touched once.
    Decode touches each token's experts layer by layer.
    """
    seq = []
    batch = collections.OrderedDict()  # (layer) -> set, for the current batch run
    last_b_pos = None

    def flush():
        for layer, ex in batch.items():
            for e in sorted(ex):
                seq.append((layer, e))
        batch.clear()

    for r in recs:
        run = ran(r)
        if r["b"]:
            if last_b_pos is not None and r["pos"] != last_b_pos and r["pos"] != last_b_pos + 1:
                flush()
            batch.setdefault(r["l"], set()).update(run)
            last_b_pos = r["pos"]
        else:
            if batch:
                flush()
                last_b_pos = None
            seq.extend((r["l"], e) for e in run)
    flush()
    return seq


def simulate(seq, cap, policy):
    """Return the number of misses for a cache of `cap` experts."""
    if cap <= 0:
        return len(seq)
    misses = 0
    if policy == "belady":
        nxt = [0] * len(seq)
        last = {}
        for i in range(len(seq) - 1, -1, -1):
            nxt[i] = last.get(seq[i], math.inf)
            last[seq[i]] = i
        cache = {}   # key -> next use
        heap = []    # (-next_use, key), lazy
        for i, key in enumerate(seq):
            if key not in cache:
                misses += 1
                if len(cache) >= cap:
                    while heap:
                        nu, k = heapq.heappop(heap)
                        if k in cache and cache[k] == -nu:
                            del cache[k]
                            break
            cache[key] = nxt[i]
            heapq.heappush(heap, (-nxt[i], key))
        return misses
    if policy == "lru":
        od = collections.OrderedDict()
        for key in seq:
            if key in od:
                od.move_to_end(key)
                continue
            misses += 1
            if len(od) >= cap:
                od.popitem(last=False)
            od[key] = True
        return misses
    # LFU (ties broken by recency) and LRFU (frequency with exponential recency
    # decay, half-life = `cap` accesses). For LRFU every entry decays at the same
    # rate, so the order of two entries never changes while neither is touched:
    # log2(freq) + last_use / cap is a time-invariant priority. Both use a heap
    # with lazy invalidation.
    freq, prio, heap = {}, {}, []
    for clock, key in enumerate(seq, 1):
        hit = key in prio
        if not hit:
            misses += 1
            if len(prio) >= cap:
                while True:
                    pr, k = heapq.heappop(heap)
                    if prio.get(k) == pr:
                        del prio[k]
                        break
        freq[key] = freq.get(key, 0) + 1
        f = freq[key]
        pr = (f, clock) if policy == "lfu" else (math.log2(f) + clock / cap,)
        prio[key] = pr
        heapq.heappush(heap, (pr, key))
    return misses


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--experts", type=int, default=256, help="routed experts per layer")
    ap.add_argument("--k", type=int, default=6, help="trained top-k")
    ap.add_argument("--fracs", default="0.05,0.1,0.2,0.4,0.6")
    ap.add_argument("--max-verify", type=int, default=8)
    ap.add_argument("--json", help="write all numbers here")
    args = ap.parse_args()

    recs = load(args.trace)
    dec = [r for r in recs if not r["b"]]
    layers = sorted({r["l"] for r in recs})
    n_tok_dec = len({r["pos"] for r in dec})
    out = {"trace": args.trace, "records": len(recs), "moe_layers": len(layers),
           "decode_tokens": n_tok_dec}

    # --- cache replay
    seq = accesses(recs)
    universe = len(layers) * args.experts
    dec_share = sum(r["kr"] for r in dec) / max(1, len(seq))
    out["accesses"] = len(seq)
    out["cache"] = []
    for frac in [float(x) for x in args.fracs.split(",")]:
        cap = int(frac * universe)
        row = {"frac": frac, "capacity": cap}
        for pol in ("lru", "lfu", "lrfu", "belady"):
            m = simulate(seq, cap, pol)
            row[pol + "_miss_rate"] = m / len(seq)
        out["cache"].append(row)

    # --- prefetch recall (decode only)
    by_layer_prev = {}
    prev_hits = prev_tot = pilot_hits = pilot_tot = either_hits = 0
    for r in dec:
        run = set(ran(r))
        prev = by_layer_prev.get(r["l"])
        pil = set(r["pilot"])
        if prev is not None:
            prev_hits += len(run & prev)
            prev_tot += len(run)
            either_hits += len(run & (prev | pil))
        if r["pilot"]:
            pilot_hits += len(run & pil)
            pilot_tot += len(run)
        by_layer_prev[r["l"]] = run
    out["prefetch"] = {
        "prev_token_recall": prev_hits / prev_tot if prev_tot else None,
        "pilot_recall": pilot_hits / pilot_tot if pilot_tot else None,
        "union_recall": either_hits / prev_tot if prev_tot else None,
    }

    # --- verify cost: distinct experts over K+1 consecutive decode tokens
    per_layer = collections.defaultdict(list)
    for r in dec:
        per_layer[r["l"]].append(set(ran(r)))
    verify = []
    for K in range(0, args.max_verify + 1):
        ratios = []
        for sets in per_layer.values():
            for i in range(0, len(sets) - K):
                u = set().union(*sets[i:i + K + 1])
                ratios.append(len(u) / max(1, len(sets[i])))
        if ratios:
            verify.append({"K": K, "distinct_vs_one_token": sum(ratios) / len(ratios),
                           "naive": K + 1})
    out["verify"] = verify

    # --- weights: smallest-expert share and selection vs weight order
    min_share, disagree = [], collections.Counter()
    for r in dec:
        lg = r["lg"][: args.k]
        lp = [logsig(x) for x in lg] + [logsig(x) for x in r["sh"]]
        m = max(lp)
        w = [math.exp(v - m) for v in lp]
        z = sum(w)
        routed = w[: len(lg)]
        min_share.append(min(routed) / z)
        for k1 in (2, 3, 4):
            by_sel = set(range(k1))
            by_w = set(sorted(range(len(lg)), key=lambda i: -lg[i])[:k1])
            disagree[k1] += by_sel != by_w
    n = max(1, len(dec))
    out["weights"] = {
        "min_routed_weight_share_mean": sum(min_share) / n,
        "topk_order_disagreement": {str(k): disagree[k] / n for k in (2, 3, 4)},
    }

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)

    # --- human-readable summary
    print(f"trace {args.trace}: {out['records']} records, {out['moe_layers']} MoE layers, "
          f"{n_tok_dec} decode tokens, {out['accesses']} expert accesses "
          f"({dec_share:.0%} from decode)")
    print("\ncache miss rate (lower is better)")
    print("  frac  capacity    LRU    LFU   LRFU  Belady")
    for row in out["cache"]:
        print(f"  {row['frac']:.2f}  {row['capacity']:8d}  {row['lru_miss_rate']:.3f}  "
              f"{row['lfu_miss_rate']:.3f}  {row['lrfu_miss_rate']:.3f}  {row['belady_miss_rate']:.3f}")
    p = out["prefetch"]
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
    print(f"\nprefetch recall: previous token {fmt(p['prev_token_recall'])}, "
          f"pilot {fmt(p['pilot_recall'])}, either {fmt(p['union_recall'])}")
    print("\nverify cost (distinct experts per layer vs one token)")
    for v in verify:
        print(f"  K={v['K']}: {v['distinct_vs_one_token']:.2f}x  (no overlap would be {v['naive']}x)")
    wt = out["weights"]
    print(f"\nsmallest routed expert carries {wt['min_routed_weight_share_mean']:.3f} of the "
          f"combining weight on average")
    print("top-k truncated by selection score vs by weight differ in: " +
          ", ".join(f"k={k}: {v:.1%}" for k, v in wt["topk_order_disagreement"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
