#!/usr/bin/env python3
"""Compare teacher-forced scores (aga-run --score ... --score-out FILE).

For a reference file (e.g. the trained top-6) and one or more candidates
(e.g. AGA_TOPK=3 with and without a fix) reports, per candidate:

  ppl        perplexity on the scored text;
  dNLL       mean change of the true token's negative log-likelihood versus the
             reference, with its standard error over positions;
  top1       fraction of positions where the candidate's most likely token is
             the reference's most likely token;
  KL         mean KL(reference || candidate) over the reference's top-16
             tokens. When a token is missing from the candidate's top-16 its
             log-prob is bounded above by the candidate's 16th log-prob, so the
             value is a lower bound on the KL restricted to that support.

Usage: python3 bench/score_compare.py REF.jsonl CAND.jsonl [CAND2.jsonl ...] [--md]
"""
import argparse
import json
import math
import sys


def load(path):
    rows = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            rows[r["i"]] = r
    return rows


def compare(ref, cand):
    common = sorted(set(ref) & set(cand))
    if not common:
        raise SystemExit("no common positions")
    dn, kls, agree = [], [], 0
    nll_c = 0.0
    for i in common:
        a, b = ref[i], cand[i]
        if a["t"] != b["t"]:
            raise SystemExit(f"different text at position {i}")
        nll_c -= b["lp"]
        dn.append(a["lp"] - b["lp"])  # = NLL_cand - NLL_ref
        agree += a["top"][0][0] == b["top"][0][0]
        cb = {t: lp for t, lp in b["top"]}
        floor = b["top"][-1][1]
        kl = 0.0
        for t, lpa in a["top"]:
            kl += math.exp(lpa) * (lpa - cb.get(t, floor))
        kls.append(kl)
    n = len(common)
    mean = sum(dn) / n
    var = sum((x - mean) ** 2 for x in dn) / max(1, n - 1)
    return {"n": n, "ppl": math.exp(nll_c / n), "dnll": mean, "dnll_se": math.sqrt(var / n),
            "top1": agree / n, "kl": sum(kls) / n}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("cands", nargs="+")
    ap.add_argument("--md", action="store_true", help="print a markdown table")
    args = ap.parse_args()
    ref = load(args.ref)
    ref_ppl = math.exp(-sum(r["lp"] for r in ref.values()) / len(ref))
    rows = [(c, compare(ref, load(c))) for c in args.cands]
    if args.md:
        print(f"Reference `{args.ref}`: {len(ref)} positions, perplexity {ref_ppl:.4f}\n")
        print("| candidate | ppl | dNLL vs ref (± s.e.) | top-1 agreement | KL(ref‖cand) |")
        print("|---|---|---|---|---|")
        for c, s in rows:
            print(f"| `{c}` | {s['ppl']:.4f} | {s['dnll']:+.4f} ± {s['dnll_se']:.4f} | "
                  f"{s['top1']:.3f} | {s['kl']:.4f} |")
    else:
        print(f"reference {args.ref}: n={len(ref)} ppl={ref_ppl:.4f}")
        for c, s in rows:
            print(f"{c}: n={s['n']} ppl={s['ppl']:.4f} dNLL={s['dnll']:+.4f}±{s['dnll_se']:.4f} "
                  f"top1={s['top1']:.3f} KL>={s['kl']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
