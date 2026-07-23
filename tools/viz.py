#!/usr/bin/env python3
"""viz.py — visualize MoE expert routing from the terminal.

Reads a frequency file written by `aga-run --freq-out FILE` (per-(layer,expert)
selection counts) and renders, in the terminal:

  1. a GitHub-contribution-style HEATMAP  — rows = MoE layers, columns = experts,
     each cell shaded by how often that expert was routed to;
  2. a routing GRAPH                       — per-layer load-concentration bars +
     the globally hottest experts;
  3. a SUMMARY                             — coverage, skew, and the hot-tail
     share that motivates mixed-precision.

Usage:
  tools/viz.py FREQ.json --model MODEL_DIR [--layer L] [--top N]

Degrades to plain ASCII shading if `rich` isn't installed.
"""
import argparse
import json
import math
import os
import sys

# GitHub's contribution palette (empty → hottest).
RAMP = ["#0e4429", "#006d32", "#26a641", "#39d353"]
EMPTY = "grey23"
ASCII_RAMP = " .:-=+*#%@"

try:
    from rich.console import Console
    from rich.text import Text
    from rich.rule import Rule
    _RICH = True
    console = Console()
except Exception:
    _RICH = False
    console = None

GOLD = "#d9b25a"
STEEL = "#8aa0b4"


def term_width():
    if _RICH:
        return console.size.width
    try:
        return os.get_terminal_size().columns
    except Exception:
        return 100


def load_config(model_dir):
    """Return (n_experts, n_layers, dense_idx, topk) — from config.json if we can."""
    n_experts, n_layers, dense_idx, topk = 0, 0, 0, 0
    if model_dir:
        p = os.path.join(model_dir, "config.json")
        if os.path.exists(p):
            try:
                c = json.load(open(p))
                c = c.get("text_config", c)
                n_experts = int(c.get("n_routed_experts", 0) or 0)
                n_layers = int(c.get("num_hidden_layers", 0) or 0)
                dense_idx = int(c.get("dense_mlp_idx", 0) or 0)
                topk = int(c.get("num_experts_per_tok", 0) or 0)
            except Exception:
                pass
    return n_experts, n_layers, dense_idx, topk


def level(v, vmax):
    """Map a usage count to a 0..4 shade level on a log scale (routing is skewed)."""
    if v <= 0 or vmax <= 0:
        return 0
    frac = math.log1p(v) / math.log1p(vmax)
    return max(1, min(len(RAMP), int(math.ceil(frac * len(RAMP)))))


def heat_cell(lv):
    if _RICH:
        if lv == 0:
            return Text("·", style=EMPTY)
        return Text("■", style=RAMP[lv - 1])
    return ASCII_RAMP[int(lv / len(RAMP) * (len(ASCII_RAMP) - 1))] if lv else "·"


def render_heatmap(freq, n_experts, dense_idx, vmax):
    layers = sorted(freq.keys())
    if n_experts <= 0:
        n_experts = 1 + max((max(m.keys()) for m in freq.values() if m), default=0)

    label_w = max(len(f"L{l}") for l in layers) + 1 if layers else 3
    avail = max(8, term_width() - label_w - 2)
    binsz = max(1, math.ceil(n_experts / avail))
    ncols = math.ceil(n_experts / binsz)

    if _RICH:
        console.print(Rule(Text(" expert activation heatmap ", style=f"bold {GOLD}"),
                           style=GOLD, align="left"))
        legend = Text("  routed  ", style="dim")
        legend.append("less ", style="dim")
        legend.append("·", style=EMPTY)
        for c in RAMP:
            legend.append("■", style=c)
        legend.append(" more", style="dim")
        if binsz > 1:
            legend.append(f"    (each cell = up to {binsz} experts, max)", style="dim")
        console.print(legend)
        for l in layers:
            row = Text(f"L{l}".rjust(label_w) + " ", style=STEEL)
            m = freq[l]
            for c in range(ncols):
                lo, hi = c * binsz, min(n_experts, (c + 1) * binsz)
                v = max((m.get(e, 0) for e in range(lo, hi)), default=0)
                row.append_text(heat_cell(level(v, vmax)))
            console.print(row)
    else:
        print("== expert activation heatmap ==")
        for l in layers:
            m = freq[l]
            cells = ""
            for c in range(ncols):
                lo, hi = c * binsz, min(n_experts, (c + 1) * binsz)
                v = max((m.get(e, 0) for e in range(lo, hi)), default=0)
                cells += heat_cell(level(v, vmax))
            print(f"L{l}".rjust(label_w) + " " + cells)


def bar(frac, width):
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    if _RICH:
        return "█" * full + "░" * (width - full)
    return "#" * full + "-" * (width - full)


def render_graph(freq, n_experts, topk, top_n):
    layers = sorted(freq.keys())
    # Per-layer concentration: share of selections handled by the busiest 15%.
    hot_frac = 0.15
    if _RICH:
        console.print()
        console.print(Rule(Text(" routing concentration by layer ", style=f"bold {GOLD}"),
                           style=GOLD, align="left"))
        console.print("  [dim]bar = share of routing handled by the busiest 15% of experts "
                      "(higher = more skewed → mixed-precision pays off)[/dim]")
    bw = max(10, min(40, term_width() - 28))
    for l in layers:
        counts = sorted(freq[l].values(), reverse=True)
        tot = sum(counts)
        if tot <= 0:
            continue
        k = max(1, int(len(counts) * hot_frac)) if counts else 1
        share = sum(counts[:k]) / tot
        line = f"  L{str(l).rjust(3)}  {bar(share, bw)}  {share*100:4.0f}%   {tot} sel"
        if _RICH:
            console.print(line, style=STEEL, highlight=False)
        else:
            print(line)

    # Globally hottest experts.
    allx = [((l, e), h) for l, m in freq.items() for e, h in m.items() if h > 0]
    allx.sort(key=lambda x: x[1], reverse=True)
    if allx:
        vmax = allx[0][1]
        if _RICH:
            console.print()
            console.print(Rule(Text(" hottest experts ", style=f"bold {GOLD}"), style=GOLD, align="left"))
        else:
            print("== hottest experts ==")
        for (l, e), h in allx[:top_n]:
            line = f"  L{str(l).rjust(3)} · e{str(e).rjust(4)}  {bar(h / vmax, bw)}  {h}"
            if _RICH:
                console.print(line, style=STEEL, highlight=False)
            else:
                print(line)


def render_summary(freq, n_experts, n_layers, dense_idx, topk):
    layers = sorted(freq.keys())
    moe_layers = n_layers - dense_idx if n_layers else len(layers)
    total_sel = sum(sum(m.values()) for m in freq.values())
    used = {(l, e) for l, m in freq.items() for e, h in m.items() if h > 0}
    slots = (moe_layers * n_experts) if (moe_layers and n_experts) else len(used)
    cover = 100.0 * len(used) / slots if slots else 0.0
    # Global hot-tail share (top 15% of all (layer,expert) by usage).
    vals = sorted((h for m in freq.values() for h in m.values() if h > 0), reverse=True)
    k = max(1, int(len(vals) * 0.15)) if vals else 1
    tail = 100.0 * sum(vals[:k]) / sum(vals) if vals else 0.0
    lines = [
        ("routed selections", f"{total_sel:,}" + (f"  (top-{topk} per token)" if topk else "")),
        ("experts touched", f"{len(used):,} / {slots:,}  ({cover:.0f}% of the bank)"),
        ("hot-tail share", f"top 15% of experts handled {tail:.0f}% of routing"),
        ("MoE layers", f"{moe_layers}  (layers {dense_idx}..{n_layers-1 if n_layers else '?'})"),
    ]
    if _RICH:
        console.print()
        console.print(Rule(Text(" summary ", style=f"bold {GOLD}"), style=GOLD, align="left"))
        for k_, v in lines:
            console.print(f"  [dim]{k_:<20}[/dim] [bold]{v}[/bold]")
        console.print(f"\n  [dim]tip: high hot-tail share → `agamemnon build mixed` keeps the hot "
                      f"experts int4 and the cold tail int2.[/dim]\n")
    else:
        print("== summary ==")
        for k_, v in lines:
            print(f"  {k_:<20} {v}")


def main():
    ap = argparse.ArgumentParser(description="visualize MoE expert routing")
    ap.add_argument("freq", help="frequency JSON from `aga-run --freq-out`")
    ap.add_argument("--model", default="", help="model dir (reads config.json for expert/layer counts)")
    ap.add_argument("--layer", type=int, default=-1, help="zoom a single layer (bar chart of its experts)")
    ap.add_argument("--top", type=int, default=12, help="how many hottest experts to list")
    a = ap.parse_args()

    try:
        raw = json.load(open(a.freq))
    except Exception as e:
        print(f"viz: cannot read {a.freq}: {e}", file=sys.stderr)
        return 2
    # {"layer": {"expert": heat}} with string keys -> ints.
    freq = {int(l): {int(e): int(h) for e, h in m.items()} for l, m in raw.items()}
    freq = {l: m for l, m in freq.items() if m}
    if not freq:
        print("viz: no routing recorded (run a prompt through a MoE model first)", file=sys.stderr)
        return 1

    n_experts, n_layers, dense_idx, topk = load_config(a.model)
    vmax = max((h for m in freq.values() for h in m.values()), default=1)

    if a.layer >= 0:
        m = freq.get(a.layer, {})
        if _RICH:
            console.print(Rule(Text(f" layer {a.layer} — expert usage ", style=f"bold {GOLD}"),
                               style=GOLD, align="left"))
        bw = max(10, min(48, term_width() - 20))
        for e, h in sorted(m.items(), key=lambda x: x[1], reverse=True):
            line = f"  e{str(e).rjust(4)}  {bar(h / vmax, bw)}  {h}"
            print(line) if not _RICH else console.print(line, style=STEEL, highlight=False)
        return 0

    if _RICH:
        console.print()
    render_heatmap(freq, n_experts, dense_idx, vmax)
    render_graph(freq, n_experts, topk, a.top)
    render_summary(freq, n_experts, n_layers, dense_idx, topk)
    return 0


if __name__ == "__main__":
    sys.exit(main())
