#!/usr/bin/env python3
"""viz.py — visualize Inkling's MoE routing and architecture from the terminal.

Reads a frequency file written by `aga-run --freq-out FILE` (per-(layer,expert)
selection counts) and renders, in the terminal:

  * a NEURAL-NETWORK map      — the model's components (embedding, attention, MoE
                                router, experts, output) drawn as a themed flow,
                                each part a different colour;
  * a per-layer ACTIVITY bar  — one glyph per layer (the "brain regions"), so all
                                66 layers fit on one line instead of 66;
  * the hottest EXPERTS graph — which experts actually did the work;
  * a SUMMARY                 — coverage, skew, hot-tail share.

  --heatmap adds the full GitHub-style layers×experts grid (big; opt-in).
  --net     shows only the network map.
  --layer L zooms one layer as a per-expert bar chart.

Degrades to plain ASCII if `rich` isn't installed.
"""
import argparse
import json
import math
import os
import sys

# Accent + heat ramp built around #009fe3 (empty → hottest).
ACCENT = "#009fe3"
RAMP = ["#0a4a63", "#0a6f9c", "#009fe3", "#5cc8f5"]
EMPTY = "grey30"
ASCII_RAMP = " .:-=+*#%@"
SPARK = " ▁▂▃▄▅▆▇█"

# Themed colours for the network components ("different parts of the brain").
THEME = {
    "embed":  "#c586e0",  # violet
    "attn":   "#4ec9b0",  # teal
    "router": "#d9b25a",  # gold
    "moe":    "#009fe3",  # accent blue
    "shared": "#5cc8f5",  # light blue
    "dense":  "#8aa0b4",  # steel
    "norm":   "grey54",
    "out":    "#c586e0",  # violet
}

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
    """Return a dict of the architecture fields we can read from config.json."""
    c = {"n_experts": 0, "n_layers": 0, "dense_idx": 0, "topk": 0, "n_shared": 0,
         "hidden": 0, "vocab": 0, "heads": 0, "kv_heads": 0, "head_dim": 0,
         "swin": 0, "moe_inter": 0, "dense_inter": 0}
    if model_dir:
        p = os.path.join(model_dir, "config.json")
        if os.path.exists(p):
            try:
                j = json.load(open(p))
                j = j.get("text_config", j)
                g = lambda *ks: next((int(j[k]) for k in ks if j.get(k) not in (None, 0)), 0)
                c.update(n_experts=g("n_routed_experts"), n_layers=g("num_hidden_layers"),
                         dense_idx=g("dense_mlp_idx", "first_k_dense_layer"), topk=g("num_experts_per_tok"),
                         n_shared=g("n_shared_experts"), hidden=g("hidden_size"), vocab=g("vocab_size"),
                         heads=g("num_attention_heads"),
                         kv_heads=g("num_key_value_heads", "swa_num_key_value_heads", "num_attention_heads"),
                         head_dim=g("head_dim"), swin=g("sliding_window_size", "sliding_window"),
                         moe_inter=g("moe_intermediate_size", "moe_intermediate", "intermediate_size"),
                         dense_inter=g("dense_intermediate_size", "intermediate_size"))
            except Exception:
                pass
    return c


# Thematic depth bands — transformer layers specialize by depth, so we colour the
# network in three "regions" (early/middle/late), the closest honest analogue to
# "parts of the brain". Intensity still encodes routing; hue encodes the region.
BANDS = [("#4ec9b0", "early · surface/syntax"),
         ("#009fe3", "middle · semantics"),
         ("#c586e0", "late · task/output")]

def band_index(pos_frac):
    return 0 if pos_frac < 1/3 else (1 if pos_frac < 2/3 else 2)

def human(n):
    for u, d in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= d:
            return f"{n/d:.1f}{u}".replace(".0", "")
    return str(int(n))


def level(v, vmax):
    if v <= 0 or vmax <= 0:
        return 0
    return max(1, min(4, int(math.ceil(math.log1p(v) / math.log1p(vmax) * 4))))


def blue_glyph(frac):
    """A block glyph (▁..█) coloured on the blue ramp by frac in [0,1]."""
    frac = max(0.0, min(1.0, frac))
    ch = SPARK[int(frac * (len(SPARK) - 1))]
    if not _RICH:
        return ch if frac > 0 else "·"
    lv = max(1, min(4, int(math.ceil(frac * 4)))) if frac > 0 else 0
    return Text(ch, style=RAMP[lv - 1] if lv else EMPTY)


def bar(frac, width, color=None):
    frac = max(0.0, min(1.0, frac))
    full = int(frac * width)
    s = ("█" * full + "░" * (width - full)) if _RICH else ("#" * full + "-" * (width - full))
    if _RICH and color:
        return Text(s, style=color)
    return s


# --------------------------------------------------------------------------
def render_network(cfg, freq):
    """Neural-network map: a themed component flow with real dimensions/params,
    plus a per-layer activity strip coloured by thematic depth region."""
    nL, dense, nexp = cfg["n_layers"], cfg["dense_idx"], cfg["n_experts"]
    if nL <= 0:
        nL = 1 + max(freq.keys())
    if nexp <= 0:
        nexp = 1 + max((max(m) for m in freq.values() if m), default=0)
    hid, vocab, topk, nsh = cfg["hidden"], cfg["vocab"], cfg["topk"], cfg["n_shared"]
    heads, kvh, hd, swin = cfg["heads"], cfg["kv_heads"], cfg["head_dim"], cfg["swin"]
    minter, dinter = cfg["moe_inter"], cfg["dense_inter"]
    nmoe = max(0, nL - dense)

    # Parameter accounting (rough, from config) for the readout.
    per_expert = 3 * minter * hid if (minter and hid) else 0
    q_dim = heads * hd if (heads and hd) else hid
    kv_dim = kvh * hd if (kvh and hd) else hid
    attn = nL * (2 * hid * q_dim + 2 * hid * kv_dim)
    embed = vocab * hid * 2
    dense_ffn = dense * 3 * dinter * hid
    routed = nexp * per_expert * nmoe
    shared_p = nsh * per_expert * nmoe
    total = attn + embed + dense_ffn + routed + shared_p
    fixed = attn + embed + dense_ffn
    def activeB(ke): return (fixed + (ke + nsh) * per_expert * nmoe)

    def line(parts):
        if _RICH:
            t = Text("  ")
            for s, st in parts:
                t.append(s, style=st)
            console.print(t)
        else:
            print("  " + "".join(s for s, _ in parts))

    if _RICH:
        console.print(Rule(Text(" neural network — Inkling MoE ", style=f"bold {ACCENT}"),
                           style=ACCENT, align="left"))
    else:
        print("== neural network — Inkling MoE ==")

    line([("● embedding", THEME["embed"]),
          (f"    {human(vocab)} tokens → {hid}-d" + (f"   ({human(embed)} params)" if embed else ""), "dim")])
    line([("│", "dim")])
    line([(f"▼ {nL}× transformer block", "bold"),
          (f"   layers 0–{dense-1} dense · {dense}–{nL-1} MoE" if dense else "", "dim")])
    line([("│  ", "dim"), ("├─ ● attention", THEME["attn"]),
          (f"   {heads} q-heads / {kvh} kv-heads × {hd}d" + (f" · sliding-window {swin}" if swin else "") + " · QK-norm · RoPE", "dim")])
    line([("│  ", "dim"), ("└─ ● MoE FFN", THEME["moe"]),
          ("   router → ", "dim"), (f"top-{topk}", THEME["router"]),
          (" of ", "dim"), (f"{nexp} experts", THEME["moe"]),
          (f" + {nsh} shared", THEME["shared"]),
          (f"   (expert FFN {minter}-d, {human(per_expert)} ea)" if per_expert else "", "dim")])
    line([("│", "dim")])
    line([("● norm → unembed → logits", THEME["out"]), (f"    → {human(vocab)} vocab", "dim")])

    if total:
        line([("", None)])
        line([("params   ", "dim"), (f"{human(total)} total", "bold"),
              (f"   ·   {human(activeB(topk))} active/token", "bold"),
              (f"  (top-{topk}: {human((topk+nsh)*per_expert*nmoe)} experts + {human(fixed)} always-on)", "dim")])
        line([("note     ", "dim"),
              ("active params change every token — the experts stream from the full bank, they are not a resident small model", "dim")])

    # Per-layer activity strip: one glyph per MoE layer, HEIGHT = routing
    # concentration, HUE = thematic depth region (early/middle/late).
    moe = sorted(l for l in freq if freq[l])
    if not moe:
        return
    def concentration(l):
        cs = sorted(freq[l].values(), reverse=True)
        tot = sum(cs)
        if tot <= 0:
            return 0.0
        kk = max(1, int(len(cs) * 0.15))
        return sum(cs[:kk]) / tot
    print()
    if _RICH:
        console.print(Rule(Text(" thematic regions · per-layer activity ", style=f"bold {ACCENT}"),
                           style=STEEL, align="left"))
        leg = Text("  ")
        for hexc, name in BANDS:
            leg.append("■ ", style=hexc); leg.append(name + "   ", style="dim")
        console.print(leg)
        row = Text("  ")
        for i, l in enumerate(moe):
            hexc = BANDS[band_index(i / max(1, len(moe) - 1))][0]
            frac = concentration(l)
            ch = SPARK[int(max(0.0, min(1.0, frac)) * (len(SPARK) - 1))]
            row.append(ch if frac > 0 else "·", style=hexc if frac > 0 else EMPTY)
        console.print(row)
        console.print(f"  [dim]L{moe[0]} … L{moe[-1]}   (height = routing concentration; colour = depth region)[/dim]")
    else:
        print("  thematic regions · per-layer activity (early|middle|late):")
        print("  " + "".join(SPARK[int(concentration(l) * (len(SPARK) - 1))] for l in moe))


def _shade(hexc, frac):
    """Scale a hex colour by brightness frac in [0,1] (min-floor for visibility)."""
    r = int(hexc[1:3], 16); g = int(hexc[3:5], 16); b = int(hexc[5:7], 16)
    s = 0.45 + 0.55 * max(0.0, min(1.0, frac))
    return f"#{int(r*s):02x}{int(g*s):02x}{int(b*s):02x}"

def render_heatmap(cfg, freq, vmax):
    nexp = cfg["n_experts"] or (1 + max((max(m) for m in freq.values() if m), default=0))
    layers = sorted(l for l in freq if freq[l])
    label_w = max((len(f"L{l}") for l in layers), default=3) + 1
    avail = max(8, term_width() - label_w - 2)
    binsz = max(1, math.ceil(nexp / avail))
    ncols = math.ceil(nexp / binsz)
    if _RICH:
        console.print()
        console.print(Rule(Text(" expert activation heatmap — depth regions ", style=f"bold {ACCENT}"),
                           style=ACCENT, align="left"))
        legend = Text("  ")
        for hexc, name in BANDS:
            legend.append("■ ", style=hexc); legend.append(name.split(" ")[0] + "  ", style="dim")
        legend.append(f"  (brightness = usage{f'; {binsz} experts/cell' if binsz > 1 else ''})", style="dim")
        console.print(legend)
    else:
        print("== expert activation heatmap ==")
    for i, l in enumerate(layers):
        m = freq[l]
        hexc = BANDS[band_index(i / max(1, len(layers) - 1))][0]
        if _RICH:
            row = Text(f"L{l}".rjust(label_w) + " ", style=STEEL)
            for c in range(ncols):
                lo, hi = c * binsz, min(nexp, (c + 1) * binsz)
                v = max((m.get(e, 0) for e in range(lo, hi)), default=0)
                lv = level(v, vmax)
                row.append("■" if lv else "·", style=_shade(hexc, lv / 4.0) if lv else EMPTY)
            console.print(row)
        else:
            cells = "".join(ASCII_RAMP[-1] if level(max((m.get(e,0) for e in range(c*binsz,min(nexp,(c+1)*binsz))), default=0), vmax) else "·" for c in range(ncols))
            print(f"L{l}".rjust(label_w) + " " + cells)


def render_hottest(freq, top_n):
    allx = [((l, e), h) for l, m in freq.items() for e, h in m.items() if h > 0]
    allx.sort(key=lambda x: x[1], reverse=True)
    if not allx:
        return
    vmax = allx[0][1]
    bw = max(10, min(40, term_width() - 26))
    if _RICH:
        console.print()
        console.print(Rule(Text(" hottest experts (who did the work) ", style=f"bold {ACCENT}"),
                           style=ACCENT, align="left"))
    else:
        print("== hottest experts ==")
    for (l, e), h in allx[:top_n]:
        pre = f"  L{str(l).rjust(3)} · e{str(e).rjust(4)}  "
        if _RICH:
            t = Text(pre, style=STEEL); t.append_text(bar(h / vmax, bw, ACCENT))
            t.append(f"  {h}", style="dim"); console.print(t)
        else:
            print(pre + bar(h / vmax, bw) + f"  {h}")


def render_summary(cfg, freq):
    layers = sorted(l for l in freq if freq[l])
    nexp, nL, dense, topk = cfg["n_experts"], cfg["n_layers"], cfg["dense_idx"], cfg["topk"]
    moe_layers = (nL - dense) if nL else len(layers)
    total = sum(sum(m.values()) for m in freq.values())
    used = {(l, e) for l, m in freq.items() for e, h in m.items() if h > 0}
    slots = (moe_layers * nexp) if (moe_layers and nexp) else len(used)
    cover = 100.0 * len(used) / slots if slots else 0.0
    vals = sorted((h for m in freq.values() for h in m.values() if h > 0), reverse=True)
    k = max(1, int(len(vals) * 0.15)) if vals else 1
    tail = 100.0 * sum(vals[:k]) / sum(vals) if vals else 0.0
    rows = [
        ("routed selections", f"{total:,}" + (f"  (top-{topk} per token)" if topk else "")),
        ("experts touched", f"{len(used):,} / {slots:,}  ({cover:.0f}% of the bank)"),
        ("hot-tail share", f"top 15% of experts handled {tail:.0f}% of routing"),
    ]
    if _RICH:
        console.print()
        console.print(Rule(Text(" summary ", style=f"bold {ACCENT}"), style=ACCENT, align="left"))
        for a, b in rows:
            console.print(f"  [dim]{a:<20}[/dim] [bold]{b}[/bold]")
        console.print(f"\n  [dim]tip: high hot-tail share → `agamemnon build mixed` keeps the hot "
                      f"experts int4 and the cold tail int2.[/dim]\n")
    else:
        print("== summary ==")
        for a, b in rows:
            print(f"  {a:<20} {b}")


def render_layer_zoom(cfg, freq, layer, vmax):
    m = freq.get(layer, {})
    if _RICH:
        console.print(Rule(Text(f" layer {layer} — expert usage ", style=f"bold {ACCENT}"),
                           style=ACCENT, align="left"))
    else:
        print(f"== layer {layer} — expert usage ==")
    bw = max(10, min(48, term_width() - 20))
    for e, h in sorted(m.items(), key=lambda x: x[1], reverse=True):
        pre = f"  e{str(e).rjust(4)}  "
        if _RICH:
            t = Text(pre, style=STEEL); t.append_text(bar(h / (vmax or 1), bw, ACCENT))
            t.append(f"  {h}", style="dim"); console.print(t)
        else:
            print(pre + bar(h / (vmax or 1), bw) + f"  {h}")


def main():
    ap = argparse.ArgumentParser(description="visualize Inkling MoE routing + architecture")
    ap.add_argument("freq", help="frequency JSON from `aga-run --freq-out`")
    ap.add_argument("--model", default="", help="model dir (reads config.json)")
    ap.add_argument("--layer", type=int, default=-1, help="zoom a single layer (bar chart)")
    ap.add_argument("--top", type=int, default=12, help="how many hottest experts to list")
    ap.add_argument("--heatmap", action="store_true", help="also show the full layers×experts grid")
    ap.add_argument("--net", action="store_true", help="show only the neural-network map")
    a = ap.parse_args()

    try:
        raw = json.load(open(a.freq))
    except Exception as e:
        print(f"viz: cannot read {a.freq}: {e}", file=sys.stderr); return 2
    freq = {int(l): {int(e): int(h) for e, h in m.items()} for l, m in raw.items()}
    freq = {l: m for l, m in freq.items() if m}
    if not freq:
        print("viz: no routing recorded (run a prompt through a MoE model first)", file=sys.stderr)
        return 1

    cfg = load_config(a.model)
    vmax = max((h for m in freq.values() for h in m.values()), default=1)

    if _RICH:
        console.print()
    if a.layer >= 0:
        render_layer_zoom(cfg, freq, a.layer, vmax)
        return 0

    render_network(cfg, freq)
    if a.net:
        return 0
    if a.heatmap:
        render_heatmap(cfg, freq, vmax)
    render_hottest(freq, a.top)
    render_summary(cfg, freq)
    if not a.heatmap and _RICH:
        console.print("  [dim]run with --heatmap for the full per-expert grid, "
                      "--layer L to zoom a layer.[/dim]\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
