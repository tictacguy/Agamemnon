#!/usr/bin/env python3
"""ui.py — terminal UI for the agamemnon setup wizard (rich + rich-pixels).

Renders assets/agamemnon.jpg as Unicode half-block "pixels" (▀/▄ + ANSI color)
plus styled banners, step headers and status lines. setup.sh shells out to the
subcommands here; if rich / rich-pixels / Pillow are missing it degrades to plain
text so the wizard still runs.

Subcommands:
    splash                      hero image + title card
    step   "1/6" "Title"        section header
    ok     "message"            success line
    warn   "message"            warning line
    err    "message"            error line
    panel  "title" "body"       framed panel
    note   "message"            dim indented line
    kv     "label" "value" "hint"       status line
    card   "MODEL" "PORT" "REC" "HAVE"  full command cheat-sheet
    done   "OUT_DIR" "PORT"     final "how to run" card
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGE = os.path.join(ROOT, "assets", "agamemnon.jpg")

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.rule import Rule
    from rich.text import Text
    _HAVE_RICH = True
    console = Console()
except Exception:  # rich not installed -> plain fallback
    _HAVE_RICH = False
    console = None

GOLD = "#d9b25a"
STEEL = "#8aa0b4"


# --------------------------------------------------------------------------
def _render_image(width=64):
    """Return a rich renderable of the hero image, or None if unavailable."""
    try:
        from rich_pixels import Pixels
        from PIL import Image
    except Exception:
        return None
    if not os.path.exists(IMAGE):
        return None
    # Keep the alpha channel: rich-pixels renders fully-transparent pixels as
    # blanks (showing the terminal background) instead of filling them black.
    img = Image.open(IMAGE).convert("RGBA")
    w, h = img.size
    # Half-block rendering packs 2 vertical pixels per character row, so a
    # width×(width*h/w) image displays with the correct aspect ratio.
    target_h = max(1, int(width * h / w))
    img = img.resize((width, target_h))
    return Pixels.from_image(img)


def cmd_splash():
    if not _HAVE_RICH:
        print("\n  A G A M E M N O N\n  a runtime for enormous sparse (MoE) models — built for Inkling\n")
        return
    cols = console.size.width
    art = _render_image(width=min(40, max(24, cols - 4)))
    console.print()
    if art is not None:
        console.print(art)  # left-aligned
    title = Text()
    title.append("A G A M E M N O N\n", style=f"bold {GOLD}")
    title.append("run Inkling — 975B params — on a server you can afford",
                 style=f"italic {STEEL}")
    console.print(title)  # left-aligned, under the image
    console.print()


def cmd_step(num, title):
    if not _HAVE_RICH:
        print(f"\n==> [{num}] {title}")
        return
    console.print()
    console.print(Rule(Text(f" {num}  {title} ", style=f"bold {GOLD}"), style=GOLD, align="left"))


def cmd_ok(msg):
    if _HAVE_RICH:
        console.print(f"  [green]✓[/green] {msg}")
    else:
        print(f"  ok: {msg}")


def cmd_warn(msg):
    if _HAVE_RICH:
        console.print(f"  [yellow]![/yellow] {msg}")
    else:
        print(f"  ! {msg}")


def cmd_err(msg):
    if _HAVE_RICH:
        console.print(f"  [red]✗[/red] {msg}")
    else:
        print(f"  x: {msg}", file=sys.stderr)


def cmd_panel(title, body):
    body = body.replace("\\n", "\n")  # honor literal \n passed from the shell
    if _HAVE_RICH:
        console.print(Panel(body, title=title, border_style=STEEL, expand=False))
    else:
        print(f"\n[{title}]\n{body}\n")


def cmd_menu(title, *opts):
    """Render a framed numbered menu. Each opt is "key|label|desc"."""
    rows = []
    for o in opts:
        parts = (o.split("|") + ["", "", ""])[:3]
        rows.append((parts[0], parts[1], parts[2]))
    if _HAVE_RICH:
        from rich.table import Table
        t = Table(show_header=False, box=None, padding=(0, 3, 0, 1))
        t.add_column(justify="right", style=f"bold {GOLD}", no_wrap=True)
        t.add_column(style="bold")
        t.add_column(style=STEEL)
        for k, l, d in rows:
            t.add_row(k, l, d)
        console.print()
        console.print(Panel(t, title=Text(title, style=f"bold {GOLD}"),
                            title_align="left", border_style=STEEL, expand=False))
    else:
        print(f"\n[{title}]")
        for k, l, d in rows:
            print(f"  {k}) {l}" + (f"  — {d}" if d else ""))


def cmd_note(msg):
    """A dim, indented informational line."""
    if _HAVE_RICH:
        console.print(f"  [dim]{msg}[/dim]")
    else:
        print(f"  {msg}")


def cmd_kv(label, value, hint=""):
    """A right-aligned key / bold value / dim hint status line."""
    if _HAVE_RICH:
        line = f"  [dim]{label:<14}[/dim] [bold]{value}[/bold]"
        if hint:
            line += f"  [dim]{hint}[/dim]"
        console.print(line)
    else:
        print(f"  {label:<14} {value}" + (f"  ({hint})" if hint else ""))


def cmd_card(model, port, rec="balanced", have_model="1"):
    """The command cheat-sheet printed at the end of setup: every `agamemnon`
    command grouped with a one-line description, so the user drives it directly."""
    port = int(port)
    # Each entry: (command, what it does, key options explained). Grouped by intent,
    # detailed but focused — one block per thing you'd actually want to do.
    groups = [
        ("CHAT & SERVE", [
            ("agamemnon chat", "talk to Inkling in the terminal (streams the reply + per-turn stats)",
             "profile: balanced | fullspeed | fullquality   ·   or a checkpoint: `chat int4`   ·   --watch: live heatmap"),
            (f"agamemnon serve --port {port}", "run it as an OpenAI-compatible HTTP API",
             "point any OpenAI client at http://localhost:%d/v1" % port),
        ]),
        ("RUN A SMALLER / FASTER INKLING", [
            ("agamemnon chat autotune --size 10", "chat with ~10B active params (sizes the experts first)",
             "--size B = ~B billion active (instant) · --target N = size for N tok/s (measured)"),
            ("agamemnon autotune --target 5", "find the experts/token that hit a speed target on your box",
             "measured; saved to .aga-tune and auto-applied by chat/serve · --d runs it in the background"),
        ]),
        ("MEASURE & LOOK INSIDE", [
            ("agamemnon evaluate", "benchmark on your hardware: perplexity + prefill/decode tok/s + latency + expert-I/O",
             "--max-tokens N sets the decode length"),
            ("agamemnon inspect", "visualize the model: neural-net map + thematic per-layer activity + hottest experts",
             "--heatmap: full layers×experts grid · --net: map only · --layer L: zoom one layer"),
        ]),
        ("BUILD CHECKPOINTS  (one-time, from the bf16 source)", [
            ("agamemnon build int4", "the balanced default — ~4x smaller, fast integer kernel",
             "add --d to run detached (survives SSH/VPN drop)"),
            ("agamemnon build int4-fse", "int4 + lossless rANS: ~27% less disk I/O, bit-identical output", ""),
            ("agamemnon build int2 | mixed", "smaller — fit the expert bank in RAM (mixed = hot int4 / cold int2)",
             "also: int8, vq2, auto, and the *-fse variants"),
        ]),
        ("MANAGE", [
            ("agamemnon models", "list local checkpoints (size + kind; flags incomplete builds)", ""),
            ("agamemnon rm int4-fse", "delete a checkpoint by name (frees disk; confirms first)", ""),
            ("agamemnon install / --help", "put agamemnon on PATH · full reference", ""),
        ]),
    ]
    footer = ("logs are hidden by default (spinner until first token) — add --verbose to show them.  "
              "env knobs: AGA_TOPK=3 (fewer experts) · AGA_SPEC=1 (speculative) · AGA_GPU=1 (offload, CUDA build).")
    if _HAVE_RICH:
        console.print()
        console.print(Rule(Text(" agamemnon is ready ", style="bold green"), style="green", align="left"))
        console.print(f"  [dim]profiles:[/dim] [bold]fullspeed[/bold] fastest · "
                      f"[bold]balanced[/bold] default · [bold]fullquality[/bold] bf16    "
                      f"[dim]best for your box:[/dim] [bold {GOLD}]{rec}[/bold {GOLD}]")
        if have_model != "1":
            console.print("  [yellow]![/yellow] no model yet — set [bold]AGA_SRC=/path/to/inkling[/bold], "
                          "then `agamemnon build int4`")
        for title, rows in groups:
            console.print(f"\n  [bold {GOLD}]{title}[/bold {GOLD}]")
            for cmd, desc, opts in rows:
                console.print(f"    [bold]{cmd}[/bold]  [dim]—[/dim] {desc}")
                if opts:
                    console.print(f"        [dim]{opts}[/dim]")
        console.print(f"\n  [dim]{footer}[/dim]")
        console.print(f"  [dim]model:[/dim] {model}")
        console.print()
    else:
        print("\n=== agamemnon is ready — run any of these ===")
        print(f"profile: fullspeed | balanced | fullquality   (recommended: {rec})")
        if have_model != "1":
            print("! no model yet — set AGA_SRC=/path/to/inkling, then: agamemnon build int4")
        for title, rows in groups:
            print(f"\n{title}")
            for cmd, desc, opts in rows:
                print(f"  {cmd}  — {desc}")
                if opts:
                    print(f"      {opts}")
        print(f"\n{footer}\nmodel: {model}\n")


def cmd_done(fast_dir, port, quality_dir=""):
    # fast_dir  = the checkpoint served for balanced/fullspeed (int4 if quantized,
    #             else the bf16 dir). quality_dir = the bf16 checkpoint for
    #             fullquality (falls back to fast_dir if not given).
    port = int(port)
    quality_dir = quality_dir or fast_dir
    blocks = [
        ("INTERACTIVE CHAT — talk to the model (streams + per-turn timing/throughput)",
         "agamemnon chat balanced        # or: fullspeed (fastest) / fullquality (best)"),
        ("START THE SERVER (OpenAI-compatible) with a profile",
         f"agamemnon serve fullspeed --port {port}"),
        ("query the server",
         f"curl -s http://localhost:{port}/v1/chat/completions "
         f"-H 'Content-Type: application/json' "
         f"-d '{{\"model\":\"inkling\",\"messages\":[{{\"role\":\"user\",\"content\":\"Ciao\"}}]}}'"),
        ("run it in the background instead",
         f"nohup agamemnon serve balanced --port {port} > aga.log 2>&1 &   # tail -f aga.log"),
        ("one-shot generation from the terminal",
         f"agamemnon chat balanced   # then type, or:  ./build/aga-run --model {fast_dir} --prompt '…'"),
    ]
    if _HAVE_RICH:
        console.print()
        console.print(Rule(Text(" agamemnon is ready ", style="bold green"), style="green", align="left"))
        for comment, cmd in blocks:
            console.print(f"[dim]# {comment}[/dim]")
            console.print(cmd, highlight=False, soft_wrap=True, markup=False, crop=False)
            console.print()
    else:
        print("\nagamemnon is ready.\n")
        for comment, cmd in blocks:
            print(f"# {comment}\n{cmd}\n")


def main():
    args = sys.argv[1:]
    if not args:
        cmd_splash(); return
    cmd, rest = args[0], args[1:]
    fns = {
        "splash": lambda: cmd_splash(),
        "step": lambda: cmd_step(rest[0], rest[1]),
        "ok": lambda: cmd_ok(rest[0]),
        "warn": lambda: cmd_warn(rest[0]),
        "err": lambda: cmd_err(rest[0]),
        "panel": lambda: cmd_panel(rest[0], rest[1]),
        "menu": lambda: cmd_menu(*rest),
        "note": lambda: cmd_note(rest[0]),
        "kv": lambda: cmd_kv(*rest[:3]),
        "card": lambda: cmd_card(*rest[:4]),
        "done": lambda: cmd_done(*rest[:3]),
    }
    fn = fns.get(cmd)
    if fn is None:
        print(f"unknown ui command: {cmd}", file=sys.stderr); sys.exit(2)
    fn()


if __name__ == "__main__":
    main()
