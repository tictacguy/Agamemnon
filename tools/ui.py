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
    img = Image.open(IMAGE).convert("RGB")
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
    art = _render_image(width=min(72, max(40, cols - 4)))
    console.print()
    if art is not None:
        console.print(art)  # left-aligned
    title = Text()
    title.append("A G A M E M N O N\n", style=f"bold {GOLD}")
    title.append("run Inkling — 975B params, 41B active — on a server you can afford",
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


def cmd_done(out_dir, port):
    # Copy-friendly: every command is flush-left on its own line (no indent, no
    # box border), each preceded by a '#' comment — triple-click grabs exactly
    # the command.
    blocks = [
        ("start the server in the background",
         f"nohup ./build/aga-serve --model {out_dir} --port {port} > aga.log 2>&1 &"),
        ("query it",
         f"curl -s http://localhost:{port}/v1/chat/completions "
         f"-H 'Content-Type: application/json' "
         f"-d '{{\"model\":\"inkling\",\"messages\":[{{\"role\":\"user\",\"content\":\"Hello\"}}]}}'"),
        ("watch progress (tokens/sec)", "tail -f aga.log"),
        ("stop the server", "pkill -f aga-serve"),
        ("or a one-shot generation",
         f"./build/aga-run --model {out_dir} --prompt \"Once upon a time\" --max-tokens 128 --stats"),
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
        "done": lambda: cmd_done(rest[0], rest[1]),
    }
    fn = fns.get(cmd)
    if fn is None:
        print(f"unknown ui command: {cmd}", file=sys.stderr); sys.exit(2)
    fn()


if __name__ == "__main__":
    main()
