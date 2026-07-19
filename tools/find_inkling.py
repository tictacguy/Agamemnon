#!/usr/bin/env python3
"""find_inkling.py — locate an already-downloaded Inkling checkpoint.

Prints the path to a directory containing config.json (+ weight shards) and exits
0 if found, else exits 1. Checks, in order:
  1. $AGA_SRC
  2. the HuggingFace cache (via huggingface_hub, no network)
  3. the HF cache dir on disk (models--<repo> snapshots)
  4. common local clone locations
Real snapshots are preferred over un-pulled git-lfs clones (whose *.safetensors
are tiny pointer files).
"""
import glob
import os
import sys

REPO = sys.argv[1] if len(sys.argv) > 1 else "thinkingmachines/Inkling"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def has_real_weights(d):
    for s in glob.glob(os.path.join(d, "*.safetensors")):
        try:
            if os.path.getsize(s) > 10 * 1024 * 1024:  # >10 MB => not an LFS pointer
                return True
        except OSError:
            pass
    return False


def usable(d):
    return bool(d) and os.path.isfile(os.path.join(d, "config.json"))


def candidates():
    cands = []
    # 1. explicit override
    cands.append(os.environ.get("AGA_SRC", ""))
    # 2. HF cache via the library (no network)
    try:
        from huggingface_hub import snapshot_download
        try:
            cands.append(snapshot_download(REPO, local_files_only=True))
        except Exception:
            pass
    except Exception:
        pass
    # 3. HF cache directory on disk
    for base in (os.environ.get("HF_HOME"),
                 os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
                              "huggingface"),
                 os.path.expanduser("~/.cache/huggingface")):
        if base:
            hub = os.path.join(base, "hub", "models--" + REPO.replace("/", "--"), "snapshots")
            cands += sorted(glob.glob(os.path.join(hub, "*")), reverse=True)
    # 4. common local clones
    cands += [os.path.join(ROOT, "Inkling"),
              os.path.join(ROOT, os.path.basename(REPO)),
              os.path.expanduser("~/" + os.path.basename(REPO)),
              os.path.expanduser("~/Inkling")]
    return cands


def main():
    cands = [c for c in candidates() if usable(c)]
    # Prefer a snapshot that actually has weight shards.
    for c in cands:
        if has_real_weights(c):
            print(os.path.realpath(c))
            return 0
    if cands:  # config.json found but weights look like LFS pointers
        print(os.path.realpath(cands[0]))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
