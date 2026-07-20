#!/usr/bin/env python3
"""Ground-truth per-layer dump from the REAL transformers Inkling model.

Feeds a single token (same id agamemnon dumped) so the comparison is 1:1 at
position 0 — no tokenization ambiguity. Hooks the decoder layers and prints
mean/std/v[0..4] for the SAME tags agamemnon's AGA_DUMP prints, plus the final
logits (top token + argmax) so we can localise where agamemnon diverges.

Usage:
    python3 tools/ref_transformers.py --model <hf_snapshot_dir> --token 34 \
        --offload /tmp/inkling_off
"""
import argparse, glob, inspect, os
import torch
import transformers.models.inkling.modeling_inkling as M


def pick_model_class():
    classes = {n: c for n, c in inspect.getmembers(M, inspect.isclass)
               if n.startswith("Inkling")}
    for pref in ("ForConditionalGeneration", "ForCausalLM"):
        for n, c in classes.items():
            if n.endswith(pref):
                return n, c
    raise RuntimeError(f"no loadable Inkling model class among {list(classes)}")


def stat(tag, t):
    v = t.detach().float().flatten()
    head = " ".join(f"{x:+.5f}" for x in v[:5].tolist())
    print(f"[hf] {tag:12s} mean={v.mean():+.5f} std={v.std():.5f} v0..4=[{head}]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--token", type=int, default=34)
    ap.add_argument("--offload", default="/tmp/inkling_off")
    args = ap.parse_args()

    mdir = args.model
    if os.path.isdir(os.path.join(mdir, "snapshots")):
        snaps = glob.glob(os.path.join(mdir, "snapshots", "*"))
        mdir = sorted(snaps)[-1]
    print(f"[hf] loading {mdir}", flush=True)

    os.makedirs(args.offload, exist_ok=True)
    cls_name, cls = pick_model_class()
    print(f"[hf] using model class {cls_name}", flush=True)
    model = cls.from_pretrained(
        mdir, dtype=torch.bfloat16, device_map="auto",
        offload_folder=args.offload, low_cpu_mem_usage=True)
    model.eval()

    # Locate the TEXT decoder-layer list: the ModuleList whose children are
    # InklingDecoderLayer (has self_attn + mlp). Pick the longest such list.
    candidates = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) > 0:
            child = mod[0]
            if child.__class__.__name__.endswith("DecoderLayer") and hasattr(child, "self_attn"):
                candidates.append((name, mod))
    if not candidates:
        raise RuntimeError("no decoder-layer ModuleList found")
    name, layers = max(candidates, key=lambda kv: len(kv[1]))
    print(f"[hf] text decoder layers at '{name}': {len(layers)} layers", flush=True)

    want = {0, 1, len(layers) - 1}
    hooks = []
    for i, layer in enumerate(layers):
        if i not in want:
            continue
        def mk(idx):
            def hook(_m, _inp, out):
                h = out[0] if isinstance(out, (tuple, list)) else out
                stat(f"L{idx}", h[0, 0])
            return hook
        hooks.append(layer.register_forward_hook(mk(i)))

    # Full leaf-level breakdown of layer 0 (gate/up/down proj, sconv, norms).
    def leaf_hook(tag):
        def hook(_m, inp, out):
            o = out[0] if isinstance(out, (tuple, list)) else out
            if hasattr(o, "flatten"):
                stat(f"L0/{tag}", o.reshape(-1, o.shape[-1])[0])
        return hook
    for sub_name, sub in layers[0].named_modules():
        if sub_name and len(list(sub.children())) == 0:  # leaf
            sub.register_forward_hook(leaf_hook(sub_name))

    ids = torch.tensor([[args.token]], dtype=torch.long)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    logits = out.logits[0, -1].float()
    print(f"[hf] logits    mean={logits.mean():+.5f} std={logits.std():.5f} "
          f"argmax={int(logits.argmax())} maxval={float(logits.max()):+.4f}", flush=True)
    topk = torch.topk(logits, 5)
    print(f"[hf] top5 ids={topk.indices.tolist()} vals={[round(x,3) for x in topk.values.tolist()]}", flush=True)


if __name__ == "__main__":
    main()
