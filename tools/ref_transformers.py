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
import argparse, glob, os
import torch
from transformers import AutoModelForCausalLM, AutoConfig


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
    model = AutoModelForCausalLM.from_pretrained(
        mdir, torch_dtype=torch.bfloat16, device_map="auto",
        offload_folder=args.offload, low_cpu_mem_usage=True, trust_remote_code=True)
    model.eval()

    # Locate the decoder-layer list + embedding modules by class name.
    layers, embed_mod, embed_norm_mod = None, None, None
    for name, mod in model.named_modules():
        cn = mod.__class__.__name__
        if cn.endswith("DecoderLayer") and hasattr(mod, "self_attn"):
            parent = mod
        if name.endswith("layers") and isinstance(mod, torch.nn.ModuleList):
            layers = mod
    if layers is None:
        # fall back: collect DecoderLayer instances in order
        dl = [m for _, m in model.named_modules() if m.__class__.__name__.endswith("DecoderLayer")]
        layers = dl
    print(f"[hf] found {len(layers)} decoder layers", flush=True)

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
        # sub-hooks on layer 0 to split attention vs mlp
        if i == 0:
            layer.self_attn.register_forward_hook(
                lambda _m, _i, o: stat("L0.attn", (o[0] if isinstance(o, tuple) else o)[0, 0]))
            layer.mlp.register_forward_hook(
                lambda _m, _i, o: stat("L0.mlp", (o[0] if isinstance(o, tuple) else o)[0, 0]))
        hooks.append(layer.register_forward_hook(mk(i)))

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
