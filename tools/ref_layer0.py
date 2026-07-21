#!/usr/bin/env python3
"""Independent numpy oracle for Inkling layer-0 forward at position 0.

At pos 0 there is a single token, so attention is trivial (softmax over one
element = 1) and q/k/relative/log-scaling are all irrelevant: the attention
output is just o_proj(v_sconv(Wv @ h)). This lets us compute the EXACT expected
layer-0 activations directly from the safetensors -- no transformers, no GPU.

It computes L0 under BOTH short-conv tap conventions (current token uses the
last tap K-1, or the first tap 0) so we can see which matches the real model.

Usage:
    python3 tools/ref_layer0.py --model <dir> --token 34
"""
import argparse, json, os, glob, struct
import numpy as np


class ST:
    def __init__(self, model_dir):
        self.shards = {}
        idx = glob.glob(os.path.join(model_dir, "*.safetensors.index.json"))
        files = ([os.path.join(model_dir, f) for f in
                  {v for v in json.load(open(idx[0]))["weight_map"].values()}]
                 if idx else glob.glob(os.path.join(model_dir, "*.safetensors")))
        for path in files:
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            data_start = 8 + n
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                o0, o1 = meta["data_offsets"]
                self.shards[name] = (path, meta["dtype"], tuple(meta["shape"]),
                                     o0, o1, data_start)

    def has(self, name):
        return name in self.shards

    def get(self, name):
        path, dt, shape, o0, o1, ds = self.shards[name]
        raw = np.memmap(path, dtype=np.uint8, mode="r", offset=ds + o0, shape=(o1 - o0,))
        if dt in ("BF16", "bfloat16"):
            arr = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt in ("F16", "float16"):
            arr = raw.view(np.float16).astype(np.float32)
        elif dt in ("F32", "float32"):
            arr = raw.view(np.float32)
        else:
            raise RuntimeError(f"{name}: unsupported dtype {dt}")
        return np.array(arr, dtype=np.float32).reshape(shape)


def dump(tag, v):
    v = v.astype(np.float64)
    print(f"[ref] {tag:22s} mean={v.mean():+.5f} std={v.std():.5f} "
          f"v0..4=[{' '.join(f'{x:+.5f}' for x in v[:5])}]")


def rmsnorm(x, w, eps):
    return (x / np.sqrt((x * x).mean() + eps)) * w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--token", type=int, default=34)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model, "config.json")))
    cfg = cfg.get("text_config", cfg)
    n_heads = cfg["num_attention_heads"]
    head_dim = cfg["head_dim"]
    n_kv = cfg.get("swa_num_key_value_heads", cfg["num_key_value_heads"])
    eps = cfg.get("rms_norm_eps", 1e-6)
    group = n_heads // n_kv

    st = ST(args.model)
    L = "model.llm.layers.0."

    embed = st.get("model.llm.embed.weight")
    h = embed[args.token].copy()
    if st.has("model.llm.embed_norm.weight"):
        h = rmsnorm(h, st.get("model.llm.embed_norm.weight"), eps)
    dump("embed_norm", h)

    # inspect sconv weight tap magnitudes (does the current-token tap matter?)
    for nm in ["attn.v_sconv.weight", "attn_sconv.weight", "mlp_sconv.weight"]:
        w = st.get(L + nm).reshape(st.get(L + nm).shape[0], -1)  # [dim, K]
        taps = [f"tap{i}: mean|w|={np.abs(w[:, i]).mean():.4f} mean={w[:, i].mean():+.4f}"
                for i in range(w.shape[1])]
        print(f"[ref] {nm}  {' | '.join(taps)}")

    def sconv(x, wname, tap):
        w = st.get(L + wname).reshape(st.get(L + wname).shape[0], -1)
        return x + w[:, tap] * x  # pos0: only the current-token tap fires; + residual

    def forward(tap):
        # attention branch (pos 0: attn = o_proj(v_sconv(Wv @ hn)))
        hn = rmsnorm(h, st.get(L + "attn_norm.weight"), eps)
        v = st.get(L + "attn.wv_dv.weight") @ hn
        if st.has(L + "attn.v_sconv.weight"):
            v = sconv(v, "attn.v_sconv.weight", tap)
        v = v.reshape(n_kv, head_dim)
        attn = np.concatenate([v[hh // group] for hh in range(n_heads)])
        attn_out = st.get(L + "attn.wo_ud.weight") @ attn
        a = sconv(attn_out, "attn_sconv.weight", tap) if st.has(L + "attn_sconv.weight") else attn_out
        x = h + a
        # dense MLP branch
        mn = rmsnorm(x, st.get(L + "mlp_norm.weight"), eps)
        w13 = st.get(L + "mlp.w13_dn.weight")
        inter = w13.shape[0] // 2
        gu = w13 @ mn
        gate, up = gu[0::2], gu[1::2]  # interleaved: row 2i=gate[i], row 2i+1=up[i]
        hid = (gate / (1.0 + np.exp(-np.clip(gate, -60, 60)))) * up
        mlp = st.get(L + "mlp.w2_md.weight") @ hid
        if tap == -1:
            print(f"[ref]   w13_dn={w13.shape} w2_md={st.get(L+'mlp.w2_md.weight').shape} inter={inter}")
            dump("  mn(mlp_norm)", mn)
            dump("  gate=gu[:inter]", gate)
            dump("  up=gu[inter:]", up)
            dump("  silu(gate)*up", hid)
            dump("  down(pre-scale)", mlp)
        if st.has(L + "mlp.global_scale"):
            mlp = mlp * float(st.get(L + "mlp.global_scale").reshape(-1)[0])
        m = sconv(mlp, "mlp_sconv.weight", tap) if st.has(L + "mlp_sconv.weight") else mlp
        return attn_out, mlp, x + m

    if st.has(L + "mlp.global_scale"):
        print(f"[ref] dense global_scale = {float(st.get(L+'mlp.global_scale').reshape(-1)[0]):.6f}")

    for tap, label in [(-1, "tap=K-1 (current=last)"), (0, "tap=0 (current=first)")]:
        attn_out, mlp, l0 = forward(tap)
        print(f"--- {label} ---")
        dump("L0.attn", attn_out)
        dump("L0.mlp", mlp)
        dump("L0", l0)


if __name__ == "__main__":
    main()
