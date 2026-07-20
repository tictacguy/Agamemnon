#!/usr/bin/env python3
"""Independent numpy oracle for Inkling layer-0 forward at position 0.

At pos 0 there is a single token, so attention is trivial (softmax over one
element = 1) and q/k/relative/log-scaling are all irrelevant: the attention
output is just o_proj(v_sconv(Wv @ h)). This lets us compute the EXACT expected
layer-0 activations directly from the safetensors — no transformers, no GPU, a
few hundred MB of weights — and compare tag-for-tag against agamemnon's
AGA_DUMP output (embed / embed_norm / L0.attn / L0.mlp / L0).

Usage:
    python3 tools/ref_layer0.py --model /path/to/Inkling --token 976
"""
import argparse, json, os, glob, struct
import numpy as np


# ---- minimal safetensors reader (mmap, bf16/f16/f32) -----------------------
class ST:
    def __init__(self, model_dir):
        self.shards = {}  # name -> (path, dtype, shape, off0, off1, data_start)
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
        raw = np.memmap(path, dtype=np.uint8, mode="r",
                        offset=ds + o0, shape=(o1 - o0,))
        if dt in ("BF16", "bfloat16"):
            u16 = raw.view(np.uint16).astype(np.uint32) << 16
            arr = u16.view(np.float32)
        elif dt in ("F16", "float16"):
            arr = raw.view(np.float16).astype(np.float32)
        elif dt in ("F32", "float32"):
            arr = raw.view(np.float32)
        else:
            raise RuntimeError(f"{name}: unsupported dtype {dt}")
        return np.array(arr, dtype=np.float32).reshape(shape)


def dump(tag, v):
    v = v.astype(np.float64)
    print(f"[ref] {tag}: mean={v.mean():+.5f} std={v.std():.5f} "
          f"v0..4=[{' '.join(f'{x:+.5f}' for x in v[:5])}]")


def rmsnorm(x, w, eps):
    return (x / np.sqrt((x * x).mean() + eps)) * w


def sconv_pos0(x, w):
    # conv1d weight [dim,1,K] or [dim,K]; at pos0 only the current tap (K-1) fires
    w = w.reshape(w.shape[0], -1)
    return x + w[:, -1] * x  # + residual (InklingShortConvolution)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--token", type=int, default=976)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model, "config.json")))
    cfg = cfg.get("text_config", cfg)
    H = cfg["hidden_size"]
    n_heads = cfg["num_attention_heads"]
    head_dim = cfg["head_dim"]
    n_kv = cfg.get("swa_num_key_value_heads", cfg["num_key_value_heads"])  # layer 0 = sliding
    eps = cfg.get("rms_norm_eps", 1e-6)
    group = n_heads // n_kv

    st = ST(args.model)
    L = "model.llm.layers.0."

    # embedding + embed_norm
    embed = st.get("model.llm.embed.weight")
    h = embed[args.token].copy()
    dump("embed", h)
    if st.has("model.llm.embed_norm.weight"):
        h = rmsnorm(h, st.get("model.llm.embed_norm.weight"), eps)
    dump("embed_norm", h)

    # ---- attention branch (pos 0: attn output = o_proj(v_sconv(Wv @ hn))) ----
    hn = rmsnorm(h, st.get(L + "attn_norm.weight"), eps)
    v = st.get(L + "attn.wv_dv.weight") @ hn           # [n_kv*head_dim]
    if st.has(L + "attn.v_sconv.weight"):
        v = sconv_pos0(v, st.get(L + "attn.v_sconv.weight"))
    v = v.reshape(n_kv, head_dim)
    attn = np.empty(n_heads * head_dim, dtype=np.float32)
    for hh in range(n_heads):
        attn[hh * head_dim:(hh + 1) * head_dim] = v[hh // group]  # softmax over 1 == identity
    attn_out = st.get(L + "attn.wo_ud.weight") @ attn  # [H]
    dump("L0.attn", attn_out)                          # matches agamemnon pre-attn_sconv dump
    a = attn_out
    if st.has(L + "attn_sconv.weight"):
        a = sconv_pos0(a, st.get(L + "attn_sconv.weight"))
    x = h + a

    # ---- dense MLP branch ----
    mn = rmsnorm(x, st.get(L + "mlp_norm.weight"), eps)
    w13 = st.get(L + "mlp.w13_dn.weight")              # [2*inter, H]
    inter = w13.shape[0] // 2
    gu = w13 @ mn
    gate, up = gu[:inter], gu[inter:]
    hid = (gate / (1.0 + np.exp(-gate))) * up          # silu(gate)*up
    mlp = st.get(L + "mlp.w2_md.weight") @ hid         # [H]
    if st.has(L + "mlp.global_scale"):
        gs = float(st.get(L + "mlp.global_scale").reshape(-1)[0])
        print(f"[ref] dense global_scale = {gs:.5f}")
        mlp = mlp * gs
    dump("L0.mlp", mlp)                                # matches agamemnon pre-mlp_sconv dump
    m = mlp
    if st.has(L + "mlp_sconv.weight"):
        m = sconv_pos0(m, st.get(L + "mlp_sconv.weight"))
    x = x + m
    dump("L0", x)


if __name__ == "__main__":
    main()
