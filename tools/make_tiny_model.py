#!/usr/bin/env python3
"""make_tiny_model.py — generate a tiny random MoE model in agamemnon format.

Lets you exercise the entire pipeline (load -> forward -> generate -> serve) on
a laptop without downloading a real multi-hundred-GB model. Output is NOT a
trained model: generations are gibberish, but every code path runs.

    python3 tools/make_tiny_model.py --out models/tiny
    ./build/aga-run --model models/tiny --prompt "hello" --max-tokens 20
"""
import argparse
import json
import os

import numpy as np

from aga_format import (TensorFileWriter, DT_F32, DT_F16, DT_BF16, DT_I8, DT_I4, DT_NF4,
                        quantize_int8_perrow, quantize_int4_group)

_DT = {"f32": DT_F32, "f16": DT_F16, "bf16": DT_BF16, "int8": DT_I8, "int4": DT_I4, "nf4": DT_NF4}


def rnd(shape, scale):
    return (np.random.randn(*shape).astype(np.float32) * scale)


def add_w(writer, name, arr, dt, gs=64):
    """Add a weight matrix in the chosen storage dtype (quantizing if needed)."""
    if dt in (DT_F32, DT_F16, DT_BF16):
        writer.add(name, arr, dt)
    elif dt == DT_I8:
        codes, scales = quantize_int8_perrow(arr)
        writer.add(name, codes, DT_I8, scales=scales)
    else:  # int4 / nf4
        codes, scales, zeros = quantize_int4_group(arr, gs)
        writer.add(name, codes, dt, group_size=gs, scales=scales, zeros=zeros)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output model directory")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--active", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--inter", type=int, default=256)
    ap.add_argument("--vocab", type=int, default=320)  # 256 bytes + specials
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weight-dtype", default="f32", choices=list(_DT.keys()),
                    help="storage dtype for experts/projections (exercises dequant paths)")
    args = ap.parse_args()

    wdt = _DT[args.weight_dtype]
    np.random.seed(args.seed)
    H = args.hidden
    head_dim = H // args.heads
    q_dim = args.heads * head_dim
    kv_dim = args.kv_heads * head_dim
    I = args.inter
    E = args.experts

    os.makedirs(os.path.join(args.out, "weights"), exist_ok=True)

    config = {
        "architecture": "moe_transformer",
        "name": "tiny-moe",
        "hidden_size": H,
        "layers": args.layers,
        "n_heads": args.heads,
        "n_kv_heads": args.kv_heads,
        "head_dim": head_dim,
        "vocab_size": args.vocab,
        "max_seq_len": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "is_moe": True,
        "experts": E,
        "active_experts": args.active,
        "shared_experts": 0,
        "moe_intermediate": I,
        "first_k_dense": 0,
        "norm_topk_prob": True,
        "routed_scaling": 1.0,
        "dtype": "f32",
        "weight_dtype": args.weight_dtype,
        "quant_group_size": 64 if args.weight_dtype in ("int4", "nf4") else 0,
        "tokenizer": "bytes",
        "bos_token_id": 256,
        "eos_token_id": 257,
    }
    with open(os.path.join(args.out, "model.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Top-level tensors: embedding, final norm, lm head.
    s = 1.0 / np.sqrt(H)
    top = TensorFileWriter()
    top.add("embed_tokens", rnd((args.vocab, H), s), DT_F32)
    top.add("final_norm", np.ones((H,), np.float32), DT_F32)
    top.add("lm_head", rnd((args.vocab, H), s), DT_F32)
    top.write(os.path.join(args.out, "weights", "model.bin"))

    for l in range(args.layers):
        ldir = os.path.join(args.out, "weights", f"layer_{l:03d}")
        os.makedirs(ldir, exist_ok=True)

        layer = TensorFileWriter()
        layer.add("input_norm", np.ones((H,), np.float32), DT_F32)
        layer.add("post_attn_norm", np.ones((H,), np.float32), DT_F32)
        add_w(layer, "q_proj", rnd((q_dim, H), s), wdt)
        add_w(layer, "k_proj", rnd((kv_dim, H), s), wdt)
        add_w(layer, "v_proj", rnd((kv_dim, H), s), wdt)
        add_w(layer, "o_proj", rnd((H, q_dim), 1.0 / np.sqrt(q_dim)), wdt)
        layer.add("router", rnd((E, H), s), DT_F32)  # router stays f32 for stable routing
        layer.write(os.path.join(ldir, "layer.bin"))

        for e in range(E):
            exp = TensorFileWriter()
            add_w(exp, "gate", rnd((I, H), s), wdt)
            add_w(exp, "up", rnd((I, H), s), wdt)
            add_w(exp, "down", rnd((H, I), 1.0 / np.sqrt(I)), wdt)
            exp.write(os.path.join(ldir, f"expert_{e:03d}.bin"))

    n_files = 1 + args.layers * (1 + E)
    print(f"wrote tiny model to {args.out}: {args.layers} layers, {E} experts "
          f"({n_files} weight files)")


if __name__ == "__main__":
    main()
