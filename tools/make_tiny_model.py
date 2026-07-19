#!/usr/bin/env python3
"""make_tiny_model.py — a tiny random model in Inkling's NATIVE format.

Writes config.json (Inkling schema) + model.safetensors with the same tensor
names and fused-expert layout as the real checkpoint, so the engine's native
loader (no conversion) is exercised end to end on a laptop. Generations are
gibberish (random weights) but every code path runs: safetensors indexing,
fused-expert slicing/streaming, sigmoid routing, sliding/global attention.

    python3 tools/make_tiny_model.py --out models/tiny
    ./build/aga-run --model models/tiny --prompt "hi" --max-tokens 20
"""
import argparse
import json
import os
import struct

import numpy as np

from aga_format import f32_to_bf16_bytes


def rnd(shape, scale):
    return (np.random.randn(*shape).astype(np.float32) * scale)


def write_safetensors(path, tensors):
    """tensors: dict name -> (np.ndarray float32, "F32"|"BF16")."""
    header, blobs, off = {}, [], 0
    for name, (arr, dt) in tensors.items():
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        b = arr.astype("<f4").tobytes() if dt == "F32" else f32_to_bf16_bytes(arr)
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    hj = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dense-layers", type=int, default=1)  # dense_mlp_idx
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--active", type=int, default=2)
    ap.add_argument("--shared", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--inter", type=int, default=64)
    ap.add_argument("--dense-inter", type=int, default=128)
    ap.add_argument("--vocab", type=int, default=320)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--qk-norm", action="store_true", help="emit attn q_norm/k_norm tensors")
    ap.add_argument("--sconv", type=int, default=0, help="short-conv kernel size (0=off)")
    ap.add_argument("--relative", type=int, default=0, help="d_rel for relative attention (0=off, uses RoPE)")
    ap.add_argument("--rel-extent", type=int, default=16, help="global-layer relative span")
    ap.add_argument("--sliding", type=int, default=8, help="sliding window size")
    args = ap.parse_args()

    np.random.seed(args.seed)
    H, E, I, DI = args.hidden, args.experts, args.inter, args.dense_inter
    head_dim = H // args.heads
    q_dim = args.heads * head_dim
    kv_dim = args.kv_heads * head_dim
    os.makedirs(args.out, exist_ok=True)

    config = {
        "architectures": ["InklingForConditionalGeneration"],
        "model_type": "inkling_mm_model",
        "eos_token_id": 257,
        "text_config": {
            "hidden_size": H, "num_hidden_layers": args.layers,
            "num_attention_heads": args.heads, "num_key_value_heads": args.kv_heads,
            "swa_num_key_value_heads": args.kv_heads, "head_dim": head_dim,
            "vocab_size": args.vocab, "model_max_length": 512, "rms_norm_eps": 1e-6,
            "n_routed_experts": E, "num_experts_per_tok": args.active,
            "n_shared_experts": args.shared, "intermediate_size": I,
            "dense_intermediate_size": DI, "dense_mlp_idx": args.dense_layers,
            "route_scale": 1.0, "gate_activation": "sigmoid", "use_gate_bias": True,
            "norm_after_topk": True, "sliding_window_size": args.sliding,
            "local_layer_ids": [1], "use_embed_norm": True,
            "use_sconv": bool(args.sconv), "sconv_kernel_size": args.sconv,
            "use_global_scale": True, "shared_expert_sink": True,
            "d_rel": args.relative, "rel_extent": args.rel_extent,
        },
    }
    local_ids = {1}
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    s = 1.0 / np.sqrt(H)
    T = {}
    T["model.llm.embed.weight"] = (rnd((args.vocab, H), s), "BF16")
    T["model.llm.embed_norm.weight"] = (np.ones((H,), np.float32), "F32")
    T["model.llm.norm.weight"] = (np.ones((H,), np.float32), "F32")
    T["model.llm.unembed.weight"] = (rnd((args.vocab, H), s), "BF16")

    for l in range(args.layers):
        p = f"model.llm.layers.{l}."
        T[p + "attn_norm.weight"] = (np.ones((H,), np.float32), "F32")
        T[p + "mlp_norm.weight"] = (np.ones((H,), np.float32), "F32")
        T[p + "attn.q_proj.weight"] = (rnd((q_dim, H), s), "BF16")
        T[p + "attn.k_proj.weight"] = (rnd((kv_dim, H), s), "BF16")
        T[p + "attn.v_proj.weight"] = (rnd((kv_dim, H), s), "BF16")
        T[p + "attn.o_proj.weight"] = (rnd((H, q_dim), 1.0 / np.sqrt(q_dim)), "BF16")
        if args.qk_norm:
            T[p + "attn.q_norm.weight"] = (np.ones((head_dim,), np.float32), "F32")
            T[p + "attn.k_norm.weight"] = (np.ones((head_dim,), np.float32), "F32")
        if args.sconv > 1:
            def idconv(dim):  # identity causal conv: only the current-position tap
                w = np.zeros((dim, 1, args.sconv), np.float32); w[:, 0, -1] = 1.0; return w
            T[p + "attn_sconv.weight"] = (idconv(H), "BF16")
            T[p + "mlp_sconv.weight"] = (idconv(H), "BF16")
            T[p + "attn.k_sconv.weight"] = (idconv(kv_dim), "BF16")
            T[p + "attn.v_sconv.weight"] = (idconv(kv_dim), "BF16")
        if args.relative > 0:  # relative attention: wr_du + rel_logits_proj
            span = args.sliding if l in local_ids else args.rel_extent
            T[p + "attn.wr_du.weight"] = (rnd((args.heads * args.relative, H), s), "BF16")
            T[p + "attn.rel_logits_proj.proj"] = (rnd((args.relative, span), 0.1), "BF16")

        if l < args.dense_layers:  # dense MLP
            T[p + "mlp.w13_dn.weight"] = (rnd((2 * DI, H), s), "BF16")
            T[p + "mlp.w2_md.weight"] = (rnd((H, DI), 1.0 / np.sqrt(DI)), "BF16")
        else:                       # MoE
            # gate emits routed + shared logits; bias only on routed
            T[p + "mlp.gate.weight"] = (rnd((E + args.shared, H), s), "BF16")
            T[p + "mlp.gate.bias"] = (np.zeros((E,), np.float32), "F32")
            T[p + "mlp.gate.global_scale"] = (np.ones((1,), np.float32), "F32")
            # fused experts: w13 [E, 2*inter, hidden], w2 [E, hidden, inter]
            T[p + "mlp.experts.w13_weight"] = (rnd((E, 2 * I, H), s), "BF16")
            T[p + "mlp.experts.w2_weight"] = (rnd((E, H, I), 1.0 / np.sqrt(I)), "BF16")
            if args.shared > 0:  # shared experts fused per expert
                T[p + "mlp.shared_experts.shared_w13_weight"] = (rnd((args.shared, 2 * I, H), s), "BF16")
                T[p + "mlp.shared_experts.shared_w2_weight"] = (rnd((args.shared, H, I), 1.0 / np.sqrt(I)), "BF16")

    write_safetensors(os.path.join(args.out, "model.safetensors"), T)
    print(f"wrote native tiny model to {args.out}: {args.layers} layers "
          f"({args.dense_layers} dense), {E} experts top-{args.active}, {len(T)} tensors")


if __name__ == "__main__":
    main()
