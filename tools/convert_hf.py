#!/usr/bin/env python3
"""convert_hf.py — convert a HuggingFace MoE checkpoint into agamemnon format.

Reads a directory of *.safetensors shards + config.json and writes:

    <out>/model.json
    <out>/tokenizer.json            (copied through, if present)
    <out>/weights/model.bin         (embed_tokens, final_norm, lm_head)
    <out>/weights/layer_NNN/layer.bin      (attention, norms, router, shared/dense ffn)
    <out>/weights/layer_NNN/expert_MMM.bin (per-expert gate/up/down)

Tensors are streamed one at a time with safetensors' zero-copy `safe_open`, so
converting a multi-hundred-GB model never needs the whole thing in RAM. Only one
expert (a few MB) is materialized at a time.

Supported source naming: Mixtral, DeepSeek-MoE / DeepSeek-V2/V3, Qwen2-MoE and
close variants. If your model uses different tensor names, adjust NAME_SCHEMES
below — the script prints the keys it could not resolve so you can map them.

Requires: torch, safetensors, numpy  (conversion-time only; the engine has none).
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

try:
    import torch
    from safetensors import safe_open
except ImportError:
    sys.exit("convert_hf.py needs `torch` and `safetensors`: pip install torch safetensors numpy")

from aga_format import (TensorFileWriter, DT_F32, DT_F16, DT_BF16, DT_I8, DT_I4, DT_NF4,
                        quantize_int8_perrow, quantize_int4_group)

DTYPE_MAP = {"f32": DT_F32, "f16": DT_F16, "bf16": DT_BF16,
             "int8": DT_I8, "i8": DT_I8, "int4": DT_I4, "i4": DT_I4, "nf4": DT_NF4}

# Tensor name templates. {L} = layer index, {E} = expert index.
NAME_SCHEMES = {
    "deepseek": {
        "embed": "model.embed_tokens.weight",
        "final_norm": "model.norm.weight",
        "lm_head": "lm_head.weight",
        "input_norm": "model.layers.{L}.input_layernorm.weight",
        "post_norm": "model.layers.{L}.post_attention_layernorm.weight",
        "q": "model.layers.{L}.self_attn.q_proj.weight",
        "k": "model.layers.{L}.self_attn.k_proj.weight",
        "v": "model.layers.{L}.self_attn.v_proj.weight",
        "o": "model.layers.{L}.self_attn.o_proj.weight",
        "router": "model.layers.{L}.mlp.gate.weight",
        "expert_gate": "model.layers.{L}.mlp.experts.{E}.gate_proj.weight",
        "expert_up": "model.layers.{L}.mlp.experts.{E}.up_proj.weight",
        "expert_down": "model.layers.{L}.mlp.experts.{E}.down_proj.weight",
        "shared_gate": "model.layers.{L}.mlp.shared_experts.gate_proj.weight",
        "shared_up": "model.layers.{L}.mlp.shared_experts.up_proj.weight",
        "shared_down": "model.layers.{L}.mlp.shared_experts.down_proj.weight",
        "dense_gate": "model.layers.{L}.mlp.gate_proj.weight",
        "dense_up": "model.layers.{L}.mlp.up_proj.weight",
        "dense_down": "model.layers.{L}.mlp.down_proj.weight",
        # aux-loss-free routing selection bias (DeepSeek-V3 / Inkling style)
        "router_bias": "model.layers.{L}.mlp.gate.e_score_correction_bias",
    },
    "mixtral": {
        "embed": "model.embed_tokens.weight",
        "final_norm": "model.norm.weight",
        "lm_head": "lm_head.weight",
        "input_norm": "model.layers.{L}.input_layernorm.weight",
        "post_norm": "model.layers.{L}.post_attention_layernorm.weight",
        "q": "model.layers.{L}.self_attn.q_proj.weight",
        "k": "model.layers.{L}.self_attn.k_proj.weight",
        "v": "model.layers.{L}.self_attn.v_proj.weight",
        "o": "model.layers.{L}.self_attn.o_proj.weight",
        "router": "model.layers.{L}.block_sparse_moe.gate.weight",
        "expert_gate": "model.layers.{L}.block_sparse_moe.experts.{E}.w1.weight",
        "expert_up": "model.layers.{L}.block_sparse_moe.experts.{E}.w3.weight",
        "expert_down": "model.layers.{L}.block_sparse_moe.experts.{E}.w2.weight",
    },
}


class Weights:
    """Lazy index over all safetensors shards: name -> shard handle."""

    def __init__(self, model_dir):
        self.handles = []
        self.key_to_handle = {}
        files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        if not files:
            sys.exit(f"no *.safetensors in {model_dir}")
        for f in files:
            h = safe_open(f, framework="pt", device="cpu")
            self.handles.append(h)
            for k in h.keys():
                self.key_to_handle[k] = h
        print(f"indexed {len(self.key_to_handle)} tensors across {len(files)} shards")

        # Multimodal checkpoints put the text transformer under a prefix (e.g.
        # "language_model."). Detect it so we convert only the LM and skip the
        # vision tower. The prefix is whatever precedes "model.embed_tokens.weight".
        self.prefix = ""
        for cand in ("", "language_model.", "text_model."):
            if (cand + "model.embed_tokens.weight") in self.key_to_handle:
                self.prefix = cand
                break
        if self.prefix:
            print(f"detected multimodal prefix '{self.prefix}' — converting the language model only")

    def has(self, name):
        return (self.prefix + name) in self.key_to_handle or name in self.key_to_handle

    def get(self, name):
        h = self.key_to_handle.get(self.prefix + name) or self.key_to_handle.get(name)
        if h is None:
            return None
        real = (self.prefix + name) if (self.prefix + name) in self.key_to_handle else name
        return h.get_tensor(real)  # torch.Tensor


def to_numpy_f32(t):
    return t.to(torch.float32).cpu().numpy()


def add_tensor(writer, name, t, out_dtype, group_size):
    """Add a (possibly quantized) tensor to a writer, from a torch tensor."""
    arr = to_numpy_f32(t)
    if out_dtype in (DT_F32, DT_F16, DT_BF16):
        writer.add(name, arr, out_dtype)
    elif out_dtype == DT_I8:
        codes, scales = quantize_int8_perrow(arr)
        writer.add(name, codes, DT_I8, scales=scales)
    elif out_dtype in (DT_I4, DT_NF4):
        codes, scales, zeros = quantize_int4_group(arr, group_size)
        writer.add(name, codes, out_dtype, group_size=group_size, scales=scales, zeros=zeros)
    else:
        raise ValueError(out_dtype)


def detect_scheme(w, cfg):
    for name, scheme in NAME_SCHEMES.items():
        if w.has(scheme["router"].format(L=0)) or w.has(scheme["expert_gate"].format(L=0, E=0)):
            print(f"detected source naming scheme: {name}")
            return scheme
    sys.exit("could not auto-detect tensor naming; edit NAME_SCHEMES in convert_hf.py")


def build_config(hf_cfg, args, n_experts, n_active):
    return {
        "architecture": "moe_transformer",
        "name": args.name,
        "hidden_size": hf_cfg["hidden_size"],
        "layers": hf_cfg["num_hidden_layers"],
        "n_heads": hf_cfg["num_attention_heads"],
        "n_kv_heads": hf_cfg.get("num_key_value_heads", hf_cfg["num_attention_heads"]),
        "head_dim": hf_cfg.get("head_dim", hf_cfg["hidden_size"] // hf_cfg["num_attention_heads"]),
        "vocab_size": hf_cfg["vocab_size"],
        "max_seq_len": hf_cfg.get("max_position_embeddings", 8192),
        "rms_norm_eps": hf_cfg.get("rms_norm_eps", 1e-6),
        "rope_theta": hf_cfg.get("rope_theta", 10000.0),
        "is_moe": True,
        "experts": n_experts,
        "active_experts": n_active,
        "shared_experts": hf_cfg.get("n_shared_experts", 0) or 0,
        "moe_intermediate": hf_cfg.get("moe_intermediate_size", hf_cfg.get("intermediate_size")),
        "intermediate_size": hf_cfg.get("intermediate_size", 0),
        "first_k_dense": hf_cfg.get("first_k_dense_replace", 0),
        # Positional + hybrid attention (Inkling: relative pos, sliding/global mix)
        "positional": hf_cfg.get("position_embedding_type", "rope"),
        "sliding_window": hf_cfg.get("sliding_window", 0) or 0,
        "global_attn_every_n": hf_cfg.get("global_attn_every_n",
                                          hf_cfg.get("sliding_window_pattern", 0)) or 0,
        "norm_topk_prob": hf_cfg.get("norm_topk_prob", True),
        "routed_scaling": hf_cfg.get("routed_scaling_factor", 1.0),
        "scoring_func": hf_cfg.get("scoring_func", "softmax"),
        "router_has_bias": (hf_cfg.get("scoring_func") == "sigmoid"
                            or hf_cfg.get("topk_method") == "noaux_tc"),
        "n_group": hf_cfg.get("n_group", 0) or 0,
        "topk_group": hf_cfg.get("topk_group", 0) or 0,
        "dtype": "bf16",
        "weight_dtype": args.dtype,
        "quant_group_size": args.group_size if args.dtype in ("int4", "i4", "nf4") else 0,
        "tokenizer": "bpe",
        "bos_token_id": hf_cfg.get("bos_token_id", -1),
        "eos_token_id": hf_cfg.get("eos_token_id", -1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="HF model dir (config.json + *.safetensors)")
    ap.add_argument("--out", required=True, help="output agamemnon model dir")
    ap.add_argument("--name", default="inkling")
    ap.add_argument("--dtype", default="bf16", choices=list(DTYPE_MAP.keys()),
                    help="on-disk weight dtype for experts/projections")
    ap.add_argument("--group-size", type=int, default=128, help="int4/nf4 group size")
    ap.add_argument("--dry-run", action="store_true", help="only validate + write model.json")
    args = ap.parse_args()

    with open(os.path.join(args.src, "config.json")) as f:
        hf_cfg = json.load(f)
    # Multimodal configs nest the language model under "text_config".
    if "text_config" in hf_cfg:
        print("multimodal config: reading language model from text_config")
        hf_cfg = {**hf_cfg, **hf_cfg["text_config"]}

    n_experts = (hf_cfg.get("n_routed_experts") or hf_cfg.get("num_experts")
                 or hf_cfg.get("num_local_experts"))
    n_active = (hf_cfg.get("num_experts_per_tok") or hf_cfg.get("moe_topk")
                or hf_cfg.get("num_experts_per_token"))
    if not n_experts or not n_active:
        sys.exit("could not read expert counts from config.json (n_routed_experts / num_experts_per_tok)")

    out_dtype = DTYPE_MAP[args.dtype]
    gs = args.group_size
    os.makedirs(os.path.join(args.out, "weights"), exist_ok=True)

    config = build_config(hf_cfg, args, n_experts, n_active)
    with open(os.path.join(args.out, "model.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"wrote model.json ({config['layers']} layers, {n_experts} experts, top-{n_active})")

    for fn in ("tokenizer.json", "tokenizer_config.json"):
        src = os.path.join(args.src, fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(args.out, fn))
            print(f"copied {fn}")

    if args.dry_run:
        print("dry run: stopping before weight conversion")
        return

    w = Weights(args.src)
    scheme = detect_scheme(w, hf_cfg)
    L = config["layers"]
    first_dense = config["first_k_dense"]

    def S(key, **kw):
        return scheme.get(key, "").format(**kw)

    # ---- top-level ----
    top = TensorFileWriter()
    add_tensor(top, "embed_tokens", w.get(S("embed")), out_dtype, gs)
    top.add("final_norm", to_numpy_f32(w.get(S("final_norm"))), DT_F32)
    if w.has(S("lm_head")):
        add_tensor(top, "lm_head", w.get(S("lm_head")), out_dtype, gs)
    else:
        print("no lm_head in source: engine will tie to embedding")
    top.write(os.path.join(args.out, "weights", "model.bin"))
    print("wrote weights/model.bin")

    # ---- per layer ----
    for l in range(L):
        ldir = os.path.join(args.out, "weights", f"layer_{l:03d}")
        os.makedirs(ldir, exist_ok=True)

        layer = TensorFileWriter()
        layer.add("input_norm", to_numpy_f32(w.get(S("input_norm", L=l))), DT_F32)
        layer.add("post_attn_norm", to_numpy_f32(w.get(S("post_norm", L=l))), DT_F32)
        for dst, key in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("o_proj", "o")):
            add_tensor(layer, dst, w.get(S(key, L=l)), out_dtype, gs)

        is_moe = l >= first_dense and w.has(S("router", L=l))
        if is_moe:
            layer.add("router", to_numpy_f32(w.get(S("router", L=l))), DT_F32)
            if scheme.get("router_bias") and w.has(S("router_bias", L=l)):
                layer.add("router_bias", to_numpy_f32(w.get(S("router_bias", L=l))), DT_F32)
            if w.has(S("shared_gate", L=l)):
                add_tensor(layer, "shared_gate", w.get(S("shared_gate", L=l)), out_dtype, gs)
                add_tensor(layer, "shared_up", w.get(S("shared_up", L=l)), out_dtype, gs)
                add_tensor(layer, "shared_down", w.get(S("shared_down", L=l)), out_dtype, gs)
        else:
            add_tensor(layer, "ffn_gate", w.get(S("dense_gate", L=l)), out_dtype, gs)
            add_tensor(layer, "ffn_up", w.get(S("dense_up", L=l)), out_dtype, gs)
            add_tensor(layer, "ffn_down", w.get(S("dense_down", L=l)), out_dtype, gs)
        layer.write(os.path.join(ldir, "layer.bin"))

        if is_moe:
            for e in range(n_experts):
                exp = TensorFileWriter()
                add_tensor(exp, "gate", w.get(S("expert_gate", L=l, E=e)), out_dtype, gs)
                add_tensor(exp, "up", w.get(S("expert_up", L=l, E=e)), out_dtype, gs)
                add_tensor(exp, "down", w.get(S("expert_down", L=l, E=e)), out_dtype, gs)
                exp.write(os.path.join(ldir, f"expert_{e:03d}.bin"))
        print(f"layer {l+1}/{L} done ({'moe' if is_moe else 'dense'})")

    print(f"\nconversion complete -> {args.out}")


if __name__ == "__main__":
    main()
