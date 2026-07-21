#!/usr/bin/env python3
"""quantize.py — make an int4/int8 copy of Inkling's experts for faster streaming.

Only the MoE expert tensors are quantized (they are what streams from disk, ~57 GB
of BF16 per token). Attention / norms / embeddings stay BF16. Vision / audio / MTP
towers are dropped (text serving). Output is a native safetensors checkpoint the
engine reads directly, plus quant.json describing the scheme.

Dynamic: --dtype auto picks int4/int8 from the host RAM (int4 for the common
"much smaller than the model" case). One-time, streaming (never loads a whole
19 GB expert tensor at once), numpy-only (no torch).

    python3 tools/quantize.py --src /path/inkling --out models/inkling-int4 --dtype auto
    ./build/aga-serve --model models/inkling-int4 --port 47913
"""
import argparse
import glob
import json
import os
import shutil
import struct
import sys

import numpy as np

EXPERT_SUFFIXES = ("mlp.experts.w13_weight", "mlp.experts.w2_weight",
                   "mlp.shared_experts.shared_w13_weight", "mlp.shared_experts.shared_w2_weight")

ST_DTYPE_NP = {"F32": np.float32, "F16": np.float16}


def index_safetensors(d):
    """name -> dict(path, off, nbytes, dtype, shape) across all shards."""
    idx = {}
    for path in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        data_start = 8 + n
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            idx[k] = dict(path=path, off=data_start + a, nbytes=b - a,
                          dtype=v["dtype"], shape=v["shape"])
    return idx


def read_raw(entry, byte_off=0, nbytes=None):
    with open(entry["path"], "rb") as f:
        f.seek(entry["off"] + byte_off)
        return f.read(nbytes if nbytes is not None else entry["nbytes"])


def bf16_to_f32(raw):
    u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
    return (u << 16).view(np.float32)


def to_f32(entry, raw):
    if entry["dtype"] == "BF16":
        return bf16_to_f32(raw)
    return np.frombuffer(raw, dtype=ST_DTYPE_NP[entry["dtype"]]).astype(np.float32)


def quant_int4_group(row2d, gs):
    """row2d [R, C] f32 -> codes [R,C] uint8[0,15], scale/zero [R, ceil(C/gs)]."""
    R, C = row2d.shape
    ng = (C + gs - 1) // gs
    codes = np.zeros((R, C), np.uint8)
    scale = np.ones((R, ng), np.float32)
    zero = np.zeros((R, ng), np.float32)
    for g in range(ng):
        lo, hi = g * gs, min((g + 1) * gs, C)
        blk = row2d[:, lo:hi]
        wmin = blk.min(1); wmax = blk.max(1)
        s = (wmax - wmin) / 15.0
        s = np.where(s == 0, 1.0, s)
        zp = np.round(-wmin / s)
        codes[:, lo:hi] = np.clip(np.round(blk / s[:, None] + zp[:, None]), 0, 15).astype(np.uint8)
        scale[:, g] = s; zero[:, g] = zp
    return codes, scale, zero


def pack_int4(codes):  # [.., C] even/odd -> [.., C//2] low|high nibble
    flat = codes.reshape(-1)
    if flat.size % 2:
        flat = np.append(flat, np.uint8(0))
    return (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8)


# NF2: MSE-optimal (Lloyd-Max) 4-level codebook for a unit Gaussian + its decision
# boundaries. Must match kI2[] in engine/kernels/cpu/ops_cpu.cpp. Weights are
# ~Gaussian, so a per-group std scale + this codebook beats uniform min-max at
# 2 bits (~34% vs ~49% mean recon error). Only the scale is stored (no zero).
NF2_CODEBOOK = np.array([-1.5104, -0.4528, 0.4528, 1.5104], np.float32)
NF2_BOUNDS = np.array([-0.9816, 0.0, 0.9816], np.float32)


def quant_int2_group(row2d, gs):
    """row2d [R,C] f32 -> codes [R,C] uint8[0,3] (NF2), scale [R, ceil(C/gs)]."""
    R, C = row2d.shape
    ng = (C + gs - 1) // gs
    codes = np.zeros((R, C), np.uint8)
    scale = np.ones((R, ng), np.float32)
    for g in range(ng):
        lo, hi = g * gs, min((g + 1) * gs, C)
        blk = row2d[:, lo:hi]
        s = blk.std(1)                       # per-row scale for this group
        s = np.where(s == 0, 1.0, s).astype(np.float32)
        codes[:, lo:hi] = np.digitize(blk / s[:, None], NF2_BOUNDS).astype(np.uint8)
        scale[:, g] = s
    return codes, scale


def pack_int2(codes):  # [.., C] -> [.., ceil(C/4)] four 2-bit codes per byte
    flat = codes.reshape(-1).astype(np.uint8)
    pad = (-flat.size) % 4
    if pad:
        flat = np.append(flat, np.zeros(pad, np.uint8))
    q = flat.reshape(-1, 4)
    return (q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)).astype(np.uint8)


def quant_int8_row(row2d):
    """row2d [R,C] f32 -> codes int8 [R,C], scale [R] (symmetric per row)."""
    amax = np.max(np.abs(row2d), 1, keepdims=True)
    amax = np.where(amax == 0, 1.0, amax)
    s = amax / 127.0
    codes = np.clip(np.round(row2d / s), -127, 127).astype(np.int8)
    return codes, s.reshape(-1).astype(np.float32)


def st_write(path, tensors):
    """tensors: list of (name, dtype_str, np.ndarray). Writes one safetensors."""
    header, blobs, off = {}, [], 0
    for name, dt, arr in tensors:
        arr = np.ascontiguousarray(arr)
        b = arr.tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    hj = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj))); f.write(hj)
        for b in blobs:
            f.write(b)


def quantize_expert_tensor(entry, dtype, gs):
    """Fused expert tensor [E,R,C] -> list of (suffix, dtype_str, array), streaming per expert."""
    E, R, C = entry["shape"]
    esz = 2 if entry["dtype"] in ("BF16", "F16") else 4
    per_expert_bytes = R * C * esz
    if dtype == "int8":
        codes = np.zeros((E, R, C), np.int8); scale = np.zeros((E, R), np.float32)
        for e in range(E):
            w = to_f32(entry, read_raw(entry, e * per_expert_bytes, per_expert_bytes)).reshape(R, C)
            c, s = quant_int8_row(w); codes[e] = c; scale[e] = s
        return [("", "I8", codes), (".scale", "F32", scale)]
    elif dtype == "int2":
        ng = (C + gs - 1) // gs
        packed = np.zeros((E, (R * C + 3) // 4), np.uint8)
        scale = np.zeros((E, R, ng), np.float32)  # NF2: fixed codebook, scale only
        for e in range(E):
            w = to_f32(entry, read_raw(entry, e * per_expert_bytes, per_expert_bytes)).reshape(R, C)
            c, s = quant_int2_group(w, gs)
            packed[e] = pack_int2(c); scale[e] = s
        return [("", "U8", packed), (".scale", "F32", scale)]
    else:  # int4
        ng = (C + gs - 1) // gs
        packed = np.zeros((E, (R * C + 1) // 2), np.uint8)
        scale = np.zeros((E, R, ng), np.float32); zero = np.zeros((E, R, ng), np.float32)
        for e in range(E):
            w = to_f32(entry, read_raw(entry, e * per_expert_bytes, per_expert_bytes)).reshape(R, C)
            c, s, z = quant_int4_group(w, gs)
            packed[e] = pack_int4(c); scale[e] = s; zero[e] = z
        return [("", "U8", packed), (".scale", "F32", scale), (".zero", "F32", zero)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="auto", choices=["auto", "int2", "int4", "int8"])
    ap.add_argument("--group-size", type=int, default=128)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.src, "config.json")))
    tcfg = cfg.get("text_config", cfg)

    dtype = args.dtype
    if dtype == "auto":
        try:
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError):
            ram = 64 << 30
        # experts (bf16) total ~ n_experts * layers * 3*inter*hidden*2. Pick the
        # HIGHEST-precision width whose expert set still fits ~80% of RAM, so the
        # whole set stays resident (compute-bound) instead of streaming from disk.
        H = tcfg["hidden_size"]
        I = tcfg.get("moe_intermediate_size", tcfg.get("intermediate_size"))
        n_moe = tcfg["num_hidden_layers"] - tcfg.get("dense_mlp_idx", 0)
        total_bf16 = tcfg["n_routed_experts"] * n_moe * 3 * I * H * 2
        budget = ram * 0.80
        sizes = {"int8": total_bf16 / 2, "int4": total_bf16 / 4, "int2": total_bf16 / 8}
        if sizes["int8"] <= budget:     dtype = "int8"   # best quality that fits
        elif sizes["int4"] <= budget:   dtype = "int4"
        else:                           dtype = "int2"   # smallest; fit as much as we can
        print(f"[auto] host RAM ~{ram>>30} GB (budget {budget/2**30:.0f} GB); experts bf16 "
              f"~{total_bf16>>30} GB -> int8 {sizes['int8']/2**30:.0f} / int4 "
              f"{sizes['int4']/2**30:.0f} / int2 {sizes['int2']/2**30:.0f} GB -> chose {dtype}")

    gs = args.group_size
    os.makedirs(args.out, exist_ok=True)
    print(f"indexing {args.src} ...")
    idx = index_safetensors(args.src)

    # keep only the language model; drop vision/audio/mtp towers
    keep = [k for k in idx if k.startswith("model.llm.")]
    layers = {}
    top = []
    for k in keep:
        if ".layers." in k:
            L = int(k.split(".layers.")[1].split(".")[0])
            layers.setdefault(L, []).append(k)
        else:
            top.append(k)
    print(f"kept {len(keep)} LM tensors ({len(layers)} layers); quantizing experts to {dtype}")

    def emit(names, out_path):
        out = []
        for name in names:
            e = idx[name]
            if name.endswith(EXPERT_SUFFIXES):
                for suf, dt, arr in quantize_expert_tensor(e, dtype, gs):
                    out.append((name + suf, dt, arr))
            else:  # copy through (bf16/f32) as-is
                raw = read_raw(e)
                np_dt = np.uint16 if e["dtype"] == "BF16" else ST_DTYPE_NP.get(e["dtype"], np.uint8)
                arr = np.frombuffer(raw, dtype=np_dt).reshape(e["shape"])
                out.append((name, e["dtype"], arr))
        st_write(out_path, out)

    emit(top, os.path.join(args.out, "model-top.safetensors"))
    for L in sorted(layers):
        emit(layers[L], os.path.join(args.out, f"model-layer-{L:03d}.safetensors"))
        print(f"  layer {L+1}/{len(layers)} done", end="\r", flush=True)
    print()

    # config + quant manifest + tokenizer passthrough
    shutil.copy(os.path.join(args.src, "config.json"), os.path.join(args.out, "config.json"))
    json.dump({"expert_qtype": dtype, "group_size": gs if dtype in ("int4", "int2") else 0},
              open(os.path.join(args.out, "quant.json"), "w"))
    for fn in ("tokenizer_config.json", "generation_config.json", "special_tokens_map.json",
               "chat_template.jinja"):
        src = os.path.join(args.src, fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(args.out, fn))
    tk = os.path.join(args.src, "tiktoken")
    if os.path.isdir(tk):
        shutil.copytree(tk, os.path.join(args.out, "tiktoken"), dirs_exist_ok=True)

    print(f"done -> {args.out}  (serve with: ./build/aga-serve --model {args.out})")


if __name__ == "__main__":
    main()
