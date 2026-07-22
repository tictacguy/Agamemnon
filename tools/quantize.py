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


def fit_codebook_i2(z, w=None):
    """1D weighted k-means (Lloyd) for 4 levels on normalized values z, seeded
    from NF2. `w` = optional per-sample importance (imatrix) weights."""
    cb = NF2_CODEBOOK.astype(np.float64).copy()
    for _ in range(20):
        a = np.abs(z[:, None] - cb[None, :]).argmin(1)
        for k in range(4):
            m = a == k
            if m.any():
                cb[k] = np.average(z[m], weights=w[m]) if w is not None else z[m].mean()
        cb.sort()
    return cb.astype(np.float32)


def quant_int2_expert(w, gs, imp=None):
    """One expert [R,C] f32 -> codes [R,C] uint8[0,3], scale [R,ng], adaptive
    per-expert 4-level codebook [4]. Scale = per-group std; codes = nearest level.
    `imp` = optional per-input-column importance (imatrix) that biases the
    codebook fit toward the columns inference actually uses."""
    R, C = w.shape
    ng = (C + gs - 1) // gs
    scale = np.ones((R, ng), np.float32)
    z = np.empty_like(w)
    for g in range(ng):
        lo, hi = g * gs, min((g + 1) * gs, C)
        blk = w[:, lo:hi]
        s = blk.std(1)
        s = np.where(s == 0, 1.0, s).astype(np.float32)
        scale[:, g] = s
        z[:, lo:hi] = blk / s[:, None]
    flat = z.reshape(-1)
    step = max(1, flat.size // 100000)
    samp = flat[::step]                             # subsample for the fit (cheap)
    wsamp = None
    if imp is not None:
        wcol = np.asarray(imp, np.float64) + 1e-9   # per-column importance
        wsamp = np.broadcast_to(wcol, (R, C)).reshape(-1)[::step]
    cb = fit_codebook_i2(samp, wsamp)
    bnd = (cb[:-1] + cb[1:]) / 2.0                  # decision boundaries
    codes = np.digitize(z, bnd).astype(np.uint8)
    return codes, scale, cb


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


def quantize_expert_mixed(entry, hot_ids, gs_hi, gs_lo, imp=None):
    """Split a fused expert tensor [E,R,C] into a hot tier (int4) and a cold tier
    (int2, NF2 adaptive). Returns suffixed (name, dtype, array) outputs."""
    E, R, C = entry["shape"]
    esz = 2 if entry["dtype"] in ("BF16", "F16") else 4
    peb = R * C * esz
    hot = sorted(hot_ids)
    cold = [e for e in range(E) if e not in set(hot)]
    ng4 = (C + gs_hi - 1) // gs_hi
    ng2 = (C + gs_lo - 1) // gs_lo
    out = []
    # hot -> int4
    hp = np.zeros((len(hot), (R * C + 1) // 2), np.uint8)
    hs = np.zeros((len(hot), R, ng4), np.float32); hz = np.zeros((len(hot), R, ng4), np.float32)
    for i, e in enumerate(hot):
        w = to_f32(entry, read_raw(entry, e * peb, peb)).reshape(R, C)
        c, s, z = quant_int4_group(w, gs_hi); hp[i] = pack_int4(c); hs[i] = s; hz[i] = z
    out += [(".hot", "U8", hp), (".hot.scale", "F32", hs), (".hot.zero", "F32", hz)]
    # cold -> int2 (NF2 adaptive)
    cp = np.zeros((len(cold), (R * C + 3) // 4), np.uint8)
    cs = np.zeros((len(cold), R, ng2), np.float32); ccb = np.zeros((len(cold), 4), np.float32)
    for i, e in enumerate(cold):
        w = to_f32(entry, read_raw(entry, e * peb, peb)).reshape(R, C)
        c, s, cb = quant_int2_expert(w, gs_lo, imp); cp[i] = pack_int2(c); cs[i] = s; ccb[i] = cb
    out += [(".cold", "U8", cp), (".cold.scale", "F32", cs), (".cold.codebook", "F32", ccb)]
    return out


def quant_vq2_expert(w, gs, iters=10, sample=20000):
    """Vector-quantized 2-bit: each 4-weight tuple -> index into a per-expert
    256-entry codebook (8 bits / 4 weights = 2 bpw), + per-group std scale.
    Captures 4-dim correlations a scalar codebook can't, breaking the ~34% floor.
    NOTE: brute-force nearest assignment is slow on large tensors (runtime decode
    is fast); this is an experimental quality path, not the auto default."""
    R, C = w.shape
    assert C % 4 == 0, "VQ2 needs the input dim divisible by 4"
    ng = (C + gs - 1) // gs
    scale = np.ones((R, ng), np.float32)
    z = np.empty_like(w)
    for g in range(ng):
        lo, hi = g * gs, min((g + 1) * gs, C)
        blk = w[:, lo:hi]; s = blk.std(1); s = np.where(s == 0, 1.0, s).astype(np.float32)
        scale[:, g] = s; z[:, lo:hi] = blk / s[:, None]
    T = z.reshape(R * (C // 4), 4)
    rng = np.random.default_rng(0)
    samp = T[rng.choice(len(T), min(sample, len(T)), replace=False)]
    cb = samp[rng.choice(len(samp), 256, replace=len(samp) < 256)].astype(np.float64)
    for _ in range(iters):
        a = ((samp[:, None, :] - cb[None, :, :]) ** 2).sum(2).argmin(1)
        for kk in range(256):
            m = a == kk
            if m.any():
                cb[kk] = samp[m].mean(0)
    idx = np.empty(len(T), np.uint8)
    for i in range(0, len(T), 100000):
        chunk = T[i:i + 100000]
        idx[i:i + 100000] = ((chunk[:, None, :] - cb[None, :, :]) ** 2).sum(2).argmin(1).astype(np.uint8)
    return idx.reshape(R, C // 4), scale, cb.astype(np.float32).reshape(-1)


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


def quantize_expert_tensor(entry, dtype, gs, imp=None):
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
        scale = np.zeros((E, R, ng), np.float32)
        codebook = np.zeros((E, 4), np.float32)   # per-expert adaptive 4 levels
        for e in range(E):
            w = to_f32(entry, read_raw(entry, e * per_expert_bytes, per_expert_bytes)).reshape(R, C)
            c, s, cb = quant_int2_expert(w, gs, imp)
            packed[e] = pack_int2(c); scale[e] = s; codebook[e] = cb
        return [("", "U8", packed), (".scale", "F32", scale), (".codebook", "F32", codebook)]
    elif dtype == "vq2":
        ng = (C + gs - 1) // gs
        packed = np.zeros((E, R * (C // 4)), np.uint8)
        scale = np.zeros((E, R, ng), np.float32)
        codebook = np.zeros((E, 256 * 4), np.float32)  # per-expert 256x4 codebook
        for e in range(E):
            w = to_f32(entry, read_raw(entry, e * per_expert_bytes, per_expert_bytes)).reshape(R, C)
            c, s, cb = quant_vq2_expert(w, gs)
            packed[e] = c.reshape(-1); scale[e] = s; codebook[e] = cb
        return [("", "U8", packed), (".scale", "F32", scale), (".codebook", "F32", codebook)]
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
    ap.add_argument("--dtype", default="auto", choices=["auto", "int2", "vq2", "int4", "int8"])
    ap.add_argument("--group-size", type=int, default=128)
    # Mixed precision by expert popularity: hot experts -> int4, cold tail -> int2.
    ap.add_argument("--mixed", action="store_true", help="split experts hot(int4)/cold(int2) by usage")
    ap.add_argument("--freq", help="expert-usage JSON from `aga-run --freq-out` (calibration)")
    ap.add_argument("--hi-frac", type=float, default=0.15, help="fraction of experts kept at int4")
    ap.add_argument("--imatrix", help="importance matrix JSON from `aga-run --imatrix-out` (activation-aware)")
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
    gs_hi, gs_lo = 128, args.group_size  # int4 tier / int2 tier group sizes

    # Mixed precision: pick the hot experts per layer from calibration frequencies.
    n_exp = tcfg["n_routed_experts"]
    K = max(1, round(args.hi_frac * n_exp))
    hot_by_layer = {}
    if args.mixed:
        freq = json.load(open(args.freq)) if args.freq else {}
        if not freq:
            print("[mixed] no --freq given: defaulting to the first "
                  f"{K}/{n_exp} experts per layer as 'hot' (calibrate for real gains)")
        n_moe = tcfg["num_hidden_layers"]
        for L in range(n_moe):
            counts = freq.get(str(L), {})
            if counts:
                hot = sorted(counts, key=lambda e: -counts[e])[:K]
                hot_by_layer[L] = sorted(int(e) for e in hot)
            else:
                hot_by_layer[L] = list(range(K))  # no data -> arbitrary but valid
        print(f"[mixed] hot={K}/{n_exp} experts/layer at int4, rest int2")

    # Optional importance matrix (per-MoE-layer, per-hidden-column activation energy).
    imat = {}
    if args.imatrix:
        raw = json.load(open(args.imatrix))
        imat = {int(L): np.asarray(v, np.float64) for L, v in raw.get("layers", {}).items()}
        print(f"[imatrix] loaded importance for {len(imat)} layers -> activation-aware int2 fit")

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

    routed = ("mlp.experts.w13_weight", "mlp.experts.w2_weight")

    def emit(names, out_path):
        out = []
        for name in names:
            e = idx[name]
            L = int(name.split(".layers.")[1].split(".")[0]) if ".layers." in name else -1
            # imatrix applies to gate/up (w13, cols == hidden); its length must match cols.
            imp = imat.get(L) if name.endswith("w13_weight") else None
            if imp is not None and len(imp) != e["shape"][-1]:
                imp = None
            if args.mixed and name.endswith(routed):
                # routed experts -> hot(int4)/cold(int2) split
                for suf, dt, arr in quantize_expert_mixed(e, hot_by_layer.get(L, []), gs_hi, gs_lo, imp):
                    out.append((name + suf, dt, arr))
            elif args.mixed and name.endswith(EXPERT_SUFFIXES):
                # shared experts (always active) -> uniform int4
                for suf, dt, arr in quantize_expert_tensor(e, "int4", gs_hi):
                    out.append((name + suf, dt, arr))
            elif name.endswith(EXPERT_SUFFIXES):
                for suf, dt, arr in quantize_expert_tensor(e, dtype, gs, imp):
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
    if args.mixed:
        # routed experts are split (hot_map.json); shared experts are uniform int4.
        json.dump({"expert_qtype": "int4", "group_size": gs_hi},
                  open(os.path.join(args.out, "quant.json"), "w"))
        json.dump({"hi_qtype": "int4", "hi_group_size": gs_hi,
                   "base_qtype": "int2", "base_group_size": gs_lo,
                   "layers": {str(L): hot_by_layer[L] for L in sorted(hot_by_layer)}},
                  open(os.path.join(args.out, "hot_map.json"), "w"))
    else:
        json.dump({"expert_qtype": dtype, "group_size": gs if dtype in ("int4", "int2", "vq2") else 0},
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
