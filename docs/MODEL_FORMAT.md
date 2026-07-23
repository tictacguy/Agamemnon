# Model format — read natively, no conversion

agamemnon does not have its own model format. It reads Inkling's HuggingFace
checkpoint **as downloaded**:

```
inkling/                     (a HF snapshot dir)
├── config.json              # architecture (text_config); read directly into ModelConfig
├── model-*.safetensors      # weight shards, memory-mapped and indexed by tensor name
├── tokenizer_config.json    # tiktoken special tokens
└── chat_template.jinja      # prompt format
```

No `convert_hf.py`, no per-expert files, no re-quantization pass. Point
`aga-serve --model <dir>` at the checkpoint and it streams.

## How it reads

`SafeTensors` (`engine/core/safetensors.cpp`, à la colibri's `st.h`) mmaps every
`*.safetensors` shard and indexes all tensors by name from the 8-byte-length +
JSON header. A tensor becomes a zero-copy `WeightRef` into the mmap; the kernels
dequantize BF16 on the fly, so nothing is materialized in full precision.

### Fused experts are sliced, not split

Inkling stores all 256 experts of a layer in two fused tensors:

```
model.llm.layers.{L}.mlp.experts.w13_weight   # [E, 2*inter, hidden]  (gate+up)
model.llm.layers.{L}.mlp.experts.w2_weight    # [E, hidden, inter]    (down)
```

`ExpertManager::acquire(layer, e)` points three `WeightRef`s at expert `e`'s byte
range inside those tensors and `madvise`s just that slice resident — never a copy.

**Gate/up are interleaved by row**, not block-concatenated: row `2i` is gate
channel `i`, row `2i+1` is up channel `i` (the same layout the dense MLP and the
shared experts use). The slice sets `WeightRef.row_stride = 2` with `up` starting
one row in, so the kernels read the even rows for gate and the odd rows for up
without materializing. (Getting this wrong — reading it as `[gate…|up…]` blocks —
silently corrupts every FFN; it was the original word-salad bug.)

### Optional quantized serving (int8 / int4 / int2)

`tools/quantize.py` writes a second native checkpoint whose **expert** tensors are
quantized (attention/norms/embeddings stay bf16), plus a `quant.json`
(`{"expert_qtype": "int4", "group_size": 128}`). The reader picks it up
automatically:
- **int8** — per-row symmetric.
- **int4** — packed 2 codes/byte, uniform, per-group scale + zero-point.
- **int2** — packed 4 codes/byte, non-uniform codebook + per-group *std* scale,
  no zero-point. A **per-expert adaptive** 4-level codebook (`.codebook` tensor,
  k-means seeded from the Lloyd-Max Gaussian levels) is stored when present and
  the kernel uses it; otherwise it falls back to the fixed `kI2[]` table. Adaptive
  costs ~nothing (4 floats/expert) and matters for non-Gaussian tensors —
  measured: Gaussian 34%→34% (no change), skewed 42%→32%, bimodal 38%→9%. Uniform
  min-max 2-bit is ~49%, so even the fixed codebook is a big win.
  (Note: per-element *outlier escapes* were measured to add ~25% size for only
  ~2% lower error at 2-bit — the grid is the limit, not outliers — so they are
  not used here; they pay off at int8/bf16, not int2.)

- **vq2** — *vector-quantized* 2-bit (`--dtype vq2`, experimental): each 4-weight
  tuple is one byte indexing a per-expert 256-entry codebook of 4-vectors (2 bpw)
  + per-group scale. Quantizing tuples jointly captures correlations a scalar
  2-bit grid cannot, so it breaks the ~34% scalar floor (measured ~47%→17% recon
  on correlated weights). Runtime decode is a fast LUT gather; the brute-force
  quantize is slow on large tensors, so `--dtype auto` never selects it.

`--dtype auto` selects the highest precision whose whole expert set fits ~80% of
RAM (int8 → int4 → int2), so the model stays resident and decode becomes
compute-bound instead of disk-bound.

### FSE (lossless rANS) — `agamemnon build int4-fse`

`agamemnon build int4-fse` (which runs `aga-fse-pack <int4-dir> <out-dir>`, building
the base int4 checkpoint first if needed) rewrites an int4 checkpoint with the **routed**
expert weight tensors rANS-compressed: `X.weight` (U8 `[E, ebytes]`) becomes
`X.weight.fse` (per-expert streams concatenated) + `X.weight.fse_off` (I64
`[E+1]` offsets); scales/zeros/codebooks, shared experts, attention/norms/embed
stay raw. `quant.json` gains `"fse":1`. int4 nibbles are near-white, so the coder
hits ~1.37x (≈2.924 bpw on disk) — **~27% fewer bytes streamed per expert, and
the decode is bit-identical to plain int4** (verified). On load the ExpertManager
`pread`s each routed expert's stream and rANS-decodes it into a bounded LRU slab;
the per-token dot then reads raw int4 from the slab. The codec (`aga/rans.hpp`)
carries integrity seals (both rANS states + stream position must close cleanly),
so a corrupt read fails loudly rather than silently. GPU offload is disabled under
FSE (decoded slab pointers aren't stable for the pointer-keyed VRAM cache).

The int4 expert path serves through an **integer int8×int4 dot** (activation
quantized to int8 once per projection, dotted in the integer domain with the
zero-point folded out) — the fast CPU kernel. `AGA_NO_I8ACT=1` reverts to the
fp32 path; `AGA_NO_SIMD=1` forces the scalar reference (both for A/B validation).

### Mixed precision by expert popularity (`--mixed`)

MoE routing is skewed — a minority of experts handle most tokens. Mixed precision
exploits that to get **~int4 quality at ~int2 average size**: the hot experts stay
int4, the cold tail drops to int2. Flow:

1. **Calibrate**: `aga-run --freq-out expert_freq.json` runs a prompt and writes
   per-(layer,expert) selection counts.
2. **Quantize**: `quantize.py --mixed --freq expert_freq.json --hi-frac 0.15`
   splits each layer's experts into a `.hot` tier (int4, the top 15% by usage) and
   a `.cold` tier (int2, NF2 adaptive), and writes `hot_map.json`
   (`{hi_qtype, hi_group_size, base_qtype, base_group_size, layers:{L:[hot ids]}}`).
   Shared experts (always active) stay int4.
3. **Serve**: the reader loads `hot_map.json`; `ExpertManager` slices each expert
   from its tier (hot→int4, cold→int2) and the kernels dispatch on the per-expert
   dtype automatically. `agamemnon chat fullspeed` prefers a mixed checkpoint.

Storage is the true sum (no double-storing): `int4·hot + int2·cold`. Raise
`--hi-frac` for more quality (bigger), lower it to fit tighter RAM.

### Activation-aware quantization (`--imatrix`)

`aga-run --imatrix-out imatrix.json` accumulates, per MoE layer, the sum of
squared activations over the expert-FFN input (post `mlp_norm`) across the
calibration prompts — the columns inference actually drives hard. `quantize.py
--imatrix imatrix.json` then biases the int2 per-expert codebook fit toward those
columns (weighted Lloyd), spending its 4 levels where error is paid. This is
**quantize-time only**: the stored format (codes + scale + codebook) and the CPU
kernels are unchanged, so it is a free quality gain at serve time. Collect both
in one pass: `aga-run … --freq-out expert_freq.json --imatrix-out imatrix.json`.

## Tensor names (Inkling)

```
model.llm.embed.weight / embed_norm.weight / norm.weight / unembed.weight
model.llm.layers.{L}.attn_norm.weight, mlp_norm.weight
model.llm.layers.{L}.attn.{q_proj,k_proj,v_proj,o_proj}.weight   (Inkling: wq_du/wk_dv/wv_dv/wo_ud)
model.llm.layers.{L}.mlp.gate.weight, gate.bias                  (router + selection bias)
model.llm.layers.{L}.mlp.experts.w13_weight, w2_weight           (fused, sliced per expert)
model.llm.layers.{L}.mlp.shared_experts.shared_w13_weight, shared_w2_weight
model.llm.layers.{L}.mlp.w13_dn.weight, w2_md.weight             (dense layers 0..dense_mlp_idx-1)
```

The loader accepts both the standard attention names (`q_proj`) and Inkling's
(`wq_du`), so the same code reads the tiny test model and the real checkpoint.

## config.json → ModelConfig

`ModelConfig::from_hf_config` reads `text_config` and maps the real field names:
`num_hidden_layers`, `num_attention_heads`, `num_key_value_heads` /
`swa_num_key_value_heads` (per-layer KV heads), `n_routed_experts`,
`num_experts_per_tok`, `n_shared_experts`, `intermediate_size` /
`dense_intermediate_size`, `dense_mlp_idx`, `route_scale`, `gate_activation`,
`use_gate_bias`, `norm_after_topk`, `sliding_window_size`, `local_layer_ids`,
`d_rel` / `rel_extent`, `log_scaling_*`, `logits_mup_width_multiplier`,
`use_embed_norm`, `use_sconv`.

## The tiny test model

`tools/make_tiny_model.py` writes a real (tiny) `config.json` + `model.safetensors`
in exactly this layout — fused experts and all — so the native path is exercised
end to end on a laptop without the 2 TB download.
