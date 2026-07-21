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
- **int2** — packed 4 codes/byte, **NF2**: a fixed non-uniform codebook (the
  MSE-optimal Lloyd-Max 4 levels for a Gaussian) with a per-group *std* scale and
  no zero-point. Weights are ~Gaussian, so this beats a uniform 2-bit grid
  (~34% vs ~49% mean recon error) and stores less. The codebook `kI2[]`
  (`ops_cpu.cpp`) and the quantizer's decision boundaries must stay in sync.

`--dtype auto` selects the highest precision whose whole expert set fits ~80% of
RAM (int8 → int4 → int2), so the model stays resident and decode becomes
compute-bound instead of disk-bound.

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
