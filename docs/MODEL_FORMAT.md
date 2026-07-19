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
range inside those tensors (gate = rows `[0,inter)`, up = `[inter,2*inter)`, down
from `w2`) and `madvise`s just that slice resident. There is never a copy or a
49k-file explosion — the whole ~2 TB model is two-plus files on disk.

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
