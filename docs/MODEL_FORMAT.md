# Model format

An agamemnon model is a directory:

```
models/inkling/
├── model.json                    # architecture description (the abstraction layer)
├── tokenizer.json                # HuggingFace tokenizer (byte-level BPE), optional
└── weights/
    ├── model.bin                 # embed_tokens, final_norm, lm_head
    ├── layer_000/
    │   ├── layer.bin             # input_norm, post_attn_norm, q/k/v/o_proj, router,
    │   │                         #   [router_bias], [shared_gate/up/down | ffn_gate/up/down]
    │   ├── expert_000.bin        # gate, up, down   (one file per expert)
    │   ├── expert_001.bin
    │   └── ...
    ├── layer_001/
    └── ...
```

Per-expert files are the point: each expert is independently mmap-able, so the
`ExpertManager` can fault, evict, pin and prefetch experts at single-expert
granularity. Attention/router/norm weights are small and comparatively hot, so
they are grouped per layer in `layer.bin` and kept resident.

## `model.json`

Architecture-independent. The engine never branches on the model name.

```json
{
  "architecture": "moe_transformer",
  "name": "inkling",
  "hidden_size": 7168,
  "layers": 96,
  "n_heads": 56,
  "n_kv_heads": 8,
  "head_dim": 128,
  "vocab_size": 152064,
  "max_seq_len": 8192,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "is_moe": true,
  "experts": 512,
  "active_experts": 8,
  "shared_experts": 1,
  "moe_intermediate": 2048,
  "intermediate_size": 18432,
  "first_k_dense": 1,
  "norm_topk_prob": true,
  "routed_scaling": 1.0,
  "scoring_func": "sigmoid",
  "router_has_bias": true,
  "n_group": 8,
  "topk_group": 4,
  "dtype": "bf16",
  "weight_dtype": "int4",
  "quant_group_size": 128,
  "tokenizer": "bpe",
  "bos_token_id": 1,
  "eos_token_id": 2
}
```

Values above are illustrative. Most HuggingFace config keys are accepted as
aliases (`num_hidden_layers`, `num_key_value_heads`, `n_routed_experts`,
`num_experts_per_tok`, …) so `convert_hf.py` can fill them straight from the
source `config.json`.

## Binary container

Each `.bin` is a flat sequence of tensor records (see
`engine/include/aga/weights_format.hpp`, mirrored by `tools/aga_format.py`):

```
[ 128-byte header ][ data ][ scales (f32, optional) ][ zeros (f32, optional) ]
[ 128-byte header ][ data ]...
```

Header (little-endian, packed):

| field       | type       | meaning                                   |
|-------------|------------|-------------------------------------------|
| magic       | char[4]    | `"AGTN"`                                  |
| name        | char[32]   | tensor name, null-padded                  |
| dtype       | u32        | `aga::DType` (0=f32 … 6=nf4)              |
| group_size  | u32        | int4/nf4 group size (0 ⇒ per-row)         |
| flags       | u32        | bit0 has_scales, bit1 has_zeros           |
| ndim        | u32        | number of valid dims                      |
| dims[6]     | u64×6      | logical shape                             |
| data_bytes  | u64        | weight payload length                     |
| scales_bytes| u64        | f32 scales length                         |
| zeros_bytes | u64        | f32 zeros length                          |

Matrices are row-major `[rows, cols]` = `[out_features, in_features]`, i.e. torch
`nn.Linear.weight`, computing `y[rows] = W @ x[cols]`.

## Quantization schemes

| dtype | storage | scale scheme |
|-------|---------|--------------|
| f32/f16/bf16 | raw | none |
| f8_e4m3 | 1 byte/elem | none |
| int8  | 1 byte/elem (int8) | symmetric, **per-row** scale |
| int4  | 2 codes/byte | asymmetric, **per-group** scale + zero along input dim |
| nf4   | 2 codes/byte | NF4 lookup, **per-group** scale |

4-bit packing: element `2k` in the low nibble, `2k+1` in the high nibble. Kernels
dequantize on the fly (`row_dot` / `dequant_row`), so a cold int4 expert is read
straight from its packed bytes — never expanded to bf16 in RAM.

## Adapting the converter

`tools/convert_hf.py` auto-detects Mixtral and DeepSeek-style tensor names. If
Inkling uses different names, add an entry to `NAME_SCHEMES` (templates use `{L}`
for layer and `{E}` for expert). The script prints unresolved keys so you can map
them. Attention/norm/router names, expert `gate_proj/up_proj/down_proj`, and
shared/dense FFN are all configurable there.
