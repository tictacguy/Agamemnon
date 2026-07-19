# Inkling — decoded architecture & implementation status

Everything below is read from Inkling's `config.json` (`text_config`). This is
the spec the engine targets; the checklist at the bottom is what's done vs. what
still needs its exact reference behavior.

## Language model (`text_config`)

| field | value | meaning |
|-------|-------|---------|
| `hidden_size` | 6144 | residual width |
| `num_hidden_layers` | 66 | transformer layers |
| `num_attention_heads` | 64 | query heads |
| `num_key_value_heads` | 8 | KV heads on **global** layers |
| `swa_num_key_value_heads` | 16 | KV heads on **sliding** layers |
| `head_dim` / `swa_head_dim` | 128 | per-head dim |
| `vocab_size` | 201024 (`unpadded` 200058) | tokenizer size |
| `model_max_length` | 1048576 | ~1M-token context |
| `rms_norm_eps` | 1e-6 | RMSNorm epsilon |
| `use_embed_norm` | true | normalize embeddings before layer 0 |
| **positional** | `d_rel=16`, `rel_extent=1024` | relative attention, **not RoPE** |
| **log-scaling** | `log_scaling_n_floor=128000`, `log_scaling_alpha=0.1` | length-dependent attention-logit scaling |
| `q_bias` / `o_bias` | false | no bias on q/o projections |
| `use_sconv` / `sconv_kernel_size` | true / 4 | short (depthwise causal) convolution |
| `logits_mup_width_multiplier` | 24.0 | µP: divide final logits by 24 |
| `final_logit_softcapping` | null | (none) |
| `local_layer_ids` | 55 ids | layers using sliding-window attention |
| `sliding_window_size` | 512 | window on local layers |
| `dense_mlp_idx` | 2 | dense-FFN layer placement |

**Layer attention schedule** — `local_layer_ids` lists 55 of 66 layers as local
(sliding-512). The remaining **11 are global**: layers 5, 11, 17, 23, 29, 35, 41,
47, 53, 59, 65 — i.e. **every 6th layer is global**, and global layers use 8 KV
heads while local layers use 16.

## MoE

| field | value |
|-------|-------|
| `n_routed_experts` | 256 |
| `num_experts_per_tok` | 6 (top-k) |
| `n_shared_experts` | 2 |
| `shared_expert_sink` | true |
| `intermediate_size` (expert FFN) | 3072 |
| `dense_intermediate_size` | 24576 |
| `route_scale` | 8.0 |
| `gate_activation` | sigmoid |
| `use_gate_bias` | true (aux-loss-free selection bias) |
| `norm_after_topk` | true (renormalize top-k weights) |
| `use_global_scale` | true |

## Skipped for text serving

`vision_config` (hmlp encoder), `audio_config` (dmel), `mtp_config` (8
next-token-prediction layers). The converter detects the multimodal wrapper and
converts only the language model.

---

## Real tensor layout (from `model.safetensors.index.json`)

Inkling ships **no modeling code** (no `modeling_inkling.py`, no `auto_map`; it
targets an in-library `transformers` implementation), so the engine is a
**best-effort reconstruction** from the config above and these tensor names.

```
model.llm.embed.weight                       # token embedding
model.llm.embed_norm.weight                  # RMSNorm on embeddings (use_embed_norm)
model.llm.norm.weight                        # final norm
model.llm.unembed.weight                     # lm head (untied)

model.llm.layers.{L}.attn_norm.weight        # pre-attention norm
model.llm.layers.{L}.attn_sconv.weight       # short conv on the attention input
model.llm.layers.{L}.attn.q_norm.weight      # QK-norm (query)
model.llm.layers.{L}.attn.k_norm.weight      # QK-norm (key)
model.llm.layers.{L}.attn.wq_du.weight       # q proj   (d -> u = n_heads*head_dim)
model.llm.layers.{L}.attn.wk_dv.weight       # k proj   (d -> v = n_kv*head_dim)
model.llm.layers.{L}.attn.wv_dv.weight       # v proj
model.llm.layers.{L}.attn.wo_ud.weight       # out proj (u -> d)
model.llm.layers.{L}.attn.wr_du.weight       # RELATIVE position query proj
model.llm.layers.{L}.attn.rel_logits_proj.proj  # relative-logits projection (d_rel=16)
model.llm.layers.{L}.attn.k_sconv.weight     # short conv on K
model.llm.layers.{L}.attn.v_sconv.weight     # short conv on V

model.llm.layers.{L}.mlp_norm.weight         # pre-MLP norm
model.llm.layers.{L}.mlp_sconv.weight        # short conv on the MLP input

# dense layers (L = 0, 1):
model.llm.layers.{L}.mlp.w13_dn.weight       # fused gate+up
model.llm.layers.{L}.mlp.w2_md.weight        # down
model.llm.layers.{L}.mlp.global_scale

# MoE layers (L = 2..65):
model.llm.layers.{L}.mlp.gate.weight         # router
model.llm.layers.{L}.mlp.gate.bias           # selection bias (use_gate_bias)
model.llm.layers.{L}.mlp.gate.global_scale
model.llm.layers.{L}.mlp.experts.w13_weight  # ALL 256 experts, fused gate+up
model.llm.layers.{L}.mlp.experts.w2_weight   # ALL 256 experts, down
model.llm.layers.{L}.mlp.shared_experts.shared_w13_weight
model.llm.layers.{L}.mlp.shared_experts.shared_w2_weight
```

Vision (`model.visual.*`), audio (`model.audio.*`) and MTP (`model.mtp.*`) towers
are skipped for text serving.

## Reconstruction checklist

**Done / config-driven:**

- [x] Core dims, 66 layers (dense 0–1, MoE 2–65), GQA, vocab, RMSNorm.
- [x] MoE routing: sigmoid gate + selection bias + `norm_after_topk` + 2 shared
      experts + `route_scale`.
- [x] Per-layer **sliding-window (512, 16 KV heads) vs global (8 KV heads)**.
- [x] Chat template (`chat_template.jinja`) + tiktoken special tokens.
- [x] Multimodal skip (vision/audio/MTP → convert LM only).

**Reconstructing (best-effort from tensor names — no reference code exists):**

- [ ] **Relative positional attention** — `wr_du` projects the input into a
      relative-query space, `rel_logits_proj.proj` (`d_rel=16`) turns
      relative offsets (clamped to `rel_extent=1024`) into additive QK logits.
      Reconstructing the exact combination.
- [ ] **Short convolution** (`*_sconv`, kernel 4) — causal depthwise conv over the
      sequence, applied to the attn input, K, V and the MLP input.
- [ ] **QK-norm** (`q_norm`/`k_norm`) on the per-head projections.
- [ ] **Attention log-scaling** (`log_scaling_n_floor`, `log_scaling_alpha`).
- [ ] **Fused experts** — the converter splits `experts.w13_weight` /
      `experts.w2_weight` into agamemnon's per-expert files.
- [ ] **µP logit scaling** (÷24), `global_scale`, `use_global_scale`,
      `shared_expert_sink`.

These will land incrementally; each is isolated behind config so partial
correctness is testable against the tiny model.
