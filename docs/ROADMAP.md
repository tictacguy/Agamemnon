# Roadmap

The design target is a production inference engine for enormous sparse models
that runs on everything from a 12 GB / 250 GB workstation to an 8×H100 / B200
cluster. It is being built in milestones so each stage is usable on its own.

## V1 — CPU runtime ✅ (done)

- [x] C++20 core: tensor, dtype, in-tree JSON, mmap loader, config abstraction
- [x] Expert-sharded on-disk format + zero-copy `TensorFile` reader
- [x] Reference CPU kernels: GEMV, RMSNorm, RoPE, softmax, SwiGLU, with fused dequant
- [x] Native quantization: F32/F16/BF16/FP8/INT8/INT4/NF4
- [x] MoE transformer forward: GQA attention, top-k routing, shared experts, dense layers
- [x] `ExpertManager`: GPU/RAM/SSD tiering, LRU eviction, pinning, predictive prefetch
- [x] Byte-level BPE tokenizer (+ byte fallback), sampler (temp/top-k/top-p/repeat)
- [x] OpenAI-compatible server (`/v1/chat/completions` streaming + non-streaming)
- [x] `convert_hf.py` (streaming safetensors → agamemnon), `setup.sh` wizard

## Native architecture (done) & Inkling reconstruction (in progress)

The engine reads Inkling's native safetensors + config.json directly and streams
fused experts by slice — **no conversion step** (this replaced the old
`convert_hf.py` container). Remaining items rebuild Inkling's non-standard ops
from the config + tensor names (see [INKLING.md](INKLING.md)):

- [x] Native `SafeTensors` reader (mmap, fused-expert slicing) — colibri st.h-style.
- [x] `ModelConfig::from_hf_config` reads Inkling's config.json directly.
- [x] `ExpertManager` streams sliced fused experts with madvise tiering, LFRU,
      1-layer-ahead prefetch.
- [x] Config decode, layer schedule (dense 0–1, MoE 2–65), sliding/global +
      per-layer KV heads, sigmoid routing + selection bias + shared experts, µP.
- [x] `rich` + `rich-pixels` setup wizard (renders the model art in-terminal).
- [x] Relative positional attention (`wr_du` + `rel_logits_proj`).
- [x] Short convolutions (`*_sconv`), QK-norm, attention log-scaling.
- [x] tiktoken tokenizer loader (o200k-style, ~201k vocab) + chat template.
- [x] **Interleaved fused gate/up** (`w13`): dense MLP, shared + routed experts all
      store gate/up interleaved by row (2i=gate, 2i+1=up), not block-concatenated.
      This was the root cause of incoherent output; `WeightRef.row_stride=2` fixes it.
- [x] **Forward verified end-to-end** against `InklingForConditionalGeneration`
      (transformers): layer-0/1 activations match bit-for-bit; coherent generation.
- [x] **Serving profiles** (`--profile fullspeed|balanced|fullquality`) + one-command
      `setup.sh` (download → hardware-aware int4 quant → per-profile serve commands).
- [x] **Cross-token expert prefetch**: whole-forward async readahead of the previous
      token's per-layer expert picks, overlapping expert I/O with compute.
- [ ] Re-port the CUDA backend onto the native loader (+ `row_stride` in GPU MoE).
- [ ] Vision / audio input (text-only served first).

## V2 — CUDA backend

- [x] Device-resident forward: activations + KV cache on GPU (`engine/cuda/`)
- [x] VRAM expert cache (fp16 LRU) staged above the RAM/SSD tiers
- [x] On-device dequant (F32/F16/BF16/INT8/INT4/NF4 → fp16) + fp16 GEMV kernels
- [x] GPU RMSNorm / RoPE / attention / SwiGLU; sigmoid+bias routing
- [x] `--self-check`: numerically validate CUDA against CPU on the GPU host
- [ ] Replace custom GEMV with cuBLAS / CUTLASS Tensor-Core GEMMs (INT4/FP8)
- [ ] Grouped top-k on the GPU path (CPU path already has it)
- [ ] Overlap: compute stream + weight-copy stream + NVMe prefetch thread
- [ ] Keep embed/lm_head quantized in VRAM to fit tighter GPUs

## Throughput (done)

- [x] **Hardware-aware resource plan** at startup: RAM/cores/VRAM, per-token
      expert bytes, page-cache coverage, I/O-vs-compute verdict, and an int4
      recommendation when the model dwarfs RAM.
- [x] **Streaming int8/int4/int2 quantizer** (`tools/quantize.py`, numpy-only):
      quantizes only the experts (per-expert streaming), drops vision/audio/MTP,
      writes a native checkpoint + `quant.json`. `--dtype auto` picks the highest
      precision (int8→int4→int2) whose expert set fits ~80% of RAM.
- [x] **Quantized expert streaming**: ExpertManager slices packed int8/int4/int2
      experts + per-group/row scales directly from the fused tensors (~2/4/8x less
      I/O and more experts resident). int4/int2 packed 2/4 codes per byte.
- [x] **Hot-expert pinning** (LFRU + explicit pin of the ~60% hottest after each
      prompt) and **cross-token prefetch** (async readahead of the previous
      token's per-layer experts) to keep the working set resident and overlap I/O.
- [x] **Per-expert adaptive int2 codebook** (k-means, seeded from Lloyd-Max) —
      big gains on non-Gaussian tensors, ~free (4 floats/expert).
- [x] **Mixed precision by expert popularity** (`--mixed`): calibrate usage
      (`aga-run --freq-out`), keep hot experts int4 + cold tail int2 (`hot_map.json`),
      slice per-tier at runtime. ~int4 quality at ~int2 size — beats the RAM wall.
- [x] **Interactive chat REPL** + native `agamemnon chat|serve|setup|install`
      launcher with positional profiles (`agamemnon chat fullspeed`).
- [x] **Background pread prefetcher** : a thread pool pread-warms the
      predicted experts into the page cache so their I/O overlaps compute instead
      of stalling the workers on synchronous mmap faults (gives the disk queue depth).
- [x] **imatrix (activation-aware) quantization** :
      `aga-run --imatrix-out` collects per-layer activation energy; `quantize.py
      --imatrix` biases the int2 codebook fit toward the columns inference uses.
      Quantize-time only — the runtime format/kernels are unchanged.

## Compute & quality (done)

- [x] **Integer int8×int4 dot** (the fast expert path): the activation is quantized
      to int8 once per projection and dotted against int4 codes in the integer
      domain (AVX2 `maddubs`, VNNI-ready), zero-point folded out; router weight
      folded into SwiGLU, down accumulated straight into `out` (no serial fold).
      `AGA_NO_I8ACT` forces the fp32 path, `AGA_NO_SIMD` the scalar dot (A/B).
- [x] **Shared-expert / routed-load overlap**: the router's picks are handed to the
      background prefetcher immediately, the always-resident shared experts compute
      while the routed experts stream, then routed runs and the two sum.
- [x] **VQ2 — vector-quantized 2-bit** (`--dtype vq2`): 4-weight tuples index a
      per-expert 256-entry codebook (2 bpw) + per-group scale. Captures the
      correlations a scalar 2-bit grid can't (measured: 47%→17% recon on correlated
      weights). Fast LUT decode at runtime; brute-force quantize is slow at scale
      (experimental — `--dtype auto` never picks it).
- [x] **Expert-major batched prefill** (`forward_batch` + `moe_batch`): the prompt
      is prefilled in chunks (`AGA_PREFILL_CHUNK`, default 64); attention runs per
      token (sequence-ordered KV + short-conv), the MoE is computed expert-major —
      each expert's weight rows are read once and reused across all the chunk's
      tokens that routed to it. int4-only (falls back to per-token otherwise);
      verified bit-identical to sequential prefill. Speeds prefill (not decode).
      Chunk size is **hardware-driven** (memory-bounded, clamped 32–512;
      `AGA_PREFILL_CHUNK` overrides).
- [x] **GPU MoE offload handles the interleaved layout** (`engine/cuda/moe_gpu.cu`):
      `upload_mat` de-interleaves gate/up (and scales/zeros) into dense VRAM via a
      strided `cudaMemcpy2D`, so the VRAM-cached int4 expert store now works on
      Inkling's fused weights. Automatic when built `-DAGA_CUDA=ON` and a GPU is
      present (`AGA_GPU=0` disables); validated GPU==CPU. Hot experts stay
      VRAM-cached (LRU), so their FFN runs on the GPU and only cold misses re-upload
      over PCIe. Helps int4 (int2/vq2 fall back to CPU); on a small-VRAM card the
      resident set is the limit — it accelerates the hot experts, not a working set
      that won't fit.
- [x] **Interactive chat REPL** (`agamemnon chat` / `aga-run --chat`): keeps the
      KV cache across turns, streams the reply, prints per-turn timing/throughput.
- [x] **Serving profiles** (`--profile fullspeed|balanced|fullquality`) tuning the
      RAM cache / prefetch; the `agamemnon` launcher resolves the checkpoint.
- [x] Skip the lm_head projection during prefill; per-token progress logging.
- [x] Batched-expert MoE (all active experts in 2 parallel regions/layer) + apply
      `-march=native` to CPU kernels even in CUDA builds (restored AVX vectorization).
- [x] **AVX2 int4 dot** for the expert hot path (`AGA_NO_SIMD=1` to disable/A-B test).
- [x] **Modular GPU offload** of the expert FFN (`engine/cuda/moe_gpu.cu`): a
      VRAM-cached int4 expert store sized from `cudaMemGetInfo` — GPU-agnostic,
      scales from a 12 GB card to an 80 GB one. Registers behind the `moe_backend`
      seam; automatic on a CUDA build with a GPU (`AGA_GPU=0` disables), interleave-
      aware upload, CPU fallback on any miss/error. (See the compute section above.)

## Streaming on modest RAM

The goal: fast decode without keeping ~half the model resident — stream int4
experts fast enough that a small resident cache suffices. (Running a 900B+ model
does **not** require loading it all into RAM; only the experts a token touches,
and those can stream — the union across a conversation just tends toward the
whole bank, so you want as many resident as fit + fast streaming for the rest.)

- [x] **Cross-layer pilot prefetch**: approximate the next MoE layer's router on
      the current hidden state and warm its likely experts in the background while
      the current layer computes — a layer of lead time (`AGA_NO_PILOT` disables).
      Best-effort; never changes output.
- [x] **I/O telemetry**: decode p50/p90/p99 latency + cold-load tail detector,
      expert hit %, loads/token, GB/MB streamed per token — shows whether decode
      stalls on cold reads and whether prefetch overlaps.
- [x] **io_uring async expert reader** (Linux): the background prefetcher's warm
      path (`MmapFile::warm`) now keeps up to 16 reads in flight per thread via a
      per-thread `io_uring` (each read tagged with its buffer, so a buffer is only
      reused once its read completes) — the device sees a deep queue and pipelines
      the reads instead of the serial 1 MiB `pread` loop. Optional + guarded:
      CMake `find_library(uring)` sets `AGA_HAVE_URING` (Linux only); absent →
      pread fallback. **OPT-IN at runtime (`AGA_URING=1`)** — a deep queue (up to
      128 concurrent reads across the prefetch pool) pipelines a fast NVMe but can
      *thrash* a RAID/HDD array vs sequential pread, so pread is the default until
      io_uring is a measured win on the target. Syntax-checked against the liburing
      API; **perf to be validated on the x86 target**. Next: extend to a
      **pread-into-slab** expert cache so the whole expert path drops mmap faults.
- [x] **FSE (rANS) compression of int4 experts** (`aga-fse-pack`): an order-0 rANS
      byte coder losslessly shrinks the routed-expert int4 bytes (~1.37x, near the
      white-nibble entropy floor), so ~27% fewer bytes stream off disk. Experts
      decode into a bounded **slab pool** in the ExpertManager — evicted
      frequency-aware (LFU primary, recency tiebreak, matching the resident tier),
      with a recency guard so a same-token decode never frees an entry still held
      by the compute path (`g_w`). The background
      prefetcher now pre-decodes predicted experts into the slab (rANS off the
      per-token critical path; it only *fills* spare capacity and never evicts, so
      it can't invalidate a slab entry the compute thread is reading — ASAN-clean
      under forced eviction + 12 prefetch threads). Shared experts + scales stay
      raw. Verified **bit-identical** to plain int4;
      GPU offload auto-disabled under FSE (slab pointers aren't stable).
      `agamemnon chat balanced` prefers an `inkling-int4-fse` checkpoint if present.
      The compressed reads ride the same io_uring warm path as plain int4.
- [ ] **O_DIRECT + coalesced reads + multi-drive split/mirror**; **o200k
      backtracking pretokenizer** (byte-exact tiktoken, no regex engine).

## V3 — Expert paging & throughput

- [ ] VRAM expert cache with its own LRU (distinct from the RAM tier)
- [ ] Async NVMe reader (io_uring / O_DIRECT) feeding the prefetch pipeline
- [ ] Popularity-driven auto-pinning tuned online
- [ ] Continuous batching (multiple sequences per step, à la vLLM)
- [ ] PagedAttention-style KV cache

## V4 — Multi-GPU & multi-node

- [ ] Expert parallelism across GPUs (router scatter/gather)
- [ ] Tensor parallelism for wide dense matrices
- [ ] Pipeline parallelism across layers
- [ ] NCCL / InfiniBand / NVLink collectives (`collective::*` interface exists)
- [ ] Placement plan auto-derived from detected topology (skeleton exists)

## Backlog / research

- [x] **Speculative decoding (prompt-lookup + batched verify)**: draft a short
      continuation from the context (most-recent n-gram match, no draft model),
      then verify it in ONE expert-major batched pass (`forward_batch_logits`) so
      K+1 tokens of decode share a single round of expert I/O — the win on an
      I/O-bound MoE. Exact: a draft is accepted only when it equals the token the
      model samples at that position (verified against a copy, since the sampler
      mutates), so output is bit-identical to plain decode for greedy and
      distribution-identical for sampling (verified). KV cursor rewinds on a
      partial reject; an EMA throttle pauses drafting when acceptance drops (a
      rejected draft still streams its experts), re-probing periodically. **OFF by
      default** (`AGA_SPEC=1` to enable) — each round costs a K+1-token forward
      with a per-position lm_head and rejected drafts load extra experts, so it
      only wins when acceptance is high AND decode is I/O-bound; it's a net
      slowdown on prose / compute-bound decode. Gated on int4 experts + no
      short-conv state (`spec_capable()`); `AGA_SPEC_K` sets the draft length.
      Next: an actual draft model for free-form prose (where
      prompt-lookup rarely fires).
- Draft-model integration (small model proposes; Inkling verifies batched)
- Compression-aware loading (decompress on the copy path)
- Expert routing analytics + prefetch prediction from learned patterns
- Exact per-model chat templates loaded from `tokenizer_config.json`
- Correctness harness comparing logits against a reference implementation

## Known limitations today

- CPU forward is correctness-first; large models are slow without the CUDA backend.
- The chat template is a simple generic one — set the model's exact template for
  best quality (see `apply_chat_template` in `engine/server/main.cpp`).
- Tokenizer pre-tokenization is GPT-2-style; exotic unicode segmentation may
  differ from a model's reference tokenizer.
- Decode requests are serialized (one CPU thread pool); no batching yet.
