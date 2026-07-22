# Architecture

agamemnon is built around one observation: a giant MoE model is *mostly cold*.
An Inkling-952B forward pass touches ~40B of 952B parameters per token. The
other ~96% of the weights — the unused experts — do not need to be in fast
memory at that instant. So the engine is organized as a **runtime for a sparse
working set**, not a loader that tries to hold everything.

## The layers

```
                    Client
                      │
                 API Server            engine/server/  (aga-serve)
              (OpenAI compatible)      minimal HTTP + OpenAI translation
                      │
              Generation loop          engine/runtime/generate.cpp
              sampler + KV cache        engine/runtime/sampler.cpp
                      │
        ┌─────────────┴──────────────┐
   Transformer core            Expert Manager
   engine/model/model.cpp      engine/memory/expert_manager.cpp
   attn · router · FFN         GPU ▸ RAM ▸ SSD tiering
        └─────────────┬──────────────┘
                      │
              Execution backend
        ┌──────────┬──────────┬──────────┐
       CUDA       CPU        NVMe
    kernels/cuda  kernels/cpu  core/mmap_file
```

## Memory hierarchy (the core idea)

`ExpertManager` owns the working set. Experts are read in place from the model's
native safetensors: all 256 experts of a layer live in two fused tensors
(`w13` = gate+up, `w2` = down), and an expert is a **byte slice** of those — no
conversion, no per-expert files. An expert has a *location*:

```c++
enum class Location { SSD, RAM, GPU };
```

- **SSD** — not mapped. Its pages live only on disk.
- **RAM** — mapped and faulted in (`madvise(MADV_WILLNEED)`); the OS page cache
  holds it. Optionally `mlock`-pinned so it never gets evicted.
- **GPU** — additionally staged into VRAM (CUDA build).

**Why mmap is the whole trick.** When you `mmap` a weight file, reads fault pages
in on demand and the kernel page cache keeps the hot ones resident, evicting cold
ones under pressure — automatically. That *is* a working RAM↔SSD tier with zero
bookkeeping. agamemnon layers an explicit LRU + pinning + prefetch on top so it
can be deliberate about *which* experts stay hot, rather than leaving it purely
to the kernel.

### Acquire path (per routed expert)

```
router picks top-k experts for this token
        │
   ExpertManager::acquire(layer, expert)
        │
   resident?  ── yes ─▶ touch LRU, return weight refs   (hit)
        │ no
   MADV_WILLNEED the expert's slice, mark resident (miss / fault from SSD)
        │
   over capacity?  ─▶ evict least-recently-used unpinned expert (MADV_DONTNEED + unmap)
```

Capacity (resident expert count) auto-sizes from RAM (`AGA_RAM_FRACT`, ≈85%)
unless you set `AGA_EXPERT_CACHE`. It is always kept larger than the experts
touched in a single layer, so a layer can never evict an expert it is about to use.

### Background prefetch

A `pread` thread pool (`AGA_PREFETCH_THREADS`, default 8) actively warms the
experts a step is likely to need into the OS page cache — the previous token's
per-layer picks, kicked at the start of each forward. Reading them on background
threads gives the disk real queue depth and overlaps I/O with compute, instead of
each math thread stalling on a synchronous 4 KB page fault. Within a MoE layer the
routed experts' load is kicked the moment the router picks them, and the
always-resident shared experts are computed while they stream in. Best-effort;
never blocks correctness.

### Popularity & pinning

Every `acquire` bumps a per-expert counter. `pin_hot_experts(N)` mlocks the N
most-routed experts so the long-tail churn never pushes them out — the MoE
equivalent of keeping the working set warm.

## Transformer core

`Model::forward` is a standard pre-norm MoE transformer, fully parameterized by
`model.json` (no architecture branching):

1. token embedding lookup (dequantized row) + embedding norm
2. per layer:
   - RMSNorm → **attention** (GQA, Inkling **relative** positional bias + log-scaling,
     per-head QK-norm, short-conv on K/V, causal streaming KV cache) → attn short-conv
     → residual
   - RMSNorm → **MoE** (sigmoid router + selection bias → top-k, logsigmoid-softmax
     combine, shared experts) *or* dense SwiGLU FFN for the first *k* dense layers →
     MLP short-conv → residual
3. final RMSNorm → LM head → logits (÷ µP width multiplier)

Prefill runs this **batched expert-major** (`forward_batch`): per-token attention,
then the MoE computed one expert at a time across all the chunk's tokens that
routed to it. Per-request state (KV cache, position, short-conv history, scratch)
lives in `SequenceState`; the `Model` is read-only shared weights.

## Execution backends

Kernels have one contract (`engine/include/aga/ops.hpp`):

- **CPU** (`kernels/cpu/ops_cpu.cpp`) — the serving path. Row-parallel via an
  in-tree thread pool, with **fused dequant+dot** so a quantized expert is consumed
  straight from its packed on-disk form. int4 experts use an **integer int8×int4
  dot** (activation quantized to int8 once per projection; AVX2/VNNI).
- **CUDA MoE offload** (`engine/cuda/moe_gpu.cu`, `-DAGA_CUDA=ON`) — a VRAM-cached
  int4 expert store that offloads the expert FFN, registered behind the
  `moe_backend` seam and automatic when a GPU is present (`AGA_GPU=0` disables).
  It de-interleaves gate/up into dense VRAM on upload and keeps the hot experts
  cached; validate against the CPU path (identical greedy output) before relying
  on it. The full device-resident CUDA *engine* is still being re-ported onto the
  native loader.

Routing supports both **softmax** (Mixtral-style) and **sigmoid** gating with an
aux-loss-free **selection bias** and **grouped top-k** (DeepSeek-V3-style), all
driven by `model.json` — the CPU path implements grouped top-k today; the GPU
path does plain top-k (grouped top-k is a tracked follow-up).

## Distributed scaling

`engine/distributed/` defines the placement plan for three orthogonal parallelisms:

- **Expert parallel** — shard experts across GPUs (the MoE win; default on a
  multi-GPU node).
- **Tensor parallel** — shard each matrix across GPUs (for wide dense math).
- **Pipeline parallel** — shard layers across GPUs (for extreme depth).

On one device the plan collapses to a single rank and the engine runs exactly as
shown above. Multi-node collectives (NCCL/InfiniBand) are V4; the interface
(`Placement::expert_owner`, `collective::*`) exists now so nothing above it has
to change when they land.

## Concurrency model

- Kernel parallelism: a process-global task-queue pool (`runtime/threadpool.cpp`).
  It is reentrant (nested `parallel_for` is safe) because the calling thread
  drains its own subtasks while waiting.
- `ExpertManager` is mutex-guarded; a separate `pread` prefetch thread pool
  consumes a queue of expert-warm jobs, decoupled from the compute threads.
- The server serializes decode steps with one inference mutex (the CPU pool is
  process-global). Continuous batching is a roadmap item.
