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

Capacity (resident expert count) auto-sizes from RAM (≈60%) unless you set
`AGA_EXPERT_CACHE`. It is always kept larger than the experts touched in a single
layer, so a layer can never evict an expert it is about to use.

### Predictive prefetch

While the current token computes, a background thread warms experts the next step
is likely to need. Expert selection is correlated across adjacent layers, so
after routing layer *L* the manager prefetches the same expert ids for layer
*L+1*. Prefetch is best-effort and never blocks compute.

### Popularity & pinning

Every `acquire` bumps a per-expert counter. `pin_hot_experts(N)` mlocks the N
most-routed experts so the long-tail churn never pushes them out — the MoE
equivalent of keeping the working set warm.

## Transformer core

`Model::forward` is a standard pre-norm MoE transformer, fully parameterized by
`model.json` (no architecture branching):

1. token embedding lookup (dequantized row)
2. per layer:
   - RMSNorm → **attention** (GQA + RoPE, causal, streaming KV cache) → residual
   - RMSNorm → **MoE** (router softmax → top-k → SwiGLU experts, optional shared
     experts) *or* dense SwiGLU FFN for the first *k* dense layers → residual
3. final RMSNorm → LM head → logits

Per-request state (KV cache, position, scratch) lives in `SequenceState`; the
`Model` is read-only shared weights, so many sequences can decode against it.

## Execution backends

Kernels have one contract (`engine/include/aga/ops.hpp`) and two implementations:

- **CPU** (`kernels/cpu/ops_cpu.cpp`) — reference, row-parallel via an in-tree
  task-queue thread pool, with **fused dequant+dot** so a quantized expert is
  consumed straight from its packed on-disk form.
- **CUDA** (`engine/cuda/cuda_engine.cu`, `-DAGA_CUDA=ON`) — a full device-resident
  forward: activations + KV cache on GPU, a fp16 VRAM expert LRU staged above the
  RAM/SSD tiers, on-device dequant + fp16 GEMV/RMSNorm/RoPE/attention/SwiGLU.
  Swapping the custom GEMV for cuBLAS/CUTLASS Tensor-Core GEMMs is a drop-in
  optimization. Validate it against the CPU path with `aga-run --self-check`.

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
- `ExpertManager` is mutex-guarded; the prefetch thread is a separate consumer.
- The server serializes decode steps with one inference mutex (the CPU pool is
  process-global). Continuous batching is a roadmap item.
