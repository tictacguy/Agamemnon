<p align="center"><img src="assets/agamemnon.png" alt="agamemnon logo" width="180"></p>

# agamemnon

Website: **[tictacguy.github.io/Agamemnon](https://tictacguy.github.io/Agamemnon/)**

**Run Inkling (~975B parameters, ~41B active) on a server you can actually afford.**

---

agamemnon is a purpose-built inference engine for **one** model:
[**Inkling**](https://huggingface.co/thinkingmachines/Inkling). It does a single
thing, and does it as well as it can: take a mixture-of-experts model far too
large to fit in GPU memory and serve it, with an OpenAI-compatible API, on a
workstation-class box (think one 12 GB GPU and a couple hundred GB of RAM)
instead of a rack of accelerators.

The reason this is possible at all is that Inkling is *sparse*. Of its ~975
billion parameters only about **41 billion are active per token**: the router
picks 6 of 256 experts per layer and ignores the rest. So the engine is written
around a simple idea: **you don't need the whole model in fast memory, you need
the experts that this token actually uses.** Everything here follows from that.

## See it running

A real chat session with Inkling on a CPU-only server (no GPU), using the mixed
int4/int2 checkpoint. The experts stream from disk, which is why decode runs at
about half a token per second on this machine:

<p align="center"><img src="docs/images/chat-session.png" alt="agamemnon chat session: a question, Inkling's answer and the per-turn prefill, decode and expert I/O figures" width="860"></p>

The map of the model and the live routing heatmap from the same server are in
[See inside the model](#see-inside-the-model-agamemnon-inspect).

## What Inkling actually is

The numbers the engine is built to serve (from the model's `config.json`):

- **66 transformer layers**, hidden size **6144**, **64** query heads, head dim **128**.
- **Grouped-query attention with two regimes for a ~1M-token context:** most
  layers are **local, sliding-window (512) with 16 KV heads**; every sixth layer
  is **global with 8 KV heads**. Positions use Inkling's **relative attention**
  (`d_rel=16`, `rel_extent=1024`) with length-dependent **log-scaling**, not RoPE.
- **Mixture of experts:** **256 routed experts, top-6 per token, 2 shared
  experts**, sigmoid routing with a selection bias, `route_scale=8`, expert FFN
  width 3072 (dense layers 24576).
- **Vocabulary ~201k**, weights **BF16** (a few FP32 tensors), ~2 TB on disk.
- Inkling is also **multimodal** (vision + audio towers) and ships an MTP head;
  agamemnon serves the **text** language model first and skips the rest (the
  quantizer simply drops those tensors; nothing else is converted).

## How it holds a ~2 TB model on a small box

The experts are memory-mapped, never loaded up front. That single decision hands
you a working memory hierarchy for free: the operating system's page cache keeps
recently-used experts resident in RAM and lets the cold ones fall back to disk,
faulting them in only when the router asks for them. On top of that, agamemnon:

- keeps an explicit LFRU (frequency + recency) working set sized to a
  configurable fraction of your RAM (`AGA_RAM_FRACT`, ~85–95% on a dedicated box);
- **pins the hot experts**: after each prompt it protects the ~60% most-used
  experts so a burst of cold reads can't evict the set the conversation reuses;
- **prefetches in the background**: a `pread` thread pool warms the experts a
  step is likely to need (the previous token's per-layer picks) into the page
  cache, giving the disk real queue depth and overlapping I/O with compute instead
  of stalling the math threads on synchronous page faults;
- **overlaps shared and routed experts**: the moment the router picks, the routed
  experts' load is kicked off and the always-resident shared experts are computed
  while they stream in.

**Compute.** int4 experts serve through an **integer int8×int4 dot**: the
activation is quantized to int8 once per projection and multiplied against the
int4 codes in the integer domain (AVX2/VNNI), with the zero-point folded out of
the inner loop, far more work per cycle than fp32 FMAs. Prefill is **batched
expert-major**: the prompt is processed in chunks and each expert's weight rows
are read once and reused across every token in the chunk that routed to it (chunk
size is hardware-driven; `AGA_PREFILL_CHUNK` overrides).

**Hardware-driven quantization.** The experts are the only thing that streams, so
`tools/quantize.py` quantizes *only* them and picks the width from your RAM: it
keeps the highest precision whose whole expert set still fits (**int8 → int4 →
int2**, ~2/4/8× smaller than bf16), so the set stays resident and you become
compute-bound instead of disk-bound. Codes are dequantized on the fly inside the
math kernels: a cold expert is never expanded to full precision just to be
multiplied once. Attention, norms and embeddings stay bf16. int8 is per-row;
int4 uniform per-group; **int2** uses a non-uniform, per-expert **adaptive**
codebook; **vq2** (experimental) vector-quantizes 4-weight tuples against a
256-entry codebook to beat the scalar 2-bit floor. An optional **importance
matrix** (`aga-run --imatrix-out` → `quantize.py --imatrix`) makes the low-bit
fit activation-aware (quantize-time only, no runtime cost).

**Mixed precision by popularity.** Because routing is skewed, `--mixed` keeps the
*hot* experts (by measured usage) at int4 and the *cold* tail at int2: ~int4
quality at ~int2 average size, so a model that only fits at int2 keeps int4
quality where it matters. `agamemnon build mixed` calibrates usage + activation
importance and writes the hot/cold checkpoint in one step, and `agamemnon chat
fullspeed` then uses it automatically. This is the lever that best beats the RAM wall.

**Lossless FSE compression.** int4 nibbles are near-white, so an order-0 rANS
coder (`agamemnon build int4-fse`) shrinks the routed-expert bytes ~1.37×,
**~27% fewer bytes streamed off disk, bit-identical to plain int4** (verified).
Experts decode into a bounded LRU slab on acquire; `agamemnon chat balanced` uses
the `inkling-int4-fse` checkpoint automatically when present. Since the disk I/O
is the decode bottleneck when the expert set spills RAM, this directly buys speed
at zero quality cost.

The practical upshot: the hot experts and the KV cache stay close to the compute,
the long tail stays on disk, and the machine only pays for the sparsity it uses.

**Speculative decoding (batched verify, opt-in `AGA_SPEC=1`).** The engine can
draft a short continuation from the context (most-recent n-gram match, no draft
model) and **verify it in one expert-major batched pass**, so K+1 tokens share a
single round of expert I/O. It's exact: a draft is accepted only when it equals
the token the model itself would produce, so greedy output is bit-identical to
plain decode and sampling is distribution-identical (verified). But each round
runs a K+1-token forward with a per-position `lm_head`, and rejected drafts stream
extra experts, so it only pays off when acceptance is high (repetitive/structured
text) **and** decode is I/O-bound. On free-form prose or compute-bound decode
it's a net slowdown. Hence it's **off by default**; turn it on with `AGA_SPEC=1`
(`AGA_SPEC_K` sets the draft length) and compare with `agamemnon evaluate`. An
adaptive throttle still pauses drafting when acceptance drops.

**Fewer active experts (`AGA_TOPK` / `AGA_TOPP`).** Inkling is trained top-6
routed. Running fewer experts per token streams fewer of them from disk: the
same I/O lever as quantizing, but along a different axis. `AGA_TOPK=3` runs the
top-3 (≈20B active instead of ≈40B); `AGA_TOPP=0.9` is adaptive (keep the fewest
top experts whose combined gate weight reaches 0.9). The combining softmax
renormalizes over whatever is kept, so the gate stays valid. Notably, `int4` at
top-3 streams the *same bytes/token* as `int2` at top-6 (full-precision weights
on the experts that matter vs degraded weights on all of them), so it's a real
alternative to aggressive quantization. Which wins is workload-dependent:
**measure both with `agamemnon evaluate`** (it reports perplexity and tok/s). Set
to the trained value or unset for no change.

**Dynamic active-expert sizing (`agamemnon autotune`).** You don't have to guess
the knob. Two ways to size the active parameters:

- **By size (instant):** `agamemnon autotune --size 10` picks the experts/token
  that give **~10B active params**, by pure arithmetic from the architecture, no
  measurement. `agamemnon chat autotune --size 10` sizes then drops you into a
  chat with, effectively, an **Inkling ~10B** (add `--watch` to watch its brain).
- **By throughput (measured):** `agamemnon autotune --target 5` measures decode on
  *your* box at full and half experts, fits the (I/O-bound) time ≈ a + b·(experts/token)
  line, and keeps the **largest** expert count that still hits your target tok/s,
  losing the least precision (it drops only the lowest-gate-weight experts).
  `--d` runs it in the background (survives SSH/VPN drops).

Either writes `.aga-tune`, which `chat`/`serve` apply automatically. It **never
silently guts quality**: there's a fixed floor (attention + shared experts +
embedding are always active), so if a target/size is below it (e.g. int4 far
over RAM can't hit 5 tok/s even at 1 expert/token), it **says so** and points you
to `build int4-fse` / a smaller quant (int2/mixed) instead. `setup.sh` does *not*
run it (it can take minutes); it's a command you invoke when you want it.

**What sets decode speed:** whether the active expert set fits in RAM. When it
does (pick a quantization whose experts fit; that's what `--dtype auto` and the
`fullspeed` profile aim for), decode is compute-bound and fast; when the set is
larger than RAM, decode is bound by streaming the cold experts from disk no matter
how fast the math is. Prefill scales with the batched expert-major path; a GPU
accelerates whatever experts fit in VRAM; and when decode is I/O-bound on
repetitive text, opt-in speculative decoding (`AGA_SPEC=1`) can amortize the
streaming over several tokens.

## Getting it running

**One command does everything.** Run `./setup.sh` after every clone or pull. It
bootstraps (checks the toolchain, builds the engine, detects your hardware and
recommends a profile, puts `agamemnon` on your PATH), then drops you into an
**interactive menu**: chat, serve, build a checkpoint, add FSE, list what you
have. Every menu action is a plain `agamemnon …` command, and the wizard prints
each one as it runs it, so you learn the CLI by using it.

```bash
git clone https://github.com/tictacguy/Agamemnon.git && cd Agamemnon
./setup.sh            # bootstrap, then the interactive menu (0 → 100)
./setup.sh --yes      # non-interactive: bootstrap, auto-quantize, print how-to-run
```

`setup.sh` is **not** a step-chain wizard: it bootstraps, then prints a command
cheat-sheet (every command + a one-line description) and gets out of your way;
you drive it from the CLI:

```bash
agamemnon chat balanced        # talk to it (fullspeed | fullquality)
agamemnon serve balanced --port 31020
agamemnon evaluate balanced    # benchmark on YOUR hardware (see below)
agamemnon inspect balanced     # visualize MoE routing (heatmap + graph, see below)
agamemnon build int4           # int8 | int2 | vq2 | auto
agamemnon build int4-fse       # + lossless rANS, ~27% less disk I/O
agamemnon build mixed          # hot int4 / cold int2, activation-aware
agamemnon models               # list checkpoints (size + kind)
```

### Benchmark it on your hardware: `agamemnon evaluate`

`agamemnon evaluate [profile]` runs a self-contained suite and prints a scorecard,
so you can see how Inkling performs on *your* box (and compare quantization
levels):

- **perplexity** on a fixed built-in passage, deterministic and comparable
  across quant tiers of the same model (lower = the quant kept more quality);
- **prefill** and **decode** throughput (tok/s), with per-forward latency
  **p50/p90/p99**;
- **speculative** acceptance and tokens-per-forward (the I/O-amortization gain);
- **expert cache** hit rate, GB streamed during decode, and how much of the
  expert set is resident (i.e. whether you're compute- or I/O-bound).

```
┌─ agamemnon evaluate ────────────────────────────────────────
│ model      models/inkling-int4-fse
│ resident   142 / 15360 experts cached (1%)  — streams the rest (I/O-bound)
├─ quality ───────────────────────────────────────────────────
│ perplexity 4.812   (fixed passage; lower is better; compare across quant)
├─ throughput ────────────────────────────────────────────────
│ prefill    38.4 tok/s   decode 0.51 tok/s   (p50 1980 ms · p90 2210 ms · p99 …)
│ speculative 46% drafts accepted · 1.6 tokens/forward  (amortizing expert I/O)
│ expert I/O 61% cache hit · 22.4 GB streamed during decode
└──────────────────────────────────────────────────────────────
```
(numbers illustrative). Lower `--max-tokens` on slow/I/O-bound hardware.

### See inside the model: `agamemnon inspect`

`agamemnon inspect [profile]` routes a prompt through the model, records
per-expert usage, and draws it in the terminal. By default it's **compact** (~30
lines even for the full 66-layer model):

- a **neural-network map**: the components (embedding, attention, MoE router,
  routed/shared experts, output) as a themed flow, each part a different colour;
- a one-line **per-layer activity** bar (one glyph per layer, so all 66 fit on a
  single line, coloured by routing concentration in the accent blue `#009fe3`);
- the **hottest experts** graph: which experts actually did the work;
- a **summary** (coverage, hot-tail share).

<p align="center"><img src="docs/images/inspect-brain.png" alt="tools/viz.py output: network map, per-layer activity bar, hottest experts and routing summary for a 48-token generation" width="860"></p>

The capture above comes from a 48-token generation with the mixed checkpoint
(`aga-run --freq-out`, then `tools/viz.py`).

Flags: `--heatmap` adds the full GitHub-style layers×experts grid (the big one),
`--net` shows only the network map, `--layer L` zooms one layer as a bar chart,
`--prompt TEXT` / `--max-tokens N` control the routing sample, `--freq FILE`
re-renders a saved `--freq-out` dump without re-running. A high hot-tail share is
the signal that `agamemnon build mixed` will pay off.

**Live during chat:** `agamemnon chat --watch` redraws the full layers×experts
routing heatmap after every turn (or type `/map` any time), coloured by **depth
region** (early = teal, middle = blue `#009fe3`, late = violet), so you watch the
schema *evolve* as the conversation grows.

<p align="center"><img src="docs/images/chat-watch-routing.png" alt="routing heatmap after one chat turn: 64 MoE layers by 256 experts, coloured by depth region" width="700"></p>

**Quiet by default.** On a terminal the INFO/resource-plan logs are hidden and a
`⠋` spinner shows until the first token; add `--verbose` (`-v`) to any command to
see them (`--quiet`/`-q` forces them off; piping to a file keeps full logs).

**There is no conversion step**: the engine reads Inkling's native
`config.json` + `*.safetensors` directly and streams the experts from disk. A
missing quantized tier is also built on demand the first time a profile needs it.

### Serving profiles

Pick the trade-off you want with `--profile` (the wizard prints all three,
each on its own port so you can run them side by side):

| profile | weights | what it does | when |
|---|---|---|---|
| **`fullspeed`** | int2 (or mixed) | smallest experts → whole set resident in RAM, 95% cache | maximum tokens/sec (fits RAM) |
| **`balanced`** *(default)* | int4 (FSE) | int4 experts (prefers a lossless `inkling-int4-fse`, -27% disk I/O), 90% RAM cache, GPU offload if a CUDA build sees a GPU | best speed at int4 quality |
| **`fullquality`** | bf16 | point at the bf16 checkpoint, no precision loss | maximum quality, slowest |

```bash
# balanced (default): int4 checkpoint (GPU-offloaded automatically on a CUDA build)
agamemnon serve balanced   --port 8080
# fullspeed: int2 (built on demand); fits RAM, so it's resident and compute-bound
agamemnon serve fullspeed  --port 8081
# fullquality: the original bf16 checkpoint
agamemnon serve fullquality --port 8082
```

The launcher resolves the checkpoint from the profile (`fullspeed`→int2, else
int4/bf16) and builds a missing quantized tier on demand. The right profile
depends on your RAM: if the int4 expert set doesn't fit, `fullspeed` (int2) keeps
the whole set resident (fast, lower precision) while `balanced` (int4) is higher
quality but streams the overflow from disk.

### Interactive chat in the terminal

For a quick REPL without an HTTP client, `agamemnon chat` loads the model once
and keeps the conversation's KV cache across turns (only the new turn is
prefilled). It streams the reply live and prints prefill/decode timing and
tokens/sec after every answer:

```bash
agamemnon chat balanced                    # positional profile; checkpoint auto-resolved
```

A real session is shown in [See it running](#see-it-running).

`/reset` clears the context, `/exit` quits. `agamemnon serve` / `agamemnon setup`
are the other subcommands.

Any OpenAI client works unchanged against any of them:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling","messages":[{"role":"user","content":"Hello"}]}'
```

Streaming (`"stream": true`), `/v1/completions` and `/v1/models` are all there.
A profile is just a bundle of runtime knobs; explicit flags/env
(`AGA_RAM_FRACT`, `AGA_GPU`, `--device`) always override it.

### Exposing the server

The server listens on `127.0.0.1` by default, so only the local machine can
reach it. To serve other machines, choose the address and set a token:

```bash
export AGA_API_TOKEN=$(openssl rand -hex 32)   # clients send: Authorization: Bearer <token>
agamemnon serve balanced --host 0.0.0.0 --port 8080
```

Without `AGA_API_TOKEN` on a non-local address the server prints a warning:
anyone who can reach the port can use it. `/health` never needs the token.
Other limits, all optional:

| Flag | Default | Meaning |
|---|---|---|
| `--max-tokens N` | 4096 | completion tokens per request (larger requests are clamped) |
| `--max-context N` | 32768 | prompt + completion tokens per request (longer prompts get a 400) |
| `--max-queue N` | 8 | requests waiting for the engine before new ones get a 503 |
| `--cors-origin O` | none | let browser pages from origin `O` call the API (`*` for any) |

Request bodies are limited to 4 MiB and must be `application/json`. A request
must arrive within 30 seconds, and at most 64 connections are open at once.
When the server listens on loopback it only answers requests addressed to
`localhost` or `127.0.0.1`. That blocks DNS rebinding from web pages.

## Trying it without Inkling first

You don't need the real weights to see the machine work. This generates a tiny
random model in the same format and runs it end to end: loading, expert paging,
routing, dequantization, generation, the HTTP API. The output is gibberish (the
weights are random), but every code path runs:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
python3 -m venv .venv && source .venv/bin/activate && pip install numpy
python3 tools/make_tiny_model.py --out models/tiny    # native config.json + model.safetensors
./build/aga-run --model models/tiny --prompt "hello" --max-tokens 32 --stats
```

The `--stats` line reports the expert manager's hit/miss/eviction/prefetch
counters so you can watch the hierarchy at work.

## GPU acceleration

The engine is built for the small-VRAM / large-RAM case: experts stream from
RAM/disk and the forward runs on the CPU. A GPU accelerates the expert FFN via the
modular **MoE offload seam** (`engine/cuda/moe_gpu.cu`): a VRAM-cached int4 expert
store sized from `cudaMemGetInfo`, so it scales from a 12 GB card to an 80 GB one.
It de-interleaves the fused gate/up into dense VRAM on upload and keeps the hot
experts cached (LRU) so their FFN runs on the GPU and only cold misses re-upload
over PCIe.

Build it with `-DAGA_CUDA=ON` (needs `nvcc`). It then runs **automatically** when
a GPU is present (`AGA_GPU=0` disables); it offloads **int4** experts and falls
back to the CPU for int2/vq2 or any error. Validate once against the CPU path
(same greedy output) before relying on it.

Caveat on small cards: the offload speeds the experts that fit in VRAM. If the
working set is far larger than VRAM (e.g. int4 on a 12 GB card), decode stays
bound by streaming the cold experts. The GPU accelerates the hot set, it does
not make a too-large working set fit. The full device-resident CUDA *engine* is
still being re-ported onto the native loader.

## Status

**The forward is verified correct.** Inkling ships no modeling code, so its
unusual pieces were reconstructed from the config + tensor names and then
checked, layer by layer, against the real `InklingForConditionalGeneration` in
`transformers`: layer-0/1 activations match bit-for-bit and generation is
coherent. What's implemented and validated:

- **relative positional attention** (`wr_du` + `rel_logits_proj`, `d_rel=16`) +
  length-dependent **log-scaling** (no RoPE);
- **short convolutions** (`*_sconv`, kernel 4, internal residual) on K, V,
  attention output and MLP output; per-head **QK-norm**; **µP** logit scaling;
- **fused expert weights read natively**: gate/up are **interleaved by row**
  (`2i`=gate, `2i+1`=up), the subtlety that was corrupting the output until fixed;
- MoE router (sigmoid + selection bias, logsigmoid-softmax combine, shared
  experts), GQA with per-layer sliding-window/global attention, tiktoken tokenizer.

Not served yet: the vision/audio towers and the MTP head (text first); the
device-resident CUDA engine.

The full tensor-level decode is in
[INKLING.md](INKLING.md); architecture in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md); on-disk layout in
[docs/MODEL_FORMAT.md](docs/MODEL_FORMAT.md); roadmap in
[docs/ROADMAP.md](docs/ROADMAP.md).

## Notes

- **No conversion, no custom format.** The engine reads native safetensors and
  `config.json` directly; a fused expert tensor (`[256, …]`) is sliced by offset,
  never copied or split. BF16 is dequantized on the fly in the kernels.
- **Zero external C++ dependencies.** The JSON parser, safetensors reader and
  HTTP server are all in-tree, so `setup.sh` really is self-contained.
- **Tuning knobs:** `AGA_RAM_FRACT` (fraction of RAM for the expert cache),
  `AGA_PREFETCH_THREADS` (background pread workers, 0 disables),
  `AGA_PREFILL_CHUNK` (batched-prefill chunk size), `AGA_GPU=0` (disable the GPU
  MoE offload), `AGA_NO_I8ACT` / `AGA_NO_SIMD` (fp32 / scalar dot for A/B),
  `AGA_EXPERT_CACHE` (explicit resident-slice count), `AGA_THREADS`,
  `AGA_LOG_LEVEL=debug`.

## License

MIT. See [LICENSE](LICENSE).
