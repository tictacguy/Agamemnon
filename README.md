![agamemnon](assets/agamemnon.png)

# agamemnon

**Run Inkling — ~975B parameters, ~41B active — on a server you can actually afford.**

---

agamemnon is a purpose-built inference engine for **one** model:
[**Inkling**](https://huggingface.co/thinkingmachines/Inkling). It does a single
thing, and does it as well as it can — take a mixture-of-experts model far too
large to fit in GPU memory and serve it, with an OpenAI-compatible API, on a
workstation-class box (think one 12 GB GPU and a couple hundred GB of RAM)
instead of a rack of accelerators.

The reason this is possible at all is that Inkling is *sparse*. Of its ~975
billion parameters only about **41 billion are active per token** — the router
picks 6 of 256 experts per layer and ignores the rest. So the engine is written
around a simple idea: **you don't need the whole model in fast memory, you need
the experts that this token actually uses.** Everything here follows from that.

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
  agamemnon serves the **text** language model first and skips the rest at
  conversion time.

## How it holds a ~2 TB model on a small box

The experts are stored as individual files and memory-mapped, never loaded up
front. That single decision hands you a working memory hierarchy for free: the
operating system's page cache keeps recently-used experts resident in RAM and
lets the cold ones fall back to SSD, faulting them in only when the router asks
for them. On top of that, agamemnon keeps an explicit least-recently-used working
set, pins the experts the router keeps reaching for, and — while the current
token is still computing — prefetches in the background the experts the next step
is likely to need. On a GPU a third tier sits above these: a VRAM cache of the
hottest experts, dequantized to fp16, backed by the quantized copies in RAM.

Weights are quantized (INT4 by default, so Inkling's ~41B active parameters live
in roughly 20 GB) and dequantized on the fly inside the math kernels, so a cold
expert is never expanded to full precision in memory just to be multiplied once.

The practical upshot: attention, the KV cache and the hot experts stay close to
the compute, the long tail of rarely-used experts stays on disk, and the machine
only ever pays for the sparsity it actually uses.

## Getting it running

**One command does everything.** `setup.sh` is a single self-contained wizard:
it checks your toolchain, builds the engine, detects your hardware (RAM, cores,
GPU), locates Inkling in your HuggingFace cache **or downloads it**, offers to
**quantize the experts to int4** when the model dwarfs your RAM, and finally
prints ready-to-run commands to start the server in each of the three serving
profiles.

```bash
git clone <your-fork-url> agamemnon && cd agamemnon
./setup.sh            # everything: build → detect HW → get model → quantize → serve commands
```

**There is no conversion step** — the engine reads Inkling's native
`config.json` + `*.safetensors` directly and streams the experts from disk.

### Serving profiles

Pick the trade-off you want with `--profile` (the wizard prints all three,
each on its own port so you can run them side by side):

| profile | weights | what it does | when |
|---|---|---|---|
| **`fullspeed`** | int4 | 95% of RAM as expert cache + GPU offload (`AGA_GPU`) + aggressive prefetch | maximum tokens/sec |
| **`balanced`** *(default)* | int4 | int4 experts, 90% RAM cache, GPU if present | best speed at int4 quality |
| **`fullquality`** | bf16 | point at the bf16 checkpoint, no precision loss | maximum quality, slowest |

```bash
# balanced (default) — int4 checkpoint
./build/aga-serve --model models/inkling-int4 --profile balanced   --port 8080
# fullspeed — same int4 checkpoint, all the throughput knobs on
./build/aga-serve --model models/inkling-int4 --profile fullspeed  --port 8081
# fullquality — the original bf16 checkpoint
./build/aga-serve --model /path/to/inkling    --profile fullquality --port 8082
```

### Interactive chat in the terminal

For a quick REPL without an HTTP client, `agamemnon chat` loads the model once
and keeps the conversation's KV cache across turns (only the new turn is
prefilled). It streams the reply live and prints prefill/decode timing and
tokens/sec after every answer:

```bash
./agamemnon chat --profile balanced        # model dir auto-resolved from the profile
# you> Spiegami la relatività in una frase
# bot> …streamed reply…
# --- 14 prompt tok in 0.4s (35 tok/s prefill) | 88 gen tok in 41s (2.1 tok/s) | total 41s ---
```

`/reset` clears the context, `/exit` quits. `agamemnon serve` / `agamemnon setup`
are the other subcommands.

Any OpenAI client works unchanged against any of them:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling","messages":[{"role":"user","content":"Hello"}]}'
```

Streaming (`"stream": true`), `/v1/completions` and `/v1/models` are all there.
A profile is just a bundle of runtime knobs — explicit flags/env
(`AGA_RAM_FRACT`, `AGA_GPU`, `--device`) always override it.

## Trying it without Inkling first

You don't need the real weights to see the machine work. This generates a tiny
random model in the same format and runs it end to end — loading, expert paging,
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

## The CUDA backend

Built with `-DAGA_CUDA=ON`, agamemnon runs the entire forward pass on the GPU:
activations and the KV cache stay on device, expert weights are staged into a
VRAM cache above the RAM/SSD tiers, and the math runs in fp16. Because this repo
can't test GPU code at build time, there is a one-command numerical check you run
on your own GPU host before trusting it:

```bash
./build/aga-run --model models/tiny --self-check   # compares CUDA vs CPU logits
```

## Status

The runtime — expert paging across VRAM/RAM/SSD, quantized kernels, the MoE
router (sigmoid + selection bias + shared experts), GQA with per-layer
sliding-window/global attention, the OpenAI server, CPU and CUDA backends — runs
end to end on the model format. Inkling ships **no modeling code** (no
`modeling_inkling.py`, no reference implementation), so its more unusual pieces
are being **reconstructed from the config and the checkpoint's tensor names**:

- **relative positional attention** (`wr_du` + `rel_logits_proj`, `d_rel=16`) and
  attention **log-scaling** — the current code has RoPE/ALiBi hooks in their place;
- **short convolutions** (`*_sconv`, kernel 4) on the attention input, K, V and
  the MLP input; **QK-norm**; **µP** logit scaling;
- **fused expert weights** split into per-expert files at conversion time;
- the vision/audio towers and MTP head (text is served first).

The full tensor-level decode and what's reconstructed vs. done is in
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
- **Tuning knobs:** `AGA_EXPERT_CACHE` (resident expert slices), `AGA_THREADS`,
  `AGA_LOG_LEVEL=debug`.

## License

MIT — see [LICENSE](LICENSE).
