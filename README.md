<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img alt="Tidal" src="assets/logo.svg" width="300">
  </picture>
</h1>

<p align="center">
  <b>Run mixture-of-experts LLMs that are bigger than your RAM, streaming from the SSD without stalling.</b>
</p>

<p align="center">
  <a href="https://github.com/shree-crypto/Tidal/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/shree-crypto/Tidal/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-blue.svg"></a>
  <img alt="Rust 1.89+" src="https://img.shields.io/badge/rust-1.89%2B-orange.svg">
  <img alt="Linux and Windows" src="https://img.shields.io/badge/platform-Linux%20%7C%20Windows-lightgrey.svg">
  <img alt="Status: research prototype" src="https://img.shields.io/badge/status-research%20prototype-yellow.svg">
</p>

Tidal is a CPU inference engine for mixture-of-experts (MoE) models, written in Rust. It is built
for the case most engines handle badly: **the model is bigger than your RAM**, and you still want a
steady token rate, possibly with several agents sharing the same machine. In a development build it
ran Qwen3-Next-80B (about 46 GB at 4 bits) on a 16.9 GB machine at 5.9 tok/s, against 3.3 for
llama.cpp on the same machine ([below](#models-bigger-than-memory)).

When the model does not fit, the usual choices are to drop to a much smaller quant (fast, but
quality falls) or to page weights from the SSD (good quality, but every token waits on the disk).
Tidal takes a middle path:

- **A 2-bit base copy of every expert stays in RAM**, so any expert the router picks can run now.
- **The extra 2 bits that make an expert exact 4-bit live on the SSD.** Tidal reads them under a
  per-token byte budget, one layer ahead of time. If a read is late, the expert runs on its base
  copy instead of waiting.
- **When an agent pauses** (a tool call, a user turn), most of its KV memory is lent to the expert
  cache and given back when it resumes.
- **Agents with the same system prompt share its KV blocks** (in `tidal bench --prefix-cache on`).

## Results

All numbers are measured on 4-core Linux cloud VMs (Intel Xeon), 4 threads, unless a row says
otherwise. Perplexity is lower-is-better. Raw files and methods: [docs/RESULTS.md](docs/RESULTS.md).
Losses are listed too; Tidal is not faster everywhere.

### Models bigger than memory

Two Qwen3 mixtures on a cloud machine with 16.9 GB of memory, 4 threads, December 23: 128-token
prompts, 64 tokens written, medians of the warm requests. A memory limit counts the model file's
page cache. Perplexity on WikiText-2 (1,024 tokens for the 80B, 2,048 for the 30B). Raw files and
methods: [docs/RESULTS.md](docs/RESULTS.md#models-bigger-than-memory-december-23-development-build).

**Qwen3-Next-80B-A3B-Instruct** (Tidal's pack 45.6 GB, llama.cpp's Q4_K_M 48.5 GB). **Development
build:** this needs GGUF model support that is not in the downloads yet, so a current build cannot
run it. Tidal ran first, then llama.cpp (disk space), so these are not alternating rounds; the 12 and
8 GB columns are one round of two warm requests.

| Writing tok/s | 16.9 GB | 12 GB | 8 GB | Perplexity |
|---|---:|---:|---:|---:|
| **Tidal, exact 4-bit** | **5.9** | **5.5** | **4.8** | 3.87 |
| Tidal, 4-bit within a per-token SSD budget | 8.1 | 7.4 | 6.7 | 4.14 |
| Tidal, 2-bit only | 10.0 | | | 5.44 |
| llama.cpp Q4_K_M, `--no-repack` | 3.3 | 3.0 | 2.6 | 3.77 |
| llama.cpp Q2_K (29.2 GB, does not fit either) | 6.1 | 5.0 | 3.8 | 5.00 |

**Qwen3-30B-A3B** (Tidal's pack 17.4 GB, Q4_K_M 18.6 GB, Q2_K 11.3 GB). Current `main`, with
`--base ssd` where the limit needs it. Engines took turns, 3 rounds (2 without a limit).

| Writing tok/s | no limit | 12 GB | 6 GB | Perplexity |
|---|---:|---:|---:|---:|
| **Tidal, exact 4-bit** | **13.5** | 8.1-8.3 | **6.4** | 9.13 |
| Tidal, 4-bit within a per-token SSD budget | | 14.0 | 9.2 | 9.96 |
| llama.cpp Q4_K_M (best of its two settings) | 7.9 | 6.0 | 3.0 | 8.75 |
| llama.cpp Q2_K (best of its two settings) | 12.0 | **9.5** | 4.8 | 9.52 |

On the 80B, Tidal's exact 4-bit writes about 1.8x as fast as llama.cpp's Q4_K_M at every limit, at
3% higher perplexity, and its budgeted mode beats llama.cpp's Q2_K on both speed and text. This is
for models that do not fit in memory, on one machine.

**Where llama.cpp wins:** on the 30B at 12 GB, its Q2_K file fits in memory and writes faster than
Tidal's exact 4-bit (9.5 against 8.1-8.3 tok/s) and reads prompts faster (61 against 41 tok/s).
Tidal's budgeted mode is faster there (14.0) but its text is worse than Q2_K's (9.96 against 9.52).
llama.cpp's 4-bit text is better on both models. Part of Tidal's lead is its faster kernels rather
than paging, and llama.cpp's default setting (weight repacking) does not load the 80B here at all.

**Bienenelfe-Mini (11.9B mixture), 5 GB of memory** (December 23, development build, 3 rounds):
Tidal wrote 19.7 to 25.0 tok/s, llama.cpp's Q4_K_M 2.7 to 8.2. But Tidal mixed 2-bit and 4-bit
experts to fit, so its perplexity was 15.54 against 12.84 for llama.cpp: faster, with worse text.

**OLMoE-1B-7B (4.2 GB at 4 bits), process capped at 3.2 GB** (memory cgroup; file pages evicted
before each run; December 22, commit d0b18f2; two alternating rounds):

| Engine and setting | Decode tok/s | Perplexity |
|---|---:|---:|
| llama.cpp Q4_K_M (mmap, weight repacking off, pages from the SSD) | 18.7, 19.2 | 6.91 |
| llama.cpp Q2_K | 31.8, 31.0 | 8.79 |
| Tidal, top 4 experts refined, 500 MB cache | 19.3, 18.4 | 7.28, 7.35 |

Tidal's speed is from a 256-token `tidal run`; its perplexity run, same settings, decoded at 16.6
and 17.9 tok/s.

**In that run Tidal was not faster than llama.cpp when the model does not fit.** Both ran at
about 18 to 19 tok/s under the cap, and llama.cpp's Q4_K_M has about 5% lower perplexity. Tidal
gives about 17% lower perplexity than Q2_K, which is about 1.7x faster. At tighter caps (single
runs, 128 tokens) llama.cpp gave 18.5 tok/s at 2.8 GB and 15.9 at 2.5 GB; Tidal gave 18.8 at
2.8 GB (300 MB cache) and 20.3 at 2.6 GB (150 MB cache, quality not measured).

**With the faster kernels below** (later the same day, another VM of the same kind, same cap and
settings, three alternating rounds of 128 tokens): Tidal 23.0 to 24.2 tok/s at perplexity 7.30 to
7.37, the build before them 14.1 to 16.2, llama.cpp Q4_K_M 14.3 to 16.1. So on that VM Tidal was
about 1.5x faster, at about 6% higher perplexity
([details](docs/RESULTS.md#in-ram-speed-december-22-ahead-of-llamacpp)).

An earlier comparison (December 21) showed llama.cpp at 9.1 tok/s under this cap. We could not
reproduce it: with weight repacking on (llama.cpp's default), llama.cpp now runs out of memory
under the cap, and with it off it runs at 18 to 19 tok/s. Cloud disks may page faster than a
laptop's NVMe, so laptop numbers may differ; they are not measured yet.

**Other measured effects**

| What | Result |
|---|---|
| SSD traffic vs exact 4-bit streaming (200 MB cache, top 2 refined) | 18 MB per token instead of 201 MB; 17.7 tok/s instead of 7.1 |
| 4 agents with the same 340-token system prompt (shared-prefix KV) | prefill 2.9x faster (39.7 s to 13.8 s), KV memory 84 MB to 53 MB, identical outputs |
| Memory lending, 4 agents with tool-call pauses, top 2 refined | share of top experts that ran refined: 72% to 81% |
| Rate control (`--rate-reservoir 3`), top 2, 300 MB cache, equal SSD bytes | perplexity 8.46 to 8.00 at about 12 MB/token; 7.97 at 23.6 MB/token to 7.84 at 21.8 MB/token |
| Parity with Hugging Face transformers (OLMoE, exact 4-bit) | same next token on 43 of 43 positions |

**New options, off by default and not yet measured on a laptop** (cloud numbers in
[docs/RESULTS.md](docs/RESULTS.md)):

- `--draft N`: guess the next tokens from text that repeats, such as tool calls, and check up to N
  at once; same text, 14-27% faster on the task benchmark's tool calls.
- `--max-experts N`: run only the router's top N experts per token; faster, with lower quality
  (6 of 8 experts: +19% speed, +3.6% perplexity).
- `serve --trim-to 0.6`: when a long chat fills the context, drop its oldest turns down to 60% and
  keep that cut, so replies start sooner.

### When the whole model fits in RAM

(December 22, same kind of VM, exact 4-bit against Q4_K_M, medians of
three alternating rounds, tok/s):

| Model | Work | Tidal before | Tidal now | llama.cpp |
|---|---|---:|---:|---:|
| TinyMixtral-4x248M | Prompt | 141 | 740 | 266 |
|  | Decode | 34.9 | 121 | 75.8 |
|  | Prompt, 4 agents | 146 | 844 | 323 |
|  | Decode, 4 agents | 72.3 | 231 | 123 |
| OLMoE-1B-7B | Prompt | 53.1 | 187 | 80.1 |
|  | Decode | 20.1 | 35.9 | 24.1 |
|  | Prompt, 4 agents | 58.1 | 229 | 80.2 |
|  | Decode, 4 agents | 30.8 | 68.3 | 35.0 |

llama.cpp was built for the CPU's AVX-512 VNNI. These are cloud numbers; the gap on a laptop is
not measured yet. What changed is in
[docs/DESIGN.md](docs/DESIGN.md#speed-against-llamacpp-when-everything-fits-in-ram).

**Where Tidal loses or is unproven**

- Text quality: on two Qwen3 mixtures Tidal's 4-bit text is 13% to 18% worse by perplexity than
  llama.cpp's Q4_K_M (OLMoE 1%). Its 2-bit-only mode is much worse on them.
- Ordinary (dense) models through the unreleased GGUF support: reading prompts was slower than
  llama.cpp on 5 of 11 models.
- GPU, NPU and laptop numbers for the current build are not published yet.


## Download

[Latest build](https://github.com/shree-crypto/Tidal/releases/tag/latest-build): Windows and Linux
programs built by GitHub from every change to `main`, so you don't need Rust or a compiler.

- `tidal-pc-kit-windows.zip`: `tidal.exe` with the [PC kit](tools/laptop-kit), a one-command benchmark.
- `tidal-windows-x86_64.exe`, `tidal-linux-x86_64`: only the program. On Linux, run `chmod +x` on it
  and install `libvulkan1`.

`tidal --version` tells builds apart: `0.1.0-dev.80+1a2b3c4` is the 80th commit on `main`, `1a2b3c4`,
on the way to 0.1.0. The programs are unsigned, so Windows may warn before running them.

## Quick start

To build it yourself, you need:

- Rust 1.89 or newer ([rustup](https://rustup.rs)).
- A C compiler, because the vendored ggml kernels are compiled at build time: gcc or clang on
  Linux, the Visual Studio Build Tools (MSVC) on Windows.
- A Hugging Face MoE checkpoint (OLMoE or Qwen3-MoE) and the `hf` command
  (`pip install -U huggingface_hub`).
- Disk space for the checkpoint (about 14 GB for OLMoE-1B-7B in bf16) plus the pack (about 4 GB).

```sh
git clone https://github.com/shree-crypto/Tidal && cd Tidal
cargo build --release

# get a model, for example OLMoE-1B-7B
hf download allenai/OLMoE-1B-7B-0924 --local-dir OLMoE-1B-7B-0924

# pack it into Tidal's layout: 2-bit base planes, 2-bit refinement planes, 4-bit dense weights
./target/release/tidal pack --src OLMoE-1B-7B-0924 --out olmoe.tidal --dense q4k

# score each expert's base-plane error (seconds; decode uses it to pick which experts to refine)
./target/release/tidal profile --pack olmoe.tidal

# generate
./target/release/tidal run --pack olmoe.tidal --prompt "The capital of France is" --n 32 \
    --mode tidal --refine-top 4 --budget-mb 50 --cache-mb 500
```

Other commands:

| Command | What it does |
|---|---|
| `tidal pack` | convert a Hugging Face checkpoint into a pack (`--dense`, `--quant`) |
| `tidal profile` | score every expert's base-plane error into `profile.bin` (after PagedMoE) |
| `tidal run` | generate text for one prompt |
| `tidal bench` | several agents with pauses, memory lending, batching and shared prompts |
| `tidal serve` | local HTTP server: llama.cpp-style `/completion` and OpenAI-style `/v1/chat/completions`, streaming; see [docs/SERVER.md](docs/SERVER.md) |
| `tidal ppl` | perplexity on a text file through the real decode path |
| `tidal tasks` | tool-call tasks: 2-bit, 4-bit and selective escalation on failed checks (`tools/tasks/score.py` scores them) |
| `tidal gen` | greedy completions of a prompt file with timings, for task benchmarks |
| `tidal logits` | dump logits for parity checks |
| `tidal info`, `tidal devices` | pack details, accelerator plugins |
| `tidal help` | every option |

A one-command Windows benchmark against llama.cpp is in [tools/laptop-kit](tools/laptop-kit).

## Building from source

```sh
cargo build --release                      # target/release/tidal (tidal.exe on Windows)
cargo test --release --workspace           # unit, end-to-end and doc tests
TIDAL_NO_SIMD=1 cargo test --release --workspace   # same tests on the portable kernels
cargo doc --no-deps -p tidal-core --open   # API docs for the library
```

- **Linux and Windows (MSVC):** CI builds and tests both on every push. The downloads
  are built the same way, and tidal.exe is started on a clean Windows machine before it is
  published. Nobody has measured Tidal on a Windows machine yet.
- **Windows from Linux:** `.cargo/config.toml` sets the MinGW linker, so
  `cargo build --release --target x86_64-pc-windows-gnu` works once `x86_64-w64-mingw32-gcc` and
  that Rust target are installed.
- **GPU:** `cargo build --release -p tidal-cli --features vulkan` (llama.cpp's ggml Vulkan code;
  needs the Vulkan headers), `--features cuda` (CUDA toolkit), or `--features gpu` (Tidal's own
  wgpu shaders, no SDK), then `--gpu on`. Release binaries include Vulkan and wgpu. Checked on a
  software Vulkan driver only.
- **Optional features (Linux only, untested on real hardware):** `--features pjrt` for TPU and
  Trainium/Inferentia through PJRT plugins, `--features hf3fs` for DeepSeek 3FS reads. Build them
  with `cargo build --release -p tidal-cli --features pjrt,hf3fs`.
- **Environment variables:** `TIDAL_NO_SIMD=1` forces the portable kernels, `TIDAL_NO_AVX512=1`
  and `TIDAL_NO_VNNI=1` turn off those instructions, `TIDAL_NO_PANELS=1` the interleaved layout, `TIDAL_IO=direct` uses Tidal's own SSD reader instead of seismic-io, and
  `TIDAL_IO=3fs` selects the 3FS reader (`hf3fs` builds only).

## How it works

```mermaid
flowchart LR
    subgraph RAM
        B[2-bit base planes<br/>every expert]
        C[Refinement cache<br/>LRU]
        D[Dense weights<br/>attention, embeddings]
        K[KV cache, 8-bit keys, 4-bit values<br/>shared prompt blocks]
    end
    S[(SSD<br/>2-bit refinement planes)]
    R[Router, layer L] --> P{Top experts<br/>refined in cache?}
    P -- yes --> X[Run exact 4-bit]
    P -- no --> Y[Run on base now]
    Y --> Q[Queue SSD read<br/>within per-token budget]
    L[Look-ahead router<br/>layer L+1] --> Q
    Q --> S --> C
    A[Agent pauses] -- lends 75% of its KV memory --> C
```

Each expert is stored as two 2-bit planes. The base plane alone gives an approximate weight; base
plus refinement gives the exact 4-bit value, so nothing is stored twice. For every token and layer,
the router's top experts run refined when their refinement plane is already in RAM. Missing planes
are queued as reads, and the next layer's experts are predicted early so their reads can start in
time. Reads use [magnitude](https://github.com/magnitudedev/magnitude)'s `seismic-io` engine:
io_uring with `O_DIRECT` on Linux, unbuffered overlapped reads on Windows. Kernels are AVX2,
AVX-VNNI and AVX-512 VNNI with a portable fallback, and dense weights can use llama.cpp's ggml Q4_K kernels.

Details: [docs/DESIGN.md](docs/DESIGN.md).

## What is new and what is not

Precision-tiered expert offloading is published work (StrataFlux, RapidMoE, APRO-MoE, PagedMoE), and
predicting the next layer's experts is known as pre-gating. Shared-prefix KV caching follows vLLM.
Tidal implements these together in one engine. As far as we found, **lending paused agents' KV
memory to the expert cache** is new. Tidal has not yet been benchmarked against StrataFlux or
RapidMoE.

Six more techniques that build on named prior work are in, behind flags and off by default:
agent priority for the SSD budget (`bench --priority on`), tail prefill (`--prefill tail:N`),
prefill forecast (`--forecast-slots`), resume-time restore (`bench --restore on`), a power- and
heat-aware budget (`--power-aware on`, untested on a laptop) and a sensitivity floor
(`--floor-mb`). Agent priority read 22–28% less from the SSD at the same mean perplexity;
the others helped little or only in one setting. See
[docs/RESULTS.md](docs/RESULTS.md#six-techniques-december-22).

## Status and limitations

Tidal is a research prototype (v0.1, December 2026). Be aware that:

- All results come from one cloud VM. No laptop NVMe or Windows measurements yet; the Windows
  build compiles and passes its tests in CI.
- Tested models: OLMoE-1B-7B, a tiny random Qwen3-MoE (40 of 40 positions match
  transformers), and Mixtral on a tiny random checkpoint (40 of 40) and two small trained ones
  (92–98% of positions, the misses mostly near-ties; see
  [docs/RESULTS.md](docs/RESULTS.md#parity-with-hugging-face-transformers)). Mixtral-8x7B itself and
  any model larger than 7B have not been run yet.
- Quality is measured as perplexity only, not yet on task benchmarks.
- GPU (`--features vulkan`, `cuda` or `gpu`, then `--gpu on`): experts run on llama.cpp's Vulkan
  or CUDA code, or on Tidal's wgpu shaders. Both match the CPU on OLMoE but have only run on a
  software Vulkan driver, so speed on a real GPU is unknown; CUDA has only been compiled. [docs/HARDWARE.md](docs/HARDWARE.md) has the details.
- NPU (`--features npu`, then `--npu on`; AMD XDNA 2 on Windows): the busiest experts of a prompt run
  there. Checked only against an emulated NPU so far, so its speed is unknown. The TPU
  and Trainium/Inferentia path (`--features pjrt`) and the DeepSeek 3FS reader
  (`--features hf3fs`) build in CI on Linux but have never run on that hardware.
- Model requirements: hidden size and expert size are multiples of 64, head size a multiple of 32,
  standard RoPE.

Measurements on your own machine are the most useful contribution right now. Please open an issue
with the `tools/laptop-kit` output.

## Repository layout

| Path | What it is |
|---|---|
| `crates/tidal-core` | The library: pack format, SIMD kernels, SSD expert store, KV cache, forward pass, multi-agent scheduler |
| `crates/tidal-cli` | The `tidal` command |
| `tools/parity` | Parity checks against Hugging Face transformers |
| `tools/laptop-kit` | One-command Windows benchmark against llama.cpp |
| `tools/stages` | Two-stage parity, latency and recovery drills over loopback ([docs/STAGES.md](docs/STAGES.md)); fleet simulation ([docs/FLEET.md](docs/FLEET.md)) |
| `docs/` | Design notes and full results; raw result files in `docs/results/` |
| `vendor/` | Third-party code, see below |

## Credits and licenses

Tidal is AGPL-3.0-only ([LICENSE](LICENSE)). Third-party code and ideas, with their licenses, are
listed in [NOTICE](NOTICE):

- `vendor/magnitude`: [magnitude](https://github.com/magnitudedev/magnitude)'s `seismic-io` SSD
  read engine and thread crate, Apache-2.0.
- `vendor/ggml`: [llama.cpp](https://github.com/ggml-org/llama.cpp)'s ggml quantization kernels
  (Q8_0, Q4_K, Q6_K), MIT.
- `vendor/pjrt`: the [OpenXLA](https://github.com/openxla/xla) PJRT C API header, Apache-2.0.
- `vendor/3fs`: the [DeepSeek 3FS](https://github.com/deepseek-ai/3FS) USRBIO header, MIT.
- Shared-prefix KV blocks follow [vLLM](https://github.com/vllm-project/vllm)'s design,
  Apache-2.0.
- `tidal serve` speaks [llama.cpp](https://github.com/ggml-org/llama.cpp)'s server format for
  `/completion` and `/health` and OpenAI's chat completions format, and renders chat templates
  as Hugging Face transformers does, with [minijinja](https://github.com/mitsuhiko/minijinja)
  (Apache-2.0). APIs only; no code is copied.

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). A speed claim needs
the command, the machine and alternating runs against a baseline. If Tidal is useful to you, a star
helps others find it.
