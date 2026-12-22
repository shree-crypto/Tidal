# Tidal

**Run mixture-of-experts models on a laptop whose RAM is smaller than the model, without waiting on
the SSD.**

Tidal is a CPU inference engine in Rust for Windows and Linux. It stores every expert as two 2-bit
planes. The **base plane** of every expert stays in RAM, so any expert can always run. The
**refinement plane** lives on the SSD and is read under a per-token byte budget; when it is not in
RAM in time, the expert runs on its base plane instead of stalling. When an agent pauses (for
example during a tool call), its KV memory is lent to the refinement cache.

> Status: research prototype (v0.1, December 2026). Tested on OLMoE-1B-7B and a tiny Qwen3-MoE
> against Hugging Face transformers. Measured on a 4-core Linux cloud VM. The Windows build is
> compiled and tested in CI, but not yet measured on real Windows hardware.

## Quick start

```sh
cargo build --release
# pack a Hugging Face checkpoint (OLMoE or Qwen3-MoE) into the Tidal layout
./target/release/tidal pack --src path/to/OLMoE-1B-7B-0924 --out olmoe.tidal --dense q4k --quant search
# generate
./target/release/tidal run --pack olmoe.tidal --prompt "The capital of France is" --n 32 \
    --mode tidal --refine-top 4 --budget-mb 50 --cache-mb 400
```

Other commands: `tidal ppl` (perplexity), `tidal bench` (several agents, pauses, lending, batching,
shared prefixes), `tidal logits` (for parity checks), `tidal info`, `tidal devices`.
`tidal help` lists every option.

Optional features (Linux): `--features pjrt` runs dense matmuls on a TPU or Trainium/Inferentia
through a PJRT plugin; `--features hf3fs` reads packs from a DeepSeek 3FS cluster. Both build in CI
and are untested on real hardware. See [docs/HARDWARE.md](docs/HARDWARE.md).

Windows: build with `cargo build --release` (MSVC or GNU toolchain), or cross-compile from Linux with
`cargo build --release --target x86_64-pc-windows-gnu`. The one-command Windows benchmark is in
[`tools/laptop-kit`](tools/laptop-kit).

## How it compares (OLMoE-1B-7B, 4 threads, same 4-core VM, December 21 2026)

Speeds are medians of alternating runs; quality is perplexity on the same 1,280 WikiText-2 tokens,
scored the way `llama-perplexity` scores them (lower is better).

| Setting | Decode tok/s | Perplexity |
|---|---:|---:|
| **Whole model fits in RAM** | | |
| llama.cpp Q4_K_M, 1 agent | 23.9 | 7.23 |
| Tidal exact 4-bit, 1 agent | 16.1 | 7.50 |
| llama.cpp Q4_K_M, 4 agents batched (total) | 37.8 | |
| Tidal exact 4-bit, 4 agents batched (total) | 27.3 | |
| **Process limited to 3.2 GB of RAM (model is 4.2 GB)** | | |
| llama.cpp Q4_K_M, pages from the SSD | 9.5 | 7.23 |
| llama.cpp Q2_K (fits) | 24.1 | 9.33 |
| **Tidal, top 4 experts refined, 500 MB cache** | **16.4** | **7.85** |
| Tidal, top 2 refined, 500 MB cache | 16.4 | 8.32 |

* In RAM, llama.cpp is about 1.5x faster than Tidal.
* When the model does not fit, Tidal is about 1.7x faster than llama.cpp's Q4_K_M at 8% higher
  perplexity, and gives 16% lower perplexity than Q2_K at about two thirds of its speed.
* Several agents with the same system prompt: shared-prefix KV caching makes prefill 2.9x faster
  and cuts KV memory from 84 to 53 MB for 4 agents, with identical outputs.
* Tidal is not 10x faster than llama.cpp anywhere we measured. Details in
  [docs/RESULTS.md](docs/RESULTS.md).

## What is new and what is not

Precision-tiered expert offloading is published work (StrataFlux, RapidMoE, APRO-MoE), and
predicting the next layer's experts is pre-gating. Tidal implements those. As far as we found, it
is the first to lend paused agents' KV memory to the expert cache. See
[docs/DESIGN.md](docs/DESIGN.md) and [NOTICE](NOTICE).

## Repository layout

| Path | What it is |
|---|---|
| `crates/tidal-core` | The library: formats, SIMD kernels, SSD expert store, KV cache, forward pass, multi-agent scheduler |
| `crates/tidal-cli` | The `tidal` command |
| `vendor/magnitude` | magnitude's SSD read engine (`seismic-io`) and thread crate, Apache-2.0, unchanged code |
| `vendor/ggml` | llama.cpp's ggml quantization kernels (Q8_0, Q4_K, Q6_K), MIT, unchanged |
| `vendor/pjrt`, `vendor/3fs` | OpenXLA PJRT C API header (Apache-2.0) and DeepSeek 3FS USRBIO header (MIT) |
| `tools/parity` | Parity checks against Hugging Face transformers |
| `tools/laptop-kit` | One-command Windows benchmark against llama.cpp |
| `tools/aws` | Optional runner for cloud tests (not needed) |
| `docs/` | Design notes and full results, raw result files in `docs/results/` |

## Supported models

| Family | Status |
|---|---|
| OLMoE (`olmoe`) | Tested: same next-token picks as transformers on 43 of 43 positions |
| Qwen3-MoE (`qwen3_moe`) | Tested on a tiny random model: 40 of 40 positions |
| Mixtral (`mixtral`) | Implemented, untested |

Requirements: hidden size and expert intermediate size are multiples of 64, head size is a multiple
of 32, standard RoPE.

## License

AGPL-3.0-only. See [LICENSE](LICENSE). Code under `vendor/magnitude` is Apache-2.0 (see
[NOTICE](NOTICE)). Contributions: [CONTRIBUTING.md](CONTRIBUTING.md).
