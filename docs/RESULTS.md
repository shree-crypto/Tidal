# Results

All numbers are **measured** on a 4 vCPU Intel Xeon cloud VM (2.1 GHz, AVX2, AVX-VNNI, Linux),
cloud block storage with direct I/O on, December 21 2026. This VM's speed drifts by about 10%
between runs, so speed comparisons use alternating runs and medians. No laptop or Windows
measurements yet. Raw files are in [results/](results/); [results/README.md](results/README.md)
says which file backs which table. A few numbers have no raw file because the output was not
saved; they are marked as such below.

Model: OLMoE-1B-7B-0924 (16 layers, 64 experts, top-8). Base planes 2.01 GB, refinement planes
1.61 GB, dense weights 0.96 GB (bf16) / 0.50 GB (Q8) / 0.28 GB (nested 4-bit).

## Parity with Hugging Face transformers

`tools/parity/reference.py` runs transformers' own `OlmoeDecoderLayer` with the expert weights
quantized the same way. 43 positions, f32 KV unless noted. Raw: [results/parity.txt](results/parity.txt)
(except the Qwen3-MoE row, whose output was not saved).

| Comparison | Same top-1 | KL (last position) |
|---|---:|---:|
| Tidal exact 4-bit vs reference exact 4-bit | 43/43 | 0.0002 |
| Tidal base planes vs reference base planes | 42/43 | 0.00015 |
| Tidal token-by-token decode vs Tidal prefill | identical | |
| Tidal with Q8 dense vs reference | 42/43 | 0.0001 |
| Tidal with 4-bit KV vs reference (f32 KV) | 40/43 | 0.005 |
| Tiny random Qwen3-MoE, exact 4-bit and base | 40/40 each | 0.00004 |
| For scale: reference exact 4-bit vs original bf16 | 40/43 | 0.014 |
| For scale: reference base planes vs original bf16 | 33/43 | 0.13 |

## Quality (WikiText-2 test, 1,792 scored tokens, context 512, 4-bit KV unless noted)

Each token is scored through the decode path, so the budget and cache rules apply as in real use.
Raw: [ppl.jsonl](results/ppl.jsonl), [ppl2.jsonl](results/ppl2.jsonl) (unlimited-cache ceilings and
top-4 rows) and [ppl3.jsonl](results/ppl3.jsonl) (Q8 and 4-bit dense rows).

| Setting | Perplexity | Change vs exact | Top uses refined |
|---|---:|---:|---:|
| Exact 4-bit, f32 KV | 8.30 | -1% | 100% |
| Exact 4-bit (bf16 dense) | 8.42 | 0 | 100% |
| Exact 4-bit, Q8 dense | 8.40 | 0 | 100% |
| Exact 4-bit, 4-bit dense | 8.52 | +1% | 100% |
| Refine top-4, unlimited cache (ceiling) | 8.81 | +5% | 100% |
| Refine top-4, 400 MB cache, 50 MB/token | 9.34 | +11% | 79% |
| Refine top-4, same, 4-bit dense | 9.63 | +14% | 78% |
| Refine top-2, unlimited cache (ceiling) | 9.70 | +15% | 100% |
| Refine top-2, 400 MB, 25 MB/token | 10.16 | +21% | 79% |
| Refine top-2, 200 MB, 25 MB/token | 10.94 | +30% | 61% |
| same, lookahead off | 11.29 | +34% | 39% |
| Refine top-2, 200 MB, 6 MB/token | 12.47 | +48% | 32% |
| Base planes only | 13.27 | +58% | 0% |

The Phase 2b estimate (about 94% of full quality on HellaSwag) was optimistic: on perplexity,
refining only 2 of 8 experts leaves a 15% gap even with every refinement in RAM. Refining 4 of 8
gets within 5%. Not yet checked against the 88% quality bar on a task benchmark.

## Speed, Tidal vs llama.cpp, same VM, 4 threads

Alternating runs, three rounds, medians ([raw](results/ab_tidal_vs_llamacpp.txt)). llama.cpp
commit 927f2a2 built from source, allenai's Q4_K_M GGUF.

| Setting | Decode tok/s |
|---|---:|
| llama.cpp Q4_K_M, 1 agent | 24.4 |
| llama.cpp Q4_K_M, 4 agents batched, total | 38.1 |
| Tidal exact 4-bit, all planes in RAM, 1 agent | 16.2 |
| Tidal exact 4-bit, 4 agents batched, total | 23.0 |
| Tidal, 200 MB cache, 25 MB/token, top-2 | 17.7 (18 MB SSD/token) |
| Tidal exact 4-bit, 200 MB cache, waits on SSD | 7.1 (201 MB SSD/token) |

Before the optimization round the gap at one agent was about 2.4x (10.5 vs 25.6 tok/s, llama.cpp
from [llama_bench.txt](results/llama_bench.txt)); after, about 1.5x. Changes, each measured in
isolation on this VM. These were single runs whose raw output was not saved, so treat them as
approximate:

| Change | Source of the idea | Decode tok/s (1 agent, all in RAM) |
|---|---|---|
| Starting point (bf16 dense, 1-row AVX2 kernels) | | 10.5 |
| Q8 dense weights | llama.cpp | 11.7 |
| 4-row kernels with F16C scales | llama.cpp's row-interleaved repacks | 17.0 |
| AVX-VNNI `vpdpbusd` | llama.cpp | +6% |
| Vectorized per-group scales in the VNNI kernel | | about 20 (when llama.cpp measured 29) |
| Batched decode of 4 agents | vLLM / llama.cpp server continuous batching | 17.4 -> 25.8 total, same tokens |
| magnitude's seismic-io read engine instead of Tidal's reader | magnitude (code) | no measurable change on this cloud disk (7.5 vs 7.2 tok/s when waiting on SSD; 18.4 vs 18.9 in Tidal mode) |

## Memory lending, 4 agents with tool-call pauses

Budget 3.85 GB (refinement cache 366 MB with all agents active), 48 tokens per agent, pauses of
12 steps every 12 tokens, Q8 dense. Raw: the last four lines of
[bench_v2.jsonl](results/bench_v2.jsonl).

| Refine top | Lending | Average cache | Top uses refined | SSD MB/token |
|---:|---|---:|---:|---:|
| 2 | off | 366 MB | 72.2% | 21.6 |
| 2 | on | 512 MB | 81.0% | 19.1 |
| 4 | off | 366 MB | 50.3% | 23.4 |
| 4 | on | 512 MB | 64.1% | 23.2 |

## Round 3 (December 21): llama.cpp kernels, prefix caching, searched scales

Raw files: `docs/results/{new_round.jsonl,qsearch.jsonl,ab2.txt,cg2.txt,ppl_llstyle.jsonl}`.
Perplexity here uses the first 12,000 characters of WikiText-2 test (2,669 tokens), context 512,
scoring the second half of each window (1,280 tokens), which matches `llama-perplexity`.

| Engine and setting | Perplexity |
|---|---:|
| llama.cpp Q4_K_M | 7.23 |
| llama.cpp Q2_K | 9.33 |
| Tidal exact 4-bit, Q8 dense (min/max scales) | 7.29 |
| Tidal exact 4-bit, ggml Q4_K dense | 7.42 |
| Tidal exact 4-bit, Q4_K dense, searched scales | 7.50 |
| Tidal top-4 refined, 500 MB cache, 50 MB/token (searched) | 7.85 (raw output not saved) |
| Tidal top-2 refined, 500 MB cache, 25 MB/token (searched) | 8.32 (raw output not saved) |
| Tidal top-2, 300 MB cache: min/max scales → searched | 8.97 → 8.51 |
| Tidal base planes only: min/max → searched | 10.71 → 10.18 |

Searched scales (`--quant search`) pick each group's scale and min to lower the error of the 4-bit
and the 2-bit base reconstructions together. The base gets 5% better, exact 4-bit 1% worse.

Dense weights in llama.cpp's Q4_K format, multiplied with ggml's kernels, raise single-agent
decode from 13.9 to 16.9 tok/s (medians of 3, alternating; last six lines of
[new_round.jsonl](results/new_round.jsonl)) over Tidal's own Q8 dense path, for +1.8% perplexity.

With that pack (Q4_K dense, searched scales), the in-RAM comparison against llama.cpp Q4_K_M,
alternating runs, medians of 3 (first twelve lines of [ab2.txt](results/ab2.txt)):

| Setting | Tidal tok/s | llama.cpp tok/s |
|---|---:|---:|
| 1 agent | 16.1 | 23.9 |
| 4 agents batched, total | 27.3 | 37.8 |

Shared-prefix KV caching (vLLM's design, raw: first three lines of
[new_round.jsonl](results/new_round.jsonl)), 4 agents with the same 340-token system prompt, exact
4-bit, batched decode: prefill 39.7 s → 13.8 s (1,008 of 1,489 prompt tokens reused), private KV
84 MB → 29 MB plus 24 MB shared, identical output tokens. With 8 agents, 2,352 of 2,984 prompt
tokens were reused.

Bigger than RAM, process in a 3.2 GB memory cgroup, file pages evicted before each run
(median of 2, raw: [cg2.txt](results/cg2.txt)):

| Setting | tok/s | SSD MB/token |
|---|---:|---:|
| llama.cpp Q4_K_M (mmap, pages from SSD) | 9.1 | |
| llama.cpp Q2_K | 23.2 | |
| Tidal top-4, 500 MB cache, 50 MB/token | 16.2 | 14.6 |
| Tidal top-2, 500 MB cache, 25 MB/token | 16.2 | 16.9 |

An earlier run of this test gave llama.cpp Q4_K_M 22.8 tok/s because the GGUF's pages were already
cached and charged to the parent cgroup; those numbers are discarded (they are the `cg-` lines in
[ab2.txt](results/ab2.txt)).

## APRO-MoE techniques (December 22)

From APRO-MoE (arXiv 2612.16084), implemented from the paper. OLMoE-1B-7B, `olmoe-q4k-s` pack,
4 threads, same VM. Perplexity on the round-3 text (1,280 scored tokens), Tidal mode.
Raw files: `docs/results/apro_v1.jsonl`, `apro_v2.jsonl`, `apro_token_reuse.txt`.

| Cache policy, cache, refined | Perplexity | Decode SSD MB/token |
|---|---:|---:|
| recency (LRU, default), 300 MB, top-2 | **8.49** | 22.0 |
| gate mass, 300 MB, top-2 | 8.74 | 22.7 |
| gate mass + hot-set reads, 300 MB, top-2 | 8.81 | 23.4 |
| APRO strict admission, 300 MB, top-2 | 8.94 | 1.1 |
| recency, 500 MB, top-2 | **8.36** | 18.1 |
| gate mass + hot-set reads, 500 MB, top-2 | 8.59 | 21.8 |
| recency, 500 MB, top-4 | **7.84** | 38.7 |
| gate mass + hot-set reads, 500 MB, top-4 | 8.10 | 46.7 |

Half-lives of 128 to 4,096 tokens gave 8.76 to 9.02; none beat recency.

Non-waiting prefill (`--prefill decode`), 4 agents, 101 prompt tokens, 300 MB cache, page cache
dropped before each run (2 runs each):

| Prefill | Prefill time | Prefill SSD MB | Perplexity (300 MB, top-2) |
|---|---:|---:|---:|
| exact, waits (default) | 4.8 s | 5,002 | 8.49 |
| non-waiting | 2.0 s | 94 | 9.29 |

Token-pair kernel, one 1024x2048 expert matrix, exact 4-bit, single thread, medians of 6
alternating runs: 1.11x faster per token at 2 and 8 tokens, 1.18x at 32. One token is unchanged.

## GPU experts (December 22, software Vulkan only)

Experts on the GPU through wgpu (`--features gpu`, `--gpu on`), run here on Mesa's lavapipe, a
Vulkan driver that runs on the CPU. These rows check correctness; the speed is not a GPU's.

| OLMoE, 43 positions vs transformers (exact 4-bit, f32 KV) | top-1 agree | KL |
|---|---|---|
| CPU experts (int8 activations) | 0.977 | 2.7e-4 |
| GPU experts (f32 activations) | 1.000 | 9.7e-5 |

Tidal mode (cache 300 MB, 25 MB/token, 128 tokens of WikiText-2, context 128): perplexity 12.06 on
the CPU, 11.85 with GPU experts, with the same 22.3 MB/token of SSD reads. The kernel test checks
every expert output against an f32 reference to 1e-3.

## TierKV and Tidal lab (December 22)

OLMoE-1B-7B, `--dense q4k --quant search` pack, this VM (4 threads, Linux, direct I/O),
WikiText-2 test, context 512, prefix 64, 1,536 scored tokens, 300 MB refinement cache, top-2.
Raw: [results/tierkv/](results/tierkv/). The perplexity level differs from the table above
(different pack and token count); compare rows within this table only.

| Policy | SSD budget | Perplexity | Candidates refined | SSD MB/token | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| LRU (default) | 25 MB | **10.16** | 72.6% | 21.3 | 17.5 |
| freq, half-life 16 | 25 MB | 10.53 | 56.2% | 14.3 | 14.8 |
| freq, half-life 64 | 25 MB | 10.71 | 55.6% | 5.3 | |
| freq, half-life 512 | 25 MB | **10.63** | 52.5% | **1.95** | |
| LRU | 5 MB | 11.16 | 45.0% | 4.7 | |
| LRU | 2 MB | 11.44 | 32.4% | 1.6 | |

Four agents, batched decode, 64 tokens each, `--mem-gb 3.0 --ctx 1024`: LRU 24.3 MB/token,
61.7% of candidates refined, 29.4 tok/s; freq 10.3 MB/token (-58%), 45.5% refined, 30.9 tok/s
(8,448 reads refused).

Trace replay first ([tools/cachesim.py](../tools/cachesim.py), 3,000 recorded OLMoE tokens per
workload, chat, code, prose and tool, no budget and no read latency) predicted that freq matches
or beats recency on refined share with 1.5x to 20x fewer reads (300 MB, batch 1: 73.0% vs 69.9%;
batch 4, 150 MB: 43% vs 0.1%, as LRU is swept by four agents' layers). The engine did not
confirm the refined-share part: in real decode a miss read lands for the next token, and recency
captures that reuse better than a 16-pass vote. The read reduction did carry over. So `freq`
stays opt-in as a low-read mode for slow drives, battery or SSD wear.

Attention, one decode query, OLMoE head shape (16 heads of 128), 4-bit KV, median of three
interleaved runs ([examples/attnbench.rs](../crates/tidal-core/examples/attnbench.rs)):

| Context | Before PR #13 | PR #13 tiled | + values from codes |
|---|---:|---:|---:|
| 4,096 | 5.3 ms | 5.4 ms | **4.1 ms** |
| 32,768 | 44 to 57 ms | 82 ms | **49 ms** |

Peak attention scratch per call fell from 514 KiB to under 2 KiB with PR #13; this keeps it.

## Not measured yet

- TPU, Trainium/Inferentia (`pjrt`) and 3FS (`hf3fs`) paths: built in CI, never run on that
  hardware. The GPU backend has run only on a software Vulkan driver (speed unknown on real
  GPUs). There is no NPU backend yet.
- Real laptop NVMe and Windows.
- A model bigger than RAM in absolute terms (for example Qwen3-30B-A3B).
- A task benchmark against the 88% quality bar, and energy per token.
- magnitude itself as a baseline (it does not run OLMoE or Qwen3-MoE), and StrataFlux or RapidMoE.
