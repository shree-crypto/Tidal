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
every expert output against an f32 reference to 1e-3. With `--gpu-share 0.5` (half the experts on
the CPU at the same time) OLMoE parity is top-1 0.977, KL 1.6e-4.

## PagedMoE techniques (December 22)

From PagedMoE (arXiv 2611.03173), implemented from the paper. Same VM, OLMoE-1B-7B, `--dense q4k
--quant search` pack, 4 threads, round-3 text (1,280 scored tokens). Raw files and the scripts:
[results/pagedmoe/](results/pagedmoe/). Tidal-mode perplexity varies by about 0.5% between
identical runs (reads finish at different times), so the main rows were run 2 or 3 times; medians.

| Setting | Before | After | Change |
|---|---:|---:|---:|
| Top-2, 300 MB cache, 25 MB/token | 8.54 (3 runs) | **8.09** (3 runs) | -5.3% |
| Top-4, 500 MB cache, 50 MB/token | 7.83 (2 runs) | **7.67** (2 runs) | -2.1% |
| Base planes only | 10.26 | 10.26 (code unchanged) | |
| Exact 4-bit (for scale) | 7.47 | | |

After = error-score ranking + resident planes, both now default. Decode SSD reads per token did
not change (top-2: 22.0 -> 21.6 MB; top-4: 38.7 -> 37.7 MB). The gap to exact 4-bit closed by 42%
at top-2 and 44% at top-4.

Each part alone (one run each unless noted):

| Top-2, 300 MB | Perplexity | Expert uses refined |
|---|---:|---:|
| before (gate ranking) | 8.54 | 18% |
| error-score ranking only | 8.54 | 18% |
| resident planes only (gate ranking) | 8.16 | 45% |
| both | 8.09 (3 runs) | 45% |

| Top-4, 500 MB | Perplexity | Expert uses refined |
|---|---:|---:|
| before | 7.83 (2 runs) | 42% |
| error-score ranking only | 7.77 | 43% |
| resident planes only (gate ranking) | 7.74 | 69% |
| both | 7.67 (2 runs) | 69% |

Resident planes do most of the work: refinements already in RAM for other experts now get used.
The ranking alone is within noise at top-2 and -0.8% at top-4. (A first set of scores, computed
with the base tables below switched on, gave 8.42 for ranking only at top-2; with the scores of the
final build it was 8.54.)

Speed, `tidal run`, 64 decode tokens, 3 alternating rounds, medians ([speed.txt](results/pagedmoe/speed.txt)):

| Setting | Decode tok/s before -> after | Prefill (23 tokens) before -> after |
|---|---:|---:|
| Base planes only | 14.5 -> 14.7 | 1.66 s -> 1.53 s |
| Exact 4-bit, 200 MB cache, waits on SSD | 5.06 -> **5.59** | 1.43 s -> 1.26 s |
| Top-2, 300 MB, 25 MB/token | 13.0 -> 12.5 | 1.59 s -> 1.36 s |
| Top-4, 500 MB, 50 MB/token | 12.3 -> 11.8 | 1.52 s -> 1.31 s |

The pipelined blocking fetch makes exact decode 10% faster and exact prefill (the default prefill)
about 13% faster; in exact decode SSD reads also fell from 201 to 183 MB/token. In Tidal mode,
decode is about 4% slower because more experts run refined (the refined kernel reads both
planes). `--use-resident off` gives the old speed and quality back.

Base tables (tried, removed): base-plane weight error vs the 4-bit weights fell only 1.6%
([base_mse.txt](results/pagedmoe/base_mse.txt)), and perplexity got worse: base only 10.26 ->
10.98, top-2 8.50 -> 8.92 (gate ranking), 8.42 -> 8.76 (score ranking). See
[DESIGN.md](DESIGN.md#what-came-from-pagedmoe).

## Six techniques (December 22)

Same VM, OLMoE with Q8 dense weights, 4-bit KV, refine top-2, 25 MB per token. "Bench" is
`tidal bench` with 4 agents, a 3.85 GB budget (366 MB cache with all agents active), pauses of 12
steps every 12 tokens and memory lending on. "Tool output" adds `--tool-tokens 64`: after each
pause the agent prefills 64 tokens of a tool result at exact 4-bit before it decodes again.
Quality in the bench is `--force-text`: each agent is fed 192 tokens of WikiText-2 test (a
different quarter each) and scored, so every setting is scored on the same tokens; the absolute
perplexities are high because the text does not follow the prompts. One run per setting for
quality; speed and SSD figures for priority, forecast and restore are means of two rounds. Raw:
`docs/results/six_*.jsonl` ([README](results/README.md)). These runs used the engine before the
PagedMoE defaults (error-score ranking, resident planes) went in, with `--dense q8` and RTN
scales; a recheck of agent priority on the new defaults is at the end of this section.

**Agent priority** (agent 0 is the one a person waits on, `--fg-share 0.75`):

| Setting | SSD MB/token | Top-2 refined, agents 0/1/2/3 | Perplexity, agents 0/1/2/3 | Mean | tok/s |
|---|---:|---|---|---:|---:|
| exact 4-bit (reference) | 122 | 100 each | 14.6 / 26.4 / 16.5 / 21.0 | 19.1 | 9.5 |
| one agent at a time, shared budget | 20.2 | 80 / 75 / 81 / 85 | 16.9 / 29.5 / 20.8 / 24.6 | 22.5 | 16.0 |
| one agent at a time, priority | 15.3 | 89 / 57 / 66 / 80 | 16.5 / 30.5 / 22.7 / 25.5 | 23.2 | 16.3 |
| batched, shared budget | 21.3 | 84 / 77 / 80 / 84 | 17.5 / 31.1 / 21.0 / 25.2 | 23.2 | 22.4 |
| batched, priority | 14.9 | 90 / 58 / 67 / 79 | 16.6 / 31.1 / 22.1 / 25.4 | 23.2 | 22.0 |

Batched, priority reads 28% less from the SSD at the same mean perplexity, and the waited-on
agent's perplexity is 5% lower. One agent at a time, the waited-on agent gains 3% and the mean
is 3% worse. The simulator predicted the same direction (Phase 2b: 72 to 42 MB per token at a
50 MB budget). Off by default: the caller has to say which agent is waited on
(`RunOpts::priority`).

**Prefill forecast and resume-time restore**, tool output on:

| Setting | SSD MB/token (all) | Tool-result prefill, GB / ms each | Top-2 refined | Perplexity (mean of 4) | tok/s |
|---|---:|---|---:|---:|---:|
| plain | 115 | 18.5 / 3,320 | 77.0% | 96.7 | 14.8 |
| forecast, 32 slots | 114 | 18.1 / 3,320 | 80.4% | not run | 14.9 |
| forecast, 96 slots | 107 | 17.0 / 3,250–4,940 | 83.2% | 95.5 | 9.5–14.8 |
| restore | 103 | 15.8 / 3,380 | 80.3% | 94.3 | 11.7–14.4 |
| forecast 96 + restore | 100 | 15.4 / 3,230 | 82.6% | not run | 14.5 |
| restore, no tool output | 25.3 (vs 20.2) | | 77.4% (vs 80.3%) | 23.3 (vs 22.5) | 16.3 |

Both raise the refined share and cut SSD reads 6–13% with tool output, and perplexity moved by
1–3%, which is within what one run can show. Neither made the tool-result prefill faster: it reads
about 1.5 GB of refinements per 64 tokens either way, because an exact prefill touches nearly every
expert. Without tool output, restore made things worse (25% more reads, 3% worse perplexity): the
restored planes push out ones the other agents are using. Decode speed varied between rounds
(forecast 9.5 and 14.8 tok/s), so a speed cost is not ruled out. Both stay off by default.

**Tail prefill** (`ppl`, context 512, 448-token prompts, 64 scored tokens per window, 1,024 scored
tokens; and the quality bench with tool output, where the SSD column is all tool-result prefills):

| Prefill | Perplexity | Prefill SSD GB | Prefill tok/s |
|---|---:|---:|---:|
| exact (default) | 10.33 | 24.9 | 37.6 |
| non-waiting (`decode`) | 11.59 | 0.4 | 40.3 |
| tail:64 | 11.21 | 22.9 | 38.7 |
| tail:128 | 11.26 | 24.2 | 37.3 |
| bench, tool output, exact | 96.7 | 75.0 | |
| bench, tool output, tail:16 | 118.7 | 53.6 | |
| bench, tool output, non-waiting | 116.6 | 1.5 | |

A 64-token exact tail recovers 30% of the quality the non-waiting prefill loses but still reads
92% as much, because 64 tokens already touch most experts. On tool results the tail was as bad as
the non-waiting prefill. Off by default; not worth keeping on.

**Sensitivity floor** (`ppl`, 1,792 scored tokens, calibrated on 2,048 tokens of WikiText-2 train):

| RAM for refinements | SSD budget | Perplexity | SSD MB/token |
|---|---:|---:|---:|
| 300 MB cache | 25 MB | 10.36 | 21.7 |
| 200 MB cache + 100 MB floor (mass x error) | 25 MB | 10.63 | 22.1 |
| 200 MB cache + 100 MB floor (mass) | 25 MB | 10.49 | 22.1 |
| 100 MB cache + 200 MB floor | 25 MB | 10.90 | 23.1 |
| 300 MB cache, filled only by prefill | 0 | 11.93 | 0 |
| 300 MB floor (mass x error), no cache | 0 | **11.52** | 0 |
| 300 MB floor (mass), no cache | 0 | **11.59** | 0 |

With SSD reads allowed, a static floor loses to the recency cache at the same RAM (as APRO's
gate-mass cache did). With no SSD reads (on battery or a hot drive, see the next item) the floor
is 3% better than leaving that RAM to whatever the prefill cached. Off by default; worth pairing
with the power budget when it drops to zero.

**Power- and heat-aware budget**, bench without tool output, readings faked with
`TIDAL_FAKE_BATTERY` / `TIDAL_FAKE_SSD_TEMP` (the VM has neither a battery nor an NVMe sensor):

| Reading | Budget scale | SSD MB/token | Top-2 refined | tok/s |
|---|---:|---:|---:|---:|
| none (governor off) | 1 | 18.7 | 82% | 16.7 |
| none (governor on, nothing reported) | 1 | 19.3 | 80% | 16.9 |
| on battery | 0.5 | 10.8 | 64% | 17.1 |
| SSD at 70 °C | 0.5 | 10.8 | 64% | 17.2 |
| SSD at 80 °C | 0 | 0 | 26% | 17.6 |

The control path works and decode speed does not drop with the budget. Real readings and their
effect on drive temperature are untested; `tools/laptop-kit` has a `-Step power` for the laptop.

**Recheck on the PagedMoE defaults** (error-score ranking and resident planes on, the same Q8
pack with a profile; one run each, December 22):

| Setting | SSD MB/token | Perplexity, agents 0/1/2/3 | Mean | tok/s |
|---|---:|---|---:|---:|
| batched, shared budget | 22.1 | 16.3 / 27.9 / 19.6 / 23.4 | 21.36 | 20.4 |
| batched, priority | 16.0 | 15.5 / 28.9 / 20.1 / 23.5 | 21.44 | 20.2 |
| one at a time, shared budget | 20.4 | 16.3 / 27.9 / 18.9 / 24.5 | 21.41 | 15.3 |
| one at a time, priority | 15.9 | 15.4 / 27.8 / 20.0 / 24.1 | 21.33 | 15.2 |
| tool output, plain | 116.4 (18.8 in decode) | | | 14.4 |
| tool output, forecast 96 | 107.5 (18.5) | | | 14.4 |
| tool output, restore | 102.6 (20.2) | | | 14.4 |

Agent priority holds: 22–28% fewer SSD reads, mean perplexity within 0.4%, and the waited-on
agent 5% better, now in both modes. Forecast and restore again raise the top-2 refined share
(77.5% to 82.4% and 82.1%) and cut total reads 8% and 12% at the same speed.

## Backlog cache and memory items (December 22)

Section 3 of the Tidal feature-gap audit (precision, caching, session memory), minus the items
in "Six techniques" above. Same VM, OLMoE-1B-7B, `--dense q4k --quant search` pack with
`profile.bin`, 4 threads. "Bench" is `tidal bench` with 4 agents, `--ctx 4096`, `--cache-mb 300`
(3.61 GB budget), refine top-2, 25 MB per token, a pause of 12 steps every 12 tokens with lending
on, and `--force-text` on WikiText-2 test (192 tokens per agent, a different quarter each), so
every setting is scored on the same tokens. Raw files and the script:
[results/backlog/](results/backlog/README.md).

### KV charged by the pages it holds (`--kv-account used`)

Two rounds each, alternating; the rounds agreed to within 0.2 perplexity.

| Accounting | Average cache | Expert uses refined | SSD MB/token | Perplexity, agents 0/1/2/3 | Mean | tok/s | Peak RSS |
|---|---:|---:|---:|---|---:|---:|---:|
| fixed `--ctx` reservation (before) | 453 MB | 52% | 20.3 | 15.3 / 15.2 / 13.4 / 13.0 | 14.2 | 15.9, 16.9 | 3.18 GB |
| pages held (`used`) | 954 MB | 83% | 7.1 | 14.5 / 14.2 / 11.9 / 12.4 | 13.2 | 17.6, 16.8 | 3.57 GB |

With fixed reservations each agent holds 168 MB for 4,096 positions it never reaches (about 300
tokens here), so the cache gets that RAM only while the agent is paused. Charged by pages, the
cache roughly doubles, SSD reads per token fall 65% and perplexity falls 7% for every agent. Peak
RSS stays under the 3.61 GB budget (the 300 MB runtime reserve covers activations and buffers).
No agent waited for a page (`kv_waits` 0); the backpressure path is covered by a unit test. The
gain shrinks as sessions grow towards `--ctx`, where both rules charge the same.

### Incremental KV spills (`--spill incremental`, now the default)

Bench with `--tool-tokens 64` (after each pause the agent prefills 64 tokens of a tool result, so
its context keeps growing), one run each; both rows write spills through to the device and drop
them from the page cache.

| Spill | KV written | Time writing | KV read back | Mean perplexity | tok/s |
|---|---:|---:|---:|---:|---:|
| whole KV at every pause (before) | 2,330 MB | 3.29 s | 2,330 MB | 64.9 | 11.9 |
| only positions added since the last pause | 290 MB | 0.55 s | 2,330 MB | 65.2 | 11.4 |

An earlier run before a VM reset gave the same bytes (2,330 vs 290 MB; 3.08 vs 0.51 s). Writes
fall 88%; what is read back on resume does not change. The perplexity and speed differences are
run-to-run noise (an identical pair of earlier runs differed by 1.0 perplexity).

### KV restore during the tool wait (`--kv-prefetch on`) and adaptive lending

**Simultaneous tool returns.** Bench with `--tool-tokens 64 --pause-sync on`: all four agents pause
at the same step and their tools return together, the case where restores queue on one SSD. Two
rounds, alternating. "Wait" is the time resumes spent waiting for KV, summed over 60 resumes.

| Setting | Resume wait (total) | Longest wait | Mean perplexity | SSD MB/token | Peak RSS |
|---|---:|---:|---:|---:|---:|
| restore at resume (before) | 2.20 s, 1.93 s | 0.10 s, 0.12 s | 67.0, 67.5 | 122.5 | 3.47 GB |
| `--kv-prefetch on --restore-lead 2` | 1.28 s, 1.17 s | 0.17 s, 0.16 s | 66.3, 67.1 | 124.9 | 3.17 GB |
| same, `--guard 0` | 1.24 s, 1.21 s | 0.17 s, 0.16 s | 68.2, 68.7 | 124.8 | 3.16 GB |

Waiting for KV falls by 40-42%: most of each restore now happens while the tools run, with expert
read-ahead held back. The longest single wait grows, because four restores started in the same
step share the device and two steps were not enough for the last of them; a longer lead would
cover it. Peak RSS was 0.3 GB lower with the prefetch in both rounds (not traced; one candidate is
that read-ahead buffers are not in flight while a KV restore fills RAM). SSD reads per token rose
2% and perplexity moved within run-to-run noise. `--guard 0` changed nothing measurable here,
because with every agent paused at once the lent RAM is reclaimed before anyone decodes.

**Short pauses** (`--pause-len 2`, no tool output). Two rounds, alternating.

| Lending | Pauses lent | KV read back | Resume wait (total) | Average cache | Expert uses refined | Mean perplexity |
|---|---:|---:|---:|---:|---:|---:|
| fixed: always (before) | 63 of 63 | 313 MB | 0.30 s, 0.43 s | 330 MB | 43.5% | 14.9, 15.0 |
| adaptive, `--lend-min-pause 4` | 4 of 63 | 5 MB | 0.01 s, 0.02 s | 301 MB | 42.6% | 15.0, 14.9 |
| off | 0 | 0 | 0 | 299 MB | 42.7% | 14.7, 14.7 |

For two-step pauses lending buys almost nothing (one point more refined expert uses) and costs a
KV write, a read back and a wait at every resume. Adaptive lending lends only the first pause of
each agent, then keeps short pauses in RAM: 98% less KV read back and no measurable wait, at the
quality of lending off. This matches the audit's own simulation, where lending raised the
refined share only from 12.2% to 15.1%. Long pauses (12 steps, tables above) are still lent.

### Tried and dropped

The raw output of these runs was lost when the VM was replaced; the numbers come from the run
logs. `tidal ppl`, round-3 text (1,280 scored tokens), top-2, 300 MB cache, 25 MB/token. LRU, the
default, ran four times: 8.12, 8.00, 8.12, 8.04 (mean 8.07).

- **Error-aware global cache placement.** The cache kept refinements by decayed
  `gate^2 x error score` (the profile's per-expert error, so one pool is shared across layers by
  error saved), instead of by recency. Worse at every half-life: 16 tokens 8.14 / 8.09, 64 tokens
  8.20 / 8.21, 256 tokens 8.27 / 8.32; it also refined fewer expert uses (42%, 39%, 37% vs 45%)
  and read more (23.5 vs 21.6 MB/token). An error-aware LRU (among the W least recently used,
  evict the lowest error score) was within noise: W = 4 8.08 / 8.10, W = 16 8.11 / 8.07, W = 64
  8.19 / 8.28. As with the gate-mass policy above, recent demand predicts the next token better
  than accumulated importance at this cache size.
- **Joint signed expert-error allocation** (not built). A joint allocation differs from ranking
  experts one by one only through the cross terms `2 g_i g_j <e_i, e_j>` of co-routed experts'
  base-plane errors. Measured on 8 Gaussian inputs per layer over all 2,016 expert pairs of
  every layer: mean cosine 0.001, mean absolute cosine 0.018, 99th percentile 0.06, which is what
  unrelated vectors give in 2,048 dimensions (1/sqrt(2048) = 0.022). The cross terms are noise,
  so the joint allocation reduces to the existing `gate^2 x error` ranking. Not checked on real
  activations.
- **Larger quantization groups (128 instead of 64 weights), quality only.** Emulated by sharing
  one searched scale and min across two 64-weight groups in the current format. 128-weight groups
  would cut the base planes from 2.5 to 2.25 bits per weight (OLMoE: 2.01 to 1.81 GB of RAM).
  Base only 10.17 -> 10.28; exact 4-bit 7.46 -> 7.50; top-2 at 300 MB 8.09 / 8.08 -> 8.15 /
  8.19; **top-2 at 500 MB, the same total RAM, 7.78 twice (-3.8%)**. Worth building, but it is a
  new pack format and every kernel (portable, AVX2, VNNI, token-pair, GPU) reads one scale per 64
  weights; not done here.

### Not built

- Fine-grained progressive precision (PagedMoE's 1-8-bit code tree, APRO's 4 -> 8-bit upgrades):
  a new pack format. The audit's own pilot found that splitting a refinement budget across experts
  lost to refining one whole expert (89.6 vs 86.7 perplexity on a small Mixtral).
- Mixed CPU/GPU placement by invocation share: `--gpu-share` already splits experts between the
  devices; a better placement can only be measured on a real GPU, and this VM has none.
- Layer-at-a-time out-of-core prefill (TideKV): base planes are resident and prefill already
  streams each layer's refinements with the pipelined fetch, so peak prefill RAM is the resident
  weights, which a layer-at-a-time prefill would not lower.
- KV-free verification (VeriCache): Tidal has no speculative decoding or verifier to save KV for.
- Idle-time cache upkeep: the idle SSD time in agent workloads is the tool wait, which
  resume-time restore (technique 7) and the KV prefetch above already use. Tested with existing
  flags as the closest form, refilling each agent's working set as soon as all agents are paused
  (`--restore on --restore-lead 11`) against 2 steps before the return (`--restore-lead 2`),
  simultaneous returns, two rounds: expert uses refined 42.1% / 42.0% vs 42.0% / 41.9%, mean
  perplexity 66.3 / 67.0 vs 68.8 / 67.4, no difference beyond noise. After a tool result the
  64-token exact prefill re-reads most of what the agent needs anyway. Raw:
  `results/backlog/idle_upkeep.jsonl`.
- Cross-position KV reuse of tool outputs: reusing KV computed under another prefix is
  approximate (CacheBlend, EPIC); it needs selective recompute and a task-level quality test, and
  re-rotating packed 4-bit keys to a new position adds error. Cheaper restoration is covered
  instead by incremental spills and KV restore during the tool wait (below).

## Not measured yet

- TPU, Trainium/Inferentia (`pjrt`) and 3FS (`hf3fs`) paths: built in CI, never run on that
  hardware. The GPU backend has run only on a software Vulkan driver (speed unknown on real
  GPUs). There is no NPU backend yet.
- Real laptop NVMe and Windows, including the power- and heat-aware budget's real readings.
- A model bigger than RAM in absolute terms (for example Qwen3-30B-A3B).
- A task benchmark against the 88% quality bar, and energy per token.
- magnitude itself as a baseline (it does not run OLMoE or Qwen3-MoE), and StrataFlux or RapidMoE.
