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

Mixtral (December 22): `tools/parity/mixtral_ref.py` runs transformers' own `MixtralForCausalLM`
with experts quantized like the packer and dense weights rounded to bf16 like a `--dense bf16`
pack; 64 positions of English prose, f32 KV unless noted. The tiny random Mixtral is part of
`cargo test --release -p tidal-cli --test parity -- --ignored`. Raw:
[results/mixtral_parity.txt](results/mixtral_parity.txt).

| Comparison | Same top-1 | KL (last position) |
|---|---:|---:|
| Tiny random Mixtral (8 experts, top-2), exact 4-bit and base | 40/40 each | 0.00002 |
| tiny-mixtral-30m (trained, 8 experts), exact 4-bit | 60/64 | 0.00009 |
| tiny-mixtral-30m, base planes | 63/64 | 0.00006 |
| TinyMixtral-4x248M-MoE (12 layers, 4 experts), exact 4-bit | 61/64 | 0.00018 |
| TinyMixtral-4x248M-MoE, base planes | 59/64 | 0.00067 |
| Token-by-token decode vs prefill, all four | identical | |
| Exact 4-bit with 4-bit KV, 30m / 4x248M | 56/64, 53/64 | 0.0024, 0.016 |
| For scale: reference exact 4-bit vs original experts, 30m / 4x248M | 54/64, 57/64 | 0.0066, 0.0066 |

Eleven of the thirteen top-1 misses are near-ties: the reference's top two tokens are within 0.07
logits. The other two (reference margins 0.22 and 0.31, both on 4x248M) are probably router flips
from Tidal's int8 activations, as on OLMoE, where f32 activations on the GPU give 43/43; this was
not checked here. Mixtral's routing (softmax over the top two logits), its expert layout and its
checkpoint names therefore match transformers. Not run: Mixtral-8x7B itself (90 GB).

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
gets within 5%. On tasks, the default mode with a 200 MB cache keeps at least 96% of exact 4-bit
accuracy ([task benchmark](#task-benchmark-against-llamacpp-december-22)).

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
Since December 23 they are no longer recommended: they cost answers on
[long prompts](#answers-on-long-prompts-december-23).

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

**Superseded by the December 22 rerun below: llama.cpp's 9.1 tok/s did not reproduce.**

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

On llama.cpp's ggml Vulkan backend (`--gpu-backend ggml`, experts as Q4_1, 8-bit activations like
the CPU): OLMoE parity top-1 0.977, KL 2.5e-4; Tidal-mode perplexity 11.73 on the same 128 tokens
(CPU 12.06), same SSD reads.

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

## Server (December 22)

`tidal serve` on Isotonic/TinyMixtral-4x248M-MoE (a small trained Mixtral: 12 layers, 4 experts,
`--dense bf16` pack), this VM (4 vCPU Xeon 2.1 GHz), `--slots 4 --threads 4`, default Tidal mode,
greedy, fixed lengths (`ignore_eos`). Script: `tools/bench/serve_bench.py`. Two runs; raw:
[results/serve_tinymixtral_run1.json](results/serve_tinymixtral_run1.json),
[results/serve_tinymixtral_run2.json](results/serve_tinymixtral_run2.json).

| | Run 1 | Run 2 |
|---|---:|---:|
| One streamed request, 128 tokens | 38.8 tok/s, first token 0.13 s | 37.1 tok/s, 0.14 s |
| Four at once, 128 tokens each (batched decode) | 76.4 tok/s in all | 82.1 tok/s |
| Agent's 2nd turn (564-token prompt), with its session | 1.52 s, 515 tokens reused | 1.42 s, 515 |
| The same turn without a session | 6.37 s | 6.30 s |

Four requests together give about twice one request's throughput. Their first tokens come at
0.5 s because the four prefills run one after another before batched decoding starts. Resuming the
parked session reads its KV back from SSD and prefills only the 49 new tokens; the reply is the
same as the cold run's in both runs.
## CPU kernel options (December 22)

Same VM, OLMoE with Q8 dense weights, every refinement in RAM, 4 threads
([raw](results/cpu-kernels/)). The four kernel items open in [DESIGN.md](DESIGN.md#speed-against-llamacpp-when-everything-fits-in-ram):

| Item | Result | Kept |
|---|---|---|
| One q/k/v activation quantisation, one parallel region for the three matrices | +3.5% decode at 1 agent exact 4-bit, +1% base only, 0% at 4 agents (in-process A/B, 20 blocks) | yes |
| Fewer dispatches: no parallel region for a single-token RMSNorm, no tile buffer or transpose for single-token dense matmuls | together with the row above: main 15.7, this branch 16.6 decode tok/s (+5%, medians of six alternating runs; the branch was faster in five of six pairs) | yes |
| Row-level expert parallelism (llama.cpp's `mul_mat_id` split) | -1% to -3% at top-8, 1 and 4 agents; -2% at top-2 (pack edited to top-2); no gain in a 128-token prefill | no, branch `row-split-experiment` |
| Reusable scratch buffers | not built: glibc's dynamic mmap threshold already serves the large per-token buffers (logits, the head matmul) from the heap after the first token | no |

**Superseded by the [in-RAM speed work](#in-ram-speed-december-22-ahead-of-llamacpp) below: the
step was not at the memory limit, and row splits help once threads stay awake.**

Why the gains are small: a decode step here is limited by memory bandwidth, not by thread
balance or dispatch. A temporary timer (not committed) split one exact 4-bit decode step (about
62 ms) into experts 32–36 ms, q/k/v 12 ms, o 4.4 ms, attention 4–5 ms and the head 4.8 ms. Each
part moves its weights at about 13–16 GB/s: for example q, k and v are 3 x 4 MB of Q8 per layer,
192 MB per token, in 12 ms. Splitting rows over threads cannot help a bandwidth-bound step, and
with top-2 the experts are only a few ms of it. Fewer bytes per token help: Q4_K dense weights
(0.28 GB instead of 0.50 GB, [round 3](#round-3-december-21-llamacpp-kernels-prefix-caching-searched-scales)) are the bigger lever.
## Selective escalation (December 22)

Same VM, OLMoE with Q8 dense weights, 160 mock tool-call tasks (`tools/tasks/tool_calls.jsonl`:
book a table, send money, set a reminder, convert currency; half with a distractor value, some
needing one step of arithmetic), 8-shot prompt, greedy, every run deterministic
([raw](results/escalation/)). "Wrong calls sent" are answers that would reach the tool and are
wrong; abstentions send nothing. "4-bit on SSD" models each policy's time from its token counts
and per-token times measured with refinement planes streaming from the SSD (200 MB cache: 2-bit
decode 75 ms/token, 4-bit 182 ms/token; prefill 37 and 53 ms/token); "in RAM" is the measured
time with every plane in RAM, where 4-bit costs about what 2-bit does.

| Policy | Correct | Wrong calls sent | Abstain | Time, 4-bit on SSD | Time, in RAM |
|---|---:|---:|---:|---:|---:|
| always 2-bit | 95 | 65 | 0 | 452 s | 477 s |
| always 4-bit | 128 | 32 | 0 | 980 s | 496 s |
| 2-bit, abstain on a failed check | 95 | 19 | 46 | 452 s | 477 s |
| rules: failed check, regenerate at 4-bit | 129 | 23 | 8 | 756 s | 628 s |
| **selective** | **129** | **23** | **8** | **628 s** | 593 s |
| random escalation at selective's time, with checks (mean of 1,000 draws) | 100.7 | 18.3 | 41.0 | 626 s | 592 s |
| per-step on uncertainty, T = 0.9 (Precision on Demand), with checks | 109 | 21 | 30 | 515 s | 507 s |
| per-step on uncertainty, T = 0.5, with checks | 94 | 18 | 48 | 459 s | 475 s |

- The checks caught 46 of the 65 wrong 2-bit calls. The 19 they miss are values that are in the
  request but wrong: "in 2 hours" sent as 2 minutes, or the distractor amount.
- Selective escalation matches always-4-bit on correct calls (129 vs 128, paired bootstrap 95%
  interval of the difference -7 to +9) and sends 9 fewer wrong calls (interval -19 to 0), for 64%
  of always-4-bit's time when 4-bit planes come from the SSD. Against rules escalation it gives
  the same answers 17% faster, because the teacher-forced pass is a batched read and the agreeing
  prefix is not decoded again. The "can it change" gate abstained without regenerating on only 1
  of 46 escalations here; 4-bit nearly always disagreed somewhere before the failing field ends.
- Random escalation with the same time and the same checks gets 101 correct: what to escalate
  matters more than how much.
- With every plane in RAM, always-4-bit is the best policy (128 correct in 496 s): escalation pays
  only where 4-bit costs more, which is Tidal's case on a laptop. Escalation added 4 wrong calls
  that pass the checks (19 at 2-bit with checks, 23 after).
- Energy is not measured: this VM has no power counters. The PC kit's `-Step tasks` reads the
  laptop battery before and after 40 tasks.

## Rate control (December 22)

`--rate-reservoir 3` (byte reservoir plus one price across layers; see
[DESIGN.md](DESIGN.md#rate-control-a-byte-reservoir-and-one-price-across-layers---rate-reservoir)).
WikiText-2, first 12,000 characters, 1,280 scored tokens, ctx 512, prefix 256, top-2, 300 MB
cache, 4-bit KV. Rate control spends the whole budget on average while the old rule left some of
it unused, so the fair comparison is at equal SSD bytes: the "current engine" rows raise its
budget until it reads as much. Repeated runs of one setting differ by up to about 0.5% here
(decode is timing-dependent). Raw: [results/cross-field/](results/cross-field/).

| Setting (budget) | SSD MB/token | Perplexity | Candidates refined |
|---|---:|---:|---:|
| Current engine (25 MB) | 21.6 | 8.08, 8.06 | 73% |
| Current engine (28 MB) | 23.6 | 7.97 | 76% |
| **Rate control (22.5 MB)** | 21.8 | **7.84** | 74% |
| **Rate control (25 MB)** | 24.0 | **7.78, 7.79** | 77% |
| Current engine (12 MB) | 10.9 | 8.58, 8.62, 8.56 | 57% |
| Current engine (13.2 MB) | 12.4 | 8.46 | 60% |
| **Rate control (12 MB)** | 12.0 | **8.01, 8.00, 7.99** | 61% |
| Rate control, reservoir 8 (12 MB) | 12.0 | 7.95 | 60% |
| Rate control, reservoir 1 (12 MB) | 12.0 | 8.39 | 60% |
| Reservoir only, `--rate-eta 0` (12 MB) | 12.0 | 8.51 | 59% |
| Price only, reservoir 0.01 (25 MB) | 22.2 | 8.05 | 74% |
| Current engine (6.6 MB) | 6.3 | 9.02 | 47% |
| Rate control (6 MB) | 6.0 | 9.11 | 46% |
| Top-4, 500 MB cache: current engine (56 MB) | 39.7 | 7.57 | 87% |
| Top-4, 500 MB cache: rate control (50 MB) | 41.5 | 7.56 | 89% |

So at equal SSD bytes, rate control lowers perplexity about 2-3% at 22-24 MB/token and about 5%
at 12 MB/token; at 12 MB/token it is about as good as the current engine at 21 MB/token. It does
nothing at top-4 with a 500 MB cache (87% of candidates already run refined) and is about 1% worse
at 6 MB/token (three reads per token leave the price little to choose from). Both halves are
needed: the reservoir alone or the price alone gives nothing.

Where the refinements go (share of candidates refined, layers 0 to 15, 25 MB/token): current
engine 41, 76, 88, 89, 89, 91, 91, 88, 85, 80, 73, 66, 61, 59, 51, 47; rate control 36, 48, 63,
69, 72, 77, 83, 81, 84, 85, 88, 87, 89, 90, 91, 87. The price moves bytes from the early layers to
the late ones, which the first-come rule starved.

Speed: decode tok/s within run-to-run noise (12 MB/token: 17.0 vs 17.5 in the final pair; other
pairs 14.6 vs 14.3 and 14.7 vs 15.2). Four agents with pauses, lending and batching
(`tidal bench`, 12 MB/token): candidates refined 60.4% to 63.4%, SSD 11.6 to 12.0 MB/token,
24.5 to 23.7 tok/s (one run each).

Rechecked after rebasing onto `main` d0b18f2 (one q/k/v quantization, fewer parallel regions):
at 12 MB/token, off 8.57 (10.9 MB/token) and on 8.03 (12.0 MB/token).

## Three techniques from the December 22 paper sweep (tried, dropped)

A sweep of 2025-2026 papers for work Tidal had missed (gap list kept with the project's research
notes) gave three techniques that were cheap to try on a CPU engine and not covered elsewhere.
Each was built behind a flag on its own branch from `main` at `ff566d5`, measured, and dropped
because it did not beat the current defaults. Same 4 vCPU VM, OLMoE-1B-7B, `--dense q4k --quant
search` pack, WikiText-2 test (first 12,000 characters), context 512, 256 context tokens per
window, 1,280 scored tokens, 4-bit KV. Reference rows: base planes only 10.26, exact 4-bit 7.48
(both match the PagedMoE section). Tidal-mode perplexity varies about 0.5% between identical runs.
Raw: [results/missed/](results/missed/) (`ppl.jsonl`, script `ppl.sh`).

**Least-stale eviction** (branch `least-stale`, `--cache-policy stale`), after SpecMD (arXiv
2602.03921). Experts are visited in layer order once per token, so LRU can evict the plane the next
layer needs. The policy counts staleness in visits of the entry's own layer since its last use,
and among equally stale entries evicts the one whose layer comes up last.

| Setting | LRU (main) | Least-stale | Expert uses refined, LRU / stale |
|---|---:|---:|---|
| Top-2, 300 MB, 25 MB/token (2 runs each) | 8.08, 8.10 | 8.11, 8.11 | 45.4% / 45.4% |
| Top-2, 100 MB, 25 MB/token (2 runs each) | 9.03, 9.06 | 9.10, 9.03 | 24.4% / 23.7% |
| Top-4, 500 MB, 50 MB/token | 7.64 | 7.74 | 68.8% / 68.3% |

No gain. SpecMD's setting waits for every expert, so a collision miss costs a stall. In Tidal a
plane read for a token usually serves later tokens at the same layer, so reuse is set by
cross-token locality, which recency already captures; the position in the layer cycle adds little.

**Refinement-aware routing** (branch `route-bias`, `--route-bias B --route-slack R`), adapted from
CECAR (arXiv 2611.20119). In Tidal-mode decode, experts whose refinement planes are in RAM get
`B x (top-1 logit - top-k logit)` added for the top-k selection only, among the router's top k+4;
gate weights stay from the original logits.

| Setting | Perplexity | Expert uses refined | Places moved per token (of 128) |
|---|---:|---:|---:|
| Top-2, 300 MB, main (2 runs) | 8.08, 8.10 | 45.4% | |
| bias 0.25 | 8.09 | 52.5% | 8.5 |
| bias 0.5 (2 runs) | 8.08, 8.07 | 55.3% | 11.9 |
| bias 1.0 | 8.30 | 57.0% | 14.1 |
| Top-4, 500 MB, bias 0.5 | 7.77 (main 7.64) | 81.1% (68.8%) | 14.9 |
| Top-2, 100 MB, bias 0.5 | 9.12 (main 9.03-9.06) | 28.2% (24.4%) | 4.5 |

It raises the refined share by up to 12 points, but the experts it swaps in cost about as much
quality as the extra refinements win back: within noise at top-2, worse at top-4 and with a small
cache. In CECAR a cache miss means a stall or a dropped expert; in Tidal it only means 2-bit
instead of 4-bit, so there is less to gain from changing the routing.

**Expert skipping** (branch `expert-skip`, `--skip-share S`), after CASE (arXiv 2612.18209) and
RScale (arXiv 2611.36514). In decode each token keeps its experts in order of `gate x gain` until
they hold share S of the squared scores (at least 4); the rest are dropped without
renormalization (OLMoE ships without it). `gain` is each expert's base-plane output gain on
Gaussian inputs, a cheap stand-in for CASE's per-token estimate; `--skip-scale` scales the kept
sum after RScale. Top-2, 300 MB, 25 MB/token:

| Setting | Perplexity | Experts skipped per token (of 128) | Decode tok/s |
|---|---:|---:|---:|
| main (2 runs) | 8.08, 8.10 | 0 | 9.6, 9.2 |
| share 0.98, gain | 8.12 | 4.5 | 9.0 |
| share 0.95, gain | 8.32 | 18.9 | 10.0 |
| share 0.95, gate only | 8.23 | 17.3 | 10.4 |
| share 0.95, gain, scale 0.5 | 8.31 | 18.9 | 9.9 |
| share 0.9, gain | 8.70 | 34.4 | 10.1 |
| share 0.9, gain, scale 0.5 | 8.62 | 34.3 | 10.0 |

The gain weighting did worse than the gate alone, and the RScale-style scaling recovered only
about 1% at the deepest skipping. The best row (gate only, 0.95) skips 14% of expert work for 1.6%
higher perplexity and a speed gain that is within this VM's run-to-run spread (9.2-9.8 tok/s for
the same setting). Not kept; it may be worth a speed check on a laptop where expert compute, not
the SSD, sets the token rate.

## Six techniques: audit follow-up (December 22)

Test criteria from the Tidal feature audit, on the PagedMoE defaults, same VM and pack. One run
per row unless a count is given. Raw: `docs/results/six_au_*.jsonl`.

**Starvation cap for agent priority** (`--priority-floor`, batched, `--force-text`, 192 tokens per
agent; the first two rows are from the recheck above):

| Setting | SSD MB/token | Top-2 refined, agents 0/1/2/3 | Perplexity, agents 0/1/2/3 | Mean |
|---|---:|---|---|---:|
| shared budget | 22.1 | 83 / 79 / 78 / 80 | 16.3 / 27.9 / 19.6 / 23.4 | 21.36 |
| priority, no floor | 16.0 | 88 / 60 / 65 / 74 | 15.5 / 28.9 / 20.1 / 23.5 | 21.44 |
| priority, floor 0.5 | 17.5 | 88 / 65 / 67 / 76 | 15.8 / 29.2 / 19.5 / 23.4 | 21.42 |
| priority, floor 0.8 | 20.0 | 87 / 74 / 73 / 78 | 15.6 / 28.6 / 19.4 / 23.8 | **21.33** |

A floor of 0.8 keeps every background agent at 73% or more, gives the best mean perplexity and
still reads 10% less than the shared budget. The total budget is the same in every row, so
device-wide SSD load never exceeds the shared-budget case.

**Early, late and overlapping tool returns** (4 agents, 96 tokens, 64-token tool results, pauses of
12 steps that end up to 6 steps early or late, means of 2 or 3 runs; "together" is `--pause-sync
on`). "Resume wait" is the time from the tool's return until the agent can decode, before the
tool-result prefill (about 3.7 s here):

| Returns | Setting | Resume wait | Top-2 refined | SSD MB/token | Average cache |
|---|---|---:|---:|---:|---:|
| staggered | no lending | 0 | 71.9% | 125.3 | 366 MB |
| staggered | lending, fixed guard (default) | 6.8 ms | 79.4% | 120.6 | 520 MB |
| staggered | + KV restored 2 steps early | 1.2 ms | 77.3% | 121.2 | 481 MB |
| staggered | + KV early + working-set restore | 1.3 ms | **80.9%** | **112.0** | 481 MB |
| together | no lending | 0 | 70.9% | 115.4 | 366 MB |
| together | lending, fixed guard | 6.2 ms | 79.3% | 110.2 | 533 MB |
| together | + KV restored 2 steps early | 0.65 ms | 77.9% | 111.4 | 496 MB |
| together | + KV early + working-set restore | 0.71 ms | **81.7%** | **103.7** | 496 MB |

Restoring the KV ahead of the expected return cuts the resume wait by 80–90% for the returns that
were not early (24 of 31 staggered, 22 of 28 together; early returns still wait), at the cost of
about 2 points of refined share because lending ends sooner. Adding the working-set restore wins
the share back and cuts SSD reads 7%. The waits are milliseconds here because the KV snapshots
(about 30 MB) are read from a fast cloud disk and the page cache; on a laptop SSD with long
contexts they are larger. Decode speed did not change (12.7–13.9 tok/s, within run-to-run noise).

**Prefill forecast against LRU, gate mass and lookahead** (tool output, 48 tokens, same RAM):

| Setting | Top-2 refined | SSD MB/token (decode only) |
|---|---:|---:|
| LRU, no lookahead | 61.0% | 115.2 (16.9) |
| forecast 96, no lookahead | 67.0% | 104.8 (16.2) |
| LRU + lookahead (default) | 77.5% | 116.4 (18.8) |
| forecast 96 + lookahead | 82.4% | 107.5 (18.5) |
| gate mass + lookahead | 77.6% | **92.3** (22.1) |
| LRU + lookahead, 35 MB/token budget | **84.7%** | 119.4 (21.1) |

Forecast adds about 5–6 points of refined share over its baseline, with or without lookahead,
and reads less in total. Lookahead does more than forecast. Gate mass matches LRU's share here and
reads 21% less, though on perplexity it was worse than LRU (APRO section above). A higher budget
buys more share for more reads. Per-session isolation: forecasts are tracked per session
(`Session::mass`), but protection is per expert record, so a record two agents forecast is kept
once; there is no per-session RAM quota.

**Crash fix found along the way:** exact prefill sorted experts by whether their planes were in
RAM while reads were still landing, so a key could change mid-sort and Rust's sort panicked
(two bench runs died this way). The key is now read once per expert (`sort_by_cached_key`).

**Power budget:** hysteresis (`--ssd-temp-hysteresis`, default 2 °C) is covered by a unit test
(readings hovering within 2 °C of the peak change the scale 0 times with it, 5 times without).
Joules per token comes from Linux RAPL counters when they exist; the VM has none, so energy per
task is still unmeasured.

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

### Adaptive lending (`--lend-min-pause N`)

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
refined share only from 12.2% to 15.1%. Long pauses (12 steps) are still lent. Rerun on the
merged code (one round): KV read back 313 MB to 5 MB, resume wait 0.29 s to 0.01 s, average cache
330 MB to 301 MB, perplexity 14.8 vs 14.7, decode 17.8 vs 17.4 tokens/s. Raw:
`results/backlog/tool_wait.jsonl` (rows `D-*`) and `results/backlog/cosched.jsonl` (rows `G-*`).

### Tried and dropped: scheduling KV and expert reads together

The lab's suggestion: give the SSD to the KV read that unblocks the next agent first, and fill the
rest of the time with optional expert upgrades (after ToolKV and Ferry). Built as a background KV
read started `--kv-lead 2` steps before the return, with optional refinement reads held back while
any KV read ran, and compared with #24's early KV restore (`--kv-lead 2`), which reads the KV in
the engine loop. 64-token tool outputs, 12-step pauses. "Stall" is the mean time a resume waited
for its KV.

| Returns | Setting | Stall per resume | Resume wait (total) | Decode tokens/s | Forward p99 |
|---|---|---:|---:|---:|---:|
| simultaneous (`--pause-sync on`) | restore at resume | 34.7 ms | 2.05 s | 13.5 | 106 ms |
| | early restore, blocking | 0 | 0 | 13.3 | 116 ms |
| | early restore, background + read gate | 19.4 ms | 1.17 s | 13.1 | 109 ms |
| staggered, 2 rounds | restore at resume | 37.4, 34.7 ms | 2.33, 2.15 s | 12.3, 13.3 | 114, 107 ms |
| | early restore, blocking | 0, 0 | 0, 0 | 13.0, 13.4 | 108, 112 ms |
| | early restore, background + read gate | 7.2, 7.8 ms | 0.46, 0.49 s | 12.9, 12.7 | 121, 119 ms |

The blocking early restore already hides the whole read: a 4-6 MB incremental KV read takes a few
milliseconds, well inside two decode steps, so the other agents barely notice it and no resume
waits. The background read is slower to finish (its thread competes with four decode threads on
four cores) and gains nothing to make up for it, with simultaneous or staggered returns. Perplexity
and SSD reads per token were the same in every row. Dropped; #39 keeps adaptive lending and the
resume-wait counters. It may matter on a device where KV reads take longer than a decode step
(slow SSD, very long contexts). Raw: `results/backlog/cosched.jsonl` (rows `F-*`, `H-*`; flags
used there were removed with the code), first version `results/backlog/tool_wait.jsonl` (rows
`C-*`).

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
- KV-free verification (VeriCache): Tidal had no speculative decoding then. The guesses it has now
  (`--draft`) are checked with the KV cache the text needs anyway.
- Idle-time cache upkeep: the idle SSD time in agent workloads is the tool wait, which
  resume-time restore (technique 7) and the early KV restore (#24) already use. Tested with existing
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

## TinyMixtral perplexity gap (December 22)

The first laptop run (Radeon 820M, TinyMixtral-4x248M-MoE, `--dense q4k --quant search` pack)
scored perplexity 6948 on the iGPU against 2508 for llama.cpp Q4_K_M. Reproduced here on WikiText-2
(first 60,000 characters, 512-token windows, last 256 tokens of 3 windows scored, as
`llama-perplexity --chunks 3`):

| Exact 4-bit experts | Perplexity |
|---|---:|
| llama.cpp f16 / Q4_K_M | 3515 / 3253 (each about +/- 400) |
| Tidal, kit pack (q4k dense, searched scales), CPU | 6028 |
| same pack, wgpu / ggml Vulkan on Mesa lavapipe (no BOS) | 4772 / 5010 (CPU 4771) |
| Tidal, bf16 dense, min/max scales | 3773 |
| Tidal, bf16 dense, searched scales, before / after this change | 5950 / 4599 |

The GPU paths agree with the CPU, so no GPU bug showed up here (the Radeon driver itself is
untested). Two causes, both fixed: `tidal ppl` did not start each window with BOS as
llama-perplexity does (Llama and Mixtral expect it), and the scale search, with no calibration
data, weighed every weight the same and so clipped a group's largest weights. It now weighs them as
llama.cpp's k-quants do (group rms + |w|). On OLMoE the change also helps a little: base planes
10.21 to 10.11, top-2 Tidal (300 MB, 25 MB/token) 8.18 to 8.11, WikiText first 12,000
characters. On TinyMixtral, a weak model (top-1 about 3%), min/max scales still beat searched ones.

## In-RAM speed (December 22): ahead of llama.cpp

Same kind of VM (Intel Xeon 2.3 GHz, 4 vCPU, AVX-512 VNNI), 4 threads, everything in RAM. Tidal:
`rambench PACK 4 64 64 3 full` (exact 4-bit, packs made with `--dense q4k --quant search`).
llama.cpp: commit 927f2a2, Q4_K_M, `llama-bench -p 64 -n 64 -r 3 -t 4` and `llama-batched-bench
-npp 64 -ntg 64 -npl 4`, built with AVX-512 VNNI, VBMI and BF16 and its default weight repacking.
"Before" is Tidal commit ced1c3a. Models: OLMoE-1B-7B (8 of 64 experts per token) and
TinyMixtral-4x248M (2 of 4). Medians of three alternating rounds, tok/s
([raw and scripts](results/ram-speed/)):

| Model | Work | Before | Now | llama.cpp | Now / llama.cpp |
|---|---|---:|---:|---:|---:|
| TinyMixtral | Prompt | 141 | 740 | 266 | 2.8x |
| | Decode | 34.9 | 121 | 75.8 | 1.6x |
| | Prompt, 4 agents | 146 | 844 | 323 | 2.6x |
| | Decode, 4 agents | 72.3 | 231 | 123 | 1.9x |
| OLMoE | Prompt | 53.1 | 187 | 80.1 | 2.3x |
| | Decode | 20.1 | 35.9 | 24.1 | 1.5x |
| | Prompt, 4 agents | 58.1 | 229 | 80.2 | 2.9x |
| | Decode, 4 agents | 30.8 | 68.3 | 35.0 | 2.0x |

This Xeon also has AMX, which laptops do not. llama.cpp built for exactly this CPU, AMX included,
two runs ([raw](results/ram-speed/llama-amx.txt)): TinyMixtral prompt 423–446, decode 85–93;
OLMoE prompt 89–121, decode 21–27, decode with 4 agents 49. Tidal does not use AMX and stays ahead.

### Where the time went

Milliseconds per decode step, TinyMixtral-4x248M, before the change:

| Part | Tidal | llama.cpp |
|---|---:|---:|
| Experts | 19.2 | 9.3 |
| q, k, v projections | 4.4 | 0.7 |
| Attention | 1.5 | 0.2 |
| o projection | 1.3 | 0.4 |
| Output head | 1.5 | 1.1 |
| Rest | 0.3 | 0.5 |
| Total | about 28 | about 12 |

The same model, each fix added to the ones above it (two rounds each, tok/s):

| Build | Prompt | Decode | Decode, 4 agents |
|---|---:|---:|---:|
| Before | 118–150 | 33–40 | 66–79 |
| Interleaved kernels, still one thread per expert | 304, 316 | 40, 47 | 80, 94 |
| + rows of all experts shared over all threads | 369, 389 | 46, 47 | 96, 97 |
| + AVX-512 | 557, 506 | 59, 48 | 119, 109 |
| + SIMD activation quantisation and SiLU | 580, 658 | 52, 56 | 118, 121 |
| + SIMD attention | 710, 644 | 57, 54 | 132, 151 |
| + threads that stay awake between regions | 798, 813 | 120, 127 | 237, 245 |

Order matters in such a list: the last step gains most because the ones above it had made each
region so short that waking a thread took longer than the work.

### Quality

Exact 4-bit perplexity, before and now (same weights; the sums are rounded in a different order):

| Model, text | Before | Now |
|---|---:|---:|
| OLMoE, WikiText-2 test, first 60,000 characters, 2,048 scored tokens | 7.761 | 7.784 |
| OLMoE, WikiText-2 test, 60,000 characters from the middle, 2,048 scored tokens | 8.254 | 8.196 |

The two texts move in opposite directions by less than 1%, so this looks like rounding noise.
TinyMixtral is only used for speed: it is a barely trained merge, with perplexity above 1,000 in
llama.cpp and Tidal alike.

### Streaming from the SSD

3.2 GB memory cap (cgroup v1, file pages evicted before each run), OLMoE, top 4 refined, 500 MB
cache, 50 MB per token; llama.cpp with mmap and repacking off, since repacked weights do not fit
([capped.sh](results/ram-speed/capped.sh)):

| Round | | Before | Now | llama.cpp Q4_K_M |
|---|---|---:|---:|---:|
| 1 | `run`, 128 tokens: tok/s | 15.1 | 23.0 | 14.3 |
| 2 | | 14.1 | 24.2 | 16.1 |
| 3 | | 16.2 | 23.3 | 15.5 |
| 1 | `ppl`, 1,280 scored tokens: perplexity (tok/s) | 7.30 (13.4) | 7.35 (20.0) | |
| 2 | | 7.32 (13.2) | 7.37 (19.9) | |
| 3 | | 7.30 (13.5) | 7.30 (19.8) | |

Faster compute alone made this worse: a layer finished before its reads did, top experts refined
in time fell from 85% to 67% and perplexity rose from 7.8 to about 8.1 (12,000 characters,
uncapped). Now experts whose planes are still loading run last, and a step waits up to 2 ms per
layer for them (`--wait-us`). Uncapped, 1,024 scored tokens, two runs each:

| `--wait-us` | Top experts refined | Perplexity | Decode tok/s |
|---:|---:|---:|---:|
| before this change | 85.0%, 84.9% | 7.81, 7.72 | 13.4, 13.6 |
| 0 | 70.1%, 71.9% | 8.13, 7.96 | 27.6, 24.7 |
| 1000 | 82.2%, 82.5% | 7.80, 7.87 | 21.7, 21.5 |
| 1500 | 84.5%, 83.9% | 7.84, 7.85 | 21.1, 21.1 |
| 2000 (default) | 87.2%, 86.6% | 7.77, 7.76 | 20.0, 19.9 |

Tried and dropped: predicting two or three layers ahead (+3 to +6 points refined at `--wait-us 0`),
eight reader threads, and three compute threads.

### Fetching weights ahead

The kernels now ask for weights 1 KB before they use them, two or three vectors share one unpacking
as four already did, and the router (512 KB of f32 per layer on OLMoE) is read by all threads.
`rambench PACK 4 64 64 3`, three alternating rounds, medians, tok/s
([raw](results/ram-speed/fetch-ahead.txt)):

| Model | Work | Before | Now |
|---|---|---:|---:|
| OLMoE | Decode | 35.6 | 45.0 |
| | Decode, 4 agents | 63.8 | 80.8 |
| TinyMixtral | Decode | 110 | 133 |
| | Decode, 4 agents | 215 | 260 |

Prompt speed stays the same within noise: its passes are limited by arithmetic, not memory.

Attention fetches keys and values ahead as well. With 768 to 1,024 tokens of context (`ppl --ctx
1024 --prefix 768 --mode full`, OLMoE, median of three alternating rounds,
[raw](results/ram-speed/fetch-ctx1024.txt)), decode went from 25.9 to 29.7 tok/s with the weights
and to 34.9 with attention too. Perplexity is identical to the last digit: only the order of
memory reads changes.

### Long prompts

Every token of a prompt attends to all tokens before it. Tidal used to unpack the packed KV cache
again for each of them; now up to 72 consecutive tokens share one unpacking and go over it as a
matrix product. One prompt in one pass, everything in RAM, tok/s. OLMoE: medians of three
alternating rounds ([raw](results/ram-speed/long-prompts.txt), `old` before, `new` now). Marco-Nano:
two rounds, one for "Before" ([raw](results/ram-speed/kv-formats.txt)). llama.cpp runs Q4_K_M with
`llama-bench`.

| Model | Prompt | Before | Now | llama.cpp |
|---|---:|---:|---:|---:|
| OLMoE | 512 | 220 | 234 | 80 |
| | 1,024 | 168 | 210 | 65 |
| | 4,096 | 78 | 153 | 67 |
| Marco-Nano-Instruct (Qwen3 mixture, 8B) | 256 | 222 | 252, 351 | 160 |
| | 4,096 | 59 | 171, 185 | 100 |

Writing is unchanged at these lengths: with one token at a time there is nothing to share.

### 8-bit keys, 4-bit values

The 4-bit KV cache broke Qwen3 mixtures. They normalise each head's keys, and a few key dimensions
end up about 40 times larger than the rest: in Huihui-MoE-0.8B's first layer the largest `k_norm`
weight is 96 and the median 2.3. Fifteen steps across that range leave nothing for the other
dimensions. Keys now take 8 bits and values stay at 4 (`--kv k8v4`, the default). Perplexity with
each format, 512 scored tokens on each of two WikiText-2 excerpts
([raw](results/ram-speed/kv-formats.txt)):

| Model | `q4` | `k8v4` | `f32` |
|---|---:|---:|---:|
| Marco-Nano-Instruct 8B, 4-bit | 246, 233 | 12.0, 13.6 | 11.8, 13.6 |
| Huihui-MoE-0.8B, 4-bit | 411, 524 | 22.1, 30.1 | 22.1, 29.6 |
| OLMoE, 2-bit | 10.13, 9.95 | 10.03, 9.77 | 9.98, 9.73 |

It writes as fast as `q4` and up to 60% faster than `f32`. The cost is 40% more KV memory than
`q4`: 57 KB per token instead of 41 KB on OLMoE, or 235 MB instead of 168 MB for 4,096 tokens
(`f32`: 1,074 MB). Dividing keys by the `k_norm` weights before storing them in 4 bits (and
multiplying queries by the same) recovered most of the loss but not all: 29.6 on Huihui-MoE, and
OLMoE got 1.5% worse. Tables above this section used `q4`.

### Answers on long prompts (December 23)

The [task benchmark](#rerun-after-43-in-ram-speed-change) seemed to show #43 losing retrieval answers
that perplexity does not show. The same 96 prompts, scored twice: right answers, and minus the log of the
odds each build gives the right code (`answer_nll` in `tidal gen`; lower is better), which can be
compared prompt by prompt. Main 2c7dcd6, OLMoE, this VM
([raw](results/ram-speed/retrieval-odds.txt)):

| Pack and KV | Right | Answer NLL | Against the second row, prompt by prompt |
|---|---:|---:|---:|
| llama.cpp Q4_K_M | 69/96 | 1.34 | +0.05 ± 0.09 |
| default scales, `--kv f32` | 71/96 | 1.29 |  |
| default scales, `--kv f32`, kernels from before #43 | 68/96 | 1.28 | -0.01 ± 0.04 |
| default scales, `--kv k8v4` (default since #47) | 66/96 | 1.36 | +0.06 ± 0.05 |
| default scales, `--kv q4` | 63/96 | 1.69 | +0.39 ± 0.10 |
| `--quant search`, `--kv k8v4` | 62/96 | 1.64 | +0.34 ± 0.10 |
| `--quant search`, `--kv q4` (what the benchmark ran) | 55/96 | 1.99 | +0.69 ± 0.13 |

- #43 is not the cause. On the benchmark's own pack the build before it and today's with the same
  4-bit KV give the right code equal odds (-0.05 ± 0.12 over 48 prompts), and with exact KV its
  kernels match the older ones. A change of rounding alone moves one prompt's odds by a factor of
  three there, so the gap between 64 and 54 right looks like chance.
- 4-bit keys cost answers (+0.33 to +0.35 ± 0.11). #47 replaced them with 8-bit keys; what the
  4-bit values still cost is within the noise.
- `--quant search` costs answers too when experts run in exact 4-bit (+0.28 ± 0.09): it gives up
  4-bit error for a better 2-bit base. With default scales Tidal is level with llama.cpp here.
- The 2-bit base alone does worse with `--quant search` as well: 40 right against 57 with default
  scales (+0.66 ± 0.22), though its perplexity is 5% better. Tool calls and code do not tell the two
  apart (4-bit: 93 and 92 of 110 right, 2-bit: 80 and 80;
  [scores](results/ram-speed/scales-tasks.txt)). The README and the laptop kit now pack with default
  scales. Packs made before keep working.

`default_kv_finds_one_record_among_a_thousand` (in `kv.rs`, run by CI) now holds the default cache
to this: one record among a thousand similar keys, where 4-bit keys change the odds of the right
record by 31% and 8-bit keys by 1%.

`tidal gen --kv f32` also no longer grows past RAM. Nothing leaked: the shared-prefix pool kept up to
4,096 blocks of 16 tokens whatever their size, which is 17 GB of exact KV for OLMoE. It now keeps as
many blocks as fit 1 GiB.

### More threads than free cores (December 23)

The first laptop run fell from 32 to 17 tok/s going from 4 to 8 threads. A region used to end only
when every worker had checked in, so a worker without a core stopped everyone. It now ends when its
chunks are done, and threads that wait offer their core to others. OLMoE at 4-bit, one agent, 4
cores, median of 5 runs of 32 tokens ([raw](results/ram-speed/busy-cores.txt)):

| Threads | Other programs keeping a core busy | Before | After | llama.cpp |
|---:|---:|---:|---:|---:|
| 4 | 0 | 44 | 44 | 21 |
| 8 | 0 | 18 | 42 | 11 |
| 4 | 2 | 12 | 26 | 1 |
| 8 | 2 | no run finished in 60 s | 28 | 9 |

Two changes did it, about half each: not waiting for workers that never started, and giving up the
core (`yield`) every few microseconds while waiting instead of every few hundred. This VM's four
CPUs stand in for a busy laptop; the laptop itself has not been measured with the change.

`tidal bench --warm on` reads every refinement before the clock starts, as `llama-bench` does with
its warmup run. Without it, a 128-token run counts the first read of each expert from the SSD.

### Limits

Decode cannot go faster than RAM delivers the weights it reads. Four threads read 35 to 50 GB/s
here (three runs, [raw](results/ram-speed/memory-read.txt)). An exact 4-bit OLMoE token reads
about 0.75 GB, so the ceiling is roughly 47 to 67 tok/s, and Tidal is at 45. TinyMixtral reads about
0.24 GB, a ceiling of roughly 150 to 210 tok/s, and Tidal is at 133. Several agents in one pass
share the dense weights and any expert they have in common, so their total can go higher. A laptop
with one DDR5-5600 module has a theoretical 44.8 GB/s, so OLMoE cannot pass about 60 tok/s there
at exact 4-bit, one token at a time, in any engine.

## Whole forward pass on the GPU (December 22)

`--gpu-graph on` (one ggml graph per batch, see HARDWARE.md) against the CPU, OLMoE-1B-7B
(`--dense q4k --quant search` pack), first 12,000 characters of WikiText-2, 512-token windows,
last 256 tokens of 2 windows scored, exact 4-bit experts (`--mode full`), f32 KV on the CPU, f16 on
the GPU:

| Path | Perplexity | Top-1 |
|---|---:|---:|
| CPU | 7.746 | 58.0% |
| GPU, whole forward pass (Mesa lavapipe) | 7.754 | 57.6% |

In Tidal mode it generates the same kind of text and reached 80% of top-2 uses refined within 48
tokens. lavapipe runs Vulkan on the CPU, so its speed (1.8 tok/s) says nothing about a GPU. Speed on
the Radeon 820M is not measured; expected near llama.cpp's own Vulkan speed, since the graph and
kernels are the same kind, but that is an estimate until the PC kit runs.

## Task benchmark against llama.cpp (December 22)

Same VM, 4 threads. The same prompts go to both engines as the same token ids, greedy, same
maximum length and stop string, prompt-prefix reuse on in both (Tidal's prefix cache,
llama.cpp's `cache_prompt`). Tidal: OLMoE `--dense q4k --quant search` pack. llama.cpp: built from
source (commit in [provenance](results/task-bench/provenance.json)), allenai's GGUF files, default
`llama-server` settings. Prompts from `tools/bench/make_tasks.py`:

- **tool**: 80 of the tool-call tasks above as plain 8-shot prompts; correct means every argument
  matches, valid means one JSON call with the right argument types;
- **retrieval**: 24 lists of 40 or 80 records (about 1,000 or 2,000 tokens), one access code
  asked for;
- **code**: 30 short Python functions from a signature and docstring, run against unit tests.

Accuracy with Wilson 95% intervals; differences against Tidal 4-bit are paired bootstrap 95%
intervals. Raw outputs, manifests and file hashes: [results/task-bench/](results/task-bench/).

First build: main d7dc157 with #18, #20 and #25, pack made before #38 changed the scale search
([runs/](results/task-bench/runs/)).

| Engine | Tool | Retrieval | Code | Decode tok/s | Prefill tok/s | Peak RAM |
|---|---|---|---|---:|---:|---:|
| llama.cpp Q4_K_M | 81% (65/80) | 92% (22/24) | 97% (29/30) | 17–21 | 48–79 | 8.0 GB |
| Tidal 4-bit, all planes in RAM | 79% (63/80) | 83% (20/24) | 87% (26/30) | 13–16 | 28–36 | 3.9 GB |
| Tidal, 200 MB refinement cache (default mode) | 88% (70/80) | 83% (20/24) | 83% (25/30) | 12–14 | 20–30 | 2.8 GB |
| llama.cpp Q2_K | 64% (51/80) | 63% (15/24) | 67% (20/30) | 19–25 | 51–85 | 4.7 GB |
| Tidal 2-bit (base planes only) | 61% (49/80) | 38% (9/24) | 30% (9/30) | 13–20 | 30–46 | 2.6 GB |

- llama.cpp Q4_K_M is ahead of Tidal 4-bit on every family, by 2.5 (tool, interval -3.8 to
  +10.0), 8.3 (retrieval, 0 to +20.8) and 10.0 points (code, 0 to +23.3), and faster: decode
  1.3x, prefill 1.7–2.6x. The rerun below looks for the cause.
- Tidal's default mode with a 200 MB cache matched or beat Tidal 4-bit (tool +8.8 points, interval
  +1.2 to +17.5; retrieval equal; code -3.3) in 2.8 GB, a third of llama.cpp Q4_K_M's peak. With
  80 tasks a few flipped tokens move tool accuracy by several points, so read "matched", not
  "better".
- Tidal's 2-bit floor alone is far below llama.cpp's Q2_K on retrieval and code (-25 and -37
  points). Q2_K mixes in higher-bit tensors; Tidal's floor is meant to be refined, not used alone.
- Peak RAM is the engine process's maximum resident set on two retrieval prompts
  ([memory/](results/task-bench/memory/)). For llama.cpp it includes the model file pages it
  touched while loading and the weights it repacks for AVX-512, so its steady state is lower.
- Speed ranges are over the three families; the VM drifts about 10% between runs.

### Rerun after #38, and where the 4-bit gap comes from

Build: main 8d1ac08 with #38, packs remade with #38's scale search
([runs-after-38/](results/task-bench/runs-after-38/), scored in
[score-after-38.txt](results/task-bench/score-after-38.txt)). llama.cpp Q4_K_M is the first build's
run (same llama.cpp commit and file).

| Engine | Tool | Retrieval | Code | Decode tok/s | Prefill tok/s |
|---|---|---|---|---:|---:|
| llama.cpp Q4_K_M | 81% (65/80) | 92% (22/24) | 97% (29/30) | 17–21 | 48–79 |
| llama.cpp, every tensor Q4_K (`--pure`) | 84% (67/80) | 88% (21/24) | 93% (28/30) | 21–26 | 57–85 |
| Tidal 4-bit | 79% (63/80) | 83% (20/24) | 90% (27/30) | 14–17 | 32–42 |
| Tidal 4-bit, 6-bit (Q6_K) dense weights | 79% (63/80) | 83% (20/24) | 80% (24/30) | 14–18 | 38–45 |
| Tidal 4-bit, scales searched for the 4-bit error only | 75% (60/80) | 83% (20/24) | 90% (27/30) | 13–16 | 32–41 |
| Tidal, 200 MB refinement cache | 80% (64/80) | 83% (20/24) | 77% (23/30) | 15–18 | 23–44 |

- #38 moved Tidal 4-bit by one code task. The gap to Q4_K_M is now 2.5, 8.3 and 6.7 points
  (paired intervals 0 to +6.2, -8.3 to +25, 0 to +16.7).
- Per question, both engines get the same token ids, decode greedily and are scored by the same
  code. Tidal's outputs are well formed; its misses are wrong values (a time an hour off, 27 for
  29, a dropped note), and llama.cpp misses three tool tasks that Tidal gets. So the gap is in the
  weights, not in tokens, templates, sampling or scoring.
- Not the 6-bit parts of Q4_K_M: llama.cpp with every tensor at Q4_K scores about the same
  (+2.5, -4.2, -3.3 points against Q4_K_M), and Tidal with 6-bit dense weights does not gain.
- Expert weight error ([weight-error.txt](results/task-bench/weight-error.txt)): on 36 sampled expert matrices (layers 0, 7, 15), Tidal's packed 4-bit has
  1.6x the relative squared error of Q4_K (0.0084 against 0.0052). Searching the scales for the
  4-bit error alone, without also serving the 2-bit base, cuts it to 0.0070; 32-weight groups
  instead of 64 (what Q4_K uses, at the same 4.5 bits per weight) cut plain rounding error by 25%.
- But removing the first of those did not move the tasks (tool -3, others equal), so at this
  sample size weight error of this size does not show up. The two llama.cpp 4-bit formats differ
  from each other by as much as Tidal differs from them. Read the gap as small and not yet
  significant; 134 tasks cannot separate it from noise. 32-weight groups are the one untested
  lever, and would change the pack format.
- The 200 MB run's first-build tool score (88%) did not repeat (80%); Tidal mode is not
  bit-for-bit repeatable, because what is refined depends on timing.
- Speed: see the rerun after #43 below.

### Rerun after #43 (in-RAM speed change)

Build: main f29117a, same pack as the second build ([runs-after-43/](results/task-bench/runs-after-43/),
[score-after-43.txt](results/task-bench/score-after-43.txt)); llama.cpp Q4_K_M rerun in the same slot.

| Engine | Tool | Retrieval | Code | Decode tok/s | Prefill tok/s |
|---|---|---|---|---:|---:|
| llama.cpp Q4_K_M | 81% (65/80) | 92% (22/24) | 97% (29/30) | 17–21 | 51–81 |
| Tidal 4-bit | 74% (59/80) | 63% (15/24) | 87% (26/30) | 25–32 | 45–151 |
| Tidal, 200 MB refinement cache | 80% (64/80) | 63% (15/24) | 83% (25/30) | 19–23 | 24–148 |

- Tidal 4-bit now decodes about 1.5x faster than llama.cpp Q4_K_M on every family (it was 0.8x),
  and prefills long prompts (retrieval, about 1,000–2,000 tokens) 1.9x faster.
- Retrieval fell from 20 to 15 of 24 on the same pack. On 96 new retrieval prompts
  ([retrieval-96/](results/task-bench/retrieval-96/), seed 12; rerun commands in its [README](results/task-bench/README.md)): before #43 64, after 54,
  llama.cpp Q4_K_M 68. With the full-precision KV cache (`--kv f32`) #43 scores 59, so about half of
  the loss comes from its 4-bit KV attention path; the rest is not yet traced (with its new kernels
  off, 17 of the first 24 against 15). Perplexity on the same records barely moves (9.53 before,
  9.54 after, 11,616 tokens, [ppl-retrieval-text.txt](results/task-bench/runs-after-43/ppl-retrieval-text.txt)),
  so the loss shows up only when the answer must be copied exactly from far back.
  Traced since: see [Answers on long prompts](#answers-on-long-prompts-december-23).
- With `--kv f32`, one `tidal gen` process over 96 retrieval prompts grew past the VM's 15 GB and
  was killed after 57 prompts; the remaining 39 alone peaked at 10.8 GB.

## ESPA techniques (December 23)

Same VM (4 vCPUs, 4 threads), OLMoE-1B-7B, default-scales pack, against main 53fd736. What each
technique is and where it comes from: [DESIGN.md](DESIGN.md#what-came-from-espa). Raw files and
commands: [results/espa/](results/espa/). Not measured on a laptop yet.

**Long chats: `serve --trim-to 0.6` and `--ahead`.** One agent, with a `session_id`, keeps a 2,048-token context full;
each turn adds a tool result, and the client pauses between turns as a tool run would. On main
the client has to drop the oldest messages itself on every turn, so the prefix cache never matches
past the opening. Time to the first token, mean / worst turn:

| Setting | main, client trims each turn | `--trim-to 0.6 --ahead off` | `--trim-to 0.6` |
|---|---:|---:|---:|
| 1 agent, all in RAM, 2 s pause | 6.64 / 7.06 s | 1.71 / 5.03 s | 1.28 / 3.38 s |
| 1 agent, all in RAM, 10 s pause | not run | not run | 0.76 / 0.83 s |
| 1 agent, 300 MB cache over SSD, 10 s pause | 6.30 / 6.49 s | 1.87 / 5.15 s | 1.07 / 1.13 s |
| 3 agents, all in RAM, 10 s pause | 19.06 / 19.89 s | 5.11 / 15.16 s | 3.50 / 7.89 s |

The first two columns do no work in the pause, so its length doesn't matter to them.

The cost: a cut drops up to 40% of the old turns at once, so on average the model sees less of the
chat than with the smallest cut each turn. `usage.tidal_dropped_messages` tells the client how
much. The work in the pause uses the CPU while the tool runs; a request that arrives waits for at
most one chunk of it (64 tokens in RAM, 256 over SSD).

**Reading the next layer in prefill: `--prefill-ahead`, on by default.** Exact prefill tok/s with a
300 MB refinement cache, medians of alternating runs: 32-token prompts 41.6 off, 41.8 on; 128
tokens 116.0 and 130.2 (+12%); 512 tokens 206.6 and 212.1 (+3%). In an earlier round on a slower
disk, 32-token prompts gained 19% and 128-token prompts 21% (`pre-v1.jsonl`). With 150 MB the cache
can't hold two layers and it stays out of the way (108.3 and 109.0); an earlier rule that didn't
check this lost 26% there (`pre-v1.jsonl`). Outputs in exact mode are identical (tested).

**Fewer experts in decode: `--max-experts N`, off by default.** 4-bit, everything in RAM, medians of
three rounds; tasks as in the [task benchmark](#task-benchmark-against-llamacpp-december-22):

| Experts per token | Decode tok/s | Perplexity | Tool | Retrieval | Code |
|---|---:|---:|---:|---:|---:|
| 8 (all) | 49.1 | 11.29 | 68/80 | 23/24 | 29/30 |
| 6 | 58.4 (+19%) | 11.70 (+3.6%) | 67/80 | 23/24 | 27/30 |
| 5 | 61.8 (+26%) | 12.43 (+10%) | 66/80 | 23/24 | 27/30 |
| 4 | 68.0 (+38%) | 13.59 (+20%) | | | |

Code loses 2 of 30 with 6 or 5 experts (paired interval -16.7 to 0 points), too few tasks to tell
from chance, so the option stays off. LUMI scales the kept weights up to the original sum; at 6
experts that gave perplexity 7.93 against 7.66 without (all 8: 7.48; a different text cut).

Checked again after merging main ecca377 (three alternating rounds, 576 scored tokens): decode 52.2
tok/s on main, 53.0 here and 62.5 with `--max-experts 6`, with the same perplexity as main when the
option is off; first token after 5.78 s on main and 1.05 s here (1 agent in RAM, 5 s pause here).

**Tried and dropped.**

- *Moving the KV after a cut instead of reading again.* The first token came after 178 ms instead of
  2,015, but only 20 of 48 lookups in the kept text were right, against 39 when it was read again.
  The loss grows with the size of the cut: with 1, 5, 15 and 30 of 72 records dropped, 8, 6, 4 and
  3 of 8 were right (read again: 7 each). After four cuts in a row it was 0 of 6 (read again: 5).
  Reading the first 32 or 128 moved tokens again didn't help. Perplexity on ordinary text hardly
  moved (+0.006 nats per token), so perplexity alone hides this. ESPA's paper leaves the effect of
  moving on answers to future work.
- *An anchor slot per layer*, never evicted (300 MB cache): perplexity 8.12 and 8.04 without, 8.07
  and 8.12 with one slot, 8.08 and 8.19 with three. No gain.

## Not measured yet

- TPU, Trainium/Inferentia (`pjrt`) and 3FS (`hf3fs`) paths: built in CI, never run on that
  hardware. The GPU backend has run only on a software Vulkan driver (speed unknown on real
  GPUs). The NPU backend (HARDWARE.md) has only run emulated.
- Real laptop NVMe and Windows, including the power- and heat-aware budget's real readings.
- Energy per token, and the task benchmark on the laptop.
- magnitude itself as a baseline (it does not run OLMoE or Qwen3-MoE), and StrataFlux or RapidMoE.

## Launch rerun, bigger than RAM (December 22)

Commit d0b18f2, same kind of 4-core VM (Intel Xeon 2.30 GHz, AVX2, AVX-VNNI), 4 threads. Pack
`--dense q4k --quant search` plus `tidal profile`. llama.cpp commit 927f2a2 built from source,
allenai's Q4_K_M and Q2_K GGUFs. Each run in a 3.2 GB (3.2e9 bytes) cgroup v1 memory limit, the
file's pages evicted (`posix_fadvise` DONTNEED) before each run, peak usage confirmed at the cap.
Two alternating rounds. Text: first 12,000 characters of llama.cpp's `wiki.test.raw`, context 512,
second half of each window scored (1,280 tokens). Raw: [results/launch-dec22/](results/launch-dec22/).

| Run | Round 1 | Round 2 |
|---|---:|---:|
| Tidal `ppl`, top-4, 500 MB cache, 50 MB/token: perplexity | 7.278 | 7.352 |
| same run: decode tok/s, SSD MB/token | 16.6, 37.3 | 17.9, 37.4 |
| Tidal `run`, 256 tokens, same settings: tok/s | 19.29 | 18.39 |
| llama.cpp Q4_K_M, `llama-bench -n 256 --repack 0 -lm mmap`: tok/s | 18.71 | 19.18 |
| llama.cpp Q2_K, same: tok/s | 31.81 | 30.97 |

llama.cpp perplexity, same text, in RAM: Q4_K_M 6.9145, Q2_K 8.7916. With `--repack 1` (the
default), llama-bench was killed by the cgroup's OOM killer (3.1 GB anonymous memory).

Tighter caps, one run each, 128 tokens: llama.cpp Q4_K_M 18.49 tok/s at 3.2 GB, 18.49 at 2.8 GB,
15.93 at 2.5 GB; Tidal top-4 18.77 at 2.8 GB (300 MB cache), 20.29 at 2.6 GB (150 MB cache,
perplexity not measured).

Result: on this VM, under a memory cap, Tidal and llama.cpp Q4_K_M decode at about the same
speed, and llama.cpp's perplexity is about 5% lower. The December 21 figure of 9.1 tok/s for
llama.cpp under the cap did not reproduce.

## Guessing ahead (December 23)

`tidal gen --draft 8` against `--draft 0` on the task benchmark's tool calls and code, everything
in RAM, this VM (4 vCPUs of an Intel Xeon at 2.3 GHz), OLMoE at exact 4-bit, two rounds in opposite order. How it works:
[DESIGN.md](DESIGN.md#guessing-ahead---draft-n). Raw files: `results/guess-ahead/`.

| Tasks | tokens per pass | tok/s without | tok/s with | same text |
|---|---|---|---|---|
| 80 tool calls | 2.2 | 34.2, 33.7 | 38.9, 42.9 | 80 of 80 |
| 30 code | 1.15 | 34.1, 36.1 | 38.4, 33.5 | 30 of 30 |

So about a fifth faster on tool calls. On code the two rounds disagree in sign: no measurable
difference. A pass here takes 33 ms at 550 tokens of context and 11 to 15 ms more per guess
(`examples/passcost.rs`), a third to a half of a pass each, which is why 2.2 tokens per pass buy only that much.
llama.cpp was not run with its own lookup drafts, so this is no comparison with it.

The whole-pass GPU graph (`--gpu-graph`) runs guesses too; that was checked on software Vulkan
only, for right answers and not for speed. `tidal run --draft 8` prints what a pass and each
guess cost on the machine it runs on.

## Models bigger than memory (December 23, development build)

Qwen3-Next-80B-A3B-Instruct (512 experts, 48 layers), packed from the BF16 GGUF into Tidal's 2+2-bit
layout: base 24.16 GB, refinement 19.33 GB, the rest 2.10 GB. Cloud VM with 16.9 GB of memory, 4 vCPU,
local disk about 2.4 to 3.0 GB/s ([disk-speed.jsonl](results/big-model-dec23/disk-speed.jsonl)).
Tidal: development build with the unreleased GGUF model support and `TIDAL_BASE=paged` (the base
copy is paged from the SSD too). llama.cpp: `llama-server`, Q4_K_M, 4 threads. Each request: a
128-token prompt, 64 tokens written; 9 warm requests per engine (medians, lowest-highest). Commands:
[cfg80.txt](results/big-model-dec23/cfg80.txt); summary: [summary80.md](results/big-model-dec23/summary80.md)
(made by `sum.py` from `res80.jsonl`, `res80-llama.jsonl` and `res80-q2.jsonl`).

| Engine | Writing tok/s | Reading tok/s | SSD MB per written token | Perplexity (1,024 tokens) |
|---|---:|---:|---:|---:|
| llama.cpp Q4_K_M `--no-repack` | 3.3 (3.0-3.5) | 8.0 (7.0-9.4) | 134 | 3.77 |
| llama.cpp Q4_K_M, 8 threads | 2.2 (1 run) | 8.2 | 122 | |
| llama.cpp Q4_K_M, default (repacking on) | exited | | | |
| llama.cpp Q4_K_M `--no-repack`, 12 GB limit | 3.0 (2 runs) | 6.3 | 211 | |
| llama.cpp Q4_K_M `--no-repack`, 8 GB limit | 2.6 (2 runs) | 5.8 | 321 | |
| llama.cpp Q2_K (29.2 GB) `--no-repack` | 6.1 (5.7-7.0) | 11.9 | 31 | 5.00 |
| llama.cpp Q2_K, 12 GB limit | 5.0 (2 runs) | 9.6 | 90 | |
| llama.cpp Q2_K, 8 GB limit | 3.8 (2 runs) | 8.2 | 169 | |
| llama.cpp Q2_K (29.2 GB) `--no-repack` | 6.1 (5.7-7.0) | 11.9 (7.2-14.3) | 31 | 5.00 |
| llama.cpp Q2_K `--no-repack`, 12 GB limit | 5.0 (2 requests) | 9.6 | 90 | |
| llama.cpp Q2_K `--no-repack`, 8 GB limit | 3.8 (2 requests) | 8.2 | 169 | |
| llama.cpp Q4_K_M `--no-repack`, 12 GB limit | 3.0 (2 requests) | 6.3 | 211 | |
| llama.cpp Q4_K_M `--no-repack`, 8 GB limit | 2.6 (2 requests) | 5.8 | 321 | |
| Tidal exact 4-bit | 5.9 (5.3-6.9) | 14.3 (12.5-16.1) | 111 | 3.87 |
| Tidal 4-bit within SSD budget, 1 GB cache | 8.1 (7.1-8.7) | 15.1 (13.8-16.5) | 26 | 4.14 |
| Tidal 2-bit only | 10.0 (8.1-11.3) | 28.8 (24.7-38.7) | 9 | 5.44 |
| Tidal exact 4-bit, 12 GB limit | 5.5 (2 runs) | 11.8 | 114 | |
| Tidal exact 4-bit, 8 GB limit | 4.8 (2 runs) | 11.4 | 150 | |
| Tidal budget, 8 GB limit | 6.7 (2 runs) | 11.5 | 70 | |

llama.cpp's Q2_K writes as fast as exact 4-bit in Tidal without a limit, but its perplexity is 5.00
against 3.87; the budgeted mode is ahead of it on both. Tidal and llama.cpp ran one after the other
here, not in turns, because the disk does not hold both copies.

Not measured: a laptop. A current download
cannot run this model until the GGUF support is merged.

Bienenelfe-Mini (11.9B mixture) at 5 GB, and in RAM: raw `bienenelfe-lowmem.jsonl` and
`bienenelfe.jsonl` in the same folder. At 5 GB Tidal wrote 19.7 to 25.0 tok/s against 2.7 to 8.2
for llama.cpp's Q4_K_M, with perplexity 15.54 against 12.84 (Tidal mixed 2- and 4-bit experts).

### Qwen3-30B-A3B with the base on the SSD

December 23, the `--base ssd` build (commit 95eda12), Tidal packs from the original weights
(`tidal pack --dense q4k`, 17.4 GB), llama.cpp b13604 built natively, unsloth's Q4_K_M (18.6 GB) and
Q2_K (11.3 GB). Same 16.9 GB machine and disk as above, 4 threads. Engines took turns, 3 rounds (2
without a limit), page cache dropped before each start, 128-token prompts, 64 tokens written.
Medians of the warm requests (lowest-highest); the limit counts the page cache of the model file.
Made with [tools/bench/capped.py](../tools/bench/capped.py); raw:
[qwen3-30b.jsonl](results/big-model-dec23/qwen3-30b.jsonl).

| Memory limit | Engine and setting | Writing tok/s | Reading tok/s | SSD MB per written token |
|---:|---|---:|---:|---:|
| 6 GB | llama.cpp Q4_K_M | 3.0 (2.2-4.0) | 12.9 | 249 |
| 6 GB | llama.cpp Q2_K | 4.8 (3.8-6.5) | 22.6 | 120 |
| 6 GB | Tidal exact 4-bit, `--base ssd` | 6.4 (5.0-7.3) | 24.3 | 146 |
| 6 GB | Tidal within the SSD budget, `--base ssd` | 9.2 (6.0-9.9) | 26.6 | 77 |
| 12 GB | llama.cpp Q4_K_M | 6.0 (5.7-6.4) | 11.7 | 48 |
| 12 GB | llama.cpp Q2_K (all in RAM) | 9.5 (9.0-10.2) | 61.1 | 0 |
| 12 GB | Tidal exact 4-bit, `--base ram` | 8.1 (6.2-13.1) | 40.9 | 97 |
| 12 GB | Tidal exact 4-bit, `--base ssd` | 8.3 (7.2-11.1) | 37.6 | 85 |
| 12 GB | Tidal within the SSD budget, `--base ram` | 14.0 (12.9-15.6) | 42.7 | 21 |
| none | llama.cpp Q4_K_M | 7.9 (6.8-8.4) | 37.3 | 5 |
| none | llama.cpp Q4_K_M, default repacking | 5.7 (4.9-6.3) | 25.5 | 52 |
| none | llama.cpp Q2_K, default repacking | 12.0 (11.7-12.5) | 50.6 | 0 |
| none | Tidal exact 4-bit, `--base ram`, 4 GB cache | 13.5 (13.1-13.6) | 56.4 | 19 |

llama.cpp ran with `--no-repack` where nothing else is said: its default copies the weights it
repacks into private memory, which was killed at 6 GB with Q4_K_M. Tidal's cache was 1.5 GB
(`--base ssd`, exact), 0.8 GB (`--base ssd`, budget) and 1.2 GB (`--base ram` at 12 GB).

Perplexity on WikiText-2 (8 windows of 512 tokens, second half scored, 2,048 tokens; raw:
[ppl30.jsonl](results/big-model-dec23/ppl30.jsonl),
[ppl30-llama.txt](results/big-model-dec23/ppl30-llama.txt)):

| Engine and setting | Perplexity |
|---|---:|
| llama.cpp Q4_K_M | 8.75 |
| Tidal exact 4-bit | 9.13 |
| llama.cpp Q2_K | 9.52 |
| Tidal within the SSD budget, 6 GB limit, exact prompt (as in the speed table) | 9.96 |
| same, prompt under the budget too (`--prefill decode`) | 11.33 |
| Tidal 2-bit only | 13.99 |

What it says:

- At 6 GB, a third of the 4-bit file, exact 4-bit in Tidal writes about twice as fast as Q4_K_M and
  is faster than Q2_K on the median (the ranges overlap), with text between the two.
- The budgeted mode is the fastest at 6 GB, but its text scores worse than Q2_K's.
- At 12 GB, where Q2_K fits in RAM, Q2_K writes a little faster than exact 4-bit in Tidal and reads
  prompts about 1.5 times as fast. Tidal's text is better.
- With the base in RAM this model needs about 10.5 GB (sizes added up). `--base ssd` gave the same speed at 12 GB.
- One cloud machine with a disk of about 2.9 GB/s, short prompts and answers. Not measured: a
  laptop, Windows, several agents, long prompts.
