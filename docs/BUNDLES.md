# Channel bundles

Can part of an expert's refinement, arriving in time, beat a whole-expert refinement that
arrives late, or none? We measured this on OLMoE-1B-7B with a real SSD deadline trace, then
built it into Tidal behind a flag. Short answer:

- **On this machine the deadline almost never binds.** A whole 1.5 MiB refinement reads in
  0.63 ms; the look-ahead window is 3.5 ms. In real Tidal decode, the top expert's refinement was
  still in flight at its layer only 0.6% of the time. What limits quality is **SSD bytes** (the
  per-token budget and the cache), not latency.
- **Per byte, bundles win clearly.** Wherever whole-record reads are short of bytes (top-2 or
  top-4 candidates at a 25 MB/token budget, a 250 MB/s disk, a smaller budget, or 10x shorter
  windows), refining a few bundles of more experts gives lower perplexity than whole records.
  Where bytes are plentiful (top-1 at 25 MB/token, top-2 at 50 MB/token), whole records win.
- **In the engine** (top-2, 200 MB cache, 25 MB/token): WikiText-2 perplexity 9.98 -> 9.72 with
  26% less SSD traffic (22.8 -> 16.8 MB/token), at about 8% lower decode speed on a 4-core VM.
  Exact 4-bit quality of a bundle pack is unchanged (8.488 vs 8.488).

Bundles are off by default. Use them when the SSD is the bottleneck (slow disk, several agents,
larger `--refine-top`), not when it is idle.

## What a bundle is

A SwiGLU expert's output is a sum over its intermediate channels. A *bundle* is the low
(refinement) plane of 64 channels: their rows of gate and up and their columns of down. For OLMoE
that is 96 KiB, 1/16 of an expert's refinement. Channels outside the refined bundles run on their
2-bit base planes; with every bundle the expert is exactly the 4-bit expert.

Two pack changes, nothing else:

1. **Channel order.** Each expert's channels are permuted before quantisation, most important
   first, so a prefix of bundles is the most useful partial refinement. Importance is the
   calibrated change of the channel's output contribution,
   `E ||a_full_j Wd_full[:,j] - a_base_j Wd_base[:,j]||^2`, on real text (`tidal bundle-order`).
   The float expert is unchanged; only down's 64-column quantisation groups change. On OLMoE the
   top 64 of 1024 channels carry 33% of an expert's refinement error, while the best native
   64-channel group carries 11%, so the permutation matters.
2. **Bundle-major low records.** Bundle 0's gate rows, up rows and down columns, then bundle 1's,
   each padded to 4096 bytes. The first `n` bundles are one contiguous read. A complete record is
   converted back to the row-major layout when its last bundle lands, so fully refined experts
   use the normal kernels.

```sh
tidal pack --src OLMoE-1B-7B-0924 --out olmoe --dense q4k --quant search        # normal pack
tidal bundle-order --pack olmoe --text train.txt --out order.bin --seqs 32 --per-expert 64
tidal pack --src OLMoE-1B-7B-0924 --out olmoe-b16 --dense q4k --quant search --bundles 16 --channel-order order.bin
tidal run --pack olmoe-b16 --refine-top 2 --cache-mb 200 --bundles 4 --prompt "..."
```

`--bundles K` at run time extends a missing or partial refinement by `K` bundles per read and runs
the expert on the prefix that has arrived. The cache counts bundles, so partial refinements use
only the RAM they need.

## 1. SSD deadline trace (this VM)

`examples/channel_bundles.rs iobench`, O_DIRECT random reads on `low.bin`, virtio disk:

| Read | QD1 p50 | QD1 p99 | QD4 aggregate |
|---|---:|---:|---:|
| 96 KiB (1 bundle) | 65 us | 1.27 ms | 2.1 GB/s |
| 384 KiB (4 bundles) | 149 us | 0.82 ms | 2.8 GB/s |
| 1.5 MiB (whole record) | 628 us | 2.38 ms | 2.3 GB/s |

Fit used by the simulator: 45 us per request + 2.5 GB/s, one queue.

`channel_bundles trace`, real Tidal decode (top-2, 200 MB cache, 25 MB/token, 1,536 tokens):

- time from look-ahead to use (one layer): p10 3.03 ms, p50 3.46 ms, p90 4.00 ms; 16.7 tok/s
- the router's top expert was predicted as top by look-ahead 69% of the time, in its top 2 88%
- at its layer, the top expert's refinement was ready 71%, **in flight 0.6%**, absent 28%
  (never requested, budget spent, or evicted)

So with this disk a whole record that is requested arrives in time. The deadline question only
opens up on slower disks, shorter windows (GPU-speed compute), or many agents sharing the device.

## 2. Bundles vs whole vs none

Teacher-forced decode of 8 WikiText-2 test passages (1,280 scored tokens), experts computed by the
lab, SSD simulated in virtual time with the trace's per-layer windows and the device fit. Every
policy is non-blocking, so decode latency is the same for all of them; they differ in quality and
bytes. Routing held fixed to the exact run's choices ("fixed"), then normal. Perplexity (lower is
better) and KL to exact 4-bit. Top-1 candidate unless stated; budget 25 MB/token; cache 200 MB.

| Setting | none | whole record | bundles, 4 per read | bundles MB/token vs whole |
|---|---:|---:|---:|---:|
| fixed, this disk | 15.53 | **11.51** | 11.95 | 7.8 vs 17.2 |
| fixed, 1 GB/s + 100 us | | **11.64** | 11.95 | 7.8 vs 17.2 |
| fixed, 250 MB/s (budget 12) | | 13.11 | **11.97** | 7.8 vs 10.4 |
| fixed, windows 10x shorter | | 12.86 | **12.66** | 6.8 vs 13.7 |
| fixed, top-2 | | 11.83 | **11.47** | 16.7 vs 22.8 |
| fixed, top-2, budget 50 | | **11.04** | 11.47 | 16.7 vs 35.9 |
| fixed, top-4 | | 12.07 | **11.60** | 24.5 vs 23.6 |
| fixed, top-4, budget 50 | | 11.51 | **11.13** | 36.0 vs 47.8 |
| normal routing, this disk | 16.77 | **11.64** | 12.21 | 7.8 vs 17.0 |
| normal routing, 250 MB/s | | 13.77 | **12.50** | 7.8 vs 10.4 |

Same bytes (fixed routing, this disk, top-1): whole records under a smaller budget against
bundles at about the same traffic.

| Whole records | Bundles |
|---|---|
| 1.6 MB/token: 14.07 | 1 per read, 2.2 MB/token: **12.19** |
| 3.1 MB/token: 13.64 | 2 per read, 4.2 MB/token: **12.02** |
| 6.2 MB/token: 12.70 | 4 per read, 7.8 MB/token: **11.95** |

Other findings:

- **Order matters most.** 4 bundles with the calibrated channel order: 11.95; in the checkpoint's
  order: 12.70; native 64-channel groups ranked by score, no permutation: 12.12 (top-2: 11.85 vs
  11.47 calibrated). The pack permutation is worth its cost.
- **Whole record in importance-ordered chunks** (same bytes, 16 reads instead of one, use what
  arrived): equal to whole on this disk (11.48 vs 11.51), worse with 100 us per request (11.77 vs
  11.64). Per-request overhead eats the gain, so the engine reads `K` bundles per request.
- **Half of two experts vs one whole** (the report's pilot) is consistent: when bytes allow a whole
  top expert, it wins.

## 3. Replaying refinement decisions

The lab logs, for every token, layer and routed expert, which bundles it ran with. Replaying a
log reproduces perplexity and KL exactly, under fixed and normal routing.

Varying I/O timing (every read's time multiplied by a lognormal factor, sigma 0.4, two seeds),
normal routing, this disk:

| Policy | decisions changed | tokens whose log-prob moved > 0.1 | 64-token generations unchanged |
|---|---:|---:|---:|
| whole record | 0.005% (seed 1), 0 (seed 2) | 0.4%, 0 | 16/16 |
| chunked | 0 | 0 | 16/16 |
| bundles, 4 per read | 0 | 0 | 16/16 |

On this disk the reads finish well inside their windows, so timing noise almost never changes
what an expert runs with. On a 250 MB/s disk (budget 12 MB/token) it does:

| Policy, 250 MB/s | decisions changed | tokens whose log-prob moved > 0.1 | 64-token generations unchanged | perplexity across seeds |
|---|---:|---:|---:|---:|
| whole record | 3.9-4.2% | 50% | 0/16 (8-12% of tokens agree) | 13.67-13.80 |
| bundles, 4 per read | 9.6-9.9% | 48-50% | 0/16 (11-15% of tokens agree) | **12.29-12.50** |

When reads compete for a slow disk, I/O timing decides which experts run refined, and that
changes free-running output from the first few tokens on, for both policies. The quality gap
between them (about 1.3 perplexity) is several times the spread from timing alone (0.1-0.2).
Replaying a decision log removes that variance, so a quality regression can be reproduced, and
rerunning with other seeds measures how much of a difference is timing.

## 4. In the engine

Same 2,048 WikiText-2 test tokens through `tidal ppl` (context 512, real SSD reads, 4 threads,
cache 200 MB, budget 25 MB/token unless stated). Plain pack vs bundle pack (16 bundles,
calibrated order from 32 x 128 training tokens).

| Run | Perplexity | SSD MB/token | Expert uses fully / partly refined |
|---|---:|---:|---|
| exact 4-bit, plain / bundle pack | 8.488 / 8.488 | | |
| base planes only, plain / bundle pack | 12.29 / 11.96 | | |
| top-2, whole records, plain pack | 9.98 | 22.8 | 62% / 0 |
| top-2, `--bundles 4` | **9.72** | 16.8 | 32% / 53% |
| top-2, `--bundles 2` | 9.92 | 9.0 | 27% / 61% |
| top-1, whole records, plain pack | **9.62** | 17.2 | 77% / 0 |
| top-1, `--bundles 4` | 9.95 | 7.9 | 36% / 47% |
| top-1, whole records, budget 8 | 10.43 | 7.7 | 53% / 0 |
| top-1, whole records, budget 4.5 | 11.15 | 3.1 | 37% / 0 |

Decode speed, alternating runs, 1,024 tokens, top-2, median of 3, on the build rebased on main:
plain 19.0 tok/s, bundle pack with whole reads 19.0, `--bundles 4` 17.5 (8% slower; the same
ratio as before the rebase, 20.7 vs 19.0). The cost is the layout conversion of completed records
on the reader threads (0.17 ms per record) and the partial-expert kernel (0.30-0.40 ms vs 0.29 ms
for a full expert); on 4 cores the reader threads compete with compute. A disk-bound laptop should
see the byte savings more than this CPU cost; not yet measured there.

## Prior work

- PagedMoE (arXiv 2611.03173) refines experts progressively along the bit axis (bitplanes);
  bundles refine along the channel axis and compose with it.
- DPA-MoE and the December 18 on-device expert count and precision preprint choose precision and
  expert count jointly; bundles add a finer unit inside one expert.
- Ferry measures transfer windows and ToolKV restores KV during tool calls; bundles change what a
  window can carry rather than how it is scheduled.
- "What to Measure When Allocating Precision in MoE Models": we report fixed routing first, then
  normal routing, as it recommends.

## Reproduce

Raw outputs for every number are in [results/bundles](results/bundles). The lab is
`crates/tidal-cli/examples/channel_bundles.rs` (`iobench`, `trace`, `calib`, `ref`, `eval`,
`check`); `eval --replay LOG` replays decisions, `--jitter S --seed N` varies read times, `--gen N`
generates freely. Measured on one 4-core Linux cloud VM (Xeon, AVX2 + AVX-VNNI), December 22 2026.
