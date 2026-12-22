# Tidal design

## Storage layout (`tidal pack`)

* `base.bin`: per (layer, expert), the base planes of gate, up and down. Per 64 weights: f16 scale,
  f16 min and 64 two-bit high codes = 2.5 bits per weight. Loaded whole into RAM.
* `low.bin`: per (layer, expert), the 64 two-bit low codes per group = 2.0 bits per weight, one
  4096-aligned record per expert, read unbuffered.
* `dense.bin`: attention, embeddings and head as bf16 (exact), Q8, nested 4-bit (both planes in
  RAM) or llama.cpp's Q4_K, Q8_0 or Q6_K blocks (`--dense q4k|q8_0|q6k`, multiplied with ggml's
  kernels); norms and routers in f32.
* Reconstruction: base only, `w = min + (4*hi + 1.5) * scale` (midpoint of the four codes the low
  plane could add). Base + low: the exact asymmetric 4-bit value `min + (4*hi + lo) * scale`.
* Inside a 16-byte plane, byte j holds the codes of elements j, j+16, j+32, j+48, so AVX2 unpacks
  a plane with two shifts and a mask.

## Decode policy (`--mode tidal`)

Per layer and token, the router picks top-k experts. The top `--refine-top` of them by gate weight
run refined if their low planes are in RAM. If not, a read is queued if the token's byte budget
(`--budget-mb`) still allows it, and the expert runs on its base plane now. With lookahead (default
on), the next layer's router is applied to the current hidden state and the predicted experts'
reads are queued one layer early. Prefill reads every used expert's low planes and runs exact
4-bit by default; `--prefill decode` runs it under the same rule as decode, so a Tidal prefill
never waits: it uses the refinements already cached and queues the rest within the budget.
`--mode full` refines every expert and waits for the SSD; `--mode base` never refines.

### What came from APRO-MoE

APRO-MoE (Xiong et al., arXiv 2612.16084, December 2026) published the same resident-base design.
No APRO code was released; these are written from the paper. Measurements are in
[RESULTS.md](RESULTS.md#apro-moe-techniques-december-22).

- **Non-waiting prefill (`--prefill decode`).** Prefill follows the decode rule: cached
  refinements are used, the rest are queued within the budget, nothing waits. On 4 agents with a
  300 MB cache this made prefill 2.4x faster and read 53x less from the SSD, but perplexity rose
  9.5% because the prompt's KV is built from mostly base planes. Exact prefill stays the default.
- **Token-pair kernels (on).** With several tokens per expert (prefill, batched agents), the
  AVX-VNNI kernel unpacks each group of 2-bit codes once and uses it for two tokens: 11–18% less
  time per token for 2–32 tokens. `TIDAL_NO_TOKEN_REUSE=1` turns it off.
- **Gate-mass cache (`--cache-policy mass`, off by default).** Each pass adds every routed
  expert's gate weight to a decayed history, `D = 2^(-dt/H) D + g` (`--half-life H` tokens). The
  cache then evicts the lowest-mass refinement instead of the least recently used, and leftover
  budget reads the heaviest uncached experts (`--prefetch-hot`), evicting only lighter ones. On
  OLMoE this was worse than recency: perplexity 8.74 vs 8.49 (300 MB cache, top-2). APRO's
  strict form, which also refuses demand reads for lighter experts, read 20x less from the SSD
  but cost 5% perplexity. Tidal refines the current token's top experts, so recent demand
  predicts the next token better than accumulated mass at this cache size and run length.

Not taken: APRO's 4-bit base with 8-bit upgrades (Tidal's planes are 2 + 2 bits; changing it
changes every pack), CPU/GPU placement by invocation share (the GPU backend runs every expert for now), and whole-set
swaps at checkpoints with a coverage-gain threshold.

### What came from TierKV and the Tidal lab

TierKV is the user's own Python research prototype of the same project (file-backed attention,
layer-wise weight paging, cacheless replay, scheduling); the Tidal lab is a separate team workspace
that studied quality, kernels, lending and deployment for Tidal. Their engine fixes (tiled
attention, retryable resume, spare-buffer release) arrived as PR #13. Built on top of that here:

- **Frequency cache policy (`--cache-policy freq`, off by default).** From TierKV's adaptive
  expert cache: each expert gets one vote per forward pass however many tokens chose it (one
  cached copy saves one read), votes decay with `--half-life` passes (default 16), history
  survives eviction, and a missing refinement is read only if it outscores the weakest cached one;
  otherwise it runs on its base plane and nothing is read. Changed for Tidal: only each token's
  top `--refine-top` experts vote (the ones Tidal would refine; voting for all eight routed
  experts lost 3 points of hit rate in replay), and the screen also applies to lookahead reads.
  On real OLMoE it is a low-read mode, not a better default: at the full 25 MB/token budget it
  reads 33% less but perplexity rises 3.7% against recency; at a matched 2 MB/token it beats a
  budget-capped LRU (10.63 vs 11.44). See [RESULTS.md](RESULTS.md#tierkv-and-tidal-lab-december-22).
- **Q4 values accumulated from their codes.** The tiled attention dequantized every value row into
  a scratch vector before the weighted sum; `w * (min + code * scale)` is now added as
  `w*min + (w*scale)*code` straight from the packed bytes. 24% less time per call at 4K context
  and 41% less at 32K (median of three, OLMoE head shape).

Not taken (measured or argued against in their notes, or out of scope here): value-page skipping
with resident keys (Tidal's KV is in RAM, so it saves bandwidth only, and TierKV found its 1%
bound violated at 1.8% under cancellation); partial-prefix snapshots under a write cap (replaying
a 4K suffix costs far more than writing 160 MB on OLMoE); full-prefix replay verification (3.8x to
5.5x slower than cached decoding in TierKV's own runs); the lab's separate `tidal-native` engine
(a smaller reimplementation of this one; its HTTP `/completion` server is a candidate follow-up).

## SSD reads

Reads go through magnitude's `seismic-io` engine (vendored): io_uring + O_DIRECT on Linux,
overlapped `ReadFile` with `FILE_FLAG_NO_BUFFERING` on Windows. A blocking fetch is submitted as
due now; a decode refinement is submitted as read-ahead, which the engine orders behind due reads.
`TIDAL_IO=direct` switches to Tidal's own positional direct reader, and `TIDAL_IO=3fs` to the DeepSeek
3FS reader (builds with `--features hf3fs` only; untested without a 3FS cluster).

## Memory lending (`sched.rs`)

Each active agent holds a KV reservation (context length x bytes per token). When an agent pauses,
its KV is written once to a file (in `--spill-dir`, default a per-user folder in the system temp folder; on Unix it must be a folder only you can write to) and 75% of its
reservation (`tidal bench --guard 0.25` keeps the rest back) is added to the refinement cache. On resume, the cache shrinks first (least recently used entries are
evicted), then the KV is read back.

## Kernels

* Activations are quantized to int8 per 64 values (as llama.cpp does).
* Nested and Q8 matrix-vector kernels process 4 rows per pass, use F16C for scales and AVX-VNNI
  `vpdpbusd` where the CPU has it (Zen 4/5, Intel Alder Lake and later), AVX2 `maddubs` otherwise,
  and a portable fallback. `TIDAL_NO_VNNI=1` and `TIDAL_NO_SIMD=1` force the slower paths.
* Several agents' decode tokens can run in one forward pass (`forward_batch`, `bench --batch on`),
  so dense weights are read once per step instead of once per agent.

## KV cache

`--kv q4` (default): asymmetric 4-bit with f16 scale and min per 32 values (5 bits per value).
Attention reads the packed form directly. `--kv f32` keeps exact values.

Shared prompt prefixes (`tidal bench --prefix-cache on`, after vLLM's prefix caching): full
16-token blocks of KV get a chained hash (the parent block's hash plus the block's token ids, as in
vLLM), are kept read-only in a pool (`--prefix-blocks`, default 4096 blocks, least recently used
blocks that no session holds are evicted) and are attached to any session whose prompt starts with
the same tokens. Positions after the shared blocks are private to each session.

## Why llama.cpp is still faster when everything fits in RAM

Measured with perf on the same VM (the profiles were not saved). In order of likely size:

1. Expert parallelism. Tidal runs each expert's three matrix products on one thread and spreads
   experts over threads; llama.cpp's `mul_mat_id` splits the rows of all experts over all threads,
   which balances better at 8 experts on 4 to 8 threads.
2. Thread dispatch. Tidal starts about 100 rayon parallel regions per token; ggml keeps a persistent
   pool with spin barriers.
3. Allocation. Tidal allocates new vectors per layer (page faults and zeroing are about 5% of
   time); ggml plans its buffers once.
4. Shared activation quantization. q, k and v quantize the same input three times in Tidal.

What was already brought in: int8 activations and the sign trick, 4-row kernels, VNNI, 4-bit dense
weights, batched decoding. Gap at one agent went from about 2.4x to about 1.5x.

## What applies from vLLM on a CPU laptop

vLLM is built for GPUs: PagedAttention kernels, CUDA graphs and FlashAttention do not apply on a
CPU. Continuous batching does, and Tidal now batches concurrent agents (1.4x more total tokens/s at
4 agents). Block-based prefix sharing also applies and is built (see KV cache above); the private
part of each session's KV is still one growing buffer per layer, not paged.
