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

Per layer and token, the router picks top-k experts. The top `--refine-top` of them, ranked by
`gate^2 x error score` when the pack has a `profile.bin` (by gate weight otherwise, or with
`--refine-rank gate`), are the refinement candidates. A candidate runs refined if its low planes
are in RAM. If not, a read is queued if the token's byte budget (`--budget-mb`) still allows it,
and the expert runs on its base plane now. Any other routed expert whose low planes happen to be in
RAM also runs refined (`--use-resident`, default on); no read is queued for it. With lookahead (default
on), the next layer's router is applied to the current hidden state and the predicted experts'
reads are queued one layer early. Prefill reads every used expert's low planes and runs exact
4-bit by default, starting each expert as soon as its own planes are in RAM; `--prefill decode` runs it under the same rule as decode, so a Tidal prefill
never waits: it uses the refinements already cached and queues the rest within the budget.
`--mode full` refines every expert and waits for the SSD; `--mode base` never refines.

### What came from PagedMoE

PagedMoE (Lin et al., arXiv 2611.03173, November 2026) stores each expert once as bit-planes,
picks a 1-8-bit prefix per token and expert before any read, and serves a request from whatever
prefix is already in RAM. Tidal's two 2-bit planes are its two-level case. No PagedMoE code was
released; these are written from the paper. Measurements are in
[RESULTS.md](RESULTS.md#pagedmoe-techniques-december-22).

- **Error-score ranking (`tidal profile`, `--refine-rank profile`, the default).** `tidal profile`
  runs every expert on 10 Gaussian inputs, once on its base planes and once exact, and stores
  `eps = (mean ||y_base - y_exact|| / ||z||)^2` in `profile.bin` (PagedMoE section 6.1). Decode
  ranks a token's experts by `gate^2 x eps` (section 6.2) instead of by gate. With two levels and a
  fixed number of refinements, PagedMoE's greedy marginal-gain allocation is exactly this ranking.
  Scores differ about 7x across OLMoE's experts. Packs without `profile.bin` rank by gate.
- **Resident planes for every expert (`--use-resident`, default on).** PagedMoE serves any request
  its resident prefix covers. Tidal used to run only its top candidates refined, even when other
  routed experts' planes were already cached. Now every routed expert with cached planes runs
  refined, at no extra SSD read. On OLMoE (top-2, 300 MB cache) this raised the share of expert uses
  that ran refined from 18% to 45% and gave the largest quality gain here.
- **Pipelined blocking fetch.** In exact prefill and `--mode full`, every read is queued first and
  each expert now waits for its own planes inside the parallel loop, ready experts first, instead
  of all reads finishing before any expert starts (PagedMoE section 7.2). With the GPU backend on,
  the layer still fetches everything first, because the GPU runs the layer in one submission.

Tried and removed: **base tables** (PagedMoE section 5.2). PagedMoE reconstructs a truncated code
at the frequency-weighted mean of the codes below it. The equivalent for Tidal's base plane is a
per-matrix table: for each high code, the scale^2-weighted mean 4-bit code, instead of the midpoint
`4*hi + 1.5`. On the searched-scale OLMoE pack it lowered the base-plane weight error by only 1.6%
and made perplexity worse: base only 10.26 -> 10.98, top-2 8.50 -> 8.92. The mean moves each
reconstruction towards the group centre, which shrinks weights systematically; the midpoint
does not. The code is on branch `pagedmoe-base-tables`.

Not taken: PagedMoE's 8-plane k-means tree codebook with 1-8-bit prefixes (a new pack format;
Tidal keeps 2 + 2 bits), its AVX-512 bit-plane kernel (Tidal targets AVX2 laptops; AVX-512 is
unused so far), the average-bit budget across more than two levels, and waiting for missing planes
in decode (Tidal never waits).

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

## Six techniques from the Tidal techniques study (December 22)

Each is behind a flag and off by default unless a measurement below says otherwise. Novelty was
rechecked on December 22 against papers since October 2026; none copies prior work, and each
names what it builds on. Measurements are in [RESULTS.md](RESULTS.md#six-techniques-december-22).

- **Agent priority (`bench --priority on --fg-share 0.75`).** Builds on CoMixKV (per-agent KV
  precision) and Agent.xpu (agent-aware scheduling); new here: the per-token SSD *weight*
  refinement budget is split by which agent a person is waiting on. `RunOpts::priority` gives
  each session in a batch a weight; each session gets its share of the batch's budget, and a
  refinement wanted by several sessions is charged to the one with the most budget left.
  Without the flag the budget stays pooled, as before.
- **Tail prefill (`--prefill tail:N`).** Builds on APRO-MoE's non-waiting prefill, Mix-Quant and
  PMPD (mixed-precision prefill); new here: only the last N prompt tokens run at exact 4-bit,
  the rest under the decode rule (cached refinements, nothing waits). The tokens nearest the next
  decode get exact experts and an exact KV, which is where `--prefill decode` lost quality.
- **Prefill forecast (`--forecast-slots N --forecast-tokens T`).** Builds on Patterns behind
  Chaos, MoE-Infinity and DuoServe-MoE (prefill routing predicts decode); new here: per session,
  in a cache shared by several agents. After a prefill (a prompt or a tool result) the N
  refinements with the most gate mass in that prefill are protected from eviction for T engine
  tokens (`ExpertStore::protect`, protected entries are evicted last) and evicted ones are read
  again in the background.
- **Resume-time restore (`bench --restore on --restore-slots S --restore-lead L`).** Builds on
  JointServe (whole-model reload) and TokenCake/TripleKV (KV reload around tool calls); new here:
  each session keeps a decayed gate-mass working set (`Session::mass`, half-life 64 tokens); on
  pause it is snapshotted, and L steps before the tool is expected back `Engine::prepare_resume`
  queues reads for its heaviest S refinements (at most half of the cache the agent will have)
  and protects them, using the idle SSD during the tool wait.
- **Power- and heat-aware budget (`--power-aware on`, `tidal power`).** Builds on GreenDynaMix
  and MNN-AECS; new here: the control target is the SSD refinement budget, which in Tidal changes
  quality, never speed. `power.rs` reads the power source and the NVMe temperature every
  `--power-every` tokens: on battery the budget is multiplied by `--battery-scale` (0.5), and
  from `--ssd-temp-soft` (65 °C) to `--ssd-temp-hard` (75 °C) it falls linearly to
  `--heat-min-scale` (0). Linux reads sysfs; Windows reads `GetSystemPowerStatus` (power source
  only). Untested on a laptop: the VM has no battery or NVMe sensor, so the measurements use
  `TIDAL_FAKE_BATTERY` / `TIDAL_FAKE_SSD_TEMP`.
- **Sensitivity floor (`--floor-mb M --floor-calib FILE`).** Builds on GEMQ (per-expert static
  mixed precision), MatQuant and MatMoE (nested bit planes); new here: under a fixed pinned-RAM
  cap, the refinements with the highest calibration gate mass x base-plane error energy (sum of
  squared group scales) are pinned in RAM for good, so those experts never drop to 2 bits, and
  the rest share the cache. The floor is 2 or 4 bits per expert; a 3-bit floor would need the
  low plane split into two 1-bit planes and a new kernel, and is not built.

## Weight repair overlays (`overlay.bin`, December 22)

From section 4 of the Tidal lab's feature-gap audit (their pilot: sparse gate corrections on a
174M Mixtral, Q2 perplexity 95.34 -> 94.13). An overlay holds small corrections that run only when
an expert runs on its base plane, and are skipped when its refinement plane is in RAM, so it
repairs exactly the cases the cache misses and never changes an exact 4-bit result. Measurements
are in [RESULTS.md](RESULTS.md#weight-repair-overlays-december-22). In short: on base-plane runs a
64 MB overlay lowers OLMoE perplexity 3%, but at the same RAM refinement planes (cache or floor) do
as well or better, so nothing changes unless someone builds an `overlay.bin`.

- **Format.** `TIDALOV1`, a format version, a JSON header, then 8-byte aligned sections (layout
  in `overlay.rs`). The header binds the overlay to one pack: FNV-1a hashes of `tidal.json` and of
  64 samples of `base.bin`, its length and the model shape. A repacked or different pack does not
  match. It also records provenance: tool version, calibration file name, hash and token count,
  creation time, and the method and parameters. Unknown sections are an error: an overlay is
  applied whole or not at all.
- **Loading (`--overlay auto|off|FILE`).** `auto` (default) uses `PACK/overlay.bin` if it exists
  and matches; a mismatch warns and runs without it. A named file must match or the run stops.
  `off` runs the plain pack, bit for bit the same as a pack without an overlay
  (`tests/overlay.rs`). Overlays run on the CPU only; `--gpu on` with an overlay is refused.
- **Sparse corrections (`tidal overlay --sparse-mb M --sparse-mats gate,up,down`).** For chosen
  weights, the difference between the exact 4-bit weight and the base reconstruction, stored as an
  f16 and a u32 index (6 bytes). A calibration pass runs the model exact over a text and sums, per
  expert and input column, `gate^2 x input^2`. Weights are ranked by `delta^2 x` that sum across
  every expert at once (activation-aware saliency as in AWQ; sparse full-precision weights as in
  SpQR and SqueezeLLM). The closest offloading work is the low-rank compensation of Liu et al.
  (arXiv 2512.17073), which stores 2-bit experts with low-rank error terms and fetches the terms
  for the top-n routed experts. New here: the corrections are sparse, resident and used only for
  base-plane runs of a nested 2+2-bit expert, bypassed on cache hits, and they compete with the
  refinement cache for the same RAM. `--select magnitude` (rank by `delta^2` only) and `--select random` (same count per expert,
  random positions) are the controls.
- **Miss-trace weighting (`--miss-cache-mb C`).** From the lab's December 22 report: a Tidal-mode
  decode over the calibration text with a `C` MB cache records, per expert, the share of its gate^2
  mass that ran on the base plane; scores are multiplied by it, so corrections go to experts the
  cache usually misses.
- **Output gains (`--gain on`).** One least-squares scale per expert, `a = <y_base, y_exact> /
  <y_base, y_base>` (gate^2-weighted), fitted after the corrections. Off by default: base-plane
  noise makes the fitted scale shrink outputs (regression dilution; mean 0.98 on OLMoE) and
  perplexity got worse, the same failure as PagedMoE's base tables above.

Compared offline and not built: per-group constant offsets (remove 3-10% of the activation-weighted
error at 10% of a matrix's base-plane bytes, against 10-19% for sparse corrections), per-expert
low-rank residuals (about the same as sparse) and a low-rank input basis shared by the experts of
a layer (slightly better than per-expert low-rank for gate, worse for down, never better than
sparse). Vector quantisation of the residual was not tried. Gate-weight deletion was not built: at
6 bytes per correction, setting a weight to its exact value is never worse than setting it to zero.

Not built, plan only: **cross-model diagnosis and self-directed editing.** Use a second model (or
the same model at exact 4-bit) to find where the base planes fail: run both on held-out prompts,
rank (layer, expert, token) by the change in the next-token distribution, and turn the worst cases
into candidate corrections drawn from a fixed, reversible menu (sparse corrections, a row's offset,
skipping a refinement). Each candidate is accepted only if it improves a blinded held-out split it
was not chosen on, and every accepted edit is written as an overlay section with its provenance, so
the off switch and the pack binding above apply. No model writes weights directly.

## Tried and dropped from the December 22 paper sweep

Measurements are in [RESULTS.md](RESULTS.md#three-techniques-from-the-december-22-paper-sweep-tried-dropped);
the code stays on branches `least-stale`, `route-bias` and `expert-skip`.

- **Least-stale eviction** (SpecMD, arXiv 2602.03921): staleness counted in visits of the entry's
  own layer, layer-cyclic order among equals. No gain over LRU, because a refinement read for one
  token mostly serves later tokens at the same layer.
- **Refinement-aware routing** (CECAR, arXiv 2611.20119): a logit bonus for experts whose
  refinements are cached. More experts ran refined, but the swapped-in experts cost as much
  quality as the refinements won.
- **Expert skipping** (CASE, arXiv 2612.18209; RScale, arXiv 2611.36514): dropping each token's
  weakest experts, scored by gate x profiled gain. Gain weighting was worse than the gate alone,
  and the speed gain was within noise on this VM.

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

December 22, each measured ([RESULTS.md](RESULTS.md#cpu-kernel-options-december-22)): item 4 is
built (`matmul_dense_multi` quantises the input once and runs q, k and v in one parallel region;
`TIDAL_NO_FUSED_QKV=1` turns it off), and single-token steps skip the parallel RMSNorm and the
dense tile transpose (part of item 2). Item 1 was built and measured slower on this VM, at top-8
and top-2, so it is not on main (branch `row-split-experiment`). Item 3 was not needed. The VM's
decode step is bound by memory bandwidth, so the rest of the gap is mostly bytes per token, not
scheduling. A persistent spin-barrier pool (the rest of item 2) is not built.

## What applies from vLLM on a CPU laptop

vLLM is built for GPUs: PagedAttention kernels, CUDA graphs and FlashAttention do not apply on a
CPU. Continuous batching does, and Tidal now batches concurrent agents (1.4x more total tokens/s at
4 agents). Block-based prefix sharing also applies and is built (see KV cache above); the private
part of each session's KV is still one growing buffer per layer, not paged.
