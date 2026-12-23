# Tidal design

## Storage layout (`tidal pack`)

* `base.bin`: per (layer, expert), the base planes of gate, up and down. Per 64 weights: f16 scale,
  f16 min and 64 two-bit high codes = 2.5 bits per weight. Loaded whole into RAM (or not:
  [`--base ssd`](#base-planes-on-the-ssd---base-ssd)).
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
and the experts whose planes are still being read run after the layer's other experts. They use the
planes if they arrive in time and the base plane if not: a decode step waits at most `--wait-us`
(default 2000, 0 for never) per layer, so a slow disk cannot hold it longer than that. Any other routed expert whose low planes happen to be in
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
Tidal keeps 2 + 2 bits), its bit-serial AVX-512 kernel (Tidal's AVX-512
kernel multiplies 2-bit codes directly), the average-bit budget across more than two levels, and
waiting for missing planes without a limit in decode (Tidal's wait is bounded by `--wait-us`).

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

### What came from ESPA

ESPA (arXiv 2612.29160, December 2026) runs MoE models larger than memory on NVIDIA and Apple
machines. Its engine, LUMI, is a compiled download whose source is not published, so these are
written from the paper; no ESPA code is used. Only methods Tidal lacked were tried. Measurements
are in [RESULTS.md](RESULTS.md#espa-techniques-december-23).

- **Rare, large cuts (`serve --trim-to 0.6`).** From Log-Structured Context (section 3.3): a full
  conversation drops its oldest turns down to 60% and keeps that cut until it is full again.
  Changed for Tidal: ESPA's agent keeps the log; here the cut is a function of the messages alone,
  so any OpenAI client gets it without a change and the server stores nothing. ESPA has the
  model summarise what is dropped; Tidal does not.
- **The cut's prefill during the pause (`serve --ahead`, default on).** ESPA moves the kept KV to
  its new positions instead of reading the text again, and leaves the effect on answers to future
  work. Measured here, it halves the correct lookups (see below). So Tidal reads the kept text
  again, exactly, but while the agent's tool runs: a reply that leaves less than a tenth of the room
  makes the cut at once, not when the next message arrives. Preparing a context ahead of the next
  turn is known from SmoothAgent (arXiv 2607.00151), ReCAP (arXiv 2609.40118) and NVIDIA Dynamo's
  speculative prefill; here the client only sends its usual `session_id`, and the work runs only
  when no request does.
- **Reading the next layer in prefill (`--prefill-ahead`, default on).** LUMI reads the experts of
  its next wave while the current one computes (appendix A.4). Tidal's prefill runs a layer at a
  time, so the router of layer l+1 on layer l's input predicts the reads instead, when the cache
  has room for both layers. A wrong guess costs a read, never a wrong result.
- **Fewer experts in decode (`--max-experts N`, off by default).** LUMI's opt-in lossy mode drops the
  router's lowest choices. Unlike LUMI, Tidal does not scale up the weights of the rest: on OLMoE,
  which was trained without renormalisation, that made perplexity worse.

Tried and dropped: **moving the KV after a cut** (rotating each cached key to its new position), **an anchor slot per layer** (never evicting a layer's most used refinements; no
gain).

Already in Tidal in some form: one contiguous 4 KiB-aligned record per expert read around the OS
cache, computing on resident experts while misses load, low-bit kernels, and prefix KV reuse. Not
applicable: GPU-inside-host cache inclusion, copying host hits during SSD reads and CUDA graph
replay (integrated GPUs share the CPU's memory). Not built: shortening one oversized message by
extracting sentences.

## Six techniques from the Tidal techniques study (December 22)

Each is behind a flag and off by default unless a measurement below says otherwise. Novelty was
rechecked on December 22 against papers since October 2026; none copies prior work, and each
names what it builds on. Measurements are in [RESULTS.md](RESULTS.md#six-techniques-december-22).

- **Agent priority (`bench --priority on --fg-share 0.75`).** Builds on CoMixKV (per-agent KV
  precision) and Agent.xpu (agent-aware scheduling); new here: the per-token SSD *weight*
  refinement budget is split by which agent a person is waiting on. `RunOpts::priority` gives
  each session in a batch a weight; each session gets its share of the batch's budget, and a
  refinement wanted by several sessions is charged to the one with the most budget left.
  Without the flag the budget stays pooled, as before. `--priority-floor F` caps starvation:
  every session gets at least F times an equal share (`model::split_shares`). The budget is
  per token of the whole engine, so device-wide SSD contention is bounded by the same total as
  without priority; only its split changes.
- **Tail prefill (`--prefill tail:N`).** Builds on APRO-MoE's non-waiting prefill, Mix-Quant and
  PMPD (mixed-precision prefill); new here: only the last N prompt tokens run at exact 4-bit,
  the rest under the decode rule (cached refinements, nothing waits). The tokens nearest the next
  decode get exact experts and an exact KV, which is where `--prefill decode` lost quality.
  The head's KV is not recomputed: it stays as the decode rule built it (mostly base planes),
  and the exact tail attends to it. Replaying the head at exact precision would cost a full
  exact prefill, which is what the default already does. First-token delay is the prefill time
  (`prefill_tok_s` in `tidal ppl`, `tool_prefill_ms_each` in the bench).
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
  and protects them, using the idle SSD during the tool wait. Deadline-aware KV restore
  (`bench --kv-lead L`, `Engine::prefetch_kv`) reads the agent's KV snapshot back L steps before
  its expected return, ending its lending early, so the restore is off the critical path when
  the tool returns. `--pause-jitter J` makes returns miss their prediction by up to J steps
  either way and `--pause-sync on` makes all agents pause and return together, to test early,
  late and overlapping returns against the fixed guard.
- **Power- and heat-aware budget (`--power-aware on`, `tidal power`).** Builds on GreenDynaMix
  and MNN-AECS; new here: the control target is the SSD refinement budget, which in Tidal changes
  quality, never speed. `power.rs` reads the power source and the NVMe temperature every
  `--power-every` tokens: on battery the budget is multiplied by `--battery-scale` (0.5), and
  from `--ssd-temp-soft` (65 °C) to `--ssd-temp-hard` (75 °C) it falls linearly to
  `--heat-min-scale` (0). Linux reads sysfs; Windows reads `GetSystemPowerStatus` (power source
  only). Untested on a laptop: the VM has no battery or NVMe sensor, so the measurements use
  `TIDAL_FAKE_BATTERY` / `TIDAL_FAKE_SSD_TEMP`. A falling temperature only raises the budget once
  the drive has cooled `--ssd-temp-hysteresis` (2 °C) below its peak, so a drive hovering at a
  threshold does not make the budget oscillate (`power_scale_changes` in the bench counts
  changes). On Linux the bench also reports CPU package energy from RAPL (`joules_per_token`)
  where the counters exist; the VM has none.
- **Sensitivity floor (`--floor-mb M --floor-calib FILE`).** Builds on GEMQ (per-expert static
  mixed precision), MatQuant and MatMoE (nested bit planes); new here: under a fixed pinned-RAM
  cap, the refinements with the highest calibration gate mass x base-plane error energy (sum of
  squared group scales) are pinned in RAM for good, so those experts never drop to 2 bits, and
  the rest share the cache. The floor is 2 or 4 bits per expert. A 3-bit floor is not built:
  the bytes only shrink if the top bit of each low code is stored as its own 1-bit plane, which
  needs a new pack layout and new AVX2, VNNI, portable and GPU kernels. Reusing the 2-bit low
  plane with its bottom bit dropped would hold the same bytes as a 4-bit floor and lose quality.

## Rate control: a byte reservoir and one price across layers (`--rate-reservoir`)

From the cross-field study of December 22 (video coding, online knapsack, real-time scheduling;
see `research/cross-field-2.md` in the project files). Off by default; measurements in
[RESULTS.md](RESULTS.md#rate-control-december-22).

The per-token SSD budget used to be spent first-come in layer order, and bytes a token did not
spend were lost. Early layers took most of it: on OLMoE (top-2, 300 MB cache, 25 MB/token) layer 5
ran 91% of its candidates refined and layer 15 only 47%. Video encoders face the same problem, a
bit budget spread over frames of uneven difficulty, and solve it with a bit reservoir plus a
Lagrangian price (lambda-domain rate control, Li et al., IEEE TIP 2014; JPEG2000's PCRD-opt,
Taubman 2000); ad budget pacing does the same with one dual price over many auctions (Zhou,
Chakrabarty and Lukose, WWW 2008; Balseiro, Lu and Mirrokni, ICML 2020), and the
imprecise-computation model of real-time systems (Liu, Lin, Shih et al., 1991) gives the same
optimum: equal marginal error reduction per byte.

`--rate-reservoir R` (R tokens' budget, 3 recommended) turns that on for the pooled decode budget:

* A decode pass may queue its own budget plus the reservoir ([`RateState::allowance`]).
* A refinement read (demand or lookahead) is queued only if its value, `gate^2 x error score`
  (the same key that ranks candidates), is at least the price `lambda`. One `lambda` serves every
  layer, so a cheap read at layer 0 no longer takes bytes a costly miss at layer 15 needed.
* After the pass, `lambda += eta x mean value x (spent - budget) / budget` (floored at 0,
  `--rate-eta`, default 0.2), and what was left, capped at R budgets, becomes the reservoir. With
  rate control on, leftover bytes are not also spent on hot-expert prefetch.

Neither half works alone. With the price only (reservoir near 0) the price stays near 0 because no
pass can spend more than its budget; with the reservoir only (`--rate-eta 0`) the extra bytes are
spent first-come again. Together, the price holds back low-value reads and the reservoir lets the
saved bytes go to tokens with costly misses. Not applied with `--priority` (per-agent buckets).

Closest prior work: DuoRate (arXiv 2610.13328) allocates prefix tiers per expert by rate-distortion
offline, per workload; SeqMoE (arXiv 2609.12978) carries a smoothed leftover prefetch count per
layer to raise hit rate; DPA-MoE (arXiv 2610.21378) solves a knapsack per dispatch for GPU-resident
experts. Tidal's version is online, per token, prices SSD reads by expected error reduction under a
never-wait rule, and carries bytes across tokens.

Tried in the same study and not kept (code on branch `xf-token-rank`): a per-token error estimate
(rank by `gate^2 x score x r(x)`, where `r(x)` is the input's energy on the channels where the
expert's base plane is worst, from adaptive mesh refinement's error indicators and DP-LLM) gave
0.1-0.6% lower perplexity in four comparisons, inside run-to-run noise; scaling a token's allowance
by the last token's output entropy gave no gain; and re-running a candidate refined once its read
landed and patching the residual (deferred correction) gave no gain, because a read queued at
layer l almost never lands before layer l+1 starts here (40 of 1,640), and even forcing the exact
patch changed perplexity by less than run-to-run noise.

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

## Selective escalation (`tidal tasks`, December 22)

For an agent, a token matters less than the call it ends in. `tidal tasks` runs tool-call tasks
at 2-bit experts (base planes) first and escalates to 4-bit only when an independent check fails
and more precision could change the failing value.

* **Independent checks** (`crates/tidal-cli/src/tasks.rs`, `check`): the tool's own schema,
  enums and ranges, and whether each consequential value is grounded in the request (a number
  said there or one step of arithmetic on such numbers, a name or time said there). They never
  see the gold answer, so they cannot catch the wrong one of two values that are both in the
  request.
* **Can more precision change it?** The failing 2-bit output is run once more at 4-bit, teacher
  forced, up to the end of the first failing field: a batched pass that reads each expert's
  refinement planes once for all its tokens. If 4-bit picks the same token everywhere, the task
  abstains without regenerating. Otherwise decoding resumes at 4-bit from the first
  disagreement, reusing that pass's KV, so the agreeing prefix is not decoded again.
* Sessions can be cloned (`Session: Clone`), so the few-shot prompt is prefilled once per
  precision and each task branches from it.

Builds on: verifier-triggered model cascades (FrugalGPT, Chen et al. 2023; AutoMix, Aggarwal, Madaan et al.
2023), which escalate to a larger model, and Precision on Demand (arXiv 2611.14418, November
2026), which escalates single decoding steps to higher-precision weights when the next-token
distribution is uncertain. New here: the trigger is an external check on the call's consequential
fields rather than model confidence, the escalation stays inside one set of nested weights (the
refinement planes Tidal already has), and a teacher-forced pass decides whether escalating can
change the failing field before any token is regenerated. Precision on Demand's per-step rule is
built too (`--pod T`) as a baseline. Measurements: [RESULTS.md](RESULTS.md#selective-escalation-december-22).

## SSD reads

Reads go through magnitude's `seismic-io` engine (vendored): io_uring + O_DIRECT on Linux,
overlapped `ReadFile` with `FILE_FLAG_NO_BUFFERING` on Windows. A blocking fetch is submitted as
due now; a decode refinement is submitted as read-ahead, which the engine orders behind due reads.
`TIDAL_IO=direct` switches to Tidal's own positional direct reader, and `TIDAL_IO=3fs` to the DeepSeek
3FS reader (builds with `--features hf3fs` only; untested without a 3FS cluster).

## Base planes on the SSD (`--base ssd`)

By default every base plane is in RAM, so the smallest machine for a model is one that holds the
base planes, the dense weights and the KV: about 0.6 of the 4-bit pack for Qwen3-30B-A3B. With `--base ssd` the base
planes are a read-only memory map of `base.panels.bin` (the same planes, already interleaved for the
kernels), and the OS decides which experts stay in free RAM, as it does for llama.cpp's mapped
weights. What Tidal adds is that only the 2-bit half of an expert has to be there, and that the
engine asks for it early: when a layer's router has run it requests all of that layer's experts,
and in decode also those that the next layer's router would pick now (the lookahead that the
refinements use). Refinements keep their own cache, budget and direct reads.

What changes for the user: a base plane that is not there is waited for, so late reads cost time
and not only precision, and `--budget-mb` does not cover them. The logits are the same as with the
base in RAM. Results: [bigger than RAM](RESULTS.md#qwen3-30b-a3b-with-the-base-on-the-ssd).

## Memory lending (`sched.rs`)

Each active agent holds a KV reservation (context length x bytes per token). When an agent pauses,
its KV is written once to a file (in `--spill-dir`, default a per-user folder in the system temp folder; on Unix it must be a folder only you can write to) and 75% of its
reservation (`tidal bench --guard 0.25` keeps the rest back) is added to the refinement cache. On resume, the cache shrinks first (least recently used entries are
evicted), then the KV is read back.

Spill files are incremental checkpoints (`bench --spill incremental`, the default): the file stays
after a resume, and the next pause appends only the positions added since, as one more segment
(file layout: segments of `shared`, `start`, `count`, then K and V of every layer for those
positions). A truncation below what the file holds, or a block moving into the prefix pool,
makes the next pause rewrite it; `--spill full` always rewrites. An early KV restore
(`--kv-lead`) keeps the file like a resume does; `Engine::discard` (a session `tidal serve`
evicts) deletes it, and a spill that finds its file gone writes it whole. The engine deletes the
files when it is dropped. On Linux each spill is written through to the device and dropped from the OS
page cache (`fdatasync` + `POSIX_FADV_DONTNEED`), since its RAM was lent to the refinement cache;
other systems keep or drop the pages as they like.

### Adaptive lending (`bench --lend-min-pause N`)

Each agent keeps a running estimate of its pause length in engine steps (`Agent::pause_est`, the
average of the last estimate and the latest pause). A pause predicted shorter than `N` steps is
not lent: the KV stays in RAM, so nothing is written, read back or waited for, and the cache does
not churn for a few steps. The first pause of an agent is always lent.

### Charging KV by the pages it holds (`bench --kv-account used`)

By default each active agent is charged a fixed reservation of `--ctx` positions, whatever its
session holds. With `--kv-account used` an agent is charged the KV pages it actually holds plus
the page its next token needs, and the refinement cache gets everything else. As sessions grow
the cache shrinks a page at a time (`Engine::rebalance` after each step, evicting the least
recently used refinements), so the RAM budget still holds. Backpressure: before an agent runs
a step or prefills a tool result, `Engine::reserve_for` checks that its next pages fit with the
cache emptied; if not, the agent waits (`kv_waits` in the bench report) and nothing is
overcommitted.

Builds on vLLM's PagedAttention, which allocates KV in fixed-size blocks so memory follows the
tokens actually held. New here: the RAM a fixed reservation would leave idle goes to an
evictable expert-weight cache, and that cache, not the KV, gives way as sessions grow.

## Kernels

* Activations are quantized to int8 per 64 values (as llama.cpp does).
* **Panels.** In RAM, 16 rows of a matrix are interleaved: one vector load holds the next four
  columns of all 16 rows, and one `vpdpbusd` per four columns advances 16 dot products
  (`panel.rs`). This is the idea of ggml's repacked layouts applied to Tidal's split format. The
  2-bit planes were already laid out so that dword `i` of a 16-byte plane holds columns
  4i, 4i+16, 4i+32 and 4i+48, so interleaving a plane is a 16 x 4 transpose of dwords. The base
  plane and the low plane are interleaved separately and keep their size, so refinements still
  come from the SSD on their own (the reader threads interleave each one as it arrives, at about
  10 GB/s) and nothing takes more RAM. The pack on disk does not change. Dense Q4_K and Q6_K
  matrices are interleaved once at load, with the same weights (+3% and +1% bytes).
* The panel kernels use AVX-512 VNNI (Zen 4 and later, Ice Lake and later servers), AVX-VNNI or
  AVX2, whichever is best on the CPU. With several tokens per expert, up to four tokens share one
  unpacking of the codes. Weights are prefetched 1 KB ahead, because the hardware prefetcher stops
  at every 4 KB page. `TIDAL_NO_AVX512=1` and `TIDAL_NO_VNNI=1` pick a lesser set;
  `TIDAL_NO_PANELS=1` goes back to the row kernels below.
* CPUs without AVX2, packs with channel bundles, the GPU backends and `--dense bf16|q8|q4` matrices use the row layout: 4 rows
  per pass, F16C for scales, `vpdpbusd` or `maddubs`, and a portable fallback (`TIDAL_NO_SIMD=1`).
* **Threads** (`pool.rs`). A token is about 100 parallel regions of tens of microseconds each. A
  small persistent pool keeps its workers spinning for up to 200 microseconds after a region, as
  ggml's does, instead of waking sleeping threads every time. The rows of all chosen experts are
  shared out over all threads (llama.cpp's `mul_mat_id` does this too), so a model that picks two
  experts per token still uses every core.
* Several agents' decode tokens can run in one forward pass (`forward_batch`, `bench --batch on`),
  so dense weights are read once per step instead of once per agent.

## KV cache

`--kv k8v4` (default): 8-bit keys and 4-bit values, asymmetric, with f16 scale and min per 32 values
(9 and 5 bits per value). `--kv q4` stores both in 4 bits and takes 29% less RAM. It is the wrong
choice for models that normalise each head's keys (Qwen3): a few key dimensions can be tens of
times larger than the rest, and 4 bits over that range leave nothing for the others.
Attention reads the packed form directly. For a prompt, up to 72 consecutive tokens share one
unpacking of each tile of 128 positions (`attn.rs`). `--kv f32` keeps exact values.

Shared prompt prefixes (`tidal bench --prefix-cache on`, after vLLM's prefix caching): full
16-token blocks of KV get a chained hash (the parent block's hash plus the block's token ids, as in
vLLM), are kept read-only in a pool (`--prefix-blocks`, default as many as fit 1 GiB, least recently used
blocks that no session holds are evicted) and are attached to any session whose prompt starts with
the same tokens. Positions after the shared blocks are private to each session.

## Guessing ahead (`--draft N`)

A text often repeats itself: a tool call copies names and values from the prompt, an edit copies
the code. `spec.rs` looks up the last 4, 2 or 1 tokens in the text so far and guesses that what
followed them last time follows again (prompt lookup, Saxena 2023; llama.cpp's `lookup`). The next
pass runs the new token and up to N guesses together, and every guess the model would have written
anyway saves a pass. Wrong guesses are dropped with `Session::rollback`.

Checking a guess is not free on a mixture, because each token brings its own experts. So the
number of guesses is the k with the most expected tokens per second, `(1 + p + ... + p^k)` over
the time of a pass of k + 1 tokens (the rule of arXiv 2610.34440). Tidal measures both sides while
it writes: the time of a pass, as a fixed part and a part per further token, and the hit rate `p`,
kept separately for matches of 1, 2-3, 4-7, 8-15 and 16 or more tokens and updated on every
token, guessed or not. When guessing does not pay it stops, as in Cascade (arXiv 2506.20675), and because
hit rates are kept while it is off, it resumes by itself when the text starts repeating.

On the CPU the logits are bit for bit those of one pass per token, so the text cannot change.
That needed one care: attention has a faster kernel for four or more queries, which rounds the
last bit of a float differently. Activations are rounded to 8 bits and experts are picked after
it, so that one bit moved logits by up to 9 and changed 1 of 14 texts. Passes with guesses use the
one-query kernel. On a GPU, passes of different lengths may round differently.

## Speed against llama.cpp when everything fits in RAM

Until December 22 Tidal was 1.5x to 3x slower than llama.cpp here. Three things cost the time, in
order of size (measured in [RESULTS.md](RESULTS.md#in-ram-speed-december-22-ahead-of-llamacpp)):

1. **Threads slept between regions.** Every parallel region woke rayon's workers again.
2. **Row-by-row kernels.** Tidal ran each expert on one thread, four rows at a time, with 256-bit
   vectors. A model with two experts per token kept two of four threads idle.
3. **Scalar code around the kernels**: 4-bit attention, SiLU, activation quantisation and the
   router were compiled for baseline x86-64.

The pool ends a parallel region when its chunks are done, not when every worker has looked at it.
Until December 23 the caller waited for all of them, so one thread whose core another program had
taken held up the whole step, dozens of times per token. That is the likely reason eight
threads on a laptop's four cores halved the speed. Now whichever threads have a core finish the region, and waiting threads
yield theirs.

An earlier note here called the step bound by memory bandwidth and a row split useless. That was
wrong: with sleeping threads and row kernels, a row split only added more wake-ups.

What is left to gain: a decode step now mostly streams weights from RAM, so on machines with slow
memory both engines approach the same limit, bytes per token divided by bandwidth.

## What applies from vLLM on a CPU laptop

vLLM is built for GPUs: PagedAttention kernels, CUDA graphs and FlashAttention do not apply on a
CPU. Continuous batching does, and Tidal now batches concurrent agents (1.4x more total tokens/s at
4 agents). Block-based prefix sharing also applies and is built (see KV cache above), and the private
part of each session's KV is paged too: 16-token pages allocated one at a time, so a session
holds at most one partly filled page per layer for K and V (a growing buffer could hold up to
twice what it uses), a full page moves to the prefix pool without a copy, and truncation frees
whole pages.
