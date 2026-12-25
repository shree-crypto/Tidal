// SPDX-License-Identifier: AGPL-3.0-only
//! The forward pass. Dense parts (attention, norms, router, embeddings, head) stay in RAM; every
//! expert runs from its pinned base plane, and from base + low planes when the refinement is in
//! RAM. Decode never waits for the SSD (Tidal mode); prefill fetches refinements blocking.

use crate::config::{ModelConfig, QkNorm, Routing};
use crate::dio::AlignedBuf;
use crate::kv::{KvCache, KvMode, RUN};
use crate::pack::{DType, PackMeta};
use crate::panel;
use crate::pool::{for_chunks, pool, SendPtr};
use crate::profile::Profile;
use crate::quant::{self, Dense, Xq};
use crate::store::ExpertStore;
use anyhow::{Context, Result};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How experts run: base plane only, always refined, or refined within a budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// base planes only (2-bit floor)
    Base,
    /// exact 4-bit: every used expert is refined, waiting for the SSD if needed
    Full,
    /// Tidal: top-R experts are refined if their planes are in RAM; misses are queued within the
    /// per-token byte budget and the expert runs on its base plane meanwhile
    Tidal,
}

impl Precision {
    /// Parse a CLI value: `base`, `full` (or `q4`), `tidal`. Returns `None` for anything else.
    ///
    /// ```
    /// use tidal_core::model::Precision;
    /// assert_eq!(Precision::parse("q4"), Some(Precision::Full));
    /// assert_eq!(Precision::parse("tidal"), Some(Precision::Tidal));
    /// assert_eq!(Precision::parse("exact"), None);
    /// ```
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "base" => Some(Self::Base),
            "full" | "q4" => Some(Self::Full),
            "tidal" => Some(Self::Tidal),
            _ => None,
        }
    }
}

/// How Tidal mode orders a token's routed experts when choosing its refinement candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefineRank {
    /// by gate weight (the router's order)
    Gate,
    /// by `gate^2 * error score` from the pack's profile (PagedMoE's pre-I/O allocator, arXiv
    /// 2611.03173 section 6); falls back to `Gate` for a pack without `profile.bin`
    Profile,
}

impl RefineRank {
    /// Parse a CLI value: `gate` or `profile`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "gate" => Some(Self::Gate),
            "profile" => Some(Self::Profile),
            _ => None,
        }
    }
}

/// How a forward pass picks expert precision.
#[derive(Clone, Debug)]
pub struct RunOpts {
    /// Expert precision for decode steps.
    pub decode: Precision,
    /// prefill with exact 4-bit experts (blocking reads); otherwise prefill follows `decode`
    pub prefill_full: bool,
    /// how many of the routed experts (by gate weight) are refinement candidates in Tidal mode
    pub refine_top: usize,
    /// SSD bytes that may be queued per decode token (Tidal mode)
    pub budget_bytes: usize,
    /// Tidal mode: the longest a decode step waits per layer, in microseconds, for refinements
    /// already being read, after the layer's other experts have run. 0: never wait. The CPU
    /// kernels are fast enough that a layer can finish before its reads do; this bounds what a
    /// slow disk can cost (layers x this) and keeps most of the refinements.
    pub wait_us: u64,
    /// predict the next layer's experts with its router on the current hidden state and queue
    /// their refinements one layer early (pre-gating; prior art, used here to hide read latency)
    pub lookahead: bool,
    /// exact prefill: while a layer computes, read the experts its input predicts for the next
    /// layer. Changes when planes are read, never what is computed.
    pub prefill_ahead: bool,
    /// spend budget left after a pass on the highest-gate-mass experts not yet cached (needs
    /// `ExpertStore::track_mass`; APRO-MoE's higher-precision set, filled incrementally)
    pub prefetch_hot: bool,
    /// how refinement candidates are ranked (Tidal mode)
    pub refine_rank: RefineRank,
    /// also run non-candidate experts refined when their planes are already in RAM (PagedMoE
    /// serves any request its resident prefix covers); queues no reads for them
    pub use_resident: bool,
    /// Agent priority (technique 6): per-session weights for splitting a batch's SSD budget, by
    /// session index in `forward_batch`. Empty: one pooled budget, as before.
    pub priority: Vec<f32>,
    /// Starvation cap for `priority`: every session in the batch gets at least this fraction of
    /// an equal share of the budget (0: none, 1: equal shares).
    pub priority_floor: f32,
    /// Prefill forecast (technique 5): after a prefill, protect this many of the session's
    /// highest-gate-mass refinements from eviction and queue reads for the ones not in RAM. 0: off.
    pub forecast_slots: usize,
    /// How many engine tokens a forecast protection lasts.
    pub forecast_tokens: usize,
    /// Tail prefill (technique 4): a prefill longer than this runs all but its last
    /// `prefill_tail` tokens under the decode rule (never waits) and the tail at exact 4-bit.
    /// 0: off. Only applies when `prefill_full` is set.
    pub prefill_tail: usize,
    /// Rate control (`--rate-reservoir`): unspent decode budget carries over into a reservoir of
    /// at most this many tokens' budget, and a refinement read is queued only if its value
    /// (gate^2 x error score) reaches a price lambda shared by all layers, adjusted after every
    /// decode pass so the average spend tracks `budget_bytes`. Borrowed from video encoders'
    /// lambda-domain rate control with a bit reservoir, JPEG2000's rate-distortion truncation
    /// and dual-price budget pacing; see [`RateState`]. 0: off (first-come spending, as before).
    /// Applies to the pooled budget only, not with `priority`.
    pub rate_reservoir: f32,
    /// Step size of the price update, as a share of the mean candidate value per unit of
    /// relative overspend.
    pub rate_eta: f32,
    /// decode: run only each token's this many experts with the highest gate weights (0: all the
    /// router picks). Faster and less exact; the gate weights of the rest are not made up for.
    pub max_experts: usize,
    /// Research hook called at every MoE layer (see [`MoeHook`]). `None` in normal runs.
    pub hook: Option<Hook>,
    /// Channel bundles (Tidal mode, bundle packs only): extend a missing or partial refinement
    /// by this many bundles per read, and run experts on whatever prefix has arrived. 0: read
    /// whole records, as before.
    pub bundle_reads: usize,
}

/// Research hook into the MoE block, for experiments that need the router's choices or want to
/// run a layer's experts their own way (fixed routing, alternative refinement policies, traces).
/// The `channel_bundles` example uses it; the engine never sets one.
pub trait MoeHook: Send + Sync {
    /// Called at the start of layer `l`'s MoE block with its input `x` (`[n, hidden]`) and the
    /// router's choices, which the hook may replace. Return `Some(out)` to supply the layer's
    /// output (`[n, hidden]`) instead of the engine's expert pass, or `None` to let it run.
    fn layer(
        &self,
        model: &Model,
        l: usize,
        x: &[f32],
        n: usize,
        decode: bool,
        routes: &mut Vec<Vec<(usize, f32)>>,
    ) -> Option<Vec<f32>>;
}

/// A shared [`MoeHook`] in [`RunOpts`].
#[derive(Clone)]
pub struct Hook(pub Arc<dyn MoeHook>);

impl std::fmt::Debug for Hook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Hook")
    }
}

impl Default for RunOpts {
    fn default() -> Self {
        Self {
            decode: Precision::Tidal,
            prefill_full: true,
            refine_top: 2,
            budget_bytes: 25_000_000,
            wait_us: 2000,
            lookahead: true,
            prefill_ahead: true,
            prefetch_hot: true,
            refine_rank: RefineRank::Profile,
            use_resident: true,
            priority: Vec::new(),
            priority_floor: 0.0,
            forecast_slots: 0,
            forecast_tokens: 64,
            prefill_tail: 0,
            rate_reservoir: 0.0,
            rate_eta: 0.2,
            max_experts: 0,
            hook: None,
            bundle_reads: 0,
        }
    }
}

/// Counters for the forward pass, read by the CLI's reports.
#[derive(Default)]
pub struct ModelStats {
    /// Tokens run in decode passes (at most one token per session).
    pub decode_tokens: AtomicU64,
    /// Tokens run in prefill passes.
    pub prefill_tokens: AtomicU64,
    /// expert uses that were refinement candidates (top-R) in decode
    pub cand_uses: AtomicU64,
    /// candidate uses that ran refined
    pub cand_refined: AtomicU64,
    /// all expert uses in decode, and those refined
    pub all_uses: AtomicU64,
    /// Decode expert uses that ran refined.
    pub all_refined: AtomicU64,
    /// refinement reads queued in decode (including lookahead)
    pub issued: AtomicU64,
    /// of those, queued by lookahead
    pub lookahead_issued: AtomicU64,
    /// Refinement reads issued for high-gate-mass experts with leftover budget.
    pub hot_issued: AtomicU64,
    /// Refinement reads issued by the prefill forecast (technique 5).
    pub forecast_issued: AtomicU64,
    /// Per layer: decode candidate uses, and those that ran refined.
    pub layer_cand: parking_lot::Mutex<Vec<(u64, u64)>>,
    /// Candidate uses that ran with part of their refinement (some channel bundles).
    pub cand_partial: AtomicU64,
    /// Refined bundles over candidate uses (complete records count every bundle).
    pub cand_bundles: AtomicU64,
}

impl ModelStats {
    /// Zero every counter.
    pub fn reset(&self) {
        for a in [
            &self.decode_tokens,
            &self.prefill_tokens,
            &self.cand_uses,
            &self.cand_refined,
            &self.all_uses,
            &self.all_refined,
            &self.issued,
            &self.lookahead_issued,
            &self.hot_issued,
            &self.forecast_issued,
            &self.cand_partial,
            &self.cand_bundles,
        ] {
            a.store(0, Relaxed);
        }
        self.layer_cand.lock().clear();
    }
}

/// One conversation: its KV cache and the tokens it has seen. Cloning copies its private KV and
/// shares its prefix blocks (a cheap snapshot to branch from).
#[derive(Clone)]
pub struct Session {
    /// KV cache of this session.
    pub kv: KvCache,
    /// Tokens already run through the model (or reused from the prefix cache).
    pub tokens: Vec<u32>,
    /// Decode uses of this session that were refinement candidates (top-R), and those refined.
    pub cand_uses: u64,
    /// Candidate uses of this session that ran refined.
    pub cand_refined: u64,
    /// Decayed gate mass per expert record (`layer * experts + expert`) of this session's recent
    /// tokens, prefill and decode: its working set (half-life [`WS_HALF_LIFE`] tokens).
    pub mass: HashMap<u32, f32>,
    /// unique per session: which KV cache the GPU forward pass keeps for it
    pub gpu_id: u64,
}

/// Half-life, in the session's own tokens, of [`Session::mass`].
pub const WS_HALF_LIFE: f32 = 64.0;

impl Session {
    /// Keep only the first `n` positions, for example to drop guessed tokens a check rejected
    /// (speculative decoding). Works with the KV cache on the CPU or on the GPU: the GPU
    /// forward pass writes over the dropped positions next time.
    pub fn rollback(&mut self, n: usize) {
        let n = n.min(self.kv.len);
        self.kv.truncate(n);
        self.tokens.truncate(n);
    }

    /// The session's `n` heaviest expert records by recent gate mass, heaviest first.
    pub fn working_set(&self, n: usize) -> Vec<u32> {
        let mut v: Vec<(f32, u32)> = self.mass.iter().map(|(&k, &m)| (m, k)).collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        v.into_iter().take(n).map(|(_, k)| k).collect()
    }
}

/// The GPU's split mode: the pack's row-layout files its slots are filled from (the CPU's copy
/// of the base is interleaved), and the precision they hold.
#[cfg(feature = "ggml-gpu")]
struct SplitRows {
    base: std::fs::File,
    low: std::fs::File,
    fill: parking_lot::Mutex<Option<Precision>>,
}

#[cfg(feature = "ggml-gpu")]
impl SplitRows {
    /// `len` bytes at `off`, read past the file cache's keeping: the GPU holds them now, so they
    /// would only push the CPU's experts out of RAM.
    fn read(f: &std::fs::File, off: usize, len: usize) -> Vec<u8> {
        let mut b = vec![0u8; len];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            use std::os::unix::io::AsRawFd;
            f.read_exact_at(&mut b, off as u64)
                .unwrap_or_else(|e| panic!("read an expert for the GPU: {e}"));
            // SAFETY: a hint about this file's cached pages; no memory is touched
            unsafe {
                libc::posix_fadvise(
                    f.as_raw_fd(),
                    off as i64,
                    len as i64,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            let mut got = 0;
            while got < len {
                let n = f
                    .seek_read(&mut b[got..], (off + got) as u64)
                    .unwrap_or_else(|e| panic!("read an expert for the GPU: {e}"));
                assert!(n > 0, "read an expert for the GPU: file too short");
                got += n;
            }
        }
        b
    }
}

/// Per-pass bookkeeping that `moe` fills for `forward_batch`.
struct PassCtx {
    /// session of each token in the batch
    sess: Vec<usize>,
    /// budget bucket of each token (all 0 when the budget is pooled)
    bucket: Vec<usize>,
    /// SSD bytes still allowed per bucket
    budget: Vec<usize>,
    /// gate mass per expert record, per session, in this pass
    usage: Vec<HashMap<u32, f32>>,
    /// (candidate uses, refined candidate uses) per session in this pass
    cand: Vec<(u64, u64)>,
    /// rate control: the value a read must reach to be queued (0 when off)
    price: f64,
    /// rate control: sum and count of candidate values in this pass
    vsum: f64,
    vcnt: u64,
}

/// One token's use of an expert: (token index in the batch, gate weight, rank among that
/// token's chosen experts, 0 = highest weight).
type ExpertUse = (usize, f32, usize);

/// Refinement planes an expert runs with, and how many channel bundles they cover (all of them
/// for a complete record).
type Planes = (Arc<AlignedBuf>, usize);

/// An expert to run in a layer, its uses, and its refinement planes if they are in RAM.
type Planned = (usize, Vec<ExpertUse>, Option<Planes>);

/// Where a dense tensor sits in [`Model::dense`].
#[derive(Clone, Copy)]
struct DenseRec {
    off: usize,
    bytes: usize,
    rows: usize,
    cols: usize,
    dt: DType,
    /// interleaved for the panel kernels (see [`crate::panel`])
    panel: bool,
}

/// A loaded pack: dense weights in RAM, experts through the [`ExpertStore`].
pub struct Model {
    /// Model hyperparameters.
    pub cfg: ModelConfig,
    /// Pack metadata from `tidal.json`.
    pub meta: PackMeta,
    dense: AlignedBuf,
    dense_bytes: usize,
    /// Expert planes: base in RAM, low planes read from SSD into a bounded cache.
    pub store: ExpertStore,
    /// Decoder layers this model holds: all of them, or one pipeline stage's contiguous shard
    /// (see [`Model::load_layers`] and `stage.rs`).
    pub layers: std::ops::Range<usize>,
    inv_freq: Vec<f32>,
    /// Refinement counters.
    pub stats: ModelStats,
    names: BTreeMap<String, DenseRec>,
    /// The pack's folder, for reading tensors again in their stored layout.
    #[cfg(feature = "ggml-gpu")]
    dir: std::path::PathBuf,
    scratch: parking_lot::Mutex<Scratch>,
    /// shared prefix KV blocks across sessions (vLLM-style prefix caching), if enabled
    pub prefix: Option<parking_lot::Mutex<crate::kv::PrefixPool>>,
    /// an accelerator that runs dense matmuls (see pjrt.rs); experts stay on the host
    pub offload: Option<Box<dyn DenseOffload>>,
    /// per-expert error scores from `profile.bin`, if the pack has one
    pub profile: Option<Profile>,
    /// rate-control state carried between decode passes (`RunOpts::rate_reservoir`)
    pub rate: parking_lot::Mutex<RateState>,
    /// experts on the GPU (see gpu/mod.rs)
    #[cfg(feature = "gpu-any")]
    pub gpu: Option<Box<dyn crate::experts_gpu::ExpertGpu>>,
    /// share of each layer's expert token-uses sent to the GPU (1 = all); the rest run on the
    /// CPU at the same time
    #[cfg(feature = "gpu-any")]
    pub gpu_share: f32,
    /// the whole forward pass on the GPU (see gpu_graph.rs)
    #[cfg(feature = "ggml-gpu")]
    pub graph: Option<crate::gpu_graph::GraphGpu>,
    /// with the experts on the SSD, the GPU's split mode (see `graph_pass`)
    #[cfg(feature = "ggml-gpu")]
    split: Option<SplitRows>,
    /// busy experts of prefill passes on the NPU (see npu/mod.rs)
    #[cfg(feature = "npu")]
    pub npu: Option<crate::npu::Experts>,
}

/// Rate control state, carried from one decode pass to the next (`RunOpts::rate_reservoir`).
///
/// Tidal's per-token budget used to be spent first-come in layer order, and bytes a token did
/// not spend were lost. Early layers took most of it: on OLMoE (top-2, 300 MB cache, 25 MB per
/// token) layer 5 ran 91% of its candidates refined and layer 15 only 47%. Video encoders solve
/// the same problem (a bit budget over frames of uneven difficulty) with a bit reservoir and a
/// Lagrangian price (lambda-domain rate control, Li et al., IEEE TIP 2014; JPEG2000's PCRD-opt,
/// Taubman 2000), and ad budget pacing with one dual price over many auctions (Balseiro, Lu and
/// Mirrokni, ICML 2020). Here: a pass may spend its own budget plus the reservoir; a read is
/// queued only if its value is at least `lambda`; afterwards `lambda` moves by a dual step
/// against the overspend and whatever was left (capped) becomes the next reservoir.
#[derive(Debug, Default, Clone, Copy)]
pub struct RateState {
    /// Price per read: the least value (gate^2 x error score) a read must have to be queued.
    pub lambda: f64,
    /// Unspent bytes carried into the next decode pass.
    pub reservoir: usize,
    /// Running mean of candidate values, the scale of `lambda`'s steps.
    pub vscale: f64,
}

impl RateState {
    /// Bytes a pass whose own budget is `base` may queue.
    pub fn allowance(&self, base: usize) -> usize {
        base + self.reservoir
    }

    /// Fold in a finished pass: it was allowed `allowed` bytes (from [`Self::allowance`]) and
    /// left `left` unspent; `mean_value` is the mean value of its refinement candidates.
    pub fn update(
        &mut self,
        base: usize,
        allowed: usize,
        left: usize,
        mean_value: Option<f64>,
        eta: f64,
        reservoir_tokens: f64,
    ) {
        if let Some(m) = mean_value {
            self.vscale = if self.vscale == 0.0 {
                m
            } else {
                0.95 * self.vscale + 0.05 * m
            };
        }
        let b = base.max(1) as f64;
        let over = (allowed.saturating_sub(left) as f64 - b) / b;
        self.lambda = (self.lambda + eta * self.vscale * over).max(0.0);
        self.reservoir = left.min((reservoir_tokens * b) as usize);
    }
}

/// One expert's feed-forward, `down(silu(gate x) * up x)`, for `m` token vectors `x` (`[m,
/// hidden]`), from its base record and, if given, its low record.
pub fn expert_ffn(
    cfg: &ModelConfig,
    base: &[u8],
    low: Option<&[u8]>,
    x: &[f32],
    m: usize,
) -> Vec<f32> {
    let (h, inter) = (cfg.hidden, cfg.inter);
    let (bo, lo) = PackMeta::expert_offsets(cfg);
    let (bg, lg) = (quant::base_bytes(inter, h), quant::low_bytes(inter, h));
    let (bd, ld) = (quant::base_bytes(h, inter), quant::low_bytes(h, inter));
    let xq = Xq::new(x, m, h);
    let mut g = vec![0f32; m * inter];
    let mut u = vec![0f32; m * inter];
    let part = |k: usize, nb: usize, nl: usize| {
        (&base[bo[k]..bo[k] + nb], low.map(|p| &p[lo[k]..lo[k] + nl]))
    };
    let (b0, l0) = part(0, bg, lg);
    quant::matmul_nested(b0, l0, inter, h, &xq, &mut g);
    let (b1, l1) = part(1, bg, lg);
    quant::matmul_nested(b1, l1, inter, h, &xq, &mut u);
    quant::silu_mul(&mut g, &u);
    let aq = Xq::new(&g, m, inter);
    let mut y = vec![0f32; m * h];
    let (b2, l2) = part(2, bd, ld);
    quant::matmul_nested(b2, l2, h, inter, &aq, &mut y);
    y
}

/// A device that can run some dense matmuls. Returns false to fall back to the CPU.
pub trait DenseOffload: Send + Sync {
    /// Compute `out[n, rows] = x[n, cols] . W[rows, cols]^T` for the dense matrix `name`.
    /// Return false (leaving `out` to the CPU path) if the device cannot run it.
    fn matmul(&self, name: &str, x: &[f32], n: usize, out: &mut [f32]) -> bool;
}

/// Buffers of the expert layers, kept between layers and tokens: allocating them anew costs page
/// faults on every use.
#[derive(Default)]
struct Scratch {
    /// the layer's input, quantised once for all experts
    xq: Xq,
    /// gate and up outputs, one row per (token, expert) use
    g: Vec<f32>,
    u: Vec<f32>,
    /// SiLU(gate) * up, quantised
    aq: Xq,
    /// expert outputs, one row per use
    y: Vec<f32>,
}

/// The parts of `buf` (rows of `width`, one per expert use) that belong to the experts `now`
/// (ascending plan indices; expert `i` has rows `first[i]..first[i] + picks[i].len()`).
fn split_uses<'a>(
    mut buf: &'a mut [f32],
    width: usize,
    now: &[usize],
    first: &[usize],
    picks: &[Vec<u32>],
) -> Vec<(usize, &'a mut [f32])> {
    let mut at = 0;
    now.iter()
        .map(|&i| {
            let rest = std::mem::take(&mut buf);
            let (_, rest) = rest.split_at_mut((first[i] - at) * width);
            let (mine, rest) = rest.split_at_mut(picks[i].len() * width);
            at = first[i] + picks[i].len();
            buf = rest;
            (i, mine)
        })
        .collect()
}

/// Read the tensors of `dense.bin` that a model or stage holding `layers` uses, one by one,
/// interleaving the matrices the panel kernels can run.
/// Returns the buffer, the bytes of it in use, and where each tensor is; every offset is a
/// multiple of 64.
fn load_dense(
    dir: &Path,
    meta: &PackMeta,
    layers: &std::ops::Range<usize>,
) -> Result<(AlignedBuf, usize, BTreeMap<String, DenseRec>)> {
    use std::io::Seek;
    let mut names = BTreeMap::new();
    let mut end = 0usize;
    let last = layers.end == meta.config.layers;
    let tied = !meta.dense.contains_key("lm_head");
    let wanted = |name: &str| -> bool {
        // per-layer tensors are named `l{layer}.{what}`
        let layer = name
            .strip_prefix('l')
            .and_then(|r| r.split_once('.'))
            .and_then(|(d, _)| d.parse::<usize>().ok());
        match (layer, name) {
            (Some(l), _) => layers.contains(&l),
            (None, "embed") => layers.start == 0 || (last && tied),
            (None, "norm" | "lm_head") => last,
            _ => false,
        }
    };
    for (k, r) in meta.dense.iter().filter(|(k, _)| wanted(k)) {
        // the embedding table is read row by row, unless it is also the output head
        let matmul = k != "embed" || (last && tied);
        let bytes = r
            .dtype
            .ggml()
            .filter(|_| matmul && panel::isa().is_some())
            .and_then(|t| panel::dense_bytes(t, r.rows, r.cols));
        let rec = DenseRec {
            off: end,
            bytes: bytes.unwrap_or(r.bytes),
            rows: r.rows,
            cols: r.cols,
            dt: r.dtype,
            panel: bytes.is_some(),
        };
        end = rec
            .bytes
            .checked_next_multiple_of(64)
            .and_then(|b| end.checked_add(b))
            .context("dense tensors overflow")?;
        names.insert(k.clone(), rec);
    }
    let mut dense = AlignedBuf::new(end);
    let mut f = std::fs::File::open(dir.join("dense.bin")).context("open dense.bin")?;
    let mut tmp = Vec::new();
    for (k, d) in &names {
        let r = &meta.dense[k];
        let out = &mut dense.as_mut_slice()[d.off..d.off + d.bytes];
        f.seek(std::io::SeekFrom::Start(r.offset as u64))?;
        if d.panel {
            tmp.resize(r.bytes, 0);
            f.read_exact(&mut tmp).context("read dense.bin")?;
            panel::dense_to_panels(r.dtype.ggml().unwrap(), &tmp, r.rows, r.cols, out);
        } else {
            f.read_exact(out).context("read dense.bin")?;
        }
    }
    Ok((dense, end, names))
}

fn rmsnorm(x: &mut [f32], w: &[f32], eps: f32) {
    let ms: f32 = quant::dot_f32(x, x) / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for (v, g) in x.iter_mut().zip(w) {
        *v = *v * r * g;
    }
}

/// RMSNorm of each `dim`-long row; in parallel only for several rows, since a parallel region
/// costs more than normalising one row.
/// Return freed heap memory to the system: glibc keeps freed blocks under 32 MB in its arenas,
/// so the GPU's start-up copies would otherwise stay counted against a memory limit.
#[cfg(feature = "ggml-gpu")]
fn give_back_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: malloc_trim only releases free heap pages
    unsafe {
        libc::malloc_trim(0);
    }
}

fn norm_rows(x: &mut [f32], dim: usize, w: &[f32], eps: f32) {
    if x.len() > dim {
        for_chunks(x, dim, |_, r| rmsnorm(r, w, eps));
    } else {
        rmsnorm(x, w, eps);
    }
}

impl Model {
    /// Load the pack in `dir`: read `dense.bin` and the base planes into RAM and start the
    /// refinement cache (`cache_bytes`) with `readers` SSD reader threads.
    pub fn load(dir: &Path, cache_bytes: usize, readers: usize, direct: bool) -> Result<Self> {
        Self::load_layers(dir, None, cache_bytes, readers, direct)
    }

    /// Like [`Model::load`], but holding only decoder layers `layers` (a pipeline stage): only
    /// their dense tensors and base planes are read, plus the embedding table on the first
    /// stage and the final norm and head on the last. `None` loads every layer.
    pub fn load_layers(
        dir: &Path,
        layers: Option<std::ops::Range<usize>>,
        cache_bytes: usize,
        readers: usize,
        direct: bool,
    ) -> Result<Self> {
        let meta = PackMeta::load(dir)?;
        let layers = layers.unwrap_or(0..meta.config.layers);
        let mut store =
            ExpertStore::open_layers(dir, &meta, layers.clone(), cache_bytes, readers, direct)?;
        store.use_panels(panel::isa().is_some());
        Self::with_store(dir, meta, layers, store)
    }

    /// Like [`Model::load`], with the base planes left on the SSD
    /// ([`ExpertStore::open_base_on_ssd`]): RAM must hold only the dense weights, the KV and the
    /// refinement cache, and whatever is free keeps the base planes used most.
    pub fn load_base_on_ssd(
        dir: &Path,
        cache_bytes: usize,
        readers: usize,
        direct: bool,
    ) -> Result<Self> {
        let meta = PackMeta::load(dir)?;
        let layers = 0..meta.config.layers;
        let store = ExpertStore::open_base_on_ssd(dir, &meta, cache_bytes, readers, direct)?;
        Self::with_store(dir, meta, layers, store)
    }

    fn with_store(
        dir: &Path,
        meta: PackMeta,
        layers: std::ops::Range<usize>,
        store: ExpertStore,
    ) -> Result<Self> {
        let cfg = meta.config.clone();
        let (dense, dense_bytes, names) = load_dense(dir, &meta, &layers)?;
        let profile = Profile::load(dir, &cfg)?;
        let hd = cfg.head_dim;
        let inv_freq = (0..hd / 2)
            .map(|i| 1.0 / cfg.rope_theta.powf(2.0 * i as f32 / hd as f32))
            .collect();
        Ok(Self {
            cfg,
            meta,
            dense,
            dense_bytes,
            store,
            layers,
            inv_freq,
            stats: ModelStats::default(),
            rate: parking_lot::Mutex::new(RateState::default()),
            names,
            #[cfg(feature = "ggml-gpu")]
            dir: dir.to_path_buf(),
            scratch: Default::default(),
            prefix: None,
            offload: None,
            profile,
            #[cfg(feature = "gpu-any")]
            gpu: None,
            #[cfg(feature = "gpu-any")]
            gpu_share: 1.0,
            #[cfg(feature = "ggml-gpu")]
            graph: None,
            #[cfg(feature = "ggml-gpu")]
            split: None,
            #[cfg(feature = "npu")]
            npu: None,
        })
    }

    /// Run the busiest experts of prefill passes on the NPU (or `npu::soft::Soft`), which keeps
    /// up to `bytes` of 4-bit experts in its own format. Returns a description of the device.
    #[cfg(feature = "npu")]
    pub fn enable_npu(
        &mut self,
        dev: std::sync::Arc<dyn crate::npu::Device>,
        bytes: usize,
    ) -> Result<String> {
        anyhow::ensure!(
            self.layers == (0..self.cfg.layers),
            "the NPU runs experts of whole models only, not of a pipeline stage"
        );
        let c = &self.cfg;
        let (eoff_base, eoff_low) = PackMeta::expert_offsets(c);
        let shape = crate::experts_gpu::Shape {
            layers: c.layers,
            experts: c.experts,
            hidden: c.hidden,
            inter: c.inter,
            base_rec: self.store.base_rec,
            low_payload: self.store.low_payload,
            eoff_base,
            eoff_low,
        };
        let npu = crate::npu::Experts::new(dev, shape, bytes)?;
        if npu.holds_all() {
            // once at start, so that the first prompt does not wait for it
            npu.load_all(|l, e| self.expert_rows(l, e, self.store.fetch_blocking(l, e)))?;
        }
        let info = npu.info();
        self.npu = Some(npu);
        Ok(info)
    }

    /// Copies of an expert's planes, row by row (they may be interleaved in RAM).
    #[cfg(feature = "npu")]
    fn expert_rows(
        &self,
        l: usize,
        e: usize,
        low: Option<Arc<AlignedBuf>>,
    ) -> (Vec<u8>, Option<Vec<u8>>) {
        let mut base = self.store.base(l, e).to_vec();
        let mut low = low.map(|b| b.as_slice().to_vec());
        if self.store.panels() {
            let (h, i) = (self.cfg.hidden, self.cfg.inter);
            panel::expert_base(&mut base, h, i, false);
            if let Some(low) = &mut low {
                panel::expert_low_rows(low, h, i);
            }
        }
        (base, low)
    }

    /// Run experts on the GPU. `backend`: "ggml" (llama.cpp's Vulkan or CUDA code, the
    /// default when built), "wgpu" (Tidal's own shaders), or "auto". `slots`: experts kept on
    /// the GPU (ggml: converted experts; wgpu: refinement planes, base planes always resident).
    /// Returns a description of the device.
    #[cfg(feature = "gpu-any")]
    pub fn enable_gpu(&mut self, backend: &str, slots: usize) -> Result<String> {
        anyhow::ensure!(
            self.layers == (0..self.cfg.layers),
            "the GPU backend runs whole models only, not a pipeline stage"
        );
        // the GPU code reads the pack's row layout
        anyhow::ensure!(
            self.store.use_panels(false),
            "the GPU needs the base planes in RAM (--base ram)"
        );
        let c = &self.cfg;
        let (eoff_base, eoff_low) = PackMeta::expert_offsets(c);
        let shape = crate::experts_gpu::Shape {
            layers: c.layers,
            experts: c.experts,
            hidden: c.hidden,
            inter: c.inter,
            base_rec: self.store.base_rec,
            low_payload: self.store.low_payload,
            eoff_base,
            eoff_low,
        };
        let backend = match backend {
            "auto" if cfg!(feature = "ggml-gpu") => "ggml",
            "auto" => "wgpu",
            b => b,
        };
        let g: Box<dyn crate::experts_gpu::ExpertGpu> = match backend {
            #[cfg(feature = "ggml-gpu")]
            "ggml" => Box::new(crate::ggml_gpu::GgmlExperts::new(shape, slots)?),
            #[cfg(feature = "gpu")]
            "wgpu" => Box::new(crate::gpu::GpuExperts::new(
                shape,
                self.store.base_all(),
                slots,
            )?),
            b => anyhow::bail!("GPU backend {b:?} is not in this build"),
        };
        let info = g.info().to_owned();
        self.gpu = Some(g);
        Ok(info)
    }

    /// Run the whole forward pass on the GPU (llama.cpp's ggml, Vulkan or CUDA): every layer in
    /// one graph per batch, every expert held on the GPU at 4 bits, starting from its base plane
    /// and refined in place as Tidal reads refinement planes. Needs GPU memory for the dense
    /// weights, all experts at 4 bits and `sessions` KV caches of `ctx_len` positions.
    #[cfg(feature = "ggml-gpu")]
    /// `expert_slots`: experts per layer the GPU holds (0: all); fewer makes its banks an expert
    /// cache for models whose experts do not all fit (see `GraphGpu::eval_cached`).
    pub fn enable_gpu_graph(
        &mut self,
        ctx_len: usize,
        sessions: usize,
        expert_slots: usize,
        two_bit: bool,
    ) -> Result<String> {
        use crate::gpu_graph::{ty, GpuWeight, GraphGpu, GraphShape};
        use std::borrow::Cow;
        let c = &self.cfg;
        anyhow::ensure!(
            self.layers == (0..c.layers),
            "the GPU forward pass needs every layer of the model in this process"
        );
        // the graph reads the pack's row layout, not the CPU's interleaved panels; with the
        // base on the SSD it reads the pack's row files and leaves the CPU its panels
        // split mode whenever the GPU holds only some experts (the CPU runs the others, from RAM
        // or the SSD); TIDAL_GPU_SPLIT=0 keeps the older mode that copies each missing expert
        // to the GPU, for comparison (not with the base on the SSD)
        // (packs with channel bundles store refinements bundle by bundle, which split mode's
        // row reads do not take apart yet: they keep the older mode)
        let split = self.store.base_on_ssd()
            || (expert_slots > 0
                && expert_slots < self.cfg.experts
                && self.store.bundles.is_none()
                && std::env::var("TIDAL_GPU_SPLIT").as_deref() != Ok("0"));
        if self.store.base_on_ssd() {
            anyhow::ensure!(
                expert_slots > 0 && expert_slots < self.cfg.experts,
                "with the experts on the SSD, --gpu-experts N (fewer than {}) sets how many per \
                 layer the GPU holds; the CPU runs the others",
                self.cfg.experts
            );
        } else if !split {
            anyhow::ensure!(
                self.store.use_panels(false),
                "the GPU needs the base planes in RAM (--base ram)"
            );
        }
        let rows = if split {
            let open = |f: &str| {
                std::fs::File::open(self.dir.join(f)).with_context(|| format!("open {f}"))
            };
            Some(SplitRows {
                base: open("base.bin")?,
                low: open("low.bin")?,
                fill: Default::default(),
            })
        } else {
            None
        };
        let c = &self.cfg;
        let shape = GraphShape {
            vocab: c.vocab,
            hidden: c.hidden,
            layers: c.layers,
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            experts: c.experts,
            top_k: c.top_k,
            inter: c.inter,
            rope_theta: c.rope_theta,
            eps: c.rms_eps,
            qk_norm: c.qk_norm,
            routing: c.routing,
        };
        let (eoff, _) = PackMeta::expert_offsets(c);
        let nb = [
            quant::base_bytes(c.inter, c.hidden),
            quant::base_bytes(c.inter, c.hidden),
            quant::base_bytes(c.hidden, c.inter),
        ];
        let gg_ty = |gt: crate::ggml::GgType| match gt {
            crate::ggml::GgType::Q8_0 => ty::Q8_0,
            crate::ggml::GgType::Q4K => ty::Q4_K,
            crate::ggml::GgType::Q6K => ty::Q6_K,
        };
        let dense = |name: &str| -> Option<GpuWeight<'_>> {
            if !self.names.contains_key(name) {
                return None;
            }
            let (d, rows, cols) = self.mat(name);
            let vector = rows == 1 || cols == 1;
            let (ty, data) = match d {
                // norm vectors stay f32
                Dense::F32(w) if vector => (
                    ty::F32,
                    Cow::Borrowed(unsafe {
                        // SAFETY: plain f32 data reinterpreted as bytes
                        std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4)
                    }),
                ),
                Dense::Gg(gt, w) => (gg_ty(gt), Cow::Borrowed(w)),
                // interleaved for the CPU's panel kernels: read the stored ggml blocks again
                Dense::Panel(gt, _) => {
                    let r = &self.meta.dense[name];
                    let mut b = vec![0u8; r.bytes];
                    let read = std::fs::File::open(self.dir.join("dense.bin")).and_then(|mut f| {
                        use std::io::{Read, Seek};
                        f.seek(std::io::SeekFrom::Start(r.offset as u64))?;
                        f.read_exact(&mut b)
                    });
                    if let Err(e) = read {
                        panic!("read {name} from dense.bin again: {e}");
                    }
                    (gg_ty(gt), Cow::Owned(b))
                }
                // Tidal's own formats and f32 matrices: ggml Q8_0 on the GPU, a kernel path real
                // packs (Q4_K, Q6_K, Q8_0) use too (suspected: ggml's f16 and f32 matmuls with
                // cooperative matrices gave wrong rows past the eighth token on CI's lavapipe)
                _ => {
                    let (w, _, _) = self.dense_f32(name);
                    let q = if cols.is_multiple_of(32) {
                        (
                            ty::Q8_0,
                            crate::ggml::quantize(crate::ggml::GgType::Q8_0, &w, rows, cols),
                        )
                    } else {
                        let b: Vec<u8> = w
                            .iter()
                            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                            .collect();
                        (ty::F16, b)
                    };
                    (q.0, Cow::Owned(q.1))
                }
            };
            let vec1 = ty == ty::F32 && vector;
            Some(GpuWeight {
                ty,
                cols: if vec1 { rows * cols } else { cols },
                rows: if vec1 { 1 } else { rows },
                data,
            })
        };
        let store = &self.store;
        // split mode fills its slots once the run's precision is known (`graph_pass`): start
        // them empty rather than read every one twice
        let zeros = vec![0u8; if rows.is_some() { nb[0].max(nb[2]) } else { 0 }];
        let base = |l: usize, e: usize, k: usize| match &rows {
            Some(_) => &zeros[..nb[k]],
            None => &store.base(l, e)[eoff[k]..eoff[k] + nb[k]],
        };
        let g = GraphGpu::new(shape, ctx_len, sessions, expert_slots, two_bit, dense, base)?;
        // one token through the whole graph now, so an op the GPU lacks shows up here; then a
        // prompt-sized batch, so the GPU builds its matrix-matrix code at load and not during
        // the first prompt (id 0 is no session's, so the slot is free again for the first one)
        // (a whole prompt piece, so a card short of memory for one says so now, not mid-run)
        let x = vec![0f32; self.cfg.hidden * crate::gpu_graph::prompt_chunk().min(g.ctx_len)];
        let (slot, _) = g.slot(0);
        g.eval(slot, 0, &x[..self.cfg.hidden], 1, true)?;
        g.eval(slot, 0, &x, 0, false)?;
        let info = g.info.clone();
        self.graph = Some(g);
        if rows.is_some() {
            // the CPU now runs only experts: it needs the embedding, the norms before them and
            // the routers (it reads ahead by them); the GPU holds attention and the output head
            self.keep_dense(|n| {
                n == "embed" || n == "norm" || n.ends_with(".ffn_norm") || n.ends_with(".router")
            });
        } else {
            give_back_memory();
        }
        self.split = rows;
        Ok(info)
    }

    /// Split mode (the GPU holds only some experts): expert uses the GPU ran and the CPU ran.
    pub fn gpu_split_stats(&self) -> (u64, u64) {
        #[cfg(feature = "ggml-gpu")]
        return self.graph.as_ref().map_or((0, 0), |g| g.split_stats());
        #[cfg(not(feature = "ggml-gpu"))]
        (0, 0)
    }

    /// The GPU expert cache's counters (batches, graph passes, experts loaded), if it has one.
    pub fn gpu_cache_stats(&self) -> Option<(u64, u64, u64)> {
        #[cfg(feature = "ggml-gpu")]
        return self.graph.as_ref().and_then(|g| g.cache_stats());
        #[cfg(not(feature = "ggml-gpu"))]
        None
    }

    /// Bytes the GPU forward pass holds, and refined experts uploaded so far.
    #[cfg(feature = "ggml-gpu")]
    pub fn gpu_graph_stats(&self) -> Option<(usize, u64)> {
        self.graph.as_ref().map(|g| (g.bytes(), g.uploads()))
    }

    /// Share full 16-token KV blocks between sessions with the same prompt prefix.
    pub fn enable_prefix_cache(&mut self, kv: KvMode, cap_blocks: usize) {
        self.prefix = Some(parking_lot::Mutex::new(crate::kv::PrefixPool::new(
            kv, cap_blocks,
        )));
    }

    /// For a fresh session: attach cached KV blocks matching the start of `prompt` and record
    /// those tokens as done. Returns how many prompt tokens were reused; forward the rest.
    /// At least one token is always left so the caller gets logits.
    pub fn reuse_prefix(&self, sess: &mut Session, prompt: &[u32]) -> usize {
        let Some(p) = &self.prefix else { return 0 };
        if sess.kv.len != 0 || prompt.len() < 2 {
            return 0;
        }
        let n = p.lock().attach(&mut sess.kv, prompt, prompt.len() - 1);
        sess.tokens.extend_from_slice(&prompt[..n]);
        n
    }

    /// Sensitivity-allocated floor (technique 9): pin the refinements with the highest
    /// `gate mass x base error energy` in RAM, up to `bytes`, so those experts never drop to
    /// their 2-bit base plane. `mass` is per expert record, from a calibration pass. With
    /// `use_energy` false the score is gate mass alone. Returns how many were pinned.
    pub fn pin_floor(&mut self, mass: &HashMap<u32, f32>, bytes: usize, use_energy: bool) -> usize {
        let slots = bytes / self.store.low_rec.max(1);
        let ex = self.cfg.experts;
        let mut v: Vec<(f64, u32)> = mass
            .iter()
            .map(|(&k, &m)| {
                let (l, e) = (k as usize / ex, k as usize % ex);
                let err = if use_energy {
                    self.store.base_error_energy(l, e)
                } else {
                    1.0
                };
                (m as f64 * err, k)
            })
            .filter(|x| x.0 > 0.0)
            .collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let keys: Vec<u32> = v.into_iter().take(slots).map(|(_, k)| k).collect();
        self.store.pin(&keys)
    }

    /// Bytes of dense weights held in RAM.
    pub fn dense_bytes(&self) -> usize {
        self.dense_bytes
    }

    /// Keep only the dense tensors `keep` names, in a buffer of their size (the GPU holds the
    /// others), and give the freed memory back to the system.
    #[cfg(feature = "ggml-gpu")]
    fn keep_dense(&mut self, keep: impl Fn(&str) -> bool) {
        let mut names = BTreeMap::new();
        let mut end = 0usize;
        for (k, r) in self.names.iter().filter(|(k, _)| keep(k)) {
            names.insert(k.clone(), DenseRec { off: end, ..*r });
            end = (end + r.bytes).next_multiple_of(64);
        }
        let mut dense = AlignedBuf::new(end);
        for (k, r) in &names {
            let old = self.names[k];
            dense.as_mut_slice()[r.off..r.off + r.bytes]
                .copy_from_slice(&self.dense.as_slice()[old.off..old.off + old.bytes]);
        }
        (self.dense, self.names, self.dense_bytes) = (dense, names, end);
        give_back_memory();
    }

    fn rec(&self, name: &str) -> DenseRec {
        *self
            .names
            .get(name)
            .unwrap_or_else(|| panic!("dense tensor {name} missing from pack"))
    }

    fn mat(&self, name: &str) -> (Dense<'_>, usize, usize) {
        let DenseRec {
            off,
            bytes,
            rows,
            cols,
            dt,
            panel,
        } = self.rec(name);
        let s = &self.dense.as_slice()[off..off + bytes];
        let d = match dt {
            _ if panel => Dense::Panel(dt.ggml().unwrap(), s),
            // SAFETY: `s` is in bounds (sliced above); `dense` is 4096-aligned and every tensor
            // offset is a multiple of 64 (see `load_dense`), so the pointer is
            // aligned for u16 and
            // f32; any bit pattern is a valid u16/f32. Values are little-endian, as written by
            // the packer (Tidal supports little-endian targets only).
            DType::Bf16 => Dense::Bf16(unsafe {
                std::slice::from_raw_parts(s.as_ptr() as *const u16, bytes / 2)
            }),
            // SAFETY: as for Bf16.
            DType::F32 => Dense::F32(unsafe {
                std::slice::from_raw_parts(s.as_ptr() as *const f32, bytes / 4)
            }),
            DType::Q8 => Dense::Q8(s),
            DType::GgQ8_0 | DType::GgQ4K | DType::GgQ6K => Dense::Gg(dt.ggml().unwrap(), s),
            DType::Q4 => {
                let bb = quant::base_bytes(rows, cols);
                Dense::Q4(&s[..bb], &s[bb..])
            }
        };
        (d, rows, cols)
    }

    fn vecf(&self, name: &str) -> &[f32] {
        let DenseRec { off, bytes, dt, .. } = self.rec(name);
        assert_eq!(dt, DType::F32);
        let s = &self.dense.as_slice()[off..off + bytes];
        // SAFETY: as in `mat`: in bounds, 64-byte aligned, any bit pattern is a valid f32.
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const f32, bytes / 4) }
    }

    fn linear(&self, name: &str, x: &[f32], n: usize) -> Vec<f32> {
        let (d, rows, cols) = self.mat(name);
        let mut out = vec![0f32; n * rows];
        if let Some(o) = &self.offload {
            if o.matmul(name, x, n, &mut out) {
                return out;
            }
        }
        quant::matmul_dense(&d, rows, cols, x, n, &mut out);
        out
    }

    /// Several matrices applied to the same input (attention's q, k and v): one activation
    /// quantisation and one parallel region on the CPU. With a dense offload each runs alone.
    fn linear_multi(&self, names: &[&str], x: &[f32], n: usize) -> Vec<Vec<f32>> {
        if self.offload.is_some() {
            return names.iter().map(|nm| self.linear(nm, x, n)).collect();
        }
        let mats: Vec<(Dense<'_>, usize, usize)> = names.iter().map(|nm| self.mat(nm)).collect();
        let cols = mats[0].2;
        assert!(
            mats.iter().all(|m| m.2 == cols),
            "matrices take inputs of different lengths"
        );
        let mut outs: Vec<Vec<f32>> = mats.iter().map(|m| vec![0f32; n * m.1]).collect();
        let ws: Vec<(Dense<'_>, usize)> = mats.into_iter().map(|(d, r, _)| (d, r)).collect();
        let mut refs: Vec<&mut [f32]> = outs.iter_mut().map(|o| o.as_mut_slice()).collect();
        quant::matmul_dense_multi(&ws, cols, x, n, &mut refs);
        outs
    }

    /// Names of the dense weight matrices used in matmuls (not the embedding table).
    pub fn dense_matrices(&self) -> Vec<String> {
        self.names
            .iter()
            .filter(|(k, v)| v.dt != DType::F32 && k.as_str() != "embed")
            .map(|(k, _)| k.clone())
            .collect()
    }

    /// A dense matrix dequantised to f32 [rows, cols], for uploading to an accelerator.
    pub fn dense_f32(&self, name: &str) -> (Vec<f32>, usize, usize) {
        let (_, rows, cols) = self.mat(name);
        let mut w = vec![0f32; rows * cols];
        for (r, row) in w.chunks_mut(cols).enumerate() {
            self.dense_row(name, r, row);
        }
        (w, rows, cols)
    }

    fn embed(&self, tok: u32, out: &mut [f32]) {
        self.dense_row("embed", tok as usize, out)
    }

    fn dense_row(&self, name: &str, t: usize, out: &mut [f32]) {
        let (d, _rows, cols) = self.mat(name);
        match d {
            Dense::Bf16(w) => {
                for i in 0..cols {
                    out[i] = f32::from_bits((w[t * cols + i] as u32) << 16);
                }
            }
            Dense::F32(w) => out.copy_from_slice(&w[t * cols..(t + 1) * cols]),
            Dense::Q4(b, l) => {
                let bpr = (cols / quant::G) * quant::BASE_GROUP;
                let lpr = (cols / quant::G) * quant::LOW_GROUP;
                quant::dequant_row_nested(
                    &b[t * bpr..(t + 1) * bpr],
                    Some(&l[t * lpr..(t + 1) * lpr]),
                    out,
                );
            }
            Dense::Panel(gt, w) => panel::dequant_dense_row(gt, w, cols, t, out),
            Dense::Gg(gt, w) => {
                let rb = crate::ggml::row_bytes(gt, cols);
                crate::ggml::dequant_row(gt, &w[t * rb..(t + 1) * rb], out);
            }
            Dense::Q8(w) => {
                let bpr = (cols / quant::G) * quant::Q8_GROUP;
                let r = &w[t * bpr..(t + 1) * bpr];
                for g in 0..cols / quant::G {
                    let o = &r[g * quant::Q8_GROUP..(g + 1) * quant::Q8_GROUP];
                    let dd = half::f16::from_le_bytes([o[0], o[1]]).to_f32();
                    for i in 0..quant::G {
                        out[g * quant::G + i] = (o[2 + i] as i8) as f32 * dd;
                    }
                }
            }
        }
    }

    /// Rotary position embedding, "rotate half" layout (pairs i and i + head_dim/2), as in
    /// Hugging Face's Llama-style models.
    fn rope(&self, x: &mut [f32], turns: &[(f32, f32)]) {
        for v in x.chunks_exact_mut(self.cfg.head_dim) {
            let (a, b) = v.split_at_mut(turns.len());
            for ((x1, x2), (s, c)) in a.iter_mut().zip(b).zip(turns) {
                (*x1, *x2) = (*x1 * c - *x2 * s, *x2 * c + *x1 * s);
            }
        }
    }

    /// An empty session with a KV cache in format `kv`.
    pub fn new_session(&self, kv: KvMode) -> Session {
        Session {
            kv: KvCache::new(kv, self.layers.len(), self.cfg.kv_dim(), self.cfg.head_dim),
            tokens: Vec::new(),
            cand_uses: 0,
            cand_refined: 0,
            mass: HashMap::new(),
            gpu_id: {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                NEXT.fetch_add(1, Relaxed)
            },
        }
    }

    /// Router: returns per token the chosen (expert, weight) pairs sorted by weight, descending.
    /// The router of layer `l` on `x` (`[n, hidden]`): each token's top-k (expert, gate weight).
    pub fn route(&self, l: usize, x: &[f32], n: usize) -> Vec<Vec<(usize, f32)>> {
        let cfg = &self.cfg;
        let logits = self.linear(&format!("l{l}.router"), x, n);
        (0..n)
            .map(|t| {
                let lg = &logits[t * cfg.experts..(t + 1) * cfg.experts];
                let mut idx: Vec<usize> = (0..cfg.experts).collect();
                // total_cmp: a NaN logit (bad weights) must not panic
                idx.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]).then(a.cmp(&b)));
                idx.truncate(cfg.top_k);
                match cfg.routing {
                    Routing::SoftmaxTopK { renorm } => {
                        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let z: f32 = lg.iter().map(|v| (v - mx).exp()).sum();
                        let mut ch: Vec<(usize, f32)> =
                            idx.iter().map(|&e| (e, (lg[e] - mx).exp() / z)).collect();
                        if renorm {
                            let s: f32 = ch.iter().map(|c| c.1).sum();
                            ch.iter_mut().for_each(|c| c.1 /= s);
                        }
                        ch
                    }
                    Routing::TopKSoftmax => {
                        let mx = lg[idx[0]];
                        let ex: Vec<f32> = idx.iter().map(|&e| (lg[e] - mx).exp()).collect();
                        let s: f32 = ex.iter().sum();
                        idx.iter().zip(ex).map(|(&e, v)| (e, v / s)).collect()
                    }
                }
            })
            .collect()
    }

    /// The mixture-of-experts block for layer `l`. `budget` is the SSD bytes still allowed to be
    /// queued in this pass (Tidal mode); queued reads are subtracted from it.
    fn moe(
        &self,
        l: usize,
        x: &[f32],
        n: usize,
        decode: bool,
        opts: &RunOpts,
        pc: &mut PassCtx,
    ) -> Vec<f32> {
        let mut routes = self.route(l, x, n);
        if let Some(h) = &opts.hook {
            if let Some(y) = h.0.layer(self, l, x, n, decode, &mut routes) {
                return y;
            }
        }
        if decode && opts.max_experts > 0 {
            routes.iter_mut().for_each(|r| r.truncate(opts.max_experts));
        }
        self.moe_routes(l, x, n, routes, None, decode, opts, pc)
    }

    /// [`Model::moe`] with the routing given: `routes[t]` is row t's (expert, gate weight),
    /// highest weight first. `skip[e]`: expert `e` runs elsewhere (the GPU's split mode), so it
    /// is neither run, read nor voted for here, while the others keep their ranks;
    /// `skip[experts + e]`, where given, says the same of the next layer's.
    #[allow(clippy::too_many_arguments)]
    fn moe_routes(
        &self,
        l: usize,
        x: &[f32],
        n: usize,
        routes: Vec<Vec<(usize, f32)>>,
        skip: Option<&[bool]>,
        decode: bool,
        opts: &RunOpts,
        pc: &mut PassCtx,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let here = |e: usize| !skip.is_some_and(|s| s[e]);
        // routes are sorted by gate weight; the frequency policy votes only for the top few
        let vote = self.store.vote_top();
        self.store.observe(
            l,
            routes
                .iter()
                .flat_map(|r| r.iter().take(vote).copied())
                .filter(|&(e, _)| here(e)),
        );
        for (t, r) in routes.iter().enumerate() {
            let u = &mut pc.usage[pc.sess[t]];
            for &(e, w) in r {
                *u.entry((l * cfg.experts + e) as u32).or_insert(0.0) += w;
            }
        }
        let rec = self.store.low_rec;
        let nb = self.store.nb;
        // channel bundles: reads extend a refinement by `k` bundles, partial prefixes run
        let k = if self.store.bundles.is_some() && opts.decode == Precision::Tidal {
            opts.bundle_reads
        } else {
            0
        };
        #[cfg(feature = "gpu-any")]
        let k = if self.gpu.is_some() { 0 } else { k };
        let step = if k > 0 {
            k.min(nb) * self.store.unit
        } else {
            rec
        };
        // queue a read for (layer, expert) charged to bucket `b`; returns true if one was queued
        let queue = |l: usize, e: usize, b: usize, budget: &mut [usize]| -> bool {
            if budget[b] < step {
                return false;
            }
            let got = if k > 0 {
                self.store.request_bundles(l, e, k)
            } else if self.store.request(l, e) {
                rec
            } else {
                0
            };
            budget[b] = budget[b].saturating_sub(got);
            got > 0
        };

        // candidate order: by gate, or by gate^2 * error score (PagedMoE's pre-I/O allocator)
        let by_profile = opts.refine_rank == RefineRank::Profile;
        let order = |l: usize, r: &[(usize, f32)]| -> Vec<(usize, f32)> {
            let mut v = r.to_vec();
            if let (true, Some(p)) = (by_profile, &self.profile) {
                let key = |&(e, w): &(usize, f32)| w * w * p.score(l, e);
                v.sort_by(|a, b| key(b).total_cmp(&key(a)));
            }
            v
        };

        // value of refining expert e at gate w; rate control prices reads by it
        let value = |l: usize, e: usize, w: f32| -> f64 {
            let s = match (&self.profile, by_profile) {
                (Some(p), true) => p.score(l, e),
                _ => 1.0,
            };
            (w * w * s) as f64
        };

        // the next layer's experts that run here, not on the GPU
        let next = |e: usize| !skip.is_some_and(|s| s.get(cfg.experts + e) == Some(&true));
        // base planes on the SSD: start reading this layer's, and those the next layer probably
        // needs
        if self.store.base_on_ssd() {
            for r in &routes {
                self.store
                    .base_soon(l, r.iter().map(|&(e, _)| e).filter(|&e| here(e)));
            }
            if decode && opts.lookahead && l + 1 < self.layers.end {
                for r in &self.route(l + 1, x, n) {
                    self.store
                        .base_soon(l + 1, r.iter().map(|&(e, _)| e).filter(|&e| next(e)));
                }
            }
        }

        // lookahead: queue refinements for the predicted top-R experts of the next layer
        if decode && opts.decode == Precision::Tidal && opts.lookahead && l + 1 < self.layers.end {
            let pred = self.route(l + 1, x, n);
            for (t, p) in pred.iter().enumerate() {
                let b = pc.bucket[t];
                for &(e, w) in order(l + 1, p)
                    .iter()
                    .filter(|&&(e, _)| next(e))
                    .take(opts.refine_top)
                {
                    if value(l + 1, e, w) >= pc.price
                        && self.store.state(l + 1, e) == 0
                        && queue(l + 1, e, b, &mut pc.budget)
                    {
                        self.stats.issued.fetch_add(1, Relaxed);
                        self.stats.lookahead_issued.fetch_add(1, Relaxed);
                    }
                }
            }
        }

        // group token uses by expert; `rank` is the position in the candidate order
        let mut by_e: BTreeMap<usize, Vec<ExpertUse>> = BTreeMap::new();
        for (t, r) in routes.iter().enumerate() {
            for (rank, &(e, w)) in order(l, r).iter().enumerate() {
                if here(e) {
                    by_e.entry(e).or_default().push((t, w, rank));
                }
            }
        }
        let want_full_prefill = !decode && (opts.prefill_full || opts.decode == Precision::Full);
        let blocking = want_full_prefill || (decode && opts.decode == Precision::Full);
        // decide precision per expert. Blocking modes fetch inside the parallel loop below, so
        // experts whose planes are ready run while other reads are still in flight (PagedMoE
        // section 7.2) instead of every read finishing before any expert starts.
        let mut plan: Vec<Planned> = Vec::with_capacity(by_e.len());
        if blocking {
            // queue every read first so the reader threads work in parallel
            for &e in by_e.keys() {
                self.store.request(l, e);
            }
            if !decode && opts.prefill_ahead && l + 1 < self.layers.end {
                // the SSD would sit idle while this layer computes: read what the next layer's
                // router picks from this layer's input, if the cache has room for both
                let next = self.route(l + 1, x, n);
                let next: BTreeSet<usize> = next.iter().flatten().map(|u| u.0).collect();
                if by_e.len() + next.len() <= self.store.capacity() / rec {
                    for e in next {
                        self.store.request(l + 1, e);
                    }
                }
            }
        }
        for (e, uses) in by_e {
            let low = if blocking {
                None
            } else if opts.decode == Precision::Tidal {
                // decode, or a prefill that follows decode (APRO-MoE: never wait in prefill
                // either; use what is cached, queue the rest within the budget)
                let best_rank = uses.iter().map(|u| u.2).min().unwrap();
                if best_rank < opts.refine_top {
                    let v = uses
                        .iter()
                        .filter(|u| u.2 < opts.refine_top)
                        .map(|u| value(l, e, u.1))
                        .fold(0.0, f64::max);
                    pc.vsum += v;
                    pc.vcnt += 1;
                    let have = if k > 0 {
                        self.store.try_low_partial(l, e)
                    } else {
                        self.store.try_low(l, e).map(|b| (b, nb))
                    };
                    match have {
                        Some(b) if b.1 == nb => Some(b),
                        have => {
                            // charge the candidate token's bucket with the most budget left, so
                            // a waited-on agent's share pays for experts it shares with others
                            let b = uses
                                .iter()
                                .filter(|u| u.2 < opts.refine_top)
                                .map(|u| pc.bucket[u.0])
                                .max_by_key(|&b| pc.budget[b]);
                            if let Some(b) = b {
                                if v >= pc.price && queue(l, e, b, &mut pc.budget) {
                                    self.stats.issued.fetch_add(1, Relaxed);
                                }
                            }
                            have
                        }
                    }
                } else if opts.use_resident {
                    if k > 0 {
                        self.store.try_low_partial(l, e)
                    } else {
                        self.store.try_low(l, e).map(|b| (b, nb))
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if decode && !blocking {
                let nu = uses.len() as u64;
                let got = low.as_ref().map_or(0, |b| b.1);
                let full = got == nb;
                self.stats.all_uses.fetch_add(nu, Relaxed);
                if full {
                    self.stats.all_refined.fetch_add(nu, Relaxed);
                }
                let c = uses.iter().filter(|u| u.2 < opts.refine_top).count() as u64;
                if c > 0 {
                    let mut lc = self.stats.layer_cand.lock();
                    if lc.len() < cfg.layers {
                        lc.resize(cfg.layers, (0, 0));
                    }
                    lc[l].0 += c;
                    if low.is_some() {
                        lc[l].1 += c;
                    }
                }
                self.stats.cand_uses.fetch_add(c, Relaxed);
                self.stats.cand_bundles.fetch_add(c * got as u64, Relaxed);
                if full {
                    self.stats.cand_refined.fetch_add(c, Relaxed);
                } else if got > 0 {
                    self.stats.cand_partial.fetch_add(c, Relaxed);
                }
                for u in uses.iter().filter(|u| u.2 < opts.refine_top) {
                    let cs = &mut pc.cand[pc.sess[u.0]];
                    cs.0 += 1;
                    if full {
                        cs.1 += 1;
                    }
                }
            }
            if decode && blocking {
                // blocking modes refine every use (a failed read is counted in the model's
                // totals below, not here)
                for u in &uses {
                    let cs = &mut pc.cand[pc.sess[u.0]];
                    cs.0 += 1;
                    cs.1 += 1;
                }
            }
            plan.push((e, uses, low));
        }
        if blocking {
            // ready experts first, so the first threads compute while the rest load. Each key is
            // read once: reads finish during the sort, and a key that changes mid-sort breaks
            // the total order (the standard library then panics)
            plan.sort_by_cached_key(|p| self.store.state(l, p.0) != 2);
        }
        #[cfg(feature = "npu")]
        if let Some(npu) = self.npu.as_ref().filter(|npu| !decode && !npu.stopped()) {
            return self.run_plan_with_npu(npu, l, plan, x, n, blocking, opts, pc);
        }
        self.run_plan(l, plan, x, n, decode, blocking, opts, pc)
    }

    /// Prefill: the busiest experts on the NPU and the others on the CPU (or GPU) at the same
    /// time. Experts on the NPU always have both planes.
    #[cfg(feature = "npu")]
    #[allow(clippy::too_many_arguments)]
    fn run_plan_with_npu(
        &self,
        npu: &crate::npu::Experts,
        l: usize,
        mut plan: Vec<Planned>,
        x: &[f32],
        n: usize,
        blocking: bool,
        opts: &RunOpts,
        pc: &mut PassCtx,
    ) -> Vec<f32> {
        // busiest first; of the experts the NPU has or has room for, it takes as many as keep
        // both sides equally busy
        plan.sort_by_key(|p| std::cmp::Reverse(p.1.len()));
        let mut room = npu.room(l);
        let (mut plan, mut rest): (Vec<_>, Vec<_>) = plan.into_iter().partition(|p| {
            let has = npu.has(l, p.0);
            let fits = has || room > 0;
            room -= (fits && !has) as usize;
            fits
        });
        let tokens: Vec<usize> = plan.iter().map(|p| p.1.len()).collect();
        let others = rest.iter().map(|p| p.1.len()).sum();
        rest.extend(plan.split_off(npu.split(&tokens, others)));
        let missing: Vec<usize> = (0..plan.len())
            .filter(|&i| !npu.has(l, plan[i].0))
            .collect();
        if blocking {
            for &i in &missing {
                let low = self.store.fetch_blocking(l, plan[i].0);
                plan[i].2 = low.map(|b| (b, self.store.nb));
            }
        }
        let load = |&i: &usize| match &plan[i].2 {
            // complete planes only; a prefix of channel bundles stays on the CPU
            Some((low, k)) if *k == self.store.nb => {
                let (base, low) = self.expert_rows(l, plan[i].0, Some(low.clone()));
                npu.load(l, plan[i].0, &base, low.as_deref())
            }
            _ => Ok(()),
        };
        let loaded = missing.par_iter().map(load).collect::<Result<()>>();
        let (plan, stay): (Vec<_>, _) = plan.into_iter().partition(|p| npu.has(l, p.0));
        rest.extend(stay);

        let rows: Vec<Vec<usize>> = plan
            .iter()
            .map(|p| p.1.iter().map(|u| u.0).collect())
            .collect();
        let jobs: Vec<_> = plan
            .iter()
            .zip(&rows)
            .map(|(p, rows)| crate::npu::Job { expert: p.0, rows })
            .collect();
        let rest_rows = rest.iter().map(|p| p.1.len()).sum();
        let (ys, mut out) = std::thread::scope(|sc| {
            let ys = sc.spawn(|| loaded.and_then(|_| npu.run(l, &jobs, x)));
            let t = Instant::now();
            let out = self.run_plan(l, rest, x, n, false, blocking, opts, pc);
            npu.cpu_took(rest_rows, t.elapsed());
            (ys.join().expect("NPU thread panicked"), out)
        });
        match ys {
            Ok(ys) => {
                let h = self.cfg.hidden;
                for (p, y) in plan.iter().zip(&ys) {
                    for (u, y) in p.1.iter().zip(y.chunks_exact(h)) {
                        let o = &mut out[u.0 * h..(u.0 + 1) * h];
                        o.iter_mut().zip(y).for_each(|(o, y)| *o += u.1 * y);
                    }
                }
            }
            Err(e) => {
                eprintln!("warning: the NPU failed ({e:#}); the CPU continues alone");
                npu.give_up();
                let ys = self.run_plan(l, plan, x, n, false, blocking, opts, pc);
                out.iter_mut().zip(&ys).for_each(|(o, y)| *o += y);
            }
        }
        out
    }

    /// Run the planned experts of layer `l` and add up each token's outputs.
    #[allow(clippy::too_many_arguments)]
    fn run_plan(
        &self,
        l: usize,
        #[cfg_attr(not(feature = "gpu-any"), allow(unused_mut))] mut plan: Vec<Planned>,
        x: &[f32],
        n: usize,
        decode: bool,
        blocking: bool,
        opts: &RunOpts,
        pc: &mut PassCtx,
    ) -> Vec<f32> {
        let (h, nb) = (self.cfg.hidden, self.store.nb);
        // decode counters for blocking modes, once the planes are known
        let count_blocking = |uses: &[ExpertUse], refined: bool| {
            if decode && blocking {
                let nu = uses.len() as u64;
                self.stats.all_uses.fetch_add(nu, Relaxed);
                self.stats.cand_uses.fetch_add(nu, Relaxed);
                if refined {
                    self.stats.all_refined.fetch_add(nu, Relaxed);
                    self.stats.cand_refined.fetch_add(nu, Relaxed);
                    self.stats.cand_bundles.fetch_add(nu * nb as u64, Relaxed);
                }
            }
        };

        let mut out = vec![0f32; n * h];
        let add = |out: &mut [f32], uses: &[ExpertUse], y: &[f32]| {
            for (i, u) in uses.iter().enumerate() {
                let o = &mut out[u.0 * h..(u.0 + 1) * h];
                for j in 0..h {
                    o[j] += u.1 * y[i * h + j];
                }
            }
        };
        #[cfg(feature = "gpu-any")]
        if let Some(g) = &self.gpu {
            // the GPU runs its share of the layer in one submission, so blocking modes fetch every
            // plane first (no pipelining here)
            if blocking {
                for p in plan.iter_mut().filter(|p| p.2.is_none()) {
                    p.2 = self.store.fetch_blocking(l, p.0).map(|b| (b, nb));
                    count_blocking(&p.1, p.2.is_some());
                }
            }
            // the experts with the most tokens go to the GPU (bigger batches suit it best) until
            // its share of token-uses is reached; the CPU runs the rest at the same time
            let mut plan = plan;
            plan.sort_by_key(|p| std::cmp::Reverse(p.1.len()));
            let total: usize = plan.iter().map(|p| p.1.len()).sum();
            let want = (self.gpu_share.clamp(0.0, 1.0) * total as f32).round() as usize;
            let (mut k, mut acc) = (0, 0);
            while k < plan.len() && acc < want {
                acc += plan[k].1.len();
                k += 1;
            }
            let cpu_part = plan.split_off(k);
            let gpu_part = plan;
            let (gpu_res, cpu_res) = std::thread::scope(|sc| {
                let gpu_thread = sc.spawn(|| {
                    if gpu_part.is_empty() {
                        return Ok(Vec::new());
                    }
                    let jobs: Vec<crate::experts_gpu::Job> = gpu_part
                        .iter()
                        .map(|(e, uses, low)| crate::experts_gpu::Job {
                            expert: *e,
                            tokens: uses.len(),
                            base: self.store.base(l, *e),
                            low: low.as_ref().map(|b| b.0.as_slice()),
                        })
                        .collect();
                    let mut xs = Vec::with_capacity(acc * h);
                    for (_, uses, _) in &gpu_part {
                        for u in uses {
                            xs.extend_from_slice(&x[u.0 * h..(u.0 + 1) * h]);
                        }
                    }
                    g.run_layer(l, &jobs, &xs)
                });
                let cpu: Vec<_> = cpu_part
                    .into_par_iter()
                    .map(|(e, uses, low)| {
                        let y = self.expert_cpu(l, e, &uses, low.as_ref().map(|b| (&*b.0, b.1)), x);
                        (uses, y)
                    })
                    .collect();
                (gpu_thread.join().expect("GPU thread panicked"), cpu)
            });
            for (uses, y) in &cpu_res {
                add(&mut out, uses, y);
            }
            match gpu_res {
                Ok(ys) => {
                    let mut row = 0;
                    for (_, uses, _) in &gpu_part {
                        add(&mut out, uses, &ys[row * h..(row + uses.len()) * h]);
                        row += uses.len();
                    }
                }
                Err(e) => {
                    static WARNED: std::sync::Once = std::sync::Once::new();
                    WARNED.call_once(|| {
                        eprintln!("warning: GPU experts failed ({e:#}); using the CPU")
                    });
                    let ys: Vec<_> = gpu_part
                        .par_iter()
                        .map(|(e, uses, low)| {
                            self.expert_cpu(l, *e, uses, low.as_ref().map(|b| (&*b.0, b.1)), x)
                        })
                        .collect();
                    for ((_, uses, _), y) in gpu_part.iter().zip(&ys) {
                        add(&mut out, uses, y);
                    }
                }
            }
            return out;
        }
        if self.store.panels() {
            // a plane still being read may be used if the decode rule would use it from RAM
            let late = |uses: &[ExpertUse]| {
                opts.decode == Precision::Tidal
                    && (opts.use_resident || uses.iter().any(|u| u.2 < opts.refine_top))
            };
            let wait = Duration::from_micros(if decode { opts.wait_us } else { 0 });
            let blocking = blocking.then_some(&count_blocking as &dyn Fn(&[ExpertUse], bool));
            // packs with channel bundles never use panels, so every record here is complete
            let plan = plan
                .into_iter()
                .map(|(e, u, low)| (e, u, low.map(|p| p.0)))
                .collect();
            for uses in self.experts_panel(l, plan, x, n, blocking, (&late, wait), &mut out) {
                // refined after all: the planes came while the layer's other experts ran
                if decode {
                    self.stats.all_refined.fetch_add(uses.len() as u64, Relaxed);
                    for u in uses.iter().filter(|u| u.2 < opts.refine_top) {
                        self.stats.cand_refined.fetch_add(1, Relaxed);
                        pc.cand[pc.sess[u.0]].1 += 1;
                    }
                }
            }
            return out;
        }
        let mut results: Vec<(usize, Vec<ExpertUse>, Vec<f32>)> = plan
            .into_par_iter()
            .map(|(e, uses, low)| {
                let low = match low {
                    None if blocking => {
                        let b = self.store.fetch_blocking(l, e);
                        count_blocking(&uses, b.is_some());
                        b.map(|b| (b, nb))
                    }
                    low => low,
                };
                let y = self.expert_cpu(l, e, &uses, low.as_ref().map(|b| (&*b.0, b.1)), x);
                (e, uses, y)
            })
            .collect();
        // add in expert order: the plan's order depends on which reads finished first, and float
        // sums in a different order give slightly different logits from run to run
        results.sort_unstable_by_key(|r| r.0);
        for (_, uses, y) in &results {
            add(&mut out, uses, y);
        }
        out
    }

    /// Run the planned experts on the panel kernels and add their outputs to `out`. All threads
    /// share the rows of all experts, so two chosen experts keep four threads busy. In blocking
    /// modes the experts whose planes are in RAM run first, while the rest load. Otherwise the
    /// experts whose planes are being read run last and use them if they arrive within `wait`
    /// of the others finishing. Returns the uses of the experts refined that way.
    #[allow(clippy::too_many_arguments)]
    fn experts_panel(
        &self,
        l: usize,
        mut plan: Vec<(usize, Vec<ExpertUse>, Option<Arc<AlignedBuf>>)>,
        x: &[f32],
        n: usize,
        blocking: Option<&dyn Fn(&[ExpertUse], bool)>,
        (may_late, wait): (&dyn Fn(&[ExpertUse]) -> bool, Duration),
        out: &mut [f32],
    ) -> Vec<Vec<ExpertUse>> {
        let (h, inter) = (self.cfg.hidden, self.cfg.inter);
        // expert order, so sums do not depend on which reads finished first
        plan.sort_unstable_by_key(|p| p.0);
        let total: usize = plan.iter().map(|p| p.1.len()).sum();
        let mut first = Vec::with_capacity(plan.len());
        let mut acc = 0;
        for p in &plan {
            first.push(acc);
            acc += p.1.len();
        }
        let sc = &mut *self.scratch.lock();
        sc.xq.set(x, n, h);
        sc.g.resize(total * inter, 0.0);
        sc.u.resize(total * inter, 0.0);
        sc.y.resize(total * h, 0.0);
        let (bo, lo) = PackMeta::expert_offsets(&self.cfg);
        let picks: Vec<Vec<u32>> = plan
            .iter()
            .map(|p| p.1.iter().map(|u| u.0 as u32).collect())
            .collect();
        let mut todo: Vec<usize> = (0..plan.len()).collect();
        let mut late = Vec::new();
        let mut round = 0;
        while !todo.is_empty() {
            round += 1;
            let mut now = std::mem::take(&mut todo);
            if let Some(count_blocking) = blocking {
                (now, todo) = now
                    .into_iter()
                    .partition(|&i| plan[i].2.is_some() || self.store.state(l, plan[i].0) == 2);
                if now.is_empty() {
                    now.push(todo.remove(0));
                }
                for &i in &now {
                    let p = &mut plan[i];
                    p.2 = self.store.fetch_blocking(l, p.0);
                    count_blocking(&p.1, p.2.is_some());
                }
            } else {
                if round == 1 {
                    (now, todo) = now.into_iter().partition(|&i| {
                        let (e, uses, low) = &plan[i];
                        low.is_some() || !may_late(uses) || self.store.state(l, *e) == 0
                    });
                }
                if round == 2 || now.is_empty() {
                    now.append(&mut todo);
                    let until = Instant::now() + wait;
                    for &i in &now {
                        let p = &mut plan[i];
                        p.2 = self.store.wait_low(l, p.0, until);
                        if p.2.is_some() {
                            late.push(p.1.clone());
                        }
                    }
                }
            }
            // the three products of expert `i`; `k` is 0 for gate, 1 for up, 2 for down
            let weights = |i: usize, k: usize| {
                let (r, c) = if k == 2 { (h, inter) } else { (inter, h) };
                let (nb, nl) = (quant::base_bytes(r, c), quant::low_bytes(r, c));
                let low = plan[i].2.as_ref().map(|b| b.as_slice());
                panel::Fmt::Nested(
                    &self.store.base(l, plan[i].0)[bo[k]..bo[k] + nb],
                    low.map(|b| &b[lo[k]..lo[k] + nl]),
                )
            };
            let mut jobs = Vec::with_capacity(2 * now.len());
            for (k, buf) in [&mut sc.g, &mut sc.u].into_iter().enumerate() {
                for (i, out) in split_uses(buf, inter, &now, &first, &picks) {
                    jobs.push(panel::Job {
                        w: weights(i, k),
                        rows: inter,
                        x: &sc.xq,
                        pick: &picks[i],
                        out,
                    });
                }
            }
            panel::run(&mut jobs);
            drop(jobs);
            // SiLU(gate) * up, then quantise it as the input of down
            let uses: Vec<usize> = now
                .iter()
                .flat_map(|&i| first[i]..first[i] + picks[i].len())
                .collect();
            let g = SendPtr(sc.g.as_mut_ptr());
            let u = &sc.u;
            sc.aq.set_with(uses.len(), inter, |j| {
                let o = uses[j] * inter;
                // SAFETY: row `uses[j]` of `g`, which has `total` rows; `set_with` asks for each
                // `j` once and `uses` has no repeats.
                let g = unsafe { std::slice::from_raw_parts_mut(g.at(o), inter) };
                quant::silu_mul(g, &u[o..o + inter]);
                g
            });
            let mut at = 0;
            let rows: Vec<Vec<u32>> = now
                .iter()
                .map(|&i| {
                    at += picks[i].len();
                    ((at - picks[i].len()) as u32..at as u32).collect()
                })
                .collect();
            let mut jobs: Vec<_> = split_uses(&mut sc.y, h, &now, &first, &picks)
                .into_iter()
                .zip(&rows)
                .map(|((i, out), pick)| panel::Job {
                    w: weights(i, 2),
                    rows: h,
                    x: &sc.aq,
                    pick,
                    out,
                })
                .collect();
            panel::run(&mut jobs);
        }
        // each token's experts, in expert order
        let mut by_tok: Vec<Vec<(f32, usize)>> = vec![Vec::new(); n];
        for (p, f) in plan.iter().zip(&first) {
            for (j, u) in p.1.iter().enumerate() {
                by_tok[u.0].push((u.1, f + j));
            }
        }
        for (o, uses) in out.chunks_exact_mut(h).zip(&by_tok) {
            for &(w, row) in uses {
                for (o, y) in o.iter_mut().zip(&sc.y[row * h..(row + 1) * h]) {
                    *o += w * y;
                }
            }
        }
        late
    }

    /// One expert (gate, up, SiLU, down) on the CPU for the tokens in `uses`; returns their rows.
    /// Copy every refinement that is ready in RAM to the GPU's expert banks (Tidal mode), or all
    /// of them (full mode: read from the SSD first). Base mode keeps the base planes.
    #[cfg(feature = "ggml-gpu")]
    fn graph_refresh(&self, g: &crate::gpu_graph::GraphGpu, opts: &RunOpts) {
        if g.two_bit() {
            return; // 2-bit banks are never refined
        }
        let c = &self.cfg;
        if opts.decode == Precision::Base {
            return;
        }
        let (eb, el) = PackMeta::expert_offsets(c);
        let nb = [
            quant::base_bytes(c.inter, c.hidden),
            quant::base_bytes(c.inter, c.hidden),
            quant::base_bytes(c.hidden, c.inter),
        ];
        let nl = [
            quant::low_bytes(c.inter, c.hidden),
            quant::low_bytes(c.inter, c.hidden),
            quant::low_bytes(c.hidden, c.inter),
        ];
        let refined = g.refined();
        // experts outside the GPU's cache are refined as they are loaded, not here
        let held = g.held();
        let full = opts.decode == Precision::Full;
        if full {
            // queue every missing read first so the reader threads work in parallel
            for l in 0..c.layers {
                for e in 0..c.experts {
                    if held[l * c.experts + e] && !refined[l * c.experts + e] {
                        self.store.request(l, e);
                    }
                }
            }
        }
        for l in 0..c.layers {
            let lows: Vec<(usize, Arc<AlignedBuf>)> = (0..c.experts)
                .filter(|&e| held[l * c.experts + e] && !refined[l * c.experts + e])
                .filter_map(|e| {
                    let low = if full {
                        self.store.fetch_blocking(l, e)
                    } else if self.store.state(l, e) == 2 {
                        self.store.try_low(l, e)
                    } else {
                        None
                    };
                    low.map(|b| (e, b))
                })
                .collect();
            if lows.is_empty() {
                continue;
            }
            let items: Vec<crate::gpu_graph::ExpertPlanes<'_>> = lows
                .iter()
                .map(|(e, low)| {
                    let (b, lo) = (self.store.base(l, *e), low.as_slice());
                    (
                        *e,
                        std::array::from_fn(|k| &b[eb[k]..eb[k] + nb[k]]),
                        std::array::from_fn(|k| &lo[el[k]..el[k] + nl[k]]),
                    )
                })
                .collect();
            if let Err(err) = g.refine_layer(l, &items) {
                eprintln!("warning: {err:#}");
                return;
            }
        }
    }

    /// One batch through the GPU forward pass: replays history the GPU does not hold, runs the
    /// new tokens in chunks, then does Tidal's bookkeeping from the experts the GPU chose
    /// (usage, refinement reads within the budget, counters). Logits as `forward_batch_inner`.
    #[cfg(feature = "ggml-gpu")]
    #[allow(clippy::too_many_arguments)]
    fn graph_pass(
        &self,
        g: &crate::gpu_graph::GraphGpu,
        sessions: &mut [&mut Session],
        toks: &[(usize, u32)],
        decode: bool,
        opts: &RunOpts,
        pc: &mut PassCtx,
        all_logits: bool,
    ) -> Vec<Vec<f32>> {
        let chunk = crate::gpu_graph::prompt_chunk();
        let c = &self.cfg;
        let h = c.hidden;
        let split = self.split.as_ref();
        if split.is_none() {
            self.graph_refresh(g, opts);
        }
        let refined = g.refined();
        let cached = g.cache_stats().is_some();
        // with every expert refined in full mode the routing changes nothing: skip reading it
        // (an expert cache needs it to see misses)
        let route = cached || !(opts.decode == Precision::Full && refined.iter().all(|&r| r));
        let (eb, el) = PackMeta::expert_offsets(c);
        let dims = [
            (c.inter, c.hidden),
            (c.inter, c.hidden),
            (c.hidden, c.inter),
        ];
        // an expert the GPU's cache lacks, as Q4_1: refined when its planes are at hand (full
        // mode reads them), else its base
        let load = |l: usize, e: usize, q: &mut [Vec<u8>; 3]| -> bool {
            let low = if opts.decode == Precision::Full {
                self.store.fetch_blocking(l, e)
            } else if opts.decode != Precision::Base && self.store.state(l, e) == 2 {
                self.store.try_low(l, e)
            } else {
                None
            };
            let b = self.store.base(l, e);
            for (k, &(rows, cols)) in dims.iter().enumerate() {
                let base = &b[eb[k]..eb[k] + quant::base_bytes(rows, cols)];
                let lo = low
                    .as_ref()
                    .map(|lo| &lo.as_slice()[el[k]..el[k] + quant::low_bytes(rows, cols)]);
                g.to_bank(base, lo, rows, cols, &mut q[k]);
            }
            low.is_some() && !g.two_bit()
        };
        // split mode: the GPU's experts come from the pack's row files, refined unless the
        // policy is base only, so they run as the CPU would run them
        let (ne, brec, lrec) = (c.experts, self.store.base_rec, self.store.low_rec);
        let refine = opts.decode != Precision::Base && !g.two_bit();
        let load_split = |l: usize, e: usize, q: &mut [Vec<u8>; 3]| -> bool {
            let r = split.expect("split mode");
            let key = l * ne + e;
            let b = SplitRows::read(&r.base, key * brec, brec);
            let lo = if refine {
                SplitRows::read(&r.low, key * lrec, lrec)
            } else {
                Vec::new()
            };
            for (k, &(rows, cols)) in dims.iter().enumerate() {
                let base = &b[eb[k]..eb[k] + quant::base_bytes(rows, cols)];
                let low = refine.then(|| &lo[el[k]..el[k] + quant::low_bytes(rows, cols)]);
                g.to_bank(base, low, rows, cols, &mut q[k]);
            }
            refine
        };
        if let Some(r) = split {
            let mut fill = r.fill.lock();
            if *fill != Some(opts.decode) {
                g.refill(&load_split)
                    .unwrap_or_else(|e| panic!("GPU forward pass failed: {e:#}"));
                *fill = Some(opts.decode);
            }
        }
        let embed = |ts: &[u32]| {
            let mut x = vec![0f32; ts.len() * h];
            for (i, &t) in ts.iter().enumerate() {
                self.embed(t, &mut x[i * h..(i + 1) * h]);
            }
            x
        };
        let fail = |e: anyhow::Error| -> ! { panic!("GPU forward pass failed: {e:#}") };
        let mut out = vec![Vec::new(); sessions.len()];
        for (s, sess) in sessions.iter_mut().enumerate() {
            let idx: Vec<usize> = (0..toks.len()).filter(|&i| toks[i].0 == s).collect();
            if idx.is_empty() {
                continue;
            }
            let (slot, held) = g.slot(sess.gpu_id);
            let len = sess.kv.len;
            let mut have = held.min(len);
            while have < len {
                let m = (len - have).min(chunk);
                let x = embed(&sess.tokens[have..have + m]);
                if split.is_some() {
                    // history the GPU no longer holds: redone with no SSD budget and outside
                    // this pass's counters
                    let mut quiet = PassCtx {
                        sess: Vec::new(),
                        bucket: Vec::new(),
                        budget: vec![0],
                        usage: vec![HashMap::new(); pc.usage.len()],
                        cand: vec![(0, 0); pc.cand.len()],
                        price: 0.0,
                        vsum: 0.0,
                        vcnt: 0,
                    };
                    self.split_eval(g, slot, have, &x, 0, s, false, opts, &mut quiet)
                        .unwrap_or_else(|e| fail(e));
                } else if cached {
                    g.eval_cached(slot, have, &x, 0, &load)
                        .unwrap_or_else(|e| fail(e));
                } else {
                    g.eval(slot, have, &x, 0, false).unwrap_or_else(|e| fail(e));
                }
                have += m;
            }
            let mut done = 0;
            while done < idx.len() {
                let m = (idx.len() - done).min(chunk);
                let part = &idx[done..done + m];
                let ts: Vec<u32> = part.iter().map(|&i| toks[i].1).collect();
                let lr = if all_logits {
                    m
                } else if done + m == idx.len() {
                    1
                } else {
                    0
                };
                let r = if split.is_some() {
                    self.split_eval(g, slot, len + done, &embed(&ts), lr, s, decode, opts, pc)
                } else if cached {
                    g.eval_cached(slot, len + done, &embed(&ts), lr, &load)
                } else {
                    g.eval(slot, len + done, &embed(&ts), lr, route)
                }
                .unwrap_or_else(|e| fail(e));
                out[s].extend_from_slice(&r.logits);
                if split.is_some() {
                    // the CPU's share was accounted as it ran; let hot experts move to the GPU
                    g.promote(if decode { 4 } else { 16 }, &load_split)
                        .unwrap_or_else(|e| fail(e));
                } else if route {
                    // with an expert cache the pass may have loaded experts: account by what ran
                    let now = if cached { g.refined() } else { Vec::new() };
                    let rf = if cached { &now } else { &refined };
                    self.graph_account(&r, part, decode, opts, pc, rf);
                } else if decode {
                    self.graph_account_all_refined(part, opts, pc);
                }
                done += m;
            }
        }
        out
    }

    /// One batch in the GPU's split mode, the CPU running the experts the GPU lacks on Tidal's
    /// usual path (SSD reads, budget, bounded wait) for session `s`'s rows.
    #[cfg(feature = "ggml-gpu")]
    #[allow(clippy::too_many_arguments)]
    fn split_eval(
        &self,
        g: &crate::gpu_graph::GraphGpu,
        slot: usize,
        start: usize,
        x: &[f32],
        logits_rows: usize,
        s: usize,
        decode: bool,
        opts: &RunOpts,
        pc: &mut PassCtx,
    ) -> Result<crate::gpu_graph::EvalOut> {
        let c = &self.cfg;
        let (h, k) = (c.hidden, c.top_k);
        let mut cpu = |l: usize, mid: &[f32], sel: &[i32], wts: &[f32], held: &[bool]| {
            let n = mid.len() / h;
            let mut x = mid.to_vec();
            norm_rows(&mut x, h, self.vecf(&format!("l{l}.ffn_norm")), c.rms_eps);
            let routes = (0..n)
                .map(|i| {
                    (0..k)
                        .map(|j| (sel[i * k + j] as usize, wts[i * k + j]))
                        .collect()
                })
                .collect();
            // the rows here are this session's, not the batch's: index them as such
            let bucket = if pc.budget.len() == 1 { 0 } else { s };
            let sess = std::mem::replace(&mut pc.sess, vec![s; n]);
            let buckets = std::mem::replace(&mut pc.bucket, vec![bucket; n]);
            let y = self.moe_routes(l, &x, n, routes, Some(held), decode, opts, pc);
            pc.sess = sess;
            pc.bucket = buckets;
            y
        };
        g.eval_split(slot, start, x, logits_rows, &mut cpu)
    }

    /// Tidal's per-layer bookkeeping for a batch the GPU ran (what `moe` does on the CPU path,
    /// without lookahead): `part[i]` is the batch index of row i of `r`.
    #[cfg(feature = "ggml-gpu")]
    fn graph_account(
        &self,
        r: &crate::gpu_graph::EvalOut,
        part: &[usize],
        decode: bool,
        opts: &RunOpts,
        pc: &mut PassCtx,
        refined: &[bool],
    ) {
        let c = &self.cfg;
        let (n, k) = (part.len(), c.top_k);
        let rec = self.store.low_rec;
        let vote = self.store.vote_top();
        let by_profile = opts.refine_rank == RefineRank::Profile;
        let tidal = opts.decode == Precision::Tidal;
        for l in 0..c.layers {
            let routes: Vec<Vec<(usize, f32)>> = (0..n)
                .map(|i| {
                    let o = (l * n + i) * k;
                    (0..k)
                        .map(|j| (r.sel[o + j] as usize, r.wts[o + j]))
                        .filter(|&(e, _)| e < c.experts)
                        .collect()
                })
                .collect();
            self.store
                .observe(l, routes.iter().flat_map(|r| r.iter().take(vote).copied()));
            for (i, rt) in routes.iter().enumerate() {
                let t = part[i];
                let u = &mut pc.usage[pc.sess[t]];
                for &(e, w) in rt {
                    *u.entry((l * c.experts + e) as u32).or_insert(0.0) += w;
                }
                let mut ord = rt.clone();
                if let (true, Some(p)) = (by_profile, &self.profile) {
                    let key = |&(e, w): &(usize, f32)| w * w * p.score(l, e);
                    ord.sort_by(|a, b| key(b).total_cmp(&key(a)));
                }
                let b = pc.bucket[t];
                for (rank, &(e, _)) in ord.iter().enumerate() {
                    let is_ref = refined[l * c.experts + e];
                    let cand = rank < opts.refine_top;
                    if tidal
                        && cand
                        && !is_ref
                        && pc.budget[b] >= rec
                        && self.store.state(l, e) == 0
                        && self.store.request(l, e)
                    {
                        pc.budget[b] -= rec;
                        self.stats.issued.fetch_add(1, Relaxed);
                    }
                    if decode {
                        self.stats.all_uses.fetch_add(1, Relaxed);
                        if is_ref {
                            self.stats.all_refined.fetch_add(1, Relaxed);
                        }
                        if cand {
                            self.stats.cand_uses.fetch_add(1, Relaxed);
                            let cs = &mut pc.cand[pc.sess[t]];
                            cs.0 += 1;
                            if is_ref {
                                self.stats.cand_refined.fetch_add(1, Relaxed);
                                cs.1 += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    /// The counters `graph_account` keeps, for a batch where every expert is refined and the
    /// routing was not read back: every use, and every top-`refine_top` use, was refined.
    #[cfg(feature = "ggml-gpu")]
    fn graph_account_all_refined(&self, part: &[usize], opts: &RunOpts, pc: &mut PassCtx) {
        let c = &self.cfg;
        let uses = (c.layers * c.top_k) as u64;
        let cand = (c.layers * opts.refine_top.min(c.top_k)) as u64;
        for &t in part {
            self.stats.all_uses.fetch_add(uses, Relaxed);
            self.stats.all_refined.fetch_add(uses, Relaxed);
            self.stats.cand_uses.fetch_add(cand, Relaxed);
            self.stats.cand_refined.fetch_add(cand, Relaxed);
            let cs = &mut pc.cand[pc.sess[t]];
            cs.0 += cand;
            cs.1 += cand;
        }
    }

    fn expert_cpu(
        &self,
        l: usize,
        e: usize,
        uses: &[ExpertUse],
        low: Option<(&AlignedBuf, usize)>,
        x: &[f32],
    ) -> Vec<f32> {
        let h = self.cfg.hidden;
        let m = uses.len();
        let mut xe = vec![0f32; m * h];
        for (i, u) in uses.iter().enumerate() {
            xe[i * h..(i + 1) * h].copy_from_slice(&x[u.0 * h..(u.0 + 1) * h]);
        }
        let base = self.store.base(l, e);
        match (low, &self.store.bundles) {
            // part of the record: the bundles that arrived run refined, the rest on base
            (Some((b, n)), Some(lay)) if n < self.store.nb => {
                crate::bundles::expert_ffn_bundles(&self.cfg, lay, base, b.as_slice(), n, &xe, m)
            }
            (low, _) => expert_ffn(&self.cfg, base, low.map(|b| b.0.as_slice()), &xe, m),
        }
    }

    /// Run `tokens` through the model, appending to the session's KV cache.
    /// Returns logits for the last token, or for every token if `all_logits`.
    pub fn forward(
        &self,
        sess: &mut Session,
        tokens: &[u32],
        opts: &RunOpts,
        all_logits: bool,
    ) -> Vec<f32> {
        let tail = opts.prefill_tail;
        if tail >= 2 && opts.prefill_full && tokens.len() > tail + 1 {
            // technique 4: the head never waits (decode rule), the tail runs at exact 4-bit, so
            // the tokens nearest the next decode see exact experts
            let h = tokens.len() - tail;
            let mut head = opts.clone();
            head.prefill_full = false;
            head.prefill_tail = 0;
            let mut rest = opts.clone();
            rest.prefill_tail = 0;
            let mut a = self.forward(sess, &tokens[..h], &head, all_logits);
            let b = self.forward(sess, &tokens[h..], &rest, all_logits);
            if all_logits {
                a.extend_from_slice(&b);
                return a;
            }
            return b;
        }
        let toks: Vec<(usize, u32)> = tokens.iter().map(|&t| (0, t)).collect();
        let mut s = [sess];
        let mut out = self.forward_batch(&mut s, &toks, opts, all_logits);
        out.pop().unwrap()
    }

    /// Ingest prompt tokens, including a single token left after prefix reuse.
    pub fn prefill(
        &self,
        sess: &mut Session,
        tokens: &[u32],
        opts: &RunOpts,
        all_logits: bool,
    ) -> Vec<f32> {
        let toks: Vec<(usize, u32)> = tokens.iter().map(|&t| (0, t)).collect();
        self.prefill_batch(&mut [sess], &toks, opts, all_logits)
            .pop()
            .unwrap()
    }

    /// Ingest prompt tokens for several sessions using the prefill precision policy.
    pub fn prefill_batch(
        &self,
        sessions: &mut [&mut Session],
        toks: &[(usize, u32)],
        opts: &RunOpts,
        all_logits: bool,
    ) -> Vec<Vec<f32>> {
        self.forward_batch_inner(sessions, toks, opts, all_logits, Some(false))
    }

    /// One forward pass over tokens from several sessions at once (continuous batching, as in
    /// vLLM and llama.cpp's server): every weight is read once per pass instead of once per agent.
    /// `toks` holds (session index, token); a session's tokens must be in order.
    /// Returns, per session, the logits of its last token (or of all its tokens if `all_logits`).
    pub fn forward_batch(
        &self,
        sessions: &mut [&mut Session],
        toks: &[(usize, u32)],
        opts: &RunOpts,
        all_logits: bool,
    ) -> Vec<Vec<f32>> {
        self.forward_batch_inner(sessions, toks, opts, all_logits, None)
    }

    /// As [`Model::forward_batch`], for decode steps that carry guessed tokens
    /// ([`crate::spec`]): the decode precision and SSD budget apply to every token, although a
    /// session may have several. Returns the logits of every token.
    pub fn decode_batch(
        &self,
        sessions: &mut [&mut Session],
        toks: &[(usize, u32)],
        opts: &RunOpts,
    ) -> Vec<Vec<f32>> {
        self.forward_batch_inner(sessions, toks, opts, true, Some(true))
    }

    /// The logits after `t`, the token just written: from the last pass if it guessed `t`, or
    /// else from a pass over `t` and new guesses. On the CPU
    /// the logits are bit for bit what one pass per token gives (in Tidal mode, up to which
    /// refinements arrive in time, as always); a GPU may round a longer pass differently.
    /// Call [`Session::rollback`] with [`crate::spec::Guesser::held`] tokens fewer when done
    /// before the session is used in another way.
    pub fn next_logits(
        &self,
        sess: &mut Session,
        t: u32,
        opts: &RunOpts,
        g: &mut crate::spec::Guesser,
    ) -> Vec<f32> {
        let len = sess.kv.len - g.held();
        if let Some(logits) = g.ready(t) {
            return logits;
        }
        // shortcut: the session's working set (`mass`) keeps the rejected guesses' gate mass; it
        // only ranks reads ahead, and decays within some tens of tokens
        sess.rollback(len);
        #[allow(unused_mut)]
        let mut ctx = self.cfg.max_ctx;
        #[cfg(feature = "ggml-gpu")]
        if let Some(gpu) = &self.graph {
            ctx = ctx.min(gpu.ctx_len);
        }
        let toks = g.plan(t, ctx.saturating_sub(len + 1));
        let batch: Vec<(usize, u32)> = toks.iter().map(|&t| (0, t)).collect();
        let t0 = Instant::now();
        let rows = self.decode_batch(&mut [sess], &batch, opts).pop().unwrap();
        g.ran(&toks, rows, Some(t0.elapsed().as_secs_f64()))
    }

    fn forward_batch_inner(
        &self,
        sessions: &mut [&mut Session],
        toks: &[(usize, u32)],
        opts: &RunOpts,
        all_logits: bool,
        decode: Option<bool>,
    ) -> Vec<Vec<f32>> {
        let t0 = std::time::Instant::now();
        let out = self.forward_batch_body(sessions, toks, opts, all_logits, decode);
        if gpu_prof() {
            // beside the per-pass lines from ggml_graph.c: what the whole step costs
            eprintln!(
                "tidal forward: {} tokens in {:.2} ms",
                toks.len(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        out
    }

    fn forward_batch_body(
        &self,
        sessions: &mut [&mut Session],
        toks: &[(usize, u32)],
        opts: &RunOpts,
        all_logits: bool,
        decode: Option<bool>,
    ) -> Vec<Vec<f32>> {
        match self.forward_stage(sessions, toks, None, opts, all_logits, decode) {
            StageOut::Logits(v) => v,
            StageOut::Hidden(_) => panic!(
                "this model holds layers {}..{} of {}; run it through forward_stage",
                self.layers.start, self.layers.end, self.cfg.layers
            ),
        }
    }

    /// [`Model::forward_batch`] for one pipeline stage. `input` is the hidden state entering
    /// this stage's first layer (`[toks.len(), hidden]`), or `None` on the first stage, which
    /// embeds the tokens. A stage that ends before the last layer returns the hidden state
    /// leaving it; the last stage returns logits. Each stage keeps the KV of its own layers in
    /// its sessions, so only `hidden` floats per token cross a stage boundary. `decode` says
    /// whether the decode or the prefill precision policy applies; `None` picks decode for one
    /// token per session and prefill otherwise.
    pub fn forward_stage(
        &self,
        sessions: &mut [&mut Session],
        toks: &[(usize, u32)],
        input: Option<&[f32]>,
        opts: &RunOpts,
        all_logits: bool,
        decode: Option<bool>,
    ) -> StageOut {
        let cfg = &self.cfg;
        let n = toks.len();
        let ns = sessions.len();
        let (hdim, qd, kvd) = (cfg.hidden, cfg.q_dim(), cfg.kv_dim());
        let mut count = vec![0usize; ns];
        let pos: Vec<usize> = toks
            .iter()
            .map(|&(s, _)| {
                let p = sessions[s].kv.len + count[s];
                count[s] += 1;
                p
            })
            .collect();
        // unless the caller says, one token per session is decode; anything longer is prefill
        let decode = decode.unwrap_or_else(|| count.iter().all(|&c| c <= 1));
        // the per-token SSD budget scales with the batch in decode; prefill gets one token's worth
        let total = if decode {
            opts.budget_bytes.saturating_mul(n)
        } else {
            opts.budget_bytes
        };
        let sess_of: Vec<usize> = toks.iter().map(|t| t.0).collect();
        // rate control: the pooled decode budget plus the reservoir, and this pass's price
        let rate_on = decode
            && opts.decode == Precision::Tidal
            && opts.rate_reservoir > 0.0
            && opts.priority.len() < ns;
        let (total, price) = if rate_on {
            let r = self.rate.lock();
            (r.allowance(total), r.lambda)
        } else {
            (total, 0.0)
        };
        let mut pc = if opts.priority.len() >= ns && decode {
            // technique 6: split the batch's budget by the weights of the sessions in it
            let active: Vec<bool> = count.iter().map(|&c| c > 0).collect();
            let w: Vec<f64> = (0..ns).map(|s| opts.priority[s] as f64).collect();
            let sh = split_shares(&w, &active, opts.priority_floor as f64);
            PassCtx {
                bucket: sess_of.clone(),
                budget: sh.iter().map(|x| (total as f64 * x) as usize).collect(),
                sess: sess_of,
                usage: vec![HashMap::new(); ns],
                cand: vec![(0, 0); ns],
                price: 0.0,
                vsum: 0.0,
                vcnt: 0,
            }
        } else {
            PassCtx {
                bucket: vec![0; n],
                budget: vec![total],
                sess: sess_of,
                usage: vec![HashMap::new(); ns],
                cand: vec![(0, 0); ns],
                price,
                vsum: 0.0,
                vcnt: 0,
            }
        };
        if decode {
            self.stats.decode_tokens.fetch_add(n as u64, Relaxed);
        } else {
            self.stats.prefill_tokens.fetch_add(n as u64, Relaxed);
        }
        #[allow(unused_mut)]
        let mut gpu_logits: Option<Vec<Vec<f32>>> = None;
        #[cfg(feature = "ggml-gpu")]
        if let (Some(g), None) = (&self.graph, input) {
            gpu_logits =
                Some(self.graph_pass(g, sessions, toks, decode, opts, &mut pc, all_logits));
        }
        let mut hs = match input {
            Some(x) => {
                assert_eq!(x.len(), n * hdim, "stage input must be [tokens, hidden]");
                x.to_vec()
            }
            None => {
                assert_eq!(
                    self.layers.start, 0,
                    "a later stage needs its input hidden state"
                );
                let mut hs = vec![0f32; n * hdim];
                for (i, &(_, t)) in toks.iter().enumerate() {
                    self.embed(t, &mut hs[i * hdim..(i + 1) * hdim]);
                }
                hs
            }
        };
        // the rotations of each position, once for all heads and layers
        let half = self.inv_freq.len();
        let turns: Vec<(f32, f32)> = pos
            .iter()
            .flat_map(|&p| self.inv_freq.iter().map(move |f| (p as f32 * f).sin_cos()))
            .collect();
        let l0 = self.layers.start;
        // the GPU forward pass ran every layer already
        let run = if gpu_logits.is_some() {
            l0..l0
        } else {
            self.layers.clone()
        };
        for l in run {
            let kl = l - l0;
            let mut x = hs.clone();
            let an = self.vecf(&format!("l{l}.attn_norm"));
            norm_rows(&mut x, hdim, an, cfg.rms_eps);
            let (qn, kn, vn) = (
                format!("l{l}.q_proj"),
                format!("l{l}.k_proj"),
                format!("l{l}.v_proj"),
            );
            let mut qkv = if quant::fused_qkv() {
                self.linear_multi(&[&qn, &kn, &vn], &x, n)
            } else {
                vec![
                    self.linear(&qn, &x, n),
                    self.linear(&kn, &x, n),
                    self.linear(&vn, &x, n),
                ]
            };
            let v = qkv.pop().unwrap();
            let mut k = qkv.pop().unwrap();
            let mut q = qkv.pop().unwrap();
            match cfg.qk_norm {
                QkNorm::None => {}
                QkNorm::Full => {
                    let qn = self.vecf(&format!("l{l}.q_norm"));
                    let kn = self.vecf(&format!("l{l}.k_norm"));
                    q.chunks_mut(qd).for_each(|r| rmsnorm(r, qn, cfg.rms_eps));
                    k.chunks_mut(kvd).for_each(|r| rmsnorm(r, kn, cfg.rms_eps));
                }
                QkNorm::PerHead => {
                    let qn = self.vecf(&format!("l{l}.q_norm"));
                    let kn = self.vecf(&format!("l{l}.k_norm"));
                    q.chunks_mut(cfg.head_dim)
                        .for_each(|r| rmsnorm(r, qn, cfg.rms_eps));
                    k.chunks_mut(cfg.head_dim)
                        .for_each(|r| rmsnorm(r, kn, cfg.rms_eps));
                }
            }
            for i in 0..n {
                let s = toks[i].0;
                let turns = &turns[i * half..(i + 1) * half];
                self.rope(&mut q[i * qd..(i + 1) * qd], turns);
                self.rope(&mut k[i * kvd..(i + 1) * kvd], turns);
                sessions[s]
                    .kv
                    .push(kl, &k[i * kvd..(i + 1) * kvd], &v[i * kvd..(i + 1) * kvd]);
            }
            let mut att = vec![0f32; n * qd];
            {
                // one head of a run of a session's consecutive tokens is one unit of work
                let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
                for i in 0..n {
                    match runs.last_mut() {
                        Some(r) if r.len() < RUN && toks[r.start].0 == toks[i].0 => r.end += 1,
                        _ => runs.push(i..i + 1),
                    }
                }
                let hd = cfg.head_dim;
                let sessions = &*sessions;
                let o = SendPtr(att.as_mut_ptr());
                pool().run(runs.len() * cfg.heads, |u| {
                    let (r, h) = (runs[u / cfg.heads].clone(), u % cfg.heads);
                    let at = |i: usize| (i * cfg.heads + h) * hd;
                    let mut qh = vec![0f32; 2 * r.len() * hd];
                    let (qh, out) = qh.split_at_mut(r.len() * hd);
                    for (i, x) in r.clone().zip(qh.chunks_mut(hd)) {
                        x.copy_from_slice(&q[at(i)..at(i) + hd]);
                    }
                    let kv = &sessions[toks[r.start].0].kv;
                    kv.attend_run(kl, qh, h, cfg.heads, pos[r.start] + 1, decode, out);
                    for (i, x) in r.zip(out.chunks(hd)) {
                        // SAFETY: head `h` of token `i` in `att`, which holds `n * heads * hd`
                        // floats; no other unit touches it.
                        unsafe { std::slice::from_raw_parts_mut(o.at(at(i)), hd) }
                            .copy_from_slice(x);
                    }
                });
            }
            let o = self.linear(&format!("l{l}.o_proj"), &att, n);
            for i in 0..n * hdim {
                hs[i] += o[i];
            }
            let mut x = hs.clone();
            let fnorm = self.vecf(&format!("l{l}.ffn_norm"));
            norm_rows(&mut x, hdim, fnorm, cfg.rms_eps);
            let y = self.moe(l, &x, n, decode, opts, &mut pc);
            for i in 0..n * hdim {
                hs[i] += y[i];
            }
        }
        self.store.tick(n);
        // fold this pass into each session's working set; after a prefill, forecast its decode
        let decay = |c: usize| (-(c as f32) * std::f32::consts::LN_2 / WS_HALF_LIFE).exp();
        for (s, sess) in sessions.iter_mut().enumerate() {
            let (cu, cr) = pc.cand[s];
            sess.cand_uses += cu;
            sess.cand_refined += cr;
            if count[s] == 0 {
                continue;
            }
            let f = decay(count[s]);
            sess.mass.retain(|_, m| {
                *m *= f;
                *m > 1e-3
            });
            for (&k, &w) in &pc.usage[s] {
                *sess.mass.entry(k).or_insert(0.0) += w;
            }
            if !decode && opts.forecast_slots > 0 && opts.decode == Precision::Tidal {
                // technique 5: this prefill's heaviest experts are the forecast of the session's
                // next decode; keep their refinements resident and fetch the evicted ones now
                let mut v: Vec<(f32, u32)> = pc.usage[s].iter().map(|(&k, &m)| (m, k)).collect();
                v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let keys: Vec<u32> = v
                    .into_iter()
                    .take(opts.forecast_slots)
                    .map(|(_, k)| k)
                    .collect();
                self.store.protect(&keys, opts.forecast_tokens as u64);
                for &k in &keys {
                    let (l, e) = (k as usize / cfg.experts, k as usize % cfg.experts);
                    if self.store.request(l, e) {
                        self.stats.issued.fetch_add(1, Relaxed);
                        self.stats.forecast_issued.fetch_add(1, Relaxed);
                    }
                }
            }
        }
        let mut left: usize = pc.budget.iter().sum();
        if rate_on {
            let mean = (pc.vcnt > 0).then(|| pc.vsum / pc.vcnt as f64);
            self.rate.lock().update(
                opts.budget_bytes * n,
                total,
                left,
                mean,
                opts.rate_eta as f64,
                opts.rate_reservoir as f64,
            );
            // the leftover is carried in the reservoir, so it is not spent on hot experts too
            left = 0;
        }
        if opts.decode == Precision::Tidal && opts.prefetch_hot {
            for (l, e) in self.store.hot_missing(left / self.store.low_rec.max(1)) {
                if self.store.request_if_heavier(l, e) {
                    self.stats.issued.fetch_add(1, Relaxed);
                    self.stats.hot_issued.fetch_add(1, Relaxed);
                }
            }
        }
        for (s, c) in count.iter().enumerate() {
            sessions[s].kv.len += c;
        }
        for &(s, t) in toks {
            sessions[s].tokens.push(t);
        }
        if let (Some(p), None) = (&self.prefix, &gpu_logits) {
            let mut p = p.lock();
            for s in sessions.iter_mut() {
                let Session { kv, tokens, .. } = &mut **s;
                p.publish(kv, tokens);
            }
        }
        if let Some(o) = gpu_logits {
            return StageOut::Logits(o);
        }
        if self.layers.end < cfg.layers {
            return StageOut::Hidden(hs);
        }
        let fin = self.vecf("norm");
        // rows to produce logits for, grouped by session
        let mut rows: Vec<(usize, usize)> = Vec::new();
        for s in 0..ns {
            let idx: Vec<usize> = (0..n).filter(|&i| toks[i].0 == s).collect();
            if idx.is_empty() {
                continue;
            }
            if all_logits {
                rows.extend(idx.iter().map(|&i| (s, i)));
            } else {
                rows.push((s, *idx.last().unwrap()));
            }
        }
        let mut xs = Vec::with_capacity(rows.len() * hdim);
        for &(_, r) in &rows {
            let mut v = hs[r * hdim..(r + 1) * hdim].to_vec();
            rmsnorm(&mut v, fin, cfg.rms_eps);
            xs.extend_from_slice(&v);
        }
        let head = if self.names.contains_key("lm_head") {
            "lm_head"
        } else {
            "embed"
        };
        let lg = self.linear(head, &xs, rows.len());
        let vsz = cfg.vocab;
        let mut out = vec![Vec::new(); ns];
        for (k, &(s, _)) in rows.iter().enumerate() {
            out[s].extend_from_slice(&lg[k * vsz..(k + 1) * vsz]);
        }
        StageOut::Logits(out)
    }
}

/// Budget shares for agent priority: each active entry gets `w / sum(w)`, raised to at least
/// `floor` times an equal share (a starvation cap), with the rest of the budget split among the
/// others by weight. Inactive entries get 0. Shares of active entries sum to 1.
///
/// ```
/// use tidal_core::model::split_shares;
/// let s = split_shares(&[3.0, 1.0, 0.0], &[true, true, true], 0.5);
/// assert!((s[2] - 1.0 / 6.0).abs() < 1e-9); // half of an equal third
/// assert!((s.iter().sum::<f64>() - 1.0).abs() < 1e-9);
/// ```
pub fn split_shares(w: &[f64], active: &[bool], floor: f64) -> Vec<f64> {
    let n = active.iter().filter(|&&a| a).count();
    let mut out = vec![0.0; w.len()];
    if n == 0 {
        return out;
    }
    let min = floor.clamp(0.0, 1.0) / n as f64;
    // entries pinned at the floor; the rest share what is left by weight
    let mut pinned = vec![false; w.len()];
    loop {
        let free: f64 = 1.0 - min * pinned.iter().filter(|&&p| p).count() as f64;
        let sum: f64 = (0..w.len())
            .filter(|&i| active[i] && !pinned[i])
            .map(|i| w[i].max(0.0))
            .sum();
        let k = (0..w.len()).filter(|&i| active[i] && !pinned[i]).count() as f64;
        let mut changed = false;
        for i in 0..w.len() {
            if !active[i] {
                continue;
            }
            out[i] = if pinned[i] {
                min
            } else if sum > 0.0 {
                free * w[i].max(0.0) / sum
            } else {
                free / k.max(1.0)
            };
            if !pinned[i] && out[i] < min {
                pinned[i] = true;
                changed = true;
            }
        }
        if !changed {
            return out;
        }
    }
}

/// What [`Model::forward_stage`] returns.
pub enum StageOut {
    /// The hidden state leaving a stage that is not the last, `[tokens, hidden]`.
    Hidden(Vec<f32>),
    /// The last stage's logits, per session, as [`Model::forward_batch`] returns them.
    Logits(Vec<Vec<f32>>),
}

/// Index of the largest value (the first one on ties).
/// TIDAL_GPU_PROF=1: print each GPU pass's timings and each forward step's total.
fn gpu_prof() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TIDAL_GPU_PROF").is_some())
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut b = 0;
    for i in 1..v.len() {
        if v[i] > v[b] {
            b = i;
        }
    }
    b as u32
}

/// log-softmax probability of `target`
pub fn logprob(logits: &[f32], target: u32) -> f64 {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z: f64 = logits.iter().map(|&v| ((v as f64) - mx).exp()).sum();
    logits[target as usize] as f64 - mx - z.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precision_names() {
        assert_eq!(Precision::parse("base"), Some(Precision::Base));
        assert_eq!(Precision::parse("full"), Some(Precision::Full));
        assert_eq!(Precision::parse("q4"), Some(Precision::Full));
        assert_eq!(Precision::parse("tidal"), Some(Precision::Tidal));
        assert_eq!(Precision::parse("Tidal"), None);
    }

    #[test]
    fn argmax_takes_the_first_maximum() {
        assert_eq!(argmax(&[0.0, 3.0, -1.0, 3.0]), 1);
        assert_eq!(argmax(&[5.0]), 0);
        assert_eq!(argmax(&[-2.0, -1.0]), 1);
    }

    #[test]
    fn logprob_is_a_log_softmax() {
        let l = [1.0f32, 2.0, 3.0, 1000.0];
        // stable with large logits and the probabilities sum to one
        let total: f64 = (0..4).map(|t| logprob(&l, t).exp()).sum();
        assert!((total - 1.0).abs() < 1e-9);
        assert!(logprob(&l, 3).abs() < 1e-9);
        let u = [0.5f32; 8];
        assert!((logprob(&u, 2) + (8f64).ln()).abs() < 1e-12);
    }

    #[test]
    fn rate_state_tracks_the_budget() {
        let mut r = RateState::default();
        assert_eq!(r.allowance(100), 100);
        // a pass that left 40 of 100: price stays at 0, 40 carried
        r.update(100, 100, 40, Some(2.0), 0.5, 3.0);
        assert_eq!((r.lambda, r.reservoir, r.vscale), (0.0, 40, 2.0));
        assert_eq!(r.allowance(100), 140);
        // spending 140 of a 100 budget raises the price by eta * vscale * 0.4
        r.update(100, 140, 0, Some(2.0), 0.5, 3.0);
        assert!((r.lambda - 0.4).abs() < 1e-9, "{}", r.lambda);
        assert_eq!(r.reservoir, 0);
        // the reservoir is capped at reservoir_tokens budgets
        r.update(100, 100, 100, None, 0.5, 0.5);
        assert_eq!(r.reservoir, 50);
        // underspending lowers the price, never below 0
        for _ in 0..10 {
            r.update(100, 100, 100, None, 0.5, 0.5);
        }
        assert_eq!(r.lambda, 0.0);
    }

    #[test]
    fn stats_reset_zeroes_every_counter() {
        let s = ModelStats::default();
        s.decode_tokens.store(3, Relaxed);
        s.lookahead_issued.store(5, Relaxed);
        s.reset();
        assert_eq!(s.decode_tokens.load(Relaxed), 0);
        assert_eq!(s.lookahead_issued.load(Relaxed), 0);
    }
}
