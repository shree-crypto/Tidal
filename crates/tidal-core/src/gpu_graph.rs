// SPDX-License-Identifier: AGPL-3.0-only
//! The whole forward pass on the GPU through llama.cpp's ggml (`csrc/ggml_graph.c`): attention,
//! router and experts of every layer run as one graph per batch of tokens, with one wait, the way
//! llama.cpp runs a model. Every expert lives in a GPU bank at 4 bits (Q4_1): it starts from its
//! 2-bit base plane and is replaced in place by its refined version once Tidal has read the
//! refinement plane from the SSD, so a token never waits for a read. The CPU embeds tokens,
//! decides and reads refinements, and queues their upload.

use crate::config::{QkNorm, Routing};
use crate::ggml_gpu::{base_to_q2_k, nested_to_q4_1, Q2_K_BLOCK, Q4_1_BLOCK};
use crate::quant::G;
use anyhow::{bail, ensure, Result};
use parking_lot::Mutex;
use std::ffi::{c_char, c_void, CStr};

#[repr(C)]
struct TtCfg {
    vocab: i64,
    hidden: i64,
    layers: i64,
    heads: i64,
    kv_heads: i64,
    head_dim: i64,
    experts: i64,
    top_k: i64,
    inter: i64,
    ctx: i64,
    sessions: i64,
    rope_theta: f32,
    eps: f32,
    qk_norm: i32,
    routing: i32,
    renorm: i32,
    flash_attn: i32,
    slots: i64,
    full_every: i64,
    rot_dim: i64,
    attn_gate: i32,
    shared_inter: i64,
    lin_kh: i64,
    lin_vh: i64,
    lin_hd: i64,
    lin_conv: i64,
}

extern "C" {
    fn tt_open(cfg: *const TtCfg, err: *mut c_char, n: usize) -> *mut c_void;
    fn tt_name(c: *const c_void) -> *const c_char;
    fn tt_free_mem(c: *const c_void) -> usize;
    fn tt_shared_mem(c: *const c_void) -> i32;
    fn tt_def(c: *mut c_void, layer: i32, kind: i32, ty: i32, ne0: i64, ne1: i64, ne2: i64) -> i32;
    fn tt_alloc(c: *mut c_void, err: *mut c_char, n: usize) -> i32;
    fn tt_bytes(c: *const c_void) -> usize;
    fn tt_set(c: *mut c_void, layer: i32, kind: i32, d: *const u8, off: usize, n: usize) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn tt_eval(
        c: *mut c_void,
        n: i32,
        x: *const f32,
        rows: *const i32,
        mask: *const u16,
        n_kv: i32,
        kv_off: i64,
        logits_rows: i32,
        logits: *mut f32,
        sel: *mut i32,
        wts: *mut f32,
        l0: i32,
        hs_out: *mut f32,
        stop: i32,
        emask: *const f32,
        stop_out: *mut f32,
        err: *mut c_char,
        n: usize,
    ) -> i32;
    fn tt_set_map(c: *mut c_void, layer: i32, map: *const i32) -> i32;
    fn tt_experts(
        c: *mut c_void,
        l: i32,
        n: i32,
        x: *const f32,
        sel: *const i32,
        wts: *const f32,
        y: *mut f32,
        err: *mut c_char,
        n_err: usize,
    ) -> i32;
    fn tt_close(c: *mut c_void);
}

/// ggml type ids (ggml.h `enum ggml_type`)
/// KV positions are attended in multiples of this (llama.cpp's flash-attention padding)
pub const KV_PAD: usize = 256;

/// Tokens per GPU pass when reading a prompt: llama.cpp's default batch, 512 (more tokens per
/// pass share each expert's weights; 256 read prompts slower on an L4). TIDAL_GPU_CHUNK sets it.
pub fn prompt_chunk() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("TIDAL_GPU_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| n > 0)
            .unwrap_or(512)
    })
}

pub mod ty {
    pub const F32: i32 = 0;
    pub const F16: i32 = 1;
    pub const Q2_K: i32 = 10;
    pub const Q4_1: i32 = 3;
    pub const Q8_0: i32 = 8;
    pub const Q4_K: i32 = 12;
    pub const Q6_K: i32 = 14;
}

/// weight kinds, as in `ggml_graph.c`
pub mod kind {
    pub const ATTN_NORM: i32 = 0;
    pub const WQ: i32 = 1;
    pub const WK: i32 = 2;
    pub const WV: i32 = 3;
    pub const WO: i32 = 4;
    pub const QNORM: i32 = 5;
    pub const KNORM: i32 = 6;
    pub const FFN_NORM: i32 = 7;
    pub const ROUTER: i32 = 8;
    pub const GATE: i32 = 9;
    pub const UP: i32 = 10;
    pub const DOWN: i32 = 11;
    pub const LIN_QKV: i32 = 12;
    pub const LIN_Z: i32 = 13;
    pub const LIN_B: i32 = 14;
    pub const LIN_A: i32 = 15;
    pub const LIN_CONV: i32 = 16;
    pub const LIN_DT: i32 = 17;
    pub const LIN_SSMA: i32 = 18;
    pub const LIN_NORM: i32 = 19;
    pub const LIN_OUT: i32 = 20;
    pub const SH_GATE: i32 = 21;
    pub const SH_UP: i32 = 22;
    pub const SH_DOWN: i32 = 23;
    pub const SH_W: i32 = 24;
    /// globals, at layer index `layers`
    pub const OUT_NORM: i32 = 0;
    pub const LM_HEAD: i32 = 1;
}

/// A weight for the GPU: ggml type, row length, rows, bytes.
pub struct GpuWeight<'a> {
    pub ty: i32,
    pub cols: usize,
    pub rows: usize,
    pub data: std::borrow::Cow<'a, [u8]>,
}

/// Model shape, as the graph needs it.
pub struct GraphShape {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub rope_theta: f32,
    pub eps: f32,
    pub qk_norm: QkNorm,
    pub routing: Routing,
    /// see [`crate::config::ModelConfig`]: attention every `full_every`-th layer, linear
    /// attention in the others (0: attention everywhere)
    pub full_every: usize,
    pub linear: Option<crate::config::LinearAttn>,
    pub rot_dim: usize,
    pub attn_gate: bool,
    pub shared_inter: usize,
}

impl GraphShape {
    /// Whether layer `l` has linear attention.
    pub fn is_linear(&self, l: usize) -> bool {
        self.linear.is_some() && self.full_every > 0 && !(l + 1).is_multiple_of(self.full_every)
    }
}

struct Slot {
    id: u64,
    len: usize,
    used: u64,
}

/// Expert cache: each layer's bank holds `slots` experts, not all of them.
struct Cache {
    slots: usize,
    /// `[layers * experts]`: the bank slot holding the expert, or -1
    slot_of: Vec<i32>,
    /// `[layers * slots]`: the expert in each slot, and when a pass last used it
    held: Vec<usize>,
    used: Vec<u64>,
    clock: u64,
    /// batches run, graph passes run for them, experts loaded into slots
    evals: u64,
    passes: u64,
    loads: u64,
    /// `[layers * experts]`: uses, halving every `FREQ_HALF_LIFE` tokens (split mode admits by it)
    freq: Vec<f32>,
    /// split mode: expert uses run on the GPU and handed to the CPU
    on_gpu: u64,
    on_cpu: u64,
    /// of `on_gpu`, uses the GPU ran after loading the expert for a prompt
    prompt_uses: u64,
}

/// Tokens over which an expert's use count halves, for admission in split mode.
const FREQ_HALF_LIFE: f32 = 64.0;

/// Add a batch's expert choices (`sel`, `k` a row, rows in order) to one layer's decaying use
/// counts. Uses decay row by row, inside a batch too, so a long prompt counts like its last
/// hundred or so rows, as that many written tokens would, and not like all of them at once: the
/// experts it read early do not hold the GPU long after it (`TIDAL_GPU_PROMPT_FREQ=flat`: every
/// row of a batch counts in full, as before).
fn add_uses(freq: &mut [f32], sel: &[i32], k: usize) {
    let n = sel.len() / k.max(1);
    freq.iter_mut()
        .for_each(|f| *f *= 0.5f32.powf(n as f32 / FREQ_HALF_LIFE));
    static FLAT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let flat =
        *FLAT.get_or_init(|| std::env::var("TIDAL_GPU_PROMPT_FREQ").as_deref() == Ok("flat"));
    for (i, row) in sel.chunks(k.max(1)).enumerate() {
        let w = if flat {
            1.0
        } else {
            0.5f32.powf((n - 1 - i) as f32 / FREQ_HALF_LIFE)
        };
        row.iter().for_each(|&e| freq[e as usize] += w);
    }
}

/// What the CPU adds for the experts the GPU lacks in one layer of a split pass:
/// `(layer, mid, sel, wts, held)` with `mid` the rows' hidden state after attention
/// (`[n, hidden]`), `sel`/`wts` the rows' routing (`[n, top_k]`) and `held[e]` whether the GPU
/// ran expert `e` (then `held[experts + e]` whether it holds the next layer's); returns `[n, hidden]`, the weighted output of the other selected experts.
pub type CpuExperts<'a> = dyn FnMut(usize, &[f32], &[i32], &[f32], &[bool]) -> Vec<f32> + 'a;

struct Inner {
    /// per expert record (layer * experts + expert): the bank holds its refined version
    refined: Vec<bool>,
    cache: Option<Cache>,
    slots: Vec<Option<Slot>>,
    clock: u64,
    uploads: u64,
}

/// What one batch of a session gave back.
pub struct EvalOut {
    /// `[rows, vocab]`
    pub logits: Vec<f32>,
    /// `[layers, n, top_k]` chosen experts, by weight descending
    pub sel: Vec<i32>,
    /// `[layers, n, top_k]` their weights
    pub wts: Vec<f32>,
}

/// One expert for [`GraphGpu::refine_layer`]: its index, base planes and refinement planes,
/// each for gate, up and down.
/// Writes expert `(l, e)`'s gate, up and down as Q4_1 into the three buffers and says whether
/// that is its refined version (see [`GraphGpu::eval_cached`]).
pub type LoadExpert<'a> = dyn Fn(usize, usize, &mut [Vec<u8>; 3]) -> bool + Sync + 'a;

pub type ExpertPlanes<'a> = (usize, [&'a [u8]; 3], [&'a [u8]; 3]);

pub struct GraphGpu {
    ctx: *mut c_void,
    inner: Mutex<Inner>,
    pub info: String,
    pub shape: GraphShape,
    pub ctx_len: usize,
    expert_bytes: [usize; 3],
    /// experts are held as Q2_K from their base planes alone (base-only runs), not Q4_1
    two_bit: bool,
    /// split mode: batches of at least this many rows run the busiest experts the GPU lacks on
    /// the GPU, loading them in rounds, not on the CPU (`TIDAL_GPU_PROMPT_ROWS`; off by default:
    /// on an L4, Qwen3.6, moving every such expert read the longest prompt at 10 tok/s against
    /// 22 without, and moving only the busiest at 37 against 53, Dec 25)
    pub prompt_rows: std::sync::atomic::AtomicUsize,
    /// and of those experts only the ones that many of the batch's rows chose move to the GPU;
    /// the CPU runs the rest (`TIDAL_GPU_PROMPT_MIN_USES`, default 32)
    pub prompt_min_uses: std::sync::atomic::AtomicUsize,
    /// split mode: experts [`GraphGpu::refill`] reads and converts at once, in parallel
    /// (`TIDAL_REFILL_BATCH`, default 1: one at a time keeps the SSD at a queue depth of 1, and
    /// on an L4 a start with no counts read 44 GB at 1.4 GB/s where llama.cpp and Magnitude
    /// read at 2.1, Dec 25; on a 4-core VM with the pack in its cache, 16 at a time took 4.3 s
    /// against 3.5, so it waits for a real card's numbers)
    pub refill_batch: std::sync::atomic::AtomicUsize,
    /// split mode, writing: the sure swap rule (`TIDAL_GPU_SWAP=sure`): see [`GraphGpu::promote`]
    pub swap_sure: std::sync::atomic::AtomicBool,
    /// written tokens since the sure rule last allowed a swap
    swap_wait: std::sync::atomic::AtomicUsize,
}

/// Under the sure rule an expert RAM lacks moves to the GPU only when it is used this many times
/// more (decayed uses) than the GPU's least used one: the fill or the start was plainly wrong.
const SURE_LEAD: f32 = 8.0;
/// and at most one swap in this many written tokens, so whole-expert reads stay rare.
const SURE_EVERY: usize = 4;

unsafe impl Send for GraphGpu {}
unsafe impl Sync for GraphGpu {}

/// A layer's expert-to-slot map as the GPU gets it: an expert the bank lacks points at slot 0
/// (its weight is 0 or the pass is redone), never at -1, which ggml would read out of bounds.
fn gpu_map(slot_of: &[i32]) -> Vec<i32> {
    slot_of.iter().map(|&b| b.max(0)).collect()
}

fn cstr(b: &[u8]) -> String {
    CStr::from_bytes_until_nul(b)
        .map(|c| c.to_string_lossy().into_owned())
        .unwrap_or_default()
}

impl GraphGpu {
    /// Open the GPU and declare the model: `dense(name)` gives each named dense weight; every
    /// bank is filled from the base planes by `base(l, e, k)` (k: 0 gate, 1 up, 2 down; nested
    /// 4-bit base bytes of that matrix). `ctx_len`: KV positions per session; `sessions`: KV
    /// caches held on the GPU at once (a session whose cache was given away is replayed).
    /// `slots`: experts each layer's bank holds (0, or at least the expert count: all of them);
    /// fewer than all makes the banks an expert cache, filled through [`GraphGpu::eval_cached`].
    /// `two_bit`: hold experts as Q2_K from their base planes (for base-only runs; needs
    /// `hidden` and `inter` multiples of 256, else Q4_1), never refined.
    #[allow(clippy::too_many_arguments)]
    pub fn new<'a>(
        s: GraphShape,
        ctx_len: usize,
        sessions: usize,
        slots: usize,
        two_bit: bool,
        mut dense: impl FnMut(&str) -> Option<GpuWeight<'a>>,
        base: impl Fn(usize, usize, usize) -> &'a [u8],
    ) -> Result<Self> {
        ensure!(
            s.hidden.is_multiple_of(32) && s.inter.is_multiple_of(32),
            "hidden and inter must be multiples of 32"
        );
        let ctx_len = ctx_len.max(1).next_multiple_of(KV_PAD);
        let slots = if slots == 0 || slots >= s.experts {
            s.experts
        } else {
            slots
        };
        ensure!(
            slots >= s.top_k,
            "the GPU expert cache needs at least top-k ({}) slots per layer",
            s.top_k
        );
        let cfg = TtCfg {
            vocab: s.vocab as i64,
            hidden: s.hidden as i64,
            layers: s.layers as i64,
            heads: s.heads as i64,
            kv_heads: s.kv_heads as i64,
            head_dim: s.head_dim as i64,
            experts: s.experts as i64,
            top_k: s.top_k as i64,
            inter: s.inter as i64,
            ctx: ctx_len as i64,
            sessions: sessions.max(1) as i64,
            rope_theta: s.rope_theta,
            eps: s.eps,
            qk_norm: match s.qk_norm {
                QkNorm::None => 0,
                QkNorm::Full => 1,
                QkNorm::PerHead => 2,
            },
            routing: match s.routing {
                Routing::SoftmaxTopK { .. } => 0,
                Routing::TopKSoftmax => 1,
            },
            renorm: matches!(s.routing, Routing::SoftmaxTopK { renorm: true }) as i32,
            // TIDAL_GPU_FLASH_ATTN=0 runs attention as separate ops, as llama.cpp does without -fa
            flash_attn: (std::env::var("TIDAL_GPU_FLASH_ATTN").as_deref() != Ok("0")) as i32,
            slots: slots as i64,
            full_every: if s.linear.is_some() {
                s.full_every as i64
            } else {
                0
            },
            rot_dim: s.rot_dim as i64,
            attn_gate: s.attn_gate as i32,
            shared_inter: s.shared_inter as i64,
            lin_kh: s.linear.map_or(0, |x| x.k_heads as i64),
            lin_vh: s.linear.map_or(0, |x| x.v_heads as i64),
            lin_hd: s.linear.map_or(0, |x| x.head_dim as i64),
            lin_conv: s.linear.map_or(0, |x| x.conv as i64),
        };
        let mut err = vec![0u8; 512];
        let ctx = unsafe { tt_open(&cfg, err.as_mut_ptr() as *mut c_char, err.len()) };
        if ctx.is_null() {
            bail!("{}", cstr(&err));
        }
        let mut g = Self {
            ctx,
            inner: Mutex::new(Inner {
                refined: vec![false; s.layers * s.experts],
                cache: (slots < s.experts).then(|| Cache {
                    slots,
                    // slot j starts out holding expert j
                    slot_of: (0..s.layers * s.experts)
                        .map(|i| {
                            let e = i % s.experts;
                            if e < slots {
                                e as i32
                            } else {
                                -1
                            }
                        })
                        .collect(),
                    held: (0..s.layers * slots).map(|i| i % slots).collect(),
                    used: vec![0; s.layers * slots],
                    clock: 0,
                    evals: 0,
                    passes: 0,
                    loads: 0,
                    freq: vec![0.0; s.layers * s.experts],
                    on_gpu: 0,
                    on_cpu: 0,
                    prompt_uses: 0,
                }),
                slots: (0..sessions.max(1)).map(|_| None).collect(),
                clock: 0,
                uploads: 0,
            }),
            info: String::new(),
            ctx_len,
            expert_bytes: [s.inter * s.hidden / 32 * Q4_1_BLOCK; 3],
            two_bit: two_bit && s.hidden.is_multiple_of(256) && s.inter.is_multiple_of(256),
            prompt_rows: std::env::var("TIDAL_GPU_PROMPT_ROWS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX)
                .into(),
            prompt_min_uses: std::env::var("TIDAL_GPU_PROMPT_MIN_USES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(32)
                .into(),
            refill_batch: std::env::var("TIDAL_REFILL_BATCH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1)
                .into(),
            swap_sure: (std::env::var("TIDAL_GPU_SWAP").as_deref() == Ok("sure")).into(),
            swap_wait: 0.into(),
            shape: s,
        };
        if g.two_bit {
            g.expert_bytes = [g.shape.inter * g.shape.hidden / 256 * Q2_K_BLOCK; 3];
        }
        g.load(&mut dense, &base)?;
        Ok(g)
    }

    fn load<'a>(
        &mut self,
        dense: &mut impl FnMut(&str) -> Option<GpuWeight<'a>>,
        base: &impl Fn(usize, usize, usize) -> &'a [u8],
    ) -> Result<()> {
        let s = &self.shape;
        let nslots = self
            .inner
            .lock()
            .cache
            .as_ref()
            .map_or(s.experts, |c| c.slots);
        let (h, inter, ne) = (s.hidden as i64, s.inter as i64, nslots as i64);
        let mut ws: Vec<(i32, i32, GpuWeight)> = Vec::new();
        let mut need = |name: String, l: usize, k: i32, ws: &mut Vec<_>| -> Result<()> {
            match dense(&name) {
                Some(w) => {
                    ws.push((l as i32, k, w));
                    Ok(())
                }
                None => bail!("dense tensor {name} missing from pack"),
            }
        };
        for l in 0..s.layers {
            need(format!("l{l}.attn_norm"), l, kind::ATTN_NORM, &mut ws)?;
            if s.is_linear(l) {
                for (n, k) in [
                    ("lin_qkv", kind::LIN_QKV),
                    ("lin_z", kind::LIN_Z),
                    ("lin_b", kind::LIN_B),
                    ("lin_a", kind::LIN_A),
                    ("lin_conv", kind::LIN_CONV),
                    ("lin_dt", kind::LIN_DT),
                    ("lin_ssm_a", kind::LIN_SSMA),
                    ("lin_norm", kind::LIN_NORM),
                    ("lin_out", kind::LIN_OUT),
                ] {
                    need(format!("l{l}.{n}"), l, k, &mut ws)?;
                }
            } else {
                need(format!("l{l}.q_proj"), l, kind::WQ, &mut ws)?;
                need(format!("l{l}.k_proj"), l, kind::WK, &mut ws)?;
                need(format!("l{l}.v_proj"), l, kind::WV, &mut ws)?;
                need(format!("l{l}.o_proj"), l, kind::WO, &mut ws)?;
                if s.qk_norm != QkNorm::None {
                    need(format!("l{l}.q_norm"), l, kind::QNORM, &mut ws)?;
                    need(format!("l{l}.k_norm"), l, kind::KNORM, &mut ws)?;
                }
            }
            if s.shared_inter > 0 {
                need(format!("l{l}.sh_gate"), l, kind::SH_GATE, &mut ws)?;
                need(format!("l{l}.sh_up"), l, kind::SH_UP, &mut ws)?;
                need(format!("l{l}.sh_down"), l, kind::SH_DOWN, &mut ws)?;
                need(format!("l{l}.sh_weight"), l, kind::SH_W, &mut ws)?;
            }
            need(format!("l{l}.ffn_norm"), l, kind::FFN_NORM, &mut ws)?;
            need(format!("l{l}.router"), l, kind::ROUTER, &mut ws)?;
        }
        need("norm".into(), s.layers, kind::OUT_NORM, &mut ws)?;
        let head = dense("lm_head").or_else(|| dense("embed"));
        match head {
            Some(w) => ws.push((s.layers as i32, kind::LM_HEAD, w)),
            None => bail!("no lm_head or embed in pack"),
        }
        let c = self.ctx;
        for (l, k, w) in &ws {
            ensure!(
                unsafe { tt_def(c, *l, *k, w.ty, w.cols as i64, w.rows as i64, 1) } == 0,
                "could not declare weight"
            );
        }
        for l in 0..s.layers as i32 {
            unsafe {
                let t = if self.two_bit { ty::Q2_K } else { ty::Q4_1 };
                tt_def(c, l, kind::GATE, t, h, inter, ne);
                tt_def(c, l, kind::UP, t, h, inter, ne);
                tt_def(c, l, kind::DOWN, t, inter, h, ne);
            }
        }
        // say plainly, before allocating, when the GPU cannot hold this, and what would fit:
        // a card that runs out later fails in the middle of a run instead
        let mb = |b: usize| b >> 20;
        let dense_b: usize = ws.iter().map(|w| w.2.data.len()).sum();
        let expert_b: usize = self.expert_bytes.iter().sum();
        let banks_b = s.layers * nslots * expert_b;
        let sessions = self.inner.lock().slots.len();
        let attn_layers = (0..s.layers).filter(|&l| !s.is_linear(l)).count();
        let state_b = s.linear.map_or(0, |x| {
            (s.layers - attn_layers)
                * ((x.conv - 1) * x.conv_dim() + x.head_dim * x.v_dim())
                * 4
                * sessions
        });
        let kv_b =
            2 * attn_layers * s.kv_heads * s.head_dim * 2 * self.ctx_len * sessions + state_b;
        let free = unsafe { tt_free_mem(c) };
        // activations for a prompt pass, the backend's own buffers, and room to spare;
        // `TIDAL_GPU_ROOM_MB` sets it (a 512-row prompt pass over Qwen3.5-122B's layers took
        // 109 MB of activations in Vulkan, Dec 25, where free / 25 keeps 0.9 GB of an L4 back,
        // more than one step of 4 experts a layer)
        let room = std::env::var("TIDAL_GPU_ROOM_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or((512usize << 20).max(free / 25), |m| m << 20);
        let need = dense_b + banks_b + kv_b + room;
        // an integrated GPU's reported free memory is often only its small reserved part
        if free > 0 && need > free && unsafe { tt_shared_mem(c) } == 0 {
            let left = free.saturating_sub(dense_b + kv_b + room);
            let fits = left / (s.layers * expert_b);
            let hint = if fits >= s.top_k && fits < nslots {
                format!("--gpu-experts {fits} fits")
            } else if fits < s.top_k {
                "not even top-k experts per layer fit: use a smaller --gpu-ctx, or the CPU".into()
            } else {
                "use a smaller --gpu-ctx".into()
            };
            bail!(
                "the GPU has {} MB free but this needs about {} MB (dense {}, experts {} for {} \
                 per layer, KV {}, working room {}); {hint}",
                mb(free),
                mb(need),
                mb(dense_b),
                mb(banks_b),
                nslots,
                mb(kv_b),
                mb(room)
            );
        }
        let mut err = vec![0u8; 512];
        if unsafe { tt_alloc(c, err.as_mut_ptr() as *mut c_char, err.len()) } != 0 {
            bail!("{}", cstr(&err));
        }
        for (l, k, w) in &ws {
            let rc = unsafe { tt_set(c, *l, *k, w.data.as_ptr(), 0, w.data.len()) };
            ensure!(
                rc == 0,
                "weight upload failed (layer {l}, kind {k}: {} bytes)",
                w.data.len()
            );
        }
        drop(ws);
        let dims = [
            (s.inter, s.hidden),
            (s.inter, s.hidden),
            (s.hidden, s.inter),
        ];
        let mut q = Vec::new();
        for l in 0..s.layers {
            for e in 0..nslots {
                for (k, &(rows, cols)) in dims.iter().enumerate() {
                    q.resize(self.expert_bytes[k], 0);
                    self.to_bank(base(l, e, k), None, rows, cols, &mut q);
                    let off = e * self.expert_bytes[k];
                    let rc = unsafe {
                        tt_set(c, l as i32, kind::GATE + k as i32, q.as_ptr(), off, q.len())
                    };
                    ensure!(rc == 0, "expert upload failed");
                }
            }
            if let Some(cache) = self.inner.lock().cache.as_ref() {
                let m = gpu_map(&cache.slot_of[l * s.experts..(l + 1) * s.experts]);
                ensure!(
                    unsafe { tt_set_map(c, l as i32, m.as_ptr()) } == 0,
                    "expert map upload failed"
                );
            }
        }
        let name = unsafe { CStr::from_ptr(tt_name(c)) }
            .to_string_lossy()
            .into_owned();
        let free_mb = unsafe { tt_free_mem(c) } >> 20;
        self.info = format!(
            "{name} through llama.cpp's ggml, whole forward pass on the GPU ({} MB: dense, \
             {} at {}, KV for {} sessions x {} positions; {} MB free)",
            unsafe { tt_bytes(c) } >> 20,
            if nslots < s.experts {
                format!("a cache of {nslots} of {} experts per layer", s.experts)
            } else {
                "every expert".into()
            },
            if self.two_bit {
                "2 bits (base)"
            } else {
                "4 bits"
            },
            self.inner.lock().slots.len(),
            self.ctx_len,
            free_mb
        );
        Ok(())
    }

    /// Bytes the GPU holds for the model.
    pub fn bytes(&self) -> usize {
        unsafe { tt_bytes(self.ctx) }
    }

    /// Experts whose refined version was copied to the GPU since start.
    pub fn uploads(&self) -> u64 {
        self.inner.lock().uploads
    }

    pub fn is_refined(&self, l: usize, e: usize) -> bool {
        self.inner.lock().refined[l * self.shape.experts + e]
    }

    /// The bank slot of expert `(l, e)`: `e` itself without a cache, else its cache slot.
    fn bank_slot(inn: &Inner, experts: usize, l: usize, e: usize) -> Option<usize> {
        match &inn.cache {
            None => Some(e),
            Some(c) => usize::try_from(c.slot_of[l * experts + e]).ok(),
        }
    }

    /// Snapshot of which experts the GPU holds (all of them without an expert cache).
    pub fn held(&self) -> Vec<bool> {
        let inn = self.inner.lock();
        match &inn.cache {
            None => vec![true; inn.refined.len()],
            Some(c) => c.slot_of.iter().map(|&b| b >= 0).collect(),
        }
    }

    /// Expert cache counters: batches run, graph passes they took, experts loaded into slots.
    pub fn cache_stats(&self) -> Option<(u64, u64, u64)> {
        self.inner
            .lock()
            .cache
            .as_ref()
            .map(|c| (c.evals, c.passes, c.loads))
    }

    /// Whether the banks hold experts as Q2_K from their base planes (never refined).
    pub fn two_bit(&self) -> bool {
        self.two_bit
    }

    /// One matrix of an expert in the banks' format: Q2_K from `base` when the banks are 2-bit
    /// (`low` unused), else Q4_1, refined with `low`. Returns whether it is refined.
    pub fn to_bank(
        &self,
        base: &[u8],
        low: Option<&[u8]>,
        rows: usize,
        cols: usize,
        out: &mut [u8],
    ) -> bool {
        if self.two_bit {
            base_to_q2_k(base, rows, cols, out);
            false
        } else {
            nested_to_q4_1(base, low, rows, cols, out);
            low.is_some()
        }
    }

    /// Snapshot of which experts run refined.
    pub fn refined(&self) -> Vec<bool> {
        self.inner.lock().refined.clone()
    }

    /// Copy the refined version of expert `(l, e)` into its bank (its gate, up and down base and
    /// low planes). It is used from the next batch on.
    pub fn refine(&self, l: usize, e: usize, base: [&[u8]; 3], low: [&[u8]; 3]) -> Result<()> {
        if self.two_bit {
            return Ok(()); // 2-bit banks hold base planes only
        }
        let s = &self.shape;
        let dims = [
            (s.inter, s.hidden),
            (s.inter, s.hidden),
            (s.hidden, s.inter),
        ];
        let mut inn = self.inner.lock();
        let Some(slot) = Self::bank_slot(&inn, s.experts, l, e) else {
            return Ok(()); // not in the GPU's expert cache
        };
        for (k, &(rows, cols)) in dims.iter().enumerate() {
            debug_assert_eq!(low[k].len(), rows * cols / G * crate::quant::LOW_GROUP);
            let mut q = vec![0u8; self.expert_bytes[k]];
            nested_to_q4_1(base[k], Some(low[k]), rows, cols, &mut q);
            let off = slot * self.expert_bytes[k];
            // a plain copy: ggml's Vulkan backend waits on copies from ordinary memory anyway
            let rc = unsafe {
                tt_set(
                    self.ctx,
                    l as i32,
                    kind::GATE + k as i32,
                    q.as_ptr(),
                    off,
                    q.len(),
                )
            };
            ensure!(rc == 0, "expert upload failed");
        }
        inn.refined[l * s.experts + e] = true;
        inn.uploads += 1;
        Ok(())
    }

    /// Refine several experts of layer `l` at once: `items` holds each expert's index, base
    /// planes and refinement planes. Converts on all cores and uploads each run of consecutive
    /// experts with one copy per matrix, rather than three copies per expert.
    pub fn refine_layer(&self, l: usize, items: &[ExpertPlanes<'_>]) -> Result<()> {
        if self.two_bit {
            return Ok(()); // 2-bit banks hold base planes only
        }
        use rayon::prelude::*;
        let s = &self.shape;
        let dims = [
            (s.inter, s.hidden),
            (s.inter, s.hidden),
            (s.hidden, s.inter),
        ];
        let mut inn = self.inner.lock();
        // (bank slot, item); experts the GPU's cache lacks are skipped
        let mut items: Vec<(usize, &ExpertPlanes<'_>)> = items
            .iter()
            .filter_map(|it| Self::bank_slot(&inn, s.experts, l, it.0).map(|b| (b, it)))
            .collect();
        items.sort_by_key(|it| it.0);
        // runs of consecutive slots, each uploaded as one block of the bank
        let mut runs: Vec<&[(usize, &ExpertPlanes<'_>)]> = Vec::new();
        let mut start = 0;
        for i in 1..=items.len() {
            if i == items.len() || items[i].0 != items[i - 1].0 + 1 {
                runs.push(&items[start..i]);
                start = i;
            }
        }
        for run in runs.into_iter().filter(|r| !r.is_empty()) {
            for (k, &(rows, cols)) in dims.iter().enumerate() {
                let eb = self.expert_bytes[k];
                let mut q = vec![0u8; run.len() * eb];
                q.par_chunks_mut(eb)
                    .zip(run.par_iter())
                    .for_each(|(out, (_, it))| {
                        nested_to_q4_1(it.1[k], Some(it.2[k]), rows, cols, out)
                    });
                let rc = unsafe {
                    tt_set(
                        self.ctx,
                        l as i32,
                        kind::GATE + k as i32,
                        q.as_ptr(),
                        run[0].0 * eb,
                        q.len(),
                    )
                };
                ensure!(rc == 0, "expert upload failed");
            }
            for (_, it) in run {
                inn.refined[l * s.experts + it.0] = true;
            }
            inn.uploads += run.len() as u64;
        }
        Ok(())
    }

    /// The KV slot of session `id` and how many of its positions the GPU holds (a new or
    /// reassigned slot holds none).
    pub fn slot(&self, id: u64) -> (usize, usize) {
        let mut inn = self.inner.lock();
        inn.clock += 1;
        let now = inn.clock;
        if let Some(i) = inn
            .slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|s| s.id == id))
        {
            let s = inn.slots[i].as_mut().unwrap();
            s.used = now;
            return (i, s.len);
        }
        let i = (0..inn.slots.len())
            .min_by_key(|&i| inn.slots[i].as_ref().map_or(0, |s| s.used))
            .unwrap();
        inn.slots[i] = Some(Slot {
            id,
            len: 0,
            used: now,
        });
        (i, 0)
    }

    fn set_len(&self, slot: usize, len: usize) {
        if let Some(s) = self.inner.lock().slots[slot].as_mut() {
            s.len = len;
        }
    }

    /// Run `n` tokens (`x`: `[n, hidden]` embeddings) of the session in `slot`, at positions
    /// `start..start + n`. `logits_rows`: 0, 1 (last token) or `n`. With `route` false the
    /// chosen experts and weights are not read back and `EvalOut::sel`/`wts` are empty. With an
    /// expert cache use [`GraphGpu::eval_cached`]: this runs whatever the banks hold.
    pub fn eval(
        &self,
        slot: usize,
        start: usize,
        x: &[f32],
        logits_rows: usize,
        route: bool,
    ) -> Result<EvalOut> {
        let s = &self.shape;
        let n = x.len() / s.hidden;
        let mut out = EvalOut {
            logits: vec![0f32; logits_rows * s.vocab],
            sel: vec![0i32; if route { s.layers * n * s.top_k } else { 0 }],
            wts: vec![0f32; if route { s.layers * n * s.top_k } else { 0 }],
        };
        self.raw_eval(slot, start, x, 0, logits_rows, route, None, None, &mut out)?;
        Ok(out)
    }

    /// One graph pass from layer `l0` (`x`: embeddings when 0, else the hidden state entering
    /// `l0`; `l0 == layers` runs the output head only); fills the rows of `out` for layers
    /// `l0..` and, with `hs`, `[layers, n, hidden]` the hidden state entering each layer after
    /// `l0`. With `stop = (layer, mask, out)` it runs up to that layer only, its experts
    /// weighted by `mask` (`[experts]`), and `out` gets `[2, n, hidden]`: the hidden state after
    /// that layer's attention, and after its masked experts.
    #[allow(clippy::too_many_arguments)]
    fn raw_eval(
        &self,
        slot: usize,
        start: usize,
        x: &[f32],
        l0: usize,
        logits_rows: usize,
        route: bool,
        hs: Option<&mut [f32]>,
        stop: Option<(usize, &[f32], &mut [f32])>,
        out: &mut EvalOut,
    ) -> Result<()> {
        let s = &self.shape;
        let n = x.len() / s.hidden;
        ensure!(n > 0 && x.len() == n * s.hidden, "bad input rows");
        ensure!(
            start + n <= self.ctx_len,
            "context of {} tokens is longer than the GPU's KV cache ({}; set --gpu-ctx)",
            start + n,
            self.ctx_len
        );
        let kv_off = slot * self.ctx_len;
        // attend over a multiple of 256 positions, the rest masked, as llama.cpp pads its KV
        // cache for flash attention: some of ggml's attention shaders read whole tiles of K, V
        // and mask, and gave wrong rows on a ragged length (seen on Mesa's lavapipe)
        let n_kv = (start + n).next_multiple_of(KV_PAD).min(self.ctx_len);
        let rows: Vec<i32> = (0..n).map(|i| (kv_off + start + i) as i32).collect();
        // causal mask, f16 0 or -inf
        let mut mask = vec![0u16; n * n_kv];
        for i in 0..n {
            for j in start + i + 1..n_kv {
                mask[i * n_kv + j] = 0xFC00;
            }
        }
        let hs_ptr = match hs {
            Some(h) => {
                ensure!(
                    h.len() == s.layers * n * s.hidden,
                    "bad hidden-state buffer"
                );
                h.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        let (stop_l, emask, stop_out) = match stop {
            Some((l, m, o)) => {
                ensure!(
                    m.len() == s.experts && o.len() == 2 * n * s.hidden,
                    "bad stop buffers"
                );
                (l as i32, m.as_ptr(), o.as_mut_ptr())
            }
            None => (-1, std::ptr::null(), std::ptr::null_mut()),
        };
        let mut err = vec![0u8; 512];
        let rc = unsafe {
            tt_eval(
                self.ctx,
                n as i32,
                x.as_ptr(),
                rows.as_ptr(),
                mask.as_ptr(),
                n_kv as i32,
                kv_off as i64,
                logits_rows as i32,
                out.logits.as_mut_ptr(),
                if route {
                    out.sel.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if route {
                    out.wts.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                l0 as i32,
                hs_ptr,
                stop_l,
                emask,
                stop_out,
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        ensure!(rc == 0, "{}", cstr(&err));
        self.set_len(slot, start + n);
        Ok(())
    }

    /// [`GraphGpu::eval`] with the routing read back, through the expert cache when there is
    /// one. A pass whose routing chose an expert the cache lacks ran that pair on some other
    /// slot, so it is redone: the experts missing at the first such layer are loaded (and
    /// those the pass chose at later layers, as a guess, where slots allow), and the pass runs
    /// again from that layer with the hidden state that entered it. Layers before it, their KV
    /// rows included, were right and are kept. So the result is the same as with every expert
    /// on the GPU. `load(l, e, q)` writes expert `(l, e)`'s gate, up and down as Q4_1 into
    /// `q` and says whether that is its refined version. When a layer needs more distinct
    /// experts than there are slots (a long prompt), that layer runs in rounds of experts that
    /// fit, each with the others weighted 0, and their outputs are summed.
    pub fn eval_cached(
        &self,
        slot: usize,
        start: usize,
        x: &[f32],
        logits_rows: usize,
        load: &LoadExpert<'_>,
    ) -> Result<EvalOut> {
        if self.inner.lock().cache.is_none() {
            return self.eval(slot, start, x, logits_rows, true);
        }
        self.inner.lock().cache.as_mut().unwrap().evals += 1;
        let s = &self.shape;
        let (h, nl, ne, k) = (s.hidden, s.layers, s.experts, s.top_k);
        let n = x.len() / h;
        let mut out = EvalOut {
            logits: vec![0f32; logits_rows * s.vocab],
            sel: vec![0i32; nl * n * k],
            wts: vec![0f32; nl * n * k],
        };
        let mut hs = vec![0f32; nl * n * h];
        let mut q: [Vec<u8>; 3] = std::array::from_fn(|i| vec![0u8; self.expert_bytes[i]]);
        let mut xin = x.to_vec();
        let mut l0 = 0;
        if n * k > 2 * self.inner.lock().cache.as_ref().unwrap().slots {
            // a prompt-sized batch will want more experts than slots at most layers
            for l in 0..nl {
                xin = self.layer_rounds(slot, start, &xin, l, &mut q, load, &mut out)?;
            }
            l0 = nl;
        }
        loop {
            if l0 == nl && logits_rows == 0 {
                return Ok(out); // the last layer ran in rounds and no logits are wanted
            }
            self.inner.lock().cache.as_mut().unwrap().passes += 1;
            let lr = logits_rows;
            self.raw_eval(
                slot,
                start,
                &xin,
                l0,
                lr,
                true,
                Some(&mut hs),
                None,
                &mut out,
            )?;
            if l0 == nl {
                return Ok(out); // only the output head ran
            }
            let need = |l: usize| -> Vec<usize> {
                let mut v: Vec<usize> = out.sel[l * n * k..(l + 1) * n * k]
                    .iter()
                    .map(|&e| e as usize)
                    .collect();
                v.sort_unstable();
                v.dedup();
                v
            };
            let (first, slots) = {
                let mut g = self.inner.lock();
                let cache = g.cache.as_mut().unwrap();
                let first =
                    (l0..nl).find(|&l| need(l).iter().any(|&e| cache.slot_of[l * ne + e] < 0));
                if first.is_none() {
                    cache.clock += 1;
                    let now = cache.clock;
                    for l in l0..nl {
                        for e in need(l) {
                            let b = cache.slot_of[l * ne + e] as usize;
                            cache.used[l * cache.slots + b] = now;
                        }
                    }
                }
                (first, cache.slots)
            };
            let Some(lm) = first else {
                return Ok(out);
            };
            if lm > l0 {
                xin.copy_from_slice(&hs[lm * n * h..(lm + 1) * n * h]);
            }
            let want = need(lm);
            if want.len() <= slots {
                // load layer lm's misses, then later layers' as guesses where slots allow
                self.load_into(lm, &want, &mut q, load, true)?;
                for l in lm + 1..nl {
                    self.load_into(l, &need(l), &mut q, load, false)?;
                }
                l0 = lm;
                continue;
            }
            // more experts than slots: this layer and the rest run one layer at a time
            for l in lm..nl {
                xin = self.layer_rounds(slot, start, &xin, l, &mut q, load, &mut out)?;
            }
            l0 = nl;
        }
    }

    /// One batch with the GPU's expert cache, where experts the GPU lacks run on the CPU instead
    /// of being loaded (llama.cpp's and Fiddler's split): layer by layer the GPU runs attention
    /// and the experts it holds, then `cpu` adds the rest. Nothing is loaded here; see
    /// [`GraphGpu::promote`]. `out.sel`/`out.wts` hold every layer's routing.
    pub fn eval_split(
        &self,
        slot: usize,
        start: usize,
        x: &[f32],
        logits_rows: usize,
        cpu: &mut CpuExperts<'_>,
        load: &LoadExpert<'_>,
    ) -> Result<EvalOut> {
        let s = &self.shape;
        let (h, ne, k, nl) = (s.hidden, s.experts, s.top_k, s.layers);
        let n = x.len() / h;
        let mut out = EvalOut {
            logits: vec![0f32; logits_rows * s.vocab],
            sel: vec![0i32; nl * n * k],
            wts: vec![0f32; nl * n * k],
        };
        let mut x = x.to_vec();
        let mut st = vec![0f32; 2 * n * h];
        // the slots change only between batches (`promote`)
        let all = {
            let mut g = self.inner.lock();
            let c = g
                .cache
                .as_mut()
                .expect("split mode needs the GPU expert cache");
            c.passes += nl as u64;
            c.slot_of.iter().map(|&b| b >= 0).collect::<Vec<_>>()
        };
        for l in 0..nl {
            let held = &all[l * ne..(l + 2).min(nl) * ne];
            let mask: Vec<f32> = held[..ne].iter().map(|&b| b as u8 as f32).collect();
            self.raw_eval(
                slot,
                start,
                &x,
                l,
                0,
                true,
                None,
                Some((l, &mask[..], &mut st[..])),
                &mut out,
            )?;
            let r = l * n * k..(l + 1) * n * k;
            let (mid, end) = st.split_at(n * h);
            let prompt = n >= self.prompt_rows.load(std::sync::atomic::Ordering::Relaxed);
            let (sel_l, wts_l) = (&out.sel[r.clone()], &out.wts[r.clone()]);
            let mut moved = Vec::new();
            let y = if prompt {
                // a prompt: the experts the GPU lacks that many rows chose run there too, loaded
                // in rounds; the CPU runs the others (it is told the GPU holds the moved ones)
                let (y_gpu, m) = self.missing_on_gpu(l, mid, sel_l, wts_l, held, load)?;
                moved = m;
                let mut now_held = held.to_vec();
                moved.iter().for_each(|&e| now_held[e] = true);
                let y_cpu = cpu(l, mid, sel_l, wts_l, &now_held);
                y_gpu.iter().zip(&y_cpu).map(|(a, b)| a + b).collect()
            } else {
                cpu(l, mid, sel_l, wts_l, held)
            };
            for i in 0..n * h {
                x[i] = end[i] + y[i];
            }
            let mut g = self.inner.lock();
            let c = g.cache.as_mut().unwrap();
            c.clock += 1;
            let now = c.clock;
            add_uses(&mut c.freq[l * ne..(l + 1) * ne], &out.sel[r.clone()], k);
            for &e in &out.sel[r] {
                let e = e as usize;
                match usize::try_from(c.slot_of[l * ne + e]) {
                    Ok(b) => {
                        c.used[l * c.slots + b] = now;
                        c.on_gpu += 1;
                    }
                    Err(_) if moved.binary_search(&e).is_ok() => c.on_gpu += 1,
                    Err(_) => c.on_cpu += 1,
                }
            }
        }
        self.inner.lock().cache.as_mut().unwrap().evals += 1;
        if logits_rows > 0 {
            self.raw_eval(
                slot,
                start,
                &x,
                nl,
                logits_rows,
                false,
                None,
                None,
                &mut out,
            )?;
        }
        Ok(out)
    }

    /// Split mode, a prompt: the output of layer `l`'s chosen experts that `held` (the bank at
    /// the batch's start) lacks and at least `prompt_min_uses` rows chose, run on the GPU in
    /// rounds of at most `slots` experts loaded through `load` (read and converted in parallel),
    /// each round with the other experts weighted 0; and those experts, sorted.
    fn missing_on_gpu(
        &self,
        l: usize,
        mid: &[f32],
        sel: &[i32],
        wts: &[f32],
        held: &[bool],
        load: &LoadExpert<'_>,
    ) -> Result<(Vec<f32>, Vec<usize>)> {
        use rayon::prelude::*;
        let (h, ne) = (self.shape.hidden, self.shape.experts);
        let n = mid.len() / h;
        let min = self
            .prompt_min_uses
            .load(std::sync::atomic::Ordering::Relaxed);
        let mut uses = vec![0usize; ne];
        sel.iter().for_each(|&e| uses[e as usize] += 1);
        let need: Vec<usize> = (0..ne)
            .filter(|&e| !held[e] && uses[e] >= min.max(1))
            .collect();
        let slots = self.inner.lock().cache.as_ref().unwrap().slots;
        let mut q: [Vec<u8>; 3] = std::array::from_fn(|i| vec![0u8; self.expert_bytes[i]]);
        let mut acc = vec![0f32; n * h];
        let mut y = vec![0f32; n * h];
        let mut err = vec![0u8; 512];
        for chunk in need.chunks(slots) {
            // read and convert the round's experts at once, then upload them one by one
            let ready: Vec<([Vec<u8>; 3], bool)> = chunk
                .par_iter()
                .map(|&e| {
                    let mut q: [Vec<u8>; 3] =
                        std::array::from_fn(|i| vec![0u8; self.expert_bytes[i]]);
                    let refined = load(l, e, &mut q);
                    (q, refined)
                })
                .collect();
            let from_ready = |_: usize, e: usize, q: &mut [Vec<u8>; 3]| -> bool {
                let (r, refined) = &ready[chunk.binary_search(&e).expect("in the round")];
                q.iter_mut().zip(r).for_each(|(a, b)| a.copy_from_slice(b));
                *refined
            };
            self.load_into(l, chunk, &mut q, &from_ready, true)?;
            let w: Vec<f32> = sel
                .iter()
                .zip(wts)
                .map(|(&e, &w)| {
                    if chunk.binary_search(&(e as usize)).is_ok() {
                        w
                    } else {
                        0.0
                    }
                })
                .collect();
            // SAFETY: buffers sized as tt_experts reads and writes them ([n, hidden], [n, top_k])
            let rc = unsafe {
                tt_experts(
                    self.ctx,
                    l as i32,
                    n as i32,
                    mid.as_ptr(),
                    sel.as_ptr(),
                    w.as_ptr(),
                    y.as_mut_ptr(),
                    err.as_mut_ptr() as *mut c_char,
                    err.len(),
                )
            };
            ensure!(rc == 0, "{}", cstr(&err));
            acc.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
            let mut g = self.inner.lock();
            let c = g.cache.as_mut().unwrap();
            c.passes += 1;
            c.prompt_uses += sel
                .iter()
                .filter(|&&e| chunk.binary_search(&(e as usize)).is_ok())
                .count() as u64;
        }
        Ok((acc, need))
    }

    /// Split mode: load into the GPU, over the least recently used one, each layer's most used
    /// expert it lacks once that expert is used clearly more (ClassLRU-like admission: recency
    /// picks the victim, frequency admits), at most `max` loads in all, layers with the widest
    /// margin first.
    pub fn promote(
        &self,
        max: usize,
        writing: bool,
        in_ram: &dyn Fn(usize, usize) -> bool,
        load: &LoadExpert<'_>,
    ) -> Result<usize> {
        use std::sync::atomic::Ordering::Relaxed;
        let ne = self.shape.experts;
        // the sure rule, while writing: an expert RAM holds runs on the CPU with no read, so it
        // never moves; one RAM lacks moves only on a large lead, at most once in SURE_EVERY
        // tokens. Each move is a whole-expert read from the SSD.
        let sure = writing && self.swap_sure.load(Relaxed);
        if sure && self.swap_wait.fetch_add(1, Relaxed) + 1 < SURE_EVERY {
            return Ok(0);
        }
        let max = if sure { max.min(1) } else { max };
        let picks: Vec<(usize, usize)> = {
            let g = self.inner.lock();
            let c = g.cache.as_ref().unwrap();
            let mut m: Vec<(f32, usize, usize)> = (0..self.shape.layers)
                .filter_map(|l| {
                    let f = &c.freq[l * ne..(l + 1) * ne];
                    let e = (0..ne)
                        .filter(|&e| c.slot_of[l * ne + e] < 0 && !(sure && in_ram(l, e)))
                        .max_by(|&a, &b| f[a].total_cmp(&f[b]))?;
                    let b = if sure || victim_freq() {
                        // the held expert with the fewest expected uses, not the least recent
                        (0..c.slots).min_by(|&a, &b| {
                            f[c.held[l * c.slots + a]].total_cmp(&f[c.held[l * c.slots + b]])
                        })?
                    } else {
                        (0..c.slots).min_by_key(|&b| c.used[l * c.slots + b])?
                    };
                    let gap = f[e] - f[c.held[l * c.slots + b]];
                    let need = if sure {
                        (SURE_LEAD - 1.0) * f[c.held[l * c.slots + b]].max(1.0)
                    } else {
                        promote_gap()
                    };
                    (gap > need).then_some((gap, l, e))
                })
                .collect();
            m.sort_by(|a, b| b.0.total_cmp(&a.0));
            m.into_iter().take(max).map(|(_, l, e)| (l, e)).collect()
        };
        let mut q: [Vec<u8>; 3] = std::array::from_fn(|i| vec![0u8; self.expert_bytes[i]]);
        for &(l, e) in &picks {
            self.load_into(l, &[e], &mut q, load, true)?;
        }
        if sure && !picks.is_empty() {
            self.swap_wait.store(0, Relaxed);
        }
        Ok(picks.len())
    }

    /// Split mode: start each layer's slots on the experts `uses` (layer * experts + expert)
    /// ranks highest, earlier runs' counts, instead of the first experts by number; the next
    /// [`GraphGpu::refill`] loads them.
    pub fn seed(&self, uses: &[u32]) -> Result<()> {
        let ne = self.shape.experts;
        let mut g = self.inner.lock();
        let c = g.cache.as_mut().expect("seed needs the GPU expert cache");
        for l in 0..self.shape.layers {
            let mut by: Vec<usize> = (0..ne).collect();
            by.sort_by_key(|&e| (std::cmp::Reverse(uses[l * ne + e]), e));
            c.slot_of[l * ne..(l + 1) * ne]
                .iter_mut()
                .for_each(|b| *b = -1);
            for (b, &e) in by[..c.slots].iter().enumerate() {
                c.held[l * c.slots + b] = e;
                c.slot_of[l * ne + e] = b as i32;
            }
            let m = gpu_map(&c.slot_of[l * ne..(l + 1) * ne]);
            let rc = unsafe { tt_set_map(self.ctx, l as i32, m.as_ptr()) };
            ensure!(rc == 0, "expert map upload failed");
        }
        Ok(())
    }

    /// Whether the GPU holds expert `e` of layer `l` (split mode or an expert cache).
    pub fn holds(&self, l: usize, e: usize) -> bool {
        self.inner
            .lock()
            .cache
            .as_ref()
            .is_none_or(|c| c.slot_of[l * self.shape.experts + e] >= 0)
    }

    /// Load every expert the GPU holds again through `load` (split mode fills its slots at the
    /// precision its policy gives, instead of the base planes `new` starts from).
    pub fn refill(&self, load: &LoadExpert<'_>) -> Result<()> {
        use rayon::prelude::*;
        let batch = self
            .refill_batch
            .load(std::sync::atomic::Ordering::Relaxed)
            .max(1);
        let mut guard = self.inner.lock();
        let inn = &mut *guard;
        let cache = inn
            .cache
            .as_ref()
            .expect("refill needs the GPU expert cache");
        let mut q: Vec<[Vec<u8>; 3]> = (0..batch.min(cache.slots))
            .map(|_| std::array::from_fn(|i| vec![0u8; self.expert_bytes[i]]))
            .collect();
        for l in 0..self.shape.layers {
            let held = &cache.held[l * cache.slots..(l + 1) * cache.slots];
            for (c, es) in held.chunks(batch).enumerate() {
                let refined: Vec<bool> = if batch == 1 {
                    vec![load(l, es[0], &mut q[0])]
                } else {
                    q[..es.len()]
                        .par_iter_mut()
                        .zip(es.par_iter())
                        .map(|(q, &e)| load(l, e, q))
                        .collect()
                };
                for (k, (&e, q)) in es.iter().zip(&q).enumerate() {
                    let b = c * batch + k;
                    inn.refined[l * self.shape.experts + e] = refined[k];
                    for (i, qi) in q.iter().enumerate() {
                        let off = b * self.expert_bytes[i];
                        let kd = kind::GATE + i as i32;
                        let rc =
                            unsafe { tt_set(self.ctx, l as i32, kd, qi.as_ptr(), off, qi.len()) };
                        ensure!(rc == 0, "expert upload failed");
                    }
                }
            }
        }
        Ok(())
    }

    /// Split mode: expert uses the GPU ran for prompts after loading the expert.
    pub fn prompt_uses(&self) -> u64 {
        self.inner
            .lock()
            .cache
            .as_ref()
            .map_or(0, |c| c.prompt_uses)
    }

    /// Split mode: expert uses run on the GPU and handed to the CPU so far.
    pub fn split_stats(&self) -> (u64, u64) {
        self.inner
            .lock()
            .cache
            .as_ref()
            .map_or((0, 0), |c| (c.on_gpu, c.on_cpu))
    }

    /// Run layer `l` alone for a batch whose experts may not fit the cache: one pass with the
    /// experts the bank holds (which also gives the routing), then the chosen experts it lacks
    /// in rounds of at most `slots`, each with the others weighted 0. Returns the hidden state
    /// entering layer `l + 1`; `out` gets layer `l`'s routing.
    #[allow(clippy::too_many_arguments)]
    fn layer_rounds(
        &self,
        slot: usize,
        start: usize,
        x: &[f32],
        l: usize,
        q: &mut [Vec<u8>; 3],
        load: &LoadExpert<'_>,
        out: &mut EvalOut,
    ) -> Result<Vec<f32>> {
        let s = &self.shape;
        let (h, ne, k) = (s.hidden, s.experts, s.top_k);
        let n = x.len() / h;
        let (mut mask, slots) = {
            let g = self.inner.lock();
            let c = g.cache.as_ref().unwrap();
            let m: Vec<f32> = (0..ne)
                .map(|e| (c.slot_of[l * ne + e] >= 0) as u8 as f32)
                .collect();
            (m, c.slots)
        };
        let mut st = vec![0f32; 2 * n * h];
        self.inner.lock().cache.as_mut().unwrap().passes += 1;
        self.raw_eval(
            slot,
            start,
            x,
            l,
            0,
            true,
            None,
            Some((l, &mask[..], &mut st[..])),
            out,
        )?;
        let (mid, end) = st.split_at(n * h);
        let mut acc = end.to_vec();
        let mid = mid.to_vec();
        let mut need: Vec<usize> = out.sel[l * n * k..(l + 1) * n * k]
            .iter()
            .map(|&e| e as usize)
            .collect();
        need.sort_unstable();
        need.dedup();
        let missing: Vec<usize> = need.into_iter().filter(|&e| mask[e] == 0.0).collect();
        for chunk in missing.chunks(slots) {
            self.load_into(l, chunk, q, load, true)?;
            mask.iter_mut().for_each(|m| *m = 0.0);
            for &e in chunk {
                mask[e] = 1.0;
            }
            self.inner.lock().cache.as_mut().unwrap().passes += 1;
            let stop = Some((l, &mask[..], &mut st[..]));
            self.raw_eval(slot, start, x, l, 0, true, None, stop, out)?;
            let (_, end) = st.split_at(n * h);
            for i in 0..n * h {
                acc[i] += end[i] - mid[i];
            }
        }
        Ok(acc)
    }

    /// Load the experts in `want` (sorted) that layer `l`'s bank lacks, each into the least
    /// recently used slot whose expert is not in `want`. With `all`, every one must fit (`want`
    /// is at most `slots` long); without, loading stops when no such slot is left.
    fn load_into(
        &self,
        l: usize,
        want: &[usize],
        q: &mut [Vec<u8>; 3],
        load: &LoadExpert<'_>,
        all: bool,
    ) -> Result<()> {
        let ne = self.shape.experts;
        let mut guard = self.inner.lock();
        let inn = &mut *guard;
        let cache = inn.cache.as_mut().unwrap();
        cache.clock += 1;
        let now = cache.clock;
        let mut changed = false;
        for &e in want {
            if let Ok(b) = usize::try_from(cache.slot_of[l * ne + e]) {
                cache.used[l * cache.slots + b] = now;
                continue;
            }
            let victim = (0..cache.slots)
                .filter(|&b| {
                    want.binary_search(&cache.held[l * cache.slots + b])
                        .is_err()
                })
                .min_by_key(|&b| cache.used[l * cache.slots + b]);
            let Some(b) = victim else {
                ensure!(
                    !all,
                    "layer {l} wants more experts than the GPU cache has slots"
                );
                break;
            };
            let refined = load(l, e, q);
            for (i, qi) in q.iter().enumerate() {
                let off = b * self.expert_bytes[i];
                let kd = kind::GATE + i as i32;
                let rc = unsafe { tt_set(self.ctx, l as i32, kd, qi.as_ptr(), off, qi.len()) };
                ensure!(rc == 0, "expert upload failed");
            }
            let old = cache.held[l * cache.slots + b];
            cache.slot_of[l * ne + old] = -1;
            inn.refined[l * ne + old] = false;
            cache.slot_of[l * ne + e] = b as i32;
            cache.held[l * cache.slots + b] = e;
            cache.used[l * cache.slots + b] = now;
            inn.refined[l * ne + e] = refined;
            cache.loads += 1;
            changed = true;
        }
        if changed {
            let m = gpu_map(&cache.slot_of[l * ne..(l + 1) * ne]);
            let rc = unsafe { tt_set_map(self.ctx, l as i32, m.as_ptr()) };
            ensure!(rc == 0, "expert map upload failed");
        }
        Ok(())
    }
}

impl Drop for GraphGpu {
    fn drop(&mut self) {
        unsafe { tt_close(self.ctx) }
    }
}

// shortcut: experiment switches read once from the environment; promote them to options if kept
fn victim_freq() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TIDAL_GPU_VICTIM").as_deref() == Ok("freq"))
}
fn promote_gap() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TIDAL_GPU_PROMOTE_GAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0)
    })
}

#[cfg(test)]
mod freq_tests {
    use super::add_uses;

    #[test]
    fn a_long_prompts_early_experts_count_less_than_its_last() {
        // 1000 rows: expert 0 in the first 900, expert 1 in the last 100
        let sel: Vec<i32> = (0..1000).map(|i| if i < 900 { 0 } else { 1 }).collect();
        let mut f = vec![0.0f32; 4];
        add_uses(&mut f, &sel, 1);
        // as if written one token at a time: expert 0 last chosen 100 rows ago weighs about a
        // third of its ~92 steady uses, not 900, and less than expert 1
        assert!(f[0] < 40.0 && f[1] > f[0], "{f:?}");
        // a written token (one row) adds one use, as before
        let mut g = vec![0.0f32; 4];
        add_uses(&mut g, &[2], 1);
        assert_eq!(g[2], 1.0);
    }
}
