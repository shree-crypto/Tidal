// SPDX-License-Identifier: AGPL-3.0-only
//! The whole forward pass on the GPU through llama.cpp's ggml (`csrc/ggml_graph.c`): attention,
//! router and experts of every layer run as one graph per batch of tokens, with one wait, the way
//! llama.cpp runs a model. Every expert lives in a GPU bank at 4 bits (Q4_1): it starts from its
//! 2-bit base plane and is replaced in place by its refined version once Tidal has read the
//! refinement plane from the SSD, so a token never waits for a read. The CPU embeds tokens,
//! decides and reads refinements, and queues their upload.

use crate::config::{QkNorm, Routing};
use crate::ggml_gpu::{nested_to_q4_1, Q4_1_BLOCK};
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
}

extern "C" {
    fn tt_open(cfg: *const TtCfg, err: *mut c_char, n: usize) -> *mut c_void;
    fn tt_name(c: *const c_void) -> *const c_char;
    fn tt_free_mem(c: *const c_void) -> usize;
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
        err: *mut c_char,
        n: usize,
    ) -> i32;
    fn tt_close(c: *mut c_void);
}

/// ggml type ids (ggml.h `enum ggml_type`)
/// KV positions are attended in multiples of this (llama.cpp's flash-attention padding)
pub const KV_PAD: usize = 256;

pub mod ty {
    pub const F32: i32 = 0;
    pub const F16: i32 = 1;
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
}

struct Slot {
    id: u64,
    len: usize,
    used: u64,
}

struct Inner {
    /// per expert record (layer * experts + expert): the bank holds its refined version
    refined: Vec<bool>,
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
pub type ExpertPlanes<'a> = (usize, [&'a [u8]; 3], [&'a [u8]; 3]);

pub struct GraphGpu {
    ctx: *mut c_void,
    inner: Mutex<Inner>,
    pub info: String,
    pub shape: GraphShape,
    pub ctx_len: usize,
    expert_bytes: [usize; 3],
}

unsafe impl Send for GraphGpu {}
unsafe impl Sync for GraphGpu {}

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
    pub fn new<'a>(
        s: GraphShape,
        ctx_len: usize,
        sessions: usize,
        mut dense: impl FnMut(&str) -> Option<GpuWeight<'a>>,
        base: impl Fn(usize, usize, usize) -> &'a [u8],
    ) -> Result<Self> {
        ensure!(
            s.hidden.is_multiple_of(32) && s.inter.is_multiple_of(32),
            "hidden and inter must be multiples of 32"
        );
        let ctx_len = ctx_len.max(1).next_multiple_of(KV_PAD);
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
                slots: (0..sessions.max(1)).map(|_| None).collect(),
                clock: 0,
                uploads: 0,
            }),
            info: String::new(),
            ctx_len,
            expert_bytes: [
                s.inter * s.hidden / 32 * Q4_1_BLOCK,
                s.inter * s.hidden / 32 * Q4_1_BLOCK,
                s.inter * s.hidden / 32 * Q4_1_BLOCK,
            ],
            shape: s,
        };
        g.load(&mut dense, &base)?;
        Ok(g)
    }

    fn load<'a>(
        &mut self,
        dense: &mut impl FnMut(&str) -> Option<GpuWeight<'a>>,
        base: &impl Fn(usize, usize, usize) -> &'a [u8],
    ) -> Result<()> {
        let s = &self.shape;
        let (h, inter, ne) = (s.hidden as i64, s.inter as i64, s.experts as i64);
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
            need(format!("l{l}.q_proj"), l, kind::WQ, &mut ws)?;
            need(format!("l{l}.k_proj"), l, kind::WK, &mut ws)?;
            need(format!("l{l}.v_proj"), l, kind::WV, &mut ws)?;
            need(format!("l{l}.o_proj"), l, kind::WO, &mut ws)?;
            if s.qk_norm != QkNorm::None {
                need(format!("l{l}.q_norm"), l, kind::QNORM, &mut ws)?;
                need(format!("l{l}.k_norm"), l, kind::KNORM, &mut ws)?;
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
                tt_def(c, l, kind::GATE, ty::Q4_1, h, inter, ne);
                tt_def(c, l, kind::UP, ty::Q4_1, h, inter, ne);
                tt_def(c, l, kind::DOWN, ty::Q4_1, inter, h, ne);
            }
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
            for e in 0..s.experts {
                for (k, &(rows, cols)) in dims.iter().enumerate() {
                    q.resize(self.expert_bytes[k], 0);
                    nested_to_q4_1(base(l, e, k), None, rows, cols, &mut q);
                    let off = e * self.expert_bytes[k];
                    let rc = unsafe {
                        tt_set(c, l as i32, kind::GATE + k as i32, q.as_ptr(), off, q.len())
                    };
                    ensure!(rc == 0, "expert upload failed");
                }
            }
        }
        let name = unsafe { CStr::from_ptr(tt_name(c)) }
            .to_string_lossy()
            .into_owned();
        let free_mb = unsafe { tt_free_mem(c) } >> 20;
        self.info = format!(
            "{name} through llama.cpp's ggml, whole forward pass on the GPU ({} MB: dense, \
             every expert at 4 bits, KV for {} sessions x {} positions; {} MB free)",
            unsafe { tt_bytes(c) } >> 20,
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

    /// Snapshot of which experts run refined.
    pub fn refined(&self) -> Vec<bool> {
        self.inner.lock().refined.clone()
    }

    /// Copy the refined version of expert `(l, e)` into its bank (its gate, up and down base and
    /// low planes). It is used from the next batch on.
    pub fn refine(&self, l: usize, e: usize, base: [&[u8]; 3], low: [&[u8]; 3]) -> Result<()> {
        let s = &self.shape;
        let dims = [
            (s.inter, s.hidden),
            (s.inter, s.hidden),
            (s.hidden, s.inter),
        ];
        let mut inn = self.inner.lock();
        for (k, &(rows, cols)) in dims.iter().enumerate() {
            debug_assert_eq!(low[k].len(), rows * cols / G * crate::quant::LOW_GROUP);
            let mut q = vec![0u8; self.expert_bytes[k]];
            nested_to_q4_1(base[k], Some(low[k]), rows, cols, &mut q);
            let off = e * self.expert_bytes[k];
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
        use rayon::prelude::*;
        let s = &self.shape;
        let dims = [
            (s.inter, s.hidden),
            (s.inter, s.hidden),
            (s.hidden, s.inter),
        ];
        let mut items: Vec<&ExpertPlanes<'_>> = items.iter().collect();
        items.sort_by_key(|it| it.0);
        // runs of consecutive experts, each uploaded as one block of the bank
        let mut runs: Vec<&[&ExpertPlanes<'_>]> = Vec::new();
        let mut start = 0;
        for i in 1..=items.len() {
            if i == items.len() || items[i].0 != items[i - 1].0 + 1 {
                runs.push(&items[start..i]);
                start = i;
            }
        }
        let mut inn = self.inner.lock();
        for run in runs {
            for (k, &(rows, cols)) in dims.iter().enumerate() {
                let eb = self.expert_bytes[k];
                let mut q = vec![0u8; run.len() * eb];
                q.par_chunks_mut(eb)
                    .zip(run.par_iter())
                    .for_each(|(out, it)| nested_to_q4_1(it.1[k], Some(it.2[k]), rows, cols, out));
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
            for it in run {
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
    /// chosen experts and weights are not read back and `EvalOut::sel`/`wts` are empty.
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
        let mut out = EvalOut {
            logits: vec![0f32; logits_rows * s.vocab],
            sel: vec![0i32; if route { s.layers * n * s.top_k } else { 0 }],
            wts: vec![0f32; if route { s.layers * n * s.top_k } else { 0 }],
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
                err.as_mut_ptr() as *mut c_char,
                err.len(),
            )
        };
        ensure!(rc == 0, "{}", cstr(&err));
        self.set_len(slot, start + n);
        Ok(out)
    }
}

impl Drop for GraphGpu {
    fn drop(&mut self) {
        unsafe { tt_close(self.ctx) }
    }
}
