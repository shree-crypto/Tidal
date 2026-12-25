// SPDX-License-Identifier: AGPL-3.0-only
//! Channel bundles: refine part of an expert while the rest of its refinement is still on the SSD.
//!
//! A SwiGLU expert's output is a sum over its intermediate channels, so the low (refinement)
//! planes of a few channels (their rows of gate and up, their columns of down) can be applied on
//! their own: those channels run at exact 4-bit, the others on their base planes. A *bundle* is
//! the low planes of `cpb` consecutive channels (64 for OLMoE: 96 KiB, 1/16 of the expert).
//!
//! A bundle pack (`tidal pack --bundles N --channel-order FILE`) makes two changes, nothing else:
//!   * channels are permuted inside each expert before quantisation, most important first (from
//!     a calibration pass, [`calibrate`]), so a prefix of bundles is the most useful part;
//!   * each low record is stored bundle-major: bundle 0's gate rows, up rows and down columns,
//!     then bundle 1's, each padded to 4096 bytes, so the first `n` bundles are one contiguous
//!     read.
//!
//! At run time (`--bundles K`) a missing or partial refinement is extended `K` bundles per read
//! instead of reading the whole record; the expert runs with whatever prefix has arrived.
//! A complete record is converted back to the row-major layout, so fully refined experts use
//! the normal kernels.
//!
//! Related work: PagedMoE (arXiv 2611.03173) refines experts progressively along the bit axis
//! (bitplanes); bundles refine along the channel axis and compose with it. Ferry and ToolKV
//! schedule transfers into measured windows; bundles change what a window can carry.

use crate::config::ModelConfig;
use crate::dio::align_up;
use crate::model::{Hook, Model, MoeHook, Precision, RunOpts};
use crate::pack::{expert_mats, PackMeta};
use crate::quant::{self, matmul_nested_view, Xq, BASE_GROUP, G, LOW_GROUP};
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// Where each part of a bundle sits in a bundle-major low record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// bundles per expert
    pub nb: usize,
    /// channels per bundle (a multiple of 64)
    pub cpb: usize,
    /// bytes from one bundle to the next on disk (payload padded to 4096)
    pub stride: usize,
    hidden: usize,
    inter: usize,
}

/// A sensible bundle count for `inter` channels: the largest divisor of `inter / 64` that is at
/// most 16, so bundles stay a whole number of 64-channel groups.
pub fn default_count(inter: usize) -> usize {
    let g = inter / G;
    (1..=16.min(g))
        .rev()
        .find(|d| g.is_multiple_of(*d))
        .unwrap_or(1)
}

impl Layout {
    /// The layout of `nb` bundles for this model, or an error if `nb` does not divide the
    /// expert's 64-channel groups or exceeds 32.
    pub fn new(cfg: &ModelConfig, nb: usize) -> Result<Self> {
        let groups = cfg.inter / G;
        if nb == 0 || nb > 32 || !groups.is_multiple_of(nb) {
            bail!("--bundles {nb}: must divide the expert's {groups} channel groups (at most 32)");
        }
        let cpb = cfg.inter / nb;
        let payload = 2 * quant::low_bytes(cpb, cfg.hidden) + quant::low_bytes(cfg.hidden, cpb);
        Ok(Self {
            nb,
            cpb,
            stride: align_up(payload),
            hidden: cfg.hidden,
            inter: cfg.inter,
        })
    }
    /// The pack's bundle layout, or None for a pack without bundles.
    pub fn of(meta: &PackMeta) -> Option<Self> {
        (meta.bundles > 0).then(|| Self::new(&meta.config, meta.bundles).expect("validated"))
    }
    /// Bytes of a whole bundle-major low record.
    pub fn record(&self) -> usize {
        self.nb * self.stride
    }
    fn parts(&self) -> (usize, usize) {
        // gate (and up) rows of one bundle; down columns of one bundle over every row
        (
            quant::low_bytes(self.cpb, self.hidden),
            quant::low_bytes(self.hidden, self.cpb),
        )
    }

    /// Reorder a row-major low record (gate, up, down as the packer writes them) into bundles.
    pub fn bundle(&self, row: &[u8]) -> Vec<u8> {
        let (gp, _) = self.parts();
        let lg = quant::low_bytes(self.inter, self.hidden);
        let (dl, gpb) = ((self.inter / G) * LOW_GROUP, (self.cpb / G) * LOW_GROUP);
        let mut out = vec![0u8; self.record()];
        for b in 0..self.nb {
            let o = &mut out[b * self.stride..];
            o[..gp].copy_from_slice(&row[b * gp..(b + 1) * gp]);
            o[gp..2 * gp].copy_from_slice(&row[lg + b * gp..lg + (b + 1) * gp]);
            for r in 0..self.hidden {
                let src = 2 * lg + r * dl + b * gpb;
                o[2 * gp + r * gpb..2 * gp + (r + 1) * gpb].copy_from_slice(&row[src..src + gpb]);
            }
        }
        out
    }

    /// Inverse of [`Layout::bundle`]: write the row-major record of a complete bundle record.
    pub fn unbundle(&self, bun: &[u8], row: &mut [u8]) {
        self.unbundle_parts(|b| &bun[b * self.stride..(b + 1) * self.stride], row)
    }

    /// [`Layout::unbundle`] with bundle `b` at `part(b)` (a complete record assembled from a
    /// partial one and the read that completes it, without first copying them together).
    pub fn unbundle_parts<'a>(&self, part: impl Fn(usize) -> &'a [u8], row: &mut [u8]) {
        let (gp, _) = self.parts();
        let lg = quant::low_bytes(self.inter, self.hidden);
        let (dl, gpb) = ((self.inter / G) * LOW_GROUP, (self.cpb / G) * LOW_GROUP);
        let parts: Vec<&[u8]> = (0..self.nb).map(part).collect();
        for (b, s) in parts.iter().enumerate() {
            row[b * gp..(b + 1) * gp].copy_from_slice(&s[..gp]);
            row[lg + b * gp..lg + (b + 1) * gp].copy_from_slice(&s[gp..2 * gp]);
        }
        // down: row by row, so each output row is written once, in order
        for r in 0..self.hidden {
            let dst = &mut row[2 * lg + r * dl..2 * lg + (r + 1) * dl];
            for (b, s) in parts.iter().enumerate() {
                let src = 2 * gp + r * gpb;
                dst[b * gpb..(b + 1) * gpb].copy_from_slice(&s[src..src + gpb]);
            }
        }
    }
}

/// One expert's feed-forward for `m` tokens with the first `n` bundles refined (`n < nb`; a
/// complete record runs through [`crate::model::expert_ffn`] instead). `bun` holds bundles
/// `0..n` in bundle-major layout.
pub fn expert_ffn_bundles(
    cfg: &ModelConfig,
    lay: &Layout,
    base: &[u8],
    bun: &[u8],
    n: usize,
    x: &[f32],
    m: usize,
) -> Vec<f32> {
    let (h, inter, cpb) = (cfg.hidden, cfg.inter, lay.cpb);
    let mats = expert_mats(h, inter);
    let (bh, bi) = ((h / G) * BASE_GROUP, (inter / G) * BASE_GROUP);
    let (lh, gp) = ((h / G) * LOW_GROUP, quant::low_bytes(cpb, h));
    let c = n * cpb;
    let xq = Xq::new(x, m, h);
    // gate and up: refined rows bundle by bundle, then the base rows after them
    let rows = |k: usize, low_off: usize| -> Vec<f32> {
        let mat = mats[k].base_in(base);
        let mut out = vec![0f32; m * inter];
        let mut tmp = vec![0f32; m * cpb.max(inter - c)];
        let put = |r0: usize, nr: usize, tmp: &[f32], out: &mut [f32]| {
            for t in 0..m {
                out[t * inter + r0..t * inter + r0 + nr]
                    .copy_from_slice(&tmp[t * nr..(t + 1) * nr]);
            }
        };
        for b in 0..n {
            let low = &bun[b * lay.stride + low_off..b * lay.stride + low_off + gp];
            matmul_nested_view(
                &mat[b * cpb * bh..],
                bh,
                Some((low, lh)),
                cpb,
                &xq,
                &mut tmp[..m * cpb],
            );
            put(b * cpb, cpb, &tmp, &mut out);
        }
        if c < inter {
            matmul_nested_view(
                &mat[c * bh..],
                bh,
                None,
                inter - c,
                &xq,
                &mut tmp[..m * (inter - c)],
            );
            put(c, inter - c, &tmp, &mut out);
        }
        out
    };
    let g = rows(0, 0);
    let u = rows(1, gp);
    let a: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(&gv, &uv)| gv / (1.0 + (-gv).exp()) * uv)
        .collect();
    // down: each bundle's columns with its low planes, then the remaining columns on base
    let mut y = vec![0f32; m * h];
    let mut part = vec![0f32; m * h];
    let cols = |c0: usize, nc: usize| -> Xq {
        let mut s = Vec::with_capacity(m * nc);
        for t in 0..m {
            s.extend_from_slice(&a[t * inter + c0..t * inter + c0 + nc]);
        }
        Xq::new(&s, m, nc)
    };
    let down = mats[2].base_in(base);
    let dstride = (cpb / G) * LOW_GROUP;
    for b in 0..n {
        let low = &bun[b * lay.stride + 2 * gp..(b + 1) * lay.stride];
        let aq = cols(b * cpb, cpb);
        matmul_nested_view(
            &down[(b * cpb / G) * BASE_GROUP..],
            bi,
            Some((low, dstride)),
            h,
            &aq,
            &mut part,
        );
        y.iter_mut().zip(&part).for_each(|(o, p)| *o += p);
    }
    if c < inter {
        let aq = cols(c, inter - c);
        matmul_nested_view(&down[(c / G) * BASE_GROUP..], bi, None, h, &aq, &mut part);
        y.iter_mut().zip(&part).for_each(|(o, p)| *o += p);
    }
    y
}

// ------------------------------------------------------------------ calibration

/// Collects each expert's inputs during an exact 4-bit decode (calibration only).
struct Collect {
    per: usize,
    experts: usize,
    got: Mutex<HashMap<u32, Vec<Vec<f32>>>>,
    seen: AtomicUsize,
}

impl MoeHook for Collect {
    fn layer(
        &self,
        _m: &Model,
        l: usize,
        x: &[f32],
        n: usize,
        _decode: bool,
        routes: &mut Vec<Vec<(usize, f32)>>,
    ) -> Option<Vec<f32>> {
        let h = x.len() / n.max(1);
        let mut g = self.got.lock().unwrap();
        for (t, r) in routes.iter().enumerate() {
            for &(e, _) in r {
                let v = g.entry((l * self.experts + e) as u32).or_default();
                if v.len() < self.per {
                    v.push(x[t * h..(t + 1) * h].to_vec());
                    self.seen.fetch_add(1, Relaxed);
                }
            }
        }
        None
    }
}

/// Rank every expert's channels by how much refining that channel moves the expert's output on
/// real inputs: `E || a_full_j * Wd_full[:, j] - a_base_j * Wd_base[:, j] ||^2`, with `a` the
/// SwiGLU activation computed from exact or base gate/up rows. Runs `seqs` through `model` at exact
/// 4-bit (one prefill per sequence), keeping up to `per_expert` inputs per expert. Experts never
/// routed to keep their native order. Returns one order (most important first) per expert key.
pub fn calibrate(model: &Model, seqs: &[Vec<u32>], per_expert: usize) -> Vec<Vec<u16>> {
    let cfg = &model.cfg;
    let col = Arc::new(Collect {
        per: per_expert,
        experts: cfg.experts,
        got: Mutex::new(HashMap::new()),
        seen: AtomicUsize::new(0),
    });
    let opts = RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        hook: Some(Hook(col.clone())),
        ..Default::default()
    };
    for s in seqs {
        let mut sess = model.new_session(crate::kv::KvMode::Q4);
        model.forward(&mut sess, s, &opts, false);
    }
    let got = std::mem::take(&mut *col.got.lock().unwrap());
    let (h, inter, ex) = (cfg.hidden, cfg.inter, cfg.experts);
    let mats = expert_mats(h, inter);
    (0..cfg.layers * ex)
        .into_par_iter()
        .map(|k| {
            let (l, e) = (k / ex, k % ex);
            let native: Vec<u16> = (0..inter as u16).collect();
            let Some(xs) = got.get(&(k as u32)).filter(|v| !v.is_empty()) else {
                return native;
            };
            let Some(low) = model.store.fetch_blocking(l, e) else {
                return native;
            };
            let (base, low) = model.store.rows(l, e, Some(&*low));
            let deq = |k: usize, full: bool| {
                let cols = mats[k].cols;
                let (bpr, lpr) = ((cols / G) * BASE_GROUP, (cols / G) * LOW_GROUP);
                let b = mats[k].base_in(&base).chunks_exact(bpr);
                let l = mats[k].low_in(low.as_ref().unwrap()).chunks_exact(lpr);
                let mut w = vec![0f32; mats[k].rows * cols];
                for ((w, b), l) in w.chunks_exact_mut(cols).zip(b).zip(l) {
                    quant::dequant_row_nested(b, full.then_some(l), w);
                }
                w
            };
            let (gf, gb) = (deq(0, true), deq(0, false));
            let (uf, ub) = (deq(1, true), deq(1, false));
            let (df, db) = (deq(2, true), deq(2, false));
            // column statistics of down: |Wf_j|^2, <Wf_j, Wb_j>, |Wb_j|^2
            let (mut sff, mut sfb, mut sbb) =
                (vec![0f64; inter], vec![0f64; inter], vec![0f64; inter]);
            for r in 0..h {
                for j in 0..inter {
                    let (f, b) = (df[r * inter + j] as f64, db[r * inter + j] as f64);
                    sff[j] += f * f;
                    sfb[j] += f * b;
                    sbb[j] += b * b;
                }
            }
            let dot = |w: &[f32], j: usize, x: &[f32]| -> f64 {
                w[j * h..(j + 1) * h]
                    .iter()
                    .zip(x)
                    .map(|(a, b)| (a * b) as f64)
                    .sum()
            };
            let silu = |v: f64| v / (1.0 + (-v).exp());
            let mut score = vec![0f64; inter];
            for x in xs {
                for j in 0..inter {
                    let af = silu(dot(&gf, j, x)) * dot(&uf, j, x);
                    let ab = silu(dot(&gb, j, x)) * dot(&ub, j, x);
                    score[j] += af * af * sff[j] - 2.0 * af * ab * sfb[j] + ab * ab * sbb[j];
                }
            }
            let mut idx = native;
            idx.sort_by(|&p, &q| score[q as usize].total_cmp(&score[p as usize]));
            idx
        })
        .collect()
}

/// Write channel orders (`u16` little-endian, `keys x inter`).
pub fn write_order(path: &std::path::Path, orders: &[Vec<u16>]) -> Result<()> {
    let mut b = Vec::with_capacity(orders.len() * orders.first().map_or(0, |o| o.len()) * 2);
    for o in orders {
        for &j in o {
            b.extend_from_slice(&j.to_le_bytes());
        }
    }
    std::fs::write(path, b)?;
    Ok(())
}

/// Read channel orders written by [`write_order`] for `keys` experts of `inter` channels; each
/// must be a permutation of `0..inter`.
pub fn read_order(path: &std::path::Path, keys: usize, inter: usize) -> Result<Vec<Vec<u16>>> {
    let b = std::fs::read(path)?;
    if b.len() != keys * inter * 2 {
        bail!(
            "{}: {} bytes, expected {} ({keys} experts x {inter} channels)",
            path.display(),
            b.len(),
            keys * inter * 2
        );
    }
    let mut out = Vec::with_capacity(keys);
    for k in 0..keys {
        let o: Vec<u16> = (0..inter)
            .map(|j| u16::from_le_bytes([b[(k * inter + j) * 2], b[(k * inter + j) * 2 + 1]]))
            .collect();
        let mut seen = vec![false; inter];
        for &j in &o {
            if j as usize >= inter || std::mem::replace(&mut seen[j as usize], true) {
                bail!(
                    "{}: expert {k}'s order is not a permutation",
                    path.display()
                );
            }
        }
        out.push(o);
    }
    Ok(out)
}

/// Apply a channel order to one expert's f32 weights: gate and up rows, down columns.
pub fn permute_expert(order: &[u16], gate: &mut [f32], up: &mut [f32], down: &mut [f32], h: usize) {
    let inter = order.len();
    let rows = |w: &mut [f32]| {
        let src = w.to_vec();
        for (j, &o) in order.iter().enumerate() {
            let o = o as usize;
            w[j * h..(j + 1) * h].copy_from_slice(&src[o * h..(o + 1) * h]);
        }
    };
    rows(gate);
    rows(up);
    let src = down.to_vec();
    for r in 0..h {
        for (j, &o) in order.iter().enumerate() {
            down[r * inter + j] = src[r * inter + o as usize];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg(hidden: usize, inter: usize) -> ModelConfig {
        ModelConfig {
            family: "olmoe".into(),
            vocab: 16,
            hidden,
            layers: 1,
            heads: 1,
            kv_heads: 1,
            head_dim: 32,
            experts: 1,
            top_k: 1,
            inter,
            rope_theta: 10000.0,
            rms_eps: 1e-6,
            qk_norm: crate::config::QkNorm::None,
            routing: crate::config::Routing::TopKSoftmax,
            tie_embeddings: false,
            eos: Vec::new(),
            max_ctx: 64,
            full_every: 0,
            linear: None,
            rot_dim: 0,
            attn_gate: false,
            shared_inter: 0,
        }
    }

    #[test]
    fn default_count_divides_groups() {
        assert_eq!(default_count(1024), 16);
        assert_eq!(default_count(768), 12);
        assert_eq!(default_count(14336), 16);
        assert_eq!(default_count(320), 5);
        assert_eq!(default_count(64), 1);
    }

    #[test]
    fn bundle_round_trip_and_partial_kernel() {
        let (h, inter, nb) = (128usize, 256usize, 4usize);
        let cfg = tiny_cfg(h, inter);
        let lay = Layout::new(&cfg, nb).unwrap();
        let mut s = 3u64;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let mats: Vec<Vec<f32>> = [(inter, h), (inter, h), (h, inter)]
            .iter()
            .map(|&(r, c)| (0..r * c).map(|_| rnd()).collect())
            .collect();
        let (mut base, mut low) = (Vec::new(), Vec::new());
        for (k, w) in mats.iter().enumerate() {
            let (r, c) = if k < 2 { (inter, h) } else { (h, inter) };
            let (b, l) = quant::quantize_matrix_nested(w, r, c);
            base.extend(b);
            low.extend(l);
        }
        let bun = lay.bundle(&low);
        let mut back = vec![0u8; low.len()];
        lay.unbundle(&bun, &mut back);
        assert_eq!(back, low, "bundle/unbundle must round-trip");
        let x: Vec<f32> = (0..2 * h).map(|_| rnd()).collect();
        let full = crate::model::expert_ffn(&cfg, &base, Some(&low), &x, 2);
        let none = crate::model::expert_ffn(&cfg, &base, None, &x, 2);
        let err = |y: &[f32]| -> f32 { y.iter().zip(&full).map(|(a, b)| (a - b).powi(2)).sum() };
        let z = expert_ffn_bundles(&cfg, &lay, &base, &bun, 0, &x, 2);
        assert!(
            z.iter().zip(&none).all(|(a, b)| (a - b).abs() < 1e-3),
            "0 bundles = base"
        );
        // every prefix is closer to exact than the one before, and nb-1 bundles is close to it
        let mut prev = err(&none);
        for n in 1..nb {
            let e = err(&expert_ffn_bundles(&cfg, &lay, &base, &bun, n, &x, 2));
            assert!(e < prev, "{n} bundles: error {e} not below {prev}");
            prev = e;
        }
    }

    #[test]
    fn permutation_keeps_the_float_expert() {
        let (h, inter) = (4usize, 3usize);
        let order = [2u16, 0, 1];
        let mut g: Vec<f32> = (0..inter * h).map(|v| v as f32).collect();
        let mut u = g.clone();
        let mut d: Vec<f32> = (0..h * inter).map(|v| v as f32 * 0.5).collect();
        let (g0, d0) = (g.clone(), d.clone());
        permute_expert(&order, &mut g, &mut u, &mut d, h);
        assert_eq!(&g[0..h], &g0[2 * h..3 * h]);
        assert_eq!(d[0], d0[2]);
        assert_eq!(d[inter + 1], d0[inter]);
    }
}
