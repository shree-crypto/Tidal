// SPDX-License-Identifier: AGPL-3.0-only
//! Weight repair overlays (`overlay.bin`): small, reversible corrections that run only when an
//! expert runs on its base plane (its refinement plane is not in RAM), and never on refined runs.
//!
//! Two kinds of repair, both fitted on a calibration text by `tidal overlay build`:
//!
//! - **Sparse corrections.** For chosen weights of an expert matrix, the difference between the
//!   exact 4-bit weight and the base-plane reconstruction, stored as an f16 value and an index.
//!   Weights are ranked by `delta^2 x S[col]`, where `S` is the calibration's gate^2-weighted sum
//!   of squared inputs to that column (activation-aware saliency, as in AWQ and SpQR's sparse
//!   outliers), across every expert at once under one byte budget. On a base run the expert
//!   computes `W_base x + sum_k delta_k x[col_k]` into row `row_k`.
//! - **Output gains.** One f32 per expert, the least-squares scale `a` that makes
//!   `a * y_base` closest to `y_exact` over the calibration tokens routed to it (gate^2-weighted),
//!   fitted after the sparse corrections are in place.
//!
//! A refined run ignores the overlay, so an overlay can never change a result that the exact
//! 4-bit weights produce, and switching it off (`--overlay off`) gives back the plain pack bit for
//! bit (tested in `tests/overlay.rs`).
//!
//! # File layout (little-endian)
//!
//! `TIDALOV1`, u32 format version, u32 header length, the header as JSON, then sections, each
//! starting at a multiple of 8 bytes from the start of the file. The header names the pack the
//! overlay was fitted on ([`PackId`]: hashes of `tidal.json` and of samples of `base.bin`, plus
//! the model shape), records where it came from (`provenance`: tool version, calibration text
//! hash and size, method and parameters) and lists the sections:
//!
//! - `gain`: `layers * experts` f32.
//! - `sparse.{gate,up,down}.offsets`: `layers * experts + 1` u32, the first entry of each expert.
//! - `sparse.{gate,up,down}.index`: u32 `row * cols + col` per correction.
//! - `sparse.{gate,up,down}.delta`: f16 per correction.
//!
//! A section this build does not know is an error, not something to skip: an overlay that
//! cannot be applied in full is not applied at all.

use crate::config::ModelConfig;
use crate::pack::PackMeta;
use crate::quant;
use anyhow::{bail, ensure, Context, Result};
use half::f16;
use serde::{Deserialize, Serialize};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const MAGIC: &[u8; 8] = b"TIDALOV1";
/// Overlay format version this build reads and writes.
pub const VERSION: u32 = 1;
/// Default file name inside a pack directory.
pub const FILE: &str = "overlay.bin";
/// Matrices of an expert, in record order.
pub const MATS: [&str; 3] = ["gate", "up", "down"];

/// Which pack an overlay belongs to. Not cryptographic: it catches an overlay used with another
/// pack or a repacked one (different quantisation gives different base planes), not tampering.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackId {
    /// FNV-1a 64 of the `tidal.json` bytes, hex.
    pub meta_fnv: String,
    /// Length of `base.bin`.
    pub base_len: u64,
    /// FNV-1a 64 over 64 KiB samples at 64 evenly spaced offsets of `base.bin`, hex.
    pub base_fnv: String,
    /// Model shape: layers, experts, hidden, inter.
    pub shape: [usize; 4],
}

fn fnv(h: &mut u64, b: &[u8]) {
    for &x in b {
        *h ^= x as u64;
        *h = h.wrapping_mul(0x100_0000_01b3);
    }
}

impl PackId {
    /// Fingerprint the pack in `dir`.
    pub fn of(dir: &Path) -> Result<Self> {
        let meta_bytes = std::fs::read(dir.join("tidal.json")).context("read tidal.json")?;
        let meta = PackMeta::load(dir)?;
        let c = &meta.config;
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fnv(&mut h, &meta_bytes);
        let meta_fnv = format!("{h:016x}");
        let mut f = std::fs::File::open(dir.join("base.bin")).context("open base.bin")?;
        let len = f.metadata()?.len();
        const N: u64 = 64;
        const S: u64 = 65536;
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut buf = vec![0u8; S as usize];
        for i in 0..N {
            let off = len.saturating_sub(S) * i / (N - 1);
            let n = S.min(len - off) as usize;
            f.seek(SeekFrom::Start(off))?;
            f.read_exact(&mut buf[..n]).context("read base.bin")?;
            fnv(&mut h, &buf[..n]);
        }
        Ok(Self {
            meta_fnv,
            base_len: len,
            base_fnv: format!("{h:016x}"),
            shape: [c.layers, c.experts, c.hidden, c.inter],
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Section {
    name: String,
    offset: u64,
    len: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Header {
    format: String,
    version: u32,
    pack: PackId,
    provenance: serde_json::Value,
    sections: Vec<Section>,
}

/// Sparse corrections of one matrix kind across all experts (CSR by expert).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sparse {
    /// `layers * experts + 1` entry offsets.
    pub offsets: Vec<u32>,
    /// `row * cols + col` per correction.
    pub index: Vec<u32>,
    /// Correction values.
    pub delta: Vec<f16>,
}

/// A loaded overlay.
#[derive(Clone, Debug, PartialEq)]
pub struct Overlay {
    /// The pack it was fitted on.
    pub pack: PackId,
    /// Where it came from (free-form JSON written by the builder).
    pub provenance: serde_json::Value,
    /// Per-expert output gain, layer-major, if present.
    pub gain: Option<Vec<f32>>,
    /// Sparse corrections for gate, up and down, where present.
    pub sparse: [Option<Sparse>; 3],
    experts: usize,
}

/// The repair of one expert, borrowed from an [`Overlay`].
#[derive(Clone, Copy, Debug)]
pub struct Patch<'a> {
    /// Output gain (1 = none).
    pub gain: f32,
    /// (index, delta) slices for gate, up, down.
    pub sparse: [(&'a [u32], &'a [f16]); 3],
}

impl Patch<'_> {
    /// Add the corrections of matrix `k` (`[rows, cols]`) for `m` input rows `x` (`[m, cols]`)
    /// to `out` (`[m, rows]`).
    pub fn apply(&self, k: usize, x: &[f32], m: usize, cols: usize, rows: usize, out: &mut [f32]) {
        let (idx, d) = self.sparse[k];
        for (&i, &v) in idx.iter().zip(d) {
            let (r, c) = (i as usize / cols, i as usize % cols);
            let v = v.to_f32();
            for t in 0..m {
                out[t * rows + r] += v * x[t * cols + c];
            }
        }
    }
}

fn mat_shape(c: &ModelConfig, k: usize) -> (usize, usize) {
    if k == 2 {
        (c.hidden, c.inter)
    } else {
        (c.inter, c.hidden)
    }
}

impl Overlay {
    /// An empty overlay for a pack (no gains, no corrections).
    pub fn empty(pack: PackId) -> Self {
        let experts = pack.shape[1];
        Self {
            pack,
            provenance: serde_json::Value::Null,
            gain: None,
            sparse: [None, None, None],
            experts,
        }
    }

    /// The repair of expert `e` in layer `l`.
    pub fn patch(&self, l: usize, e: usize) -> Patch<'_> {
        let k = l * self.experts + e;
        fn sp(s: &Option<Sparse>, k: usize) -> (&[u32], &[f16]) {
            match s {
                Some(s) => {
                    let (a, b) = (s.offsets[k] as usize, s.offsets[k + 1] as usize);
                    (&s.index[a..b], &s.delta[a..b])
                }
                None => (&[], &[]),
            }
        }
        Patch {
            gain: self.gain.as_ref().map_or(1.0, |g| g[k]),
            sparse: [
                sp(&self.sparse[0], k),
                sp(&self.sparse[1], k),
                sp(&self.sparse[2], k),
            ],
        }
    }

    /// RAM the overlay takes (what a fixed memory budget has to charge it).
    pub fn bytes(&self) -> usize {
        let g = self.gain.as_ref().map_or(0, |g| g.len() * 4);
        let s: usize = self
            .sparse
            .iter()
            .flatten()
            .map(|s| s.offsets.len() * 4 + s.index.len() * 6)
            .sum();
        g + s
    }

    /// Number of sparse corrections per matrix kind.
    pub fn corrections(&self) -> [usize; 3] {
        let n = |s: &Option<Sparse>| s.as_ref().map_or(0, |s| s.index.len());
        [n(&self.sparse[0]), n(&self.sparse[1]), n(&self.sparse[2])]
    }

    /// Serialise to the `overlay.bin` layout.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut parts: Vec<(String, Vec<u8>)> = Vec::new();
        if let Some(g) = &self.gain {
            parts.push((
                "gain".into(),
                g.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ));
        }
        for (k, s) in self.sparse.iter().enumerate() {
            if let Some(s) = s {
                let m = MATS[k];
                let u32s = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
                parts.push((format!("sparse.{m}.offsets"), u32s(&s.offsets)));
                parts.push((format!("sparse.{m}.index"), u32s(&s.index)));
                parts.push((
                    format!("sparse.{m}.delta"),
                    s.delta.iter().flat_map(|x| x.to_le_bytes()).collect(),
                ));
            }
        }
        // the header holds the section offsets, which depend on the header's own length: lay
        // out with a guess, then repeat until the length is stable
        let mut hlen = 0usize;
        loop {
            let mut off = (16 + hlen).next_multiple_of(8) as u64;
            let sections: Vec<Section> = parts
                .iter()
                .map(|(n, b)| {
                    let s = Section {
                        name: n.clone(),
                        offset: off,
                        len: b.len() as u64,
                    };
                    off = (off + b.len() as u64).next_multiple_of(8);
                    s
                })
                .collect();
            let h = Header {
                format: "tidal-overlay".into(),
                version: VERSION,
                pack: self.pack.clone(),
                provenance: self.provenance.clone(),
                sections,
            };
            let hj = serde_json::to_vec(&h).expect("header serialises");
            if hj.len() != hlen {
                hlen = hj.len();
                continue;
            }
            let mut out = Vec::new();
            out.extend_from_slice(MAGIC);
            out.extend_from_slice(&VERSION.to_le_bytes());
            out.extend_from_slice(&(hlen as u32).to_le_bytes());
            out.extend_from_slice(&hj);
            for (s, (_, b)) in h.sections.iter().zip(&parts) {
                out.resize(s.offset as usize, 0);
                out.extend_from_slice(b);
            }
            return out;
        }
    }

    /// Parse and validate an overlay for a model with this config. Does not check which pack it
    /// belongs to; see [`Overlay::load`].
    pub fn from_bytes(b: &[u8], cfg: &ModelConfig) -> Result<Self> {
        ensure!(b.len() >= 16 && &b[..8] == MAGIC, "not a Tidal overlay");
        let ver = u32::from_le_bytes(b[8..12].try_into().unwrap());
        ensure!(
            ver == VERSION,
            "overlay format version {ver}, this build reads {VERSION}"
        );
        let hlen = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
        ensure!(16 + hlen <= b.len(), "overlay header is cut off");
        let h: Header = serde_json::from_slice(&b[16..16 + hlen]).context("overlay header")?;
        ensure!(
            h.format == "tidal-overlay" && h.version == VERSION,
            "overlay header format"
        );
        let shape = [cfg.layers, cfg.experts, cfg.hidden, cfg.inter];
        ensure!(
            h.pack.shape == shape,
            "overlay is for model shape {:?}, the pack has {shape:?}",
            h.pack.shape
        );
        let n = cfg.layers * cfg.experts;
        let mut gain = None;
        let mut raw: [[Option<&[u8]>; 3]; 3] = [[None; 3]; 3];
        for s in &h.sections {
            let (o, l) = (s.offset as usize, s.len as usize);
            let data = o
                .checked_add(l)
                .filter(|&end| end <= b.len() && o >= 16 + hlen)
                .map(|end| &b[o..end])
                .with_context(|| format!("overlay section {} is outside the file", s.name))?;
            if s.name == "gain" {
                ensure!(l == n * 4, "overlay gain section has the wrong size");
                let g: Vec<f32> = data
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                ensure!(
                    g.iter().all(|v| v.is_finite() && *v > 0.0),
                    "overlay gain is not a positive finite number"
                );
                gain = Some(g);
                continue;
            }
            let mut it = s.name.split('.');
            let (kind, mat, part) = (it.next(), it.next(), it.next());
            let k = MATS.iter().position(|m| Some(*m) == mat);
            let p = ["offsets", "index", "delta"]
                .iter()
                .position(|x| Some(*x) == part);
            match (kind, k, p, it.next()) {
                (Some("sparse"), Some(k), Some(p), None) if raw[k][p].is_none() => {
                    raw[k][p] = Some(data)
                }
                _ => bail!("overlay section {:?} is unknown to this build", s.name),
            }
        }
        let mut sparse: [Option<Sparse>; 3] = [None, None, None];
        for k in 0..3 {
            let [o, i, d] = raw[k];
            if o.is_none() && i.is_none() && d.is_none() {
                continue;
            }
            let (o, i, d) = (
                o.context("overlay sparse offsets missing")?,
                i.context("overlay sparse index missing")?,
                d.context("overlay sparse delta missing")?,
            );
            ensure!(o.len() == (n + 1) * 4, "overlay sparse offsets size");
            let u32s = |b: &[u8]| -> Vec<u32> {
                b.chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            };
            let offsets = u32s(o);
            let index = u32s(i);
            ensure!(
                i.len() % 4 == 0 && d.len() == index.len() * 2,
                "overlay sparse sizes"
            );
            let delta: Vec<f16> = d
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]))
                .collect();
            ensure!(
                offsets[0] == 0
                    && offsets.windows(2).all(|w| w[0] <= w[1])
                    && offsets[n] as usize == index.len(),
                "overlay sparse offsets are not increasing"
            );
            let (r, c) = mat_shape(cfg, k);
            ensure!(
                index.iter().all(|&x| (x as usize) < r * c),
                "overlay sparse index out of range"
            );
            ensure!(
                delta.iter().all(|v| v.is_finite()),
                "overlay sparse delta is not finite"
            );
            sparse[k] = Some(Sparse {
                offsets,
                index,
                delta,
            });
        }
        Ok(Self {
            pack: h.pack,
            provenance: h.provenance,
            gain,
            sparse,
            experts: cfg.experts,
        })
    }

    /// Read an overlay and check that it belongs to the pack in `dir`.
    pub fn load(path: &Path, dir: &Path, cfg: &ModelConfig) -> Result<Self> {
        let b = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let o = Self::from_bytes(&b, cfg).with_context(|| format!("{}", path.display()))?;
        let id = PackId::of(dir)?;
        ensure!(
            o.pack == id,
            "{} was fitted on another pack (or this pack was rebuilt): its fingerprint {:?} does \
             not match {:?}; rebuild it with `tidal overlay build`",
            path.display(),
            o.pack,
            id
        );
        Ok(o)
    }
}

/// Per-expert calibration sums, filled while the model runs exact (`--mode full`) with
/// calibration on (see `Model::calib`).
#[derive(Clone, Debug, Default)]
pub struct ExpertCalib {
    /// gate^2-weighted sum of squared inputs per column: hidden (gate, up) then inter (down)
    pub sx2: Vec<f64>,
    /// gate^2-weighted sums for the gain fit: sum <y_base, y_exact>, sum <y_base, y_base>
    pub dot: f64,
    /// See `dot`.
    pub nrm: f64,
    /// Routed token uses.
    pub uses: u64,
    /// Sum of gate^2 over uses.
    pub g2: f64,
    /// gate^2 mass of uses that ran on the base plane (cache misses) and refined (hits), from a
    /// Tidal-mode trace (`miss_trace`)
    pub miss_g2: f64,
    /// See `miss_g2`.
    pub hit_g2: f64,
}

impl ExpertCalib {
    /// Accumulate one expert run: inputs `x` (`[m, hidden]`), exact hidden activations `a`
    /// (`[m, inter]`), base and exact outputs, gate weights.
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &mut self,
        cfg: &ModelConfig,
        x: &[f32],
        a: &[f32],
        yb: &[f32],
        yq: &[f32],
        gates: &[f32],
    ) {
        let (h, i) = (cfg.hidden, cfg.inter);
        if self.sx2.is_empty() {
            self.sx2 = vec![0.0; h + i];
        }
        for (t, &g) in gates.iter().enumerate() {
            let w = (g as f64) * (g as f64);
            for (s, v) in self.sx2[..h].iter_mut().zip(&x[t * h..(t + 1) * h]) {
                *s += w * (*v as f64) * (*v as f64);
            }
            for (s, v) in self.sx2[h..].iter_mut().zip(&a[t * i..(t + 1) * i]) {
                *s += w * (*v as f64) * (*v as f64);
            }
            let (b, q) = (&yb[t * h..(t + 1) * h], &yq[t * h..(t + 1) * h]);
            self.dot += w * b
                .iter()
                .zip(q)
                .map(|(u, v)| (*u as f64) * (*v as f64))
                .sum::<f64>();
            self.nrm += w * b.iter().map(|u| (*u as f64).powi(2)).sum::<f64>();
            self.uses += 1;
            self.g2 += w;
        }
    }

    /// Record a Tidal-mode run of `gates` uses: on the base plane (`hit` false) or refined.
    pub fn add_trace(&mut self, gates: &[f32], hit: bool) {
        let w: f64 = gates.iter().map(|g| (*g as f64).powi(2)).sum();
        if hit {
            self.hit_g2 += w;
        } else {
            self.miss_g2 += w;
        }
    }

    /// Least-squares output gain, clamped to [0.5, 2] (1 if the expert was never used).
    pub fn gain(&self) -> f32 {
        if self.nrm > 0.0 {
            (self.dot / self.nrm).clamp(0.5, 2.0) as f32
        } else {
            1.0
        }
    }
}

/// How sparse corrections are chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Select {
    /// Largest `delta^2 x S[col]` across all experts (activation-aware).
    Activation,
    /// Largest `delta^2` (weight error only, no activations).
    Magnitude,
    /// Uniformly random positions, as many per expert as `Activation` would pick (control).
    Random,
}

/// Choose `n` sparse corrections of matrix `k` across all experts. `base(l, e)` and `low(l, e)`
/// return an expert's planes; `calib` holds the calibration sums (empty entries for unused
/// experts). Returns the CSR structure.
#[allow(clippy::too_many_arguments)]
pub fn select_sparse(
    cfg: &ModelConfig,
    k: usize,
    n: usize,
    select: Select,
    calib: &[ExpertCalib],
    planes: &(dyn Fn(usize, usize) -> (Vec<u8>, Vec<u8>) + Sync),
    seed: u64,
    miss: Option<&[f32]>,
) -> Sparse {
    use rayon::prelude::*;
    let (h, inter) = (cfg.hidden, cfg.inter);
    let (rows, cols) = mat_shape(cfg, k);
    let ne = cfg.layers * cfg.experts;
    let (bo, lo) = PackMeta::expert_offsets(cfg);
    let (bpr, lpr) = (quant::base_bytes(1, cols), quant::low_bytes(1, cols));
    let col_s = |c: &ExpertCalib| -> Vec<f64> {
        if c.sx2.is_empty() {
            vec![0.0; cols]
        } else if k == 2 {
            c.sx2[h..h + inter].to_vec()
        } else {
            c.sx2[..h].to_vec()
        }
    };
    // per expert: keep the best `cap` candidates (4x the mean share), then select globally
    let cap = (4 * n / ne.max(1)).clamp(16, rows * cols);
    let cand: Vec<Vec<(f32, u32, f16)>> = (0..ne)
        .into_par_iter()
        .map(|key| {
            let (l, e) = (key / cfg.experts, key % cfg.experts);
            let (base, low) = planes(l, e);
            let mut s = col_s(&calib[key]);
            if let Some(w) = miss {
                s.iter_mut().for_each(|v| *v *= w[key] as f64);
            }
            // scores and deltas of every weight, in buffers reused across experts (allocating
            // them per expert fragments the heap badly)
            thread_local! {
                static BUF: std::cell::RefCell<(Vec<f32>, Vec<f32>, Vec<f32>)> =
                    const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
            }
            BUF.with(|b| {
                let (score, delta, tmp) = &mut *b.borrow_mut();
                score.resize(rows * cols, 0.0);
                delta.resize(rows * cols, 0.0);
                let mut wb = vec![0f32; cols];
                let mut wq = vec![0f32; cols];
                for r in 0..rows {
                    let b = &base[bo[k] + r * bpr..bo[k] + (r + 1) * bpr];
                    let w = &low[lo[k] + r * lpr..lo[k] + (r + 1) * lpr];
                    quant::dequant_row_nested(b, None, &mut wb);
                    quant::dequant_row_nested(b, Some(w), &mut wq);
                    for c in 0..cols {
                        let d = wq[c] - wb[c];
                        delta[r * cols + c] = d;
                        score[r * cols + c] = match select {
                            Select::Activation => (d as f64).powi(2) * s[c],
                            Select::Magnitude | Select::Random => (d as f64).powi(2),
                        } as f32;
                    }
                }
                // this expert's `cap`-th best score, then everything at or above it
                tmp.clear();
                tmp.extend_from_slice(score);
                let thr = if cap < tmp.len() {
                    *tmp.select_nth_unstable_by(cap, |a, b| b.total_cmp(a)).1
                } else {
                    0.0
                };
                let mut v: Vec<(f32, u32, f16)> = Vec::with_capacity(cap + 1);
                for (i, (&sc, &d)) in score.iter().zip(delta.iter()).enumerate() {
                    if sc > 0.0 && sc >= thr && v.len() < cap {
                        v.push((sc, i as u32, f16::from_f32(d)));
                    }
                }
                v
            })
        })
        .collect();
    // global threshold: the n-th best score over every expert's candidates
    let mut all: Vec<f32> = cand.iter().flatten().map(|c| c.0).collect();
    let n = n.min(all.len());
    let thr = if n == 0 {
        f32::INFINITY
    } else {
        *all.select_nth_unstable_by(n - 1, |a, b| b.total_cmp(a)).1
    };
    let mut left = n;
    let mut per: Vec<Vec<(u32, f16)>> = cand
        .into_iter()
        .map(|v| {
            let mut v: Vec<_> = v.into_iter().filter(|c| c.0 >= thr).collect();
            v.sort_by(|a, b| b.0.total_cmp(&a.0));
            v.truncate(left);
            left -= v.len();
            v.into_iter().map(|c| (c.1, c.2)).collect()
        })
        .collect();
    if select == Select::Random {
        // same count per expert, random positions with their true corrections
        per = per
            .into_par_iter()
            .enumerate()
            .map(|(key, v)| {
                if v.is_empty() {
                    return v;
                }
                let (l, e) = (key / cfg.experts, key % cfg.experts);
                let (base, low) = planes(l, e);
                let mut rng = seed ^ (key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                let mut seen = std::collections::HashSet::new();
                let mut out = Vec::with_capacity(v.len());
                let (mut wb, mut wq) = (vec![0f32; cols], vec![0f32; cols]);
                while out.len() < v.len() {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let idx = (rng % (rows * cols) as u64) as usize;
                    if !seen.insert(idx) {
                        continue;
                    }
                    let (r, c) = (idx / cols, idx % cols);
                    let b = &base[bo[k] + r * bpr..bo[k] + (r + 1) * bpr];
                    let w = &low[lo[k] + r * lpr..lo[k] + (r + 1) * lpr];
                    quant::dequant_row_nested(b, None, &mut wb);
                    quant::dequant_row_nested(b, Some(w), &mut wq);
                    out.push((idx as u32, f16::from_f32(wq[c] - wb[c])));
                }
                out
            })
            .collect();
    }
    let mut offsets = Vec::with_capacity(ne + 1);
    let (mut index, mut delta) = (Vec::with_capacity(n), Vec::with_capacity(n));
    offsets.push(0u32);
    for mut v in per {
        v.sort_by_key(|c| c.0);
        for (i, d) in v {
            index.push(i);
            delta.push(d);
        }
        offsets.push(index.len() as u32);
    }
    Sparse {
        offsets,
        index,
        delta,
    }
}

/// What `tidal overlay build` fits.
#[derive(Clone, Debug)]
pub struct BuildOpts {
    /// RAM for sparse corrections (6 bytes each), split evenly over the chosen matrices.
    pub sparse_bytes: usize,
    /// Which matrices (gate, up, down) get sparse corrections.
    pub mats: [bool; 3],
    /// Fit per-expert output gains.
    pub gain: bool,
    /// How corrections are chosen.
    pub select: Select,
    /// Calibration window in tokens.
    pub ctx: usize,
    /// Seed for `Select::Random`.
    pub seed: u64,
    /// Per-expert share of gate^2 mass that ran on the base plane in a Tidal-mode trace
    /// ([`miss_trace`]); scores are multiplied by it, so corrections go to experts the cache
    /// misses. None: every expert counts as always missed.
    pub miss_weight: Option<Vec<f32>>,
}

/// Run the model in Tidal mode (`opts`, its cache as loaded) over `tokens`: each window of `ctx`
/// tokens prefills `prefix` tokens, then decodes the rest one token at a time. Returns per
/// expert the share of its gate^2 mass in decode that ran on the base plane (1 for experts never
/// used, which no correction will be chosen for anyway).
pub fn miss_trace(
    m: &mut crate::model::Model,
    tokens: &[u32],
    ctx: usize,
    prefix: usize,
    opts: &crate::model::RunOpts,
) -> Vec<f32> {
    let n = m.cfg.layers * m.cfg.experts;
    m.calib = Some((0..n).map(|_| Default::default()).collect());
    m.trace_only = true;
    for c in tokens.chunks(ctx.max(2)) {
        let p = prefix.clamp(1, c.len());
        let mut s = m.new_session(crate::kv::KvMode::Q4);
        m.trace_only = false;
        // prefill is not traced: decode is where misses run on base planes
        let calib = m.calib.take();
        m.forward(&mut s, &c[..p], opts, false);
        m.calib = calib;
        m.trace_only = true;
        for &t in &c[p..] {
            m.forward(&mut s, &[t], opts, false);
        }
    }
    m.trace_only = false;
    m.calib
        .take()
        .unwrap()
        .into_iter()
        .map(|c| {
            let c = c.into_inner();
            let t = c.miss_g2 + c.hit_g2;
            if t > 0.0 {
                (c.miss_g2 / t) as f32
            } else {
                1.0
            }
        })
        .collect()
}

/// Run the model exact (`--mode full`) over `tokens` in windows of `ctx`, collecting
/// calibration sums for every expert that is used.
pub fn calibrate(m: &mut crate::model::Model, tokens: &[u32], ctx: usize) -> Vec<ExpertCalib> {
    use crate::model::{Precision, RunOpts};
    let n = m.cfg.layers * m.cfg.experts;
    m.calib = Some((0..n).map(|_| Default::default()).collect());
    let opts = RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    };
    for c in tokens.chunks(ctx.max(1)) {
        let mut s = m.new_session(crate::kv::KvMode::Q4);
        m.forward(&mut s, c, &opts, false);
    }
    m.calib
        .take()
        .unwrap()
        .into_iter()
        .map(|c| c.into_inner())
        .collect()
}

/// Fit an overlay for the model's pack in `dir` on calibration `tokens`. `provenance` is
/// stored as given, with the method and parameters added. Leaves the result installed in
/// `m.overlay`.
pub fn build(
    m: &mut crate::model::Model,
    dir: &Path,
    tokens: &[u32],
    o: &BuildOpts,
    mut provenance: serde_json::Value,
) -> Result<Overlay> {
    ensure!(!tokens.is_empty(), "no calibration tokens");
    let cfg = m.cfg.clone();
    let meta = PackMeta::load(dir)?;
    let open = |f: &str| -> Result<memmap2::Mmap> {
        let file = std::fs::File::open(dir.join(f)).with_context(|| format!("open {f}"))?;
        // SAFETY: the pack files are read-only inputs; nothing in this process writes them
        unsafe { memmap2::Mmap::map(&file) }.with_context(|| format!("map {f}"))
    };
    // base planes are already in RAM in the store; low planes come from the file
    let lm = open("low.bin")?;
    let ne = cfg.layers * cfg.experts;
    ensure!(
        lm.len() >= (ne - 1) * meta.low_rec + meta.low_payload,
        "low.bin is shorter than tidal.json says"
    );
    m.overlay = None;
    let mut ov = Overlay::empty(PackId::of(dir)?);
    let kinds = o.mats.iter().filter(|b| **b).count();
    if o.sparse_bytes > 0 && kinds > 0 {
        let calib = calibrate(m, tokens, o.ctx);
        let store = &m.store;
        let planes = |l: usize, e: usize| -> (Vec<u8>, Vec<u8>) {
            let k = l * cfg.experts + e;
            (
                store.base(l, e).to_vec(),
                lm[k * meta.low_rec..k * meta.low_rec + meta.low_payload].to_vec(),
            )
        };
        let per = o.sparse_bytes / kinds;
        for k in (0..3).filter(|&k| o.mats[k]) {
            let fixed = (ne + 1) * 4;
            let n = per.saturating_sub(fixed) / 6;
            ov.sparse[k] = Some(select_sparse(
                &cfg,
                k,
                n,
                o.select,
                &calib,
                &planes,
                o.seed,
                o.miss_weight.as_deref(),
            ));
        }
    }
    if o.gain {
        // fit gains with the corrections in place
        m.overlay = Some(ov.clone());
        let calib = calibrate(m, tokens, o.ctx);
        ov.gain = Some(calib.iter().map(|c| c.gain()).collect());
    }
    if let serde_json::Value::Object(map) = &mut provenance {
        map.insert(
            "method".into(),
            serde_json::json!({
                "sparse_bytes": o.sparse_bytes,
                "sparse_mats": MATS.iter().zip(o.mats).filter(|p| p.1).map(|p| p.0).collect::<Vec<_>>(),
                "select": format!("{:?}", o.select),
                "gain": o.gain, "ctx": o.ctx, "seed": o.seed,
                "miss_weighted": o.miss_weight.is_some(),
                "target": "exact 4-bit weights of the pack (base + low planes)",
            }),
        );
    }
    ov.provenance = provenance;
    m.overlay = Some(ov.clone());
    Ok(ov)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> ModelConfig {
        ModelConfig::from_hf(&serde_json::json!({
            "model_type": "olmoe", "vocab_size": 50, "hidden_size": 128,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_experts": 3,
            "num_experts_per_tok": 2, "intermediate_size": 64, "eos_token_id": 3
        }))
        .unwrap()
    }

    fn sample(c: &ModelConfig) -> Overlay {
        let n = c.layers * c.experts;
        let mut o = Overlay::empty(PackId {
            meta_fnv: "a".into(),
            base_len: 10,
            base_fnv: "b".into(),
            shape: [c.layers, c.experts, c.hidden, c.inter],
        });
        o.provenance = serde_json::json!({"method": "test"});
        o.gain = Some((0..n).map(|i| 1.0 + i as f32 * 0.01).collect());
        let mut offsets = vec![0u32];
        let (mut index, mut delta) = (vec![], vec![]);
        for e in 0..n {
            for j in 0..e {
                index.push((j * 7) as u32);
                delta.push(f16::from_f32(0.5 - j as f32));
            }
            offsets.push(index.len() as u32);
        }
        o.sparse[0] = Some(Sparse {
            offsets,
            index,
            delta,
        });
        o
    }

    #[test]
    fn round_trip_and_validation() {
        let c = cfg();
        let o = sample(&c);
        let b = o.to_bytes();
        assert_eq!(b.len() % 2, 0);
        let p = Overlay::from_bytes(&b, &c).unwrap();
        assert_eq!(p, o);
        assert_eq!(p.corrections(), [15, 0, 0]);
        let pt = p.patch(1, 2);
        assert_eq!(pt.sparse[0].0.len(), 5);
        assert!((pt.gain - 1.05).abs() < 1e-6);
        // wrong shape, version, magic, cut file
        let mut c2 = c.clone();
        c2.experts = 4;
        assert!(Overlay::from_bytes(&b, &c2).is_err());
        let mut bad = b.clone();
        bad[8] = 9;
        assert!(Overlay::from_bytes(&bad, &c).is_err());
        bad = b.clone();
        bad[0] = b'X';
        assert!(Overlay::from_bytes(&bad, &c).is_err());
        assert!(Overlay::from_bytes(&b[..b.len() - 2], &c).is_err());
    }

    #[test]
    fn unknown_section_and_bad_values_are_errors() {
        let c = cfg();
        let o = sample(&c);
        let b = o.to_bytes();
        let s = String::from_utf8_lossy(&b).to_string();
        // rename a section to something this build does not know
        let renamed = s.replacen("sparse.gate.delta", "sparse.gate.dzlta", 1);
        assert_eq!(renamed.len(), s.len());
        assert!(Overlay::from_bytes(renamed.as_bytes(), &c).is_err());
        // an index past the matrix
        let mut o2 = o.clone();
        o2.sparse[0].as_mut().unwrap().index[0] = (c.inter * c.hidden) as u32;
        assert!(Overlay::from_bytes(&o2.to_bytes(), &c).is_err());
        // a zero gain
        let mut o3 = o.clone();
        o3.gain.as_mut().unwrap()[0] = 0.0;
        assert!(Overlay::from_bytes(&o3.to_bytes(), &c).is_err());
    }

    #[test]
    fn patch_adds_corrections() {
        let c = cfg();
        let o = sample(&c);
        let p = o.patch(0, 2); // index 0 (delta 0.5) and 7 (delta -0.5)
        let (rows, cols) = (c.inter, c.hidden);
        let x: Vec<f32> = (0..2 * cols).map(|i| i as f32).collect();
        let mut out = vec![0f32; 2 * rows];
        p.apply(0, &x, 2, cols, rows, &mut out);
        assert_eq!(out[0], 0.5 * 0.0 - 0.5 * 7.0);
        assert_eq!(out[rows], 0.5 * cols as f32 - 0.5 * (cols + 7) as f32);
        assert!(out[1..rows].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn gain_is_least_squares() {
        let c = cfg();
        let mut k = ExpertCalib::default();
        let x = vec![0.1f32; c.hidden];
        let a = vec![0.2f32; c.inter];
        let yb: Vec<f32> = (0..c.hidden).map(|i| i as f32).collect();
        let yq: Vec<f32> = yb.iter().map(|v| v * 1.25).collect();
        k.add(&c, &x, &a, &yb, &yq, &[0.5]);
        assert!((k.gain() - 1.25).abs() < 1e-6);
        assert_eq!(ExpertCalib::default().gain(), 1.0);
    }
}
