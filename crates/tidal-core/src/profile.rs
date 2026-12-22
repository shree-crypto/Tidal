// SPDX-License-Identifier: AGPL-3.0-only
//! Per-expert profile of a pack (`profile.bin`), written by `tidal profile` from the pack alone.
//!
//! Two ideas from PagedMoE (Lin et al., arXiv 2611.03173, November 2026), whose code is not
//! released; both are written from the paper and adapted to Tidal's 2 + 2-bit planes:
//!
//! - **Base tables** (PagedMoE section 5.2, tree-codebook parent nodes). PagedMoE gives each
//!   inner node of its prefix tree the frequency-weighted mean of the leaves below it, so a
//!   truncated index reconstructs at the best value for the codes it stands for. Tidal's base
//!   plane is the first two bits of a 4-bit code, and without a profile it reconstructs at the
//!   midpoint `4*hi + 1.5`. Here each (expert, matrix) gets a 4-entry [`BaseLut`]: for high code
//!   `h`, the mean 4-bit code of the weights with that high code, weighted by the group scale
//!   squared (so it minimises the squared weight error, not the code error).
//! - **Error scores** (PagedMoE section 6.1). Each expert is run on 10 Gaussian inputs `z`, once
//!   on its base planes (with its tables) and once exact, and scored
//!   `eps = (mean ||E_base(z) - E_exact(z)|| / ||z||)^2`. The decode policy can then rank an
//!   expert's claim to a refinement by `gate^2 * eps` (PagedMoE section 6.2) instead of by gate
//!   weight alone. With two precision levels, PagedMoE's greedy marginal-gain allocation reduces
//!   to refining the experts with the largest `gate^2 * eps`.
//!
//! File layout (little-endian): `TIDALPF1`, u32 layers, u32 experts, then `layers * experts * 3`
//! tables of 4 bytes (gate, up, down), then `layers * experts` f32 scores.

use crate::config::ModelConfig;
use crate::pack::PackMeta;
use crate::quant::{self, BaseLut, BASE_GROUP, G, LOW_GROUP, LUT_MAX, MID_LUT};
use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;
use std::io::Read;
use std::path::Path;

const MAGIC: &[u8; 8] = b"TIDALPF1";
/// File name inside a pack directory.
pub const FILE: &str = "profile.bin";

/// Base tables and error scores for every (layer, expert).
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    layers: usize,
    experts: usize,
    lut: Vec<BaseLut>,
    score: Vec<f32>,
}

impl Profile {
    /// The base table of matrix `k` (0 gate, 1 up, 2 down) of expert `e` in layer `l`.
    pub fn lut(&self, l: usize, e: usize, k: usize) -> &BaseLut {
        &self.lut[(l * self.experts + e) * 3 + k]
    }
    /// The error score of expert `e` in layer `l`.
    pub fn score(&self, l: usize, e: usize) -> f32 {
        self.score[l * self.experts + e]
    }

    /// Serialise to the `profile.bin` layout.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(16 + self.lut.len() * 4 + self.score.len() * 4);
        v.extend_from_slice(MAGIC);
        v.extend_from_slice(&(self.layers as u32).to_le_bytes());
        v.extend_from_slice(&(self.experts as u32).to_le_bytes());
        for t in &self.lut {
            v.extend_from_slice(t);
        }
        for s in &self.score {
            v.extend_from_slice(&s.to_le_bytes());
        }
        v
    }

    /// Parse and validate a `profile.bin` for a model with this config.
    pub fn from_bytes(b: &[u8], cfg: &ModelConfig) -> Result<Self> {
        Self::parse(b, cfg.layers, cfg.experts)
    }

    fn parse(b: &[u8], want_layers: usize, want_experts: usize) -> Result<Self> {
        ensure!(b.len() >= 16 && &b[..8] == MAGIC, "not a Tidal profile");
        let layers = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        let experts = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
        ensure!(
            layers == want_layers && experts == want_experts,
            "profile is for {layers} layers x {experts} experts, the pack has {want_layers} x \
             {want_experts}"
        );
        let n = layers * experts;
        ensure!(b.len() == 16 + n * 12 + n * 4, "profile has the wrong size");
        let lut: Vec<BaseLut> = b[16..16 + n * 12]
            .chunks_exact(4)
            .map(|c| c.try_into().unwrap())
            .collect();
        ensure!(
            lut.iter().flatten().all(|&v| v <= LUT_MAX),
            "profile base table entry above {LUT_MAX}"
        );
        let score: Vec<f32> = b[16 + n * 12..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        ensure!(
            score.iter().all(|s| s.is_finite() && *s >= 0.0),
            "profile score is negative or not finite"
        );
        Ok(Self {
            layers,
            experts,
            lut,
            score,
        })
    }

    /// Read `profile.bin` from a pack directory; `Ok(None)` if the pack has none.
    pub fn load(dir: &Path, cfg: &ModelConfig) -> Result<Option<Self>> {
        let p = dir.join(FILE);
        if !p.exists() {
            return Ok(None);
        }
        let b = std::fs::read(&p).with_context(|| format!("read {}", p.display()))?;
        Self::from_bytes(&b, cfg)
            .with_context(|| format!("{}", p.display()))
            .map(Some)
    }
}

/// The base table of one nested matrix from its two planes: for each high code, the
/// scale^2-weighted mean 4-bit code, in quarter codes, rounded. High codes that never occur keep
/// the midpoint.
pub fn base_lut(base: &[u8], low: &[u8]) -> BaseLut {
    let groups = base.len() / BASE_GROUP;
    assert!(
        low.len() >= groups * LOW_GROUP,
        "low planes shorter than base planes"
    );
    let (mut num, mut den) = ([0f64; 4], [0f64; 4]);
    for g in 0..groups {
        let b = &base[g * BASE_GROUP..(g + 1) * BASE_GROUP];
        let s = half::f16::from_le_bytes([b[0], b[1]]).to_f32() as f64;
        let w = s * s;
        let l = &low[g * LOW_GROUP..(g + 1) * LOW_GROUP];
        for j in 0..16 {
            for sh in [0, 2, 4, 6] {
                let hi = ((b[4 + j] >> sh) & 3) as usize;
                let lo = ((l[j] >> sh) & 3) as f64;
                num[hi] += w * lo;
                den[hi] += w;
            }
        }
    }
    let mut t = MID_LUT;
    for h in 0..4 {
        if den[h] > 0.0 {
            let q = 4.0 * (4.0 * h as f64 + num[h] / den[h]);
            t[h] = q.round().clamp(0.0, LUT_MAX as f64) as u8;
        }
    }
    t
}

/// Error score of one expert: run `samples` Gaussian inputs through the base planes (with
/// `luts`) and through both planes, `eps = (mean ||y_base - y_exact|| / ||z||)^2`.
pub fn error_score(
    cfg: &ModelConfig,
    base: &[u8],
    low: &[u8],
    luts: [&BaseLut; 3],
    samples: usize,
    seed: u64,
) -> f32 {
    let h = cfg.hidden;
    let mut rng = seed | 1;
    let z: Vec<f32> = (0..samples * h).map(|_| gauss(&mut rng)).collect();
    let yb = crate::model::expert_ffn(cfg, base, None, luts, &z, samples);
    let yf = crate::model::expert_ffn(cfg, base, Some(low), luts, &z, samples);
    let mut acc = 0f64;
    for t in 0..samples {
        let r = t * h..(t + 1) * h;
        let dn: f64 = yb[r.clone()]
            .iter()
            .zip(&yf[r.clone()])
            .map(|(a, b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let zn: f64 = z[r].iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        acc += dn / zn.max(1e-12);
    }
    ((acc / samples as f64).powi(2)) as f32
}

/// Standard normal sample (xorshift64 + Box-Muller); deterministic for a seed.
fn gauss(s: &mut u64) -> f32 {
    let mut next = || {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let (u1, u2) = (next(), next());
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

/// Build the profile of the pack in `dir` (reads `base.bin` and `low.bin` once) and write
/// `profile.bin` next to them. Returns the profile.
pub fn build(dir: &Path, samples: usize) -> Result<Profile> {
    let meta = PackMeta::load(dir)?;
    let cfg = &meta.config;
    if samples == 0 {
        bail!("--samples must be at least 1");
    }
    let (bo, lo) = PackMeta::expert_offsets(cfg);
    let (h, i) = (cfg.hidden, cfg.inter);
    let sizes = [
        (quant::base_bytes(i, h), quant::low_bytes(i, h)),
        (quant::base_bytes(i, h), quant::low_bytes(i, h)),
        (quant::base_bytes(h, i), quant::low_bytes(h, i)),
    ];
    let mut bf = std::fs::File::open(dir.join("base.bin")).context("open base.bin")?;
    let mut lf = std::fs::File::open(dir.join("low.bin")).context("open low.bin")?;
    let mut lut = Vec::with_capacity(cfg.layers * cfg.experts * 3);
    let mut score = Vec::with_capacity(cfg.layers * cfg.experts);
    for l in 0..cfg.layers {
        let mut base = vec![0u8; cfg.experts * meta.base_rec];
        let mut low = vec![0u8; cfg.experts * meta.low_rec];
        bf.read_exact(&mut base).context("read base.bin")?;
        lf.read_exact(&mut low).context("read low.bin")?;
        let per: Vec<([BaseLut; 3], f32)> = (0..cfg.experts)
            .into_par_iter()
            .map(|e| {
                let b = &base[e * meta.base_rec..(e + 1) * meta.base_rec];
                let w = &low[e * meta.low_rec..e * meta.low_rec + meta.low_payload];
                let t: [BaseLut; 3] = std::array::from_fn(|k| {
                    base_lut(&b[bo[k]..bo[k] + sizes[k].0], &w[lo[k]..lo[k] + sizes[k].1])
                });
                let seed = 0x9E37_79B9_7F4A_7C15u64 ^ ((l * cfg.experts + e) as u64);
                let s = error_score(cfg, b, w, [&t[0], &t[1], &t[2]], samples, seed);
                (t, s)
            })
            .collect();
        for (t, s) in per {
            lut.extend_from_slice(&t);
            score.push(s);
        }
    }
    let p = Profile {
        layers: cfg.layers,
        experts: cfg.experts,
        lut,
        score,
    };
    std::fs::write(dir.join(FILE), p.to_bytes()).context("write profile.bin")?;
    Ok(p)
}

/// Mean squared base-plane weight error of one matrix with a table, relative to its 4-bit
/// weights (for reporting what the tables gain).
pub fn base_mse(base: &[u8], low: &[u8], lut: &BaseLut, cols: usize) -> f64 {
    let rows = base.len() / ((cols / G) * BASE_GROUP);
    let (bpr, lpr) = ((cols / G) * BASE_GROUP, (cols / G) * LOW_GROUP);
    let (mut a, mut b) = (vec![0f32; cols], vec![0f32; cols]);
    let mut e = 0f64;
    for r in 0..rows {
        let br = &base[r * bpr..(r + 1) * bpr];
        let lr = &low[r * lpr..(r + 1) * lpr];
        quant::dequant_row_nested_lut(br, None, lut, &mut a);
        quant::dequant_row_nested(br, Some(lr), &mut b);
        e += a
            .iter()
            .zip(&b)
            .map(|(x, y)| ((x - y) as f64).powi(2))
            .sum::<f64>();
    }
    e / (rows * cols) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_validation() {
        let (layers, experts) = (2, 3);
        let n = layers * experts;
        let p = Profile {
            layers,
            experts,
            lut: vec![[7, 23, 37, 52]; n * 3],
            score: (0..n).map(|i| i as f32 * 0.5).collect(),
        };
        let b = p.to_bytes();
        assert_eq!(Profile::parse(&b, 2, 3).unwrap(), p);
        assert_eq!(p.score(1, 2), 2.5);
        // entry too large
        let mut bad = b.clone();
        bad[16] = LUT_MAX + 1;
        assert!(Profile::parse(&bad, 2, 3).is_err());
        // wrong shape for the pack, wrong size
        assert!(Profile::parse(&b, 2, 4).is_err());
        assert!(Profile::parse(&b[..b.len() - 1], 2, 3).is_err());
        // negative score
        let mut neg = b.clone();
        let k = neg.len() - 4;
        neg[k..].copy_from_slice(&(-1f32).to_le_bytes());
        assert!(Profile::parse(&neg, 2, 3).is_err());
    }

    #[test]
    fn base_lut_is_the_weighted_mean_code_and_lowers_the_error() {
        // weights skewed inside each high-code bucket: the table must move off the midpoint
        // and lower the base error against the 4-bit weights
        let cols = 256;
        let rows = 8;
        let mut rng = 7u64;
        let w: Vec<f32> = (0..rows * cols).map(|_| gauss(&mut rng)).collect();
        let (b, l) = quant::quantize_matrix_nested(&w, rows, cols);
        let t = base_lut(&b, &l);
        assert!(t.iter().all(|&v| v <= LUT_MAX));
        // a Gaussian group's outer buckets lean towards the centre
        assert!(t[0] > MID_LUT[0] && t[3] < MID_LUT[3], "{t:?}");
        let e_mid = base_mse(&b, &l, &MID_LUT, cols);
        let e_lut = base_mse(&b, &l, &t, cols);
        assert!(e_lut < e_mid, "{e_lut} vs {e_mid}");
    }

    #[test]
    fn midpoint_table_matches_the_old_reconstruction() {
        let cols = 128;
        let mut rng = 3u64;
        let w: Vec<f32> = (0..cols).map(|_| gauss(&mut rng)).collect();
        let (b, _) = quant::quantize_matrix_nested(&w, 1, cols);
        let mut a = vec![0f32; cols];
        let mut c = vec![0f32; cols];
        quant::dequant_row_nested(&b, None, &mut a);
        quant::dequant_row_nested_lut(&b, None, &MID_LUT, &mut c);
        assert_eq!(a, c);
    }
}
