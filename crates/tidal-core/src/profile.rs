// SPDX-License-Identifier: AGPL-3.0-only
//! Per-expert error scores of a pack (`profile.bin`), written by `tidal profile` from the pack.
//!
//! From PagedMoE (Lin et al., arXiv 2611.03173, November 2026, sections 6.1 and 6.2; no code
//! released, written from the paper). Each expert is run on 10 Gaussian inputs `z`, once on its
//! base planes and once exact (both planes), and scored
//! `eps = (mean ||E_base(z) - E_exact(z)|| / ||z||)^2`. The decode policy then ranks a token's
//! routed experts by `gate^2 * eps` (PagedMoE's routing-weighted error surrogate) instead of by
//! gate weight alone. With two precision levels, PagedMoE's greedy marginal-gain allocation under
//! a fixed number of refinements reduces to refining the experts with the largest `gate^2 * eps`.
//!
//! File layout (little-endian): `TIDALPF1`, u32 layers, u32 experts, then `layers * experts` f32
//! scores, layer-major.

use crate::config::ModelConfig;
use crate::pack::PackMeta;
use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;
use std::io::Read;
use std::path::Path;

const MAGIC: &[u8; 8] = b"TIDALPF1";
/// File name inside a pack directory.
pub const FILE: &str = "profile.bin";

/// Error scores for every (layer, expert).
#[derive(Clone, Debug, PartialEq)]
pub struct Profile {
    layers: usize,
    experts: usize,
    score: Vec<f32>,
}

impl Profile {
    /// The error score of expert `e` in layer `l`.
    pub fn score(&self, l: usize, e: usize) -> f32 {
        self.score[l * self.experts + e]
    }

    /// All scores, layer-major.
    pub fn scores(&self) -> &[f32] {
        &self.score
    }

    /// Serialise to the `profile.bin` layout.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(16 + self.score.len() * 4);
        v.extend_from_slice(MAGIC);
        v.extend_from_slice(&(self.layers as u32).to_le_bytes());
        v.extend_from_slice(&(self.experts as u32).to_le_bytes());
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
        ensure!(
            b.len() == 16 + layers * experts * 4,
            "profile has the wrong size"
        );
        let score: Vec<f32> = b[16..]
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

/// Error score of one expert: run `samples` Gaussian inputs through its base planes and through
/// both planes, `eps = (mean ||y_base - y_exact|| / ||z||)^2`.
pub fn error_score(cfg: &ModelConfig, base: &[u8], low: &[u8], samples: usize, seed: u64) -> f32 {
    let h = cfg.hidden;
    let mut rng = seed | 1;
    let z: Vec<f32> = (0..samples * h).map(|_| gauss(&mut rng)).collect();
    let yb = crate::model::expert_ffn(cfg, base, None, &z, samples);
    let yf = crate::model::expert_ffn(cfg, base, Some(low), &z, samples);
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

/// Score every expert of the pack in `dir` (reads `base.bin` and `low.bin` once, a layer at a
/// time) and write `profile.bin` next to them. Returns the profile.
pub fn build(dir: &Path, samples: usize) -> Result<Profile> {
    let meta = PackMeta::load(dir)?;
    let cfg = &meta.config;
    if samples == 0 {
        bail!("--samples must be at least 1");
    }
    let mut bf = std::fs::File::open(dir.join("base.bin")).context("open base.bin")?;
    let mut lf = std::fs::File::open(dir.join("low.bin")).context("open low.bin")?;
    let mut score = Vec::with_capacity(cfg.layers * cfg.experts);
    for l in 0..cfg.layers {
        let mut base = vec![0u8; cfg.experts * meta.base_rec];
        let mut low = vec![0u8; cfg.experts * meta.low_rec];
        bf.read_exact(&mut base).context("read base.bin")?;
        lf.read_exact(&mut low).context("read low.bin")?;
        let per: Vec<f32> = (0..cfg.experts)
            .into_par_iter()
            .map(|e| {
                let b = &base[e * meta.base_rec..(e + 1) * meta.base_rec];
                let w = &low[e * meta.low_rec..e * meta.low_rec + meta.low_payload];
                let seed = 0x9E37_79B9_7F4A_7C15u64 ^ ((l * cfg.experts + e) as u64);
                error_score(cfg, b, w, samples, seed)
            })
            .collect();
        score.extend(per);
    }
    let p = Profile {
        layers: cfg.layers,
        experts: cfg.experts,
        score,
    };
    std::fs::write(dir.join(FILE), p.to_bytes()).context("write profile.bin")?;
    Ok(p)
}

/// Per-channel error weights of every expert (`chanerr.bin`), for the token-adaptive ranking
/// (`--refine-rank token`).
///
/// For an expert's gate and up matrices, `c_j = sum_i (w_exact[i, j] - w_base[i, j])^2` over both
/// matrices' rows is the squared error the missing low plane adds along input channel `j`. For an
/// input `x`, `sum_j c_j x_j^2` is then the expected squared error of `gate x` and `up x` on the
/// base planes (exact if the low-plane errors of different rows are uncorrelated). The stored
/// weights are `c_j` scaled to mean 1 per expert, so `r(x) = sum_j c_j x_j^2 / ||x||^2` is 1 for an
/// input spread evenly over channels (like `tidal profile`'s Gaussian inputs) and larger when `x`
/// puts its energy on the channels where this expert's base plane is worst. Decode ranks by
/// `gate^2 * eps * r(x)`. Builds on DP-LLM (per-input error estimates, dense models) and
/// adaptive mesh refinement's a-posteriori error indicators; uses the nested layout to make the
/// estimate exact per channel instead of sampled.
///
/// File layout (little-endian): `TIDALCE1`, u32 layers, u32 experts, u32 hidden, then
/// `layers * experts * hidden` f32 weights.
#[derive(Clone, Debug, PartialEq)]
pub struct ChanErr {
    experts: usize,
    hidden: usize,
    w: Vec<f32>,
}

const CE_MAGIC: &[u8; 8] = b"TIDALCE1";
/// File name of the per-channel weights inside a pack directory.
pub const CE_FILE: &str = "chanerr.bin";

impl ChanErr {
    /// `r(x)` for expert `e` of layer `l`: the input's error-weighted energy over its energy.
    pub fn ratio(&self, l: usize, e: usize, x: &[f32]) -> f32 {
        let o = (l * self.experts + e) * self.hidden;
        let c = &self.w[o..o + self.hidden];
        let (mut num, mut den) = (0f32, 0f32);
        for (cj, xj) in c.iter().zip(x) {
            let q = xj * xj;
            num += cj * q;
            den += q;
        }
        if den > 0.0 {
            num / den
        } else {
            1.0
        }
    }

    fn to_bytes(&self, layers: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(20 + self.w.len() * 4);
        v.extend_from_slice(CE_MAGIC);
        for d in [layers, self.experts, self.hidden] {
            v.extend_from_slice(&(d as u32).to_le_bytes());
        }
        for x in &self.w {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }

    fn parse(b: &[u8], cfg: &ModelConfig) -> Result<Self> {
        ensure!(b.len() >= 20 && &b[..8] == CE_MAGIC, "not a chanerr.bin file");
        let d = |i: usize| u32::from_le_bytes(b[8 + 4 * i..12 + 4 * i].try_into().unwrap()) as usize;
        let (l, e, h) = (d(0), d(1), d(2));
        ensure!(
            (l, e, h) == (cfg.layers, cfg.experts, cfg.hidden),
            "chanerr.bin is for {l} layers x {e} experts x {h} channels, the pack has {} x {} x {}",
            cfg.layers,
            cfg.experts,
            cfg.hidden
        );
        ensure!(b.len() == 20 + l * e * h * 4, "chanerr.bin has the wrong size");
        let w: Vec<f32> = b[20..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        ensure!(
            w.iter().all(|v| v.is_finite() && *v >= 0.0),
            "chanerr.bin has a negative or non-finite weight"
        );
        Ok(Self {
            experts: e,
            hidden: h,
            w,
        })
    }

    /// Read `chanerr.bin` from a pack directory; `Ok(None)` if the pack has none.
    pub fn load(dir: &Path, cfg: &ModelConfig) -> Result<Option<Self>> {
        let p = dir.join(CE_FILE);
        if !p.exists() {
            return Ok(None);
        }
        let b = std::fs::read(&p).with_context(|| format!("read {}", p.display()))?;
        Self::parse(&b, cfg)
            .with_context(|| format!("{}", p.display()))
            .map(Some)
    }
}

/// Per-channel error weights of one expert's gate and up matrices, scaled to mean 1.
pub fn channel_weights(cfg: &ModelConfig, base: &[u8], low: &[u8]) -> Vec<f32> {
    let (h, inter) = (cfg.hidden, cfg.inter);
    let (bo, lo) = PackMeta::expert_offsets(cfg);
    let (rb, rl) = (crate::quant::base_bytes(1, h), crate::quant::low_bytes(1, h));
    let mut c = vec![0f64; h];
    let (mut wb, mut wf) = (vec![0f32; h], vec![0f32; h]);
    for k in 0..2 {
        for i in 0..inter {
            let b = &base[bo[k] + i * rb..bo[k] + (i + 1) * rb];
            let w = &low[lo[k] + i * rl..lo[k] + (i + 1) * rl];
            crate::quant::dequant_row_nested(b, None, &mut wb);
            crate::quant::dequant_row_nested(b, Some(w), &mut wf);
            for j in 0..h {
                c[j] += ((wf[j] - wb[j]) as f64).powi(2);
            }
        }
    }
    let mean = c.iter().sum::<f64>() / h as f64;
    c.iter()
        .map(|v| if mean > 0.0 { (v / mean) as f32 } else { 1.0 })
        .collect()
}

/// Compute every expert's channel weights (reads `base.bin` and `low.bin` once) and write
/// `chanerr.bin` next to them.
pub fn build_channels(dir: &Path) -> Result<ChanErr> {
    let meta = PackMeta::load(dir)?;
    let cfg = &meta.config;
    let mut bf = std::fs::File::open(dir.join("base.bin")).context("open base.bin")?;
    let mut lf = std::fs::File::open(dir.join("low.bin")).context("open low.bin")?;
    let mut w = Vec::with_capacity(cfg.layers * cfg.experts * cfg.hidden);
    for _ in 0..cfg.layers {
        let mut base = vec![0u8; cfg.experts * meta.base_rec];
        let mut low = vec![0u8; cfg.experts * meta.low_rec];
        bf.read_exact(&mut base).context("read base.bin")?;
        lf.read_exact(&mut low).context("read low.bin")?;
        let per: Vec<Vec<f32>> = (0..cfg.experts)
            .into_par_iter()
            .map(|e| {
                let b = &base[e * meta.base_rec..(e + 1) * meta.base_rec];
                let l = &low[e * meta.low_rec..e * meta.low_rec + meta.low_payload];
                channel_weights(cfg, b, l)
            })
            .collect();
        for v in per {
            w.extend(v);
        }
    }
    let ce = ChanErr {
        experts: cfg.experts,
        hidden: cfg.hidden,
        w,
    };
    std::fs::write(dir.join(CE_FILE), ce.to_bytes(cfg.layers)).context("write chanerr.bin")?;
    Ok(ce)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_validation() {
        let p = Profile {
            layers: 2,
            experts: 3,
            score: (0..6).map(|i| i as f32 * 0.5).collect(),
        };
        let b = p.to_bytes();
        assert_eq!(Profile::parse(&b, 2, 3).unwrap(), p);
        assert_eq!(p.score(1, 2), 2.5);
        // wrong shape for the pack, wrong size, bad magic
        assert!(Profile::parse(&b, 2, 4).is_err());
        assert!(Profile::parse(&b[..b.len() - 1], 2, 3).is_err());
        let mut bad = b.clone();
        bad[0] = b'X';
        assert!(Profile::parse(&bad, 2, 3).is_err());
        // negative or NaN score
        for v in [-1f32, f32::NAN] {
            let mut neg = b.clone();
            let k = neg.len() - 4;
            neg[k..].copy_from_slice(&v.to_le_bytes());
            assert!(Profile::parse(&neg, 2, 3).is_err());
        }
    }

    #[test]
    fn gauss_is_standard_normal() {
        let mut s = 11u64;
        let v: Vec<f64> = (0..20000).map(|_| gauss(&mut s) as f64).collect();
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64;
        assert!(
            mean.abs() < 0.03 && (var - 1.0).abs() < 0.05,
            "{mean} {var}"
        );
    }
}
