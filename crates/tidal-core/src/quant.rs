// SPDX-License-Identifier: AGPL-3.0-only
//! Weight formats and matrix-vector kernels.
//!
//! Nested 4-bit expert format (Tidal). Each row is cut into groups of 64 weights. A group stores an
//! asymmetric 4-bit code q in 0..=15 with w ~= min + q * scale. The code is split into two planes:
//!   * base plane  (kept in RAM):  f16 scale, f16 min, 16 bytes holding hi = q >> 2   -> 2.5 bits/weight
//!   * low plane   (kept on SSD):  16 bytes holding lo = q & 3                       -> 2.0 bits/weight
//!
//! With only the base plane the weight is reconstructed at the midpoint of its 4 possible codes,
//! w ~= min + (4*hi + 1.5) * scale. With both planes it is the exact 4-bit value.
//!
//! Inside a 16-byte plane, byte j holds the codes of elements j, j+16, j+32, j+48 at bit offsets
//! 0, 2, 4, 6. This makes the AVX2 unpack two shifts and a mask.
//!
//! Dense weights are stored as bf16 (exact, for parity), Q8 (f16 scale + 64 x i8 per group of 64),
//! nested 4-bit with both planes in RAM, or ggml blocks (see [`Dense`]). Activations for the
//! integer kernels are quantised per group of 64 to i8.

use crate::pool::for_chunks;
use half::f16;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use std::sync::OnceLock;

/// Weights per quantisation group (all Tidal formats).
pub const G: usize = 64;
/// Bytes per group in a base plane: f16 scale, f16 min, 16 bytes of 2-bit high codes.
pub const BASE_GROUP: usize = 20;
/// Bytes per group in a low plane: 16 bytes of 2-bit low codes.
pub const LOW_GROUP: usize = 16;
/// Bytes per group of Q8 dense weights: f16 scale and 64 x i8.
pub const Q8_GROUP: usize = 66;

/// Bytes of the base planes of a `[rows, cols]` matrix.
///
/// ```
/// use tidal_core::quant::{base_bytes, low_bytes};
/// // 2 rows x 128 columns = 4 groups: 20 bytes each in the base plane, 16 in the low plane
/// assert_eq!(base_bytes(2, 128), 80);
/// assert_eq!(low_bytes(2, 128), 64);
/// ```
pub fn base_bytes(rows: usize, cols: usize) -> usize {
    rows * (cols / G) * BASE_GROUP
}
/// Bytes of the low planes of a [rows, cols] matrix.
pub fn low_bytes(rows: usize, cols: usize) -> usize {
    rows * (cols / G) * LOW_GROUP
}
/// Bytes of a [rows, cols] matrix in Q8.
pub fn q8_bytes(rows: usize, cols: usize) -> usize {
    rows * (cols / G) * Q8_GROUP
}

/// Pack 64 two-bit codes into 16 bytes in the interleaved layout described above.
#[inline]
fn pack_codes(codes: &[u8; G], out: &mut [u8]) {
    for j in 0..16 {
        out[j] = (codes[j] & 3)
            | ((codes[j + 16] & 3) << 2)
            | ((codes[j + 32] & 3) << 4)
            | ((codes[j + 48] & 3) << 6);
    }
}
#[inline]
fn unpack_codes(p: &[u8]) -> [u8; G] {
    let mut c = [0u8; G];
    for j in 0..16 {
        let b = p[j];
        c[j] = b & 3;
        c[j + 16] = (b >> 2) & 3;
        c[j + 32] = (b >> 4) & 3;
        c[j + 48] = (b >> 6) & 3;
    }
    c
}

/// The scale and min a group is quantised with (after rounding to f16), and its 4-bit codes.
/// Rounding is floor(x + 0.5) in f32, so a numpy reference can reproduce it bit for bit.
pub fn quantize_group4(w: &[f32]) -> (f16, f16, [u8; G]) {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &x in w {
        mn = mn.min(x);
        mx = mx.max(x);
    }
    let s16 = f16::from_f32((mx - mn) / 15.0);
    let m16 = f16::from_f32(mn);
    let s = s16.to_f32();
    let m = m16.to_f32();
    let mut codes = [0u8; G];
    if s > 0.0 {
        for (i, &x) in w.iter().enumerate() {
            let q = ((x - m) / s + 0.5).floor();
            codes[i] = q.clamp(0.0, 15.0) as u8;
        }
    }
    (s16, m16, codes)
}

/// How group scales are chosen when packing.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize, Default)]
pub enum QuantMethod {
    /// min/max round-to-nearest (the reference format the parity tools reproduce)
    #[default]
    Rtn,
    /// search scale and min for the lowest weighted error of the 4-bit AND 2-bit-base
    /// reconstructions together (idea from llama.cpp k-quants and importance-matrix quants)
    Search,
}

/// 4-bit codes for a group under a given scale and min.
fn codes_for(w: &[f32], s: f32, m: f32) -> [u8; G] {
    let mut c = [0u8; G];
    if s > 0.0 {
        let inv = 1.0 / s;
        for (i, &x) in w.iter().enumerate() {
            c[i] = ((x - m) * inv + 0.5).floor().clamp(0.0, 15.0) as u8;
        }
    }
    c
}

/// Weighted error of the full (4-bit) and base (2-bit midpoint) reconstructions.
fn nested_err(w: &[f32], imp: &[f32], s: f32, m: f32, c: &[u8; G], alpha: f32) -> f32 {
    let (mut ef, mut eb) = (0f32, 0f32);
    for i in 0..G {
        let q = c[i];
        let df = w[i] - (m + q as f32 * s);
        let db = w[i] - (m + (4.0 * (q >> 2) as f32 + 1.5) * s);
        ef += imp[i] * df * df;
        eb += imp[i] * db * db;
    }
    alpha * ef + (1.0 - alpha) * eb
}

/// Like `quantize_group4`, but searches the clipping range and refits scale and min by
/// weighted least squares. `imp` holds per-weight importance (for example mean x^2 of the
/// input column from a calibration run); `alpha` weighs the 4-bit error against the base error.
pub fn quantize_group4_search(w: &[f32], imp: Option<&[f32]>, alpha: f32) -> (f16, f16, [u8; G]) {
    // Without calibration data, weigh each weight as llama.cpp's k-quants do
    // (make_qkx2_quants for Q4_K: rms of the group + |w|), so the clipping search does not
    // trade away large weights, which matter most, for a lower plain squared error.
    let mut own = [0f32; G];
    let imp = match imp {
        Some(v) => v,
        None => {
            let rms = (w.iter().map(|x| x * x).sum::<f32>() / G as f32).sqrt();
            for (o, x) in own.iter_mut().zip(w) {
                *o = rms + x.abs();
            }
            &own
        }
    };
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &x in w {
        mn = mn.min(x);
        mx = mx.max(x);
    }
    let r = mx - mn;
    if r <= 0.0 {
        return quantize_group4(w);
    }
    let mut best = (f32::INFINITY, f16::ZERO, f16::ZERO, [0u8; G]);
    let grid = [0.0f32, 0.03, 0.06, 0.1, 0.15];
    for &a in &grid {
        for &b in &grid {
            let (lo, hi) = (mn + a * r, mx - b * r);
            if hi <= lo {
                continue;
            }
            let mut s = (hi - lo) / 15.0;
            let mut m = lo;
            // one refit: weighted least squares of w ~ m + q*s for the chosen codes
            let c = codes_for(w, s, m);
            let (mut sw, mut sq, mut sqq, mut sx, mut sqx) = (0f32, 0f32, 0f32, 0f32, 0f32);
            for i in 0..G {
                let (wi, q, x) = (imp[i], c[i] as f32, w[i]);
                sw += wi;
                sq += wi * q;
                sqq += wi * q * q;
                sx += wi * x;
                sqx += wi * q * x;
            }
            let det = sw * sqq - sq * sq;
            if det > 1e-12 {
                let s2 = (sw * sqx - sq * sx) / det;
                let m2 = (sx - s2 * sq) / sw;
                if s2 > 0.0 {
                    s = s2;
                    m = m2;
                }
            }
            for _ in 0..2 {
                let s16 = f16::from_f32(s);
                let m16 = f16::from_f32(m);
                let (sf, mf) = (s16.to_f32(), m16.to_f32());
                let c = codes_for(w, sf, mf);
                let e = nested_err(w, imp, sf, mf, &c, alpha);
                if e < best.0 {
                    best = (e, s16, m16, c);
                }
                // second pass: the un-refit range itself
                s = (hi - lo) / 15.0;
                m = lo;
            }
        }
    }
    (best.1, best.2, best.3)
}

/// Quantise one row (len multiple of 64) into its base and low planes.
pub fn quantize_row_nested(w: &[f32], base: &mut [u8], low: &mut [u8]) {
    quantize_row_nested_with(w, base, low, QuantMethod::Rtn, None, 0.5)
}

/// Quantise one row with a chosen method; `imp` (per weight of the row) is used by `Search`.
pub fn quantize_row_nested_with(
    w: &[f32],
    base: &mut [u8],
    low: &mut [u8],
    method: QuantMethod,
    imp: Option<&[f32]>,
    alpha: f32,
) {
    let groups = w.len() / G;
    assert_eq!(base.len(), groups * BASE_GROUP);
    assert_eq!(low.len(), groups * LOW_GROUP);
    for g in 0..groups {
        let wg = &w[g * G..(g + 1) * G];
        let (s, m, codes) = match method {
            QuantMethod::Rtn => quantize_group4(wg),
            QuantMethod::Search => {
                quantize_group4_search(wg, imp.map(|v| &v[g * G..(g + 1) * G]), alpha)
            }
        };
        let b = &mut base[g * BASE_GROUP..(g + 1) * BASE_GROUP];
        b[0..2].copy_from_slice(&s.to_le_bytes());
        b[2..4].copy_from_slice(&m.to_le_bytes());
        let mut hi = [0u8; G];
        let mut lo = [0u8; G];
        for i in 0..G {
            hi[i] = codes[i] >> 2;
            lo[i] = codes[i] & 3;
        }
        pack_codes(&hi, &mut b[4..20]);
        pack_codes(&lo, &mut low[g * LOW_GROUP..(g + 1) * LOW_GROUP]);
    }
}

/// Quantise a whole matrix [rows, cols] (row-major f32) into base and low planes.
pub fn quantize_matrix_nested(w: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    quantize_matrix_nested_with(w, rows, cols, QuantMethod::Rtn, None, 0.5)
}

/// `imp`, if given, holds one importance value per input column (length `cols`).
pub fn quantize_matrix_nested_with(
    w: &[f32],
    rows: usize,
    cols: usize,
    method: QuantMethod,
    imp: Option<&[f32]>,
    alpha: f32,
) -> (Vec<u8>, Vec<u8>) {
    let mut base = vec![0u8; base_bytes(rows, cols)];
    let mut low = vec![0u8; low_bytes(rows, cols)];
    let bpr = (cols / G) * BASE_GROUP;
    let lpr = (cols / G) * LOW_GROUP;
    base.par_chunks_mut(bpr)
        .zip(low.par_chunks_mut(lpr))
        .enumerate()
        .for_each(|(r, (b, l))| {
            quantize_row_nested_with(&w[r * cols..(r + 1) * cols], b, l, method, imp, alpha);
        });
    (base, low)
}

/// Dequantise a nested row. `low = None` gives the base-plane (midpoint) reconstruction.
pub fn dequant_row_nested(base: &[u8], low: Option<&[u8]>, out: &mut [f32]) {
    let groups = out.len() / G;
    for g in 0..groups {
        let b = &base[g * BASE_GROUP..(g + 1) * BASE_GROUP];
        let s = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let m = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let hi = unpack_codes(&b[4..20]);
        match low {
            Some(l) => {
                let lo = unpack_codes(&l[g * LOW_GROUP..(g + 1) * LOW_GROUP]);
                for i in 0..G {
                    out[g * G + i] = m + (4 * hi[i] + lo[i]) as f32 * s;
                }
            }
            None => {
                for i in 0..G {
                    out[g * G + i] = m + (4.0 * hi[i] as f32 + 1.5) * s;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- Q8 dense

/// Quantise one row (len multiple of 64) to Q8: symmetric, scale = max|w| / 127 per group.
pub fn quantize_row_q8(w: &[f32], out: &mut [u8]) {
    let groups = w.len() / G;
    for g in 0..groups {
        let x = &w[g * G..(g + 1) * G];
        let amax = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let d16 = f16::from_f32(amax / 127.0);
        let d = d16.to_f32();
        let o = &mut out[g * Q8_GROUP..(g + 1) * Q8_GROUP];
        o[0..2].copy_from_slice(&d16.to_le_bytes());
        for i in 0..G {
            let q = if d > 0.0 {
                (x[i] / d + 0.5).floor().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            o[2 + i] = q as u8;
        }
    }
}

// ---------------------------------------------------------------- activations

/// A batch of activation vectors quantised to i8 per group of 64.
#[derive(Default)]
pub struct Xq {
    /// number of vectors
    pub n: usize,
    /// length of each vector (multiple of 64)
    pub cols: usize,
    /// codes, [n, cols]
    pub qs: Vec<i8>,
    /// one scale per group: x ~= qs * d
    pub d: Vec<f32>,
    /// sum of the codes of each group; lets the kernels apply a weight group's min as
    /// min * d * sum instead of once per element
    pub sum: Vec<i32>,
    /// sums of 16 codes, four per group, for ggml's smaller blocks (see [`crate::panel`])
    pub sum16: Vec<i32>,
}

impl Xq {
    /// Quantise `n` row-major vectors of length `cols`.
    pub fn new(x: &[f32], n: usize, cols: usize) -> Self {
        let mut q = Self::default();
        q.set(x, n, cols);
        q
    }

    /// Quantise `n` row-major vectors of length `cols`, reusing this value's buffers.
    pub fn set(&mut self, x: &[f32], n: usize, cols: usize) {
        assert_eq!(x.len(), n * cols);
        self.set_with(n, cols, |i| &x[i * cols..(i + 1) * cols]);
    }

    /// As [`Xq::set`], for vectors that `row(i)` returns; it is called once for each `i`, in
    /// parallel when there are several.
    pub(crate) fn set_with<'a>(
        &mut self,
        n: usize,
        cols: usize,
        row: impl Fn(usize) -> &'a [f32] + Sync,
    ) {
        use crate::pool::{pool, SendPtr};
        assert!(cols.is_multiple_of(G));
        let len = n.checked_mul(cols).expect("activation size overflows");
        (self.n, self.cols) = (n, cols);
        self.qs.resize(len, 0);
        self.d.resize(len / G, 0.0);
        self.sum.resize(len / G, 0);
        self.sum16.resize(len / 16, 0);
        let gpr = cols / G;
        let qs = SendPtr(self.qs.as_mut_ptr());
        let d = SendPtr(self.d.as_mut_ptr());
        let sum = SendPtr(self.sum.as_mut_ptr());
        let sum16 = SendPtr(self.sum16.as_mut_ptr());
        pool().run(n, |i| {
            let v = row(i);
            assert_eq!(v.len(), cols);
            // SAFETY: vector `i`'s parts of the four buffers, sized above; no other chunk
            // touches them.
            let (qs, d, sum, sum16) = unsafe {
                (
                    std::slice::from_raw_parts_mut(qs.at(i * cols), cols),
                    std::slice::from_raw_parts_mut(d.at(i * gpr), gpr),
                    std::slice::from_raw_parts_mut(sum.at(i * gpr), gpr),
                    std::slice::from_raw_parts_mut(sum16.at(i * gpr * 4), gpr * 4),
                )
            };
            #[cfg(target_arch = "x86_64")]
            if has_avx2() {
                // SAFETY: CPU features checked; the slices have the lengths the function needs.
                unsafe { avx2::quantize_act(v, qs, d, sum, sum16) };
                return;
            }
            quantize_act_scalar(v, qs, d, sum, sum16);
        });
    }

    #[inline]
    pub(crate) fn row(&self, b: usize) -> (&[i8], &[f32], &[i32]) {
        let gpr = self.cols / G;
        (
            &self.qs[b * self.cols..(b + 1) * self.cols],
            &self.d[b * gpr..(b + 1) * gpr],
            &self.sum[b * gpr..(b + 1) * gpr],
        )
    }
}

/// Quantise one vector: scale max|x| / 127 per group of 64, codes rounded to nearest (ties to
/// even, as the SIMD version rounds).
fn quantize_act_scalar(
    x: &[f32],
    qs: &mut [i8],
    d: &mut [f32],
    sum: &mut [i32],
    sum16: &mut [i32],
) {
    for (g, v) in x.chunks_exact(G).enumerate() {
        let amax = v.iter().fold(0f32, |a, &t| a.max(t.abs()));
        let dd = amax / 127.0;
        d[g] = dd;
        let inv = if dd > 0.0 { 1.0 / dd } else { 0.0 };
        for (k, v) in v.chunks_exact(16).enumerate() {
            let mut s = 0i32;
            for (i, t) in v.iter().enumerate() {
                let q = (t * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                qs[g * G + k * 16 + i] = q;
                s += q as i32;
            }
            sum16[g * 4 + k] = s;
        }
        sum[g] = sum16[g * 4..g * 4 + 4].iter().sum();
    }
}

/// True if the AVX2 kernels may run: the CPU has AVX2, FMA and F16C (the `*_rows` kernels
/// convert f16 with F16C) and `TIDAL_NO_SIMD` is not set.
pub(crate) fn has_avx2() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::env::var("TIDAL_NO_SIMD").is_ok() {
                return false;
            }
            // every AVX2 CPU shipped so far also has F16C; checked anyway so the kernels'
            // target features are always met
            is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Whether nested matmuls unpack codes once per pair of tokens (`TIDAL_NO_TOKEN_REUSE` turns it
/// off, for A/B measurements). Checked once and cached.
fn token_reuse() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var_os("TIDAL_NO_TOKEN_REUSE").is_none())
}

/// Attention's q, k and v share one activation quantisation and one parallel region, unless
/// `TIDAL_NO_FUSED_QKV` is set.
pub fn fused_qkv() -> bool {
    toggle(&FUSED_QKV, "TIDAL_NO_FUSED_QKV")
}

static FUSED_QKV: AtomicU8 = AtomicU8::new(UNSET);
const UNSET: u8 = 2;

fn toggle(f: &AtomicU8, off_var: &str) -> bool {
    match f.load(Relaxed) {
        UNSET => {
            let on = std::env::var_os(off_var).is_none();
            f.store(on as u8, Relaxed);
            on
        }
        v => v == 1,
    }
}

/// Turn the shared q/k/v quantisation on or off in a running process (for in-process A/B
/// benchmarks; `TIDAL_NO_FUSED_QKV` sets the starting value).
pub fn set_fused_qkv(on: bool) {
    FUSED_QKV.store(on as u8, Relaxed);
}

/// True if the AVX-VNNI kernels may run: AVX2, FMA and F16C (unless `TIDAL_NO_SIMD`) plus
/// AVX-VNNI, and `TIDAL_NO_VNNI` unset. Checked once and cached.
pub fn has_vnni() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            has_avx2()
                && std::env::var("TIDAL_NO_VNNI").is_err()
                && is_x86_feature_detected!("avxvnni")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    })
}

/// Name of the kernel set in use, for logs.
pub fn simd_name() -> &'static str {
    use crate::panel::Isa;
    match crate::panel::isa() {
        Some(Isa::Avx512Vnni) => return "avx512-vnni panels",
        Some(Isa::AvxVnni) => return "avx-vnni panels",
        Some(Isa::Avx2) => return "avx2 panels",
        None => {}
    }
    if has_vnni() {
        "avx2+fma+avx-vnni"
    } else if has_avx2() {
        "avx2+fma"
    } else {
        "portable"
    }
}

// ---------------------------------------------------------------- nested dot products (scalar)
//
// With w = m + q*s per weight group and x ~= qx * d per activation group:
//   sum_i w_i x_i = d * (m * sum(qx) + s * sum(q_i * qx_i))
// so the inner loop is an integer dot product of codes and the min costs one multiply per group.
// Base plane only: q = 4*hi + 1.5 (midpoint), giving s * (4 * sum(hi*qx) + 1.5 * sum(qx)).

fn dot_nested_scalar(base: &[u8], low: Option<&[u8]>, qs: &[i8], d: &[f32], sum: &[i32]) -> f32 {
    let groups = d.len();
    let mut acc = 0f32;
    for g in 0..groups {
        let b = &base[g * BASE_GROUP..(g + 1) * BASE_GROUP];
        let s = f16::from_le_bytes([b[0], b[1]]).to_f32();
        let m = f16::from_le_bytes([b[2], b[3]]).to_f32();
        let hi = unpack_codes(&b[4..20]);
        let x = &qs[g * G..(g + 1) * G];
        let sx = sum[g] as f32;
        let mut dot = 0i32;
        match low {
            Some(l) => {
                let lo = unpack_codes(&l[g * LOW_GROUP..(g + 1) * LOW_GROUP]);
                for i in 0..G {
                    dot += ((hi[i] << 2) | lo[i]) as i32 * x[i] as i32;
                }
                acc += d[g] * (m * sx + s * dot as f32);
            }
            None => {
                for i in 0..G {
                    dot += hi[i] as i32 * x[i] as i32;
                }
                acc += d[g] * (m * sx + s * (4.0 * dot as f32 + 1.5 * sx));
            }
        }
    }
    acc
}

fn dot_q8_scalar(w: &[u8], qs: &[i8], d: &[f32]) -> f32 {
    let groups = d.len();
    let mut acc = 0f32;
    for g in 0..groups {
        let o = &w[g * Q8_GROUP..(g + 1) * Q8_GROUP];
        let wd = f16::from_le_bytes([o[0], o[1]]).to_f32();
        let x = &qs[g * G..(g + 1) * G];
        let mut dot = 0i32;
        for i in 0..G {
            dot += (o[2 + i] as i8) as i32 * x[i] as i32;
        }
        acc += wd * d[g] * dot as f32;
    }
    acc
}

fn dot_bf16_scalar(w: &[u16], x: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let n = x.len();
    let mut i = 0;
    while i + 8 <= n {
        for k in 0..8 {
            acc[k] += f32::from_bits((w[i + k] as u32) << 16) * x[i + k];
        }
        i += 8;
    }
    let mut s: f32 = acc.iter().sum();
    while i < n {
        s += f32::from_bits((w[i] as u32) << 16) * x[i];
        i += 1;
    }
    s
}

/// Dot product of two equally long f32 vectors.
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: CPU features checked; the slices are equally long.
        return unsafe { avx2::dot_f32(a, b) };
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(target_arch = "x86_64")]
pub(crate) use avx2::exp as exp_avx2;

/// `g = silu(g) * u`, with `silu(x) = x / (1 + exp(-x))`.
pub(crate) fn silu_mul(g: &mut [f32], u: &[f32]) {
    assert_eq!(g.len(), u.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: CPU features checked; the slices are equally long.
        unsafe { avx2::silu_mul(g, u) };
        return;
    }
    for (g, u) in g.iter_mut().zip(u) {
        *g = *g / (1.0 + (-*g).exp()) * u;
    }
}

// ---------------------------------------------------------------- AVX2 kernels

/// AVX2 / AVX-VNNI versions of the kernels above.
///
/// Safety contract for every function here: the CPU must support the function's
/// `target_feature`s (callers check [`has_avx2`] / [`has_vnni`] first), and every input must be
/// at least as long as the scalar version reads: `groups = d.len()`, `qs` has `groups * G`
/// codes, `sum` has `groups` entries, and each weight row or pointer covers `groups` groups of
/// its format. The functions read through raw pointers without bounds checks.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    /// Quantise one activation vector, as [`quantize_act_scalar`]. `x` and `qs` are equally long,
    /// a multiple of 64; `d` and `sum` hold one entry per 64 values, `sum16` four.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn quantize_act(
        x: &[f32],
        qs: &mut [i8],
        d: &mut [f32],
        sum: &mut [i32],
        sum16: &mut [i32],
    ) {
        let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        // packs works per 128-bit lane; this puts the eight dwords back in order
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for g in 0..x.len() / G {
            let v = x.as_ptr().add(g * G);
            let mut mx = _mm256_setzero_ps();
            for i in 0..8 {
                mx = _mm256_max_ps(mx, _mm256_and_ps(_mm256_loadu_ps(v.add(i * 8)), abs));
            }
            let m = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
            let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            let dd = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1))) / 127.0;
            d[g] = dd;
            let inv = _mm256_set1_ps(if dd > 0.0 { 1.0 / dd } else { 0.0 });
            let q =
                |i: usize| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v.add(i * 8)), inv));
            for h in 0..2 {
                let a = _mm256_packs_epi32(q(4 * h), q(4 * h + 1));
                let b = _mm256_packs_epi32(q(4 * h + 2), q(4 * h + 3));
                let p = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(a, b), order);
                _mm256_storeu_si256(qs.as_mut_ptr().add(g * G + h * 32) as *mut __m256i, p);
                // sums of 16 codes: widen by pairs, then by quads, then add up each lane
                let ones = _mm256_set1_epi16(1);
                let s = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), p), ones);
                let s = _mm256_hadd_epi32(s, s);
                let s = _mm256_hadd_epi32(s, s);
                sum16[g * 4 + 2 * h] = _mm256_extract_epi32(s, 0);
                sum16[g * 4 + 2 * h + 1] = _mm256_extract_epi32(s, 4);
            }
            sum[g] = sum16[g * 4..g * 4 + 4].iter().sum();
        }
    }

    /// exp(x), from ggml's `ggml_v_expf` (vec.h, MIT; after Arm's optimized routines): at most
    /// 1.45 ulp + 0.5 ulp off, infinity above 88.38, 0 below -103.97.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn exp(x: __m256) -> __m256 {
        let r = _mm256_set1_ps(f32::from_bits(0x4b40_0000)); // 1.5 * 2^23
        let z = _mm256_fmadd_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E), r);
        let n = _mm256_sub_ps(z, r);
        let b = _mm256_fnmadd_ps(
            n,
            _mm256_set1_ps(f32::from_bits(0x35bf_be8e)), // ln 2, low part
            _mm256_fnmadd_ps(n, _mm256_set1_ps(f32::from_bits(0x3f31_7200)), x),
        );
        let e = _mm256_slli_epi32::<23>(_mm256_castps_si256(z));
        let k = _mm256_castsi256_ps(_mm256_add_epi32(
            e,
            _mm256_castps_si256(_mm256_set1_ps(1.0)),
        ));
        let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0), n);
        let c = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(abs, _mm256_set1_ps(126.0)));
        let u = _mm256_mul_ps(b, b);
        let p = |v: u32| _mm256_set1_ps(f32::from_bits(v));
        let j = _mm256_fmadd_ps(
            _mm256_fmadd_ps(
                _mm256_fmadd_ps(p(0x3c07_2010), b, p(0x3d2b_9f17)),
                u,
                _mm256_fmadd_ps(p(0x3e2a_af33), b, p(0x3eff_fedb)),
            ),
            u,
            _mm256_mul_ps(p(0x3f7f_fff6), b),
        );
        if _mm256_movemask_epi8(c) == 0 {
            return _mm256_fmadd_ps(j, k, k);
        }
        let g = _mm256_and_si256(
            _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LE_OQ>(n, _mm256_setzero_ps())),
            _mm256_set1_epi32(0x8200_0000u32 as i32),
        );
        let s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f00_0000)));
        let s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
        let d = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(abs, _mm256_set1_ps(192.0)));
        _mm256_or_ps(
            _mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
            _mm256_andnot_ps(
                _mm256_castsi256_ps(d),
                _mm256_or_ps(
                    _mm256_and_ps(
                        _mm256_castsi256_ps(c),
                        _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1),
                    ),
                    _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)),
                ),
            ),
        )
    }

    /// `g = silu(g) * u` for equally long slices.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn silu_mul(g: &mut [f32], u: &[f32]) {
        let one = _mm256_set1_ps(1.0);
        let n = g.len() / 8 * 8;
        for i in (0..n).step_by(8) {
            let x = _mm256_loadu_ps(g.as_ptr().add(i));
            let e = exp(_mm256_sub_ps(_mm256_setzero_ps(), x));
            let s = _mm256_div_ps(x, _mm256_add_ps(one, e));
            let y = _mm256_mul_ps(s, _mm256_loadu_ps(u.as_ptr().add(i)));
            _mm256_storeu_ps(g.as_mut_ptr().add(i), y);
        }
        for i in n..g.len() {
            g[i] = g[i] / (1.0 + (-g[i]).exp()) * u[i];
        }
    }

    /// Dot product of two f32 vectors.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        debug_assert!(a.len() == b.len());
        let mut s = [_mm256_setzero_ps(); 4];
        let n = a.len() / 32 * 32;
        for i in (0..n).step_by(32) {
            for (k, s) in s.iter_mut().enumerate() {
                let x = _mm256_loadu_ps(a.as_ptr().add(i + k * 8));
                *s = _mm256_fmadd_ps(x, _mm256_loadu_ps(b.as_ptr().add(i + k * 8)), *s);
            }
        }
        let t = _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]));
        hsum(t) + a[n..].iter().zip(&b[n..]).map(|(x, y)| x * y).sum::<f32>()
    }

    /// Combine a 16-byte high plane and a 16-byte low plane into 4-bit codes q = 4*hi + lo,
    /// returned as two vectors of 32 codes each (codes 0..31, codes 32..63).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn unpack_full(hp: *const u8, lp: *const u8) -> (__m256i, __m256i) {
        let h = _mm_loadu_si128(hp as *const __m128i);
        let l = _mm_loadu_si128(lp as *const __m128i);
        let mcc = _mm_set1_epi8(0xCCu8 as i8);
        let m33 = _mm_set1_epi8(0x33);
        // X: low nibble = code j, high nibble = code j+32; Y: codes j+16 and j+48
        let x = _mm_or_si128(
            _mm_and_si128(_mm_slli_epi16(h, 2), mcc),
            _mm_and_si128(l, m33),
        );
        let y = _mm_or_si128(
            _mm_and_si128(h, mcc),
            _mm_and_si128(_mm_srli_epi16(l, 2), m33),
        );
        let v = _mm256_set_m128i(y, x);
        let m0f = _mm256_set1_epi8(0x0F);
        (
            _mm256_and_si256(v, m0f),
            _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f),
        )
    }

    /// Unpack one 16-byte 2-bit plane into codes 0..31 and 32..63 (one byte per code).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn unpack(p: *const u8) -> (__m256i, __m256i) {
        let v = _mm_loadu_si128(p as *const __m128i);
        let m3 = _mm256_set1_epi8(3);
        let a = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(v, 2), v), m3);
        let b = _mm256_and_si256(
            _mm256_set_m128i(_mm_srli_epi16(v, 6), _mm_srli_epi16(v, 4)),
            m3,
        );
        (a, b)
    }

    /// One nested row against one activation vector.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_nested(
        base: &[u8],
        low: Option<&[u8]>,
        qs: &[i8],
        d: &[f32],
        sum: &[i32],
    ) -> f32 {
        let groups = d.len();
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let mut sacc = 0f32;
        let bp = base.as_ptr();
        let xp = qs.as_ptr();
        for g in 0..groups {
            let b = bp.add(g * BASE_GROUP);
            let s = f16::from_bits(u16::from_le_bytes([*b, *b.add(1)])).to_f32();
            let m = f16::from_bits(u16::from_le_bytes([*b.add(2), *b.add(3)])).to_f32();
            let (mut c0, mut c1) = unpack(b.add(4));
            let sx = *sum.get_unchecked(g) as f32;
            let dg = *d.get_unchecked(g);
            let mul;
            match low {
                Some(l) => {
                    let (f0, f1) = unpack_full(b.add(4), l.as_ptr().add(g * LOW_GROUP));
                    c0 = f0;
                    c1 = f1;
                    sacc += dg * m * sx;
                    mul = dg * s;
                }
                None => {
                    sacc += dg * (m * sx + 1.5 * s * sx);
                    mul = 4.0 * dg * s;
                }
            }
            let x0 = _mm256_loadu_si256(xp.add(g * G) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(g * G + 32) as *const __m256i);
            // maddubs: unsigned codes (<= 15) x signed i8 activations, summed in pairs to i16;
            // 4 products of at most 15 * 127 cannot overflow i16
            let p = _mm256_add_epi16(_mm256_maddubs_epi16(c0, x0), _mm256_maddubs_epi16(c1, x1));
            let p32 = _mm256_madd_epi16(p, ones);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(mul), acc);
        }
        hsum(acc) + sacc
    }

    /// Read one little-endian f16 at `p` and widen it.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn h2f(p: *const u8) -> f32 {
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
            u16::from_le_bytes([*p, *p.add(1)]) as i32,
        )))
    }

    /// R rows of a nested matrix against one activation vector.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_nested_rows<const R: usize>(
        base: [*const u8; R],
        low: Option<[*const u8; R]>,
        qs: &[i8],
        d: &[f32],
        sum: &[i32],
    ) -> [f32; R] {
        let groups = d.len();
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); R];
        let mut sacc = [0f32; R];
        let xp = qs.as_ptr();
        for g in 0..groups {
            let x0 = _mm256_loadu_si256(xp.add(g * G) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(g * G + 32) as *const __m256i);
            let sx = *sum.get_unchecked(g) as f32;
            let dg = *d.get_unchecked(g);
            for r in 0..R {
                let b = base[r].add(g * BASE_GROUP);
                let s = h2f(b);
                let m = h2f(b.add(2));
                let (mut c0, mut c1) = unpack(b.add(4));
                let mul;
                match low {
                    Some(l) => {
                        let (f0, f1) = unpack_full(b.add(4), l[r].add(g * LOW_GROUP));
                        c0 = f0;
                        c1 = f1;
                        sacc[r] += dg * m * sx;
                        mul = dg * s;
                    }
                    None => {
                        sacc[r] += dg * sx * (m + 1.5 * s);
                        mul = 4.0 * dg * s;
                    }
                }
                let p =
                    _mm256_add_epi16(_mm256_maddubs_epi16(c0, x0), _mm256_maddubs_epi16(c1, x1));
                acc[r] = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones)),
                    _mm256_set1_ps(mul),
                    acc[r],
                );
            }
        }
        let mut out = [0f32; R];
        for r in 0..R {
            out[r] = hsum(acc[r]) + sacc[r];
        }
        out
    }

    /// R rows of a Q8 matrix against one activation vector. maddubs needs one unsigned
    /// operand, so it multiplies |w| by x carrying the sign of w (the sign_epi8 pair).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_q8_rows<const R: usize>(w: [*const u8; R], qs: &[i8], d: &[f32]) -> [f32; R] {
        let groups = d.len();
        let ones = _mm256_set1_epi16(1);
        let mut acc = [_mm256_setzero_ps(); R];
        let xp = qs.as_ptr();
        for g in 0..groups {
            let x0 = _mm256_loadu_si256(xp.add(g * G) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(g * G + 32) as *const __m256i);
            let dg = *d.get_unchecked(g);
            for r in 0..R {
                let o = w[r].add(g * Q8_GROUP);
                let wd = h2f(o);
                let w0 = _mm256_loadu_si256(o.add(2) as *const __m256i);
                let w1 = _mm256_loadu_si256(o.add(34) as *const __m256i);
                let p0 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(x0, w0)),
                    ones,
                );
                let p1 = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_sign_epi8(w1, w1), _mm256_sign_epi8(x1, w1)),
                    ones,
                );
                acc[r] = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_add_epi32(p0, p1)),
                    _mm256_set1_ps(wd * dg),
                    acc[r],
                );
            }
        }
        let mut out = [0f32; R];
        for r in 0..R {
            out[r] = hsum(acc[r]);
        }
        out
    }

    /// Same as `dot_nested_rows` with AVX-VNNI (one dpbusd instead of maddubs + madd), 4 rows,
    /// with the 8 f16 scales/mins of a group converted in one instruction.
    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    pub unsafe fn dot_nested_rows_vnni<const R: usize>(
        base: [*const u8; R],
        low: Option<[*const u8; R]>,
        qs: &[i8],
        d: &[f32],
        sum: &[i32],
    ) -> [f32; R] {
        debug_assert!(R == 4);
        let groups = d.len();
        let mut acc = [_mm256_setzero_ps(); R];
        let mut sacc = _mm_setzero_ps();
        let xp = qs.as_ptr();
        let is_low = low.is_some();
        for g in 0..groups {
            let x0 = _mm256_loadu_si256(xp.add(g * G) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(g * G + 32) as *const __m256i);
            let sx = *sum.get_unchecked(g) as f32;
            let dg = *d.get_unchecked(g);
            // gather scale and min of the 4 rows: lanes 0-3 scales, 4-7 mins
            let rd = |r: usize, o: usize| {
                (base[r].add(g * BASE_GROUP + o) as *const u16).read_unaligned() as i16
            };
            let sm = _mm256_cvtph_ps(_mm_setr_epi16(
                rd(0, 0),
                rd(1, 0),
                rd(2, 0),
                rd(3, 0),
                rd(0, 2),
                rd(1, 2),
                rd(2, 2),
                rd(3, 2),
            ));
            let sv = _mm256_castps256_ps128(sm);
            let mv = _mm256_extractf128_ps(sm, 1);
            let dsx = _mm_set1_ps(dg * sx);
            let mulv;
            if is_low {
                sacc = _mm_fmadd_ps(dsx, mv, sacc);
                mulv = _mm_mul_ps(_mm_set1_ps(dg), sv);
            } else {
                sacc = _mm_fmadd_ps(dsx, _mm_fmadd_ps(_mm_set1_ps(1.5), sv, mv), sacc);
                mulv = _mm_mul_ps(_mm_set1_ps(4.0 * dg), sv);
            }
            let mut mula = [0f32; 4];
            _mm_storeu_ps(mula.as_mut_ptr(), mulv);
            for r in 0..R {
                let b = base[r].add(g * BASE_GROUP);
                let (c0, c1) = match low {
                    Some(l) => unpack_full(b.add(4), l[r].add(g * LOW_GROUP)),
                    None => unpack(b.add(4)),
                };
                let p = _mm256_dpbusd_avx_epi32(
                    _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), c0, x0),
                    c1,
                    x1,
                );
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(mula[r]), acc[r]);
            }
        }
        let mut sa = [0f32; 4];
        _mm_storeu_ps(sa.as_mut_ptr(), sacc);
        let mut out = [0f32; R];
        for r in 0..R {
            out[r] = hsum(acc[r]) + sa[r];
        }
        out
    }

    /// `dot_nested_rows_vnni` for `T` tokens at once: each group's codes are unpacked once and
    /// reused for every token (APRO-MoE reuses reconstructed weights across tokens the same
    /// way, arXiv 2612.16084 section 3.5). Returns `out[t][r]`.
    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    pub unsafe fn dot_nested_rows_vnni_tok<const T: usize>(
        base: [*const u8; 4],
        low: Option<[*const u8; 4]>,
        xs: [(&[i8], &[f32], &[i32]); T],
    ) -> [[f32; 4]; T] {
        let groups = xs[0].1.len();
        let mut acc = [[_mm256_setzero_ps(); 4]; T];
        let mut sacc = [_mm_setzero_ps(); T];
        let is_low = low.is_some();
        for g in 0..groups {
            let rd = |r: usize, o: usize| {
                (base[r].add(g * BASE_GROUP + o) as *const u16).read_unaligned() as i16
            };
            let sm = _mm256_cvtph_ps(_mm_setr_epi16(
                rd(0, 0),
                rd(1, 0),
                rd(2, 0),
                rd(3, 0),
                rd(0, 2),
                rd(1, 2),
                rd(2, 2),
                rd(3, 2),
            ));
            let sv = _mm256_castps256_ps128(sm);
            let mv = _mm256_extractf128_ps(sm, 1);
            // per-token scale of the integer dot product and its min/offset term
            let mut mula = [[0f32; 4]; T];
            for t in 0..T {
                let dg = *xs[t].1.get_unchecked(g);
                let dsx = _mm_set1_ps(dg * *xs[t].2.get_unchecked(g) as f32);
                let mulv = if is_low {
                    sacc[t] = _mm_fmadd_ps(dsx, mv, sacc[t]);
                    _mm_mul_ps(_mm_set1_ps(dg), sv)
                } else {
                    sacc[t] = _mm_fmadd_ps(dsx, _mm_fmadd_ps(_mm_set1_ps(1.5), sv, mv), sacc[t]);
                    _mm_mul_ps(_mm_set1_ps(4.0 * dg), sv)
                };
                _mm_storeu_ps(mula[t].as_mut_ptr(), mulv);
            }
            for r in 0..4 {
                let b = base[r].add(g * BASE_GROUP);
                let (c0, c1) = match low {
                    Some(l) => unpack_full(b.add(4), l[r].add(g * LOW_GROUP)),
                    None => unpack(b.add(4)),
                };
                for t in 0..T {
                    let xp = xs[t].0.as_ptr().add(g * G);
                    let x0 = _mm256_loadu_si256(xp as *const __m256i);
                    let x1 = _mm256_loadu_si256(xp.add(32) as *const __m256i);
                    let p = _mm256_dpbusd_avx_epi32(
                        _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), c0, x0),
                        c1,
                        x1,
                    );
                    acc[t][r] = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(p),
                        _mm256_set1_ps(mula[t][r]),
                        acc[t][r],
                    );
                }
            }
        }
        let mut out = [[0f32; 4]; T];
        for t in 0..T {
            let mut sa = [0f32; 4];
            _mm_storeu_ps(sa.as_mut_ptr(), sacc[t]);
            for r in 0..4 {
                out[t][r] = hsum(acc[t][r]) + sa[r];
            }
        }
        out
    }

    /// Same as `dot_q8_rows` with AVX-VNNI.
    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    pub unsafe fn dot_q8_rows_vnni<const R: usize>(
        w: [*const u8; R],
        qs: &[i8],
        d: &[f32],
    ) -> [f32; R] {
        let groups = d.len();
        let mut acc = [_mm256_setzero_ps(); R];
        let xp = qs.as_ptr();
        for g in 0..groups {
            let x0 = _mm256_loadu_si256(xp.add(g * G) as *const __m256i);
            let x1 = _mm256_loadu_si256(xp.add(g * G + 32) as *const __m256i);
            let dg = *d.get_unchecked(g);
            for r in 0..R {
                let o = w[r].add(g * Q8_GROUP);
                let wd = h2f(o);
                let w0 = _mm256_loadu_si256(o.add(2) as *const __m256i);
                let w1 = _mm256_loadu_si256(o.add(34) as *const __m256i);
                let p = _mm256_dpbusd_avx_epi32(
                    _mm256_setzero_si256(),
                    _mm256_sign_epi8(w0, w0),
                    _mm256_sign_epi8(x0, w0),
                );
                let p =
                    _mm256_dpbusd_avx_epi32(p, _mm256_sign_epi8(w1, w1), _mm256_sign_epi8(x1, w1));
                acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(wd * dg), acc[r]);
            }
        }
        let mut out = [0f32; R];
        for r in 0..R {
            out[r] = hsum(acc[r]);
        }
        out
    }

    /// One Q8 row against one activation vector.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q8(w: &[u8], qs: &[i8], d: &[f32]) -> f32 {
        let groups = d.len();
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_ps();
        let wp = w.as_ptr();
        let xp = qs.as_ptr();
        for g in 0..groups {
            let o = wp.add(g * Q8_GROUP);
            let wd = f16::from_bits(u16::from_le_bytes([*o, *o.add(1)])).to_f32();
            let mut p32 = _mm256_setzero_si256();
            for h in 0..2 {
                let wv = _mm256_loadu_si256(o.add(2 + 32 * h) as *const __m256i);
                let xv = _mm256_loadu_si256(xp.add(g * G + 32 * h) as *const __m256i);
                let ax = _mm256_sign_epi8(wv, wv);
                let sy = _mm256_sign_epi8(xv, wv);
                p32 = _mm256_add_epi32(p32, _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones));
            }
            acc = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(p32),
                _mm256_set1_ps(wd * *d.get_unchecked(g)),
                acc,
            );
        }
        hsum(acc)
    }

    /// One bf16 row against an f32 vector (bf16 -> f32 is a 16-bit shift).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_bf16(w: &[u16], x: &[f32]) -> f32 {
        let n = x.len();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        let mut i = 0;
        while i + 16 <= n {
            let w0 = _mm_loadu_si128(wp.add(i) as *const __m128i);
            let w1 = _mm_loadu_si128(wp.add(i + 8) as *const __m128i);
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0), 16));
            let f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w1), 16));
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xp.add(i)), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xp.add(i + 8)), a1);
            i += 16;
        }
        let mut s = hsum(_mm256_add_ps(a0, a1));
        while i < n {
            s += f32::from_bits((w[i] as u32) << 16) * x[i];
            i += 1;
        }
        s
    }
}

/// One nested row (`low = None`: base plane only) against one quantised activation vector.
#[inline]
pub fn dot_nested(base: &[u8], low: Option<&[u8]>, qs: &[i8], d: &[f32], sum: &[i32]) -> f32 {
    let groups = d.len();
    assert!(
        base.len() >= groups * BASE_GROUP
            && low.is_none_or(|l| l.len() >= groups * LOW_GROUP)
            && qs.len() >= groups * G
            && sum.len() >= groups,
        "dot_nested: inputs shorter than {groups} groups"
    );
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: CPU features checked by has_avx2, lengths checked above.
        return unsafe { avx2::dot_nested(base, low, qs, d, sum) };
    }
    dot_nested_scalar(base, low, qs, d, sum)
}
/// One Q8 row against one quantised activation vector.
#[inline]
pub fn dot_q8(w: &[u8], qs: &[i8], d: &[f32]) -> f32 {
    let groups = d.len();
    assert!(
        w.len() >= groups * Q8_GROUP && qs.len() >= groups * G,
        "dot_q8: inputs shorter than {groups} groups"
    );
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: CPU features checked by has_avx2, lengths checked above.
        return unsafe { avx2::dot_q8(w, qs, d) };
    }
    dot_q8_scalar(w, qs, d)
}
/// One bf16 row (raw bits) against an f32 vector of the same length.
#[inline]
pub fn dot_bf16(w: &[u16], x: &[f32]) -> f32 {
    assert!(w.len() >= x.len(), "dot_bf16: row shorter than the vector");
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: CPU features checked by has_avx2, lengths checked above.
        return unsafe { avx2::dot_bf16(w, x) };
    }
    dot_bf16_scalar(w, x)
}

// ---------------------------------------------------------------- matrix kernels

/// `y[b][r] = W[r] . x[b]` for a nested matrix, single-threaded (callers parallelise over experts).
pub fn matmul_nested(
    base: &[u8],
    low: Option<&[u8]>,
    rows: usize,
    cols: usize,
    x: &Xq,
    out: &mut [f32],
) {
    assert_eq!(x.cols, cols, "activation length does not match the matrix");
    let lpr = (cols / G) * LOW_GROUP;
    matmul_nested_view(
        base,
        (cols / G) * BASE_GROUP,
        low.map(|l| (l, lpr)),
        rows,
        x,
        out,
    )
}

/// [`matmul_nested`] over a column window of a larger matrix: row `r` of the base planes starts
/// at `base[r * bstride]` and row `r` of the low planes at `low[r * lstride]`, and each row covers
/// `x.cols` columns from there. Channel bundles use it to multiply by the columns (or rows) one
/// bundle refines.
pub fn matmul_nested_view(
    base: &[u8],
    bstride: usize,
    low: Option<(&[u8], usize)>,
    rows: usize,
    x: &Xq,
    out: &mut [f32],
) {
    let cols = x.cols;
    let gw = cols / G;
    assert!(
        rows == 0
            || (base.len() >= (rows - 1) * bstride + gw * BASE_GROUP
                && low.is_none_or(|(l, s)| l.len() >= (rows - 1) * s + gw * LOW_GROUP)),
        "matmul_nested_view: planes shorter than {rows} rows"
    );
    let (bpr, lpr) = (bstride, low.map_or(0, |l| l.1));
    let low = low.map(|l| l.0);
    let n = x.n;
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && rows.is_multiple_of(4) {
        for r in (0..rows).step_by(4) {
            let bp: [*const u8; 4] = std::array::from_fn(|i| {
                base[(r + i) * bpr..(r + i) * bpr + gw * BASE_GROUP].as_ptr()
            });
            let lp: Option<[*const u8; 4]> = low.map(|l| {
                std::array::from_fn(|i| l[(r + i) * lpr..(r + i) * lpr + gw * LOW_GROUP].as_ptr())
            });
            let mut b0 = 0;
            if has_vnni() && token_reuse() {
                // tokens in pairs: unpack each group of codes once for both
                while b0 + 2 <= n {
                    // SAFETY: as below; both token rows have `cols / G` groups
                    let o = unsafe {
                        avx2::dot_nested_rows_vnni_tok::<2>(bp, lp, [x.row(b0), x.row(b0 + 1)])
                    };
                    for (t, ot) in o.iter().enumerate() {
                        out[(b0 + t) * rows + r..(b0 + t) * rows + r + 4].copy_from_slice(ot);
                    }
                    b0 += 2;
                }
            }
            for b in b0..n {
                let (qs, d, sum) = x.row(b);
                // SAFETY: CPU features checked by has_avx2/has_vnni; the four row pointers come
                // from bounds-checked slices of `cols / G` groups each, and `x.cols == cols`.
                let o = unsafe {
                    if has_vnni() {
                        avx2::dot_nested_rows_vnni::<4>(bp, lp, qs, d, sum)
                    } else {
                        avx2::dot_nested_rows::<4>(bp, lp, qs, d, sum)
                    }
                };
                for i in 0..4 {
                    out[b * rows + r + i] = o[i];
                }
            }
        }
        return;
    }
    for r in 0..rows {
        let br = &base[r * bpr..r * bpr + gw * BASE_GROUP];
        let lr = low.map(|l| &l[r * lpr..r * lpr + gw * LOW_GROUP]);
        for b in 0..n {
            let (qs, d, sum) = x.row(b);
            out[b * rows + r] = dot_nested(br, lr, qs, d, sum);
        }
    }
}

/// A dense weight matrix in RAM.
pub enum Dense<'a> {
    /// nested 4-bit: base planes, low planes
    Q4(&'a [u8], &'a [u8]),
    /// bf16 bit patterns, row-major.
    Bf16(&'a [u16]),
    /// Q8 groups (66 bytes per 64 weights), row-major.
    Q8(&'a [u8]),
    /// f32, row-major.
    F32(&'a [f32]),
    /// llama.cpp/ggml blocks, multiplied with ggml's kernels
    Gg(crate::ggml::GgType, &'a [u8]),
    /// ggml blocks with 16 rows interleaved (see [`crate::panel`])
    Panel(crate::ggml::GgType, &'a [u8]),
}

/// True if `w` multiplies int8-quantised activations (an [`Xq`]), so several matrices with the
/// same input can share one quantisation.
pub fn dense_uses_xq(w: &Dense) -> bool {
    matches!(w, Dense::Q4(..) | Dense::Q8(_) | Dense::Panel(..))
}

/// Rows per parallel work item in the dense matmuls.
const CH: usize = 16;

/// Multiply-adds below which a dense matmul runs on the calling thread. The router (64 x 2048 on
/// OLMoE) is above it: read from RAM by one thread it took 1 ms of a 25 ms token.
const SERIAL: usize = 1 << 16;

/// Rows `r0..r0 + o.len() / n` of `W . x`, written as a `[rows][n]` tile into `o`.
fn dense_tile(
    w: &Dense,
    cols: usize,
    x: &[f32],
    xq: Option<&Xq>,
    n: usize,
    r0: usize,
    o: &mut [f32],
) {
    let rn = o.len() / n;
    match w {
        Dense::Q4(base, low) => {
            let xq = xq.expect("Q4 needs quantised activations");
            let bpr = (cols / G) * BASE_GROUP;
            let lpr = (cols / G) * LOW_GROUP;
            let (b, l) = (
                &base[r0 * bpr..(r0 + rn) * bpr],
                Some(&low[r0 * lpr..(r0 + rn) * lpr]),
            );
            if n == 1 {
                // a [1][rn] tile is already [rn][1]
                matmul_nested(b, l, rn, cols, xq, o);
                return;
            }
            let mut t = vec![0f32; rn * n];
            matmul_nested(b, l, rn, cols, xq, &mut t);
            for bb in 0..n {
                for i in 0..rn {
                    o[i * n + bb] = t[bb * rn + i];
                }
            }
        }
        Dense::Q8(wq) => {
            let xq = xq.expect("Q8 needs quantised activations");
            let bpr = (cols / G) * Q8_GROUP;
            #[cfg(target_arch = "x86_64")]
            if has_avx2() && rn.is_multiple_of(4) {
                for i in (0..rn).step_by(4) {
                    let wp: [*const u8; 4] =
                        std::array::from_fn(|k| wq[(r0 + i + k) * bpr..].as_ptr());
                    for b in 0..n {
                        let (qs, d, _) = xq.row(b);
                        // SAFETY: CPU features checked; each pointer starts a full row of
                        // `wq` (length asserted by the caller) and `xq` has `cols` codes per row.
                        let v = unsafe {
                            if has_vnni() {
                                avx2::dot_q8_rows_vnni::<4>(wp, qs, d)
                            } else {
                                avx2::dot_q8_rows::<4>(wp, qs, d)
                            }
                        };
                        for k in 0..4 {
                            o[(i + k) * n + b] = v[k];
                        }
                    }
                }
                return;
            }
            for i in 0..rn {
                let wr = &wq[(r0 + i) * bpr..(r0 + i + 1) * bpr];
                for b in 0..n {
                    let (qs, d, _) = xq.row(b);
                    o[i * n + b] = dot_q8(wr, qs, d);
                }
            }
        }
        Dense::Bf16(wb) => {
            for i in 0..rn {
                let wr = &wb[(r0 + i) * cols..(r0 + i + 1) * cols];
                for b in 0..n {
                    o[i * n + b] = dot_bf16(wr, &x[b * cols..(b + 1) * cols]);
                }
            }
        }
        Dense::F32(wf) => {
            for i in 0..rn {
                let wr = &wf[(r0 + i) * cols..(r0 + i + 1) * cols];
                for b in 0..n {
                    let xb = &x[b * cols..(b + 1) * cols];
                    o[i * n + b] = dot_f32(wr, xb);
                }
            }
        }
        Dense::Gg(..) | Dense::Panel(..) => {
            unreachable!("ggml matrices go through ggml::matmul or panel::run")
        }
    }
}

fn check_dense(w: &Dense, rows: usize, cols: usize) {
    if let Dense::Q8(wq) = w {
        assert!(
            wq.len() >= rows * (cols / G) * Q8_GROUP,
            "Q8 matrix shorter than {rows}x{cols}"
        );
    }
}

/// `y[b][r] = W[r] . x[b]`, parallel over rows. x is f32 [n, cols].
pub fn matmul_dense(w: &Dense, rows: usize, cols: usize, x: &[f32], n: usize, out: &mut [f32]) {
    matmul_dense_xq(w, rows, cols, x, None, n, out)
}

/// As [`matmul_dense`], reusing `xq` (the int8 quantisation of `x`) if given.
pub fn matmul_dense_xq(
    w: &Dense,
    rows: usize,
    cols: usize,
    x: &[f32],
    xq: Option<&Xq>,
    n: usize,
    out: &mut [f32],
) {
    if let Dense::Gg(t, data) = w {
        crate::ggml::matmul(*t, data, rows, cols, x, n, out);
        return;
    }
    check_dense(w, rows, cols);
    let own;
    let xq = match xq {
        Some(q) => Some(q),
        None if dense_uses_xq(w) => {
            own = Xq::new(x, n, cols);
            Some(&own)
        }
        None => None,
    };
    if let (Dense::Panel(t, data), Some(xq)) = (w, xq) {
        let pick: Vec<u32> = (0..n as u32).collect();
        crate::panel::run(&mut [crate::panel::Job {
            w: crate::panel::Fmt::Dense(*t, data),
            rows,
            x: xq,
            pick: &pick,
            out: &mut out[..n * rows],
        }]);
        return;
    }
    if n * rows * cols <= SERIAL {
        // a router is smaller than the cost of sharing it out
        let mut tmp = vec![0f32; if n == 1 { 0 } else { rows * n }];
        if n == 1 {
            dense_tile(w, cols, x, xq, 1, 0, &mut out[..rows]);
            return;
        }
        dense_tile(w, cols, x, xq, n, 0, &mut tmp);
        transpose(&tmp, rows, n, out);
        return;
    }
    if n == 1 {
        // [rows][1] is already the output layout: no tile buffer and no transpose
        for_chunks(&mut out[..rows], CH, |c, o| {
            dense_tile(w, cols, x, xq, 1, c * CH, o)
        });
        return;
    }
    let mut tmp = vec![0f32; rows * n];
    for_chunks(&mut tmp, CH * n, |c, o| {
        dense_tile(w, cols, x, xq, n, c * CH, o)
    });
    transpose(&tmp, rows, n, out);
}

/// `[rows][n]` to `[n][rows]`.
fn transpose(tmp: &[f32], rows: usize, n: usize, out: &mut [f32]) {
    for r in 0..rows {
        for b in 0..n {
            out[b * rows + r] = tmp[r * n + b];
        }
    }
}

/// Several matrices with the same input (attention's q, k and v): the input is quantised once
/// and all their rows run in one parallel region. Each `outs[i]` is `[n][ws[i].1]`. Falls back
/// to one [`matmul_dense`] per matrix for ggml matrices or row counts that are not a multiple of
/// the work-item size.
pub fn matmul_dense_multi(
    ws: &[(Dense, usize)],
    cols: usize,
    x: &[f32],
    n: usize,
    outs: &mut [&mut [f32]],
) {
    assert_eq!(ws.len(), outs.len());
    if ws.iter().all(|(w, _)| matches!(w, Dense::Panel(..))) {
        let xq = Xq::new(x, n, cols);
        let pick: Vec<u32> = (0..n as u32).collect();
        let mut jobs: Vec<_> = ws
            .iter()
            .zip(outs.iter_mut())
            .map(|((w, rows), out)| {
                let Dense::Panel(t, data) = w else {
                    unreachable!()
                };
                crate::panel::Job {
                    w: crate::panel::Fmt::Dense(*t, data),
                    rows: *rows,
                    x: &xq,
                    pick: &pick,
                    out,
                }
            })
            .collect();
        crate::panel::run(&mut jobs);
        return;
    }
    let fused = ws
        .iter()
        .all(|(w, r)| !matches!(w, Dense::Gg(..) | Dense::Panel(..)) && r.is_multiple_of(CH));
    let share = ws.iter().any(|(w, _)| dense_uses_xq(w));
    let xq = share.then(|| Xq::new(x, n, cols));
    if !fused {
        for ((w, rows), o) in ws.iter().zip(outs.iter_mut()) {
            let q = xq.as_ref().filter(|_| dense_uses_xq(w));
            matmul_dense_xq(w, *rows, cols, x, q, n, o);
        }
        return;
    }
    for (w, rows) in ws {
        check_dense(w, *rows, cols);
    }
    // one work list over the rows of every matrix, each item a CH-row tile of one matrix
    let total: usize = ws.iter().map(|(_, r)| r * n).sum();
    let mut tmp = vec![0f32; total];
    let mut items: Vec<(usize, usize, &mut [f32])> = Vec::with_capacity(total / (CH * n) + 1);
    let mut rest: &mut [f32] = &mut tmp;
    for (i, (_, rows)) in ws.iter().enumerate() {
        let (mine, tail) = rest.split_at_mut(rows * n);
        rest = tail;
        for (c, o) in mine.chunks_mut(CH * n).enumerate() {
            items.push((i, c * CH, o));
        }
    }
    for_chunks(&mut items, 1, |_, item| {
        let (i, r0, o) = &mut item[0];
        let (w, r0) = (&ws[*i].0, *r0);
        dense_tile(
            w,
            cols,
            x,
            xq.as_ref().filter(|_| dense_uses_xq(w)),
            n,
            r0,
            o,
        )
    });
    let mut off = 0;
    for ((_, rows), out) in ws.iter().zip(outs.iter_mut()) {
        let t = &tmp[off..off + rows * n];
        for r in 0..*rows {
            for b in 0..n {
                out[b * rows + r] = t[r * n + b];
            }
        }
        off += rows * n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
    }

    /// With no calibration data the search weighs weights by size (as llama.cpp's k-quants do),
    /// so a group's largest weight is not clipped to save error on the small ones.
    #[test]
    fn search_keeps_the_largest_weight() {
        let mut w = [0f32; G];
        for (i, x) in w.iter_mut().enumerate() {
            *x = ((i * 37 % 64) as f32 - 32.0) * 0.001;
        }
        w[5] = 0.4;
        let at = |s: f16, m: f16, c: &[u8; G]| m.to_f32() + c[5] as f32 * s.to_f32();
        let (s, m, c) = quantize_group4(&w);
        let rtn = (at(s, m, &c) - w[5]).abs();
        let (s, m, c) = quantize_group4_search(&w, None, 0.5);
        let srch = (at(s, m, &c) - w[5]).abs();
        // unweighted search clipped it to about 0.02 off; weighted, it stays within 0.004
        assert!(srch < 0.01, "largest weight off by {srch} (min/max: {rtn})");
    }

    #[test]
    fn silu_and_activation_codes_match_the_scalar_versions() {
        // the whole range of exp's three branches, and odd lengths for the tail
        let x: Vec<f32> = (0..20011).map(|i| (i as f32 - 10000.0) * 0.0125).collect();
        let u: Vec<f32> = (0..x.len()).map(|i| 1.0 + (i % 7) as f32).collect();
        let mut g = x.clone();
        silu_mul(&mut g, &u);
        for ((g, x), u) in g.iter().zip(&x).zip(&u) {
            let want = *x as f64 / (1.0 + (-*x as f64).exp()) * *u as f64;
            assert!(
                (*g as f64 - want).abs() <= 4e-7 * want.abs() + 1e-35,
                "x={x}: {g} vs {want}"
            );
        }
        let mut s = 5u64;
        let mut x: Vec<f32> = (0..5 * G).map(|_| rng(&mut s) * 3.0).collect();
        x[G..2 * G].fill(0.0);
        let q = Xq::new(&x, 1, x.len());
        let (mut qs, mut d) = (vec![0i8; x.len()], vec![0f32; 5]);
        let (mut sum, mut sum16) = (vec![0; 5], vec![0; 20]);
        quantize_act_scalar(&x, &mut qs, &mut d, &mut sum, &mut sum16);
        assert_eq!((q.qs, q.d, q.sum, q.sum16), (qs, d, sum, sum16));
    }

    #[test]
    fn search_lowers_nested_error() {
        let (rows, cols) = (64usize, 256usize);
        let mut st = 3u64;
        let w: Vec<f32> = (0..rows * cols)
            .map(|_| {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = (st >> 40) as f32 / (1u64 << 24) as f32;
                // heavy-ish tails, like real weights
                (u - 0.5) * (1.0 + 6.0 * (u - 0.5).abs().powi(3))
            })
            .collect();
        let err = |m: QuantMethod, full: bool| {
            let (b, l) = quantize_matrix_nested_with(&w, rows, cols, m, None, 0.5);
            let bpr = (cols / G) * BASE_GROUP;
            let lpr = (cols / G) * LOW_GROUP;
            let mut out = vec![0f32; cols];
            let mut e = 0f64;
            for r in 0..rows {
                let lo = if full {
                    Some(&l[r * lpr..(r + 1) * lpr])
                } else {
                    None
                };
                dequant_row_nested(&b[r * bpr..(r + 1) * bpr], lo, &mut out);
                for c in 0..cols {
                    e += ((w[r * cols + c] - out[c]) as f64).powi(2);
                }
            }
            e
        };
        let (rf, rb) = (err(QuantMethod::Rtn, true), err(QuantMethod::Rtn, false));
        let (sf, sb) = (
            err(QuantMethod::Search, true),
            err(QuantMethod::Search, false),
        );
        eprintln!("full err rtn {rf:.3} search {sf:.3}; base err rtn {rb:.3} search {sb:.3}");
        assert!(sf + sb < rf + rb);
    }

    #[test]
    fn nested_roundtrip_and_kernels() {
        for rows in [37usize, 40] {
            let cols = 256;
            let mut s = 0x1234_5678_9abc_def1u64;
            let w: Vec<f32> = (0..rows * cols).map(|_| rng(&mut s) * 0.05).collect();
            let x: Vec<f32> = (0..3 * cols).map(|_| rng(&mut s)).collect();
            let (base, low) = quantize_matrix_nested(&w, rows, cols);
            let xq = Xq::new(&x, 3, cols);
            // dequantised reference with the same quantised activations
            let xd: Vec<f32> = (0..3 * cols)
                .map(|i| xq.qs[i] as f32 * xq.d[i / G])
                .collect();
            let bpr = base.len() / rows;
            let lpr = low.len() / rows;
            let mut row = vec![0f32; cols];
            for full in [true, false] {
                let mut out = vec![0f32; 3 * rows];
                matmul_nested(
                    &base,
                    if full { Some(&low) } else { None },
                    rows,
                    cols,
                    &xq,
                    &mut out,
                );
                for r in 0..rows {
                    dequant_row_nested(
                        &base[r * bpr..(r + 1) * bpr],
                        if full {
                            Some(&low[r * lpr..(r + 1) * lpr])
                        } else {
                            None
                        },
                        &mut row,
                    );
                    if full {
                        // full reconstruction is within half a step of the original
                        for g in 0..cols / G {
                            let wg = &w[r * cols + g * G..r * cols + (g + 1) * G];
                            let mx = wg.iter().cloned().fold(f32::MIN, f32::max);
                            let mn = wg.iter().cloned().fold(f32::MAX, f32::min);
                            let step = (mx - mn) / 15.0;
                            for i in 0..G {
                                assert!((row[g * G + i] - wg[i]).abs() <= step * 0.51 + 1e-4);
                            }
                        }
                    }
                    for b in 0..3 {
                        let refv: f32 = row
                            .iter()
                            .zip(&xd[b * cols..(b + 1) * cols])
                            .map(|(a, c)| a * c)
                            .sum();
                        let got = out[b * rows + r];
                        assert!(
                            (got - refv).abs() < 1e-3 * (1.0 + refv.abs()),
                            "full={full} r={r} {got} vs {refv}"
                        );
                        let sc = dot_nested_scalar(
                            &base[r * bpr..(r + 1) * bpr],
                            if full {
                                Some(&low[r * lpr..(r + 1) * lpr])
                            } else {
                                None
                            },
                            xq.row(b).0,
                            xq.row(b).1,
                            xq.row(b).2,
                        );
                        assert!((got - sc).abs() < 1e-4 * (1.0 + sc.abs()));
                    }
                }
            }
        }
    }

    #[test]
    fn dense_kernels_agree() {
        let (rows, cols) = (52, 192);
        let mut s = 99u64;
        let w: Vec<f32> = (0..rows * cols).map(|_| rng(&mut s)).collect();
        let x: Vec<f32> = (0..3 * cols).map(|_| rng(&mut s)).collect();
        let wb: Vec<u16> = w
            .iter()
            .map(|v| half::bf16::from_f32(*v).to_bits())
            .collect();
        let mut wq = vec![0u8; q8_bytes(rows, cols)];
        for r in 0..rows {
            quantize_row_q8(
                &w[r * cols..(r + 1) * cols],
                &mut wq[r * (cols / G) * Q8_GROUP..(r + 1) * (cols / G) * Q8_GROUP],
            );
        }
        let mut of = vec![0f32; 3 * rows];
        let mut ob = vec![0f32; 3 * rows];
        let mut oq = vec![0f32; 3 * rows];
        matmul_dense(&Dense::F32(&w), rows, cols, &x, 3, &mut of);
        matmul_dense(&Dense::Bf16(&wb), rows, cols, &x, 3, &mut ob);
        matmul_dense(&Dense::Q8(&wq), rows, cols, &x, 3, &mut oq);
        for i in 0..3 * rows {
            assert!((of[i] - ob[i]).abs() < 0.05, "bf16 {} {}", of[i], ob[i]);
            assert!((of[i] - oq[i]).abs() < 0.15, "q8 {} {}", of[i], oq[i]);
        }
        let xq = Xq::new(&x, 3, cols);
        let bpr = (cols / G) * Q8_GROUP;
        for r in 0..rows {
            for b in 0..3 {
                let (qs, d, _) = xq.row(b);
                let a = dot_q8_scalar(&wq[r * bpr..(r + 1) * bpr], qs, d);
                assert!((a - oq[b * rows + r]).abs() < 1e-3 * (1.0 + a.abs()));
                let c =
                    dot_bf16_scalar(&wb[r * cols..(r + 1) * cols], &x[b * cols..(b + 1) * cols]);
                assert!((c - ob[b * rows + r]).abs() < 1e-3 * (1.0 + c.abs()));
            }
        }
    }

    #[test]
    fn fused_dense_matches_separate() {
        // q8, nested 4-bit, f32 and bf16 matrices sharing one input; 64 rows fuse, 52 rows do
        // not (not a multiple of the work-item size) and take the fallback
        let cols = 192;
        let mut s = 7u64;
        for (rows, n) in [(64usize, 1usize), (64, 3), (52, 1), (52, 3)] {
            let w: Vec<f32> = (0..rows * cols).map(|_| rng(&mut s)).collect();
            let x: Vec<f32> = (0..n * cols).map(|_| rng(&mut s)).collect();
            let mut wq = vec![0u8; q8_bytes(rows, cols)];
            let qb = (cols / G) * Q8_GROUP;
            for r in 0..rows {
                quantize_row_q8(&w[r * cols..(r + 1) * cols], &mut wq[r * qb..(r + 1) * qb]);
            }
            let (b4, l4) = quantize_matrix_nested(&w, rows, cols);
            let wb: Vec<u16> = w
                .iter()
                .map(|v| half::bf16::from_f32(*v).to_bits())
                .collect();
            let ws = [
                (Dense::Q8(&wq), rows),
                (Dense::Q4(&b4, &l4), rows),
                (Dense::F32(&w), rows),
                (Dense::Bf16(&wb), rows),
            ];
            let mut fused = vec![vec![0f32; n * rows]; ws.len()];
            let mut refs: Vec<&mut [f32]> = fused.iter_mut().map(|o| o.as_mut_slice()).collect();
            matmul_dense_multi(&ws, cols, &x, n, &mut refs);
            for (i, (d, r)) in ws.iter().enumerate() {
                let mut one = vec![0f32; n * r];
                matmul_dense(d, *r, cols, &x, n, &mut one);
                assert_eq!(one, fused[i], "matrix {i}, {rows} rows, {n} tokens");
            }
        }
    }
}
