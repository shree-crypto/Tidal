// SPDX-License-Identifier: AGPL-3.0-only
//! Row-interleaved weights ("panels") and their kernels.
//!
//! The pack stores weights row by row. In RAM, 16 rows are interleaved so that one vector load
//! holds the next four columns of all 16 rows, and one `vpdpbusd` per four columns advances 16
//! dot products at once. This is the idea behind ggml's repacked `8x8` and `16x1` layouts,
//! applied to Tidal's split format: the base plane and the low plane of a panel are interleaved
//! separately, each in the same bytes it had before, so a refinement can still come and go on its
//! own and nothing takes more RAM.
//!
//! Inside a 16-byte plane, byte `j` already holds the codes of columns j, j+16, j+32 and j+48
//! (see [`crate::quant`]). Interleaving a plane is therefore a transpose of 16 rows x 4 dwords:
//! dword `i` of every row goes into vector `i`, whose bit pair `k` then holds columns
//! `16k + 4i ..+ 4`.
//!
//! Dense Q4_K and Q6_K matrices are interleaved the same way when a pack is loaded; the weights
//! they stand for do not change.
//!
//! | panel | per 16 rows |
//! |---|---|
//! | base | per 64 columns: 16 f16 scales, 16 f16 mins, 4 x 64 bytes of high codes |
//! | low | per 64 columns: 4 x 64 bytes of low codes |
//! | Q4_K | per 256 columns: 16 f16 d, 16 f16 dmin, 8 x 16 u8 scales, 8 x 16 u8 mins, 32 x 64 bytes of codes |
//! | Q6_K | per 256 columns: 16 f16 d, 32 bytes unused, 16 x 16 i8 scales, per 64 columns 8 x 64 bytes of low 4 bits and 4 x 64 bytes of high 2 bits |

use crate::ggml::GgType;
use crate::pool::{pool, SendPtr};
use crate::quant::{Xq, BASE_GROUP, G, LOW_GROUP};
use std::sync::OnceLock;

/// Rows per panel.
pub const ROWS: usize = 16;
/// Bytes of one Q4_K panel per 256 columns.
const Q4K_BLOCK: usize = 64 + 256 + 2048;
/// Bytes of one Q6_K panel per 256 columns.
const Q6K_BLOCK: usize = 64 + 256 + 3072;

/// The instruction set the panel kernels use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// 256-bit `maddubs` + `madd`
    Avx2,
    /// 256-bit `vpdpbusd` (AVX-VNNI)
    AvxVnni,
    /// 512-bit `vpdpbusd` (AVX-512 VNNI: Zen 4 and later, Ice Lake and later servers)
    Avx512Vnni,
}

/// The best kernel set this CPU has, or `None` if panels cannot be used (no AVX2, or
/// `TIDAL_NO_SIMD` or `TIDAL_NO_PANELS` is set). `TIDAL_NO_AVX512` and `TIDAL_NO_VNNI` pick a
/// lesser one.
pub fn isa() -> Option<Isa> {
    static I: OnceLock<Option<Isa>> = OnceLock::new();
    *I.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            let off = |v: &str| std::env::var_os(v).is_some();
            if off("TIDAL_NO_PANELS") || !crate::quant::has_avx2() {
                return None;
            }
            if !off("TIDAL_NO_AVX512")
                && !off("TIDAL_NO_VNNI")
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni")
            {
                return Some(Isa::Avx512Vnni);
            }
            Some(if crate::quant::has_vnni() {
                Isa::AvxVnni
            } else {
                Isa::Avx2
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            None
        }
    })
}

// ---------------------------------------------------------------- interleaving

/// Transpose 16 rows x 4 dwords: dword `i` of row `r` moves to `out[i * 64 + r * 4]`.
#[inline]
fn weave(rows: impl Fn(usize) -> usize, src: &[u8], out: &mut [u8]) {
    for r in 0..ROWS {
        let s = &src[rows(r)..rows(r) + 16];
        for i in 0..4 {
            out[i * 64 + r * 4..i * 64 + r * 4 + 4].copy_from_slice(&s[i * 4..i * 4 + 4]);
        }
    }
}

/// Undo [`weave`].
#[inline]
fn unweave(rows: impl Fn(usize) -> usize, src: &[u8], out: &mut [u8]) {
    for r in 0..ROWS {
        let o = rows(r);
        for i in 0..4 {
            out[o + i * 4..o + i * 4 + 4].copy_from_slice(&src[i * 64 + r * 4..i * 64 + r * 4 + 4]);
        }
    }
}

/// Interleave a low plane of `[rows, cols]` in place (`rows` a multiple of 16).
fn low_to_panels(m: &mut [u8], cols: usize, tmp: &mut Vec<u8>) {
    let gpr = cols / G;
    let row = gpr * LOW_GROUP;
    tmp.resize(ROWS * row, 0);
    for p in m.chunks_exact_mut(ROWS * row) {
        for g in 0..gpr {
            weave(|r| r * row + g * LOW_GROUP, p, &mut tmp[g * 256..][..256]);
        }
        p.copy_from_slice(tmp);
    }
}

/// Undo [`low_to_panels`].
#[cfg(feature = "npu")]
fn low_to_rows(m: &mut [u8], cols: usize, tmp: &mut Vec<u8>) {
    let gpr = cols / G;
    let row = gpr * LOW_GROUP;
    tmp.resize(ROWS * row, 0);
    for p in m.chunks_exact_mut(ROWS * row) {
        for g in 0..gpr {
            unweave(|r| r * row + g * LOW_GROUP, &p[g * 256..][..256], tmp);
        }
        p.copy_from_slice(tmp);
    }
}

/// Interleave a base plane of `[rows, cols]` in place, or put it back into rows.
fn base_convert(m: &mut [u8], cols: usize, tmp: &mut Vec<u8>, to_panels: bool) {
    const PG: usize = ROWS * BASE_GROUP;
    let gpr = cols / G;
    let row = gpr * BASE_GROUP;
    tmp.resize(ROWS * row, 0);
    for p in m.chunks_exact_mut(ROWS * row) {
        for g in 0..gpr {
            let at = |r: usize| r * row + g * BASE_GROUP;
            if to_panels {
                let o = &mut tmp[g * PG..][..PG];
                for r in 0..ROWS {
                    o[r * 2..r * 2 + 2].copy_from_slice(&p[at(r)..at(r) + 2]);
                    o[32 + r * 2..34 + r * 2].copy_from_slice(&p[at(r) + 2..at(r) + 4]);
                }
                weave(|r| at(r) + 4, p, &mut o[64..]);
            } else {
                let s = &p[g * PG..][..PG];
                for r in 0..ROWS {
                    tmp[at(r)..at(r) + 2].copy_from_slice(&s[r * 2..r * 2 + 2]);
                    tmp[at(r) + 2..at(r) + 4].copy_from_slice(&s[32 + r * 2..34 + r * 2]);
                }
                unweave(|r| at(r) + 4, &s[64..], tmp);
            }
        }
        p.copy_from_slice(tmp);
    }
}

/// The three matrices of an expert record: (rows, cols) of gate, up and down.
fn expert_mats(hidden: usize, inter: usize) -> [(usize, usize); 3] {
    [(inter, hidden), (inter, hidden), (hidden, inter)]
}

/// Whether experts of this shape can be interleaved.
pub fn fits(hidden: usize, inter: usize) -> bool {
    hidden.is_multiple_of(ROWS) && inter.is_multiple_of(ROWS)
}

/// Interleave one expert's base record in place, or put it back into rows.
pub fn expert_base(rec: &mut [u8], hidden: usize, inter: usize, to_panels: bool) {
    let mut tmp = Vec::new();
    let mut off = 0;
    for (r, c) in expert_mats(hidden, inter) {
        let n = crate::quant::base_bytes(r, c);
        base_convert(&mut rec[off..off + n], c, &mut tmp, to_panels);
        off += n;
    }
}

/// Interleave one expert's low record in place (padding after the payload is left alone).
pub fn expert_low(rec: &mut [u8], hidden: usize, inter: usize) {
    let mut tmp = Vec::new();
    let mut off = 0;
    for (r, c) in expert_mats(hidden, inter) {
        let n = crate::quant::low_bytes(r, c);
        low_to_panels(&mut rec[off..off + n], c, &mut tmp);
        off += n;
    }
}

/// Put one expert's interleaved low record back into rows.
#[cfg(feature = "npu")]
pub fn expert_low_rows(rec: &mut [u8], hidden: usize, inter: usize) {
    let mut tmp = Vec::new();
    let mut off = 0;
    for (r, c) in expert_mats(hidden, inter) {
        let n = crate::quant::low_bytes(r, c);
        low_to_rows(&mut rec[off..off + n], c, &mut tmp);
        off += n;
    }
}

/// Bytes of a dense `[rows, cols]` matrix in panels (rows are padded with zeros to a multiple of
/// 16), or `None` if this type has no panel form.
pub fn dense_bytes(t: GgType, rows: usize, cols: usize) -> Option<usize> {
    let block = match t {
        GgType::Q4K => Q4K_BLOCK,
        GgType::Q6K => Q6K_BLOCK,
        GgType::Q8_0 => return None,
    };
    Some(rows.div_ceil(ROWS) * (cols / 256) * block)
}

/// Interleave a dense Q4_K or Q6_K matrix (`src`, ggml blocks) into `out`.
pub fn dense_to_panels(t: GgType, src: &[u8], rows: usize, cols: usize, out: &mut [u8]) {
    let blocks = cols / 256;
    let (sb, pb) = match t {
        GgType::Q4K => (144, Q4K_BLOCK),
        GgType::Q6K => (210, Q6K_BLOCK),
        GgType::Q8_0 => unreachable!("Q8_0 has no panel form"),
    };
    assert!(src.len() >= rows * blocks * sb);
    let out = SendPtr(out[..rows.div_ceil(ROWS) * blocks * pb].as_mut_ptr());
    pool().run(rows.div_ceil(ROWS), |p| {
        // SAFETY: each chunk writes its own panel of `out`, whose length was checked above.
        let o = unsafe { std::slice::from_raw_parts_mut(out.at(p * blocks * pb), blocks * pb) };
        o.fill(0);
        for (b, o) in o.chunks_exact_mut(pb).enumerate() {
            for r in 0..ROWS.min(rows - p * ROWS) {
                let s = &src[((p * ROWS + r) * blocks + b) * sb..][..sb];
                match t {
                    GgType::Q4K => q4k_row(s, r, o),
                    _ => q6k_row(s, r, o),
                }
            }
        }
    });
}

/// Put row `r` of a panel from one ggml `block_q4_K`: d, dmin (f16), 12 bytes of 6-bit scales and
/// mins, then 4 x 32 bytes, low nibbles columns 0..32 and high nibbles 32..64 of each 64.
fn q4k_row(s: &[u8], r: usize, o: &mut [u8]) {
    o[r * 2..r * 2 + 2].copy_from_slice(&s[0..2]);
    o[32 + r * 2..34 + r * 2].copy_from_slice(&s[2..4]);
    let sc = &s[4..16];
    for j in 0..8 {
        // as ggml's get_scale_min_k4
        let (ls, lm) = if j < 4 {
            (sc[j] & 63, sc[j + 4] & 63)
        } else {
            (
                (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4),
                (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
            )
        };
        o[64 + j * 16 + r] = ls;
        o[192 + j * 16 + r] = lm;
    }
    for (i, d) in s[16..144].chunks_exact(4).enumerate() {
        o[320 + i * 64 + r * 4..][..4].copy_from_slice(d);
    }
}

/// Put row `r` of a panel from one ggml `block_q6_K`: 128 bytes of low nibbles, 64 of high bit
/// pairs, 16 i8 scales, d (f16). The panel regroups the codes so that sub-block `k` of 16 columns
/// sits in low nibble (k = 0, 1), high nibble (k = 2, 3) and bit pair `k`.
fn q6k_row(s: &[u8], r: usize, o: &mut [u8]) {
    o[r * 2..r * 2 + 2].copy_from_slice(&s[208..210]);
    for j in 0..16 {
        o[64 + j * 16 + r] = s[192 + j];
    }
    for g in 0..4 {
        let code = |c: usize| {
            let c = g * 64 + c;
            let (h, i) = (c / 128, c % 128);
            let lo = (s[h * 64 + i % 64] >> (4 * (i / 64))) & 15;
            let hi = (s[128 + h * 32 + i % 32] >> (2 * (i / 32))) & 3;
            lo | hi << 4
        };
        let o = &mut o[320 + g * 768..][..768];
        for i in 0..4 {
            for b in 0..4 {
                let c: [u8; 4] = std::array::from_fn(|k| code(16 * k + 4 * i + b));
                o[i * 128 + r * 4 + b] = (c[0] & 15) | (c[2] & 15) << 4;
                o[i * 128 + 64 + r * 4 + b] = (c[1] & 15) | (c[3] & 15) << 4;
                o[512 + i * 64 + r * 4 + b] =
                    c[0] >> 4 | c[1] >> 4 << 2 | c[2] >> 4 << 4 | c[3] >> 4 << 6;
            }
        }
    }
}

/// Dequantise row `r` of a dense matrix in panels.
pub fn dequant_dense_row(t: GgType, w: &[u8], cols: usize, r: usize, out: &mut [f32]) {
    let f16at = |b: &[u8], i: usize| half::f16::from_le_bytes([b[i], b[i + 1]]).to_f32();
    let blocks = cols / 256;
    let pb = dense_bytes(t, ROWS, 256).expect("type has a panel form");
    let (p, r) = (r / ROWS, r % ROWS);
    for b in 0..blocks {
        let o = &w[(p * blocks + b) * pb..][..pb];
        let d = f16at(o, r * 2);
        for c in 0..256 {
            out[b * 256 + c] = if t == GgType::Q4K {
                let (g, sub) = (c / 64, c / 32);
                let i = g * 8 + (c % 32) / 4;
                let q = (o[320 + i * 64 + r * 4 + c % 4] >> (4 * (sub % 2))) & 15;
                d * o[64 + sub * 16 + r] as f32 * q as f32
                    - f16at(o, 32 + r * 2) * o[192 + sub * 16 + r] as f32
            } else {
                let (g, k, i) = (c / 64, (c % 64) / 16, (c % 16) / 4);
                let o6 = &o[320 + g * 768..];
                let lo = o6[i * 128 + (k % 2) * 64 + r * 4 + c % 4] >> (4 * (k / 2)) & 15;
                let hi = o6[512 + i * 64 + r * 4 + c % 4] >> (2 * k) & 3;
                d * (o[64 + (c / 16) * 16 + r] as i8) as f32 * ((lo | hi << 4) as f32 - 32.0)
            };
        }
    }
}

// ---------------------------------------------------------------- matrices and products

/// Weights of an interleaved matrix.
#[derive(Clone, Copy)]
pub enum Fmt<'a> {
    /// base plane, and the low plane if the matrix runs refined
    Nested(&'a [u8], Option<&'a [u8]>),
    /// a dense Q4_K or Q6_K matrix from [`dense_to_panels`]
    Dense(GgType, &'a [u8]),
}

/// One matrix product `out[i][r] = W[r] . x[pick[i]]` of a [`run`].
pub struct Job<'a> {
    /// the weights
    pub w: Fmt<'a>,
    /// rows of the matrix (may end inside a panel for dense matrices)
    pub rows: usize,
    /// quantised input vectors, as long as the matrix has columns
    pub x: &'a Xq,
    /// which vectors of `x` to multiply
    pub pick: &'a [u32],
    /// `[pick.len(), rows]`, row-major
    pub out: &'a mut [f32],
}

/// The parts of one quantised input vector the kernels read.
#[derive(Clone, Copy)]
struct Vx {
    qs: *const i8,
    d: *const f32,
    sum: *const i32,
    sum16: *const i32,
}
// SAFETY: read-only pointers into an `Xq` that `run` borrows for as long as they are used.
unsafe impl Send for Vx {}
// SAFETY: as above.
unsafe impl Sync for Vx {}

/// Weights per work item: large enough that taking one costs nothing next to doing it, small
/// enough that the threads finish together.
const ITEM: usize = 1 << 18;

/// Run several products in one parallel region. Panics if [`isa`] is `None`.
pub fn run(jobs: &mut [Job<'_>]) {
    run_on(isa().expect("panel kernels need AVX2"), jobs)
}

/// `isa` must be one this CPU has.
fn run_on(isa: Isa, jobs: &mut [Job<'_>]) {
    struct J<'a> {
        w: Fmt<'a>,
        rows: usize,
        cols: usize,
        vx: Vec<Vx>,
        out: SendPtr<f32>,
        /// panels per work item
        per: usize,
        /// index of the first work item
        first: usize,
    }
    let mut items = 0;
    let js: Vec<J> = jobs
        .iter_mut()
        .map(|j| {
            let (rows, cols) = (j.rows, j.x.cols);
            let panels = rows.div_ceil(ROWS);
            // the kernels read through raw pointers: check every length here, checked against
            // overflow
            let need = |a: usize, b: usize| a.checked_mul(b).expect("matrix size overflows");
            match j.w {
                Fmt::Nested(b, l) => {
                    assert!(b.len() >= need(panels * ROWS, cols / G * BASE_GROUP));
                    assert!(l.is_none_or(|l| l.len() >= need(panels * ROWS, cols / G * LOW_GROUP)));
                }
                Fmt::Dense(t, w) => {
                    assert!(cols.is_multiple_of(256));
                    let n = dense_bytes(t, rows, cols).expect("type has a panel form");
                    assert!(w.len() >= n);
                }
            }
            assert_eq!(j.out.len(), need(j.pick.len(), rows));
            let vx = j
                .pick
                .iter()
                .map(|&i| {
                    let (qs, d, sum) = j.x.row(i as usize);
                    let sum16 = &j.x.sum16[i as usize * (cols / 16)..][..cols / 16];
                    Vx {
                        qs: qs.as_ptr(),
                        d: d.as_ptr(),
                        sum: sum.as_ptr(),
                        sum16: sum16.as_ptr(),
                    }
                })
                .collect();
            let per = (ITEM / (ROWS * cols * j.pick.len().max(1))).max(1);
            let first = items;
            if !j.pick.is_empty() {
                items += panels.div_ceil(per);
            }
            J {
                w: j.w,
                rows,
                cols,
                vx,
                out: SendPtr(j.out.as_mut_ptr()),
                per,
                first,
            }
        })
        .collect();
    pool().run(items, |i| {
        let k = js.partition_point(|j| j.first <= i) - 1;
        let j = &js[k];
        let p0 = (i - j.first) * j.per;
        let p1 = (p0 + j.per).min(j.rows.div_ceil(ROWS));
        for p in p0..p1 {
            let mut t = 0;
            while t < j.vx.len() {
                let n = (j.vx.len() - t).min(4);
                let mut buf = [[0f32; ROWS]; 4];
                // SAFETY: panel `p` is inside the weights, and the vectors hold `cols` codes
                // (asserted above); `isa` was detected on this CPU.
                unsafe { panel(isa, &j.w, p, j.cols, &j.vx[t..t + n], &mut buf) };
                let r0 = p * ROWS;
                let rn = ROWS.min(j.rows - r0);
                for (b, row) in buf[..n].iter().enumerate() {
                    // SAFETY: `out` holds `vx.len() * rows` floats (asserted above) and no other
                    // work item writes rows `r0..r0 + rn`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            row.as_ptr(),
                            j.out.at((t + b) * j.rows + r0),
                            rn,
                        )
                    };
                }
                t += n;
            }
        }
    });
}

/// Panel `p` against one to four vectors.
///
/// # Safety
/// The panel must be inside the weights, the vectors `cols` long, and the CPU have `isa`.
#[cfg(target_arch = "x86_64")]
unsafe fn panel(isa: Isa, w: &Fmt, p: usize, cols: usize, x: &[Vx], out: &mut [[f32; ROWS]; 4]) {
    let g = cols / G;
    macro_rules! go {
        ($m:ident) => {
            match *w {
                Fmt::Nested(b, l) => {
                    let b = b.as_ptr().add(p * g * ROWS * BASE_GROUP);
                    match l.map(|l| l.as_ptr().add(p * g * ROWS * LOW_GROUP)) {
                        Some(l) => match *x {
                            [a] => x86::$m::nested::<1, true>(b, l, g, &[a], out),
                            [a, c] => x86::$m::nested::<2, true>(b, l, g, &[a, c], out),
                            [a, c, d] => x86::$m::nested::<3, true>(b, l, g, &[a, c, d], out),
                            [a, c, d, e] => x86::$m::nested::<4, true>(b, l, g, &[a, c, d, e], out),
                            _ => unreachable!("one to four vectors"),
                        },
                        None => match *x {
                            [a] => x86::$m::nested::<1, false>(b, b, g, &[a], out),
                            [a, c] => x86::$m::nested::<2, false>(b, b, g, &[a, c], out),
                            [a, c, d] => x86::$m::nested::<3, false>(b, b, g, &[a, c, d], out),
                            [a, c, d, e] => {
                                x86::$m::nested::<4, false>(b, b, g, &[a, c, d, e], out)
                            }
                            _ => unreachable!("one to four vectors"),
                        },
                    }
                }
                Fmt::Dense(GgType::Q4K, w) => {
                    let w = w.as_ptr().add(p * (g / 4) * Q4K_BLOCK);
                    match *x {
                        [a] => x86::$m::q4k::<1>(w, g / 4, &[a], out),
                        [a, b] => x86::$m::q4k::<2>(w, g / 4, &[a, b], out),
                        [a, b, c] => x86::$m::q4k::<3>(w, g / 4, &[a, b, c], out),
                        [a, b, c, d] => x86::$m::q4k::<4>(w, g / 4, &[a, b, c, d], out),
                        _ => unreachable!("one to four vectors"),
                    }
                }
                Fmt::Dense(_, w) => {
                    let w = w.as_ptr().add(p * (g / 4) * Q6K_BLOCK);
                    for (x, o) in x.iter().zip(out) {
                        x86::$m::q6k(w, g / 4, x, o);
                    }
                }
            }
        };
    }
    // SAFETY: the caller's contract is the kernels' contract.
    unsafe {
        match isa {
            Isa::Avx512Vnni => go!(avx512),
            Isa::AvxVnni => go!(avxvnni),
            Isa::Avx2 => go!(avx2),
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn panel(_: Isa, _: &Fmt, _: usize, _: usize, _: &[Vx], _: &mut [[f32; ROWS]; 4]) {
    unreachable!("isa() is None on this CPU")
}

/// The kernels. Every function computes `out[t][r]` for the 16 rows of one panel.
///
/// Safety contract: the CPU has the function's target features, the weight pointers cover the
/// panel's `groups` (of 64 columns) or `blocks` (of 256), and each `Vx` covers as many columns.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// How far ahead of use weights are fetched, in bytes. The hardware prefetcher stops at each
    /// 4 KB page and restarts slowly; asking ahead made OLMoE decode about 15% faster.
    const AHEAD: usize = 1024;

    /// Fetch the `n` bytes that lie [`AHEAD`] bytes after `p`. They may be past the matrix: a
    /// prefetch never faults.
    #[inline(always)]
    unsafe fn ahead(p: *const u8, n: usize) {
        for i in (0..n).step_by(64) {
            // SAFETY: SSE is part of x86-64, and any address may be prefetched.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(AHEAD + i) as *const i8) }
        }
    }

    /// The next four codes of an input vector, for every row.
    #[inline(always)]
    unsafe fn four(x: *const i8, at: usize) -> i32 {
        unsafe { (x.add(at) as *const i32).read_unaligned() }
    }

    pub mod avx512 {
        use super::*;

        #[inline(always)]
        unsafe fn load(p: *const u8) -> __m512i {
            unsafe { _mm512_loadu_si512(p as *const __m512i) }
        }
        /// 16 f16 values.
        #[inline]
        #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
        unsafe fn halves(p: *const u8) -> __m512 {
            unsafe { _mm512_cvtph_ps(_mm256_loadu_si256(p as *const __m256i)) }
        }
        #[inline]
        #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
        unsafe fn bytes_u(p: *const u8) -> __m512i {
            unsafe { _mm512_cvtepu8_epi32(_mm_loadu_si128(p as *const __m128i)) }
        }
        #[inline]
        #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
        unsafe fn bytes_i(p: *const u8) -> __m512i {
            unsafe { _mm512_cvtepi8_epi32(_mm_loadu_si128(p as *const __m128i)) }
        }

        /// Base plane, or base and low plane.
        #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
        pub unsafe fn nested<const T: usize, const LOW: bool>(
            base: *const u8,
            low: *const u8,
            groups: usize,
            x: &[Vx; T],
            out: &mut [[f32; ROWS]; 4],
        ) {
            unsafe {
                let m3 = _mm512_set1_epi8(3);
                let m0f = _mm512_set1_epi8(0x0F);
                let mcc = _mm512_set1_epi8(0xCCu8 as i8);
                let mut fa = [_mm512_setzero_ps(); T];
                for g in 0..groups {
                    let b = base.add(g * ROWS * BASE_GROUP);
                    let l = low.add(g * ROWS * LOW_GROUP);
                    ahead(b, ROWS * BASE_GROUP);
                    if LOW {
                        ahead(l, ROWS * LOW_GROUP);
                    }
                    // two sums per vector: one chain of dependent vpdpbusd would run at the
                    // instruction's latency, not its throughput
                    let mut a = [[_mm512_setzero_si512(); 2]; T];
                    for i in 0..4 {
                        let h = load(b.add(64 + i * 64));
                        let c = if LOW {
                            let l = load(l.add(i * 64));
                            // nibbles 4 * hi + lo: bit pairs 0 and 2, then 1 and 3
                            // (0xCA: take the first where the mask is set, else the second)
                            let p = _mm512_ternarylogic_epi64::<0xCA>(
                                mcc,
                                _mm512_slli_epi16::<2>(h),
                                l,
                            );
                            let q = _mm512_ternarylogic_epi64::<0xCA>(
                                mcc,
                                h,
                                _mm512_srli_epi16::<2>(l),
                            );
                            [
                                _mm512_and_si512(p, m0f),
                                _mm512_and_si512(q, m0f),
                                _mm512_and_si512(_mm512_srli_epi16::<4>(p), m0f),
                                _mm512_and_si512(_mm512_srli_epi16::<4>(q), m0f),
                            ]
                        } else {
                            [
                                _mm512_and_si512(h, m3),
                                _mm512_and_si512(_mm512_srli_epi16::<2>(h), m3),
                                _mm512_and_si512(_mm512_srli_epi16::<4>(h), m3),
                                _mm512_and_si512(_mm512_srli_epi16::<6>(h), m3),
                            ]
                        };
                        for t in 0..T {
                            let q = x[t].qs.add(g * G);
                            for k in 0..4 {
                                let v = _mm512_set1_epi32(four(q, 16 * k + 4 * i));
                                a[t][k & 1] = _mm512_dpbusd_epi32(a[t][k & 1], c[k], v);
                            }
                        }
                    }
                    let s = halves(b);
                    let mut m = halves(b.add(32));
                    let mut s4 = s;
                    if !LOW {
                        // w = m + (4 * hi + 1.5) * s
                        m = _mm512_fmadd_ps(_mm512_set1_ps(1.5), s, m);
                        s4 = _mm512_mul_ps(s, _mm512_set1_ps(4.0));
                    }
                    for t in 0..T {
                        let d = *x[t].d.add(g);
                        let sx = *x[t].sum.add(g) as f32;
                        let dot = _mm512_cvtepi32_ps(_mm512_add_epi32(a[t][0], a[t][1]));
                        let v = _mm512_fmadd_ps(dot, s4, _mm512_mul_ps(m, _mm512_set1_ps(sx)));
                        fa[t] = _mm512_fmadd_ps(v, _mm512_set1_ps(d), fa[t]);
                    }
                }
                for t in 0..T {
                    _mm512_storeu_ps(out[t].as_mut_ptr(), fa[t]);
                }
            }
        }

        /// Dense Q4_K.
        #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
        pub unsafe fn q4k<const T: usize>(
            w: *const u8,
            blocks: usize,
            x: &[Vx; T],
            out: &mut [[f32; ROWS]; 4],
        ) {
            unsafe {
                let m0f = _mm512_set1_epi8(0x0F);
                let mut fa = [_mm512_setzero_ps(); T];
                for b in 0..blocks {
                    let w = w.add(b * Q4K_BLOCK);
                    ahead(w, Q4K_BLOCK);
                    let d = halves(w);
                    let dmin = halves(w.add(32));
                    for g in 0..4 {
                        let cp = w.add(320 + g * 512);
                        let mut a = [[_mm512_setzero_si512(); 2]; T];
                        for i in 0..8 {
                            let c = load(cp.add(i * 64));
                            let lo = _mm512_and_si512(c, m0f);
                            let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(c), m0f);
                            for t in 0..T {
                                let q = x[t].qs.add(b * 256 + g * 64);
                                let v0 = _mm512_set1_epi32(four(q, 4 * i));
                                let v1 = _mm512_set1_epi32(four(q, 32 + 4 * i));
                                a[t][0] = _mm512_dpbusd_epi32(a[t][0], lo, v0);
                                a[t][1] = _mm512_dpbusd_epi32(a[t][1], hi, v1);
                            }
                        }
                        let ls = [bytes_u(w.add(64 + g * 32)), bytes_u(w.add(80 + g * 32))];
                        let lm = [bytes_u(w.add(192 + g * 32)), bytes_u(w.add(208 + g * 32))];
                        for t in 0..T {
                            let s16 = x[t].sum16.add((b * 4 + g) * 4);
                            let sum = [
                                _mm512_set1_epi32(*s16 + *s16.add(1)),
                                _mm512_set1_epi32(*s16.add(2) + *s16.add(3)),
                            ];
                            let dot = _mm512_add_epi32(
                                _mm512_mullo_epi32(a[t][0], ls[0]),
                                _mm512_mullo_epi32(a[t][1], ls[1]),
                            );
                            let min = _mm512_add_epi32(
                                _mm512_mullo_epi32(sum[0], lm[0]),
                                _mm512_mullo_epi32(sum[1], lm[1]),
                            );
                            let v = _mm512_fmsub_ps(
                                _mm512_cvtepi32_ps(dot),
                                d,
                                _mm512_mul_ps(_mm512_cvtepi32_ps(min), dmin),
                            );
                            let dx = _mm512_set1_ps(*x[t].d.add(b * 4 + g));
                            fa[t] = _mm512_fmadd_ps(v, dx, fa[t]);
                        }
                    }
                }
                for t in 0..T {
                    _mm512_storeu_ps(out[t].as_mut_ptr(), fa[t]);
                }
            }
        }

        /// Dense Q6_K.
        #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
        pub unsafe fn q6k(w: *const u8, blocks: usize, x: &Vx, out: &mut [f32; ROWS]) {
            unsafe {
                let m0f = _mm512_set1_epi8(0x0F);
                let m30 = _mm512_set1_epi8(0x30);
                let mut fa = _mm512_setzero_ps();
                for b in 0..blocks {
                    let w = w.add(b * Q6K_BLOCK);
                    ahead(w, Q6K_BLOCK);
                    let d = halves(w);
                    for g in 0..4 {
                        let cp = w.add(320 + g * 768);
                        let q = x.qs.add(b * 256 + g * 64);
                        let mut a = [_mm512_setzero_si512(); 4];
                        for i in 0..4 {
                            let n0 = load(cp.add(i * 128));
                            let n1 = load(cp.add(i * 128 + 64));
                            let h = load(cp.add(512 + i * 64));
                            // low nibble | bit pair << 4, for sub-blocks 0..4 (0xCA: select)
                            let c = [
                                (n0, _mm512_slli_epi16::<4>(h)),
                                (n1, _mm512_slli_epi16::<2>(h)),
                                (_mm512_srli_epi16::<4>(n0), h),
                                (_mm512_srli_epi16::<4>(n1), _mm512_srli_epi16::<2>(h)),
                            ];
                            for (k, (n, h)) in c.into_iter().enumerate() {
                                let c = _mm512_or_si512(
                                    _mm512_and_si512(n, m0f),
                                    _mm512_and_si512(h, m30),
                                );
                                let v = _mm512_set1_epi32(four(q, 16 * k + 4 * i));
                                a[k] = _mm512_dpbusd_epi32(a[k], c, v);
                            }
                        }
                        let mut dot = _mm512_setzero_si512();
                        for (k, a) in a.into_iter().enumerate() {
                            let s = bytes_i(w.add(64 + (4 * g + k) * 16));
                            let off = _mm512_set1_epi32(32 * *x.sum16.add((b * 4 + g) * 4 + k));
                            dot = _mm512_add_epi32(
                                dot,
                                _mm512_mullo_epi32(_mm512_sub_epi32(a, off), s),
                            );
                        }
                        let dx = _mm512_set1_ps(*x.d.add(b * 4 + g));
                        fa = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), _mm512_mul_ps(d, dx), fa);
                    }
                }
                _mm512_storeu_ps(out.as_mut_ptr(), fa);
            }
        }
    }

    /// 256-bit kernels: a panel is done as two halves of 8 rows. The two copies differ only in
    /// how four unsigned x signed byte products are added into 32-bit lanes.
    macro_rules! ymm {
        ($m:ident, $feat:literal, |$a:ident, $c:ident, $v:ident| $dp:expr) => {
            pub mod $m {
                use super::*;

                #[inline(always)]
                unsafe fn load(p: *const u8) -> __m256i {
                    unsafe { _mm256_loadu_si256(p as *const __m256i) }
                }
                /// 8 f16 values.
                #[inline]
                #[target_feature(enable = $feat)]
                unsafe fn halves(p: *const u8) -> __m256 {
                    unsafe { _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i)) }
                }
                #[inline]
                #[target_feature(enable = $feat)]
                unsafe fn bytes_u(p: *const u8) -> __m256i {
                    unsafe { _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i)) }
                }
                #[inline]
                #[target_feature(enable = $feat)]
                unsafe fn bytes_i(p: *const u8) -> __m256i {
                    unsafe { _mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i)) }
                }
                /// `a + sum of c[j] * v[j]` over each group of four bytes; `c` holds codes of at
                /// most 6 bits, so pairs of products fit 16 bits.
                #[inline]
                #[target_feature(enable = $feat)]
                unsafe fn dp($a: __m256i, $c: __m256i, $v: __m256i) -> __m256i {
                    $dp
                }

                /// Base plane, or base and low plane.
                #[target_feature(enable = $feat)]
                pub unsafe fn nested<const T: usize, const LOW: bool>(
                    base: *const u8,
                    low: *const u8,
                    groups: usize,
                    x: &[Vx; T],
                    out: &mut [[f32; ROWS]; 4],
                ) {
                    unsafe {
                        let m3 = _mm256_set1_epi8(3);
                        let m0f = _mm256_set1_epi8(0x0F);
                        let mcc = _mm256_set1_epi8(0xCCu8 as i8);
                        for half in 0..2 {
                            let mut fa = [_mm256_setzero_ps(); T];
                            for g in 0..groups {
                                let b = base.add(g * ROWS * BASE_GROUP);
                                let l = low.add(g * ROWS * LOW_GROUP);
                                ahead(b, ROWS * BASE_GROUP);
                                if LOW {
                                    ahead(l, ROWS * LOW_GROUP);
                                }
                                let mut a = [_mm256_setzero_si256(); T];
                                for i in 0..4 {
                                    let h = load(b.add(64 + i * 64 + half * 32));
                                    let c = if LOW {
                                        let l = load(l.add(i * 64 + half * 32));
                                        let p = _mm256_or_si256(
                                            _mm256_and_si256(_mm256_slli_epi16::<2>(h), mcc),
                                            _mm256_andnot_si256(mcc, l),
                                        );
                                        let q = _mm256_or_si256(
                                            _mm256_and_si256(h, mcc),
                                            _mm256_andnot_si256(mcc, _mm256_srli_epi16::<2>(l)),
                                        );
                                        [
                                            _mm256_and_si256(p, m0f),
                                            _mm256_and_si256(q, m0f),
                                            _mm256_and_si256(_mm256_srli_epi16::<4>(p), m0f),
                                            _mm256_and_si256(_mm256_srli_epi16::<4>(q), m0f),
                                        ]
                                    } else {
                                        [
                                            _mm256_and_si256(h, m3),
                                            _mm256_and_si256(_mm256_srli_epi16::<2>(h), m3),
                                            _mm256_and_si256(_mm256_srli_epi16::<4>(h), m3),
                                            _mm256_and_si256(_mm256_srli_epi16::<6>(h), m3),
                                        ]
                                    };
                                    for t in 0..T {
                                        let q = x[t].qs.add(g * G);
                                        for k in 0..4 {
                                            let v = _mm256_set1_epi32(four(q, 16 * k + 4 * i));
                                            a[t] = dp(a[t], c[k], v);
                                        }
                                    }
                                }
                                let s = halves(b.add(half * 16));
                                let mut m = halves(b.add(32 + half * 16));
                                let mut s4 = s;
                                if !LOW {
                                    m = _mm256_fmadd_ps(_mm256_set1_ps(1.5), s, m);
                                    s4 = _mm256_mul_ps(s, _mm256_set1_ps(4.0));
                                }
                                for t in 0..T {
                                    let d = *x[t].d.add(g);
                                    let sx = *x[t].sum.add(g) as f32;
                                    let dot = _mm256_cvtepi32_ps(a[t]);
                                    let v = _mm256_fmadd_ps(
                                        dot,
                                        s4,
                                        _mm256_mul_ps(m, _mm256_set1_ps(sx)),
                                    );
                                    fa[t] = _mm256_fmadd_ps(v, _mm256_set1_ps(d), fa[t]);
                                }
                            }
                            for t in 0..T {
                                _mm256_storeu_ps(out[t].as_mut_ptr().add(half * 8), fa[t]);
                            }
                        }
                    }
                }

                /// Dense Q4_K.
                #[target_feature(enable = $feat)]
                pub unsafe fn q4k<const T: usize>(
                    w: *const u8,
                    blocks: usize,
                    x: &[Vx; T],
                    out: &mut [[f32; ROWS]; 4],
                ) {
                    unsafe {
                        let m0f = _mm256_set1_epi8(0x0F);
                        for half in 0..2 {
                            let mut fa = [_mm256_setzero_ps(); T];
                            for b in 0..blocks {
                                let w = w.add(b * Q4K_BLOCK);
                                ahead(w, Q4K_BLOCK);
                                let d = halves(w.add(half * 16));
                                let dmin = halves(w.add(32 + half * 16));
                                for g in 0..4 {
                                    let cp = w.add(320 + g * 512 + half * 32);
                                    let mut a = [[_mm256_setzero_si256(); 2]; T];
                                    for i in 0..8 {
                                        let c = load(cp.add(i * 64));
                                        let lo = _mm256_and_si256(c, m0f);
                                        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(c), m0f);
                                        for t in 0..T {
                                            let q = x[t].qs.add(b * 256 + g * 64);
                                            let v0 = _mm256_set1_epi32(four(q, 4 * i));
                                            let v1 = _mm256_set1_epi32(four(q, 32 + 4 * i));
                                            a[t][0] = dp(a[t][0], lo, v0);
                                            a[t][1] = dp(a[t][1], hi, v1);
                                        }
                                    }
                                    let at =
                                        |o: usize, k: usize| w.add(o + (2 * g + k) * 16 + half * 8);
                                    let ls = [bytes_u(at(64, 0)), bytes_u(at(64, 1))];
                                    let lm = [bytes_u(at(192, 0)), bytes_u(at(192, 1))];
                                    for t in 0..T {
                                        let s16 = x[t].sum16.add((b * 4 + g) * 4);
                                        let s0 = _mm256_set1_epi32(*s16 + *s16.add(1));
                                        let s1 = _mm256_set1_epi32(*s16.add(2) + *s16.add(3));
                                        let dot = _mm256_add_epi32(
                                            _mm256_mullo_epi32(a[t][0], ls[0]),
                                            _mm256_mullo_epi32(a[t][1], ls[1]),
                                        );
                                        let min = _mm256_add_epi32(
                                            _mm256_mullo_epi32(s0, lm[0]),
                                            _mm256_mullo_epi32(s1, lm[1]),
                                        );
                                        let v = _mm256_fmsub_ps(
                                            _mm256_cvtepi32_ps(dot),
                                            d,
                                            _mm256_mul_ps(_mm256_cvtepi32_ps(min), dmin),
                                        );
                                        let dx = _mm256_set1_ps(*x[t].d.add(b * 4 + g));
                                        fa[t] = _mm256_fmadd_ps(v, dx, fa[t]);
                                    }
                                }
                            }
                            for t in 0..T {
                                _mm256_storeu_ps(out[t].as_mut_ptr().add(half * 8), fa[t]);
                            }
                        }
                    }
                }

                /// Dense Q6_K.
                #[target_feature(enable = $feat)]
                pub unsafe fn q6k(w: *const u8, blocks: usize, x: &Vx, out: &mut [f32; ROWS]) {
                    unsafe {
                        let m0f = _mm256_set1_epi8(0x0F);
                        let m30 = _mm256_set1_epi8(0x30);
                        for half in 0..2 {
                            let mut fa = _mm256_setzero_ps();
                            for b in 0..blocks {
                                let w = w.add(b * Q6K_BLOCK);
                                ahead(w, Q6K_BLOCK);
                                let d = halves(w.add(half * 16));
                                for g in 0..4 {
                                    let cp = w.add(320 + g * 768 + half * 32);
                                    let q = x.qs.add(b * 256 + g * 64);
                                    let mut a = [_mm256_setzero_si256(); 4];
                                    for i in 0..4 {
                                        let n0 = load(cp.add(i * 128));
                                        let n1 = load(cp.add(i * 128 + 64));
                                        let h = load(cp.add(512 + i * 64));
                                        let c = [
                                            (n0, _mm256_slli_epi16::<4>(h)),
                                            (n1, _mm256_slli_epi16::<2>(h)),
                                            (_mm256_srli_epi16::<4>(n0), h),
                                            (_mm256_srli_epi16::<4>(n1), _mm256_srli_epi16::<2>(h)),
                                        ];
                                        for (k, (n, h)) in c.into_iter().enumerate() {
                                            let c = _mm256_or_si256(
                                                _mm256_and_si256(n, m0f),
                                                _mm256_and_si256(h, m30),
                                            );
                                            let v = _mm256_set1_epi32(four(q, 16 * k + 4 * i));
                                            a[k] = dp(a[k], c, v);
                                        }
                                    }
                                    let mut dot = _mm256_setzero_si256();
                                    for (k, a) in a.into_iter().enumerate() {
                                        let s = bytes_i(w.add(64 + (4 * g + k) * 16 + half * 8));
                                        let off = 32 * *x.sum16.add((b * 4 + g) * 4 + k);
                                        let a = _mm256_sub_epi32(a, _mm256_set1_epi32(off));
                                        dot = _mm256_add_epi32(dot, _mm256_mullo_epi32(a, s));
                                    }
                                    let dx = _mm256_set1_ps(*x.d.add(b * 4 + g));
                                    fa = _mm256_fmadd_ps(
                                        _mm256_cvtepi32_ps(dot),
                                        _mm256_mul_ps(d, dx),
                                        fa,
                                    );
                                }
                            }
                            _mm256_storeu_ps(out.as_mut_ptr().add(half * 8), fa);
                        }
                    }
                }
            }
        };
    }
    ymm!(avxvnni, "avx2,fma,f16c,avxvnni", |a, c, v| {
        _mm256_dpbusd_avx_epi32(a, c, v)
    });
    ymm!(avx2, "avx2,fma,f16c", |a, c, v| {
        let p = _mm256_madd_epi16(_mm256_maddubs_epi16(c, v), _mm256_set1_epi16(1));
        _mm256_add_epi32(a, p)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{self, dequant_row_nested};

    fn floats(n: usize, mut s: u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
            })
            .collect()
    }

    /// Every instruction set this CPU can run, not only the best one.
    fn isas() -> Vec<Isa> {
        match isa() {
            None => vec![],
            Some(best) => {
                let mut v = vec![Isa::Avx2];
                if quant::has_vnni() {
                    v.push(Isa::AvxVnni);
                }
                if best == Isa::Avx512Vnni {
                    v.push(best);
                }
                v
            }
        }
    }

    /// `out` against dot products of the dequantised rows with the dequantised input.
    fn check(what: &str, rows: &[Vec<f32>], x: &Xq, pick: &[u32], out: &[f32]) {
        for (t, &i) in pick.iter().enumerate() {
            let (qs, d, _) = x.row(i as usize);
            for (r, w) in rows.iter().enumerate() {
                let (mut want, mut size) = (0f64, 0f64);
                for (c, w) in w.iter().enumerate() {
                    let v = *w as f64 * (qs[c] as f32 * d[c / G]) as f64;
                    want += v;
                    size += v.abs();
                }
                let got = out[t * rows.len() + r] as f64;
                assert!(
                    (got - want).abs() <= 2e-6 * size + 1e-9,
                    "{what}, token {t}, row {r}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn nested_panels_match_the_dequantised_weights_on_every_isa() {
        let (rows, cols) = (48usize, 192usize);
        let w = floats(rows * cols, 11);
        let (base, low) = quant::quantize_matrix_nested(&w, rows, cols);
        let (mut pb, mut pl) = (base.clone(), low.clone());
        base_convert(&mut pb, cols, &mut Vec::new(), true);
        low_to_panels(&mut pl, cols, &mut Vec::new());
        assert_ne!(pb, base);
        // vectors out of order, in blocks of one to four
        let x = Xq::new(&floats(7 * cols, 5), 7, cols);
        let pick = [6u32, 0, 3, 2, 5, 1];
        let (rb, rl) = (base.len() / rows, low.len() / rows);
        for isa in isas() {
            for full in [true, false] {
                let deq: Vec<Vec<f32>> = (0..rows)
                    .map(|r| {
                        let mut o = vec![0f32; cols];
                        let l = full.then(|| &low[r * rl..(r + 1) * rl]);
                        dequant_row_nested(&base[r * rb..(r + 1) * rb], l, &mut o);
                        o
                    })
                    .collect();
                for pick in [&pick[..], &pick[..1], &pick[..3]] {
                    let mut out = vec![0f32; pick.len() * rows];
                    run_on(
                        isa,
                        &mut [Job {
                            w: Fmt::Nested(&pb, full.then_some(&pl)),
                            rows,
                            x: &x,
                            pick,
                            out: &mut out,
                        }],
                    );
                    check(&format!("{isa:?} full={full}"), &deq, &x, pick, &out);
                }
            }
        }
        base_convert(&mut pb, cols, &mut Vec::new(), false);
        assert_eq!(pb, base, "back to rows");
    }

    #[cfg(feature = "ggml")]
    #[test]
    fn dense_panels_match_ggml_blocks_on_every_isa() {
        // 35 rows: the last panel is partly empty
        let (rows, cols) = (35usize, 512usize);
        let w = floats(rows * cols, 17);
        let x = Xq::new(&floats(5 * cols, 23), 5, cols);
        let pick = [0u32, 1, 2, 3, 4];
        for t in [GgType::Q4K, GgType::Q6K] {
            let blocks = crate::ggml::quantize(t, &w, rows, cols);
            let rb = crate::ggml::row_bytes(t, cols);
            let mut p = vec![0u8; dense_bytes(t, rows, cols).unwrap()];
            dense_to_panels(t, &blocks, rows, cols, &mut p);
            let deq: Vec<Vec<f32>> = (0..rows)
                .map(|r| {
                    let (mut a, mut b) = (vec![0f32; cols], vec![0f32; cols]);
                    crate::ggml::dequant_row(t, &blocks[r * rb..(r + 1) * rb], &mut a);
                    dequant_dense_row(t, &p, cols, r, &mut b);
                    for (a, b) in a.iter().zip(&b) {
                        assert!((a - b).abs() <= 1e-6, "{t:?} row {r}: {a} vs {b}");
                    }
                    a
                })
                .collect();
            for (isa, k) in isas().into_iter().flat_map(|i| [(i, 5), (i, 3), (i, 2)]) {
                let mut out = vec![0f32; k * rows];
                let job = Job {
                    w: Fmt::Dense(t, &p),
                    rows,
                    x: &x,
                    pick: &pick[..k],
                    out: &mut out,
                };
                run_on(isa, &mut [job]);
                check(&format!("{t:?} {isa:?}"), &deq, &x, &pick[..k], &out);
            }
        }
    }

    #[test]
    fn a_region_runs_jobs_of_different_shapes() {
        let Some(isa) = isa() else { return };
        let shapes = [(16usize, 64usize), (1024, 128), (0, 64), (32, 1024)];
        let xs: Vec<Xq> = shapes
            .iter()
            .map(|&(_, c)| Xq::new(&floats(2 * c, 3), 2, c))
            .collect();
        let ws: Vec<Vec<u8>> = shapes
            .iter()
            .map(|&(r, c)| {
                let mut b = quant::quantize_matrix_nested(&floats(r * c, 7), r, c).0;
                base_convert(&mut b, c, &mut Vec::new(), true);
                b
            })
            .collect();
        let picks: [&[u32]; 4] = [&[1], &[0, 1], &[0], &[]];
        let mut outs: Vec<Vec<f32>> = (0..4)
            .map(|i| vec![f32::NAN; picks[i].len() * shapes[i].0])
            .collect();
        let mut jobs: Vec<Job> = outs
            .iter_mut()
            .enumerate()
            .map(|(i, out)| Job {
                w: Fmt::Nested(&ws[i], None),
                rows: shapes[i].0,
                x: &xs[i],
                pick: picks[i],
                out,
            })
            .collect();
        run_on(isa, &mut jobs);
        drop(jobs);
        assert!(outs.iter().flatten().all(|v| v.is_finite()));
    }
}
