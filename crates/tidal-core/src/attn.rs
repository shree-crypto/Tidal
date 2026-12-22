// SPDX-License-Identifier: AGPL-3.0-only
//! Attention for many queries of one head at once, as a prompt has them.
//!
//! One query at a time, every query unpacks the head's whole KV cache again, so a prompt of `n`
//! tokens unpacks `n * n / 2` positions. Here a tile of keys and values is unpacked once into
//! panels of 16 lanes, and the queries go over it as a matrix product.

use crate::kv::{Fmt, ATTENTION_TILE as TILE, KG, KQ8_GROUP, KQ_GROUP};
use std::arch::x86_64::*;

/// Lanes of a panel.
const W: usize = 16;

/// Attention of `last.len()` queries `q` (each `hd` long) of one head. Query `i` sees positions
/// `0..last[i]`, and `last` ascends. `k` and `v` hold the format and a
/// function giving the head's key or value at a position.
///
/// # Safety
/// The CPU has AVX2, FMA and F16C, and also AVX-512F if `wide`.
pub unsafe fn attend<'a>(
    wide: bool,
    q: &[f32],
    last: &[usize],
    hd: usize,
    k: (Fmt, impl Fn(usize) -> &'a [u8]),
    v: (Fmt, impl Fn(usize) -> &'a [u8]),
    out: &mut [f32],
) {
    if wide {
        attend_avx512(q, last, hd, k, v, out)
    } else {
        attend_avx2(q, last, hd, k, v, out)
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f")]
unsafe fn attend_avx512<'a>(
    q: &[f32],
    last: &[usize],
    hd: usize,
    k: (Fmt, impl Fn(usize) -> &'a [u8]),
    v: (Fmt, impl Fn(usize) -> &'a [u8]),
    out: &mut [f32],
) {
    body::<true>(q, last, hd, k, v, out)
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn attend_avx2<'a>(
    q: &[f32],
    last: &[usize],
    hd: usize,
    k: (Fmt, impl Fn(usize) -> &'a [u8]),
    v: (Fmt, impl Fn(usize) -> &'a [u8]),
    out: &mut [f32],
) {
    body::<false>(q, last, hd, k, v, out)
}

/// The tiled softmax of `KvCache::attend_head`, for several queries. Inlined into the two
/// functions above, whose target features the plain loops are compiled for.
#[inline(always)]
unsafe fn body<'a, const WIDE: bool>(
    q: &[f32],
    last: &[usize],
    hd: usize,
    k: (Fmt, impl Fn(usize) -> &'a [u8]),
    v: (Fmt, impl Fn(usize) -> &'a [u8]),
    out: &mut [f32],
) {
    let nq = last.len();
    assert!(q.len() == nq * hd && out.len() == nq * hd && hd.is_multiple_of(KG));
    out.fill(0.0);
    let scale = 1.0 / (hd as f32).sqrt();
    let (mut keys, mut vals) = (vec![0f32; TILE * hd], vec![0f32; TILE * hd]);
    let mut rows = vec![0f32; W * hd];
    let mut w = vec![0f32; nq * TILE];
    let mut peak = vec![f32::NEG_INFINITY; nq];
    let mut sum = vec![0f32; nq];
    let end = last.last().copied().unwrap_or(0);
    for start in (0..end).step_by(TILE) {
        let len = (end - start).min(TILE);
        // queries that see any of this tile
        let from = last.partition_point(|&l| l <= start);
        for p in 0..len.div_ceil(W) {
            for (r, row) in rows.chunks_exact_mut(hd).enumerate() {
                let t = p * W + r;
                if t < len {
                    unpack(k.0, k.1(start + t), row);
                }
            }
            transpose(&rows, hd, &mut keys[p * W * hd..(p + 1) * W * hd]);
        }
        for t in 0..len {
            unpack(v.0, v.1(start + t), &mut rows[..hd]);
            for (d, x) in rows[..hd].chunks_exact(W).enumerate() {
                let at = d * W * TILE + t * W;
                vals[at..at + W].copy_from_slice(x);
            }
        }
        w[from * TILE..].fill(0.0);
        for (p, keys) in keys.chunks_exact(W * hd).take(len.div_ceil(W)).enumerate() {
            product::<WIDE>(
                &q[from * hd..],
                hd,
                hd,
                keys,
                &mut w[from * TILE + p * W..],
                TILE,
            );
        }
        for i in from..nq {
            let w = &mut w[i * TILE..(i + 1) * TILE];
            let m = (last[i] - start).min(TILE);
            w[m..].fill(f32::NEG_INFINITY);
            let mut next = peak[i];
            for x in &mut w[..m] {
                *x *= scale;
                next = next.max(*x);
            }
            if next == f32::NEG_INFINITY {
                w.fill(0.0);
                continue;
            }
            let old = sum[i] * (peak[i] - next).exp();
            let mut tile = 0f32;
            for c in w.chunks_exact_mut(8) {
                let e = _mm256_sub_ps(_mm256_loadu_ps(c.as_ptr()), _mm256_set1_ps(next));
                _mm256_storeu_ps(c.as_mut_ptr(), crate::quant::exp_avx2(e));
                tile += c.iter().sum::<f32>();
            }
            sum[i] = old + tile;
            peak[i] = next;
            let inverse = sum[i].recip();
            w.iter_mut().for_each(|x| *x *= inverse);
            out[i * hd..(i + 1) * hd]
                .iter_mut()
                .for_each(|x| *x *= old * inverse);
        }
        for (d, vals) in vals.chunks_exact(W * TILE).enumerate() {
            let out = &mut out[from * hd + d * W..];
            product::<WIDE>(&w[from * TILE..], TILE, len, vals, out, hd);
        }
    }
}

/// `c += a * b`: rows of `a` are `lda` apart and `m` long, `b` is one panel of `m` rows of
/// [`W`] lanes, rows of `c` are `ldc` apart. 8 or 6 rows at a time keep the sums in registers.
#[inline(always)]
unsafe fn product<const WIDE: bool>(
    a: &[f32],
    lda: usize,
    m: usize,
    b: &[f32],
    c: &mut [f32],
    ldc: usize,
) {
    let rows = a.len() / lda;
    assert!(m <= lda && b.len() >= m * W && (rows == 0 || c.len() >= (rows - 1) * ldc + W));
    let step = if WIDE { 8 } else { 6 };
    let mut i = 0;
    while i < rows {
        let (a, c) = (a.as_ptr().add(i * lda), c.as_mut_ptr().add(i * ldc));
        i += match (rows - i >= step, WIDE) {
            (true, true) => kernel_avx512::<8>(a, lda, m, b.as_ptr(), c, ldc),
            (false, true) => kernel_avx512::<1>(a, lda, m, b.as_ptr(), c, ldc),
            (true, false) => kernel_avx2::<6>(a, lda, m, b.as_ptr(), c, ldc),
            (false, false) => kernel_avx2::<1>(a, lda, m, b.as_ptr(), c, ldc),
        };
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f")]
unsafe fn kernel_avx512<const R: usize>(
    a: *const f32,
    lda: usize,
    m: usize,
    b: *const f32,
    c: *mut f32,
    ldc: usize,
) -> usize {
    let mut s = [_mm512_setzero_ps(); R];
    for j in 0..m {
        let b = _mm512_loadu_ps(b.add(j * W));
        for (r, s) in s.iter_mut().enumerate() {
            *s = _mm512_fmadd_ps(b, _mm512_set1_ps(*a.add(r * lda + j)), *s);
        }
    }
    for (r, s) in s.into_iter().enumerate() {
        let c = c.add(r * ldc);
        _mm512_storeu_ps(c, _mm512_add_ps(_mm512_loadu_ps(c), s));
    }
    R
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn kernel_avx2<const R: usize>(
    a: *const f32,
    lda: usize,
    m: usize,
    b: *const f32,
    c: *mut f32,
    ldc: usize,
) -> usize {
    let mut s = [[_mm256_setzero_ps(); 2]; R];
    for j in 0..m {
        let b = b.add(j * W);
        let b = [_mm256_loadu_ps(b), _mm256_loadu_ps(b.add(8))];
        for (r, s) in s.iter_mut().enumerate() {
            let a = _mm256_set1_ps(*a.add(r * lda + j));
            s[0] = _mm256_fmadd_ps(b[0], a, s[0]);
            s[1] = _mm256_fmadd_ps(b[1], a, s[1]);
        }
    }
    for (r, s) in s.into_iter().enumerate() {
        for (l, s) in s.into_iter().enumerate() {
            let c = c.add(r * ldc + l * 8);
            _mm256_storeu_ps(c, _mm256_add_ps(_mm256_loadu_ps(c), s));
        }
    }
    R
}

/// `rows` holds [`W`] rows of `hd`; `out[d * W + r] = rows[r * hd + d]`, 8 by 8 at a time.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn transpose(rows: &[f32], hd: usize, out: &mut [f32]) {
    assert!(rows.len() == W * hd && out.len() == W * hd && hd.is_multiple_of(8));
    for (r, d) in [0, 8]
        .into_iter()
        .flat_map(|r| (0..hd).step_by(8).map(move |d| (r, d)))
    {
        let x: [__m256; 8] =
            std::array::from_fn(|i| _mm256_loadu_ps(rows.as_ptr().add((r + i) * hd + d)));
        let y: [__m256; 8] = std::array::from_fn(|i| {
            let (a, b) = (
                x[i / 4 * 4 + i % 4 / 2 * 2],
                x[i / 4 * 4 + i % 4 / 2 * 2 + 1],
            );
            if i % 2 == 0 {
                _mm256_unpacklo_ps(a, b)
            } else {
                _mm256_unpackhi_ps(a, b)
            }
        });
        // z[4 g + c]: column c (and c + 4 in the high half) of rows 4 g .. 4 g + 4
        let z: [__m256; 8] = std::array::from_fn(|i| {
            let (a, b) = (y[i / 4 * 4 + i % 4 / 2], y[i / 4 * 4 + i % 4 / 2 + 2]);
            if i % 2 == 0 {
                _mm256_shuffle_ps::<0x44>(a, b)
            } else {
                _mm256_shuffle_ps::<0xEE>(a, b)
            }
        });
        for c in 0..4 {
            let lo = _mm256_permute2f128_ps::<0x20>(z[c], z[c + 4]);
            let hi = _mm256_permute2f128_ps::<0x31>(z[c], z[c + 4]);
            _mm256_storeu_ps(out.as_mut_ptr().add((d + c) * W + r), lo);
            _mm256_storeu_ps(out.as_mut_ptr().add((d + c + 4) * W + r), hi);
        }
    }
}

/// One packed vector as f32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn unpack(f: Fmt, b: &[u8], out: &mut [f32]) {
    match f {
        Fmt::F32 => {
            for (o, b) in out.iter_mut().zip(b.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*b);
            }
        }
        Fmt::Q8 => {
            for (o, g) in out.chunks_exact_mut(KG).zip(b.as_chunks::<KQ8_GROUP>().0) {
                let head = _mm_cvtph_ps(_mm_loadu_si32(g.as_ptr()));
                let (s, min) = (_mm_cvtss_f32(head), _mm_cvtss_f32(_mm_movehdup_ps(head)));
                for (o, c) in o.iter_mut().zip(&g[4..]) {
                    *o = (*c as f32).mul_add(s, min);
                }
            }
        }
        Fmt::Q4 => {
            for (o, g) in out.chunks_exact_mut(KG).zip(b.as_chunks::<KQ_GROUP>().0) {
                let head = _mm_cvtph_ps(_mm_loadu_si32(g.as_ptr()));
                let s = _mm256_broadcastss_ps(head);
                let min = _mm256_broadcastss_ps(_mm_movehdup_ps(head));
                let c = _mm_loadu_si128(g.as_ptr().add(4) as *const __m128i);
                let m = _mm_set1_epi8(15);
                let (e, d) = (
                    _mm_and_si128(c, m),
                    _mm_and_si128(_mm_srli_epi16::<4>(c), m),
                );
                let (a, b) = (_mm_unpacklo_epi8(e, d), _mm_unpackhi_epi8(e, d));
                for (i, x) in [a, _mm_srli_si128::<8>(a), b, _mm_srli_si128::<8>(b)]
                    .into_iter()
                    .enumerate()
                {
                    let x = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(x));
                    let x = _mm256_fmadd_ps(x, s, min);
                    _mm256_storeu_ps(o.as_mut_ptr().add(i * 8), x);
                }
            }
        }
    }
}
