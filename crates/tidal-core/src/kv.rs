// SPDX-License-Identifier: AGPL-3.0-only
//! KV cache: f32 (exact), or packed (asymmetric, groups of 32 inside each head vector, f16 scale
//! and min) with 8-bit keys and 4-bit values, or 4-bit for both. Attention runs directly on the
//! packed form.

use crate::pool::{pool, SendPtr};
use anyhow::{Context, Result};
use half::f16;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

/// Values per packed KV group (head_dim must be a multiple).
pub const KG: usize = 32;
/// Bytes per 4-bit KV group: f16 scale, f16 min, 16 bytes of codes.
pub(crate) const KQ_GROUP: usize = 4 + KG / 2;
/// Bytes per 8-bit KV group: f16 scale, f16 min, 32 codes.
pub(crate) const KQ8_GROUP: usize = 4 + KG;
/// Most consecutive tokens of a prompt whose attention is computed together.
pub(crate) const RUN: usize = 72;
/// Number of scores held per active attention head.
pub(crate) const ATTENTION_TILE: usize = 128;

/// How a vector of K or V is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fmt {
    F32,
    Q8,
    Q4,
}

impl Fmt {
    /// Bytes per [`KG`] values.
    pub(crate) fn group(self) -> usize {
        match self {
            Self::F32 => 4 * KG,
            Self::Q8 => KQ8_GROUP,
            Self::Q4 => KQ_GROUP,
        }
    }
}

/// Storage format of a KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMode {
    /// f32 per value (exact).
    F32,
    /// Asymmetric 4-bit per value, groups of [`KG`] with f16 scale and min (5 bits per value).
    Q4,
    /// 8-bit keys and 4-bit values, grouped as `Q4` (7 bits per value on average). Models that
    /// normalise their keys can have a few key dimensions tens of times larger than the rest;
    /// 4 bits over that range leave nothing for the others.
    K8V4,
}

impl KvMode {
    /// Parse a CLI value: `k8v4`, `q4` or `f32`. Returns `None` for anything else.
    ///
    /// ```
    /// use tidal_core::kv::KvMode;
    /// assert_eq!(KvMode::parse("k8v4"), Some(KvMode::K8V4));
    /// assert_eq!(KvMode::parse("q4"), Some(KvMode::Q4));
    /// assert_eq!(KvMode::parse("f32"), Some(KvMode::F32));
    /// assert_eq!(KvMode::parse("fp16"), None);
    /// ```
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "f32" => Some(Self::F32),
            "q4" => Some(Self::Q4),
            "k8v4" => Some(Self::K8V4),
            _ => None,
        }
    }

    pub(crate) fn checked_bytes_per_token(self, layers: usize, kv_dim: usize) -> Option<usize> {
        (kv_dim / KG)
            .checked_mul(self.k().group() + self.v().group())?
            .checked_mul(layers)
    }

    fn k(self) -> Fmt {
        match self {
            Self::F32 => Fmt::F32,
            Self::K8V4 => Fmt::Q8,
            Self::Q4 => Fmt::Q4,
        }
    }

    fn v(self) -> Fmt {
        match self {
            Self::F32 => Fmt::F32,
            Self::K8V4 | Self::Q4 => Fmt::Q4,
        }
    }
}

/// Per-session K and V for every layer, optionally starting with shared prefix blocks.
#[derive(Clone)]
pub struct KvCache {
    /// Storage format.
    pub mode: KvMode,
    /// Number of layers.
    pub layers: usize,
    /// Width of K (and of V) per token: `kv_heads * head_dim`.
    pub kv_dim: usize,
    /// Size of one head; a multiple of [`KG`].
    pub head_dim: usize,
    /// positions held; the caller advances it after pushing a token to every layer
    pub len: usize,
    /// read-only prefix blocks shared with other sessions (see `PrefixPool`)
    shared: Vec<Arc<KvBlock>>,
    shared_hashes: Vec<u64>,
    /// private K/V per layer for positions shared_len()..len, in pages of [`BLOCK`] tokens
    k: Vec<Pages>,
    v: Vec<Pages>,
    /// private positions already in this session's snapshot file, so the next
    /// [`KvCache::spill`] can append only what was added since (0: rewrite the file)
    saved: usize,
}

/// One layer's private K (or V), stored in pages of [`BLOCK`] tokens allocated one at a time,
/// as vLLM's PagedAttention does for its KV blocks: memory grows a page at a time instead of
/// doubling, a full page moves to the prefix pool without a copy, and truncation frees whole
/// pages.
#[derive(Clone, Default)]
struct Pages {
    pages: Vec<Vec<u8>>,
    /// bytes in use (a whole number of tokens)
    len: usize,
}

impl Pages {
    /// Room for the next token's `tb` bytes, allocating a page when the last one is full.
    fn push(&mut self, tb: usize) -> &mut [u8] {
        let pb = BLOCK * tb;
        if self.len.is_multiple_of(pb) {
            self.pages.push(Vec::with_capacity(pb));
        }
        self.len += tb;
        let p = self.pages.last_mut().unwrap();
        let at = p.len();
        p.resize(at + tb, 0);
        &mut p[at..at + tb]
    }
    /// Bytes of token `t` (`tb` bytes per token).
    #[inline]
    fn at(&self, t: usize, tb: usize) -> &[u8] {
        let pb = BLOCK * tb;
        let o = t * tb;
        &self.pages[o / pb][o % pb..o % pb + tb]
    }
    /// Keep the first `n` bytes (a whole number of tokens); frees pages past them.
    fn truncate(&mut self, n: usize, tb: usize) {
        let pb = BLOCK * tb;
        self.pages.truncate(n.div_ceil(pb));
        if let Some(p) = self.pages.last_mut() {
            p.truncate(n - (n.div_ceil(pb) - 1) * pb);
        }
        self.len = n.min(self.len);
    }
    /// Bytes allocated (full pages, including the unused end of the last one).
    fn capacity(&self) -> usize {
        self.pages.iter().map(|p| p.capacity()).sum()
    }
    /// Pages holding a copy of `b` (a whole number of tokens).
    fn from_bytes(b: &[u8], tb: usize) -> Self {
        let pages: Vec<Vec<u8>> = b
            .chunks(BLOCK * tb)
            .map(|c| {
                let mut p = Vec::with_capacity(BLOCK * tb);
                p.extend_from_slice(c);
                p
            })
            .collect();
        Self {
            pages,
            len: b.len(),
        }
    }
    /// Remove and return the first page, which must be full.
    fn pop_front(&mut self, tb: usize) -> Vec<u8> {
        let p = self.pages.remove(0);
        debug_assert_eq!(p.len(), BLOCK * tb);
        self.len -= p.len();
        p
    }
}

/// Quantise one K or V vector to 4-bit groups (codes q with x ~= min + q * scale).
pub fn quantize_kv(x: &[f32], out: &mut [u8]) {
    assert!(x.len() >= out.len() / KQ_GROUP * KG);
    #[cfg(target_arch = "x86_64")]
    if crate::quant::has_avx2() {
        // SAFETY: CPU features and lengths checked.
        unsafe { avx2::quantize_kv(x, out) };
        return;
    }
    quantize_kv_scalar(x, out)
}

fn quantize_kv_scalar(x: &[f32], out: &mut [u8]) {
    for (g, o) in out.chunks_exact_mut(KQ_GROUP).enumerate() {
        let v = &x[g * KG..(g + 1) * KG];
        let mn = v.iter().cloned().fold(f32::INFINITY, f32::min);
        let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let s16 = f16::from_f32((mx - mn) / 15.0);
        let m16 = f16::from_f32(mn);
        let (s, m) = (s16.to_f32(), m16.to_f32());
        o[0..2].copy_from_slice(&s16.to_le_bytes());
        o[2..4].copy_from_slice(&m16.to_le_bytes());
        for j in 0..KG / 2 {
            let q = |x: f32| {
                if s > 0.0 {
                    ((x - m) / s + 0.5).floor().clamp(0.0, 15.0) as u8
                } else {
                    0
                }
            };
            o[4 + j] = q(v[2 * j]) | (q(v[2 * j + 1]) << 4);
        }
    }
}

/// Quantise one K vector to 8-bit groups (codes as in [`quantize_kv`], one per byte).
fn quantize_kv8(x: &[f32], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if crate::quant::has_avx2() {
        // SAFETY: CPU features checked.
        unsafe { avx2::quantize_kv8(x, out) };
        return;
    }
    quantize_kv8_body(x, out)
}

#[inline(always)]
fn quantize_kv8_body(x: &[f32], out: &mut [u8]) {
    for (v, o) in x
        .as_chunks::<KG>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<KQ8_GROUP>().0)
    {
        let mn = v.iter().copied().fold(f32::INFINITY, f32::min);
        let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let s16 = f16::from_f32((mx - mn) / 255.0);
        let m16 = f16::from_f32(mn);
        let (s, m) = (s16.to_f32(), m16.to_f32());
        o[0..2].copy_from_slice(&s16.to_le_bytes());
        o[2..4].copy_from_slice(&m16.to_le_bytes());
        for (c, x) in o[4..].iter_mut().zip(v) {
            *c = if s > 0.0 {
                ((x - m) / s + 0.5).floor().clamp(0.0, 255.0) as u8
            } else {
                0
            };
        }
    }
}

/// AVX2 versions of the packed KV code. Safety contract: the CPU has AVX2, FMA and F16C, and the
/// slices have the lengths each function names.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{ATTENTION_TILE, KG, KQ8_GROUP, KQ_GROUP};
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
    }

    /// Scale and min of a group.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn scale_min(p: *const u8) -> (f32, f32) {
        let v = _mm_cvtph_ps(_mm_cvtsi32_si128((p as *const i32).read_unaligned()));
        (_mm_cvtss_f32(v), _mm_cvtss_f32(_mm_movehdup_ps(v)))
    }

    /// The codes of a group as floats: values 0, 2, .., 30 in the first two vectors, 1, 3, .., 31
    /// in the last two (a byte holds an even value's code low and the next odd one's high).
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn codes(p: *const u8) -> [__m256; 4] {
        let c = _mm_loadu_si128(p.add(4) as *const __m128i);
        let m = _mm_set1_epi8(15);
        let (e, o) = (
            _mm_and_si128(c, m),
            _mm_and_si128(_mm_srli_epi16::<4>(c), m),
        );
        [
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(e)),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(e))),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(o)),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(o))),
        ]
    }

    /// The 32 codes of an 8-bit group as floats, in order.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn codes8(p: *const u8) -> [__m256; 4] {
        std::array::from_fn(|i| {
            let c = _mm_loadl_epi64(p.add(4 + 8 * i) as *const __m128i);
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(c))
        })
    }

    /// Bit for bit what the portable loop writes; compiled for AVX2.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn quantize_kv8(x: &[f32], out: &mut [u8]) {
        super::quantize_kv8_body(x, out)
    }

    /// Positions the packed keys and values are fetched ahead of use. One head's values are a few
    /// cache lines in each position's record, a stride the hardware prefetcher does not follow:
    /// at 450 tokens of context, fetching ahead halved attention time.
    const AHEAD: usize = 8;

    /// Fetch every cache line of `b`.
    #[inline(always)]
    fn ahead(b: &[u8]) {
        for o in (0..b.len()).step_by(64).chain(b.len().checked_sub(1)) {
            // SAFETY: SSE is part of x86-64, and `o` is inside `b`.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(b.as_ptr().add(o) as *const i8) }
        }
    }

    /// The attention of one head, as the portable loop in `attend_head` computes it. `k(t)` and
    /// `v(t)` give the head's packed key and value at position `t`: `q.len()` values each.
    /// Keys are 8-bit if `K8`, otherwise 4-bit; values are 4-bit. The running output, and the
    /// query for 4-bit keys, are kept with even and odd elements apart, the order `codes`
    /// unpacks to.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn attend_packed<'a, const K8: bool>(
        q: &[f32],
        n: usize,
        scale: f32,
        k: impl Fn(usize) -> &'a [u8],
        v: impl Fn(usize) -> &'a [u8],
        out: &mut [f32],
    ) {
        let groups = q.len() / KG;
        let mut qs = vec![0f32; q.len()];
        let mut acc = vec![0f32; q.len()];
        let mut mins = vec![0f32; groups];
        let mut qsum = vec![0f32; groups];
        for g in 0..groups {
            for j in 0..KG / 2 {
                qs[g * KG + j] = q[g * KG + 2 * j];
                qs[g * KG + KG / 2 + j] = q[g * KG + 2 * j + 1];
            }
            if K8 {
                qs[g * KG..(g + 1) * KG].copy_from_slice(&q[g * KG..(g + 1) * KG]);
            }
            qsum[g] = q[g * KG..(g + 1) * KG].iter().sum();
        }
        let mut scores = [0f32; ATTENTION_TILE];
        let mut peak = f32::NEG_INFINITY;
        let mut sum = 0f32;
        for start in (0..n).step_by(ATTENTION_TILE) {
            let m = (n - start).min(ATTENTION_TILE);
            let mut next = peak;
            for (i, score) in scores[..m].iter_mut().enumerate() {
                if start + i + AHEAD < n {
                    ahead(k(start + i + AHEAD));
                }
                let p = k(start + i);
                let mut dot = _mm256_setzero_ps();
                let mut base = 0f32;
                for g in 0..groups {
                    let p = p.as_ptr().add(g * if K8 { KQ8_GROUP } else { KQ_GROUP });
                    let (s, min) = scale_min(p);
                    let c = if K8 { codes8(p) } else { codes(p) };
                    let q = qs.as_ptr().add(g * KG);
                    let a = _mm256_mul_ps(c[0], _mm256_loadu_ps(q));
                    let a = _mm256_fmadd_ps(c[1], _mm256_loadu_ps(q.add(8)), a);
                    let b = _mm256_mul_ps(c[2], _mm256_loadu_ps(q.add(16)));
                    let b = _mm256_fmadd_ps(c[3], _mm256_loadu_ps(q.add(24)), b);
                    dot = _mm256_fmadd_ps(_mm256_add_ps(a, b), _mm256_set1_ps(s), dot);
                    base += min * qsum[g];
                }
                *score = (hsum(dot) + base) * scale;
                next = next.max(*score);
            }
            if next == f32::NEG_INFINITY {
                continue;
            }
            // merge normalised outputs, as the portable loop does
            let old_sum = sum * (peak - next).exp();
            let mut tile_sum = 0f32;
            for c in scores[..m].chunks_mut(8) {
                let mut b = [f32::NEG_INFINITY; 8];
                b[..c.len()].copy_from_slice(c);
                let e = _mm256_sub_ps(_mm256_loadu_ps(b.as_ptr()), _mm256_set1_ps(next));
                _mm256_storeu_ps(b.as_mut_ptr(), crate::quant::exp_avx2(e));
                c.copy_from_slice(&b[..c.len()]);
                tile_sum += c.iter().sum::<f32>();
            }
            sum = old_sum + tile_sum;
            peak = next;
            let inverse = sum.recip();
            let old = old_sum * inverse;
            acc.iter_mut().chain(&mut mins).for_each(|x| *x *= old);
            for (i, &score) in scores[..m].iter().enumerate() {
                let w = score * inverse;
                if start + i + AHEAD < n {
                    ahead(v(start + i + AHEAD));
                }
                let p = v(start + i);
                for g in 0..groups {
                    let p = p.as_ptr().add(g * KQ_GROUP);
                    let (s, min) = scale_min(p);
                    mins[g] += w * min;
                    let ws = _mm256_set1_ps(w * s);
                    let a = acc.as_mut_ptr().add(g * KG);
                    for (j, c) in codes(p).into_iter().enumerate() {
                        let a = a.add(j * 8);
                        _mm256_storeu_ps(a, _mm256_fmadd_ps(ws, c, _mm256_loadu_ps(a)));
                    }
                }
            }
        }
        for g in 0..groups {
            for j in 0..KG / 2 {
                out[g * KG + 2 * j] = acc[g * KG + j] + mins[g];
                out[g * KG + 2 * j + 1] = acc[g * KG + KG / 2 + j] + mins[g];
            }
        }
    }

    /// Bit for bit what `quantize_kv_scalar` writes. `x` holds 32 values per 20 bytes of `out`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn quantize_kv(x: &[f32], out: &mut [u8]) {
        for (g, o) in out.chunks_exact_mut(KQ_GROUP).enumerate() {
            let v = x.as_ptr().add(g * KG);
            let v: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(v.add(i * 8)));
            let mn = _mm256_min_ps(_mm256_min_ps(v[0], v[1]), _mm256_min_ps(v[2], v[3]));
            let mx = _mm256_max_ps(_mm256_max_ps(v[0], v[1]), _mm256_max_ps(v[2], v[3]));
            let (mut a, mut b) = ([0f32; 8], [0f32; 8]);
            _mm256_storeu_ps(a.as_mut_ptr(), mn);
            _mm256_storeu_ps(b.as_mut_ptr(), mx);
            let mn = a.into_iter().fold(f32::INFINITY, f32::min);
            let mx = b.into_iter().fold(f32::NEG_INFINITY, f32::max);
            let s16 = half::f16::from_f32((mx - mn) / 15.0);
            let m16 = half::f16::from_f32(mn);
            let s = s16.to_f32();
            o[0..2].copy_from_slice(&s16.to_le_bytes());
            o[2..4].copy_from_slice(&m16.to_le_bytes());
            if s <= 0.0 {
                o[4..].fill(0);
                continue;
            }
            let (s, m) = (_mm256_set1_ps(s), _mm256_set1_ps(m16.to_f32()));
            let q = v.map(|v| {
                let q = _mm256_div_ps(_mm256_sub_ps(v, m), s);
                let q = _mm256_floor_ps(_mm256_add_ps(q, _mm256_set1_ps(0.5)));
                let q = _mm256_min_ps(_mm256_max_ps(q, _mm256_setzero_ps()), _mm256_set1_ps(15.0));
                _mm256_cvttps_epi32(q)
            });
            // 32 codes to bytes, in order; then low nibble even, high nibble odd
            let p = _mm256_packus_epi16(
                _mm256_packs_epi32(q[0], q[1]),
                _mm256_packs_epi32(q[2], q[3]),
            );
            let p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            let n = _mm256_maddubs_epi16(p, _mm256_set1_epi16(0x1001));
            let n = _mm256_permute4x64_epi64::<0b1000>(_mm256_packus_epi16(n, n));
            _mm_storeu_si128(
                o.as_mut_ptr().add(4) as *mut __m128i,
                _mm256_castsi256_si128(n),
            );
        }
    }
}

#[cfg(test)]
fn dequant_kv8(p: &[u8], out: &mut [f32]) {
    for (o, x) in p.chunks_exact(KQ8_GROUP).zip(out.chunks_exact_mut(KG)) {
        let s = f16::from_le_bytes([o[0], o[1]]).to_f32();
        let m = f16::from_le_bytes([o[2], o[3]]).to_f32();
        for (x, &c) in x.iter_mut().zip(&o[4..]) {
            *x = m + c as f32 * s;
        }
    }
}

#[cfg(test)]
fn dequant_kv(p: &[u8], out: &mut [f32]) {
    for (g, o) in p.chunks_exact(KQ_GROUP).enumerate() {
        let s = f16::from_le_bytes([o[0], o[1]]).to_f32();
        let m = f16::from_le_bytes([o[2], o[3]]).to_f32();
        for j in 0..KG / 2 {
            out[g * KG + 2 * j] = m + (o[4 + j] & 15) as f32 * s;
            out[g * KG + 2 * j + 1] = m + (o[4 + j] >> 4) as f32 * s;
        }
    }
}

impl KvCache {
    /// An empty cache. Panics unless `head_dim` is a multiple of [`KG`].
    pub fn new(mode: KvMode, layers: usize, kv_dim: usize, head_dim: usize) -> Self {
        assert!(
            head_dim.is_multiple_of(KG),
            "head_dim {head_dim} is not a multiple of {KG}"
        );
        Self {
            mode,
            layers,
            kv_dim,
            head_dim,
            len: 0,
            shared: Vec::new(),
            shared_hashes: Vec::new(),
            k: vec![Pages::default(); layers],
            v: vec![Pages::default(); layers],
            saved: 0,
        }
    }

    /// Positions held in shared prefix blocks.
    pub fn shared_len(&self) -> usize {
        self.shared.len() * BLOCK
    }

    /// Bytes for one token in one layer: K and V.
    pub fn tok_bytes(&self) -> (usize, usize) {
        let g = self.kv_dim / KG;
        (g * self.mode.k().group(), g * self.mode.v().group())
    }
    /// Bytes for one token across all layers, K and V.
    pub fn bytes_per_token(&self) -> usize {
        self.mode
            .checked_bytes_per_token(self.layers, self.kv_dim)
            .expect("KV bytes per token overflow")
    }
    /// Private bytes held by this session (shared prefix blocks are counted by the pool):
    /// whole pages of [`BLOCK`] tokens, so at most one partly used page per layer for K and V.
    pub fn bytes(&self) -> usize {
        self.k
            .iter()
            .chain(self.v.iter())
            .map(|v| v.capacity())
            .sum()
    }

    /// Private bytes this session needs to hold `extra` more positions (whole pages).
    pub fn bytes_with(&self, extra: usize) -> usize {
        let private = self.len - self.shared_len() + extra;
        private.div_ceil(BLOCK) * BLOCK * self.bytes_per_token()
    }

    /// Append K and V of the next position to `layer`'s private storage. Does not change `len`.
    pub fn push(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        let (kb, vb) = self.tok_bytes();
        for (store, x, tb, fmt) in [
            (&mut self.k[layer], k, kb, self.mode.k()),
            (&mut self.v[layer], v, vb, self.mode.v()),
        ] {
            let slot = store.push(tb);
            match fmt {
                Fmt::F32 => {
                    for (i, f) in x.iter().enumerate() {
                        slot[4 * i..4 * i + 4].copy_from_slice(&f.to_le_bytes());
                    }
                }
                Fmt::Q8 => quantize_kv8(x, slot),
                Fmt::Q4 => quantize_kv(x, slot),
            }
        }
    }

    /// Keep only the first `n` positions (n <= len).
    pub fn truncate(&mut self, n: usize) {
        let (kb, vb) = self.tok_bytes();
        let sl = self.shared_len();
        if n < sl + self.saved {
            // the snapshot holds positions past the new end: the next spill rewrites it
            self.saved = 0;
        }
        if n < sl {
            // copy the kept part of the first dropped shared block into private storage
            let keep = n / BLOCK;
            let rem = n - keep * BLOCK;
            let blk = self.shared[keep].clone();
            for l in 0..self.layers {
                self.k[l] = Pages::from_bytes(&blk.k[l][..rem * kb], kb);
                self.v[l] = Pages::from_bytes(&blk.v[l][..rem * vb], vb);
            }
            self.shared.truncate(keep);
            self.shared_hashes.truncate(keep);
        } else {
            self.k
                .iter_mut()
                .for_each(|s| s.truncate((n - sl) * kb, kb));
            self.v
                .iter_mut()
                .for_each(|s| s.truncate((n - sl) * vb, vb));
        }
        self.len = n;
    }

    #[inline]
    fn k_at(&self, layer: usize, t: usize, tb: usize) -> &[u8] {
        let sl = self.shared.len() * BLOCK;
        if t < sl {
            let o = (t % BLOCK) * tb;
            &self.shared[t / BLOCK].k[layer][o..o + tb]
        } else {
            self.k[layer].at(t - sl, tb)
        }
    }

    #[inline]
    fn v_at(&self, layer: usize, t: usize, tb: usize) -> &[u8] {
        let sl = self.shared.len() * BLOCK;
        if t < sl {
            let o = (t % BLOCK) * tb;
            &self.shared[t / BLOCK].v[layer][o..o + tb]
        } else {
            self.v[layer].at(t - sl, tb)
        }
    }

    /// Attention for one query token over the first `n` cached positions of `layer`.
    /// Scratch per active head is independent of context length.
    /// q: [heads * head_dim], out: [heads * head_dim]
    pub fn attend(&self, layer: usize, q: &[f32], heads: usize, n: usize, out: &mut [f32]) {
        let hd = self.head_dim;
        assert!(q.len() >= heads * hd && out.len() >= heads * hd);
        let out = SendPtr(out.as_mut_ptr());
        pool().run(heads, |h| {
            // SAFETY: head `h`'s part of `out`, checked above; no other chunk touches it.
            let o = unsafe { std::slice::from_raw_parts_mut(out.at(h * hd), hd) };
            self.attend_head(layer, &q[h * hd..(h + 1) * hd], h, heads, n, o);
        });
    }

    /// Head `h` of consecutive tokens: query `i` (`head_dim` long) sees the first `n0 + i`
    /// positions of `layer`. At most [`RUN`] queries. `alone`: give bit for bit what each query
    /// gives in a run of its own, which a decode step with guessed tokens needs: later layers
    /// round to 8 bits and pick experts, so even the last bit of a float can change the text.
    pub(crate) fn attend_run(
        &self,
        layer: usize,
        q: &[f32],
        h: usize,
        heads: usize,
        n0: usize,
        alone: bool,
        out: &mut [f32],
    ) {
        let hd = self.head_dim;
        // for fewer queries of a packed cache, `attend_head` on the packed form is faster
        let min_q = match self.mode {
            KvMode::F32 => 1,
            _ if alone => usize::MAX / hd,
            _ => 4,
        };
        #[cfg(target_arch = "x86_64")]
        if q.len() >= min_q * hd && crate::quant::has_avx2() {
            let (kb, vb) = self.tok_bytes();
            let kvh = self.kv_dim / hd;
            let (hk, hv) = (kb / kvh, vb / kvh);
            let (ak, av) = (h / (heads / kvh) * hk, h / (heads / kvh) * hv);
            let last: Vec<usize> = (0..q.len() / hd).map(|i| n0 + i).collect();
            let wide = crate::panel::isa() == Some(crate::panel::Isa::Avx512Vnni);
            // SAFETY: `has_avx2` and `isa` checked the CPU features.
            unsafe {
                crate::attn::attend(
                    wide,
                    q,
                    &last,
                    hd,
                    (self.mode.k(), |t| &self.k_at(layer, t, kb)[ak..ak + hk]),
                    (self.mode.v(), |t| &self.v_at(layer, t, vb)[av..av + hv]),
                    out,
                )
            };
            return;
        }
        for (i, (q, o)) in q.chunks(hd).zip(out.chunks_mut(hd)).enumerate() {
            self.attend_head(layer, q, h, heads, n0 + i, o);
        }
    }

    /// One head of [`KvCache::attend`]: query `qh` and output `o` are `head_dim` long.
    pub(crate) fn attend_head(
        &self,
        layer: usize,
        qh: &[f32],
        h: usize,
        heads: usize,
        n: usize,
        o: &mut [f32],
    ) {
        let hd = self.head_dim;
        let kvh = self.kv_dim / hd;
        let rep = heads / kvh;
        let (kb, vb) = self.tok_bytes();
        let scale = 1.0 / (hd as f32).sqrt();
        let (kf, vf) = (self.mode.k(), self.mode.v());
        #[cfg(target_arch = "x86_64")]
        if vf == Fmt::Q4 && crate::quant::has_avx2() {
            let part = |f: Fmt| {
                let hb = hd / KG * f.group();
                h / rep * hb..(h / rep + 1) * hb
            };
            let (pk, pv) = (part(kf), part(vf));
            let k = |t: usize| &self.k_at(layer, t, kb)[pk.clone()];
            let v = |t: usize| &self.v_at(layer, t, vb)[pv.clone()];
            // SAFETY: CPU features checked; `k` and `v` return one packed head of `hd` values.
            unsafe {
                if kf == Fmt::Q8 {
                    avx2::attend_packed::<true>(qh, n, scale, k, v, o)
                } else {
                    avx2::attend_packed::<false>(qh, n, scale, k, v, o)
                }
            };
            return;
        }
        {
            let kh = h / rep;
            let mut scores = [0.0f32; ATTENTION_TILE];
            let gpb = hd / KG;
            // The packed dot products share their query sums across tiles.
            let qsum: Vec<f32> = qh.chunks_exact(KG).map(|g| g.iter().sum()).collect();
            let mut peak = f32::NEG_INFINITY;
            let mut sum = 0.0f32;
            o.fill(0.0);

            for start in (0..n).step_by(ATTENTION_TILE) {
                let tile = &mut scores[..(n - start).min(ATTENTION_TILE)];
                for (i, score) in tile.iter_mut().enumerate() {
                    let ks = self.k_at(layer, start + i, kb);
                    let dot = match kf {
                        Fmt::F32 => {
                            let base = kh * hd * 4;
                            qh.iter()
                                .zip(ks[base..base + hd * 4].chunks_exact(4))
                                .map(|(&q, k)| q * f32::from_le_bytes(k.try_into().unwrap()))
                                .sum::<f32>()
                        }
                        Fmt::Q8 => {
                            let ks = &ks[kh * gpb * KQ8_GROUP..];
                            let groups = ks.chunks_exact(KQ8_GROUP).zip(qh.chunks_exact(KG));
                            groups
                                .zip(&qsum)
                                .map(|((o, qq), qs)| {
                                    let gs = f16::from_le_bytes([o[0], o[1]]).to_f32();
                                    let gm = f16::from_le_bytes([o[2], o[3]]).to_f32();
                                    let d: f32 =
                                        o[4..].iter().zip(qq).map(|(&c, q)| c as f32 * q).sum();
                                    gm * qs + gs * d
                                })
                                .sum::<f32>()
                        }
                        Fmt::Q4 => {
                            let base = kh * gpb * KQ_GROUP;
                            let mut dot = 0.0f32;
                            for (g, &qs) in qsum.iter().enumerate() {
                                let o = &ks[base + g * KQ_GROUP..base + (g + 1) * KQ_GROUP];
                                let gs = f16::from_le_bytes([o[0], o[1]]).to_f32();
                                let gm = f16::from_le_bytes([o[2], o[3]]).to_f32();
                                let qq = &qh[g * KG..(g + 1) * KG];
                                let mut d = 0.0f32;
                                for j in 0..KG / 2 {
                                    d += (o[4 + j] & 15) as f32 * qq[2 * j]
                                        + (o[4 + j] >> 4) as f32 * qq[2 * j + 1];
                                }
                                dot += gm * qs + gs * d;
                            }
                            dot
                        }
                    };
                    *score = dot * scale;
                }

                // Merge normalized outputs. Keeping the numerator unnormalized could
                // overflow even when the final weighted average is representable.
                let next = tile.iter().copied().fold(peak, f32::max);
                if next == f32::NEG_INFINITY {
                    continue;
                }
                let old_sum = sum * (peak - next).exp();
                let mut tile_sum = 0.0f32;
                for score in tile.iter_mut() {
                    *score = (*score - next).exp();
                    tile_sum += *score;
                }
                sum = old_sum + tile_sum;
                peak = next;
                let inverse = sum.recip();
                let old_fraction = old_sum * inverse;
                o.iter_mut().for_each(|value| *value *= old_fraction);
                for (i, &score) in tile.iter().enumerate() {
                    let weight = score * inverse;
                    let vs = self.v_at(layer, start + i, vb);
                    match vf {
                        Fmt::F32 => {
                            let base = kh * hd * 4;
                            for (out, value) in
                                o.iter_mut().zip(vs[base..base + hd * 4].chunks_exact(4))
                            {
                                *out += weight * f32::from_le_bytes(value.try_into().unwrap());
                            }
                        }
                        Fmt::Q8 => unreachable!("no mode has 8-bit values"),
                        Fmt::Q4 => {
                            // weight * (min + code * scale) = weight*min + (weight*scale) * code,
                            // straight from the codes: no dequantized copy per position
                            let base = kh * gpb * KQ_GROUP;
                            for (g, og) in o.chunks_exact_mut(KG).enumerate() {
                                let r = &vs[base + g * KQ_GROUP..base + (g + 1) * KQ_GROUP];
                                let ws = weight * f16::from_le_bytes([r[0], r[1]]).to_f32();
                                let wm = weight * f16::from_le_bytes([r[2], r[3]]).to_f32();
                                for (pair, &c) in og.chunks_exact_mut(2).zip(&r[4..KQ_GROUP]) {
                                    pair[0] += wm + ws * (c & 15) as f32;
                                    pair[1] += wm + ws * (c >> 4) as f32;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Write the private part of the cache to a snapshot file and free its memory. Shared prefix
    /// blocks stay in RAM: other sessions use them too. With `incremental`, if this cache was
    /// spilled to (or restored from) `path` before and has only grown since, only the positions
    /// added since are appended (an incremental checkpoint); otherwise the file is rewritten.
    /// Returns the bytes of K and V written.
    ///
    /// File layout: one or more segments, each `shared` (u64: shared positions when written),
    /// `start` and `count` (u64: private positions start..start+count), then K of every layer
    /// and V of every layer for those positions.
    pub fn spill(&mut self, path: &Path, incremental: bool) -> Result<usize> {
        let private = self.len - self.shared_len();
        let mut from = if incremental && self.saved > 0 && self.saved <= private {
            self.saved
        } else {
            0
        };
        let file = match from {
            0 => open_snapshot(path, Open::Create),
            _ => match open_snapshot(path, Open::Append) {
                // the file was deleted since (for example by a discard): write it whole
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    from = 0;
                    open_snapshot(path, Open::Create)
                }
                r => r,
            },
        }
        .with_context(|| format!("write KV snapshot {}", path.display()))?;
        // until this write is known to be whole, the next spill rewrites the file
        self.saved = 0;
        let (n, file) = self.write_segment(file, from)?;
        drop_from_page_cache(&file)?;
        self.saved = private;
        for s in self.k.iter_mut().chain(self.v.iter_mut()) {
            *s = Pages::default();
        }
        Ok(n)
    }

    /// Write the private part of the cache to a file in [`KvCache::spill`]'s layout (one
    /// segment), keeping it in RAM, and sync it to disk (a checkpoint that must survive a crash).
    /// Returns the bytes written.
    pub fn snapshot(&self, path: &Path) -> Result<usize> {
        let file = open_snapshot(path, Open::Create)
            .with_context(|| format!("create KV snapshot {}", path.display()))?;
        let (n, file) = self.write_segment(file, 0)?;
        file.sync_all()
            .with_context(|| format!("sync KV snapshot {}", path.display()))?;
        Ok(n)
    }

    /// Write one segment holding private positions `from..` to `file`.
    fn write_segment(&self, file: std::fs::File, from: usize) -> Result<(usize, std::fs::File)> {
        let (kb, vb) = self.tok_bytes();
        let private = self.len - self.shared_len();
        let mut f = std::io::BufWriter::new(file);
        for x in [self.shared_len(), from, private - from] {
            f.write_all(&(x as u64).to_le_bytes())?;
        }
        let mut n = 0;
        let k = self.k.iter().map(|s| (s, kb));
        for (s, tb) in k.chain(self.v.iter().map(|s| (s, vb))) {
            for t in from..private {
                f.write_all(s.at(t, tb))?;
            }
            n += (private - from) * tb;
        }
        Ok((n, f.into_inner().map_err(|e| e.into_error())?))
    }

    /// Read back a snapshot written by [`KvCache::spill`] or [`KvCache::snapshot`] into this
    /// cache's private part. Returns the bytes of K and V restored. The file stays valid for an
    /// incremental spill.
    pub fn restore(&mut self, path: &Path) -> Result<usize> {
        let file = open_snapshot(path, Open::Read)
            .with_context(|| format!("open KV snapshot {}", path.display()))?;
        let mut left = file.metadata()?.len() as u128;
        let mut f = std::io::BufReader::new(file);
        let ((kb, vb), sl) = (self.tok_bytes(), self.shared_len());
        let bad = || anyhow::anyhow!("KV snapshot {} does not match this cache", path.display());
        let mut k = vec![Pages::default(); self.layers];
        let mut v = vec![Pages::default(); self.layers];
        let (mut private, mut n, mut segments) = (0usize, 0usize, 0usize);
        let mut b8 = [0u8; 8];
        while left > 0 || segments == 0 {
            let mut h = [0usize; 3];
            for x in h.iter_mut() {
                f.read_exact(&mut b8)?;
                *x = u64::from_le_bytes(b8) as usize;
            }
            left = left.checked_sub(24).ok_or_else(bad)?;
            let [shared, start, count] = h;
            // check every size against the file before allocating, so a damaged or swapped file
            // can't ask for more memory than it holds
            let seg = (count as u128) * ((kb + vb) as u128) * self.layers as u128;
            anyhow::ensure!(shared == sl && start == private && seg <= left, bad());
            left -= seg;
            let ks = k.iter_mut().map(|p| (p, kb));
            for (p, tb) in ks.chain(v.iter_mut().map(|p| (p, vb))) {
                for _ in 0..count {
                    f.read_exact(p.push(tb))?;
                }
            }
            private += count;
            n += seg as usize;
            segments += 1;
        }
        self.k = k;
        self.v = v;
        self.len = sl + private;
        self.saved = private;
        Ok(n)
    }
}

/// Write a snapshot through to the device and drop it from the OS page cache: its RAM was lent
/// to the refinement cache, so the page cache must not keep a second copy, and a restore then
/// measures a real device read. Linux only (fdatasync + POSIX_FADV_DONTNEED); elsewhere the OS
/// keeps or evicts the pages as it likes.
fn drop_from_page_cache(f: &std::fs::File) -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        f.sync_data()?;
        // SAFETY: a valid open file descriptor; the call only gives advice and cannot fail
        // unsafely.
        unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = f;
    Ok(())
}

/// How [`open_snapshot`] opens a file.
#[derive(Clone, Copy)]
enum Open {
    Create,
    Append,
    Read,
}

/// Open a KV snapshot for writing (created or truncated) or reading. On Unix the file is
/// private (0600) and a symlink at `path` is refused, so a planted link in a shared spill
/// directory can't redirect the write or the read.
fn open_snapshot(path: &Path, how: Open) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    match how {
        Open::Create => o.write(true).create(true).truncate(true),
        // an incremental spill extends the file it wrote before; it is never created here
        Open::Append => o.append(true),
        Open::Read => o.read(true),
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    o.open(path)
}

// ---------------------------------------------------------------- prefix caching

/// Tokens per shared KV block (vLLM's default block size).
pub const BLOCK: usize = 16;

/// K and V of BLOCK consecutive tokens, all layers. Immutable once built.
pub struct KvBlock {
    k: Vec<Vec<u8>>,
    v: Vec<Vec<u8>>,
    /// hash of the parent block and this block's tokens, compared on every hit: a 64-bit hash
    /// collision (cheap to find for FNV) must not hand one prompt another prompt's KV
    parent: u64,
    toks: Vec<u32>,
}

/// Chained block hash, as in vLLM's `hash_block_tokens`: a block is identified by the hash of its
/// parent block plus its own token ids. Lookups also compare the parent hash and tokens stored
/// in the block, so a hash collision is a miss rather than a wrong prefix.
pub fn block_hash(parent: u64, toks: &[u32]) -> u64 {
    // FNV-1a over (parent, tokens): stable across runs and platforms
    let mut h: u64 = 0xcbf29ce484222325;
    for b in parent.to_le_bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    for t in toks {
        for b in t.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Pool of shared prefix blocks with hash lookup and LRU eviction of blocks no session holds.
/// Design ported from vLLM v1 (vllm/v1/core/block_pool.py, kv_cache_utils.py; Apache-2.0):
/// full blocks are published under a chained hash, a new session reuses the longest cached
/// chain matching its prompt and skips prefill for it, and reference counts keep blocks alive.
pub struct PrefixPool {
    mode: KvMode,
    map: HashMap<u64, (Arc<KvBlock>, u64)>,
    clock: u64,
    /// most blocks kept, held or not
    pub cap_blocks: usize,
    /// Calls to [`PrefixPool::attach`] that reused at least one block.
    pub hits: u64,
    /// Calls to [`PrefixPool::attach`].
    pub lookups: u64,
    /// Positions reused across all hits (prefill skipped for them).
    pub reused_tokens: u64,
}

impl PrefixPool {
    /// An empty pool for caches in format `mode`, keeping at most `cap_blocks` blocks.
    pub fn new(mode: KvMode, cap_blocks: usize) -> Self {
        Self {
            mode,
            map: HashMap::new(),
            clock: 0,
            cap_blocks,
            hits: 0,
            lookups: 0,
            reused_tokens: 0,
        }
    }

    /// Blocks in the pool.
    pub fn blocks(&self) -> usize {
        self.map.len()
    }

    /// RAM held by the pool's blocks.
    pub fn bytes(&self) -> usize {
        self.map
            .values()
            .map(|(b, _)| b.k.iter().chain(b.v.iter()).map(|x| x.len()).sum::<usize>())
            .sum()
    }

    /// Attach the longest cached chain of full blocks that prefixes `prompt` to an empty cache.
    /// At most `max_tokens` positions are attached. Returns the number of positions attached.
    pub fn attach(&mut self, kv: &mut KvCache, prompt: &[u32], max_tokens: usize) -> usize {
        assert!(kv.len == 0 && kv.mode == self.mode);
        self.lookups += 1;
        let mut parent = 0u64;
        for c in prompt.chunks_exact(BLOCK).take(max_tokens / BLOCK) {
            let h = block_hash(parent, c);
            self.clock += 1;
            match self.map.get_mut(&h) {
                Some((b, used)) if b.parent == parent && b.toks == c => {
                    *used = self.clock;
                    kv.shared.push(b.clone());
                    kv.shared_hashes.push(h);
                    parent = h;
                }
                _ => break,
            }
        }
        let n = kv.shared_len();
        kv.len = n;
        if n > 0 {
            self.hits += 1;
            self.reused_tokens += n as u64;
        }
        n
    }

    /// Move the session's completed private blocks into the pool (or onto identical blocks
    /// already there), so later sessions with the same prefix can reuse them.
    pub fn publish(&mut self, kv: &mut KvCache, tokens: &[u32]) {
        if kv.mode != self.mode {
            return;
        }
        let (kb, vb) = kv.tok_bytes();
        while kv.len - kv.shared_len() >= BLOCK && tokens.len() >= kv.shared_len() + BLOCK {
            let start = kv.shared_len();
            let parent = kv.shared_hashes.last().copied().unwrap_or(0);
            let toks = &tokens[start..start + BLOCK];
            let h = block_hash(parent, toks);
            self.clock += 1;
            let clock = self.clock;
            let blk = match self.map.get_mut(&h) {
                Some((b, used)) if b.parent == parent && b.toks == toks => {
                    *used = clock;
                    // identical block already shared: free this session's copy
                    kv.k.iter_mut().for_each(|x| drop(x.pop_front(kb)));
                    kv.v.iter_mut().for_each(|x| drop(x.pop_front(vb)));
                    b.clone()
                }
                // a different block under the same hash: keep this session's KV private
                Some(_) => break,
                None => {
                    let b = Arc::new(KvBlock {
                        k: kv.k.iter_mut().map(|x| x.pop_front(kb)).collect(),
                        v: kv.v.iter_mut().map(|x| x.pop_front(vb)).collect(),
                        parent,
                        toks: toks.to_vec(),
                    });
                    self.map.insert(h, (b.clone(), clock));
                    b
                }
            };
            kv.shared.push(blk);
            kv.shared_hashes.push(h);
            // the private part now starts later: a snapshot of it no longer lines up
            kv.saved = 0;
        }
        self.evict();
    }

    /// Drop least recently used blocks that no session holds, down to `cap_blocks`.
    fn evict(&mut self) {
        if self.map.len() <= self.cap_blocks {
            return;
        }
        let mut free: Vec<(u64, u64)> = self
            .map
            .iter()
            .filter(|(_, (b, _))| Arc::strong_count(b) == 1)
            .map(|(h, (_, u))| (*u, *h))
            .collect();
        free.sort_unstable();
        for (_, h) in free {
            if self.map.len() <= self.cap_blocks {
                break;
            }
            self.map.remove(&h);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q4_attention_close_to_f32() {
        let (layers, kvd, hd, heads, n) = (1, 64, 32, 4, 9);
        let mut a = KvCache::new(KvMode::F32, layers, kvd, hd);
        let mut b = KvCache::new(KvMode::Q4, layers, kvd, hd);
        let mut s = 7u32;
        let mut r = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for _ in 0..n {
            let k: Vec<f32> = (0..kvd).map(|_| r()).collect();
            let v: Vec<f32> = (0..kvd).map(|_| r()).collect();
            a.push(0, &k, &v);
            b.push(0, &k, &v);
        }
        let q: Vec<f32> = (0..heads * hd).map(|_| r() * 4.0).collect();
        let mut oa = vec![0f32; heads * hd];
        let mut ob = vec![0f32; heads * hd];
        a.attend(0, &q, heads, n, &mut oa);
        b.attend(0, &q, heads, n, &mut ob);
        for i in 0..oa.len() {
            assert!((oa[i] - ob[i]).abs() < 0.05, "{} {}", oa[i], ob[i]);
        }
        let dir = std::env::temp_dir().join(format!("tidal-kv-{}", std::process::id()));
        b.len = n;
        b.spill(&dir, false).unwrap();
        b.restore(&dir).unwrap();
        let mut oc = vec![0f32; heads * hd];
        b.attend(0, &q, heads, n, &mut oc);
        assert_eq!(ob, oc);
        std::fs::remove_file(&dir).ok();
    }

    /// Looking one record up among a thousand similar ones: every key is a shared part, with two
    /// dimensions far larger than the rest as models that normalise their keys have, plus a small
    /// part of its own. The default cache must find the record as surely as exact KV does. With
    /// 4-bit keys it does not, which perplexity on ordinary text hardly shows.
    #[test]
    fn default_kv_finds_one_record_among_a_thousand() {
        let (hd, n) = (64, 1000);
        let mut s = 11u32;
        let mut r = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let own: Vec<f32> = (0..n * hd).map(|_| r()).collect();
        let key = |t: usize| -> Vec<f32> {
            let mut k = own[t * hd..(t + 1) * hd].to_vec();
            (k[3], k[40]) = (12.0, -9.0);
            k
        };
        let odds = |mode: KvMode, at: usize| -> f32 {
            let mut c = KvCache::new(mode, 1, hd, hd);
            for t in 0..n {
                c.push(0, &key(t), &vec![(t == at) as u32 as f32; hd]);
            }
            let mut q = key(at);
            (q[3], q[40]) = (0.0, 0.0);
            q.iter_mut().for_each(|x| *x *= 16.0);
            let mut o = vec![0f32; hd];
            c.attend(0, &q, 1, n, &mut o);
            o[0]
        };
        let worst = |mode| {
            (0..20).fold(0f32, |w, i| {
                let at = i * 49 + 7;
                w.max((odds(KvMode::F32, at).ln() - odds(mode, at).ln()).abs())
            })
        };
        let (k8, q4) = (worst(KvMode::K8V4), worst(KvMode::Q4));
        eprintln!("{} {k8} {q4}", odds(KvMode::F32, 7));
        assert!(k8 < 0.1, "8-bit keys change the odds by e^{k8}");
        assert!(
            q4 > 5.0 * k8,
            "this test no longer tells the formats apart: {q4}"
        );
    }

    #[test]
    fn attention_does_not_overflow_an_unnormalized_value_sum() {
        let mut cache = KvCache::new(KvMode::F32, 1, KG, KG);
        for _ in 0..ATTENTION_TILE + 1 {
            cache.push(0, &[0.0; KG], &[1e38; KG]);
        }
        let mut got = [0.0; KG];
        cache.attend(0, &[0.0; KG], 1, ATTENTION_TILE + 1, &mut got);
        assert!(got.iter().all(|&v| ((v / 1e38) - 1.0).abs() < 1e-5));
    }

    #[test]
    fn tiled_attention_matches_dense_reference_across_tiles() {
        let n = ATTENTION_TILE * 2 + 13;
        let head_dim = KG;
        let heads = 4;
        for mode in [KvMode::F32, KvMode::Q4, KvMode::K8V4] {
            let mut cache = KvCache::new(mode, 1, 2 * head_dim, head_dim);
            for t in 0..n {
                let tile_peak = if t / ATTENTION_TILE == 1 { 0.18 } else { 0.0 };
                let key: Vec<f32> = (0..2 * head_dim)
                    .map(|i| tile_peak + ((3 * t + i) % 17) as f32 / 16.0)
                    .collect();
                let value: Vec<f32> = (0..2 * head_dim)
                    .map(|i| {
                        ((19 * t + 5 * i) % 113) as f32 / 57.0 - 1.0 + (t / ATTENTION_TILE) as f32
                    })
                    .collect();
                cache.push(0, &key, &value);
            }
            cache.len = n;
            let tokens: Vec<u32> = (0..n as u32).collect();
            // Cover shared blocks and a private tail in the same attention query.
            PrefixPool::new(mode, n).publish(&mut cache, &tokens);
            let q: Vec<f32> = (0..heads * head_dim)
                .map(|i| 1.0 + (i % 7) as f32 / 4.0)
                .collect();
            let mut got = vec![0.0; q.len()];
            cache.attend(0, &q, heads, n, &mut got);

            let unpack = |fmt: Fmt, bytes: &[u8]| {
                let mut result = vec![0.0; 2 * head_dim];
                match fmt {
                    Fmt::F32 => {
                        for (o, b) in result.iter_mut().zip(bytes.chunks_exact(4)) {
                            *o = f32::from_le_bytes(b.try_into().unwrap());
                        }
                    }
                    Fmt::Q8 => dequant_kv8(bytes, &mut result),
                    Fmt::Q4 => dequant_kv(bytes, &mut result),
                }
                result
            };
            let (kb, vb) = cache.tok_bytes();
            for h in 0..heads {
                let start = (h / 2) * head_dim;
                let mut logits = Vec::new();
                let mut values = Vec::new();
                for t in 0..n {
                    let k = unpack(mode.k(), cache.k_at(0, t, kb));
                    let score: f64 = q[h * head_dim..(h + 1) * head_dim]
                        .iter()
                        .zip(&k[start..start + head_dim])
                        .map(|(&q, &k)| f64::from(q) * f64::from(k))
                        .sum();
                    logits.push(score / (head_dim as f64).sqrt());
                    values.push(unpack(mode.v(), cache.v_at(0, t, vb)));
                }
                let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = logits.iter().map(|s| (s - peak).exp()).collect();
                let den: f64 = weights.iter().sum();
                for i in 0..head_dim {
                    let want: f64 = weights
                        .iter()
                        .zip(&values)
                        .map(|(&p, v)| p * f64::from(v[start + i]) / den)
                        .sum();
                    assert!((f64::from(got[h * head_dim + i]) - want).abs() < 5e-5);
                }
            }
        }
    }

    #[test]
    fn a_run_of_queries_matches_one_query_at_a_time() {
        // runs that start and end inside, at the edge of and across tiles, and both row counts
        // of the kernels (whole blocks of 6 or 8 rows, and what is left)
        let (kvd, hd, heads) = (64, 32, 4);
        for mode in [KvMode::F32, KvMode::Q4, KvMode::K8V4] {
            let mut c = cache_with(mode, 1, 2 * ATTENTION_TILE + 40, 7);
            let toks: Vec<u32> = (0..c.len as u32).collect();
            let shared = 3 * BLOCK + 5;
            PrefixPool::new(mode, 64).publish(&mut c, &toks[..shared]);
            assert_eq!((c.kv_dim, c.shared_len()), (kvd, 3 * BLOCK));
            for (n0, run) in [
                (1, RUN),
                (ATTENTION_TILE - 3, 23),
                (2 * ATTENTION_TILE, 6),
                (9, 1),
            ] {
                let q: Vec<f32> = (0..run * hd)
                    .map(|i| ((i * 31 % 101) as f32 - 50.0) / 20.0)
                    .collect();
                for h in 0..heads {
                    let (mut got, mut want) = (vec![0f32; q.len()], vec![0f32; q.len()]);
                    c.attend_run(0, &q, h, heads, n0, false, &mut got);
                    for (i, (q, o)) in q.chunks(hd).zip(want.chunks_mut(hd)).enumerate() {
                        c.attend_head(0, q, h, heads, n0 + i, o);
                    }
                    for (g, w) in got.iter().zip(&want) {
                        assert!((g - w).abs() < 2e-5, "{mode:?} n0 {n0} run {run}: {g} {w}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_few_large_key_dimensions_do_not_drown_the_rest() {
        // the shape QK-norm models give their keys: one dimension of a group 40 times the others
        let x: Vec<f32> = (0..KG)
            .map(|i| {
                if i == 5 {
                    80.0
                } else {
                    (i as f32 - 16.0) / 8.0
                }
            })
            .collect();
        let worst = |y: &[f32]| {
            x.iter()
                .zip(y)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max)
        };
        let (mut p, mut y) = (vec![0u8; KQ8_GROUP], vec![0f32; KG]);
        quantize_kv8(&x, &mut p);
        dequant_kv8(&p, &mut y);
        assert!(worst(&y) < 0.17, "{}", worst(&y));
        let mut p = vec![0u8; KQ_GROUP];
        quantize_kv(&x, &mut p);
        dequant_kv(&p, &mut y);
        assert!(worst(&y) > 1.0);
    }

    #[test]
    fn prefix_blocks_are_shared_and_exact() {
        let (layers, kvd, hd, heads) = (2, 64, 32, 4);
        let n = 3 * BLOCK + 5;
        let toks: Vec<u32> = (0..n as u32).collect();
        let mut s = 11u32;
        let mut r = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        let kvs: Vec<(Vec<f32>, Vec<f32>)> = (0..n)
            .map(|_| {
                (
                    (0..kvd).map(|_| r()).collect(),
                    (0..kvd).map(|_| r()).collect(),
                )
            })
            .collect();
        let q: Vec<f32> = (0..heads * hd).map(|_| r() * 4.0).collect();
        let mut pool = PrefixPool::new(KvMode::Q4, 64);
        let fill = |c: &mut KvCache, from: usize| {
            for (k, v) in &kvs[from..] {
                for l in 0..layers {
                    c.push(l, k, v);
                }
                c.len += 1;
            }
        };
        let mut a = KvCache::new(KvMode::Q4, layers, kvd, hd);
        fill(&mut a, 0);
        let mut want = vec![0f32; heads * hd];
        a.attend(1, &q, heads, n, &mut want);
        pool.publish(&mut a, &toks);
        assert_eq!(a.shared_len(), 3 * BLOCK);
        let mut got = vec![0f32; heads * hd];
        a.attend(1, &q, heads, n, &mut got);
        assert_eq!(want, got);
        // a second session reuses the 3 blocks and computes only the tail
        let mut b = KvCache::new(KvMode::Q4, layers, kvd, hd);
        let m = pool.attach(&mut b, &toks, n - 1);
        assert_eq!(m, 3 * BLOCK);
        fill(&mut b, m);
        let mut gb = vec![0f32; heads * hd];
        b.attend(1, &q, heads, n, &mut gb);
        assert_eq!(want, gb);
        assert!(b.bytes() < a.bytes() + 1);
        // truncating into the shared region keeps results exact
        b.truncate(BLOCK + 3);
        let mut c = KvCache::new(KvMode::Q4, layers, kvd, hd);
        for (k, v) in &kvs[..BLOCK + 3] {
            for l in 0..layers {
                c.push(l, k, v);
            }
            c.len += 1;
        }
        let (mut x, mut y) = (vec![0f32; heads * hd], vec![0f32; heads * hd]);
        b.attend(0, &q, heads, BLOCK + 3, &mut x);
        c.attend(0, &q, heads, BLOCK + 3, &mut y);
        assert_eq!(x, y);
    }

    fn cache_with(mode: KvMode, layers: usize, n: usize, seed: u32) -> KvCache {
        let (kvd, hd) = (64, 32);
        let mut c = KvCache::new(mode, layers, kvd, hd);
        let mut s = seed;
        for _ in 0..n {
            for l in 0..layers {
                let mut r = || {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    (s >> 8) as f32 / (1 << 24) as f32 - 0.5
                };
                let k: Vec<f32> = (0..kvd).map(|_| r()).collect();
                let v: Vec<f32> = (0..kvd).map(|_| r()).collect();
                c.push(l, &k, &v);
            }
            c.len += 1;
        }
        c
    }

    fn attend_all(c: &KvCache, n: usize) -> Vec<f32> {
        let (heads, hd) = (4, 32);
        let q: Vec<f32> = (0..heads * hd)
            .map(|i| ((i * 7 % 13) as f32 - 6.0) / 3.0)
            .collect();
        let mut out = Vec::new();
        for l in 0..c.layers {
            let mut o = vec![0f32; heads * hd];
            c.attend(l, &q, heads, n, &mut o);
            out.extend(o);
        }
        out
    }

    #[test]
    fn mode_names_and_sizes() {
        assert_eq!(KvMode::parse("f32"), Some(KvMode::F32));
        assert_eq!(KvMode::parse("q4"), Some(KvMode::Q4));
        assert_eq!(KvMode::parse("q8"), None);
        let f = KvCache::new(KvMode::F32, 3, 128, 64);
        let q = KvCache::new(KvMode::Q4, 3, 128, 64);
        assert_eq!(f.tok_bytes(), (512, 512));
        // 4 groups of 32 values, each 16 bytes of codes + f16 scale + f16 min
        assert_eq!(q.tok_bytes(), (4 * 20, 4 * 20));
        // keys: 32 bytes of codes
        let m = KvCache::new(KvMode::K8V4, 3, 128, 64);
        assert_eq!(m.tok_bytes(), (4 * 36, 4 * 20));
        assert_eq!(m.bytes_per_token(), 3 * (144 + 80));
        assert_eq!(q.bytes_per_token(), 2 * 3 * 80);
    }

    #[test]
    fn simd_kv_code_matches_the_portable_code() {
        // codes bit for bit, including a constant and an all-zero group
        let mut x: Vec<f32> = (0..KG * 40)
            .map(|i| ((i * 7919 % 1009) as f32 / 300.0 - 1.7) * (1.0 + (i / KG) as f32))
            .collect();
        x[KG..2 * KG].fill(0.3);
        x[2 * KG..3 * KG].fill(0.0);
        let (mut a, mut b) = (vec![0u8; 40 * KQ_GROUP], vec![0u8; 40 * KQ_GROUP]);
        quantize_kv(&x, &mut a);
        quantize_kv_scalar(&x, &mut b);
        assert_eq!(a, b);
        let (mut a, mut b) = (vec![0u8; 40 * KQ8_GROUP], vec![0u8; 40 * KQ8_GROUP]);
        quantize_kv8(&x, &mut a);
        quantize_kv8_body(&x, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn q4_quantization_is_exact_for_constant_groups() {
        let x = vec![0.75f32; KG * 2];
        let mut p = vec![0u8; 2 * KQ_GROUP];
        quantize_kv(&x, &mut p);
        let mut back = vec![0f32; KG * 2];
        dequant_kv(&p, &mut back);
        assert_eq!(back, x);
    }

    #[test]
    fn spill_and_restore_round_trip() {
        for mode in [KvMode::F32, KvMode::Q4, KvMode::K8V4] {
            let mut c = cache_with(mode, 2, 21, 5);
            let want = attend_all(&c, 21);
            let path = std::env::temp_dir()
                .join(format!("tidal-kv-spill-{}-{mode:?}", std::process::id()));
            let n = c.spill(&path, false).unwrap();
            assert_eq!(n, 21 * c.bytes_per_token());
            assert_eq!(c.bytes(), 0, "{mode:?}: spill frees the private KV");
            c.len = 0;
            assert_eq!(c.restore(&path).unwrap(), n);
            assert_eq!(c.len, 21);
            assert_eq!(attend_all(&c, 21), want, "{mode:?}");
            std::fs::remove_file(&path).ok();
        }
    }

    #[test]
    fn incremental_spill_appends_only_new_positions() {
        let full = cache_with(KvMode::F32, 2, 30, 5);
        let mut c = cache_with(KvMode::F32, 2, 30, 5);
        c.truncate(21);
        let bpt = c.bytes_per_token();
        let path = std::env::temp_dir().join(format!("tidal-kv-incr-{}", std::process::id()));
        assert_eq!(
            c.spill(&path, true).unwrap(),
            21 * bpt,
            "first spill writes everything"
        );
        c.len = 0;
        c.restore(&path).unwrap();
        // grow by 9 positions copied from `full`
        let (tb, _) = c.tok_bytes();
        let f32s = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect()
        };
        for t in 21..30 {
            for l in 0..2 {
                let (k, v) = (f32s(full.k_at(l, t, tb)), f32s(full.v_at(l, t, tb)));
                c.push(l, &k, &v);
            }
            c.len += 1;
        }
        assert_eq!(
            c.spill(&path, true).unwrap(),
            9 * bpt,
            "second spill appends 9"
        );
        c.len = 0;
        assert_eq!(c.restore(&path).unwrap(), 30 * bpt);
        assert_eq!(c.len, 30);
        assert_eq!(attend_all(&c, 30), attend_all(&full, 30));
        // truncating below what the file holds forces a full rewrite
        c.truncate(10);
        assert_eq!(c.spill(&path, true).unwrap(), 10 * bpt);
        c.len = 0;
        c.restore(&path).unwrap();
        assert_eq!(c.len, 10);
        // a full (non-incremental) spill always rewrites
        assert_eq!(c.spill(&path, false).unwrap(), 10 * bpt);
        // a file deleted since (a discard) is rewritten whole, not appended to
        c.len = 0;
        c.restore(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(c.spill(&path, true).unwrap(), 10 * bpt);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn truncate_matches_a_shorter_cache() {
        let mut long = cache_with(KvMode::K8V4, 2, 30, 9);
        let short = cache_with(KvMode::K8V4, 2, 12, 9);
        long.truncate(12);
        assert_eq!(long.len, 12);
        assert_eq!(attend_all(&long, 12), attend_all(&short, 12));
    }

    #[test]
    fn block_hash_is_chained_and_stable() {
        let t: Vec<u32> = (0..BLOCK as u32).collect();
        assert_eq!(block_hash(0, &t), block_hash(0, &t));
        assert_ne!(block_hash(0, &t), block_hash(1, &t));
        let mut t2 = t.clone();
        t2[BLOCK - 1] += 1;
        assert_ne!(block_hash(0, &t), block_hash(0, &t2));
        // FNV-1a of nothing but the parent bytes: fixed across platforms and runs
        assert_eq!(block_hash(0, &[]), 0xa8c7f832281a39c5);
    }

    #[test]
    fn pool_evicts_only_unheld_blocks_lru_first() {
        let n = 4 * BLOCK;
        let toks_a: Vec<u32> = (0..n as u32).collect();
        let toks_b: Vec<u32> = (1000..1000 + n as u32).collect();
        let mut pool = PrefixPool::new(KvMode::Q4, 4);
        // a holds its 4 blocks: nothing can be evicted while it lives
        let mut a = cache_with(KvMode::Q4, 1, n, 1);
        pool.publish(&mut a, &toks_a);
        assert_eq!(pool.blocks(), 4);
        let mut b = cache_with(KvMode::Q4, 1, n, 2);
        pool.publish(&mut b, &toks_b);
        assert_eq!(pool.blocks(), 8, "held blocks stay over the cap");
        assert!(pool.bytes() > 0);
        // once a is gone its blocks are free, and they are the least recently used
        drop(a);
        drop(b);
        let mut c = cache_with(KvMode::Q4, 1, 2 * BLOCK, 3);
        pool.publish(&mut c, &toks_b[..2 * BLOCK]);
        assert_eq!(pool.blocks(), 4);
        let mut probe = KvCache::new(KvMode::Q4, 1, 64, 32);
        assert_eq!(
            pool.attach(&mut probe, &toks_a, n),
            0,
            "a's blocks were evicted"
        );
        let mut probe = KvCache::new(KvMode::Q4, 1, 64, 32);
        assert_eq!(pool.attach(&mut probe, &toks_b, n), 4 * BLOCK);
        assert_eq!(pool.lookups, 2);
        assert_eq!(pool.hits, 1);
    }

    #[test]
    fn publish_ignores_a_cache_of_another_format() {
        let toks: Vec<u32> = (0..2 * BLOCK as u32).collect();
        let mut pool = PrefixPool::new(KvMode::Q4, 8);
        let mut f = cache_with(KvMode::F32, 1, 2 * BLOCK, 4);
        pool.publish(&mut f, &toks);
        assert_eq!(pool.blocks(), 0);
        assert_eq!(f.shared_len(), 0);
    }

    #[test]
    fn restore_rejects_snapshots_that_do_not_fit() {
        let mut c = cache_with(KvMode::Q4, 2, 21, 5);
        let path = std::env::temp_dir().join(format!("tidal-kv-bad-{}", std::process::id()));
        c.spill(&path, false).unwrap();
        let good = std::fs::read(&path).unwrap();
        // a huge first record length must not be allocated
        let mut huge = good.clone();
        huge[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        std::fs::write(&path, &huge).unwrap();
        assert!(c.restore(&path).is_err());
        // a position count that disagrees with the records
        let mut more = good.clone();
        more[..8].copy_from_slice(&22u64.to_le_bytes());
        std::fs::write(&path, &more).unwrap();
        assert!(c.restore(&path).is_err());
        // truncated
        std::fs::write(&path, &good[..good.len() - 1]).unwrap();
        assert!(c.restore(&path).is_err());
        std::fs::write(&path, &good).unwrap();
        assert_eq!(c.restore(&path).unwrap(), 21 * c.bytes_per_token());
        std::fs::remove_file(&path).ok();
    }

    #[cfg(unix)]
    #[test]
    fn spill_refuses_a_planted_symlink() {
        let dir = std::env::temp_dir().join(format!("tidal-kv-link-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let victim = dir.join("victim");
        std::fs::write(&victim, b"keep").unwrap();
        let link = dir.join("agent0.kv");
        std::os::unix::fs::symlink(&victim, &link).unwrap();
        let mut c = cache_with(KvMode::Q4, 2, 3, 1);
        assert!(c.spill(&link, false).is_err());
        assert_eq!(std::fs::read(&victim).unwrap(), b"keep");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prefix_hash_collision_is_a_miss() {
        let a: Vec<u32> = (0..BLOCK as u32 + 1).collect();
        let b: Vec<u32> = (100..100 + BLOCK as u32 + 1).collect();
        let mut pool = PrefixPool::new(KvMode::Q4, 64);
        let mut c = cache_with(KvMode::Q4, 2, BLOCK + 1, 3);
        pool.publish(&mut c, &a);
        assert_eq!(c.shared_len(), BLOCK);
        // file prompt a's block under prompt b's hash, as a collision would
        let ha = block_hash(0, &a[..BLOCK]);
        let blk = pool.map.remove(&ha).unwrap();
        pool.map.insert(block_hash(0, &b[..BLOCK]), blk);
        let mut d = KvCache::new(KvMode::Q4, 2, 64, 32);
        assert_eq!(pool.attach(&mut d, &b, b.len() - 1), 0);
        // and publishing b doesn't reuse a's block either
        let mut e = cache_with(KvMode::Q4, 2, BLOCK + 1, 4);
        pool.publish(&mut e, &b);
        assert_eq!(e.shared_len(), 0);
    }
}
