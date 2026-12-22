// SPDX-License-Identifier: AGPL-3.0-only
//! Dense matrix kernels from llama.cpp's ggml (vendored in vendor/ggml, MIT), called over FFI.
//!
//! Tidal keeps its own nested format for experts (base plane in RAM, refinement plane on SSD).
//! Dense weights (attention, embeddings, lm_head) can instead be stored as ggml blocks
//! (Q8_0, Q4_K, Q6_K) and multiplied with ggml's tuned kernels.

use std::sync::OnceLock;

/// ggml block types Tidal can store. Values are the ids the C shim expects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgType {
    Q8_0 = 0,
    Q4K = 1,
    Q6K = 2,
}

impl GgType {
    /// Weights per block.
    pub fn block(self) -> usize {
        match self {
            GgType::Q8_0 => 32,
            _ => 256,
        }
    }
}

#[cfg(feature = "ggml")]
mod ffi {
    extern "C" {
        pub fn tidal_ggml_init();
        pub fn tidal_ggml_row_size(t: i32, n: i64) -> usize;
        pub fn tidal_ggml_act_row_size(t: i32, n: i64) -> usize;
        pub fn tidal_ggml_quantize(t: i32, src: *const f32, dst: *mut u8, rows: i64, cols: i64);
        pub fn tidal_ggml_dequant_row(t: i32, src: *const u8, dst: *mut f32, n: i64);
        pub fn tidal_ggml_quantize_act(t: i32, simd: i32, x: *const f32, dst: *mut u8, n: i64);
        pub fn tidal_ggml_dot(t: i32, simd: i32, n: i32, w: *const u8, xq: *const u8) -> f32;
    }
}

/// True when the ggml kernels were compiled in.
pub fn available() -> bool {
    cfg!(feature = "ggml")
}

#[cfg(feature = "ggml")]
fn init() -> i32 {
    static S: OnceLock<i32> = OnceLock::new();
    *S.get_or_init(|| {
        unsafe { ffi::tidal_ggml_init() };
        #[cfg(all(target_arch = "x86_64", tidal_ggml_simd))]
        {
            if std::env::var("TIDAL_NO_SIMD").is_err()
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
                && is_x86_feature_detected!("f16c")
                && is_x86_feature_detected!("bmi2")
            {
                return 1;
            }
            0
        }
        #[cfg(not(all(target_arch = "x86_64", tidal_ggml_simd)))]
        {
            1
        }
    })
}

#[cfg(not(feature = "ggml"))]
fn init() -> i32 {
    panic!("this build of Tidal has no ggml kernels; repack with --dense q8 or bf16")
}

pub fn row_bytes(t: GgType, cols: usize) -> usize {
    assert!(
        cols % t.block() == 0,
        "{cols} columns is not a multiple of {}",
        t.block()
    );
    #[cfg(feature = "ggml")]
    unsafe {
        init();
        ffi::tidal_ggml_row_size(t as i32, cols as i64)
    }
    #[cfg(not(feature = "ggml"))]
    {
        init();
        0
    }
}

/// Quantize a row-major f32 matrix to ggml blocks.
pub fn quantize(t: GgType, w: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let rb = row_bytes(t, cols);
    let mut out = vec![0u8; rb * rows];
    #[cfg(feature = "ggml")]
    {
        use rayon::prelude::*;
        out.par_chunks_mut(rb * 64).enumerate().for_each(|(c, o)| {
            let r0 = c * 64;
            let rn = o.len() / rb;
            unsafe {
                ffi::tidal_ggml_quantize(
                    t as i32,
                    w[r0 * cols..].as_ptr(),
                    o.as_mut_ptr(),
                    rn as i64,
                    cols as i64,
                )
            };
        });
    }
    out
}

pub fn dequant_row(t: GgType, row: &[u8], out: &mut [f32]) {
    #[cfg(feature = "ggml")]
    unsafe {
        init();
        ffi::tidal_ggml_dequant_row(t as i32, row.as_ptr(), out.as_mut_ptr(), out.len() as i64)
    }
    #[cfg(not(feature = "ggml"))]
    {
        let _ = (t, row, out);
        init();
    }
}

/// out[b][r] = W[r] . x[b] for a ggml-quantized matrix, parallel over rows.
pub fn matmul(t: GgType, w: &[u8], rows: usize, cols: usize, x: &[f32], n: usize, out: &mut [f32]) {
    #[cfg(feature = "ggml")]
    {
        use rayon::prelude::*;
        let simd = init();
        let rb = row_bytes(t, cols);
        let ab = unsafe { ffi::tidal_ggml_act_row_size(t as i32, cols as i64) };
        let mut xq = vec![0u8; ab * n];
        for b in 0..n {
            unsafe {
                ffi::tidal_ggml_quantize_act(
                    t as i32,
                    simd,
                    x[b * cols..].as_ptr(),
                    xq[b * ab..].as_mut_ptr(),
                    cols as i64,
                )
            };
        }
        const CH: usize = 16;
        let mut tmp = vec![0f32; rows * n];
        tmp.par_chunks_mut(CH * n).enumerate().for_each(|(c, o)| {
            let r0 = c * CH;
            for (i, oi) in o.chunks_mut(n).enumerate() {
                let wr = w[(r0 + i) * rb..].as_ptr();
                for (b, ob) in oi.iter_mut().enumerate() {
                    *ob = unsafe {
                        ffi::tidal_ggml_dot(t as i32, simd, cols as i32, wr, xq[b * ab..].as_ptr())
                    };
                }
            }
        });
        for r in 0..rows {
            for b in 0..n {
                out[b * rows + r] = tmp[r * n + b];
            }
        }
    }
    #[cfg(not(feature = "ggml"))]
    {
        let _ = (t, w, rows, cols, x, n, out);
        init();
    }
}

#[cfg(all(test, feature = "ggml"))]
mod tests {
    use super::*;
    #[test]
    fn ggml_kernels_match_reference() {
        let (r, k) = (24usize, 512usize);
        let w: Vec<f32> = (0..r * k)
            .map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0)
            .collect();
        let x: Vec<f32> = (0..2 * k)
            .map(|i| ((i * 104729 % 997) as f32 / 498.0) - 1.0)
            .collect();
        for t in [GgType::Q8_0, GgType::Q4K, GgType::Q6K] {
            let q = quantize(t, &w, r, k);
            let rb = row_bytes(t, k);
            let mut out = vec![0f32; 2 * r];
            matmul(t, &q, r, k, &x, 2, &mut out);
            let mut row = vec![0f32; k];
            for i in 0..r {
                dequant_row(t, &q[i * rb..(i + 1) * rb], &mut row);
                for b in 0..2 {
                    let want: f32 = row.iter().zip(&x[b * k..]).map(|(a, c)| a * c).sum();
                    let got = out[b * r + i];
                    let nw: f32 = row.iter().map(|a| a * a).sum::<f32>().sqrt();
                    let nx: f32 = x[b * k..(b + 1) * k]
                        .iter()
                        .map(|a| a * a)
                        .sum::<f32>()
                        .sqrt();
                    assert!((want - got).abs() < 0.01 * nw * nx, "{t:?} {want} {got}");
                }
            }
        }
    }
}
