// SPDX-License-Identifier: AGPL-3.0-only
//! Single-thread kernel microbenchmark: one 2048x2048 matrix-vector product.
use std::time::Instant;
use tidal_core::quant::*;

fn main() {
    let (r, k) = (2048usize, 2048usize);
    let mut s = 1u64;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    };
    let w: Vec<f32> = (0..r * k).map(|_| rnd()).collect();
    let x: Vec<f32> = (0..k).map(|_| rnd()).collect();
    let (base, low) = quantize_matrix_nested(&w, r, k);
    let iters = 200;
    let mut out = vec![0f32; r];
    for (name, lo) in [
        ("nested full (4-bit)", Some(&low[..])),
        ("nested base (2-bit)", None),
    ] {
        let t = Instant::now();
        for _ in 0..iters {
            let xq = Xq::new(&x, 1, k);
            matmul_nested(&base, lo, r, k, &xq, &mut out);
        }
        let dt = t.elapsed().as_secs_f64() / iters as f64;
        let bytes = base.len() + lo.map_or(0, |l| l.len());
        println!(
            "{name}: {:.3} ms, {:.1} GB/s",
            dt * 1e3,
            bytes as f64 / dt / 1e9
        );
    }
    // several tokens through one expert-sized matrix (prefill, batched decode)
    let (er, ek) = (1024usize, 2048usize);
    let ew: Vec<f32> = (0..er * ek).map(|_| rnd()).collect();
    let (eb, el) = quantize_matrix_nested(&ew, er, ek);
    for tokens in [1usize, 2, 8, 32] {
        let xs: Vec<f32> = (0..tokens * ek).map(|_| rnd()).collect();
        let xq = Xq::new(&xs, tokens, ek);
        let mut o = vec![0f32; tokens * er];
        let it = 400 / tokens;
        let t = Instant::now();
        for _ in 0..it {
            matmul_nested(&eb, Some(&el), er, ek, &xq, &mut o);
        }
        let dt = t.elapsed().as_secs_f64() / it as f64;
        println!(
            "expert 1024x2048 full, {tokens} tokens: {:.1} us per token",
            dt * 1e6 / tokens as f64
        );
    }
    let mut q8 = vec![0u8; q8_bytes(r, k)];
    let bpr = q8_bytes(1, k);
    for i in 0..r {
        quantize_row_q8(&w[i * k..(i + 1) * k], &mut q8[i * bpr..(i + 1) * bpr]);
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        for t in [
            tidal_core::ggml::GgType::Q8_0,
            tidal_core::ggml::GgType::Q4K,
            tidal_core::ggml::GgType::Q6K,
        ] {
            let q = tidal_core::ggml::quantize(t, &w, r, k);
            let t0 = Instant::now();
            for _ in 0..iters {
                tidal_core::ggml::matmul(t, &q, r, k, &x, 1, &mut out);
            }
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            println!(
                "ggml {t:?}: {:.3} ms, {:.1} GB/s",
                dt * 1e3,
                q.len() as f64 / dt / 1e9
            );
        }
        let t = Instant::now();
        for _ in 0..iters {
            matmul_dense(&Dense::Q8(&q8), r, k, &x, 1, &mut out);
        }
        let dt = t.elapsed().as_secs_f64() / iters as f64;
        println!(
            "q8 dense: {:.3} ms, {:.1} GB/s",
            dt * 1e3,
            q8.len() as f64 / dt / 1e9
        );
    });
}
