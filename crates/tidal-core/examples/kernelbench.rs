// SPDX-License-Identifier: AGPL-3.0-only
//! Multiply-adds per second of the expert kernel on one thread, weights in L2 cache.
use tidal_core::{panel, quant};
fn main() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .unwrap();
    let (rows, cols) = (1024usize, 1024usize);
    let b = vec![0x5au8; quant::base_bytes(rows, cols)];
    let l = vec![0x33u8; quant::low_bytes(rows, cols)];
    for low in [true, false] {
        for n in 1..=9usize {
            let mut x = quant::Xq::default();
            let xf: Vec<f32> = (0..n * cols).map(|i| (i % 17) as f32 - 8.0).collect();
            x.set(&xf, n, cols);
            let pick: Vec<u32> = (0..n as u32).collect();
            let mut out = vec![0f32; n * rows];
            let mut best = f64::MAX;
            for _ in 0..200 {
                let t = std::time::Instant::now();
                panel::run(&mut [panel::Job {
                    w: panel::Fmt::Nested(&b, low.then_some(&l[..])),
                    rows,
                    x: &x,
                    pick: &pick,
                    out: &mut out,
                }]);
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!(
                "low {low} n {n}: {:.1} G/s",
                (n * rows * cols) as f64 / best / 1e9
            );
        }
    }
}
