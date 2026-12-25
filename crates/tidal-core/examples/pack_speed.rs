// SPDX-License-Identifier: AGPL-3.0-only
//! How long the packer spends on one layer of a big MoE model's experts, from f32 values: each
//! expert's three matrices quantized as `tidal pack` does, all experts in parallel.
//! `cargo run --release -p tidal-core --example pack_speed -- EXPERTS INTER HIDDEN`
//! (Qwen3.5-122B-A10B: 256 1024 3072). Reading the checkpoint is not counted.
use rayon::prelude::*;
use tidal_core::quant::{quantize_matrix_nested_with, QuantMethod};

fn main() {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .map(|x| x.parse().unwrap())
        .collect();
    let (experts, inter, hidden) = (a[0], a[1], a[2]);
    let w: Vec<f32> = (0..inter * hidden)
        .map(|i| ((i * 2654435761) % 1000) as f32 / 1e4 - 0.05)
        .collect();
    let t = std::time::Instant::now();
    let bytes: usize = (0..experts * 3)
        .into_par_iter()
        .map(|k| {
            let (r, c) = if k % 3 == 2 {
                (hidden, inter)
            } else {
                (inter, hidden)
            };
            let (b, l) = quantize_matrix_nested_with(&w, r, c, QuantMethod::Rtn, None, 0.5);
            b.len() + l.len()
        })
        .sum();
    let s = t.elapsed().as_secs_f64();
    println!(
        "{experts} experts of {inter} x {hidden} on {} threads: {s:.1} s a layer, {:.2} GB written",
        rayon::current_num_threads(),
        bytes as f64 / 1e9
    );
}
