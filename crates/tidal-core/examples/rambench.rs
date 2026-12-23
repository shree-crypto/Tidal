// SPDX-License-Identifier: AGPL-3.0-only
//! Speed with everything in RAM, measured the way llama.cpp's `llama-bench` and
//! `llama-batched-bench` do: random token ids, fixed counts, no sampling cost, best and median
//! of several repeats.
//!
//! `cargo run --release --example rambench -- PACK [threads] [prompt] [decode] [repeats] [full|base]`
use std::time::Instant;
use tidal_core::kv::KvMode;
use tidal_core::model::{Model, Precision, RunOpts};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let pack = a
        .get(1)
        .expect("usage: rambench PACK [threads] [prompt] [decode] [repeats] [full|base]");
    let num = |i: usize, d: usize| a.get(i).map_or(Ok(d), |s| s.parse::<usize>());
    let (threads, prompt, decode, reps) = (num(2, 4)?, num(3, 64)?, num(4, 64)?, num(5, 5)?);
    let prec = Precision::parse(a.get(6).map_or("full", |s| s)).expect("full or base");
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let m = Model::load(std::path::Path::new(pack), 8_000_000_000, 4, true)?;
    let opts = RunOpts {
        decode: prec,
        prefill_full: prec == Precision::Full,
        ..RunOpts::default()
    };
    let mut seed = 1u32;
    let mut tok = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) % m.cfg.vocab as u32
    };
    // read every refinement, so no repeat waits for the SSD
    if prec == Precision::Full {
        for l in 0..m.cfg.layers {
            for e in 0..m.cfg.experts {
                m.store.fetch_blocking(l, e);
            }
        }
    }
    let mut res: Vec<(&str, Vec<f64>)> = vec![
        ("prompt", vec![]),
        ("decode", vec![]),
        ("prompt x4", vec![]),
        ("decode x4", vec![]),
    ];
    for r in 0..reps + 1 {
        for (k, agents) in [(0, 1usize), (2, 4)] {
            let mut ss: Vec<_> = (0..agents).map(|_| m.new_session(KvMode::K8V4)).collect();
            let toks: Vec<(usize, u32)> = (0..agents)
                .flat_map(|s| (0..prompt).map(move |_| s))
                .map(|s| (s, tok()))
                .collect();
            let t = Instant::now();
            {
                let mut refs: Vec<&mut _> = ss.iter_mut().collect();
                m.prefill_batch(&mut refs, &toks, &opts, false);
            }
            let p = (agents * prompt) as f64 / t.elapsed().as_secs_f64();
            let t = Instant::now();
            for _ in 0..decode {
                let toks: Vec<(usize, u32)> = (0..agents).map(|s| (s, tok())).collect();
                let mut refs: Vec<&mut _> = ss.iter_mut().collect();
                m.forward_batch(&mut refs, &toks, &opts, false);
            }
            let d = (agents * decode) as f64 / t.elapsed().as_secs_f64();
            // the first round warms caches and page tables
            if r > 0 {
                res[k].1.push(p);
                res[k + 1].1.push(d);
            }
        }
    }
    for (name, v) in res.iter_mut() {
        v.sort_by(f64::total_cmp);
        println!(
            "{name:10} median {:7.1}  best {:7.1} tok/s",
            v[v.len() / 2],
            v[v.len() - 1]
        );
    }
    Ok(())
}
