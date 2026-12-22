// SPDX-License-Identifier: AGPL-3.0-only
//! In-process A/B of the CPU kernel options on a real pack: decode blocks alternate between
//! option sets inside one process, so cloud-VM drift between runs does not bias the result.
//!
//! `cargo run --release --example fwdbench -- PACK [base|full] [agents] [blocks] [prefill]`
//! Prints one JSON line per option set: median ms per decode step over its blocks.
use std::time::Instant;
use tidal_core::kv::KvMode;
use tidal_core::model::{argmax, Model, Precision, RunOpts};
use tidal_core::quant::set_kernel_options;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let pack = a.get(1).expect("usage: fwdbench PACK [base|full] [agents] [blocks] [prefill]");
    let prec = Precision::parse(a.get(2).map_or("base", |s| s)).expect("base or full");
    let agents: usize = a.get(3).map_or(Ok(1), |s| s.parse())?;
    let blocks: usize = a.get(4).map_or(Ok(12), |s| s.parse())?;
    let prefill: usize = a.get(5).map_or(Ok(0), |s| s.parse())?;
    // every refinement in RAM, so `full` measures compute, not the disk
    let m = Model::load(std::path::Path::new(pack), 4_000_000_000, 4, true)?;
    let opts = RunOpts {
        decode: prec,
        prefill_full: prec == Precision::Full,
        ..RunOpts::default()
    };
    let sets = [("fused+rowsplit", true, true), ("fused only", true, false), ("rowsplit only", false, true), ("neither", false, false)];
    let mut sess: Vec<_> = (0..agents).map(|_| m.new_session(KvMode::Q4)).collect();
    let prompt: Vec<u32> = (0..16u32).map(|i| 1000 + 37 * i).collect();
    let mut last = vec![0u32; agents];
    for (i, s) in sess.iter_mut().enumerate() {
        last[i] = argmax(&m.forward(s, &prompt, &opts, false));
    }
    let step = |sess: &mut Vec<tidal_core::model::Session>, last: &mut Vec<u32>| {
        let toks: Vec<(usize, u32)> = last.iter().enumerate().map(|(i, &t)| (i, t)).collect();
        let mut refs: Vec<&mut _> = sess.iter_mut().collect();
        let out = m.forward_batch(&mut refs, &toks, &opts, false);
        for (i, o) in out.iter().enumerate() {
            last[i] = argmax(o);
        }
    };
    // warm-up: fills the refinement cache in `full`
    for _ in 0..16 {
        step(&mut sess, &mut last);
    }
    const PER: usize = 8;
    let mut ms: Vec<Vec<f64>> = vec![Vec::new(); sets.len()];
    let mut pf: Vec<Vec<f64>> = vec![Vec::new(); sets.len()];
    let pf_ids: Vec<u32> = (0..prefill as u32).map(|i| 500 + 13 * i).collect();
    for b in 0..blocks {
        for k in 0..sets.len() {
            let k = (k + b) % sets.len();
            let (_, q, r) = sets[k];
            set_kernel_options(q, r);
            let t = Instant::now();
            for _ in 0..PER {
                step(&mut sess, &mut last);
            }
            ms[k].push(t.elapsed().as_secs_f64() * 1e3 / PER as f64);
            if prefill > 0 {
                let mut s = m.new_session(KvMode::Q4);
                let t = Instant::now();
                m.forward(&mut s, &pf_ids, &opts, false);
                pf[k].push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        // keep contexts short so attention cost stays comparable across blocks
        if sess[0].kv.len > 400 {
            sess = (0..agents).map(|_| m.new_session(KvMode::Q4)).collect();
            for (i, s) in sess.iter_mut().enumerate() {
                last[i] = argmax(&m.forward(s, &prompt, &opts, false));
            }
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        if v.is_empty() { f64::NAN } else { v[v.len() / 2] }
    };
    for (k, (name, ..)) in sets.iter().enumerate() {
        let d = med(&mut ms[k]);
        println!(
            "{}",
            serde_json::json!({"set": name, "mode": format!("{prec:?}"), "agents": agents,
                "decode_ms_per_step": d, "tok_per_s": agents as f64 * 1e3 / d,
                "prefill_tokens": prefill, "prefill_ms": med(&mut pf[k]), "blocks": blocks})
        );
    }
    Ok(())
}
