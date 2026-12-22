// SPDX-License-Identifier: AGPL-3.0-only
// Answer odds of retrieval prompts, given as "prompt ids,... answer ids,..." lines: PACK KV FILE FROM STEP [base]
use tidal_core::{kv::KvMode, model::{Model, Precision, RunOpts}};
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    rayon::ThreadPoolBuilder::new().num_threads(4).build_global()?;
    let m = Model::load(std::path::Path::new(&a[1]), 8_000_000_000, 4, true)?;
    let opts = RunOpts { decode: if a.get(6).is_some() { Precision::Base } else { Precision::Full }, prefill_full: a.get(6).is_none(), ..RunOpts::default() };
    let kv = KvMode::parse(&a[2]).unwrap();
    let (from, step): (usize, usize) = (a[4].parse()?, a[5].parse()?);
    let ids = |s: &str| -> Vec<u32> { s.split(',').map(|x| x.parse().unwrap()).collect() };
    let v = m.cfg.vocab;
    let (mut sum, mut right, mut n) = (0f64, 0, 0);
    for (i, l) in std::fs::read_to_string(&a[3])?.lines().enumerate().skip(from).step_by(step) {
        let (p, g) = l.split_once(' ').unwrap();
        let (p, g) = (ids(p), ids(g));
        let mut s = m.new_session(kv);
        let mut all = m.prefill(&mut s, &p, &opts, false);
        all.extend(m.prefill(&mut s, &g[..g.len() - 1], &opts, true));
        let (mut nll, mut ok) = (0f64, true);
        for (row, &t) in all.chunks(v).zip(&g) {
            let mx = row.iter().cloned().fold(f32::MIN, f32::max);
            let z: f64 = row.iter().map(|x| ((x - mx) as f64).exp()).sum::<f64>().ln();
            nll += z - (row[t as usize] - mx) as f64;
            ok &= row[t as usize] == mx;
        }
        sum += nll; right += ok as usize; n += 1;
        println!("{i} {nll:.4} {}", ok as u8);
    }
    println!("# n {n} nll {:.4} right {right}", sum / n as f64);
    Ok(())
}
