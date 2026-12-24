// SPDX-License-Identifier: AGPL-3.0-only
//! Time of one decode pass over n consecutive tokens of real text, exact 4-bit, all in RAM: what
//! checking n - 1 guessed tokens costs. `passcost PACK IDS_CSV_FILE [THREADS]`; builds with
//! `--features vulkan` or `cuda` measure the whole-pass GPU graph if `TIDAL_GPU_GRAPH` is set.
use tidal_core::kv::KvMode;
use tidal_core::model::{Model, Precision, RunOpts};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    rayon::ThreadPoolBuilder::new()
        .num_threads(a.get(3).map_or(Ok(4), |t| t.parse())?)
        .build_global()?;
    #[allow(unused_mut)]
    let mut m = Model::load(std::path::Path::new(&a[1]), 8_000_000_000, 4, true)?;
    #[cfg(feature = "ggml-gpu")]
    if std::env::var_os("TIDAL_GPU_GRAPH").is_some() {
        println!("{}", m.enable_gpu_graph(1024, 1, 0, false)?);
    }
    let ids = std::fs::read_to_string(&a[2])?
        .split(',')
        .map(|x| x.trim().parse())
        .collect::<Result<Vec<u32>, _>>()?;
    for l in 0..m.cfg.layers {
        for e in 0..m.cfg.experts {
            m.store.fetch_blocking(l, e);
        }
    }
    let opts = RunOpts {
        decode: Precision::Full,
        ..RunOpts::default()
    };
    let mut s = m.new_session(KvMode::K8V4);
    let ctx = ids.len() - 9 * 16;
    m.prefill(&mut s, &ids[..ctx], &opts, false);
    let ns = [1usize, 2, 3, 4, 5, 7, 9];
    let mut t = vec![Vec::new(); ns.len()];
    // the sizes take turns, so a slow spell of the machine hits all of them
    for r in 0..15 {
        for (n, t) in ns.iter().zip(&mut t) {
            let at = ctx + 9 * r;
            let toks: Vec<(usize, u32)> = ids[at..at + n].iter().map(|&t| (0, t)).collect();
            s.rollback(ctx);
            let t0 = std::time::Instant::now();
            m.decode_batch(&mut [&mut s], &toks, &opts);
            t.push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    for (n, t) in ns.iter().zip(&mut t) {
        t.sort_by(f64::total_cmp);
        println!("n {n}  {:.1} ms  {:.2} ms/token", t[7], t[7] / *n as f64);
    }
    Ok(())
}
