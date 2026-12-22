//! Relative squared error of Tidal's 4-bit groups on the matrices that
//! tools/bench/weight_error.py writes (w.f32 and meta.txt in the current directory).
use tidal_core::quant::{quantize_group4, quantize_group4_search};
fn main() {
    let raw = std::fs::read("w.f32").expect("run tools/bench/weight_error.py first");
    let w: Vec<f32> = raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let meta = std::fs::read_to_string("meta.txt").unwrap();
    let names = [
        "min/max",
        "search, alpha 0.5 (pack default)",
        "search, alpha 1.0",
    ];
    let (mut tot, mut n, mut off) = ([0f64; 3], 0, 0);
    for line in meta.lines() {
        let v: Vec<usize> = line.split(' ').map(|x| x.parse().unwrap()).collect();
        let t = &w[off..off + v[0] * v[1]];
        off += v[0] * v[1];
        let (mut e, mut p) = ([0f64; 3], 0f64);
        for g in t.chunks_exact(64) {
            for (k, ek) in e.iter_mut().enumerate() {
                let (s, m, c) = match k {
                    0 => quantize_group4(g),
                    1 => quantize_group4_search(g, None, 0.5),
                    _ => quantize_group4_search(g, None, 1.0),
                };
                let (s, m) = (s.to_f32(), m.to_f32());
                *ek += g
                    .iter()
                    .zip(c)
                    .map(|(x, q)| ((x - (m + q as f32 * s)) as f64).powi(2))
                    .sum::<f64>();
            }
            p += g.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
        }
        for k in 0..3 {
            tot[k] += e[k] / p;
        }
        n += 1;
    }
    for k in 0..3 {
        println!(
            "{:34} mean relative squared error {:.6}",
            names[k],
            tot[k] / n as f64
        );
    }
}
