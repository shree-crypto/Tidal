// SPDX-License-Identifier: AGPL-3.0-only
//! `tidal npu`: a short check of this PC's NPU that writes no files. It compares the NPU's
//! results with the same arithmetic on the CPU and times the calls a prompt needs, with experts
//! of OLMoE's size. With `--pack` it also reads prompts with and without the NPU, and measures
//! how much a busy NPU slows down writing.

use crate::Args;
use anyhow::{bail, ensure, Result};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Instant;
use tidal_core::experts_gpu::Shape;
use tidal_core::kv::KvMode;
use tidal_core::model::{argmax, Model, Precision, RunOpts};
use tidal_core::npu::{self, layout, soft::Soft, Call, Device, Experts, Job};
use tidal_core::quant::{base_bytes, low_bytes, quantize_matrix_nested};

const H: usize = 2048;
const I: usize = 1024;

pub fn device(name: &str) -> Result<Arc<dyn Device>> {
    match name {
        "on" => npu::open(),
        "emulate" => Ok(Arc::new(Soft)),
        o => bail!("--npu {o}: use on, off or emulate"),
    }
}

/// `--npu-gb`: RAM for experts in the NPU's format.
pub fn memory(a: &Args) -> Result<usize> {
    crate::bytes_arg(a, "npu-gb", 4.5, 1e9)
}

fn noise(n: usize, mut s: u64) -> Vec<f32> {
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    // a sum of three is close enough to a bell curve
    (0..n).map(|_| next() + next() + next()).collect()
}

/// Root mean square difference of the outputs, relative to `b`'s size.
fn error(a: &[f32], b: &[f32]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let n: f64 = b.iter().map(|b| (*b as f64).powi(2)).sum();
    (d / n.max(1e-30)).sqrt()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

pub fn cmd_npu(a: &Args) -> Result<()> {
    let emulate = a.on("emulate", false);
    let dev = device(if emulate { "emulate" } else { "on" })?;
    let (warm, times) = if emulate { (0, 1) } else { (30, 100) };

    // one expert as Tidal stores it
    let (mut base, mut low) = (Vec::new(), Vec::new());
    for (k, (r, c)) in [(I, H), (I, H), (H, I)].into_iter().enumerate() {
        let w: Vec<f32> = noise(r * c, 11 + k as u64)
            .iter()
            .map(|v| v * 0.05)
            .collect();
        let (b, l) = quantize_matrix_nested(&w, r, c);
        base.extend(b);
        low.extend(l);
    }
    let (b0, l0) = (base_bytes(I, H), low_bytes(I, H));
    let shape = Shape {
        layers: 1,
        experts: 8,
        hidden: H,
        inter: I,
        base_rec: base.len(),
        low_payload: low.len(),
        eoff_base: [0, b0, 2 * b0],
        eoff_low: [0, l0, 2 * l0],
    };

    // each kind of call against the CPU's arithmetic, on the same bytes
    let mut calls = Vec::new();
    for (k, name) in ["gate", "up", "down"].into_iter().enumerate() {
        let (rows, cols) = if k == 2 { (H, I) } else { (I, H) };
        let call = Call {
            rows: 512,
            cols_in: cols,
            cols_out: rows,
            w_at: 0,
            silu: k == 0,
        };
        let x = noise(512 * cols, 5);
        let run = |dev: &dyn Device, n: usize| -> Result<(Vec<f32>, f64)> {
            let mut w = dev.buf(layout::w_bytes(rows, cols))?;
            let (b, l) = (&base[shape.eoff_base[k]..], &low[shape.eoff_low[k]..]);
            layout::pack_w(b, Some(l), rows, cols, w.bytes_mut());
            let mut xb = dev.buf(layout::x_bytes(512, cols))?;
            for (r, row) in x.chunks_exact(cols).enumerate() {
                layout::pack_x_row(row, r, xb.bytes_mut());
            }
            let mut y = dev.buf(2 * 512 * rows)?;
            dev.flush(&w)?;
            dev.flush(&xb)?;
            let mut took = Vec::new();
            for i in 0..n {
                let t = Instant::now();
                dev.run(call, &mut y, &xb, &w)?;
                if i + 1 >= n.min(warm + 1) {
                    took.push(t.elapsed().as_secs_f64());
                }
            }
            let mut out = vec![0f32; 512 * rows];
            for (r, o) in out.chunks_exact_mut(rows).enumerate() {
                layout::read_y_row(y.bytes(), r, o);
            }
            Ok((out, median(took)))
        };
        let (got, secs) = run(&*dev, warm + times)?;
        let (want, _) = run(&Soft, 1)?;
        let err = error(&got, &want);
        eprintln!(
            "{name}: {:.0} us for 512 rows, {:.1} trillion operations a second, differs {:.2}% from the CPU",
            secs * 1e6,
            2.0 * (512 * rows * cols) as f64 / secs / 1e12,
            err * 100.0
        );
        calls.push(serde_json::json!({ "call": name, "us": secs * 1e6, "error": err }));
        ensure!(err < 0.05, "the NPU's results for {name} are wrong");
    }

    // whole experts, as in a prompt: few and many tokens each
    let ex = Experts::new(dev.clone(), shape, 1 << 30)?;
    for e in 0..8 {
        ex.load(0, e, &base, Some(&low))?;
    }
    let x = noise(512 * H, 9);
    let mut experts = Vec::new();
    for tokens in if emulate {
        vec![8]
    } else {
        vec![16, 64, 256, 512]
    } {
        let rows: Vec<usize> = (0..tokens).collect();
        let jobs: Vec<Job> = (0..8)
            .map(|expert| Job {
                expert,
                rows: &rows,
            })
            .collect();
        ex.run(0, &jobs, &x)?;
        let n = if emulate { 1 } else { 20 };
        let t = Instant::now();
        for _ in 0..n {
            ex.run(0, &jobs, &x)?;
        }
        let ms = t.elapsed().as_secs_f64() * 1e3 / (8 * n) as f64;
        eprintln!("expert with {tokens} tokens: {ms:.2} ms");
        experts.push(serde_json::json!({ "tokens": tokens, "ms": ms }));
    }
    let model = match a.get("pack") {
        Some(_) => with_model(a, dev.clone(), &ex, &x)?,
        None => serde_json::Value::Null,
    };
    println!(
        "{}",
        serde_json::json!({ "device": dev.info(), "calls": calls, "experts": experts, "model": model })
    );
    Ok(())
}

/// Prompts with and without the NPU, and writing while the NPU is busy with `ex`.
fn with_model(
    a: &Args,
    dev: Arc<dyn Device>,
    ex: &Experts,
    x: &[f32],
) -> Result<serde_json::Value> {
    let mut m = crate::load_model(a)?;
    let opts = RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..crate::run_opts(a)?
    };
    let tk = crate::tokenizer(std::path::Path::new(&a.req("pack")?))?;
    let ids = crate::encode(&tk, &crate::system_prompt().repeat(6))?;
    eprintln!("npu: {}", m.enable_npu(dev, memory(a)?)?);

    // best of three: the first one still reads planes from the SSD
    let read = |m: &Model, n: usize| {
        let secs = (0..3).map(|_| {
            let t = Instant::now();
            let mut s = m.new_session(KvMode::Q4);
            let l = m.prefill(&mut s, &ids[..n], &opts, false);
            (t.elapsed().as_secs_f64(), l)
        });
        let (secs, l) = secs.min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        (n as f64 / secs, argmax(&l))
    };
    let sizes: Vec<usize> = [256, 512, 1024, 2048]
        .into_iter()
        .filter(|n| *n <= ids.len().min(a.n("tokens", 2048).unwrap_or(2048)))
        .collect();
    let with: Vec<_> = sizes.iter().map(|n| read(&m, *n)).collect();
    let info = crate::npu_info(&m);
    ensure!(!m.npu.as_ref().unwrap().stopped(), "the NPU failed");
    m.npu = None;
    let mut prompts = Vec::new();
    for (n, (npu, next)) in sizes.iter().zip(with) {
        let (cpu, want) = read(&m, *n);
        eprintln!(
            "prompt of {n} tokens: {cpu:.0} tokens a second on the CPU, {npu:.0} with the NPU"
        );
        prompts.push(
            serde_json::json!({ "tokens": n, "cpu_tok_s": cpu, "npu_tok_s": npu,
            "same_next_token": next == want }),
        );
    }

    let write = |m: &Model| {
        let mut s = m.new_session(KvMode::Q4);
        let mut l = m.prefill(&mut s, &ids[..64], &opts, false);
        let t = Instant::now();
        for _ in 0..64 {
            l = m.forward(&mut s, &[argmax(&l) as u32], &opts, false);
        }
        64.0 / t.elapsed().as_secs_f64()
    };
    write(&m);
    let alone = write(&m);
    let stop = AtomicBool::new(false);
    let rows: Vec<usize> = (0..512).collect();
    let (busy, failed) = std::thread::scope(|s| {
        let npu = s.spawn(|| -> Result<()> {
            let jobs: Vec<Job> = (0..8)
                .map(|expert| Job {
                    expert,
                    rows: &rows,
                })
                .collect();
            while !stop.load(Relaxed) {
                ex.run(0, &jobs, x)?;
            }
            Ok(())
        });
        let v = write(&m);
        stop.store(true, Relaxed);
        (v, npu.join().expect("NPU thread panicked"))
    });
    failed?;
    eprintln!("writing: {alone:.1} tokens a second, {busy:.1} while the NPU is busy");
    Ok(
        serde_json::json!({ "npu": info, "prompts": prompts, "write_tok_s": alone,
        "write_tok_s_npu_busy": busy }),
    )
}
