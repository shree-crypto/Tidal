// SPDX-License-Identifier: AGPL-3.0-only
//! The model with an emulated NPU reading the prompt gives the same answers as on the CPU, up to
//! the NPU's rounding; if the NPU fails, the CPU takes over.
#![cfg(feature = "npu")]

mod common;

use common::{temp_dir, write_checkpoint, Family, Tiny};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use tidal_core::kv::KvMode;
use tidal_core::model::{Model, Precision, RunOpts};
use tidal_core::npu::{soft::Soft, Buf, Call, Device};
use tidal_core::pack::{pack, DType};

/// An NPU that stops working after some calls.
struct Failing(AtomicUsize);
impl Device for Failing {
    fn info(&self) -> &str {
        "failing"
    }
    fn buf(&self, n: usize) -> anyhow::Result<Buf> {
        Soft.buf(n)
    }
    fn flush(&self, b: &Buf) -> anyhow::Result<()> {
        Soft.flush(b)
    }
    fn run(&self, c: Call, y: &mut Buf, x: &Buf, w: &Buf) -> anyhow::Result<()> {
        anyhow::ensure!(self.0.fetch_add(1, Relaxed) < 7, "broken");
        Soft.run(c, y, x, w)
    }
}

/// Root mean square difference relative to `a`'s size. The model is random, so its answers move
/// with the rounding; single logits can differ by more.
fn diff(a: &[f32], b: &[f32]) -> f32 {
    let d: f32 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
    (d / a.iter().map(|a| a * a).sum::<f32>()).sqrt()
}

#[test]
fn prompts_on_the_npu_match_the_cpu() {
    let root = temp_dir("npu");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    let t = Tiny {
        hidden: 512,
        inter: 512,
        heads: 4,
        kv_heads: 2,
        head_dim: 128,
        ..Tiny::new(Family::Olmoe)
    };
    write_checkpoint(&src, &t, 42);
    pack(&src, &out, DType::F32).unwrap();
    let load = || Model::load(&out, 64 << 20, 1, false).unwrap();
    // more than 512 tokens, so that a busy expert needs several calls
    let toks: Vec<u32> = (0..1100).map(|i| (i * 37 % 256) as u32).collect();
    let opts = RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    };
    let run = |m: &Model| {
        let mut s = m.new_session(KvMode::F32);
        let mut l = m.prefill(&mut s, &toks, &opts, true);
        l.extend(m.forward(&mut s, &[5], &opts, false));
        l
    };
    let want = run(&load());
    assert!(
        diff(&want, &want[256..]) > 0.5,
        "different tokens, different answers"
    );

    // room for every expert, and for one per layer
    let one = 3 * 512 * 512 / 8 * 5 * t.layers;
    for (bytes, interleaved) in [(1 << 30, true), (1 << 30, false), (one, true)] {
        let mut m = load();
        m.store.use_panels(interleaved);
        m.enable_npu(Arc::new(Soft), bytes).unwrap();
        let got = run(&m);
        let d = diff(&want, &got);
        assert!(d < 0.1, "{bytes} bytes: logits differ by {d}");
        let npu = m.npu.as_ref().unwrap();
        assert!(
            npu.rows_npu.load(Relaxed) > 0,
            "the NPU did some of the work"
        );
        assert!(!npu.stopped());
    }

    let mut m = load();
    m.enable_npu(Arc::new(Failing(AtomicUsize::new(0))), 1 << 30)
        .unwrap();
    let d = diff(&want, &run(&m));
    assert!(d < 0.1, "after a failure: logits differ by {d}");
    assert!(m.npu.as_ref().unwrap().stopped());
}
