// SPDX-License-Identifier: AGPL-3.0-only
//! The model with experts on the GPU gives the same answers as on the CPU (up to the CPU's int8
//! activations). Needs `--features gpu` and a GPU or a software Vulkan driver; skips otherwise.
#![cfg(feature = "gpu-any")]

mod common;

use common::{max_rel_diff, temp_dir, write_checkpoint, Family, Tiny};
use tidal_core::kv::KvMode;
use tidal_core::model::{argmax, Model, Precision, RunOpts};
use tidal_core::pack::{pack, DType};

/// TIDAL_GPU_BACKEND picks ggml or wgpu when both are built (default: auto, ggml first)
fn backend() -> String {
    std::env::var("TIDAL_GPU_BACKEND").unwrap_or_else(|_| "auto".into())
}

#[test]
fn gpu_experts_match_cpu() {
    if tidal_core::experts_gpu::adapters().is_empty() {
        assert!(
            std::env::var_os("TIDAL_REQUIRE_GPU").is_none(),
            "TIDAL_REQUIRE_GPU is set but no GPU adapter was found"
        );
        eprintln!("skipped: no GPU adapter");
        return;
    }
    let root = temp_dir("gpu");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    let t = Tiny::new(Family::Olmoe);
    write_checkpoint(&src, &t, 42);
    pack(&src, &out, DType::F32).unwrap();
    let toks: Vec<u32> = (0..12).map(|i| (i * 37 % 256) as u32).collect();
    for (decode, share) in [
        (Precision::Full, 1.0),
        (Precision::Base, 1.0),
        (Precision::Full, 0.5),
        (Precision::Full, 0.0),
    ] {
        let opts = RunOpts {
            decode,
            prefill_full: decode == Precision::Full,
            ..Default::default()
        };
        let cpu = Model::load(&out, 64 << 20, 1, false).unwrap();
        let mut gpu = Model::load(&out, 64 << 20, 1, false).unwrap();
        let info = gpu.enable_gpu(&backend(), 8).unwrap();
        gpu.gpu_share = share;
        eprintln!("{decode:?}, GPU share {share}, on {info}");
        let mut a = cpu.new_session(KvMode::F32);
        let mut b = gpu.new_session(KvMode::F32);
        let la = cpu.forward(&mut a, &toks, &opts, true);
        let lb = gpu.forward(&mut b, &toks, &opts, true);
        let d = max_rel_diff(&la, &lb);
        assert!(d < 0.05, "{decode:?}: GPU vs CPU logits differ by {d}");
        let v = la.len() / toks.len();
        let same = (0..toks.len())
            .filter(|&i| argmax(&la[i * v..(i + 1) * v]) == argmax(&lb[i * v..(i + 1) * v]))
            .count();
        assert!(
            same + 1 >= toks.len(),
            "{decode:?}: top-1 agreed on {same}/{}",
            toks.len()
        );
    }
}
