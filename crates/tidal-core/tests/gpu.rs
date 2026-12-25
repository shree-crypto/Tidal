// SPDX-License-Identifier: AGPL-3.0-only
//! The model with experts on the GPU gives the same answers as on the CPU (up to the CPU's int8
//! activations). Needs `--features gpu` and a GPU or a software Vulkan driver; skips otherwise.
#![cfg(feature = "gpu-any")]

mod common;

#[cfg(feature = "ggml-gpu")]
use common::next_logits_untimed;

use common::{max_rel_diff, temp_dir, write_checkpoint, Family, Tiny};
use tidal_core::kv::KvMode;
use tidal_core::model::{argmax, Model, Precision, RunOpts};
use tidal_core::pack::{pack, DType};
#[cfg(feature = "ggml-gpu")]
use tidal_core::spec::Guesser;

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

/// The refinement policy is the same whichever device runs the experts: the same candidates, the
/// same reads within the budget, the same counters, and rate control prices them alike.
#[cfg(feature = "ggml-gpu")]
#[test]
fn gpu_graph_refines_by_the_cpu_rules() {
    use std::sync::atomic::Ordering::Relaxed;
    if tidal_core::ggml_gpu::devices().is_empty() {
        assert!(
            std::env::var_os("TIDAL_REQUIRE_GPU").is_none(),
            "TIDAL_REQUIRE_GPU is set but no GPU adapter was found"
        );
        eprintln!("skipped: no GPU adapter");
        return;
    }
    let root = temp_dir("gpu-graph-policy");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    write_checkpoint(&src, &Tiny::new(Family::Olmoe), 7);
    pack(&src, &out, DType::GgQ8_0).unwrap();
    let run = |gpu: bool| {
        let mut m = Model::load(&out, 64 << 20, 1, false).unwrap();
        if gpu {
            m.enable_gpu_graph(256, 1, 0, false).unwrap();
        }
        let opts = RunOpts {
            decode: Precision::Tidal,
            budget_bytes: m.store.low_rec, // one read per token, plus what was saved up
            rate_reservoir: 2.0,
            // no reads ahead or waiting on the CPU, where the GPU graph has neither
            lookahead: false,
            wait_us: 0,
            prefetch_hot: false,
            ..Default::default()
        };
        let mut s = m.new_session(KvMode::F32);
        let mut seen = Vec::new();
        for t in [5u32, 99, 200, 7] {
            m.forward(&mut s, &[t], &opts, false);
            m.store.drain();
            let r = *m.rate.lock();
            let st = &m.stats;
            let counts = [&st.issued, &st.cand_uses, &st.cand_refined, &st.all_refined];
            let layers = st.layer_cand.lock().clone();
            let counts = counts.map(|c| c.load(Relaxed));
            seen.push(((counts, layers, r.reservoir), r.vscale));
        }
        seen
    };
    let (cpu, gpu) = (run(false), run(true));
    for ((a, va), (b, vb)) in cpu.iter().zip(&gpu) {
        assert_eq!(a, b);
        // the gate weights, and so the candidates' values, differ by the GPU's rounding
        assert!(*va > 0.0 && (va - vb).abs() < 0.02 * va, "{va} {vb}");
    }
    std::fs::remove_dir_all(&root).ok();
}

/// The whole forward pass on the GPU (`enable_gpu_graph`) matches the CPU: a prefill, then
/// single-token decode steps, and a second session that takes over the only GPU KV cache, so the
/// first session's history is replayed. Also with an expert cache of 2 slots for 4 experts, so
/// most batches miss experts, redo layers and split.
#[cfg(feature = "ggml-gpu")]
#[test]
fn gpu_graph_matches_cpu() {
    if tidal_core::ggml_gpu::devices().is_empty() {
        assert!(
            std::env::var_os("TIDAL_REQUIRE_GPU").is_none(),
            "TIDAL_REQUIRE_GPU is set but no GPU adapter was found"
        );
        eprintln!("skipped: no GPU adapter");
        return;
    }
    // attention with and without flash attention; every case prints before any assert fails
    let mut failed: Vec<String> = Vec::new();
    for fa in ["1", "0"] {
        std::env::set_var("TIDAL_GPU_FLASH_ATTN", fa);
        for fam in [Family::Olmoe, Family::Mixtral, Family::Qwen3Moe] {
            let root = temp_dir("gpu-graph");
            let (src, out) = (root.join("src"), root.join("pack"));
            std::fs::create_dir_all(&src).unwrap();
            let t = Tiny::new(fam);
            write_checkpoint(&src, &t, 7);
            pack(&src, &out, DType::GgQ8_0).unwrap(); // dense as real packs: ggml blocks
            let toks: Vec<u32> = (0..12).map(|i| (i * 37 % 256) as u32).collect();
            let more: Vec<u32> = vec![5, 99, 200];
            for (slots, decode) in [
                (0usize, Precision::Full),
                (0, Precision::Base),
                (2, Precision::Full),
                (2, Precision::Base),
            ] {
                let opts = RunOpts {
                    decode,
                    prefill_full: decode == Precision::Full,
                    ..Default::default()
                };
                let cpu = Model::load(&out, 64 << 20, 1, false).unwrap();
                let mut gpu = Model::load(&out, 64 << 20, 1, false).unwrap();
                let info = gpu.enable_gpu_graph(64, 1, slots, false).unwrap();
                eprintln!("{fam:?} {decode:?} on {info}");
                let decode = (decode, slots); // shown in every message below
                let mut a = cpu.new_session(KvMode::F32);
                let mut b = gpu.new_session(KvMode::F32);
                let mut la = cpu.forward(&mut a, &toks, &opts, true);
                let mut lb = gpu.forward(&mut b, &toks, &opts, true);
                // a second session takes the GPU's only KV cache; the first is replayed after it
                let mut b2 = gpu.new_session(KvMode::F32);
                gpu.forward(&mut b2, &toks[..4], &opts, false);
                for &t in &more {
                    la.extend(cpu.forward(&mut a, &[t], &opts, false));
                    lb.extend(gpu.forward(&mut b, &[t], &opts, false));
                }
                // speculative decoding: check 3 guesses in one pass, keep 1, go on from there
                let guess = [17u32, 230, 64];
                let ga = cpu.forward(&mut a, &guess, &opts, true);
                let gb = gpu.forward(&mut b, &guess, &opts, true);
                let keep = a.kv.len - 2;
                a.rollback(keep);
                b.rollback(keep);
                la.extend(cpu.forward(&mut a, &[3], &opts, false));
                lb.extend(gpu.forward(&mut b, &[3], &opts, false));
                // the same through the guesser, on a text that repeats: fewer passes than tokens
                let mut g = Guesser::new(4, &toks);
                let text = [5u32, 99, 200, 7].repeat(5);
                for &t in &text {
                    la.extend(cpu.forward(&mut a, &[t], &opts, false));
                    lb.extend(next_logits_untimed(&gpu, &mut b, t, &opts, &mut g));
                }
                assert!(g.passes < text.len() as u64, "{} passes", g.passes);
                let dg = max_rel_diff(&ga, &gb);
                if dg >= 0.08 {
                    failed.push(format!(
                        "flash {fa} {fam:?} {decode:?}: guess check differs by {dg}"
                    ));
                }
                let n = toks.len() + more.len() + 1 + text.len();
                let v = la.len() / n;
                let rows: Vec<String> = (0..n)
                    .map(|i| {
                        format!(
                            "{:.3}",
                            max_rel_diff(&la[i * v..(i + 1) * v], &lb[i * v..(i + 1) * v])
                        )
                    })
                    .collect();
                eprintln!(
                    "flash {fa} {fam:?} {decode:?}: per-token diff {}",
                    rows.join(" ")
                );
                let d = max_rel_diff(&la, &lb);
                let same = (0..n)
                    .filter(|&i| argmax(&la[i * v..(i + 1) * v]) == argmax(&lb[i * v..(i + 1) * v]))
                    .count();
                // both sides quantise activations to 8 bits for the Q8_0 matmuls, each its own
                // way, so the tolerance is wider than the experts-only test's; a wrong kernel
                // shows up as 0.3 or more
                // a near tie may fall the other way on one token in 16
                if d >= 0.08 || same + n.div_ceil(16) < n {
                    failed.push(format!(
                        "flash {fa} {fam:?} {decode:?}: differ by {d}, top-1 agreed on {same}/{n}"
                    ));
                }
                if let Some((evals, passes, loads)) = gpu.graph.as_ref().unwrap().cache_stats() {
                    eprintln!("  cache: {evals} batches, {passes} passes, {loads} experts loaded");
                    if passes <= evals || loads == 0 {
                        failed.push(format!(
                            "flash {fa} {fam:?} {decode:?}: the cache never missed"
                        ));
                    }
                }
            }
        }
    }
    std::env::remove_var("TIDAL_GPU_FLASH_ATTN");
    assert!(failed.is_empty(), "GPU vs CPU: {failed:#?}");
}

/// With the KV on the GPU, a paused agent keeps it there: nothing is spilled or lent (there is
/// no copy in RAM to write), and the agent goes on as if it had not paused.
#[cfg(feature = "ggml-gpu")]
#[test]
fn gpu_graph_sessions_pause_without_a_spill() {
    if tidal_core::ggml_gpu::devices().is_empty() {
        assert!(
            std::env::var_os("TIDAL_REQUIRE_GPU").is_none(),
            "TIDAL_REQUIRE_GPU is set but no GPU adapter was found"
        );
        eprintln!("skipped: no GPU adapter");
        return;
    }
    let root = temp_dir("gpu-graph-pause");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    write_checkpoint(&src, &Tiny::new(Family::Olmoe), 7);
    pack(&src, &out, DType::GgQ8_0).unwrap();
    let opts = RunOpts {
        decode: Precision::Full,
        ..Default::default()
    };
    let mut m = Model::load(&out, 64 << 20, 1, false).unwrap();
    m.enable_gpu_graph(256, 1, 0, false).unwrap();
    assert_eq!(
        m.max_ctx(),
        256,
        "the GPU's room for KV, below the model's 512"
    );
    let toks = [5u32, 99, 200];
    let mut s = m.new_session(KvMode::F32);
    m.prefill(&mut s, &toks, &opts, false);
    let want = m.forward(&mut s, &[7], &opts, false);
    let mut eng = tidal_core::sched::Engine::new(
        m,
        1,
        KvMode::F32,
        64,
        256 << 20,
        0,
        true,
        0.25,
        root.join("spill"),
    )
    .unwrap();
    eng.model
        .prefill(&mut eng.agents[0].sess, &toks, &opts, false);
    let cache = eng.model.store.capacity();
    eng.pause(0).unwrap();
    assert_eq!(eng.model.store.capacity(), cache, "nothing was lent");
    assert_eq!(eng.stats.spill_bytes, 0);
    eng.resume(0).unwrap();
    let got = eng
        .model
        .forward(&mut eng.agents[0].sess, &[7], &opts, false);
    assert_eq!(got, want);
}

/// Experts on the SSD (`--base ssd`) with the GPU: the GPU holds some experts at full 4 bits
/// and runs attention, the CPU runs the experts it lacks from RAM or the SSD. Same logits as
/// the CPU path with the same store, prefill and decode, at full and base precision.
#[cfg(feature = "ggml-gpu")]
#[test]
fn gpu_graph_with_base_on_ssd_matches_cpu() {
    if tidal_core::ggml_gpu::devices().is_empty() {
        assert!(
            std::env::var_os("TIDAL_REQUIRE_GPU").is_none(),
            "TIDAL_REQUIRE_GPU is set but no GPU adapter was found"
        );
        eprintln!("skipped: no GPU adapter");
        return;
    }
    let mut failed: Vec<String> = Vec::new();
    for fam in [Family::Olmoe, Family::Qwen3Moe] {
        let root = temp_dir("gpu-ssd");
        let (src, out) = (root.join("src"), root.join("pack"));
        std::fs::create_dir_all(&src).unwrap();
        let t = Tiny::new(fam);
        write_checkpoint(&src, &t, 7);
        pack(&src, &out, DType::GgQ8_0).unwrap();
        let toks: Vec<u32> = (0..12).map(|i| (i * 37 % 256) as u32).collect();
        let more: Vec<u32> = [5u32, 99, 200, 7].repeat(4);
        // the prompt's missing experts on the CPU, then on the GPU (loaded in rounds)
        // (and with only the experts 7 or more rows chose moved, the CPU running the others)
        for (decode, prompt_rows, min_uses) in [
            (Precision::Full, 64, 1),
            (Precision::Base, 64, 1),
            (Precision::Full, 2, 1),
            (Precision::Base, 2, 1),
            (Precision::Full, 2, 7),
        ] {
            let opts = RunOpts {
                decode,
                prefill_full: decode == Precision::Full,
                ..Default::default()
            };
            let cpu = Model::load_base_on_ssd(&out, 64 << 20, 1, false).unwrap();
            let mut gpu = Model::load_base_on_ssd(&out, 64 << 20, 1, false).unwrap();
            let info = gpu.enable_gpu_graph(64, 1, 2, false).unwrap();
            gpu.set_gpu_prompt_rows(prompt_rows, min_uses);
            let decode = (decode, prompt_rows, min_uses);
            eprintln!("{fam:?} {decode:?} on {info}");
            // the CPU keeps only the dense tensors it still uses (embedding, norms, routers):
            // the GPU holds the attention and the output head
            let (held, all) = (gpu.dense_bytes(), cpu.dense_bytes());
            eprintln!("  dense in RAM: {held} bytes against {all} for the CPU path");
            if held * 2 > all {
                failed.push(format!(
                    "{fam:?} {decode:?}: RAM still holds {held} of {all} dense bytes"
                ));
            }
            let mut a = cpu.new_session(KvMode::F32);
            let mut b = gpu.new_session(KvMode::F32);
            let mut la = cpu.forward(&mut a, &toks, &opts, true);
            let mut lb = gpu.forward(&mut b, &toks, &opts, true);
            for &t in &more {
                la.extend(cpu.forward(&mut a, &[t], &opts, false));
                lb.extend(gpu.forward(&mut b, &[t], &opts, false));
            }
            let n = toks.len() + more.len();
            let v = la.len() / n;
            let d = max_rel_diff(&la, &lb);
            let same = (0..n)
                .filter(|&i| argmax(&la[i * v..(i + 1) * v]) == argmax(&lb[i * v..(i + 1) * v]))
                .count();
            eprintln!("{fam:?} {decode:?}: differ by {d}, top-1 agreed on {same}/{n}");
            if d >= 0.08 || same + n.div_ceil(16) < n {
                failed.push(format!(
                    "{fam:?} {decode:?}: differ by {d}, top-1 agreed on {same}/{n}"
                ));
            }
            let (gpu_uses, cpu_uses) = gpu.gpu_split_stats();
            eprintln!("  expert uses: {gpu_uses} on the GPU, {cpu_uses} on the CPU");
            let loads = gpu.gpu_cache_stats().map_or(0, |c| c.2);
            if loads == 0 {
                failed.push(format!(
                    "{fam:?} {decode:?}: no expert was moved to the GPU"
                ));
            }
            let on_gpu = gpu.gpu_prompt_uses();
            if (prompt_rows <= toks.len()) != (on_gpu > 0) {
                failed.push(format!(
                    "{fam:?} {decode:?}: {on_gpu} prompt expert uses ran on the GPU after a load"
                ));
            }
            if gpu_uses == 0 || cpu_uses == 0 {
                failed.push(format!(
                    "{fam:?} {decode:?}: no split ({gpu_uses} GPU, {cpu_uses} CPU)"
                ));
            }
        }
    }
    assert!(failed.is_empty(), "GPU + SSD vs CPU: {failed:#?}");
}

/// Up-front fill: a run counts which experts it used and leaves the counts beside the pack; the
/// next run starts the GPU on the busiest experts and reads the next busiest into RAM's free
/// room while it writes. Answers stay those of a run without it.
#[cfg(feature = "ggml-gpu")]
#[test]
fn gpu_split_starts_on_the_experts_earlier_runs_used() {
    use std::sync::atomic::Ordering::Relaxed;
    if tidal_core::ggml_gpu::devices().is_empty() {
        assert!(
            std::env::var_os("TIDAL_REQUIRE_GPU").is_none(),
            "TIDAL_REQUIRE_GPU is set but no GPU adapter was found"
        );
        return;
    }
    let root = temp_dir("gpu-fill");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    let t = Tiny::new(Family::Olmoe);
    write_checkpoint(&src, &t, 7);
    pack(&src, &out, DType::GgQ8_0).unwrap();
    // a short prompt leaves most experts for the writing, and so for the fill
    let toks: Vec<u32> = vec![3, 140];
    let more: Vec<u32> = [5u32, 99, 200, 7].repeat(4);
    let opts = RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    };
    let run = |fill: bool, warm: bool| {
        let mut m = Model::load_base_on_ssd(&out, 64 << 20, 1, false).unwrap();
        if fill {
            m.store.enable_fill();
        }
        m.enable_gpu_graph(64, 1, 2, false).unwrap();
        // before the first prompt (as `serve` does): the fill needs no prompt to start
        let warmed = if warm {
            m.warm(opts.decode, usize::MAX)
        } else {
            0
        };
        let mut s = m.new_session(KvMode::F32);
        let mut l = m.forward(&mut s, &toks, &opts, true);
        for &t in &more {
            l.extend(m.forward(&mut s, &[t], &opts, false));
        }
        let filled = m.store.stats.fill_reads.load(Relaxed);
        (l, m.gpu_split_stats().0, filled, warmed)
    };
    let (plain, plain_gpu, ..) = run(false, false);
    assert!(
        !out.join("usage.u32").exists(),
        "counts kept without the fill"
    );
    let (first, _, none, _) = run(true, false);
    assert_eq!(none, 0, "a first run has no counts to fill from");
    assert!(
        out.join("usage.u32").exists(),
        "no counts left for the next run"
    );
    let (next, next_gpu, filled, _) = run(true, false);
    let (warm, _, _, warmed) = run(true, true);
    for l in [&first, &next, &warm] {
        let d = max_rel_diff(&plain, l);
        assert!(d < 0.08, "answers moved by {d}");
    }
    assert!(filled > 0, "nothing read ahead from the counts");
    assert!(warmed > 0, "nothing read ahead before the first prompt");
    assert!(
        next_gpu > plain_gpu,
        "the GPU ran {next_gpu} expert uses starting from the counts, {plain_gpu} without"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Reading the GPU's experts several at a time at its start (`TIDAL_REFILL_BATCH`) loads the
/// same experts into the same slots as one at a time, also when the batch does not divide them.
#[cfg(feature = "ggml-gpu")]
#[test]
fn gpu_refill_in_batches_loads_what_one_at_a_time_does() {
    if tidal_core::ggml_gpu::devices().is_empty() {
        assert!(
            std::env::var_os("TIDAL_REQUIRE_GPU").is_none(),
            "TIDAL_REQUIRE_GPU is set but no GPU adapter was found"
        );
        return;
    }
    let root = temp_dir("gpu-refill-batch");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    let t = Tiny::new(Family::Olmoe);
    write_checkpoint(&src, &t, 9);
    pack(&src, &out, DType::GgQ8_0).unwrap();
    let toks: Vec<u32> = vec![3, 140, 9, 77];
    let opts = RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    };
    let run = |batch: usize| {
        let mut m = Model::load_base_on_ssd(&out, 64 << 20, 1, false).unwrap();
        m.enable_gpu_graph(64, 1, 3, false).unwrap();
        m.set_gpu_refill_batch(batch);
        let mut s = m.new_session(KvMode::F32);
        let mut l = m.forward(&mut s, &toks, &opts, true);
        for t in [5u32, 99, 200] {
            l.extend(m.forward(&mut s, &[t], &opts, false));
        }
        l
    };
    let one = run(1);
    for batch in [2, 16] {
        assert_eq!(run(batch), one, "batch {batch} gave other answers");
    }
    std::fs::remove_dir_all(&root).ok();
}

/// The sure swap rule: while writing, the GPU takes in from the SSD only experts RAM lacks, and
/// only on a large lead in use; with every expert in RAM it swaps none. Answers stay the same.
#[cfg(feature = "ggml-gpu")]
#[test]
fn gpu_swaps_only_what_ram_lacks_under_the_sure_rule() {
    if tidal_core::ggml_gpu::devices().is_empty() {
        assert!(
            std::env::var_os("TIDAL_REQUIRE_GPU").is_none(),
            "TIDAL_REQUIRE_GPU is set but no GPU adapter was found"
        );
        return;
    }
    let root = temp_dir("gpu-sure");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    let t = Tiny::new(Family::Olmoe);
    write_checkpoint(&src, &t, 7);
    pack(&src, &out, DType::GgQ8_0).unwrap();
    let toks: Vec<u32> = (0..12).map(|i| (i * 37 % 256) as u32).collect();
    let more: Vec<u32> = [5u32, 99, 200, 7].repeat(4);
    let opts = RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    };
    let run = |sure: bool| {
        // a cache with room for every expert's refinement: RAM holds all the CPU runs
        let mut m = Model::load_base_on_ssd(&out, 64 << 20, 1, false).unwrap();
        m.enable_gpu_graph(64, 1, 2, false).unwrap();
        m.set_gpu_swap_sure(sure);
        let mut s = m.new_session(KvMode::F32);
        let mut l = m.forward(&mut s, &toks, &opts, true);
        let before = m.gpu_cache_stats().map_or(0, |c| c.2);
        for &t in &more {
            l.extend(m.forward(&mut s, &[t], &opts, false));
        }
        (l, m.gpu_cache_stats().map_or(0, |c| c.2) - before)
    };
    let (plain, plain_swaps) = run(false);
    let (sure, sure_swaps) = run(true);
    assert!(
        plain_swaps > 0,
        "the plain rule swapped nothing while writing"
    );
    assert_eq!(
        sure_swaps, 0,
        "swapped in {sure_swaps} experts RAM already held"
    );
    let d = max_rel_diff(&plain, &sure);
    assert!(d < 0.08, "answers moved by {d}");
    std::fs::remove_dir_all(&root).ok();
}

/// The sure swap rule with a wrong fill and little RAM: the counts point the GPU at the experts
/// the text uses least and RAM holds almost nothing, so the experts the text does use lead by
/// far; the rule swaps them in while writing, at most once in 4 tokens, and the text stays.
#[cfg(feature = "ggml-gpu")]
#[test]
fn gpu_sure_rule_corrects_a_wrong_fill_within_its_rate() {
    if tidal_core::ggml_gpu::devices().is_empty() {
        assert!(
            std::env::var_os("TIDAL_REQUIRE_GPU").is_none(),
            "TIDAL_REQUIRE_GPU is set but no GPU adapter was found"
        );
        return;
    }
    let root = temp_dir("gpu-sure-wrong");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    let t = Tiny {
        experts: 32,
        top_k: 4,
        ..Tiny::new(Family::Olmoe)
    };
    write_checkpoint(&src, &t, 7);
    pack(&src, &out, DType::GgQ8_0).unwrap();
    let toks: Vec<u32> = (0..12).map(|i| (i * 37 % 256) as u32).collect();
    let more: Vec<u32> = (0..48).map(|i| (i * 53 % 251) as u32 + 1).collect();
    let opts = RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    };
    let rec = Model::load(&out, 0, 1, true).unwrap().store.low_rec;
    // cache: room for one expert's refinement (little RAM); `fill`: go by the counts file
    let run = |sure: bool, cache: usize, fill: bool| {
        let mut m = Model::load_base_on_ssd(&out, cache, 1, false).unwrap();
        if fill {
            m.store.enable_fill();
        }
        m.enable_gpu_graph(128, 1, 8, false).unwrap();
        m.set_gpu_swap_sure(sure);
        let mut s = m.new_session(KvMode::F32);
        let mut l = m.forward(&mut s, &toks, &opts, true);
        // the written tokens after which experts were swapped in, and how many
        let mut swaps = Vec::new();
        for (i, &t) in more.iter().enumerate() {
            let before = m.gpu_cache_stats().map_or(0, |c| c.2);
            l.extend(m.forward(&mut s, &[t], &opts, false));
            let n = m.gpu_cache_stats().map_or(0, |c| c.2) - before;
            if n > 0 {
                swaps.push((i, n));
            }
        }
        (l, swaps)
    };
    // counts from this very text, then turned upside down: the wrong kind of text
    run(false, 64 << 20, true);
    let path = out.join("usage.u32");
    let c: Vec<u32> = std::fs::read(&path)
        .unwrap()
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let top = *c.iter().max().unwrap();
    assert!(top > 0, "the first run left no counts");
    let wrong: Vec<u8> = c
        .iter()
        .flat_map(|&x| (top - x + 1).to_le_bytes())
        .collect();
    std::fs::write(&path, wrong).unwrap();
    let (right, _) = run(false, 64 << 20, false);
    let (l, swaps) = run(true, rec, true);
    eprintln!("wrong fill, little RAM: swaps (token, experts) under the sure rule: {swaps:?}");
    // it swaps, one expert at a time, never twice within 4 written tokens
    assert!(!swaps.is_empty(), "the rule never corrected the wrong fill");
    assert!(
        swaps.iter().all(|&(_, n)| n == 1) && swaps.windows(2).all(|w| w[1].0 - w[0].0 >= 4),
        "swaps (token, experts) broke the rate cap: {swaps:?}"
    );
    let n = toks.len() + more.len();
    let v = l.len() / n;
    let same = (0..n)
        .filter(|&i| argmax(&l[i * v..(i + 1) * v]) == argmax(&right[i * v..(i + 1) * v]))
        .count();
    let d = max_rel_diff(&right, &l);
    assert!(
        d < 0.08 && same == n,
        "differ by {d}, top-1 agreed on {same}/{n}"
    );
    std::fs::remove_dir_all(&root).ok();
}

/// Qwen3.5/3.6-MoE (linear attention in 3 of 4 layers, gated attention, a shared expert) on the
/// GPU against Hugging Face transformers' logits for the same tiny checkpoint
/// (`tools/qwen3_5_reference.py`), all experts on the GPU and in split mode with the base on the
/// SSD; prefill, then decode one token at a time. Regenerate the reference after changing
/// `write_qwen3_5`: `TIDAL_QWEN3_5_DUMP=DIR cargo test ...`, then the script on DIR.
#[cfg(feature = "ggml-gpu")]
#[test]
fn gpu_graph_runs_qwen3_5_as_transformers_does() {
    if tidal_core::ggml_gpu::devices().is_empty() {
        assert!(
            std::env::var_os("TIDAL_REQUIRE_GPU").is_none(),
            "TIDAL_REQUIRE_GPU is set but no GPU adapter was found"
        );
        eprintln!("skipped: no GPU adapter");
        return;
    }
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("data/qwen3_5_tiny.json")).unwrap();
    let toks: Vec<u32> = reference["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect();
    let want: Vec<f32> = reference["logits"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect::<Vec<_>>()
        })
        .collect();
    let root = temp_dir("qwen3_5");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    common::write_qwen3_5(&src, 11);
    if let Some(d) = std::env::var_os("TIDAL_QWEN3_5_DUMP") {
        common::write_qwen3_5(std::path::Path::new(&d), 11);
    }
    pack(&src, &out, DType::GgQ8_0).unwrap();
    let opts = RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    };
    let prompt = 12;
    let mut failed = Vec::new();
    for (name, ssd, slots, prompt_rows) in [
        ("every expert on the GPU", false, 0, 64),
        ("split, base on the SSD", true, 2, 64),
        ("split, prompt's experts loaded into the GPU", true, 2, 2),
    ] {
        let mut m = if ssd {
            Model::load_base_on_ssd(&out, 64 << 20, 1, false).unwrap()
        } else {
            Model::load(&out, 64 << 20, 1, false).unwrap()
        };
        let info = m.enable_gpu_graph(64, 1, slots, false).unwrap();
        m.set_gpu_prompt_rows(prompt_rows, 1);
        eprintln!("{name}: {info}");
        let mut s = m.new_session(KvMode::F32);
        let mut got = m.forward(&mut s, &toks[..prompt], &opts, true);
        if slots > 0 && (prompt_rows <= prompt) != (m.gpu_prompt_uses() > 0) {
            failed.push(format!(
                "{name}: {} prompt expert uses on the GPU",
                m.gpu_prompt_uses()
            ));
        }
        for &t in &toks[prompt..] {
            got.extend(m.forward(&mut s, &[t], &opts, false));
        }
        let v = 256;
        let n = toks.len();
        let d = max_rel_diff(&want, &got);
        let same = (0..n)
            .filter(|&i| argmax(&want[i * v..(i + 1) * v]) == argmax(&got[i * v..(i + 1) * v]))
            .count();
        eprintln!("{name}: differ by {d}, top-1 agreed on {same}/{n}");
        // tokens taken back (a guess that missed): linear attention's state cannot go back, so
        // the session is read again from its start as one batch. `again` must equal a new
        // session that reads the same tokens as one batch (`fresh`): that checks the replay.
        // Against the first run's logits it differs only by how batches round: a pass over 16
        // rows and passes of one row add in other orders (CUDA's kernels also round the
        // activations to 8 bits per batch shape), so that gap gets a looser limit.
        let back = prompt + 4;
        s.rollback(back);
        let mut again = Vec::new();
        for &t in &toks[back..] {
            again.extend(m.forward(&mut s, &[t], &opts, false));
        }
        let mut f = m.new_session(KvMode::F32);
        m.forward(&mut f, &toks[..back], &opts, false);
        let mut fresh = Vec::new();
        for &t in &toks[back..] {
            fresh.extend(m.forward(&mut f, &[t], &opts, false));
        }
        let (d2, d3) = (
            max_rel_diff(&fresh, &again),
            max_rel_diff(&got[back * v..], &again),
        );
        eprintln!(
            "{name}: after taking back tokens, differ by {d2} from a new session, by {d3} \
             from the first run"
        );
        // Dec 25: 0 on Vulkan with every expert on the GPU and in split mode, 0.014 with the
        // prompt's experts loaded into the GPU (which experts the GPU holds changed between the
        // two runs, and a GPU expert rounds unlike the CPU's, more so on CUDA); a replay that
        // lost state differs by far more (one token dropped from the history: 0.35)
        let tol = if slots > 0 { 0.1 } else { 1e-3 };
        if d2 >= tol {
            failed.push(format!("{name}: replay differs by {d2} from a new session"));
        }
        // Dec 25: 0.018-0.024 on Vulkan, 0.0505 (all on the GPU) and 0.079 (split) on an
        // NVIDIA L4
        if d3 >= 0.15 {
            failed.push(format!("{name}: after taking back tokens, differ by {d3}"));
        }
        // 4-bit experts against transformers' f32: the same check on the tiny Qwen3-MoE, a
        // model Tidal already ran right, gave 0.32 and 25 of 28 on Dec 25
        if d >= 0.45 || same + n / 8 < n {
            failed.push(format!("{name}: differ by {d}, top-1 agreed on {same}/{n}"));
        }
    }
    assert!(
        failed.is_empty(),
        "Qwen3.5 GPU vs transformers: {failed:#?}"
    );
}

/// Qwen3.5-122B's linear attention has 4 value heads a key head (Qwen3.6-35B 2): a tiny
/// checkpoint shaped that way, against Hugging Face transformers' logits
/// (`tools/qwen3_5_reference.py`; regenerate with `TIDAL_QWEN3_5_V4_DUMP=DIR cargo test ...`,
/// then the script on DIR to tests/data/qwen3_5_tiny_v4.json), all on the GPU and in split
/// mode (the family runs only on the GPU's forward pass).
#[cfg(feature = "ggml-gpu")]
#[test]
fn qwen3_5_with_4_value_heads_a_key_head_runs_as_transformers_does() {
    // Qwen3.5-122B: 64 value heads for 16 key heads
    const V4_HEADS: usize = 8;
    if let Some(d) = std::env::var_os("TIDAL_QWEN3_5_V4_DUMP") {
        common::write_qwen3_5_heads(std::path::Path::new(&d), 11, 4, V4_HEADS);
        return;
    }
    let reference: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/qwen3_5_tiny_v4.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let toks: Vec<u32> = reference["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect();
    let want: Vec<f32> = reference["logits"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect::<Vec<_>>()
        })
        .collect();
    let root = temp_dir("qwen3_5_v4");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    common::write_qwen3_5_heads(&src, 11, 4, V4_HEADS);
    pack(&src, &out, DType::GgQ8_0).unwrap();
    let opts = RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    };
    let gpu = !tidal_core::ggml_gpu::devices().is_empty();
    let mut failed = Vec::new();
    for (name, ssd, slots) in [
        ("every expert on the GPU", false, Some(0)),
        ("split, base on the SSD", true, Some(2)),
    ] {
        if slots.is_some() && !gpu {
            continue;
        }
        let mut m = if ssd {
            Model::load_base_on_ssd(&out, 64 << 20, 1, false).unwrap()
        } else {
            Model::load(&out, 64 << 20, 1, false).unwrap()
        };
        if let Some(n) = slots {
            m.enable_gpu_graph(64, 1, n, false).unwrap();
        }
        let mut s = m.new_session(KvMode::F32);
        let mut got = m.forward(&mut s, &toks[..12], &opts, true);
        for &t in &toks[12..] {
            got.extend(m.forward(&mut s, &[t], &opts, false));
        }
        // per token, the cosine of Tidal's logits and transformers': 4-bit experts leave a gap
        // (Dec 25: at least 0.978, 0.994 on average; 2 value heads a key head 0.992 and 0.998),
        // and pairing value heads with the wrong key heads falls far below (0.38 on average)
        let n = toks.len();
        let v = want.len() / n;
        let cos: Vec<f32> = (0..n)
            .map(|t| {
                let (a, b) = (&want[t * v..(t + 1) * v], &got[t * v..(t + 1) * v]);
                let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                let norm = |x: &[f32]| x.iter().map(|y| y * y).sum::<f32>().sqrt();
                dot / (norm(a) * norm(b))
            })
            .collect();
        let (lo, mean) = (
            cos.iter().cloned().fold(f32::MAX, f32::min),
            cos.iter().sum::<f32>() / n as f32,
        );
        eprintln!("{name}: logits' cosine with transformers' at least {lo}, {mean} on average");
        if lo < 0.95 || mean < 0.985 {
            failed.push(format!("{name}: cosine at least {lo}, {mean} on average"));
        }
    }
    assert!(failed.is_empty(), "4 value heads a key head: {failed:#?}");
}

/// A model as deep as the real Qwen3.5-122B-A10B (48 layers; Qwen3.6-35B has 40) builds its
/// GPU graphs: each pass's tensors fit the room the graph code reserves for them (a too-small
/// reservation aborts the process inside ggml).
#[cfg(feature = "ggml-gpu")]
#[test]
fn gpu_graph_has_room_for_48_layers_of_qwen3_5() {
    if tidal_core::ggml_gpu::devices().is_empty() {
        assert!(
            std::env::var_os("TIDAL_REQUIRE_GPU").is_none(),
            "TIDAL_REQUIRE_GPU is set but no GPU adapter was found"
        );
        eprintln!("skipped: no GPU adapter");
        return;
    }
    let root = temp_dir("qwen3_5_deep");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    // Qwen3.6-35B has 40 layers, Qwen3.5-122B 48, both with 4 value heads a key head here
    common::write_qwen3_5_heads(&src, 11, 48, 8);
    pack(&src, &out, DType::GgQ8_0).unwrap();
    let opts = RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    };
    // all experts on the GPU (whole-model passes), then split mode (per-layer passes with the
    // expert map and the routing read back)
    for (ssd, slots) in [(false, 0), (true, 2)] {
        let mut m = if ssd {
            Model::load_base_on_ssd(&out, 64 << 20, 1, false).unwrap()
        } else {
            Model::load(&out, 64 << 20, 1, false).unwrap()
        };
        m.enable_gpu_graph(64, 1, slots, false).unwrap();
        let mut s = m.new_session(KvMode::F32);
        let mut got = m.forward(&mut s, &[1, 2, 3, 4, 5], &opts, true);
        got.extend(m.forward(&mut s, &[6], &opts, false));
        assert!(got.iter().all(|v| v.is_finite()), "non-finite logits");
    }
}
