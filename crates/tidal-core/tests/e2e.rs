// SPDX-License-Identifier: AGPL-3.0-only
//! End-to-end tests on tiny random checkpoints written on the fly: pack, load, and check that
//! prefill == token-by-token decode, batched decode == sequential decode, that the base, Tidal and
//! exact modes behave as expected, and that every supported family and dense format runs. They
//! need no downloads, so they run in CI.

mod common;

use common::{max_rel_diff, temp_dir, write_checkpoint, Family, Tiny};
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;
use tidal_core::kv::KvMode;
use tidal_core::model::{argmax, Model, Precision, RunOpts};
use tidal_core::pack::{pack, pack_with, DType, PackOpts};
use tidal_core::quant::QuantMethod;

fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).abs() <= tol * (1.0 + x.abs()))
}

fn toks() -> Vec<u32> {
    (0..12).map(|i| (i * 37 % 256) as u32).collect()
}

fn full() -> RunOpts {
    RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    }
}

/// Pack a tiny checkpoint of `t` into `root/pack` and return the pack directory.
fn packed(root: &Path, t: &Tiny, dense: DType) -> std::path::PathBuf {
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    write_checkpoint(&src, t, 42);
    pack(&src, &out, dense).unwrap();
    out
}

#[test]
fn tiny_model_end_to_end() {
    let root = temp_dir("e2e");
    let out = packed(&root, &Tiny::new(Family::Qwen3Moe), DType::Q8);
    let m = Model::load(&out, 64 << 20, 2, true).unwrap();
    let toks = toks();
    for (mode, kv) in [
        (Precision::Full, KvMode::F32),
        (Precision::Base, KvMode::Q4),
    ] {
        let opts = RunOpts {
            decode: mode,
            prefill_full: mode == Precision::Full,
            ..Default::default()
        };
        // prefill all at once vs one token at a time
        let mut s1 = m.new_session(kv);
        let all = m.forward(&mut s1, &toks, &opts, true);
        let mut s2 = m.new_session(kv);
        let mut step = Vec::new();
        for &t in &toks {
            step.extend(m.forward(&mut s2, &[t], &opts, false));
        }
        assert!(
            close(&all, &step, 1e-3),
            "{mode:?}: prefill and decode differ"
        );
        // batched decode of two sessions == sequential decode
        let mut a = m.new_session(kv);
        let mut b = m.new_session(kv);
        let la = m.forward(&mut a, &toks[..6], &opts, false);
        let lb = m.forward(&mut b, &toks[6..], &opts, false);
        let (ta, tb) = (argmax(&la), argmax(&lb));
        let mut a2 = m.new_session(kv);
        let mut b2 = m.new_session(kv);
        m.forward(&mut a2, &toks[..6], &opts, false);
        m.forward(&mut b2, &toks[6..], &opts, false);
        let seq_a = m.forward(&mut a2, &[ta], &opts, false);
        let seq_b = m.forward(&mut b2, &[tb], &opts, false);
        let mut ss = [&mut a, &mut b];
        let bat = m.forward_batch(&mut ss, &[(0, ta), (1, tb)], &opts, false);
        assert!(
            close(&bat[0], &seq_a, 1e-4) && close(&bat[1], &seq_b, 1e-4),
            "{mode:?}: batch differs"
        );
    }
    // Tidal decode with zero budget never reads the SSD
    let opts = RunOpts {
        decode: Precision::Tidal,
        prefill_full: false,
        budget_bytes: 0,
        lookahead: false,
        refine_top: 2,
        prefetch_hot: false,
    };
    let mut s = m.new_session(KvMode::Q4);
    let before = m.store.stats.bytes_read.load(Relaxed);
    for &t in &toks {
        m.forward(&mut s, &[t], &opts, false);
    }
    assert_eq!(m.store.stats.bytes_read.load(Relaxed), before);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn every_family_packs_and_runs() {
    for (fam, tie) in [
        (Family::Olmoe, false),
        (Family::Mixtral, true),
        (Family::Qwen3Moe, true),
    ] {
        let root = temp_dir(&format!("family-{fam:?}-{tie}"));
        let mut t = Tiny::new(fam);
        t.tie = tie;
        let out = packed(&root, &t, DType::Bf16);
        let m = Model::load(&out, 64 << 20, 1, false).unwrap();
        assert_eq!(m.cfg.experts, t.experts);
        assert_eq!(m.cfg.tie_embeddings, tie);
        assert_eq!(m.meta.dense.contains_key("lm_head"), !tie, "{fam:?}");
        let toks = toks();
        let mut s1 = m.new_session(KvMode::F32);
        let all = m.forward(&mut s1, &toks, &full(), true);
        assert_eq!(all.len(), toks.len() * t.vocab);
        assert!(
            all.iter().all(|x| x.is_finite()),
            "{fam:?}: non-finite logits"
        );
        let mut s2 = m.new_session(KvMode::F32);
        let mut step = Vec::new();
        for &x in &toks {
            step.extend(m.forward(&mut s2, &[x], &full(), false));
        }
        assert!(
            close(&all, &step, 1e-3),
            "{fam:?}: prefill and decode differ"
        );
        // base planes alone give different but finite logits
        let mut s3 = m.new_session(KvMode::F32);
        let base = RunOpts {
            decode: Precision::Base,
            prefill_full: false,
            ..Default::default()
        };
        let lb = m.forward(&mut s3, &toks, &base, true);
        assert!(lb.iter().all(|x| x.is_finite()));
        assert_ne!(
            lb, all,
            "{fam:?}: base planes should differ from exact 4-bit"
        );
        std::fs::remove_dir_all(&root).ok();
    }
}

#[test]
fn dense_formats_stay_close_to_f32() {
    // k-quant blocks are 256 wide, so every dense matrix needs 256 columns
    let mut t = Tiny::new(Family::Qwen3Moe);
    t.hidden = 256;
    t.heads = 4;
    let root = temp_dir("dense-formats");
    let src = root.join("src");
    std::fs::create_dir_all(&src).unwrap();
    write_checkpoint(&src, &t, 7);
    let run = |dense: DType| {
        let out = root.join(format!("{dense:?}"));
        pack(&src, &out, dense).unwrap();
        let m = Model::load(&out, 64 << 20, 1, false).unwrap();
        assert_eq!(m.meta.dense_dtype, dense);
        let mut s = m.new_session(KvMode::F32);
        m.forward(&mut s, &toks(), &full(), false)
    };
    let want = run(DType::F32);
    // tolerances are about twice what each format measures on this random model: they catch a
    // broken kernel or layout, not small accuracy changes
    for (dense, tol) in [
        (DType::Bf16, 0.001),
        (DType::Q8, 0.15),
        (DType::GgQ8_0, 0.15),
        (DType::GgQ6K, 0.3),
        (DType::GgQ4K, 1.0),
        (DType::Q4, 1.5),
    ] {
        let got = run(dense);
        let d = max_rel_diff(&want, &got);
        assert!(d < tol, "{dense:?}: max relative logit diff {d} >= {tol}");
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn search_quant_packs_and_records_method() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("quant-search");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    write_checkpoint(&src, &t, 3);
    let opts = PackOpts {
        dense: DType::Bf16,
        quant: QuantMethod::Search,
        alpha: 0.5,
    };
    pack_with(&src, &out, &opts).unwrap();
    let m = Model::load(&out, 64 << 20, 1, false).unwrap();
    assert_eq!(m.meta.quant, QuantMethod::Search);
    let mut s = m.new_session(KvMode::F32);
    assert!(m
        .forward(&mut s, &toks(), &full(), false)
        .iter()
        .all(|x| x.is_finite()));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn tidal_matches_full_once_planes_are_resident() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("tidal-resident");
    let out = packed(&root, &t, DType::Bf16);
    let m = Model::load(&out, 64 << 20, 2, false).unwrap();
    let toks = toks();
    // exact 4-bit run fetches every expert this sequence uses into the cache
    let mut a = m.new_session(KvMode::F32);
    let mut want = Vec::new();
    for &x in &toks {
        want.extend(m.forward(&mut a, &[x], &full(), false));
    }
    m.store.drain();
    let resident = m.store.resident();
    assert!(resident > 0);
    // Tidal refining every routed expert now hits the cache every time: same logits, no new reads
    let opts = RunOpts {
        decode: Precision::Tidal,
        prefill_full: false,
        refine_top: t.top_k,
        budget_bytes: 0,
        lookahead: false,
        prefetch_hot: false,
    };
    m.stats.reset();
    let reads = m.store.stats.reads.load(Relaxed);
    let mut b = m.new_session(KvMode::F32);
    let mut got = Vec::new();
    for &x in &toks {
        got.extend(m.forward(&mut b, &[x], &opts, false));
    }
    assert!(
        close(&want, &got, 1e-5),
        "Tidal with resident planes != exact"
    );
    assert_eq!(m.store.stats.reads.load(Relaxed), reads);
    assert_eq!(
        m.stats.cand_refined.load(Relaxed),
        m.stats.cand_uses.load(Relaxed)
    );
    assert_eq!(m.stats.decode_tokens.load(Relaxed), toks.len() as u64);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn tidal_queues_refinements_within_budget() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("tidal-budget");
    let out = packed(&root, &t, DType::Bf16);
    let m = Model::load(&out, 64 << 20, 2, false).unwrap();
    let rec = m.store.low_rec;
    for lookahead in [false, true] {
        m.store.clear();
        m.stats.reset();
        // budget for exactly one refinement per token
        let opts = RunOpts {
            decode: Precision::Tidal,
            prefill_full: false,
            refine_top: 2,
            budget_bytes: rec,
            lookahead,
            prefetch_hot: false,
        };
        let mut s = m.new_session(KvMode::Q4);
        for &x in &toks() {
            m.forward(&mut s, &[x], &opts, false);
        }
        m.store.drain();
        let issued = m.stats.issued.load(Relaxed) + m.stats.lookahead_issued.load(Relaxed);
        assert!(issued > 0, "lookahead={lookahead}: nothing queued");
        assert!(
            issued <= toks().len() as u64,
            "lookahead={lookahead}: {issued} reads queued for {} tokens with a one-record budget",
            toks().len()
        );
        assert!(m.store.resident() > 0);
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn exact_mode_without_cache_reads_privately() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("no-cache");
    let out = packed(&root, &t, DType::Bf16);
    let cached = Model::load(&out, 64 << 20, 1, false).unwrap();
    let uncached = Model::load(&out, 0, 1, false).unwrap();
    let (mut a, mut b) = (
        cached.new_session(KvMode::F32),
        uncached.new_session(KvMode::F32),
    );
    let want = cached.forward(&mut a, &toks(), &full(), true);
    let got = uncached.forward(&mut b, &toks(), &full(), true);
    assert_eq!(want, got);
    assert_eq!(uncached.store.resident(), 0);
    assert!(uncached.store.stats.blocking_fetches.load(Relaxed) > 0);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn prefix_cache_reuses_blocks_exactly() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("prefix");
    let out = packed(&root, &t, DType::Bf16);
    let mut m = Model::load(&out, 64 << 20, 1, false).unwrap();
    m.enable_prefix_cache(KvMode::Q4, 64);
    let prompt: Vec<u32> = (0..40).map(|i| (i * 13 % 256) as u32).collect();
    let opts = full();
    let mut a = m.new_session(KvMode::Q4);
    assert_eq!(m.reuse_prefix(&mut a, &prompt), 0, "empty pool");
    let want = m.forward(&mut a, &prompt, &opts, false);
    // a second session skips the two full 16-token blocks and gets the same logits
    let mut b = m.new_session(KvMode::Q4);
    let n = m.reuse_prefix(&mut b, &prompt);
    assert_eq!(n, 32);
    assert_eq!(b.tokens, prompt[..32]);
    let got = m.forward(&mut b, &prompt[n..], &opts, false);
    assert!(close(&want, &got, 1e-5), "reused prefix changed the logits");
    let pool = m.prefix.as_ref().unwrap().lock();
    assert_eq!((pool.hits, pool.reused_tokens), (1, 32));
    drop(pool);
    // a session with KV already present, or a one-token prompt, reuses nothing
    assert_eq!(m.reuse_prefix(&mut b, &prompt), 0);
    let mut c = m.new_session(KvMode::Q4);
    assert_eq!(m.reuse_prefix(&mut c, &prompt[..1]), 0);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn pack_rejects_bad_inputs() {
    let root = temp_dir("pack-errors");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    // no config.json
    assert!(pack(&src, &out, DType::Bf16).is_err());
    // config but no weights
    let t = Tiny::new(Family::Qwen3Moe);
    std::fs::write(src.join("config.json"), common::config_json(&t).to_string()).unwrap();
    let e = pack(&src, &out, DType::Bf16).unwrap_err().to_string();
    assert!(e.contains("no .safetensors"), "{e}");
    // sizes that are not multiples of the 64-wide quantization group
    let mut odd = t;
    odd.inter = 96;
    write_checkpoint(&src, &odd, 1);
    let e = pack(&src, &out, DType::Bf16).unwrap_err().to_string();
    assert!(e.contains("multiples of 64"), "{e}");
    // config disagrees with the expert shapes in the checkpoint
    write_checkpoint(&src, &t, 1);
    let mut cfg = common::config_json(&t);
    cfg["moe_intermediate_size"] = 128.into();
    std::fs::write(src.join("config.json"), cfg.to_string()).unwrap();
    let e = format!("{:#}", pack(&src, &out, DType::Bf16).unwrap_err());
    assert!(e.contains("expected"), "{e}");
    // k-quant dense formats need a multiple of 256 columns: a clear error, not a panic
    std::fs::write(src.join("config.json"), common::config_json(&t).to_string()).unwrap();
    let e = format!("{:#}", pack(&src, &out, DType::GgQ4K).unwrap_err());
    assert!(e.contains("not a multiple"), "{e}");
    // loading a directory that is not a pack
    assert!(Model::load(&src, 1 << 20, 1, false).is_err());
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn load_rejects_crafted_pack_metadata() {
    // a pack is untrusted input: each tampered field must be an error at load, not UB or a panic
    let root = temp_dir("pack-crafted");
    let t = Tiny::new(Family::Qwen3Moe);
    let out = packed(&root, &t, DType::Bf16);
    let good = std::fs::read_to_string(out.join("tidal.json")).unwrap();
    let meta: serde_json::Value = serde_json::from_str(&good).unwrap();
    assert!(Model::load(&out, 1 << 20, 1, false).is_ok());
    let cases: Vec<(&str, Box<dyn Fn(&mut serde_json::Value)>)> = vec![
        (
            "misaligned offset",
            Box::new(|m| m["dense"]["norm"]["offset"] = 1.into()),
        ),
        (
            "past the end",
            Box::new(|m| m["dense"]["norm"]["offset"] = (1u64 << 40).into()),
        ),
        (
            "wrong byte count",
            Box::new(|m| m["dense"]["norm"]["bytes"] = 4.into()),
        ),
        (
            "huge rows",
            Box::new(|m| m["dense"]["embed"]["rows"] = (1u64 << 62).into()),
        ),
        (
            "dense_bytes wraps",
            Box::new(|m| m["dense_bytes"] = u64::MAX.into()),
        ),
        ("low_rec 0", Box::new(|m| m["low_rec"] = 0.into())),
        (
            "low_rec wraps",
            Box::new(|m| m["low_rec"] = u64::MAX.into()),
        ),
        ("no heads", Box::new(|m| m["config"]["heads"] = 0.into())),
        ("top_k 0", Box::new(|m| m["config"]["top_k"] = 0.into())),
        (
            "layers wrap",
            Box::new(|m| m["config"]["layers"] = (1u64 << 60).into()),
        ),
    ];
    for (what, edit) in cases {
        let mut m = meta.clone();
        edit(&mut m);
        std::fs::write(out.join("tidal.json"), m.to_string()).unwrap();
        assert!(
            Model::load(&out, 1 << 20, 1, false).is_err(),
            "{what} was accepted"
        );
    }
    std::fs::write(out.join("tidal.json"), good).unwrap();
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn tidal_prefill_uses_cached_planes_and_never_waits() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("tidal-prefill");
    let out = packed(&root, &t, DType::Bf16);
    let m = Model::load(&out, 64 << 20, 2, false).unwrap();
    let toks = toks();
    // exact prefill caches every expert the prompt uses
    let mut a = m.new_session(KvMode::F32);
    let want = m.forward(&mut a, &toks, &full(), true);
    m.store.drain();
    let opts = RunOpts {
        decode: Precision::Tidal,
        prefill_full: false,
        refine_top: t.top_k,
        budget_bytes: 0,
        lookahead: false,
        prefetch_hot: false,
    };
    // with every plane resident, a Tidal prefill matches exact 4-bit without a blocking fetch
    let blocking = m.store.stats.blocking_fetches.load(Relaxed);
    let mut b = m.new_session(KvMode::F32);
    let got = m.forward(&mut b, &toks, &opts, true);
    assert!(close(&want, &got, 1e-5), "cached Tidal prefill != exact");
    // from a cold cache it runs on base planes, queues reads within budget, and still never waits
    m.store.clear();
    let opts = RunOpts {
        budget_bytes: m.store.low_rec,
        ..opts
    };
    let mut c = m.new_session(KvMode::F32);
    let cold = m.forward(&mut c, &toks, &opts, true);
    assert!(cold.iter().all(|x| x.is_finite()));
    assert_eq!(m.store.stats.blocking_fetches.load(Relaxed), blocking);
    m.store.drain();
    assert!(
        m.store.resident() >= 1,
        "the budget should have queued a read"
    );
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn hot_experts_are_prefetched_with_leftover_budget() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("tidal-hot");
    let out = packed(&root, &t, DType::Bf16);
    let m = Model::load(&out, 64 << 20, 2, false).unwrap();
    m.store.track_mass(64.0);
    let rec = m.store.low_rec;
    let opts = RunOpts {
        decode: Precision::Tidal,
        prefill_full: false,
        refine_top: 1,
        budget_bytes: 4 * rec,
        lookahead: false,
        prefetch_hot: true,
    };
    let mut s = m.new_session(KvMode::Q4);
    for &x in &toks() {
        m.forward(&mut s, &[x], &opts, false);
    }
    m.store.drain();
    let hot = m.stats.hot_issued.load(Relaxed);
    assert!(hot > 0, "no hot-expert reads with spare budget");
    assert!(
        m.stats.issued.load(Relaxed) <= 4 * toks().len() as u64,
        "reads exceeded the per-token budget"
    );
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn explicit_prefill_keeps_precision_for_a_single_token_per_session() {
    let root = temp_dir("explicit-prefill");
    let out = packed(&root, &Tiny::new(Family::Qwen3Moe), DType::Q8);
    let model = Model::load(&out, 64 << 20, 2, false).unwrap();
    let mut a = model.new_session(KvMode::F32);
    let mut b = model.new_session(KvMode::F32);
    let opts = RunOpts {
        decode: Precision::Base,
        prefill_full: true,
        ..Default::default()
    };
    let actual = model.prefill_batch(&mut [&mut a, &mut b], &[(0, 7), (1, 9)], &opts, false);
    assert_eq!(model.stats.prefill_tokens.load(Relaxed), 2);
    assert_eq!(model.stats.decode_tokens.load(Relaxed), 0);

    let mut reference = model.new_session(KvMode::F32);
    let first = model.forward(&mut reference, &[7], &full(), false);
    let mut reference = model.new_session(KvMode::F32);
    let second = model.forward(&mut reference, &[9], &full(), false);
    assert!(close(&actual[0], &first, 1e-5));
    assert!(close(&actual[1], &second, 1e-5));
    std::fs::remove_dir_all(root).unwrap();
}

#[test]
fn one_token_after_prefix_reuse_obeys_prefill_policy() {
    let root = temp_dir("one-token-prefix-tail");
    let out = packed(&root, &Tiny::new(Family::Qwen3Moe), DType::Q8);
    let mut model = Model::load(&out, 64 << 20, 2, false).unwrap();
    model.enable_prefix_cache(KvMode::F32, 8);
    let boundary = tidal_core::kv::BLOCK;
    let prompt: Vec<u32> = (0..=boundary as u32).collect();
    for prefill_full in [true, false] {
        // Reset the pool between precision regimes.
        model.enable_prefix_cache(KvMode::F32, 8);
        let opts = RunOpts {
            prefill_full,
            decode: Precision::Base,
            ..Default::default()
        };
        let mut cold = model.new_session(KvMode::F32);
        let expected = model.prefill(&mut cold, &prompt, &opts, false);
        let mut warm = model.new_session(KvMode::F32);
        let reused = model.reuse_prefix(&mut warm, &prompt);
        assert_eq!(reused, boundary);
        let got = model.prefill(&mut warm, &prompt[reused..], &opts, false);
        assert!(close(&got, &expected, 1e-4));
    }
    std::fs::remove_dir_all(root).unwrap();
}
