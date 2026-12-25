// SPDX-License-Identifier: AGPL-3.0-only
//! End-to-end tests on tiny random checkpoints written on the fly: pack, load, and check that
//! prefill == token-by-token decode, batched decode == sequential decode, that the base, Tidal and
//! exact modes behave as expected, and that every supported family and dense format runs. They
//! need no downloads, so they run in CI.

mod common;

use common::{max_rel_diff, next_logits_untimed, temp_dir, write_checkpoint, Family, Tiny};
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;
use tidal_core::kv::KvMode;
use tidal_core::model::{argmax, Model, Precision, RefineRank, RunOpts};
use tidal_core::pack::{pack, pack_with, DType, PackOpts};
use tidal_core::quant::QuantMethod;
use tidal_core::spec::Guesser;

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
        (Precision::Base, KvMode::F32),
        (Precision::Base, KvMode::K8V4),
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
        // the two sum in a different order; in a packed cache that last-bit difference can move
        // a value to the next code
        let tol = if kv == KvMode::F32 { 1e-3 } else { 0.1 };
        assert!(
            close(&all, &step, tol),
            "{mode:?} {kv:?}: prefill and decode differ"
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
        refine_rank: RefineRank::Gate,
        use_resident: false,
        ..Default::default()
    };
    let mut s = m.new_session(KvMode::Q4);
    let before = m.store.stats.bytes_read.load(Relaxed);
    for &t in &toks {
        m.forward(&mut s, &[t], &opts, false);
    }
    assert_eq!(m.store.stats.bytes_read.load(Relaxed), before);
    let m = Model::load(&out, 64 << 20, 2, true).unwrap();
    // given time, a decode step uses the refinements it has just queued
    let opts = RunOpts {
        budget_bytes: usize::MAX / 2,
        wait_us: 10_000_000,
        ..opts
    };
    let mut s = m.new_session(KvMode::Q4);
    if m.store.panels() {
        for &t in &toks {
            m.forward(&mut s, &[t], &opts, false);
        }
        assert!(m.store.stats.bytes_read.load(Relaxed) > 0);
        assert_eq!(
            m.stats.cand_refined.load(Relaxed),
            m.stats.cand_uses.load(Relaxed)
        );
    }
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
        bundles: 0,
        channel_order: None,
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
        refine_rank: RefineRank::Gate,
        use_resident: false,
        ..Default::default()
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
            refine_rank: RefineRank::Gate,
            use_resident: false,
            ..Default::default()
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
fn rate_control_carries_budget_and_never_overspends() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("tidal-rate");
    let out = packed(&root, &t, DType::Bf16);
    let m = Model::load(&out, 64 << 20, 2, false).unwrap();
    let rec = m.store.low_rec;
    let opts = RunOpts {
        decode: Precision::Tidal,
        prefill_full: false,
        refine_top: 2,
        budget_bytes: rec,
        prefetch_hot: false,
        use_resident: false,
        rate_reservoir: 3.0,
        ..Default::default()
    };
    let mut s = m.new_session(KvMode::Q4);
    for &x in &toks() {
        m.forward(&mut s, &[x], &opts, false);
    }
    m.store.drain();
    // the reservoir only holds bytes earlier tokens did not spend, so the total stays within
    // one record per token
    let issued = m.stats.issued.load(Relaxed);
    assert!(issued > 0, "nothing queued");
    assert!(
        issued <= toks().len() as u64,
        "{issued} reads for {} tokens with a one-record budget",
        toks().len()
    );
    let r = *m.rate.lock();
    assert!(r.lambda >= 0.0 && r.reservoir <= 3 * rec, "{r:?}");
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
        refine_rank: RefineRank::Gate,
        use_resident: false,
        ..Default::default()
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
        refine_rank: RefineRank::Gate,
        use_resident: false,
        ..Default::default()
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

/// Guessed tokens change how many passes a text takes, not the text, and none stay behind.
#[test]
fn guessing_ahead_writes_the_same_text_in_fewer_passes() {
    let root = temp_dir("guess");
    let out = packed(&root, &Tiny::new(Family::Olmoe), DType::Q8);
    let model = Model::load(&out, 64 << 20, 2, false).unwrap();
    let write = |draft: usize, timed: bool| {
        let mut s = model.new_session(KvMode::K8V4);
        let mut g = Guesser::new(draft, &toks());
        let mut logits = model.forward(&mut s, &toks(), &full(), false);
        let mut text = Vec::new();
        let mut rows = Vec::new();
        for _ in 0..80 {
            let t = argmax(&logits);
            text.push(t);
            logits = if timed {
                model.next_logits(&mut s, t, &full(), &mut g)
            } else {
                next_logits_untimed(&model, &mut s, t, &full(), &mut g)
            };
            rows.extend_from_slice(&logits);
        }
        s.rollback(s.kv.len - g.held());
        assert_eq!(s.kv.len, toks().len() + text.len());
        assert_eq!(s.tokens[toks().len()..], text);
        (text, rows, g.passes)
    };
    let (text, rows, passes) = write(0, true);
    assert_eq!(passes, 80);
    let (text8, rows8, _) = write(8, true);
    assert_eq!(text, text8);
    assert!(rows == rows8, "the logits are the same to the last bit");
    let (text8, rows8, passes8) = write(8, false);
    assert_eq!(text, text8);
    assert!(rows == rows8, "the logits are the same to the last bit");
    // a tiny random model soon repeats itself, which is what the guesses feed on
    assert!(passes8 < 70, "{passes8} passes");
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

#[test]
fn profile_is_deterministic_and_leaves_outputs_unchanged() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("profile");
    let out = packed(&root, &t, DType::Bf16);
    let plain = Model::load(&out, 64 << 20, 2, false).unwrap();
    assert!(plain.profile.is_none());
    let p = tidal_core::profile::build(&out, 4).unwrap();
    assert_eq!(tidal_core::profile::build(&out, 4).unwrap(), p);
    assert!(p.scores().iter().all(|&s| s > 0.0));
    let m = Model::load(&out, 64 << 20, 2, false).unwrap();
    assert_eq!(m.profile.as_ref(), Some(&p));
    // scores only reorder refinement candidates: exact and base-only runs are unchanged
    let toks = toks();
    let base = RunOpts {
        decode: Precision::Base,
        prefill_full: false,
        ..Default::default()
    };
    for opts in [full(), base] {
        let mut a = plain.new_session(KvMode::F32);
        let mut b = m.new_session(KvMode::F32);
        assert_eq!(
            plain.forward(&mut a, &toks, &opts, true),
            m.forward(&mut b, &toks, &opts, true)
        );
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn profile_ranking_and_resident_planes() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("profile-rank");
    let out = packed(&root, &t, DType::Bf16);
    tidal_core::profile::build(&out, 4).unwrap();
    let m = Model::load(&out, 64 << 20, 2, false).unwrap();
    let toks = toks();
    // warm the cache with every expert the prompt uses
    let mut a = m.new_session(KvMode::F32);
    m.forward(&mut a, &toks, &full(), true);
    m.store.drain();
    let tidal = RunOpts {
        decode: Precision::Tidal,
        prefill_full: false,
        refine_top: 1,
        budget_bytes: 0,
        lookahead: false,
        prefetch_hot: false,
        refine_rank: RefineRank::Profile,
        use_resident: false,
        ..Default::default()
    };
    let decode = |opts: &RunOpts| {
        m.stats.reset();
        let mut s = m.new_session(KvMode::F32);
        m.forward(&mut s, &toks[..2], opts, true);
        for &x in &toks[2..] {
            m.forward(&mut s, &[x], opts, false);
        }
        (
            m.stats.all_refined.load(Relaxed),
            m.stats.cand_refined.load(Relaxed),
            m.stats.all_uses.load(Relaxed),
        )
    };
    let (all, cand, uses) = decode(&tidal);
    assert_eq!(all, cand, "only candidates run refined");
    assert!(
        uses > all,
        "non-candidates ran refined without --use-resident"
    );
    // with every plane resident, --use-resident refines every use and reads nothing
    let reads = m.store.stats.reads.load(Relaxed);
    let (all, _, uses) = decode(&RunOpts {
        use_resident: true,
        ..tidal.clone()
    });
    assert_eq!(all, uses);
    assert_eq!(m.store.stats.reads.load(Relaxed), reads);
    // both rankings run and pick one candidate per token
    let (_, cand_gate, _) = decode(&RunOpts {
        refine_rank: RefineRank::Gate,
        ..tidal
    });
    assert!(cand_gate > 0);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn tail_prefill_is_a_base_head_plus_exact_tail() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("tail-prefill");
    let out = packed(&root, &t, DType::Bf16);
    let m = Model::load(&out, 64 << 20, 2, false).unwrap();
    let toks = toks();
    let tidal = RunOpts {
        decode: Precision::Tidal,
        prefill_full: true,
        budget_bytes: 0,
        lookahead: false,
        prefetch_hot: false,
        ..Default::default()
    };
    // empty cache and zero budget: the head runs on base planes, the tail exact
    let opts = RunOpts {
        prefill_tail: 4,
        ..tidal.clone()
    };
    let mut a = m.new_session(KvMode::F32);
    let got = m.forward(&mut a, &toks, &opts, true);
    m.store.clear();
    // `prefill`, which the commands call, follows the same rule
    let mut p = m.new_session(KvMode::F32);
    let prefill = m.prefill(&mut p, &toks, &opts, true);
    assert!(close(&prefill, &got, 1e-6));
    m.store.clear();
    let mut b = m.new_session(KvMode::F32);
    let head = RunOpts {
        prefill_full: false,
        ..tidal.clone()
    };
    let mut want = m.forward(&mut b, &toks[..toks.len() - 4], &head, true);
    want.extend(m.forward(&mut b, &toks[toks.len() - 4..], &tidal, true));
    assert_eq!(a.kv.len, toks.len());
    assert!(close(&want, &got, 1e-6));
    // and it differs from an all-exact prefill
    m.store.clear();
    let mut c = m.new_session(KvMode::F32);
    let exact = m.forward(&mut c, &toks, &tidal, true);
    assert!(!close(&exact, &got, 1e-6));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn blocking_prefill_from_a_cold_cache_matches_a_warm_one() {
    // the pipelined fetch (reads waited for inside the parallel expert loop) gives the same
    // result as a fully cached run, with and without room in the cache
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("pipelined");
    let out = packed(&root, &t, DType::Bf16);
    let toks = toks();
    let mut want = None;
    for cache in [64usize << 20, 0] {
        let m = Model::load(&out, cache, 2, false).unwrap();
        for _ in 0..2 {
            let mut s = m.new_session(KvMode::F32);
            let got = m.forward(&mut s, &toks, &full(), true);
            match &want {
                None => want = Some(got),
                Some(w) => assert_eq!(w, &got, "cache={cache}"),
            }
        }
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn per_session_counters_and_priority_split() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("priority");
    let out = packed(&root, &t, DType::Bf16);
    let m = Model::load(&out, 64 << 20, 2, false).unwrap();
    let rec = m.store.low_rec;
    let toks = toks();
    let run = |prio: Vec<f32>| {
        m.store.clear();
        m.stats.reset();
        let opts = RunOpts {
            decode: Precision::Tidal,
            prefill_full: false,
            refine_top: 2,
            budget_bytes: 2 * rec,
            lookahead: false,
            prefetch_hot: false,
            priority: prio,
            ..Default::default()
        };
        let mut a = m.new_session(KvMode::Q4);
        let mut b = m.new_session(KvMode::Q4);
        for (i, &x) in toks.iter().enumerate() {
            let y = toks[(i + 5) % toks.len()];
            let mut ss = [&mut a, &mut b];
            m.forward_batch(&mut ss, &[(0, x), (1, y)], &opts, false);
            m.store.drain();
        }
        // per-session counters add up to the model's
        assert_eq!(a.cand_uses + b.cand_uses, m.stats.cand_uses.load(Relaxed));
        assert_eq!(
            a.cand_refined + b.cand_refined,
            m.stats.cand_refined.load(Relaxed)
        );
        assert!(!a.mass.is_empty() && a.working_set(3).len() == 3);
        (
            a.cand_refined as f64 / a.cand_uses as f64,
            m.stats.issued.load(Relaxed),
        )
    };
    let (_, pooled) = run(Vec::new());
    let (fg, prio) = run(vec![1.0, 0.0]);
    assert!(pooled > 0 && prio > 0);
    assert!(fg > 0.0, "the waited-on session gets refinements");
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn prefill_forecast_keeps_its_heaviest_refinements() {
    let t = Tiny::new(Family::Qwen3Moe);
    let root = temp_dir("forecast");
    let out = packed(&root, &t, DType::Bf16);
    let rec_m = Model::load(&out, 0, 1, false).unwrap();
    let rec = rec_m.store.low_rec;
    drop(rec_m);
    // a cache of 4 records: smaller than what the prefill touches
    let m = Model::load(&out, 4 * rec, 2, false).unwrap();
    let opts = RunOpts {
        decode: Precision::Tidal,
        prefill_full: true,
        forecast_slots: 3,
        forecast_tokens: 100,
        ..Default::default()
    };
    let mut s = m.new_session(KvMode::Q4);
    m.forward(&mut s, &toks(), &opts, false);
    m.store.drain();
    assert_eq!(m.store.protected(), 3);
    let ws = s.working_set(3);
    for k in ws {
        let (l, e) = (k as usize / t.experts, k as usize % t.experts);
        assert_eq!(m.store.state(l, e), 2, "forecast record {k} not resident");
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn priority_floor_caps_starvation() {
    use tidal_core::model::split_shares;
    let all = [true; 4];
    // no floor: a zero weight starves
    let s = split_shares(&[1.0, 0.0, 0.0, 0.0], &all, 0.0);
    assert_eq!(s, vec![1.0, 0.0, 0.0, 0.0]);
    // floor 0.5: each starved agent gets half an equal share
    let s = split_shares(&[1.0, 0.0, 0.0, 0.0], &all, 0.5);
    assert!((s[1] - 0.125).abs() < 1e-12 && (s[0] - 0.625).abs() < 1e-12);
    // floor 1: equal shares whatever the weights
    let s = split_shares(&[9.0, 1.0, 1.0, 1.0], &all, 1.0);
    assert!(s.iter().all(|x| (x - 0.25).abs() < 1e-12));
    // inactive sessions get nothing and don't count
    let s = split_shares(&[1.0, 1.0, 5.0], &[true, true, false], 0.0);
    assert_eq!(s, vec![0.5, 0.5, 0.0]);
    // shares of active sessions always sum to 1
    for f in [0.0, 0.3, 0.7, 1.0] {
        let s = split_shares(&[0.75, 0.083, 0.083, 0.083], &all, f);
        assert!((s.iter().sum::<f64>() - 1.0).abs() < 1e-9, "floor {f}");
        assert!(s.iter().all(|&x| x >= f / 4.0 - 1e-12));
    }
}

#[test]
fn base_planes_on_the_ssd_give_the_same_logits() {
    let root = temp_dir("base-ssd");
    let t = Tiny::new(Family::Qwen3Moe);
    let out = packed(&root, &t, DType::Q8);
    let ram = Model::load(&out, 64 << 20, 2, true).unwrap();
    if tidal_core::panel::isa().is_none() {
        // the portable kernels read rows, the file on the SSD is interleaved
        assert!(Model::load_base_on_ssd(&out, 64 << 20, 2, true).is_err());
        std::fs::remove_dir_all(&root).ok();
        return;
    }
    let run = |m: &Model, decode: Precision| {
        let opts = RunOpts {
            decode,
            prefill_full: decode == Precision::Full,
            ..Default::default()
        };
        let mut s = m.new_session(KvMode::F32);
        let mut l = m.forward(&mut s, &toks()[..8], &opts, true);
        for &t in &toks()[8..] {
            l.extend(m.forward(&mut s, &[t], &opts, false));
        }
        l
    };
    for again in [false, true] {
        // the second time the interleaved file is there and base.bin is not needed
        let ssd = Model::load_base_on_ssd(&out, 64 << 20, 2, true).unwrap();
        assert!(ssd.store.base_on_ssd() && ssd.store.base_bytes_total() == 0);
        assert_eq!(ssd.store.base_all(), ram.store.base_all());
        for p in [Precision::Base, Precision::Full] {
            assert_eq!(run(&ssd, p), run(&ram, p), "{p:?}");
        }
        drop(ssd);
        // the base reader threads fetch the planes not in RAM ahead of the kernels (a fresh
        // store, after the OS dropped the file from its cache: nothing maps it meanwhile)
        #[cfg(unix)]
        {
            let f = std::fs::File::open(out.join(tidal_core::store::BASE_PANELS)).unwrap();
            // SAFETY: plain syscall on an open file
            let _ = unsafe {
                libc::posix_fadvise(
                    std::os::fd::AsRawFd::as_raw_fd(&f),
                    0,
                    0,
                    libc::POSIX_FADV_DONTNEED,
                )
            };
            let ssd = Model::load_base_on_ssd(&out, 64 << 20, 2, true).unwrap();
            assert_eq!(run(&ssd, Precision::Base), run(&ram, Precision::Base));
            let read = &ssd.store.stats.base_bytes_read;
            let sec = std::time::Instant::now();
            while read.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                assert!(sec.elapsed().as_secs() < 5, "no base planes read ahead");
                std::thread::yield_now();
            }
        }
        if !again {
            std::fs::remove_file(out.join("base.bin")).unwrap();
        }
    }
    // packing into the same directory must not leave the old planes behind
    pack(&root.join("src"), &out, DType::Q8).unwrap();
    assert!(!out.join(tidal_core::store::BASE_PANELS).exists());
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn an_experts_base_half_leaves_ram_with_its_refinement() {
    let root = temp_dir("one-cache");
    let t = Tiny {
        layers: 4,
        experts: 8,
        ..Tiny::new(Family::Olmoe)
    };
    let out = packed(&root, &t, DType::Q8);
    if tidal_core::panel::isa().is_none() {
        std::fs::remove_dir_all(&root).ok();
        return;
    }
    let ram = Model::load(&out, 64 << 20, 2, true).unwrap();
    let rec = ram.store.low_rec;
    let run = |m: &Model| {
        let mut s = m.new_session(KvMode::F32);
        let mut l = m.forward(&mut s, &toks()[..4], &full(), true);
        for &t in &toks()[4..] {
            l.extend(m.forward(&mut s, &[t], &full(), false));
        }
        l
    };
    // a cache for 3 refinements: most experts come and go, and their base halves with them
    let ssd = Model::load_base_on_ssd(&out, 3 * rec, 2, true).unwrap();
    assert_eq!(run(&ssd), run(&ram));
    let dropped = ssd.store.stats.base_dropped.load(Relaxed);
    let evicted = ssd.store.stats.evictions.load(Relaxed);
    assert!(
        evicted > 0 && dropped == evicted,
        "{dropped} base halves for {evicted} evictions"
    );
    // letting go of an expert (the GPU took it) drops its base half too
    ssd.store.forget(0, 1);
    assert_eq!(ssd.store.stats.base_dropped.load(Relaxed), dropped + 1);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_long_prompt_does_not_push_writing_experts_out_of_the_cache() {
    let root = temp_dir("prompt-keeps");
    let t = Tiny {
        layers: 4,
        experts: 8,
        ..Tiny::new(Family::Olmoe)
    };
    let pack = packed(&root, &t, DType::Q8);
    let rec = Model::load(&pack, 0, 1, true).unwrap().store.low_rec;
    let m = Model::load(&pack, 6 * rec, 2, true).unwrap();
    let mut a = m.new_session(KvMode::F32);
    m.forward(&mut a, &toks()[..2], &full(), false);
    for &t in &toks()[2..6] {
        m.forward(&mut a, &[t], &full(), false);
    }
    let held = |m: &Model| {
        (0..4)
            .flat_map(|l| (0..8).map(move |e| (l, e)))
            .filter(|&(l, e)| m.store.state(l, e) == 2)
            .collect::<Vec<_>>()
    };
    let writing = held(&m);
    assert!(!writing.is_empty());
    // another session reads a long prompt: every expert, far more than the cache holds
    let mut b = m.new_session(KvMode::F32);
    let long: Vec<u32> = (0..64).map(|i| (i * 37 % 200) as u32 + 1).collect();
    let with = m.forward(&mut b, &long, &full(), true);
    let after = held(&m);
    assert!(
        writing.iter().all(|k| after.contains(k)),
        "the prompt pushed out {:?}",
        writing
            .iter()
            .filter(|k| !after.contains(k))
            .collect::<Vec<_>>()
    );
    // and reads the same as on a model with room for every expert
    let big = Model::load(&pack, 64 * rec, 2, true).unwrap();
    let mut c = big.new_session(KvMode::F32);
    assert_eq!(with, big.forward(&mut c, &long, &full(), true));
    std::fs::remove_dir_all(&root).ok();
}

/// A checkpoint in Qwen's FP8 layout (Qwen3.5-122B-A10B-FP8: each expert's matrices apart, in
/// FP8 E4M3 with a scale per 128 x 128 block) packs to the same model as the f32 values its codes
/// stand for: the packer reads FP8 as those values.
#[test]
fn an_fp8_checkpoint_packs_as_the_values_it_stands_for() {
    let root = temp_dir("fp8");
    let (src, q, f) = (root.join("src"), root.join("fp8"), root.join("f32"));
    std::fs::create_dir_all(&src).unwrap();
    common::write_qwen3_5_heads(&src, 11, 4, 8);
    common::write_qwen3_5_fp8_twins(&src, &q, &f);
    let (pq, pf) = (root.join("pack-fp8"), root.join("pack-f32"));
    tidal_core::pack::pack(&q, &pq, DType::GgQ8_0).unwrap();
    tidal_core::pack::pack(&f, &pf, DType::GgQ8_0).unwrap();
    for file in ["base.bin", "low.bin", "dense.bin"] {
        let (a, b) = (
            std::fs::read(pq.join(file)).unwrap(),
            std::fs::read(pf.join(file)).unwrap(),
        );
        assert!(a == b, "{file} differs ({} and {} bytes)", a.len(), b.len());
    }
    std::fs::remove_dir_all(&root).ok();
}

/// Real tensors of Qwen3.5-122B-A10B-FP8 (BF16 block scales), fetched by `tools/fp8_real.py`:
/// the packer's FP8 reading gives exactly torch's float8_e4m3fn dequantization. Ignored unless
/// `TIDAL_FP8_REAL_DIR` names the script's output.
#[test]
#[ignore]
fn real_fp8_tensors_read_as_torch_dequantizes_them() {
    let Some(dir) = std::env::var_os("TIDAL_FP8_REAL_DIR") else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let ck = tidal_core::pack::Checkpoint::open(&dir.join("fp8")).unwrap();
    let bytes = std::fs::read(dir.join("ref.safetensors")).unwrap();
    let refs = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let mut n = 0;
    for (name, t) in refs.tensors() {
        let want: Vec<f32> = t
            .data()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let (got, shape) = ck.f32(&name).unwrap();
        assert_eq!(shape, t.shape(), "{name}");
        let bad = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(bad, 0, "{name}: {bad} of {} values differ", want.len());
        n += 1;
    }
    eprintln!("{n} real FP8 tensors read exactly as torch dequantizes them");
    assert!(n > 0);
}

#[test]
fn reading_ahead_in_prefill_changes_no_result() {
    let root = temp_dir("prefill-ahead");
    let t = Tiny {
        layers: 4,
        experts: 8,
        ..Tiny::new(Family::Olmoe)
    };
    let pack = packed(&root, &t, DType::Q8);
    let run = |slots: usize, ahead: bool| {
        let rec = Model::load(&pack, 0, 1, true).unwrap().store.low_rec;
        let m = Model::load(&pack, slots * rec, 2, true).unwrap();
        let opts = RunOpts {
            prefill_ahead: ahead,
            ..full()
        };
        let mut s = m.new_session(KvMode::F32);
        m.forward(&mut s, &toks(), &opts, true)
    };
    // room for everything, for one layer and a bit, for part of a layer, and for nothing
    for slots in [32, 10, 3, 0] {
        assert_eq!(run(slots, true), run(slots, false), "{slots} slots");
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn full_mode_reads_the_next_layers_refinements_ahead_with_no_change() {
    let root = temp_dir("full-ahead");
    let t = Tiny {
        layers: 4,
        experts: 8,
        ..Tiny::new(Family::Olmoe)
    };
    let pack = packed(&root, &t, DType::Q8);
    let run = |slots: usize, lookahead: bool| {
        let rec = Model::load(&pack, 0, 1, true).unwrap().store.low_rec;
        let m = Model::load(&pack, slots * rec, 2, true).unwrap();
        let opts = RunOpts {
            lookahead,
            full_ahead: lookahead,
            ..full()
        };
        let mut s = m.new_session(KvMode::F32);
        let mut l = m.forward(&mut s, &toks()[..4], &opts, true);
        m.stats.reset();
        for &t in &toks()[4..] {
            l.extend(m.forward(&mut s, &[t], &opts, false));
        }
        (l, m.stats.lookahead_issued.load(Relaxed))
    };
    // room for everything, for part of a layer, and for nothing
    for slots in [32, 3, 0] {
        let (on, issued) = run(slots, true);
        let (off, none) = run(slots, false);
        assert_eq!(on, off, "{slots} slots");
        assert_eq!(none, 0);
        if slots == 32 {
            assert!(issued > 0, "exact decode read nothing ahead");
        }
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn fewer_experts_apply_to_decode_only() {
    let root = temp_dir("max-experts");
    let m = Model::load(
        &packed(&root, &Tiny::new(Family::Olmoe), DType::Q8),
        64 << 20,
        2,
        true,
    )
    .unwrap();
    let run = |max_experts: usize| {
        let opts = RunOpts {
            max_experts,
            ..full()
        };
        let mut s = m.new_session(KvMode::F32);
        let prompt = m.prefill(&mut s, &toks(), &opts, true);
        m.stats.reset();
        let step = m.forward(&mut s, &[7], &opts, false);
        (prompt, step, m.stats.all_uses.load(Relaxed))
    };
    // this model routes each token to 2 experts in each of 2 layers
    let (all, one) = (run(0), run(1));
    assert_eq!((all.2, one.2), (4, 2));
    assert_eq!(all.0, one.0, "the prompt still runs every expert");
    assert_ne!(all.1, one.1);
    assert_eq!(all.1, run(2).1);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn refinements_that_arrive_in_time_count_in_every_counter() {
    use std::sync::atomic::Ordering::Relaxed;
    let root = temp_dir("late-counts");
    let out = packed(&root, &Tiny::new(Family::Qwen3Moe), DType::Bf16);
    let m = Model::load(&out, 64 << 20, 2, false).unwrap();
    // nothing cached and all the time in the world: candidates run refined on the late planes
    let opts = RunOpts {
        decode: Precision::Tidal,
        wait_us: 5_000_000,
        lookahead: false,
        ..Default::default()
    };
    let mut s = m.new_session(KvMode::F32);
    for t in toks() {
        m.forward(&mut s, &[t], &opts, false);
    }
    let refined = m.stats.cand_refined.load(Relaxed);
    assert!(refined > 0);
    assert_eq!(m.stats.cand_bundles.load(Relaxed), refined);
    let by_layer: u64 = m.stats.layer_cand.lock().iter().map(|l| l.1).sum();
    assert_eq!(by_layer, refined);
    assert_eq!(s.cand_refined, refined);
    std::fs::remove_dir_all(root).unwrap();
}
