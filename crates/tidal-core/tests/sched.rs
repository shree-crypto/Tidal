// SPDX-License-Identifier: AGPL-3.0-only
//! Several agents on one model with pause-driven memory lending: a paused agent's KV goes to SSD
//! and its RAM is lent to the refinement cache; on resume the cache shrinks and the KV comes back
//! unchanged.

mod common;

use common::{temp_dir, write_checkpoint, Family, Tiny};
use tidal_core::kv::KvMode;
use tidal_core::model::{Model, Precision, RunOpts};
use tidal_core::pack::{pack, DType};
use tidal_core::sched::Engine;

const CTX: usize = 64;

fn engine(name: &str, lending: bool, guard: f64) -> (std::path::PathBuf, Engine) {
    let root = temp_dir(name);
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    write_checkpoint(&src, &Tiny::new(Family::Qwen3Moe), 9);
    pack(&src, &out, DType::Bf16).unwrap();
    let m = Model::load(&out, 0, 1, false).unwrap();
    let kv_reserve = CTX * m.new_session(KvMode::Q4).kv.bytes_per_token();
    // room for the fixed parts, two agents' KV and 1 MB of cache
    let reserve = 1 << 20;
    let budget =
        m.dense_bytes() + m.store.base_bytes_total() + reserve + 2 * kv_reserve + (1 << 20);
    let e = Engine::new(
        m,
        2,
        KvMode::Q4,
        CTX,
        budget,
        reserve,
        lending,
        guard,
        root.join("spill"),
    )
    .unwrap();
    (root, e)
}

fn opts() -> RunOpts {
    RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    }
}

#[test]
fn lending_grows_the_cache_and_restores_kv_exactly() {
    let (root, mut e) = engine("sched-lend", true, 0.25);
    e.incremental_spill = false;
    assert_eq!(
        e.model.store.capacity() / e.model.store.low_rec,
        e.cache_capacity() / e.model.store.low_rec
    );
    let prompt: Vec<u32> = (0..10).map(|i| i * 7).collect();
    for i in 0..2 {
        let Engine { model, agents, .. } = &mut e;
        model.forward(&mut agents[i].sess, &prompt, &opts(), false);
    }
    let cap_active = e.cache_capacity();
    e.pause(0).unwrap();
    // 75% of agent 0's KV reservation is lent to the cache
    let lent = e.cache_capacity() - cap_active;
    assert_eq!(lent, (e.kv_reserve as f64 * 0.75) as usize);
    assert_eq!(e.agents[0].sess.kv.bytes(), 0, "paused KV leaves RAM");
    let spill = root.join("spill").join("agent0.kv");
    assert!(spill.exists());
    assert!(e.stats.spill_bytes > 0);
    // pausing twice is a no-op
    e.pause(0).unwrap();
    assert_eq!(e.stats.pauses, 1);
    e.resume(0).unwrap();
    assert_eq!(e.cache_capacity(), cap_active);
    assert!(!spill.exists(), "the snapshot is removed after restore");
    assert_eq!(e.stats.restore_bytes, e.stats.spill_bytes);
    e.resume(0).unwrap();
    // the restored agent continues exactly like the one that never paused
    let Engine { model, agents, .. } = &mut e;
    let (a, b) = agents.split_at_mut(1);
    let la = model.forward(&mut a[0].sess, &[3], &opts(), false);
    let lb = model.forward(&mut b[0].sess, &[3], &opts(), false);
    assert_eq!(la, lb);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn without_lending_pause_keeps_kv_in_ram() {
    let (root, mut e) = engine("sched-nolend", false, 0.25);
    let prompt: Vec<u32> = (0..5).collect();
    let Engine { model, agents, .. } = &mut e;
    model.forward(&mut agents[0].sess, &prompt, &opts(), false);
    let cap = e.cache_capacity();
    let bytes = e.agents[0].sess.kv.bytes();
    e.pause(0).unwrap();
    assert!(e.agents[0].paused && !e.agents[0].spilled);
    assert_eq!(e.cache_capacity(), cap);
    assert_eq!(e.agents[0].sess.kv.bytes(), bytes);
    assert_eq!(e.stats.spill_bytes, 0);
    e.resume(0).unwrap();
    assert!(!e.agents[0].paused);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_budget_too_small_leaves_no_cache() {
    let root = temp_dir("sched-small");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    write_checkpoint(&src, &Tiny::new(Family::Qwen3Moe), 9);
    pack(&src, &out, DType::Bf16).unwrap();
    let m = Model::load(&out, 1 << 20, 1, false).unwrap();
    let e = Engine::new(
        m,
        1,
        KvMode::Q4,
        CTX,
        1000,
        0,
        true,
        0.25,
        root.join("spill"),
    )
    .unwrap();
    assert_eq!(e.cache_capacity(), 0);
    assert_eq!(e.model.store.capacity(), 0);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn resume_time_restore_reads_the_working_set_back() {
    let (root, mut e) = engine("sched-restore", true, 0.25);
    e.restore_slots = 4;
    let prompt: Vec<u32> = (0..10).map(|i| i * 7).collect();
    {
        let Engine { model, agents, .. } = &mut e;
        model.forward(&mut agents[0].sess, &prompt, &opts(), false);
    }
    e.pause(0).unwrap();
    assert!(!e.agents[0].ws.is_empty());
    e.model.store.clear();
    let n = e.prepare_resume(0);
    e.model.store.drain();
    assert!(n > 0, "nothing restored");
    assert_eq!(e.stats.ws_restore_reads, n as u64);
    assert!(e.model.store.resident() > 0);
    assert_eq!(e.prepare_resume(0), 0, "the snapshot is used once");
    e.resume(0).unwrap();
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn used_kv_accounting_gives_the_cache_unused_kv_and_applies_backpressure() {
    let (root, mut e) = engine("sched-used", false, 0.25);
    let reserved = e.cache_capacity();
    e.kv_used = true;
    let empty = e.cache_capacity();
    // short sessions hold one page each instead of the full --ctx reservation
    assert!(empty > reserved, "{empty} > {reserved}");
    let prompt: Vec<u32> = (0..20).map(|i| i * 3).collect();
    assert!(e.reserve_for(0, prompt.len()));
    {
        let Engine { model, agents, .. } = &mut e;
        model.forward(&mut agents[0].sess, &prompt, &opts(), false);
    }
    e.rebalance();
    let grown = e.cache_capacity();
    assert!(grown < empty, "the cache shrinks as a session grows");
    assert_eq!(
        e.model.store.capacity() / e.model.store.low_rec,
        grown / e.model.store.low_rec
    );
    // agent 0's KV is charged in whole pages: bytes() is exactly what is charged without headroom
    let held = e.agents[0].sess.kv.bytes();
    assert_eq!(held, e.agents[0].sess.kv.bytes_with(0));
    assert_eq!(held % e.agents[0].sess.kv.bytes_per_token(), 0);
    // backpressure: a tool result far larger than the budget is refused and changes nothing
    let cap = e.model.store.capacity();
    assert!(!e.reserve_for(1, 1 << 20));
    assert_eq!(e.model.store.capacity(), cap);
    std::fs::remove_dir_all(root).ok();
}

/// Two agents run the same prompt; agent 0 pauses and resumes through `f`, agent 1 never
/// pauses. Their next logits must match exactly.
fn paused_agent_matches(e: &mut Engine, f: impl FnOnce(&mut Engine)) {
    let prompt: Vec<u32> = (0..10).map(|i| i * 7).collect();
    for i in 0..2 {
        let Engine { model, agents, .. } = &mut *e;
        model.forward(&mut agents[i].sess, &prompt, &opts(), false);
    }
    f(e);
    let Engine { model, agents, .. } = e;
    let (a, b) = agents.split_at_mut(1);
    let la = model.forward(&mut a[0].sess, &[3], &opts(), false);
    let lb = model.forward(&mut b[0].sess, &[3], &opts(), false);
    assert_eq!(la, lb);
}

#[test]
fn incremental_spill_writes_only_new_kv_on_the_second_pause() {
    let (root, mut e) = engine("sched-incr", true, 0.25);
    paused_agent_matches(&mut e, |e| {
        e.pause(0).unwrap();
        let first = e.stats.spill_bytes;
        e.resume(0).unwrap();
        assert!(
            root.join("spill").join("agent0.kv").exists(),
            "kept for the next pause"
        );
        {
            let Engine { model, agents, .. } = &mut *e;
            model.forward(&mut agents[0].sess, &[5], &opts(), false);
            model.forward(&mut agents[1].sess, &[5], &opts(), false);
        }
        e.pause(0).unwrap();
        let bpt = e.agents[0].sess.kv.bytes_per_token() as u64;
        assert_eq!(
            e.stats.spill_bytes - first,
            bpt,
            "one new position appended"
        );
        e.resume(0).unwrap();
    });
    drop(e);
    assert!(
        !root.join("spill").join("agent0.kv").exists(),
        "removed with the engine"
    );
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn kv_prefetch_restores_before_resume_and_charges_the_kv_early() {
    let (root, mut e) = engine("sched-prefetch", true, 0.25);
    e.kv_prefetch = true;
    paused_agent_matches(&mut e, |e| {
        let active = e.cache_capacity();
        e.pause(0).unwrap();
        assert!(e.cache_capacity() > active, "lent while the tool runs");
        e.prepare_resume(0);
        assert!(e.agents[0].kv_pending.is_some());
        assert_eq!(
            e.cache_capacity(),
            active,
            "reclaimed when the restore starts"
        );
        e.resume(0).unwrap();
        assert!(e.agents[0].kv_pending.is_none());
        assert_eq!(e.stats.kv_prefetched, 1);
    });
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn adaptive_lending_keeps_short_pauses_in_ram() {
    let (root, mut e) = engine("sched-adaptive", true, 0.25);
    e.lend_min_pause = 4.0;
    paused_agent_matches(&mut e, |e| {
        // first pause: nothing known yet, so it is lent; it lasts one step
        e.clock = 10;
        e.pause(0).unwrap();
        assert!(e.agents[0].spilled);
        e.clock = 11;
        e.resume(0).unwrap();
        assert_eq!(e.agents[0].pause_est, 1.0);
        // second pause is predicted short: KV stays in RAM, nothing is written
        let written = e.stats.spill_bytes;
        e.pause(0).unwrap();
        assert!(e.agents[0].paused && !e.agents[0].spilled);
        assert_eq!(e.stats.spill_bytes, written);
        assert_eq!(e.stats.lend_skipped, 1);
        e.clock = 12;
        e.resume(0).unwrap();
    });
    std::fs::remove_dir_all(&root).ok();
}
