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
fn admission_checks_the_full_reservation_before_creating_the_spill_directory() {
    let root = temp_dir("sched-small");
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    write_checkpoint(&src, &Tiny::new(Family::Qwen3Moe), 9);
    pack(&src, &out, DType::Bf16).unwrap();
    let spill = root.join("spill");
    let m = Model::load(&out, 0, 1, false).unwrap();
    let kv_bytes = m.new_session(KvMode::Q4).kv.bytes_per_token();
    let reserve = 4096;
    let minimum = m.dense_bytes() + m.store.base_bytes_total() + reserve + 2 * CTX * kv_bytes;
    let build = |agents, ctx, budget, runtime, guard| {
        Engine::new(
            Model::load(&out, 1 << 20, 1, false).unwrap(),
            agents,
            KvMode::Q4,
            ctx,
            budget,
            runtime,
            true,
            guard,
            spill.clone(),
        )
    };
    assert!(build(2, CTX, minimum - 1, reserve, 0.25).is_err());
    for guard in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
        assert!(build(2, CTX, minimum, reserve, guard).is_err());
    }
    assert!(build(2, usize::MAX, usize::MAX, reserve, 0.0).is_err());
    assert!(build(usize::MAX, CTX, usize::MAX, reserve, 0.0).is_err());
    assert!(build(2, CTX, usize::MAX, usize::MAX, 1.0).is_err());
    assert!(!spill.exists());
    let e = build(2, CTX, minimum, reserve, 1.0).unwrap();
    assert_eq!(e.cache_capacity(), 0);
    assert_eq!(e.model.store.capacity(), 0);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn failed_resume_preserves_lending_and_can_be_retried() {
    let (root, mut e) = engine("sched-retry", true, 0.0);
    e.model
        .forward(&mut e.agents[0].sess, &[1, 2, 3], &opts(), false);
    let active = e.model.store.capacity();
    e.pause(0).unwrap();
    let lent = e.model.store.capacity();
    assert!(lent > active);
    let spill = root.join("spill").join("agent0.kv");
    let original = std::fs::read(&spill).unwrap();
    std::fs::write(&spill, &original[..8]).unwrap();

    assert!(e.resume(0).is_err());
    assert!(e.agents[0].paused && e.agents[0].spilled);
    assert_eq!(e.model.store.capacity(), lent);
    assert_eq!(e.stats.restore_bytes, 0);
    assert!(spill.exists());

    std::fs::write(&spill, original).unwrap();
    e.resume(0).unwrap();
    assert!(!e.agents[0].paused && !e.agents[0].spilled);
    assert_eq!(e.model.store.capacity(), active);
    assert_eq!(e.stats.restore_bytes, e.stats.spill_bytes);
    assert!(e.agents[0].sess.kv.bytes() > 0);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn failed_spill_does_not_count_as_a_pause() {
    let (root, mut e) = engine("sched-spill-failure", true, 0.25);
    let path = root.join("spill").join("agent0.kv");
    std::fs::create_dir(&path).unwrap();
    assert!(e.pause(0).is_err());
    assert!(!e.agents[0].paused && !e.agents[0].spilled);
    assert_eq!(e.stats.pauses, 0);
    std::fs::remove_dir(path).unwrap();
    e.pause(0).unwrap();
    assert_eq!(e.stats.pauses, 1);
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
fn discard_drops_a_paused_kv_and_takes_the_lent_ram_back() {
    let (root, mut e) = engine("sched-discard", true, 0.25);
    let prompt: Vec<u32> = (0..10).map(|i| i * 7).collect();
    {
        let Engine { model, agents, .. } = &mut e;
        model.forward(&mut agents[0].sess, &prompt, &opts(), false);
    }
    let cap_active = e.cache_capacity();
    e.pause(0).unwrap();
    let spill = root.join("spill").join("agent0.kv");
    assert!(spill.exists());
    assert!(e.cache_capacity() > cap_active);
    e.discard(0);
    assert!(!spill.exists(), "the snapshot is deleted");
    assert!(!e.agents[0].paused && !e.agents[0].spilled);
    assert_eq!(e.cache_capacity(), cap_active);
    assert_eq!(e.model.store.capacity(), cap_active);
    assert_eq!(e.stats.restore_bytes, 0, "nothing was read back");
    // discarding an active agent does nothing
    e.discard(1);
    assert_eq!(e.cache_capacity(), cap_active);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn kv_prefetch_ends_lending_early_and_resume_has_nothing_left() {
    let (root, mut e) = engine("sched-kvprefetch", true, 0.25);
    let prompt: Vec<u32> = (0..10).map(|i| i * 5).collect();
    let before = {
        let Engine { model, agents, .. } = &mut e;
        model.forward(&mut agents[0].sess, &prompt, &opts(), false);
        agents[0].sess.kv.bytes()
    };
    let active_cap = e.cache_capacity();
    e.pause(0).unwrap();
    let lent_cap = e.cache_capacity();
    assert!(lent_cap > active_cap);
    let n = e.prefetch_kv(0).unwrap();
    assert!(n > 0);
    assert!(e.agents[0].paused && !e.agents[0].spilled && e.agents[0].kv_ready);
    assert_eq!(
        e.cache_capacity(),
        active_cap,
        "lending ends with the prefetch"
    );
    assert_eq!(
        e.model.store.capacity() / e.model.store.low_rec,
        active_cap / e.model.store.low_rec
    );
    assert!(e.agents[0].sess.kv.bytes() > 0 && before > 0);
    assert_eq!(e.stats.restore_bytes, e.stats.spill_bytes);
    assert_eq!(e.prefetch_kv(0).unwrap(), 0);
    let restored = e.stats.restore_bytes;
    e.resume(0).unwrap();
    assert_eq!(e.stats.restore_bytes, restored, "resume reads nothing more");
    assert_eq!(e.stats.kv_prefetches, 1);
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
fn async_kv_prefetch_reads_in_the_background_and_charges_the_kv_early() {
    let (root, mut e) = engine("sched-prefetch", true, 0.25);
    e.kv_async = true;
    paused_agent_matches(&mut e, |e| {
        let active = e.cache_capacity();
        e.pause(0).unwrap();
        assert!(e.cache_capacity() > active, "lent while the tool runs");
        assert_eq!(
            e.prefetch_kv(0).unwrap(),
            0,
            "the read runs in the background"
        );
        assert!(e.agents[0].kv_pending.is_some());
        assert_eq!(e.prefetch_kv(0).unwrap(), 0, "a second call starts nothing");
        assert_eq!(
            e.cache_capacity(),
            active,
            "reclaimed when the restore starts"
        );
        e.resume(0).unwrap();
        assert!(e.agents[0].kv_pending.is_none());
        assert_eq!(e.stats.kv_prefetches, 1);
        assert_eq!(e.stats.restore_bytes, e.stats.spill_bytes);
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
