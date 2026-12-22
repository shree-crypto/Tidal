// SPDX-License-Identifier: AGPL-3.0-only
//! Expert store: asynchronous refinement reads, the bounded LRU cache, blocking fetches, and
//! capacity changes at run time (memory lending). Runs on a tiny pack, for both read backends.

mod common;

use common::{temp_dir, write_checkpoint, Family, Tiny};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use tidal_core::pack::{pack, DType, PackMeta};
use tidal_core::store::ExpertStore;

/// A pack with more experts than the default tiny model, so capacity limits bite.
fn tiny_pack(name: &str) -> (PathBuf, PathBuf) {
    let root = temp_dir(name);
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    let mut t = Tiny::new(Family::Qwen3Moe);
    t.experts = 16;
    write_checkpoint(&src, &t, 5);
    pack(&src, &out, DType::Bf16).unwrap();
    (root, out)
}

fn open(dir: &Path, cache_slots: usize, magnitude: bool) -> ExpertStore {
    let meta = PackMeta::load(dir).unwrap();
    ExpertStore::open_with(dir, &meta, cache_slots * meta.low_rec, 2, false, magnitude).unwrap()
}

/// The low record of (l, e) as written in low.bin.
fn low_record(dir: &Path, s: &ExpertStore, l: usize, e: usize) -> Vec<u8> {
    let all = std::fs::read(dir.join("low.bin")).unwrap();
    let k = l * s.experts + e;
    all[k * s.low_rec..(k + 1) * s.low_rec].to_vec()
}

#[test]
fn reads_land_in_cache_with_the_right_bytes() {
    let (root, dir) = tiny_pack("store-read");
    for magnitude in [true, false] {
        let s = open(&dir, 64, magnitude);
        assert_eq!(s.state(1, 3), 0);
        assert!(s.try_low(1, 3).is_none());
        assert!(s.request(1, 3));
        assert!(
            !s.request(1, 3),
            "a second request for the same record is a no-op"
        );
        s.drain();
        assert_eq!(s.state(1, 3), 2);
        assert_eq!((s.resident(), s.loading()), (1, 0));
        let got = s.try_low(1, 3).unwrap();
        assert_eq!(
            got.as_slice(),
            &low_record(&dir, &s, 1, 3)[..],
            "magnitude={magnitude}"
        );
        // a blocking fetch of a resident record returns the same buffer without a new read
        let reads = s.stats.reads.load(Relaxed);
        let again = s.fetch_blocking(1, 3).unwrap();
        assert!(std::sync::Arc::ptr_eq(&got, &again));
        assert_eq!(s.stats.reads.load(Relaxed), reads);
        // base planes are pinned and sliced per expert
        let meta = PackMeta::load(&dir).unwrap();
        let base = std::fs::read(dir.join("base.bin")).unwrap();
        let k = s.experts + 3;
        assert_eq!(
            s.base(1, 3),
            &base[k * meta.base_rec..(k + 1) * meta.base_rec]
        );
        assert_eq!(s.base_bytes_total(), base.len());
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn cache_stays_within_capacity_and_evicts_lru() {
    let (root, dir) = tiny_pack("store-lru");
    let s = open(&dir, 3, false);
    assert_eq!(s.capacity(), 3 * s.low_rec);
    for e in 0..3 {
        assert!(s.request(0, e));
        s.drain();
    }
    // touch expert 0, so expert 1 is now the least recently used
    assert!(s.try_low(0, 0).is_some());
    assert!(s.request(0, 5));
    s.drain();
    assert_eq!(s.resident(), 3);
    assert_eq!(s.state(0, 1), 0, "the LRU entry should have been evicted");
    for e in [0, 2, 5] {
        assert_eq!(s.state(0, e), 2, "expert {e}");
    }
    assert_eq!(s.stats.evictions.load(Relaxed), 1);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn held_buffers_are_never_evicted() {
    let (root, dir) = tiny_pack("store-held");
    let s = open(&dir, 2, false);
    s.request(0, 0);
    s.request(0, 1);
    s.drain();
    let held = s.try_low(0, 0).unwrap();
    s.set_capacity(0);
    assert_eq!(s.resident(), 1, "the held entry stays until it is released");
    assert_eq!(s.state(0, 0), 2);
    // with no room, a request is refused and a blocking fetch reads into a private buffer
    assert!(!s.request(0, 7));
    let private = s.fetch_blocking(0, 7).unwrap();
    assert_eq!(private.as_slice(), &low_record(&dir, &s, 0, 7)[..]);
    assert_eq!(s.state(0, 7), 0);
    drop(held);
    s.set_capacity(0);
    assert_eq!(s.resident(), 0);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn shrinking_while_reads_are_in_flight_stays_within_capacity() {
    // Memory lending shrinks the cache at any time. Reads still in flight when it shrinks must
    // not land in the cache past the new capacity.
    let (root, dir) = tiny_pack("store-shrink");
    for magnitude in [true, false] {
        for round in 0..20 {
            let s = open(&dir, 32, magnitude);
            for l in 0..2 {
                for e in 0..16 {
                    s.request(l, e);
                }
            }
            s.set_capacity(2 * s.low_rec);
            s.drain();
            assert!(
                s.resident() <= 2,
                "magnitude={magnitude} round {round}: {} entries resident with room for 2",
                s.resident()
            );
            // a blocking fetch after the shrink still works
            let b = s.fetch_blocking(1, 15).unwrap();
            assert_eq!(b.as_slice(), &low_record(&dir, &s, 1, 15)[..]);
        }
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn clear_empties_the_cache() {
    let (root, dir) = tiny_pack("store-clear");
    let s = open(&dir, 8, true);
    for e in 0..4 {
        s.request(1, e);
    }
    s.clear();
    assert_eq!((s.resident(), s.loading()), (0, 0));
    assert_eq!(s.stats.reads.load(Relaxed), 4);
    assert_eq!(s.stats.bytes_read.load(Relaxed), 4 * s.low_rec as u64);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn open_rejects_a_truncated_base_file() {
    let (root, dir) = tiny_pack("store-truncated");
    let meta = PackMeta::load(&dir).unwrap();
    let base = std::fs::read(dir.join("base.bin")).unwrap();
    std::fs::write(dir.join("base.bin"), &base[..base.len() - 1]).unwrap();
    let e = ExpertStore::open_with(&dir, &meta, 0, 1, false, false)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("base.bin"), "{e}");
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_blocking_fetch_is_counted_once_even_when_the_cache_shrinks_under_it() {
    // A blocking fetch that queued a read and then found its entry evicted by a shrink reads
    // privately instead. That is still one fetch, so the counter must not exceed the calls.
    let (root, dir) = tiny_pack("store-count");
    for magnitude in [true, false] {
        let s = std::sync::Arc::new(open(&dir, 1, magnitude));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let shrinker = {
            let (s, stop) = (s.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(Relaxed) {
                    s.set_capacity(0);
                    s.set_capacity(s.low_rec);
                }
            })
        };
        let mut calls = 0u64;
        for _ in 0..20 {
            for l in 0..2 {
                for e in 0..16 {
                    let b = s.fetch_blocking(l, e).unwrap();
                    assert_eq!(b.as_slice(), &low_record(&dir, &s, l, e)[..]);
                    calls += 1;
                }
            }
        }
        stop.store(true, Relaxed);
        shrinker.join().unwrap();
        let counted = s.stats.blocking_fetches.load(Relaxed);
        assert!(
            counted <= calls,
            "magnitude={magnitude}: {counted} blocking fetches counted for {calls} calls"
        );
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn mass_policy_evicts_light_experts_and_screens_speculative_reads() {
    let (root, dir) = tiny_pack("store-mass");
    let s = open(&dir, 3, false);
    s.track_mass(1000.0);
    assert!(s.tracks_mass());
    // experts 0..3 of layer 0 get gate weight 0.5, 0.1, 0.3
    s.observe(0, [(0, 0.5f32), (1, 0.1), (2, 0.3)].into_iter());
    s.tick(1);
    for e in 0..3 {
        assert!(s.request(0, e));
        s.drain();
    }
    // expert 0 is the least recently used, but the lightest (expert 1) goes
    s.observe(0, [(5, 0.2f32)].into_iter());
    s.tick(1);
    assert!(s.request(0, 5));
    s.drain();
    assert_eq!(s.state(0, 1), 0, "lowest gate mass should be evicted");
    for e in [0, 2, 5] {
        assert_eq!(s.state(0, e), 2, "expert {e}");
    }
    // a speculative read of an expert lighter than everything cached is refused...
    s.observe(0, [(6, 0.01f32)].into_iter());
    s.tick(1);
    assert!(!s.request_if_heavier(0, 6));
    assert_eq!(s.state(0, 6), 0);
    // hot_missing lists absent experts heavier than the lightest cached one, heaviest first
    s.observe(1, [(3, 0.9f32), (4, 0.25)].into_iter());
    s.tick(1);
    assert_eq!(s.hot_missing(8), vec![(1, 3), (1, 4)]);
    assert_eq!(s.hot_missing(1), vec![(1, 3)]);
    // mass decays: after many half-lives an old heavy expert ranks like a new light one
    s.tick(20_000);
    s.observe(1, [(7, 0.05f32)].into_iter());
    assert_eq!(s.hot_missing(1), vec![(1, 7)]);
    // ...but a demand read always gets in, evicting the lightest entry
    assert!(s.request(0, 6));
    s.drain();
    assert_eq!(s.state(0, 6), 2);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn lru_policy_tracks_no_mass() {
    let (root, dir) = tiny_pack("store-nomass");
    let s = open(&dir, 2, false);
    assert!(!s.tracks_mass());
    s.observe(0, [(0, 1.0f32)].into_iter());
    s.tick(1);
    assert!(s.hot_missing(4).is_empty());
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn open_rejects_a_truncated_low_file_before_serving_refinements() {
    let (root, dir) = tiny_pack("store-truncated-low");
    let meta = PackMeta::load(&dir).unwrap();
    let low = dir.join("low.bin");
    let size = std::fs::metadata(&low).unwrap().len();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&low)
        .unwrap()
        .set_len(size - meta.low_rec as u64)
        .unwrap();
    for magnitude in [true, false] {
        let err = ExpertStore::open_with(&dir, &meta, 0, 1, false, magnitude)
            .err()
            .expect("truncated low.bin was accepted");
        assert!(err.to_string().contains("low.bin"), "{err}");
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn protected_entries_are_evicted_last() {
    let (root, dir) = tiny_pack("store-protect");
    let s = open(&dir, 2, false);
    for e in 0..2 {
        assert!(s.request(0, e));
        s.drain();
    }
    // expert 0 is the LRU entry, but protected: expert 1 goes instead
    s.protect(&[s.key(0, 0)], 10);
    assert_eq!(s.protected(), 1);
    assert!(s.request(0, 2));
    s.drain();
    assert_eq!(s.state(0, 0), 2);
    assert_eq!(s.state(0, 1), 0);
    // protection runs out with the token clock
    s.tick(10);
    assert_eq!(s.protected(), 0);
    assert!(s.request(0, 3));
    s.drain();
    assert_eq!(s.state(0, 0), 0, "unprotected LRU entry is evicted again");
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn open_with_rejects_overflowing_record_sizes() {
    let (root, dir) = tiny_pack("store-overflow");
    let mut meta = PackMeta::load(&dir).unwrap();
    meta.low_rec = usize::MAX;
    assert!(ExpertStore::open_with(&dir, &meta, 0, 1, false, false).is_err());
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn freq_policy_counts_passes_not_tokens_and_screens_demand_reads() {
    let (root, dir) = tiny_pack("store-freq");
    let s = open(&dir, 3, false);
    s.track_freq(1000.0, 8);
    assert_eq!(s.vote_top(), 8);
    // expert 0 is chosen by four tokens in one pass: one vote (one copy saves one read), so a
    // later single vote for expert 9 already ranks above it
    s.observe(0, [(0, 0.9f32), (0, 0.9), (0, 0.9), (0, 0.9)].into_iter());
    s.tick(4);
    s.observe(0, [(9, 0.01f32)].into_iter());
    s.tick(1);
    assert_eq!(s.hot_missing(2), vec![(0, 9), (0, 0)]);
    // two votes each for experts 0, 1 and 2
    s.observe(0, [(1, 0.01f32), (2, 0.01)].into_iter());
    s.tick(1);
    s.observe(0, [(1, 0.01f32), (2, 0.01), (0, 0.5)].into_iter());
    s.tick(1);
    // with free slots every demand read is admitted
    for e in 0..3 {
        assert!(s.request(0, e));
        s.drain();
    }
    // a cold expert (one vote, fewer than every cached one) is not read at all
    s.observe(0, [(5, 1.0f32)].into_iter());
    s.tick(1);
    let reads = s.stats.reads.load(Relaxed);
    assert!(
        !s.request(0, 5),
        "a colder expert must not displace a hotter one"
    );
    s.drain();
    assert_eq!(s.state(0, 5), 0);
    assert_eq!(s.stats.reads.load(Relaxed), reads);
    assert_eq!(s.stats.refused.load(Relaxed), 1);
    // its history survives the refusal: with two more votes it outranks the weakest cached
    // expert and gets in
    for _ in 0..2 {
        s.observe(0, [(5, 0.01f32)].into_iter());
        s.tick(1);
    }
    assert!(s.request(0, 5));
    s.drain();
    assert_eq!(s.state(0, 5), 2);
    assert_eq!(s.resident(), 3);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn pinned_refinements_live_outside_the_cache() {
    let (root, dir) = tiny_pack("store-pin");
    let mut s = open(&dir, 1, false);
    let k = s.key(1, 2);
    assert_eq!(s.pin(&[k, k]), 1);
    assert_eq!(s.pinned_bytes(), s.low_rec);
    assert_eq!(s.state(1, 2), 2);
    assert!(!s.request(1, 2), "a pinned record is never queued");
    let got = s.try_low(1, 2).unwrap();
    assert_eq!(got.as_slice(), &low_record(&dir, &s, 1, 2)[..]);
    let b = s.fetch_blocking(1, 2).unwrap();
    assert!(std::sync::Arc::ptr_eq(&got, &b));
    // the one cache slot is still free for others, and shrinking never touches pins
    assert!(s.request(0, 0));
    s.drain();
    s.set_capacity(0);
    assert!(s.try_low(1, 2).is_some());
    assert!(s.base_error_energy(1, 2) > 0.0);
    std::fs::remove_dir_all(&root).ok();
}
