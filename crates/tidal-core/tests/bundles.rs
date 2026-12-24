// SPDX-License-Identifier: AGPL-3.0-only
//! Channel-bundle packs: the bundle-major layout changes nothing about the exact model, partial
//! records grow one read at a time, and Tidal mode with `bundle_reads` runs on partial prefixes
//! and reaches the exact result once every record is complete.

mod common;

use common::{max_rel_diff, temp_dir, write_checkpoint, Family, Tiny};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use tidal_core::kv::KvMode;
use tidal_core::model::{Model, Precision, RefineRank, RunOpts};
use tidal_core::pack::{pack_with, DType, PackOpts};
use tidal_core::quant::QuantMethod;

fn tiny() -> Tiny {
    let mut t = Tiny::new(Family::Olmoe);
    t.inter = 256; // 4 groups of 64 channels: 4 bundles
    t
}

fn pack_to(root: &Path, name: &str, bundles: usize, order: Option<Vec<Vec<u16>>>) -> PathBuf {
    let src = root.join("src");
    if !src.exists() {
        std::fs::create_dir_all(&src).unwrap();
        write_checkpoint(&src, &tiny(), 11);
    }
    let out = root.join(name);
    let opts = PackOpts {
        dense: DType::Bf16,
        quant: QuantMethod::Rtn,
        alpha: 0.5,
        bundles,
        channel_order: order,
    };
    pack_with(&src, &out, &opts).unwrap();
    out
}

fn toks() -> Vec<u32> {
    (0..10).map(|i| (i * 53 % 256) as u32).collect()
}

fn full() -> RunOpts {
    RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    }
}

fn decode(m: &Model, opts: &RunOpts) -> Vec<f32> {
    let mut s = m.new_session(KvMode::F32);
    let mut out = Vec::new();
    for &t in &toks() {
        out.extend(m.forward(&mut s, &[t], opts, false));
    }
    out
}

#[test]
fn bundle_layout_alone_changes_nothing() {
    let root = temp_dir("bundles-layout");
    let plain = pack_to(&root, "plain", 0, None);
    let bun = pack_to(&root, "bun", 4, None);
    let (mut a, b) = (
        Model::load(&plain, 64 << 20, 1, false).unwrap(),
        Model::load(&bun, 64 << 20, 1, false).unwrap(),
    );
    assert_eq!((b.store.nb, b.meta.bundles), (4, 4));
    // bundles run on the row kernels; the panel kernels add in another order
    assert!(!b.store.panels() && a.store.use_panels(false));
    assert_eq!(
        decode(&a, &full()),
        decode(&b, &full()),
        "same model, other layout"
    );
    // a complete record reads back row-major, byte for byte the plain pack's record
    for (l, e) in [(0, 0), (1, 3)] {
        let (x, y) = (
            a.store.fetch_blocking(l, e).unwrap(),
            b.store.fetch_blocking(l, e).unwrap(),
        );
        assert_eq!(
            &x.as_slice()[..a.store.low_payload],
            &y.as_slice()[..a.store.low_payload]
        );
    }
    // profile scores read the same planes through the bundle layout
    let (pa, pb) = (
        tidal_core::profile::build(&plain, 2).unwrap(),
        tidal_core::profile::build(&bun, 2).unwrap(),
    );
    assert_eq!(pa.to_bytes(), pb.to_bytes());
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn partial_records_grow_one_read_at_a_time() {
    let root = temp_dir("bundles-grow");
    let bun = pack_to(&root, "bun", 4, None);
    let m = Model::load(&bun, 64 << 20, 1, false).unwrap();
    let s = &m.store;
    for want in 1..=4usize {
        let got = s.request_bundles(1, 2, 1);
        assert_eq!(got, s.unit, "one bundle queued");
        s.drain();
        let (_, n) = s.try_low_partial(1, 2).unwrap();
        assert_eq!(n, want);
        assert_eq!(s.try_low(1, 2).is_some(), want == 4);
        assert_eq!(s.state(1, 2), if want == 4 { 2 } else { 0 });
    }
    assert_eq!(s.request_bundles(1, 2, 1), 0, "complete: nothing to read");
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn tidal_bundle_reads_run_partial_then_reach_exact() {
    let root = temp_dir("bundles-tidal");
    let t = tiny();
    let keys = t.layers * t.experts;
    // a non-trivial channel order: reversed
    let order: Vec<Vec<u16>> = (0..keys)
        .map(|_| (0..t.inter as u16).rev().collect())
        .collect();
    let bun = pack_to(&root, "bun", 4, Some(order));
    let plain = pack_to(&root, "plain", 0, None);
    let m = Model::load(&bun, 64 << 20, 1, false).unwrap();
    let exact = decode(&m, &full());
    // the permuted pack is the same float model; only down's quantisation groups differ
    let p = Model::load(&plain, 64 << 20, 1, false).unwrap();
    let d = max_rel_diff(&decode(&p, &full()), &exact);
    assert!(d < 0.25, "permuted pack drifts from the plain pack: {d}");
    m.store.clear();
    let opts = RunOpts {
        decode: Precision::Tidal,
        prefill_full: false,
        refine_top: t.top_k,
        budget_bytes: 1 << 30,
        lookahead: false,
        refine_rank: RefineRank::Gate,
        bundle_reads: 1,
        ..Default::default()
    };
    let first = decode(&m, &opts);
    assert!(first.iter().all(|v| v.is_finite()));
    // one bundle of each used expert has arrived: the next pass runs on part of their records
    m.store.drain();
    decode(&m, &opts);
    assert!(
        m.stats.cand_partial.load(Relaxed) > 0,
        "some experts ran on part of their record"
    );
    // keep decoding the same tokens: every bundle of every used expert arrives in turn
    for _ in 0..8 {
        m.store.drain();
        decode(&m, &opts);
    }
    m.store.drain();
    let last = decode(&m, &opts);
    assert!(
        max_rel_diff(&last, &exact) < 1e-4,
        "all records complete: exact result"
    );
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn calibration_reads_the_same_weights_however_they_are_kept_in_ram() {
    let root = temp_dir("bundles-calibrate");
    let plain = pack_to(&root, "plain", 0, None);
    let seqs = [toks()];
    let order = |rows: bool| {
        // a model loads interleaved where the CPU has the kernels for it
        let mut m = Model::load(&plain, 64 << 20, 1, false).unwrap();
        assert!(!rows || m.store.use_panels(false));
        // layer 0 only: later layers' inputs differ in the last bits between the two kernels
        let mut orders = tidal_core::bundles::calibrate(&m, &seqs, 8);
        orders.truncate(tiny().experts);
        orders
    };
    assert!(order(true) == order(false), "channel orders differ");
    std::fs::remove_dir_all(&root).ok();
}
