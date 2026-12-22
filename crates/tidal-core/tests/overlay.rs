// SPDX-License-Identifier: AGPL-3.0-only
//! Weight repair overlays on a tiny random checkpoint: an overlay changes base-plane runs only,
//! switching it off gives back the plain pack bit for bit, an identity overlay changes nothing,
//! and an overlay fitted on one pack is refused by another.

mod common;

use common::{temp_dir, write_checkpoint, Family, Tiny};
use std::path::Path;
use tidal_core::kv::KvMode;
use tidal_core::model::{Model, Precision, RunOpts};
use tidal_core::overlay::{self, BuildOpts, Overlay, PackId, Select};
use tidal_core::pack::{pack, DType};

fn toks() -> Vec<u32> {
    (0..16).map(|i| (i * 37 % 256) as u32).collect()
}

fn packed(root: &Path, seed: u64) -> std::path::PathBuf {
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    write_checkpoint(&src, &Tiny::new(Family::Olmoe), seed);
    pack(&src, &out, DType::Q8).unwrap();
    out
}

fn logits(m: &Model, mode: Precision) -> Vec<f32> {
    let opts = RunOpts {
        decode: mode,
        prefill_full: mode == Precision::Full,
        ..Default::default()
    };
    let mut s = m.new_session(KvMode::F32);
    m.forward(&mut s, &toks(), &opts, true)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn overlay_touches_base_runs_only_and_rolls_back_exactly() {
    let root = temp_dir("overlay");
    let dir = packed(&root, 42);
    let mut m = Model::load(&dir, 64 << 20, 2, true).unwrap();
    let plain_base = logits(&m, Precision::Base);
    let plain_full = logits(&m, Precision::Full);

    // an identity overlay (no corrections, all gains 1) changes nothing
    let mut id = Overlay::empty(PackId::of(&dir).unwrap());
    id.gain = Some(vec![1.0; m.cfg.layers * m.cfg.experts]);
    m.overlay = Some(id);
    assert_eq!(bits(&logits(&m, Precision::Base)), bits(&plain_base));

    // fit a real overlay on the model's own tokens
    let opts = BuildOpts {
        sparse_bytes: 1 << 20,
        mats: [true, true, true],
        gain: true,
        select: Select::Activation,
        ctx: 8,
        seed: 1,
        miss_weight: None,
    };
    let calib: Vec<u32> = (0..64).map(|i| (i * 11 % 256) as u32).collect();
    let ov = overlay::build(&mut m, &dir, &calib, &opts, serde_json::json!({})).unwrap();
    assert!(ov.corrections().iter().all(|&n| n > 0));
    let bytes = ov.to_bytes();
    std::fs::write(dir.join(overlay::FILE), &bytes).unwrap();
    let loaded = Overlay::load(&dir.join(overlay::FILE), &dir, &m.cfg).unwrap();
    assert_eq!(loaded, ov);
    m.overlay = Some(loaded);

    // base runs change, refined runs do not
    let ov_base = logits(&m, Precision::Base);
    assert_ne!(bits(&ov_base), bits(&plain_base));
    assert_eq!(bits(&logits(&m, Precision::Full)), bits(&plain_full));

    // switching it off gives the plain pack back bit for bit
    m.overlay = None;
    assert_eq!(bits(&logits(&m, Precision::Base)), bits(&plain_base));
    assert_eq!(bits(&logits(&m, Precision::Full)), bits(&plain_full));

    // the corrections move base-plane logits towards exact ones
    let err = |a: &[f32]| -> f64 {
        a.iter()
            .zip(&plain_full)
            .map(|(x, y)| ((x - y) as f64).powi(2))
            .sum()
    };
    assert!(
        err(&ov_base) < err(&plain_base),
        "overlay made base runs worse"
    );
}

#[test]
fn overlay_from_another_pack_is_refused() {
    let (ra, rb) = (temp_dir("overlay-a"), temp_dir("overlay-b"));
    let (da, db) = (packed(&ra, 1), packed(&rb, 2));
    let m = Model::load(&da, 64 << 20, 2, true).unwrap();
    let ov = Overlay::empty(PackId::of(&da).unwrap());
    let f = ra.join("o.bin");
    std::fs::write(&f, ov.to_bytes()).unwrap();
    assert!(Overlay::load(&f, &da, &m.cfg).is_ok());
    let err = Overlay::load(&f, &db, &m.cfg).unwrap_err();
    assert!(format!("{err:#}").contains("another pack"), "{err:#}");
}
