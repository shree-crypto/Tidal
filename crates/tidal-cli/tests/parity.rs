// SPDX-License-Identifier: AGPL-3.0-only
//! Parity with Hugging Face transformers on tiny random Qwen3-MoE and Mixtral checkpoints (no
//! download).
//!
//! Ignored by default: it needs Python 3 with PyTorch and transformers. Run it with
//!
//!     cargo test --release -p tidal-cli --test parity -- --ignored
//!
//! Set `TIDAL_PYTHON` to pick the interpreter (default `python3`). It runs
//! `tools/parity/qwen3_tiny_make.py` and `qwen3_tiny_ref.py` (and `mixtral_tiny.py`), packs the checkpoint with
//! `tidal pack --dense bf16`, writes logits with `tidal logits`, and checks that Tidal's exact
//! 4-bit and base-plane modes agree with the reference quantised the same way. The OLMoE parity
//! check against a real checkpoint (`tools/parity/reference.py`) is run by hand; see
//! `tools/parity/README.md`.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run(cmd: &mut Command) {
    let o = cmd.output().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
    assert!(
        o.status.success(),
        "{cmd:?} failed:\n{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
}

fn load(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

/// Share of positions with the same top-1 token, and the KL divergence at the last position.
fn compare(a: &Value, b: &Value) -> (f64, f64) {
    assert_eq!(a["ids"], b["ids"], "different inputs");
    let (pa, pb) = (
        a["positions"].as_array().unwrap(),
        b["positions"].as_array().unwrap(),
    );
    let top1 = pa
        .iter()
        .zip(pb)
        .filter(|(x, y)| x["top"][0][0] == y["top"][0][0])
        .count() as f64
        / pa.len() as f64;
    let lsm = |v: &Value| {
        let v: Vec<f64> = v
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let m = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z = v.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
        v.into_iter().map(|x| x - m - z).collect::<Vec<_>>()
    };
    let (la, lb) = (lsm(&a["last_logits"]), lsm(&b["last_logits"]));
    let kl = la.iter().zip(&lb).map(|(x, y)| x.exp() * (x - y)).sum();
    (top1, kl)
}

/// Pack the tiny checkpoint in `ck` (made by `make`), then compare `tidal logits` with the
/// reference that `reference(mode)` writes to `ck/ref_{mode}.json`, for exact 4-bit and base planes.
fn check(root: &Path, ck: &Path, vocab: usize, reference: impl Fn(&str)) {
    let ids: Vec<String> = (0..40)
        .map(|i| ((i * 97 + 13) % vocab).to_string())
        .collect();
    let ids = ids.join(",");
    std::fs::write(ck.join("ids.txt"), &ids).unwrap();
    let pack = root.join("pack");
    run(Command::new(env!("CARGO_BIN_EXE_tidal"))
        .args([
            "pack",
            "--src",
            ck.to_str().unwrap(),
            "--out",
            pack.to_str().unwrap(),
        ])
        .args(["--dense", "bf16"]));
    for (mode, prefill) in [("full", "full"), ("base", "base")] {
        reference(mode);
        let out = root.join(format!("eng_{mode}.json"));
        run(Command::new(env!("CARGO_BIN_EXE_tidal")).args([
            "logits",
            "--pack",
            pack.to_str().unwrap(),
            "--ids",
            &ids,
            "--out",
            out.to_str().unwrap(),
            "--mode",
            mode,
            "--prefill",
            prefill,
            "--kv",
            "f32",
        ]));
        let (top1, kl) = compare(&load(&ck.join(format!("ref_{mode}.json"))), &load(&out));
        eprintln!("{mode}: top-1 agreement {top1:.3}, last-position KL {kl:.2e}");
        // docs/RESULTS.md records 40/40 and KL 0.00004 for both modes (Qwen3-MoE)
        assert!(top1 >= 0.95, "{mode}: top-1 agreement {top1}");
        assert!(kl < 1e-3, "{mode}: KL {kl}");
    }
}

fn setup(name: &str) -> (String, PathBuf, PathBuf) {
    let py = std::env::var("TIDAL_PYTHON").unwrap_or_else(|_| "python3".into());
    let tools = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity");
    let root = std::env::temp_dir().join(format!("tidal-parity-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    (py, tools, root)
}

#[test]
#[ignore = "needs Python with PyTorch and transformers; run with --ignored"]
fn qwen3_tiny_matches_transformers() {
    let (py, tools, root) = setup("qwen3");
    run(Command::new(&py)
        .arg(tools.join("qwen3_tiny_make.py"))
        .current_dir(&root));
    let ck = root.join("qwen3-tiny");
    check(&root, &ck, 512, |mode| {
        run(Command::new(&py)
            .arg(tools.join("qwen3_tiny_ref.py"))
            .arg(mode)
            .current_dir(&ck))
    });
    std::fs::remove_dir_all(&root).ok();
}

#[test]
#[ignore = "needs Python with PyTorch and transformers; run with --ignored"]
fn mixtral_tiny_matches_transformers() {
    let (py, tools, root) = setup("mixtral");
    let script = tools.join("mixtral_tiny.py");
    run(Command::new(&py)
        .arg(&script)
        .arg("make")
        .current_dir(&root));
    let ck = root.join("mixtral-tiny");
    check(&root, &ck, 512, |mode| {
        run(Command::new(&py)
            .arg(&script)
            .args(["ref", mode])
            .current_dir(&ck))
    });
    std::fs::remove_dir_all(&root).ok();
}
