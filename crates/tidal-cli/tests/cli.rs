// SPDX-License-Identifier: AGPL-3.0-only
//! Runs the `tidal` binary end to end on a tiny random checkpoint: pack, info, logits, run, ppl,
//! bench, and the error messages for bad options.

#[path = "../../tidal-core/tests/common/mod.rs"]
mod common;

use common::{temp_dir, write_checkpoint, write_tokenizer, Family, Tiny};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn tidal(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tidal"))
        .args(args)
        .env_remove("TIDAL_IO")
        .output()
        .expect("run tidal")
}

fn ok(args: &[&str]) -> String {
    let o = tidal(args);
    assert!(
        o.status.success(),
        "tidal {args:?} failed:\n{}",
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8(o.stdout).unwrap()
}

fn fails(args: &[&str], msg: &str) {
    let o = tidal(args);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(!o.status.success(), "tidal {args:?} should fail");
    assert!(err.contains(msg), "tidal {args:?}: {err:?} lacks {msg:?}");
}

/// Write a tiny checkpoint with a tokenizer and pack it with `--dense`.
fn packed(root: &Path, dense: &str) -> PathBuf {
    let t = Tiny::new(Family::Qwen3Moe);
    let (src, out) = (root.join("src"), root.join(format!("pack-{dense}")));
    std::fs::create_dir_all(&src).unwrap();
    write_checkpoint(&src, &t, 11);
    write_tokenizer(&src, t.vocab);
    ok(&[
        "pack",
        "--src",
        src.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--dense",
        dense,
    ]);
    assert!(
        out.join("tokenizer.json").exists(),
        "pack copies the tokenizer"
    );
    out
}

#[test]
fn help_lists_the_commands() {
    for args in [&[][..], &["help"][..], &["--help"][..]] {
        let out = ok(args);
        for cmd in [
            "tidal pack",
            "tidal run",
            "tidal bench",
            "--mode tidal|base|full",
        ] {
            assert!(out.contains(cmd), "help lacks {cmd:?}");
        }
    }
}

#[test]
fn version_names_the_build() {
    let want = format!("tidal {}", env!("CARGO_PKG_VERSION"));
    for args in [&["version"][..], &["--version"][..]] {
        assert!(ok(args).starts_with(&want));
    }
}

#[test]
fn pack_info_and_logits() {
    let root = temp_dir("cli-logits");
    let pack = packed(&root, "q8");
    let p = pack.to_str().unwrap();
    let info = ok(&["info", "--pack", p]);
    assert!(info.contains("\"family\": \"qwen3_moe\""), "{info}");
    assert!(info.contains("(Q8)"), "{info}");
    // prefill and token-by-token decode write the same top-1 at every position
    let mut runs = Vec::new();
    for step in ["off", "on"] {
        let out = root.join(format!("logits-{step}.json"));
        ok(&[
            "logits",
            "--pack",
            p,
            "--ids",
            "1,2,3,4,5",
            "--out",
            out.to_str().unwrap(),
            "--mode",
            "full",
            "--kv",
            "f32",
            "--stepwise",
            step,
            "--cache-mb",
            "8",
        ]);
        let j: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(j["ids"], serde_json::json!([1, 2, 3, 4, 5]));
        assert_eq!(j["positions"].as_array().unwrap().len(), 5);
        assert_eq!(j["positions"][0]["top"].as_array().unwrap().len(), 10);
        assert_eq!(j["last_logits"].as_array().unwrap().len(), 256);
        runs.push(j);
    }
    let (prefill, step) = (&runs[0]["positions"], &runs[1]["positions"]);
    for i in 0..5 {
        assert_eq!(
            prefill[i]["top"][0][0], step[i]["top"][0][0],
            "position {i}"
        );
    }
    // text input goes through the pack's tokenizer
    let out = root.join("logits-text.json");
    ok(&[
        "logits",
        "--pack",
        p,
        "--text-in",
        "w1 w2 w3",
        "--out",
        out.to_str().unwrap(),
    ]);
    let j: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(j["ids"], serde_json::json!([1, 2, 3]));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn run_ppl_and_bench() {
    let root = temp_dir("cli-run");
    let pack = packed(&root, "bf16");
    let p = pack.to_str().unwrap();
    ok(&[
        "run", "--pack", p, "--prompt", "w5 w6 w7", "--n", "4", "--direct", "off",
    ]);
    let text = root.join("text.txt");
    let words: Vec<String> = (0..200).map(|i| format!("w{}", i * 31 % 250)).collect();
    std::fs::write(&text, words.join(" ")).unwrap();
    let out = ok(&[
        "ppl",
        "--pack",
        p,
        "--text",
        text.to_str().unwrap(),
        "--ctx",
        "64",
        "--prefix",
        "8",
        "--mode",
        "tidal",
        "--budget-mb",
        "1",
        "--threads",
        "2",
    ]);
    let j: serde_json::Value = serde_json::from_str(out.trim()).unwrap();
    // 200 tokens in chunks of 64: 3 full chunks and a tail of 8, each scored after an 8-token prefix
    assert_eq!(j["tokens_scored"], 3 * (64 - 8));
    let ppl = j["ppl"].as_f64().unwrap();
    assert!(ppl.is_finite() && ppl > 1.0, "ppl {ppl}");
    let spill = root.join("spill");
    for extra in [
        &["--lending", "on", "--batch", "on"][..],
        &["--lending", "off"][..],
    ] {
        let mut args = vec![
            "bench",
            "--pack",
            p,
            "--agents",
            "2",
            "--tokens",
            "6",
            "--pause-every",
            "3",
            "--pause-len",
            "2",
            "--ctx",
            "256",
            "--cache-mb",
            "4",
            "--reserve-mb",
            "1",
            "--spill-dir",
            spill.to_str().unwrap(),
        ];
        args.extend_from_slice(extra);
        let report: serde_json::Value = serde_json::from_str(&ok(&args)).unwrap();
        assert_eq!(report["decode_tokens"].as_f64(), Some(12.0));
        assert_eq!(report["prefill_mode"], "full");
        let wall = report["wall_s"].as_f64().unwrap();
        let forward_time = report["decode_s"].as_f64().unwrap();
        assert!(wall >= forward_time);
        let wall_rate = report["decode_wall_tok_s"].as_f64().unwrap();
        assert!((wall_rate * wall - 12.0).abs() < 1e-6);
        let calls = report["decode_forward_calls"].as_u64().unwrap();
        if report["batch"].as_bool().unwrap() {
            assert!(calls < 12);
        } else {
            assert_eq!(calls, 12);
        }
        let p50 = report["decode_forward_p50_ms"].as_f64().unwrap();
        let p95 = report["decode_forward_p95_ms"].as_f64().unwrap();
        let p99 = report["decode_forward_p99_ms"].as_f64().unwrap();
        assert!(0.0 < p50 && p50 <= p95 && p95 <= p99);
        assert!(report["prefill_drain_s"].as_f64().unwrap() >= 0.0);
        assert!(report["decode_drain_s"].as_f64().unwrap() >= 0.0);
    }
    ok(&[
        "bench",
        "--pack",
        p,
        "--agents",
        "2",
        "--tokens",
        "4",
        "--shared-prefix",
        "on",
        "--prefix-cache",
        "on",
        "--ctx",
        "1024",
        "--cache-mb",
        "4",
        "--spill-dir",
        spill.to_str().unwrap(),
    ]);
    std::fs::remove_dir_all(&root).ok();
}

/// Scoring a task's answer must not change what the model then writes, and `--warm on` must leave
/// nothing to read from the SSD.
#[test]
fn gen_scores_answers_and_bench_starts_warm() {
    let root = temp_dir("cli-gen");
    let pack = packed(&root, "bf16");
    let p = pack.to_str().unwrap();
    let (tasks, out) = (root.join("t.jsonl"), root.join("o.jsonl"));
    let task = |answer: serde_json::Value| serde_json::json!({"id": "a", "prompt": "w5 w6 w7 w8", "max_tokens": 4, "answer": answer});
    let lines = [task("w9 w10 w11".into()), task(serde_json::Value::Null)];
    std::fs::write(&tasks, format!("{}\n{}\n", lines[0], lines[1])).unwrap();
    let (tasks, o) = (tasks.to_str().unwrap(), out.to_str().unwrap());
    // no prefix cache, so both rows run the same prompt pass
    ok(&[
        "gen",
        "--pack",
        p,
        "--prompts",
        tasks,
        "--out",
        o,
        "--mode",
        "full",
        "--prefix-cache",
        "off",
    ]);
    let rows: Vec<serde_json::Value> = std::fs::read_to_string(&out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(rows[0]["text"], rows[1]["text"]);
    assert_eq!(rows[0]["gen_tokens"], rows[1]["gen_tokens"]);
    assert!(rows[0]["answer_nll"].as_f64().unwrap() > 0.0);
    assert!(rows[1]["answer_nll"].is_null());
    let spill = root.join("spill");
    let report: serde_json::Value = serde_json::from_str(&ok(&[
        "bench",
        "--pack",
        p,
        "--agents",
        "1",
        "--tokens",
        "4",
        "--ctx",
        "256",
        "--mode",
        "full",
        "--warm",
        "on",
        "--spill-dir",
        spill.to_str().unwrap(),
    ]))
    .unwrap();
    assert_eq!(report["prefill_ssd_mb"].as_f64(), Some(0.0));
    assert_eq!(report["ssd_mb_per_token"].as_f64(), Some(0.0));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn bad_options_give_clear_errors() {
    let root = temp_dir("cli-errors");
    let pack = packed(&root, "bf16");
    let p = pack.to_str().unwrap();
    let out = root.join("x.json");
    let o = out.to_str().unwrap();
    fails(&["info"], "missing --pack");
    fails(
        &["bench", "--pack", p, "--ctx", "64", "--tokens", "64"],
        "exceeding --ctx 64",
    );
    fails(
        &[
            "bench",
            "--pack",
            p,
            "--agents",
            "1",
            "--ctx",
            &usize::MAX.to_string(),
        ],
        "KV reservation exceeds the addressable byte range",
    );
    for (option, value) in [
        ("--mem-gb", "NaN"),
        ("--reserve-mb", "inf"),
        ("--cache-mb", "-1"),
    ] {
        fails(
            &["bench", "--pack", p, option, value],
            &format!("{option} must be a finite, nonnegative size"),
        );
    }
    fails(
        &[
            "logits", "--pack", p, "--ids", "1", "--out", o, "--mode", "fast",
        ],
        "--mode must be",
    );
    fails(
        &[
            "logits", "--pack", p, "--ids", "1", "--out", o, "--kv", "q8",
        ],
        "--kv must be",
    );
    fails(
        &[
            "logits",
            "--pack",
            p,
            "--ids",
            "1",
            "--out",
            o,
            "--readers",
            "x",
        ],
        "--readers: cannot parse",
    );
    fails(
        &["logits", "--pack", p, "--ids", "1,a", "--out", o],
        "invalid digit",
    );
    fails(
        &["pack", "--src", p, "--out", o, "--dense", "fp8"],
        "--dense fp8",
    );
    fails(
        &["pack", "--src", p, "--out", o, "--quant", "gptq"],
        "--quant gptq",
    );
    if !cfg!(feature = "pjrt") {
        fails(&["devices", "--pjrt", "x.so"], "no accelerator plugins");
        fails(
            &["run", "--pack", p, "--prompt", "w1", "--pjrt", "x.so"],
            "no accelerator plugins",
        );
    }
    std::fs::remove_dir_all(&root).ok();
}
