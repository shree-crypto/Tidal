// SPDX-License-Identifier: AGPL-3.0-only
//! Pipeline stages over loopback TCP on tiny random models: a model split into stages gives the
//! same tokens as one process, a lost stage is replaced or restarted and replayed, a stale
//! driver is fenced off, and the handshake checks the key.

mod common;

use common::{temp_dir, write_checkpoint, Family, Tiny};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tidal_core::kv::KvMode;
use tidal_core::model::{argmax, Model, Precision, RunOpts};
use tidal_core::pack::{pack, DType};
use tidal_core::stage::{
    pack_fingerprint, Pipeline, Remote, Replay, ServeOpts, Stage, StepOut, Want, Wire,
};

const LAYERS: usize = 4;

fn tiny() -> Tiny {
    Tiny {
        layers: LAYERS,
        ..Tiny::new(Family::Qwen3Moe)
    }
}

fn packed(name: &str) -> PathBuf {
    packed_tiny(name, &tiny())
}

fn packed_tiny(name: &str, t: &Tiny) -> PathBuf {
    let root = temp_dir(name);
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    write_checkpoint(&src, t, 7);
    pack(&src, &out, DType::Q8).unwrap();
    out
}

fn exact() -> RunOpts {
    RunOpts {
        decode: Precision::Full,
        prefill_full: true,
        ..Default::default()
    }
}

fn prompt() -> Vec<u32> {
    (0..9).map(|i| (i * 53 % 256) as u32).collect()
}

const GEN: usize = 16;

/// Greedy tokens and the last-step logits from the whole model in one process.
fn reference(pack: &Path) -> (Vec<u32>, Vec<f32>) {
    let m = Model::load(pack, 64 << 20, 2, false).unwrap();
    let mut s = m.new_session(KvMode::F32);
    let mut lg = m.forward(&mut s, &prompt(), &exact(), false);
    let mut out = Vec::new();
    for _ in 0..GEN {
        let t = argmax(&lg);
        out.push(t);
        lg = m.forward(&mut s, &[t], &exact(), false);
    }
    (out, lg)
}

struct Spawned {
    stage: Arc<Stage>,
    serve: std::thread::JoinHandle<()>,
}

fn spawn(
    pack: &Path,
    layers: std::ops::Range<usize>,
    listen: &str,
    ckpt: Option<PathBuf>,
    fail_after: Option<u64>,
    key: Option<&[u8]>,
) -> anyhow::Result<Spawned> {
    let m = Arc::new(Model::load_layers(pack, Some(layers), 64 << 20, 2, false)?);
    let so = ServeOpts {
        listen: listen.parse().unwrap(),
        key: key.map(|k| k.to_vec()),
        ckpt_dir: ckpt,
        opts: exact(),
        fingerprint: pack_fingerprint(pack)?,
        fail_after,
    };
    let stage = Stage::bind(m, so)?;
    let s2 = stage.clone();
    let serve = std::thread::spawn(move || s2.serve().unwrap());
    Ok(Spawned { stage, serve })
}

fn remote(a: SocketAddr) -> Remote {
    Remote {
        addrs: vec![a.to_string()],
        key: None,
    }
}

fn driver(pack: &Path, remotes: Vec<Remote>, wire: Wire, sid: u64) -> Pipeline {
    let m = Arc::new(Model::load_layers(pack, Some(0..1), 64 << 20, 2, false).unwrap());
    let p = Pipeline::connect(
        m,
        pack_fingerprint(pack).unwrap(),
        remotes,
        sid,
        1,
        KvMode::F32,
        exact(),
        wire,
    )
    .unwrap();
    p
}

/// Prompt, then GEN greedy steps; returns the tokens and the last step's output.
fn generate(p: &mut Pipeline, want: Want) -> (Vec<u32>, StepOut) {
    let mut o = p.step(&prompt(), want).unwrap();
    let mut out = Vec::new();
    for _ in 0..GEN {
        let t = o.token();
        out.push(t);
        o = p.step(&[t], want).unwrap();
    }
    (out, o)
}

#[test]
fn shard_holds_only_its_layers() {
    let pack = packed("stage-shard");
    let full = Model::load(&pack, 1 << 20, 1, false).unwrap();
    let mid = Model::load_layers(&pack, Some(1..3), 1 << 20, 1, false).unwrap();
    assert_eq!(
        mid.store.base_bytes_total() * LAYERS,
        full.store.base_bytes_total() * 2
    );
    assert!(mid.dense_bytes() < full.dense_bytes());
    assert_eq!(mid.new_session(KvMode::F32).kv.layers, 2);
    assert!(Model::load_layers(&pack, Some(2..9), 1 << 20, 1, false).is_err());
}

#[test]
fn three_stages_match_one_process() {
    let pack = packed("stage-parity");
    let (want_toks, want_logits) = reference(&pack);
    let a = spawn(&pack, 1..3, "127.0.0.1:0", None, None, None).unwrap();
    let b = spawn(&pack, 3..LAYERS, "127.0.0.1:0", None, None, None).unwrap();
    let rs = || vec![remote(a.stage.addr), remote(b.stage.addr)];

    // f32 on the wire: every stage sees exactly what one process computes
    let mut p = driver(&pack, rs(), Wire::F32, 1);
    let (toks, last) = generate(&mut p, Want::Logits);
    assert_eq!(toks, want_toks);
    assert_eq!(
        last,
        StepOut::Logits(want_logits.clone()),
        "f32 logits must be bit-identical"
    );

    // f16 on the wire: half the bytes, rounding at each boundary
    // (fed the reference's tokens: after one flipped near-tie, free-running text of a random
    // model has nothing left to compare)
    let mut p = driver(&pack, rs(), Wire::F16, 2);
    let mut o = p.step(&prompt(), Want::Logits).unwrap();
    let mut agree = 0;
    for &t in &want_toks {
        agree += usize::from(o.token() == t);
        o = p.step(&[t], Want::Logits).unwrap();
    }
    let StepOut::Logits(l) = o else { panic!() };
    let d = common::max_rel_diff(&l, &want_logits);
    eprintln!("f16 wire: {agree}/{GEN} tokens agree, logits max rel diff {d:.2e}");
    assert!(
        agree >= GEN - 2,
        "f16 wire agreed on {agree}/{GEN} greedy tokens"
    );
    assert!(d < 0.1, "f16 wire moved the logits by {d:.2e}");

    // top-1 only: a token and its log-probability come back instead of the logits
    let mut p = driver(&pack, rs(), Wire::F32, 3);
    let (toks, _) = generate(&mut p, Want::Top1);
    assert_eq!(toks, want_toks);
    for s in [a, b] {
        s.stage.stop();
        s.serve.join().unwrap();
    }
}

#[test]
fn tied_head_runs_on_the_last_stage() {
    // with lm_head tied to the embeddings, the last stage loads the embedding table too
    let pack = packed_tiny(
        "stage-tied",
        &Tiny {
            tie: true,
            ..tiny()
        },
    );
    let (want_toks, _) = reference(&pack);
    let s = spawn(&pack, 2..LAYERS, "127.0.0.1:0", None, None, None).unwrap();
    let m = Arc::new(Model::load_layers(&pack, Some(0..2), 64 << 20, 2, false).unwrap());
    let mut p = Pipeline::connect(
        m,
        pack_fingerprint(&pack).unwrap(),
        vec![remote(s.stage.addr)],
        5,
        1,
        KvMode::F32,
        exact(),
        Wire::F32,
    )
    .unwrap();
    let (toks, _) = generate(&mut p, Want::Top1);
    assert_eq!(toks, want_toks);
    s.stage.stop();
    s.serve.join().unwrap();
}

#[test]
fn lost_stage_is_replaced_and_replayed() {
    let pack = packed("stage-replace");
    let (want_toks, _) = reference(&pack);
    for replay in [Replay::Steps, Replay::Batch] {
        // the primary dies after 6 steps without answering the 6th; the spare starts empty
        let primary = spawn(&pack, 1..LAYERS, "127.0.0.1:0", None, Some(6), None).unwrap();
        let spare = spawn(&pack, 1..LAYERS, "127.0.0.1:0", None, None, None).unwrap();
        let r = Remote {
            addrs: vec![primary.stage.addr.to_string(), spare.stage.addr.to_string()],
            key: None,
        };
        let mut p = driver(&pack, vec![r], Wire::F32, 10);
        p.replay = replay;
        p.recover_for = Duration::from_secs(10);
        let (toks, _) = generate(&mut p, Want::Top1);
        assert_eq!(p.stats.reconnects, 1, "{replay:?}");
        assert!(p.stats.replayed_positions >= prompt().len() as u64);
        let agree = toks.iter().zip(&want_toks).filter(|(x, y)| x == y).count();
        match replay {
            // resending the same steps rebuilds the same KV: the same tokens
            Replay::Steps => assert_eq!(toks, want_toks),
            // one prefill rebuilds decode positions at prefill rounding
            Replay::Batch => assert!(agree >= GEN - 2, "batch replay agreed on {agree}/{GEN}"),
        }
        primary.serve.join().unwrap();
        spare.stage.stop();
        spare.serve.join().unwrap();
    }
}

#[test]
fn restarted_stage_restores_its_checkpoint() {
    let pack = packed("stage-ckpt");
    let (want_toks, _) = reference(&pack);
    let ckpt = temp_dir("stage-ckpt-dir");
    // reserve two ports: the restarted stage comes back at the first address, or at the
    // second if the OS still holds the first (Windows keeps it while connections linger)
    let port = || {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap()
    };
    let (addr, alt) = (port(), port());
    let first = spawn(
        &pack,
        1..LAYERS,
        &addr.to_string(),
        Some(ckpt.clone()),
        Some(12),
        None,
    )
    .unwrap();
    // supervisor: when the stage dies, start a new process image on the same port and dir
    let (pk, ck) = (pack.clone(), ckpt.clone());
    let sup = std::thread::spawn(move || {
        first.serve.join().unwrap();
        let s = first.stage;
        while Arc::strong_count(&s) > 1 {
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(s);
        let t0 = Instant::now();
        loop {
            let at = if t0.elapsed() < Duration::from_secs(2) {
                addr
            } else {
                alt
            };
            match spawn(
                &pk,
                1..LAYERS,
                &at.to_string(),
                Some(ck.clone()),
                None,
                None,
            ) {
                Ok(s) => return s,
                Err(_) if t0.elapsed() < Duration::from_secs(5) => {
                    std::thread::sleep(Duration::from_millis(20))
                }
                Err(e) => panic!("restart failed: {e:#}"),
            }
        }
    });
    let r = Remote {
        addrs: vec![addr.to_string(), alt.to_string()],
        key: None,
    };
    let mut p = driver(&pack, vec![r], Wire::F32, 20);
    p.ckpt_every = 4;
    p.recover_for = Duration::from_secs(10);
    let (toks, _) = generate(&mut p, Want::Top1);
    let second = sup.join().unwrap();
    assert_eq!(toks, want_toks);
    assert_eq!(p.stats.reconnects, 1);
    // the checkpoint covered most of the session: only the tail since it was resent
    let total = (prompt().len() + GEN) as u64;
    assert!(
        p.stats.replayed_positions <= 4,
        "replayed {} of {total} positions",
        p.stats.replayed_positions
    );
    assert!(p.stats.checkpoints >= 2);
    second.stage.stop();
    second.serve.join().unwrap();
}

#[test]
fn resumed_driver_continues_and_fences_the_old_one() {
    let pack = packed("stage-resume");
    let (want_toks, _) = reference(&pack);
    let s = spawn(&pack, 1..LAYERS, "127.0.0.1:0", None, None, None).unwrap();
    let mut old = driver(&pack, vec![remote(s.stage.addr)], Wire::F32, 30);
    let mut o = old.step(&prompt(), Want::Top1).unwrap();
    for _ in 0..5 {
        let t = o.token();
        o = old.step(&[t], Want::Top1).unwrap();
    }
    // a new driver (as after a crash) rebuilds from the journaled history with a newer epoch
    let hist = old.history().to_vec();
    let m = Arc::new(Model::load_layers(&pack, Some(0..1), 64 << 20, 2, false).unwrap());
    let (mut new, out) = Pipeline::resume(
        m,
        pack_fingerprint(&pack).unwrap(),
        vec![remote(s.stage.addr)],
        30,
        2,
        KvMode::F32,
        exact(),
        Wire::F32,
        &hist,
        Want::Top1,
    )
    .unwrap();
    // the remote held every position: only the last is resent, for its result
    assert_eq!(new.stats.replayed_positions, 1);
    let mut o = out.unwrap();
    let mut toks = hist[prompt().len()..].to_vec();
    while toks.len() < GEN {
        let t = o.token();
        toks.push(t);
        o = new.step(&[t], Want::Top1).unwrap();
    }
    assert_eq!(toks, want_toks);
    // the old driver may not write to the session any more
    let t = o.token();
    let e = old.step(&[t], Want::Top1).unwrap_err();
    assert!(format!("{e:#}").contains("newer driver"), "{e:#}");
    s.stage.stop();
    s.serve.join().unwrap();
}

#[test]
fn handshake_checks_the_key_and_loopback_rule() {
    let pack = packed("stage-key");
    let key = b"a shared secret of enough length";
    // no key: only loopback addresses
    assert!(spawn(&pack, 1..LAYERS, "0.0.0.0:0", None, None, None).is_err());
    let s = spawn(&pack, 1..LAYERS, "127.0.0.1:0", None, None, Some(key)).unwrap();
    let m = Arc::new(Model::load_layers(&pack, Some(0..1), 1 << 20, 1, false).unwrap());
    let fp = pack_fingerprint(&pack).unwrap();
    let try_key = |k: Option<&[u8]>| {
        Pipeline::connect(
            m.clone(),
            fp,
            vec![Remote {
                addrs: vec![s.stage.addr.to_string()],
                key: k.map(|k| k.to_vec()),
            }],
            40,
            1,
            KvMode::F32,
            exact(),
            Wire::F32,
        )
    };
    assert!(try_key(None).is_err());
    assert!(try_key(Some(b"the wrong secret of enough length")).is_err());
    assert!(try_key(Some(key)).is_ok());
    // a different pack is refused
    let e = Pipeline::connect(
        m.clone(),
        fp ^ 1,
        vec![Remote {
            addrs: vec![s.stage.addr.to_string()],
            key: Some(key.to_vec()),
        }],
        41,
        1,
        KvMode::F32,
        exact(),
        Wire::F32,
    );
    assert!(format!("{:#}", e.err().unwrap()).contains("different pack"));
    s.stage.stop();
    s.serve.join().unwrap();
}
