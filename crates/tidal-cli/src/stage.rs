// SPDX-License-Identifier: AGPL-3.0-only
//! `tidal stage-serve` and `tidal stage-run`: one model split across processes or machines by
//! layer range (see tidal_core::stage).

use super::{encode, kv_mode, run_opts, tokenizer, Args};
use anyhow::{bail, ensure, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tidal_core::model::Model;
use tidal_core::stage::{
    self, ActionRun, Journal, Pipeline, Remote, Replay, ServeOpts, Want, Wire,
};

/// `A:B` -> A..B, checked against the model's layer count.
fn parse_layers(s: &str, layers: usize) -> Result<std::ops::Range<usize>> {
    let (a, b) = s
        .split_once(':')
        .context("--layers takes FIRST:END, e.g. 0:8")?;
    let (a, b): (usize, usize) = (a.parse()?, b.parse()?);
    ensure!(
        a < b && b <= layers,
        "--layers {s}: must satisfy FIRST < END <= {layers}"
    );
    Ok(a..b)
}

fn load_stage(a: &Args, pack: &Path) -> Result<Model> {
    let meta = tidal_core::pack::PackMeta::load(pack)?;
    let layers = match a.get("layers") {
        Some(s) => parse_layers(s, meta.config.layers)?,
        None => 0..meta.config.layers,
    };
    let cache_mb: f64 = a.n("cache-mb", 1024.0)?;
    let m = Model::load_layers(
        pack,
        Some(layers.clone()),
        (cache_mb * 1e6) as usize,
        a.n("readers", 4usize)?,
        a.on("direct", true),
    )?;
    match a.s("cache-policy", "lru").as_str() {
        "mass" => m.store.track_mass(a.n("half-life", 1024.0f64)?),
        "lru" => {}
        o => bail!("--cache-policy {o}: use mass or lru"),
    }
    eprintln!(
        "stage: layers {}..{} of {}: dense {:.3} GB, base planes {:.3} GB in RAM",
        layers.start,
        layers.end,
        m.cfg.layers,
        m.dense_bytes() as f64 / 1e9,
        m.store.base_bytes_total() as f64 / 1e9
    );
    Ok(m)
}

fn key(a: &Args) -> Result<Option<Vec<u8>>> {
    a.get("key-file")
        .map(|p| stage::read_key(Path::new(p)))
        .transpose()
}

pub(crate) fn cmd_serve(a: &Args) -> Result<()> {
    let pack = PathBuf::from(a.req("pack")?);
    ensure!(
        a.get("layers").is_some(),
        "stage-serve needs --layers FIRST:END"
    );
    let m = Arc::new(load_stage(a, &pack)?);
    let listen = a.s("listen", "127.0.0.1:7070");
    let so = ServeOpts {
        listen: listen
            .parse()
            .with_context(|| format!("--listen {listen}: use IP:PORT"))?,
        key: key(a)?,
        ckpt_dir: a.get("ckpt-dir").map(PathBuf::from),
        opts: run_opts(a)?,
        fingerprint: stage::pack_fingerprint(&pack)?,
        fail_after: a.get("fail-after").map(|v| v.parse()).transpose()?,
    };
    let s = stage::Stage::bind(m, so)?;
    eprintln!(
        "stage: listening on {} (peak RSS {:.2} GB)",
        s.addr,
        stage::peak_rss() as f64 / 1e9
    );
    s.serve()
}

/// `--stages A|A2,B` -> one remote per comma, replacements after `|`.
fn parse_remotes(s: &str, key: Option<Vec<u8>>) -> Vec<Remote> {
    s.split(',')
        .filter(|x| !x.trim().is_empty())
        .map(|g| Remote {
            addrs: g.split('|').map(|x| x.trim().to_string()).collect(),
            key: key.clone(),
        })
        .collect()
}

fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[((s.len() - 1) as f64 * p).round() as usize]
}

pub(crate) fn cmd_run(a: &Args) -> Result<()> {
    let pack = PathBuf::from(a.req("pack")?);
    let m = Arc::new(load_stage(a, &pack)?);
    let opts = run_opts(a)?;
    let kv = kv_mode(a)?;
    let wire = Wire::parse(&a.s("wire", "f32")).context("--wire must be f32 or f16")?;
    let remotes = parse_remotes(&a.s("stages", ""), key(a)?);
    let fp = stage::pack_fingerprint(&pack)?;
    let prompt: Vec<u32> = match a.get("ids") {
        Some(s) => s
            .split(',')
            .map(|x| x.trim().parse())
            .collect::<Result<_, _>>()?,
        None => encode(&tokenizer(&pack)?, &a.req("prompt")?)?,
    };
    ensure!(!prompt.is_empty(), "empty prompt");
    let n: usize = a.n("n", 64)?;
    let want = if a.on("logits", false) {
        Want::Logits
    } else {
        Want::Top1
    };
    let tool_every: usize = a.n("tool-every", 0)?;
    let tool_log = a.get("tool-log").map(PathBuf::from);
    ensure!(
        tool_every == 0 || (tool_log.is_some() && a.get("journal").is_some()),
        "--tool-every needs --tool-log FILE and --journal FILE"
    );
    let mut journal = a
        .get("journal")
        .map(|p| Journal::open(Path::new(p), stage::new_sid()))
        .transpose()?;
    let (sid, epoch) = journal
        .as_ref()
        .map_or((stage::new_sid(), 1), |j| (j.sid, j.epoch));

    let replay = match a.s("replay", "steps").as_str() {
        "steps" => Replay::Steps,
        "batch" => Replay::Batch,
        o => bail!("--replay {o}: use steps or batch"),
    };
    let recover_for = Duration::from_secs_f64(a.n("recover-secs", 30.0)?);
    let t0 = Instant::now();
    let resumed = journal.as_ref().is_some_and(|j| !j.tokens.is_empty());
    let (mut p, mut next) = if resumed {
        let hist = journal.as_ref().unwrap().tokens.clone();
        ensure!(
            hist.starts_with(&prompt),
            "the journal holds another conversation (its tokens do not start with this prompt)"
        );
        eprintln!(
            "driver: resuming session {sid:016x} at epoch {epoch} from {} journaled tokens",
            hist.len()
        );
        let (p, out) = Pipeline::resume(
            m.clone(),
            fp,
            remotes,
            sid,
            epoch,
            kv,
            opts,
            wire,
            &hist,
            want,
        )?;
        (p, out.context("no result for the journaled history")?)
    } else {
        let mut p = Pipeline::connect(m.clone(), fp, remotes, sid, epoch, kv, opts, wire)?;
        p.replay = replay;
        p.recover_for = recover_for;
        let out = p.step(&prompt, want)?;
        if let Some(j) = &mut journal {
            j.commit(&prompt)?;
        }
        (p, out)
    };
    p.replay = replay;
    p.recover_for = recover_for;
    p.ckpt_every = a.n("ckpt-every", 0)?;
    let ttft = t0.elapsed().as_secs_f64();
    let mut out: Vec<u32> = p.history()[prompt.len()..].to_vec();
    let mut gaps = Vec::new();
    let mut actions = Vec::new();
    while out.len() < n {
        let t = next.token();
        if m.cfg.eos.contains(&t) {
            break;
        }
        let ts = Instant::now();
        next = p.step(&[t], want)?;
        gaps.push(ts.elapsed().as_secs_f64() * 1e3);
        if let Some(j) = &mut journal {
            j.commit(&[t])?;
        }
        out.push(t);
        if tool_every > 0 && out.len().is_multiple_of(tool_every) {
            // a mock tool call: its side effect is a line in --tool-log, run at most once
            let pos = p.len();
            let id = format!("s{sid:016x}-p{pos}");
            let log = tool_log.clone().unwrap();
            let j = journal.as_mut().unwrap();
            let r = j.action(&id, || {
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&log)?;
                writeln!(f, "action {id} token {t}")?;
                Ok(f.sync_data()?)
            })?;
            if r == ActionRun::Unknown {
                eprintln!(
                    "driver: action {id} started before a crash and may have run; not repeated"
                );
            }
            actions.push(serde_json::json!({"id": id, "run": format!("{r:?}")}));
        }
    }
    let total = t0.elapsed().as_secs_f64();
    let text = tokenizer(&pack)
        .ok()
        .and_then(|tk| tk.decode(&out, true).ok())
        .unwrap_or_default();
    println!("{text}");
    let st = p.stats.clone();
    let decode_n = gaps.len().max(1) as f64;
    let (p50, p95, gmax) = (pct(&gaps, 0.5), pct(&gaps, 0.95), pct(&gaps, 1.0));
    let report = serde_json::json!({
        "session": format!("{sid:016x}"),
        "epoch": epoch,
        "resumed": resumed,
        "layers_local": [m.layers.start, m.layers.end],
        "wire": format!("{wire:?}"),
        "prompt_tokens": prompt.len(),
        "tokens": out,
        "ttft_s": ttft,
        "gap_ms_p50": p50,
        "gap_ms_p95": p95,
        "gap_ms_max": gmax,
        "gaps_ms": gaps,
        "decode_tok_s": decode_n / (total - ttft).max(1e-9),
        "wire_bytes": st.wire_bytes,
        "remote_compute_s": st.remote_compute_secs,
        "driver_peak_rss_bytes": stage::peak_rss(),
        "remote_peak_rss_bytes": st.remote_peak_rss,
        "reconnects": st.reconnects,
        "replayed_positions": st.replayed_positions,
        "recovery_s": st.recovery_secs,
        "checkpoints": st.checkpoints,
        "actions": actions,
    });
    eprintln!(
        "driver: TTFT {:.2}s, gap p50 {:.1} ms p95 {:.1} ms, {:.0} wire bytes/token, driver RSS {:.2} GB, stages RSS {:?} GB, reconnects {}, replayed {}",
        ttft,
        p50,
        p95,
        st.wire_bytes as f64 / p.len().max(1) as f64,
        stage::peak_rss() as f64 / 1e9,
        st.remote_peak_rss.iter().map(|b| (*b as f64 / 1e7).round() / 100.0).collect::<Vec<_>>(),
        st.reconnects,
        st.replayed_positions
    );
    if let Some(f) = a.get("out") {
        std::fs::write(f, serde_json::to_string_pretty(&report)?)?;
    }
    if a.on("close", false) {
        p.close()?;
    }
    Ok(())
}
