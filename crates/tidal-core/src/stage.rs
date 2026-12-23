// SPDX-License-Identifier: AGPL-3.0-only
//! Pipeline stages: one model split into contiguous layer ranges, each in its own process (on
//! one machine or several wired ones), with each stage's KV cache kept where its layers run.
//!
//! The design follows Petals (Borzunov et al., "Petals: Collaborative Inference and Fine-tuning
//! of Large Models", ACL 2023 demo; "Distributed Inference and Fine-tuning of Large Language
//! Models Over The Internet", NeurIPS 2023): servers hold contiguous blocks and their attention
//! caches, only the hidden state crosses a boundary, and the client keeps the activations it
//! sent to each server so a failed server can be replaced by replaying them. What is added here,
//! for Tidal: each stage loads only its shard (dense tensors and base planes of its layers) and
//! keeps its own SSD refinement budget; steps are addressed by session position, so a retried or
//! replayed step is applied once; a stage can checkpoint its KV so a restarted stage needs only
//! the tail replayed; an epoch fences off a stale driver; and an at-most-once action journal
//! keeps tool calls from repeating after a crash.
//!
//! Topology: the driver runs the first stage (embeddings + the first layers) and calls every
//! remote stage in order; the last stage returns logits or its top token.
//!
//! Wire format: frames of `u32 length | u8 kind | body`, little-endian. On connect the stage
//! sends a hello (magic, a nonce, its layer range and a pack fingerprint), the driver answers
//! with HMAC-SHA256(key, stage nonce) and its own nonce, and the stage proves the key back.
//! Without a key the MACs are zero and the stage only accepts loopback connections. Traffic is
//! not encrypted: use a trusted wired link or an SSH tunnel.

use crate::kv::KvMode;
use crate::model::{argmax, logprob, Model, RunOpts, Session, StageOut};
use anyhow::{bail, ensure, Context, Result};
use hmac::{Hmac, Mac};
use sha2::Sha256;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MAGIC: &[u8; 8] = b"TIDALST1";
/// Largest frame either side accepts (a 4096-token f32 prefill of a 7168-wide model is 117 MB).
const MAX_FRAME: usize = 256 << 20;

const K_OPEN: u8 = 1;
const K_STEP: u8 = 2;
const K_CKPT: u8 = 3;
const K_CLOSE: u8 = 4;
const K_OK: u8 = 0x80;
const K_ERR: u8 = 0xff;

/// How hidden states travel between stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wire {
    /// 4 bytes per value: stage outputs are bit-identical to one process.
    F32,
    /// 2 bytes per value (IEEE half): half the traffic, rounding at each boundary.
    F16,
}

impl Wire {
    /// Parse `f32` or `f16`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "f32" => Some(Self::F32),
            "f16" => Some(Self::F16),
            _ => None,
        }
    }
    fn code(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
        }
    }
    fn from_code(c: u8) -> Result<Self> {
        match c {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            _ => bail!("unknown wire width {c}"),
        }
    }
    /// Bytes per value.
    pub fn width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
    /// Encode `x` for the wire.
    pub fn encode(self, x: &[f32]) -> Vec<u8> {
        match self {
            Self::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Self::F16 => x
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect(),
        }
    }
    /// Decode `b` (a multiple of [`Wire::width`] bytes).
    pub fn decode(self, b: &[u8]) -> Vec<f32> {
        match self {
            Self::F32 => b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            Self::F16 => b
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
        }
    }
}

/// What the last stage returns for a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// The full logits of the step's last token.
    Logits,
    /// Only the top token of the step's last token and its log-probability.
    Top1,
}

/// A step's result at the last stage.
#[derive(Clone, Debug, PartialEq)]
pub enum StepOut {
    /// Logits of the step's last token.
    Logits(Vec<f32>),
    /// (top token, its log-probability).
    Top1(u32, f64),
}

impl StepOut {
    /// The greedy token.
    pub fn token(&self) -> u32 {
        match self {
            Self::Logits(l) => argmax(l),
            Self::Top1(t, _) => *t,
        }
    }
}

// ---------------------------------------------------------------- framing

fn write_frame(w: &mut impl Write, kind: u8, body: &[u8]) -> std::io::Result<()> {
    let len = (body.len() + 1) as u32;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(&[kind])?;
    w.write_all(body)?;
    w.flush()
}

fn read_frame(r: &mut impl Read) -> Result<(u8, Vec<u8>)> {
    let mut b4 = [0u8; 4];
    r.read_exact(&mut b4)?;
    let len = u32::from_le_bytes(b4) as usize;
    ensure!((1..=MAX_FRAME).contains(&len), "bad frame length {len}");
    let mut kind = [0u8; 1];
    r.read_exact(&mut kind)?;
    let mut body = vec![0u8; len - 1];
    r.read_exact(&mut body)?;
    Ok((kind[0], body))
}

/// A little-endian reader over a frame body that fails instead of panicking on short input.
struct Rd<'a>(&'a [u8]);

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.0.len() >= n, "truncated message");
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn tokens(&mut self, n: usize) -> Result<Vec<u32>> {
        ensure!(n <= MAX_FRAME / 4, "too many tokens");
        Ok(self
            .take(n * 4)?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

fn put_tokens(b: &mut Vec<u8>, t: &[u32]) {
    b.extend_from_slice(&(t.len() as u32).to_le_bytes());
    for x in t {
        b.extend_from_slice(&x.to_le_bytes());
    }
}

// ---------------------------------------------------------------- authentication

type HmacSha256 = Hmac<Sha256>;

fn mac(key: Option<&[u8]>, nonce: &[u8], role: &[u8]) -> [u8; 32] {
    let Some(k) = key else { return [0; 32] };
    let mut m = HmacSha256::new_from_slice(k).expect("HMAC takes any key length");
    m.update(role);
    m.update(nonce);
    m.finalize().into_bytes().into()
}

fn mac_ok(key: Option<&[u8]>, nonce: &[u8], role: &[u8], got: &[u8]) -> bool {
    match key {
        None => true,
        Some(k) => {
            let mut m = HmacSha256::new_from_slice(k).expect("HMAC takes any key length");
            m.update(role);
            m.update(nonce);
            m.verify_slice(got).is_ok()
        }
    }
}

fn nonce() -> Result<[u8; 32]> {
    let mut n = [0u8; 32];
    getrandom::fill(&mut n).map_err(|e| anyhow::anyhow!("no OS randomness: {e}"))?;
    Ok(n)
}

/// Read a shared key from a file (whitespace around it is ignored). At least 16 bytes.
pub fn read_key(path: &Path) -> Result<Vec<u8>> {
    let k = std::fs::read(path).with_context(|| format!("read key file {}", path.display()))?;
    let k = k.trim_ascii().to_vec();
    ensure!(
        k.len() >= 16,
        "key file {} holds fewer than 16 bytes",
        path.display()
    );
    Ok(k)
}

/// A fingerprint of the pack (its `tidal.json`), so the driver refuses a stage that serves a
/// different model or quantisation. FNV-1a 64.
pub fn pack_fingerprint(pack: &Path) -> Result<u64> {
    let b = std::fs::read(pack.join("tidal.json")).context("read tidal.json")?;
    Ok(b.iter().fold(0xcbf29ce484222325u64, |h, &x| {
        (h ^ x as u64).wrapping_mul(0x100000001b3)
    }))
}

/// Peak resident memory of this process in bytes (Linux; 0 elsewhere).
pub fn peak_rss() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map_or(0, |kb| kb * 1024)
}

// ---------------------------------------------------------------- the stage server

/// Settings of a stage process.
pub struct ServeOpts {
    /// Address to listen on. Non-loopback addresses need `key`.
    pub listen: SocketAddr,
    /// Shared key for the HMAC handshake.
    pub key: Option<Vec<u8>>,
    /// Where session checkpoints are kept (none: checkpoint requests fail).
    pub ckpt_dir: Option<PathBuf>,
    /// Forward-pass options for this stage (its own SSD budget, precision, ...).
    pub opts: RunOpts,
    /// Pack fingerprint announced in the hello.
    pub fingerprint: u64,
    /// Fault injection for tests and demos: drop every connection and stop serving after this
    /// many applied steps (as if the process died).
    pub fail_after: Option<u64>,
}

struct StageSess {
    sess: Session,
    epoch: u64,
    /// the last applied step: (position, tokens, encoded reply), to answer a retry without
    /// applying it twice
    last: Option<(u64, Vec<u32>, Vec<u8>)>,
}

struct State {
    sessions: HashMap<u64, StageSess>,
    steps: u64,
}

/// A running stage. [`Stage::serve`] blocks; [`Stage::stop`] ends it from another thread.
pub struct Stage {
    model: Arc<Model>,
    so: ServeOpts,
    state: parking_lot::Mutex<State>,
    stopped: AtomicBool,
    /// Address actually bound (useful with port 0).
    pub addr: SocketAddr,
    listener: TcpListener,
}

impl Stage {
    /// Bind the listener. Refuses a non-loopback address without a key.
    pub fn bind(model: Arc<Model>, so: ServeOpts) -> Result<Arc<Self>> {
        ensure!(
            so.listen.ip().is_loopback() || so.key.is_some(),
            "refusing to listen on {} without --key-file: anyone on that network could drive \
             this stage. Use a shared key, or keep 127.0.0.1 and an SSH tunnel",
            so.listen
        );
        ensure!(
            model.layers.start > 0,
            "a remote stage cannot hold layer 0: the driver embeds the tokens"
        );
        if let Some(d) = &so.ckpt_dir {
            std::fs::create_dir_all(d)
                .with_context(|| format!("create checkpoint dir {}", d.display()))?;
        }
        let listener =
            TcpListener::bind(so.listen).with_context(|| format!("listen on {}", so.listen))?;
        let addr = listener.local_addr()?;
        Ok(Arc::new(Self {
            model,
            so,
            state: parking_lot::Mutex::new(State {
                sessions: HashMap::new(),
                steps: 0,
            }),
            stopped: AtomicBool::new(false),
            addr,
            listener,
        }))
    }

    /// Stop serving: the accept loop returns and open connections are dropped at their next
    /// message.
    pub fn stop(&self) {
        self.stopped.store(true, Relaxed);
        // wake the accept loop
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
    }

    /// Accept connections until stopped, one thread per connection.
    pub fn serve(self: &Arc<Self>) -> Result<()> {
        for conn in self.listener.incoming() {
            if self.stopped.load(Relaxed) {
                break;
            }
            let Ok(c) = conn else { continue };
            let me = self.clone();
            std::thread::spawn(move || {
                let peer = c.peer_addr().ok();
                if let Err(e) = me.handle(c) {
                    if !me.stopped.load(Relaxed) {
                        eprintln!("stage: connection {peer:?} ended: {e:#}");
                    }
                }
            });
        }
        Ok(())
    }

    fn handle(&self, c: TcpStream) -> Result<()> {
        c.set_nodelay(true)?;
        let peer = c.peer_addr()?;
        if self.so.key.is_none() && !peer.ip().is_loopback() {
            bail!("refused {peer}: no key, loopback only");
        }
        let mut r = BufReader::new(c.try_clone()?);
        let mut w = BufWriter::new(c.try_clone()?);
        // hello: magic, nonce, auth required, layer range, model shape, fingerprint
        let sn = nonce()?;
        let cfg = &self.model.cfg;
        let mut h = Vec::new();
        h.extend_from_slice(MAGIC);
        h.extend_from_slice(&sn);
        h.push(self.so.key.is_some() as u8);
        for v in [
            self.model.layers.start,
            self.model.layers.end,
            cfg.layers,
            cfg.hidden,
            cfg.vocab,
        ] {
            h.extend_from_slice(&(v as u32).to_le_bytes());
        }
        h.extend_from_slice(&self.so.fingerprint.to_le_bytes());
        w.write_all(&h)?;
        w.flush()?;
        // the driver's answer has a fixed size, so nothing is allocated before it is checked
        c.set_read_timeout(Some(Duration::from_secs(10)))?;
        let mut ans = [0u8; 8 + 32 + 32];
        r.read_exact(&mut ans)?;
        ensure!(&ans[..8] == MAGIC, "not a Tidal driver");
        let key = self.so.key.as_deref();
        if !mac_ok(key, &sn, b"driver", &ans[8..40]) {
            bail!("refused {peer}: wrong key");
        }
        w.write_all(&mac(key, &ans[40..72], b"stage"))?;
        w.flush()?;
        c.set_read_timeout(None)?;
        loop {
            let (kind, body) = match read_frame(&mut r) {
                Ok(f) => f,
                Err(_) => return Ok(()), // driver hung up
            };
            if self.stopped.load(Relaxed) {
                return Ok(());
            }
            let reply = match kind {
                K_OPEN => self.on_open(&body),
                K_STEP => self.on_step(&body),
                K_CKPT => self.on_checkpoint(&body),
                K_CLOSE => self.on_close(&body),
                k => Err(anyhow::anyhow!("unknown message kind {k}")),
            };
            if self.stopped.load(Relaxed) {
                // stopped (or a simulated crash) while working: the reply is never sent
                return Ok(());
            }
            match reply {
                Ok(b) => write_frame(&mut w, K_OK, &b)?,
                Err(e) => write_frame(&mut w, K_ERR, format!("{e:#}").as_bytes())?,
            }
        }
    }

    fn ckpt_paths(&self, sid: u64) -> Option<(PathBuf, PathBuf)> {
        self.so.ckpt_dir.as_ref().map(|d| {
            (
                d.join(format!("s{sid:016x}.kv")),
                d.join(format!("s{sid:016x}.tok")),
            )
        })
    }

    /// OPEN sid epoch kv history: take ownership of a session (restoring its checkpoint if
    /// this process does not hold it) and answer how many positions agree with the driver.
    fn on_open(&self, body: &[u8]) -> Result<Vec<u8>> {
        let mut rd = Rd(body);
        let (sid, epoch) = (rd.u64()?, rd.u64()?);
        let kv = match rd.u8()? {
            0 => KvMode::F32,
            1 => KvMode::Q4,
            2 => KvMode::K8V4,
            k => bail!("unknown KV mode {k}"),
        };
        let n = rd.u32()? as usize;
        let hist = rd.tokens(n)?;
        let mut st = self.state.lock();
        let mut restored = 0u8;
        if let std::collections::hash_map::Entry::Vacant(slot) = st.sessions.entry(sid) {
            let mut sess = self.model.new_session(kv);
            let mut ck_epoch = 0;
            if let Some((kvp, tokp)) = self.ckpt_paths(sid) {
                if kvp.exists() && tokp.exists() {
                    match load_tokens(&tokp).and_then(|(e, t)| {
                        sess.kv.restore(&kvp)?;
                        ensure!(sess.kv.len == t.len(), "checkpoint token count mismatch");
                        Ok((e, t))
                    }) {
                        Ok((e, t)) => {
                            sess.tokens = t;
                            ck_epoch = e;
                            restored = 1;
                        }
                        Err(e) => {
                            eprintln!("stage: ignoring checkpoint of session {sid:x}: {e:#}");
                            sess = self.model.new_session(kv);
                        }
                    }
                }
            }
            slot.insert(StageSess {
                sess,
                epoch: ck_epoch,
                last: None,
            });
        }
        let s = st.sessions.get_mut(&sid).unwrap();
        ensure!(
            epoch >= s.epoch,
            "session {sid:x} is owned by a newer driver (epoch {} > {epoch})",
            s.epoch
        );
        ensure!(
            s.sess.kv.mode == kv,
            "session {sid:x} was opened with another KV format"
        );
        s.epoch = epoch;
        let have = s
            .sess
            .tokens
            .iter()
            .zip(&hist)
            .take_while(|(a, b)| a == b)
            .count();
        let mut b = Vec::new();
        b.extend_from_slice(&(have as u64).to_le_bytes());
        b.push(restored);
        Ok(b)
    }

    /// STEP sid epoch pos flags wire tokens hidden: run this stage's layers on positions
    /// pos..pos+n. A repeat of the last step is answered from memory; a step behind the cache
    /// end truncates the cache first; one beyond it is refused (the driver must replay).
    fn on_step(&self, body: &[u8]) -> Result<Vec<u8>> {
        let mut rd = Rd(body);
        let (sid, epoch, pos) = (rd.u64()?, rd.u64()?, rd.u64()? as usize);
        let flags = rd.u8()?;
        let wire = Wire::from_code(rd.u8()?)?;
        let n = rd.u32()? as usize;
        let toks = rd.tokens(n)?;
        ensure!(n > 0, "empty step");
        let h = self.model.cfg.hidden;
        let x = rd.take(n * h * wire.width())?;
        ensure!(rd.0.is_empty(), "step carries {} extra bytes", rd.0.len());
        let x = wire.decode(x);
        let all_logits = flags & 1 != 0;
        let prefill = flags & 4 != 0;
        let want = if flags & 2 != 0 {
            Want::Logits
        } else {
            Want::Top1
        };
        let mut st = self.state.lock();
        let Some(s) = st.sessions.get_mut(&sid) else {
            bail!("unknown session {sid:x}: open it first")
        };
        ensure!(
            epoch >= s.epoch,
            "session {sid:x} is owned by a newer driver (epoch {} > {epoch})",
            s.epoch
        );
        let len = s.sess.kv.len;
        if let Some((lp, lt, rep)) = &s.last {
            if *lp as usize == pos && *lt == toks && pos + n == len {
                return Ok(rep.clone());
            }
        }
        ensure!(
            pos <= len,
            "gap: step starts at {pos} but session {sid:x} holds {len} positions"
        );
        if pos < len {
            s.sess.kv.truncate(pos);
            s.sess.tokens.truncate(pos);
        }
        let t0 = Instant::now();
        let tk: Vec<(usize, u32)> = toks.iter().map(|&t| (0, t)).collect();
        let out = self.model.forward_stage(
            &mut [&mut s.sess],
            &tk,
            Some(&x),
            &self.so.opts,
            all_logits,
            prefill.then_some(false),
        );
        let us = t0.elapsed().as_micros() as u64;
        let mut b = Vec::new();
        b.extend_from_slice(&(pos as u64).to_le_bytes());
        b.extend_from_slice(&us.to_le_bytes());
        b.extend_from_slice(&peak_rss().to_le_bytes());
        match out {
            StageOut::Hidden(hs) => {
                b.push(0);
                b.push(wire.code());
                b.extend_from_slice(&(n as u32).to_le_bytes());
                b.extend_from_slice(&wire.encode(&hs));
            }
            StageOut::Logits(mut lg) => {
                let lg = lg.pop().unwrap_or_default();
                let v = self.model.cfg.vocab;
                match want {
                    Want::Logits => {
                        b.push(1);
                        b.extend_from_slice(&((lg.len() / v) as u32).to_le_bytes());
                        for f in &lg {
                            b.extend_from_slice(&f.to_le_bytes());
                        }
                    }
                    Want::Top1 => {
                        b.push(2);
                        let rows: Vec<&[f32]> = lg.chunks_exact(v).collect();
                        b.extend_from_slice(&(rows.len() as u32).to_le_bytes());
                        for r in rows {
                            let t = argmax(r);
                            b.extend_from_slice(&t.to_le_bytes());
                            b.extend_from_slice(&(logprob(r, t) as f32).to_le_bytes());
                        }
                    }
                }
            }
        }
        s.last = Some((pos as u64, toks, b.clone()));
        st.steps += 1;
        if self.so.fail_after.is_some_and(|f| st.steps >= f) {
            // simulated crash: the reply to this step is lost and the process is gone
            drop(st);
            eprintln!(
                "stage: simulated failure after {} steps",
                self.so.fail_after.unwrap_or(0)
            );
            self.stop();
        }
        Ok(b)
    }

    /// CHECKPOINT sid epoch: write the session's KV and tokens durably; answer the length.
    fn on_checkpoint(&self, body: &[u8]) -> Result<Vec<u8>> {
        let mut rd = Rd(body);
        let (sid, epoch) = (rd.u64()?, rd.u64()?);
        let (kvp, tokp) = self
            .ckpt_paths(sid)
            .context("this stage has no --ckpt-dir")?;
        let st = self.state.lock();
        let s = st.sessions.get(&sid).context("unknown session")?;
        ensure!(epoch >= s.epoch, "stale driver");
        // write both files under temporary names, then rename: a crash leaves the old pair
        let (kt, tt) = (kvp.with_extension("kv.tmp"), tokp.with_extension("tok.tmp"));
        let _ = std::fs::remove_file(&kt);
        s.sess.kv.snapshot(&kt)?;
        save_tokens(&tt, s.epoch, &s.sess.tokens)?;
        std::fs::rename(&kt, &kvp)?;
        std::fs::rename(&tt, &tokp)?;
        Ok((s.sess.kv.len as u64).to_le_bytes().to_vec())
    }

    /// CLOSE sid epoch: forget the session and its checkpoint.
    fn on_close(&self, body: &[u8]) -> Result<Vec<u8>> {
        let mut rd = Rd(body);
        let (sid, epoch) = (rd.u64()?, rd.u64()?);
        let mut st = self.state.lock();
        if let Some(s) = st.sessions.get(&sid) {
            ensure!(epoch >= s.epoch, "stale driver");
            st.sessions.remove(&sid);
        }
        if let Some((a, b)) = self.ckpt_paths(sid) {
            let _ = std::fs::remove_file(a);
            let _ = std::fs::remove_file(b);
        }
        Ok(Vec::new())
    }
}

fn save_tokens(path: &Path, epoch: u64, t: &[u32]) -> Result<()> {
    let mut b = epoch.to_le_bytes().to_vec();
    put_tokens(&mut b, t);
    let mut f = std::fs::File::create(path)?;
    f.write_all(&b)?;
    f.sync_all()?;
    Ok(())
}

fn load_tokens(path: &Path) -> Result<(u64, Vec<u32>)> {
    let b = std::fs::read(path)?;
    let mut rd = Rd(&b);
    let e = rd.u64()?;
    let n = rd.u32()? as usize;
    let t = rd.tokens(n)?;
    ensure!(rd.0.is_empty(), "trailing bytes in {}", path.display());
    Ok((e, t))
}

// ---------------------------------------------------------------- the driver side

/// One chunk of hidden state sent to a remote stage, kept for replay.
struct Sent {
    pos: usize,
    tokens: Vec<u32>,
    payload: Vec<u8>,
}

/// How a remote stage's lost state is rebuilt on a new or restarted process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replay {
    /// Resend every logged step as it was first sent: in `base` or `full` precision the rebuilt
    /// KV is bit-identical; slower for long decodes.
    Steps,
    /// Resend the missing positions as one prefill: one pass, but decode tokens' KV is rebuilt
    /// at prefill precision.
    Batch,
}

/// Connection settings for one remote stage.
#[derive(Clone)]
pub struct Remote {
    /// The stage's address, then replacement addresses tried in order when it is lost.
    pub addrs: Vec<String>,
    /// Shared key, if the stage was started with one.
    pub key: Option<Vec<u8>>,
}

/// Counters of a pipeline, for reports.
#[derive(Default, Debug, Clone)]
pub struct PipeStats {
    /// Bytes sent to and received from remote stages.
    pub wire_bytes: u64,
    /// Connections re-established after a failure.
    pub reconnects: u64,
    /// Positions resent to rebuild lost stage state.
    pub replayed_positions: u64,
    /// Time spent reconnecting and replaying.
    pub recovery_secs: f64,
    /// Checkpoints written by remote stages.
    pub checkpoints: u64,
    /// Seconds of compute reported by remote stages.
    pub remote_compute_secs: f64,
    /// Highest peak RSS reported by each remote stage, bytes.
    pub remote_peak_rss: Vec<u64>,
    /// Steps a stage answered from its retry memory without applying them again.
    pub step_retries: u64,
}

struct Conn {
    r: BufReader<TcpStream>,
    w: BufWriter<TcpStream>,
    addr: String,
}

struct Client {
    cfg: Remote,
    conn: Option<Conn>,
    log: Vec<Sent>,
    layers: (usize, usize),
}

impl Client {
    fn connect(&self, addr: &str, fp: u64, hidden: usize) -> Result<(Conn, (usize, usize))> {
        let sa = addr
            .to_socket_addrs()
            .with_context(|| format!("resolve {addr}"))?
            .next()
            .with_context(|| format!("no address for {addr}"))?;
        let c = TcpStream::connect_timeout(&sa, Duration::from_secs(5))
            .with_context(|| format!("connect to stage {addr}"))?;
        c.set_nodelay(true)?;
        c.set_read_timeout(Some(Duration::from_secs(10)))?;
        let mut r = BufReader::new(c.try_clone()?);
        let mut w = BufWriter::new(c.try_clone()?);
        let mut h = [0u8; 8 + 32 + 1 + 20 + 8];
        r.read_exact(&mut h)?;
        ensure!(&h[..8] == MAGIC, "{addr} is not a Tidal stage");
        let sn = &h[8..40];
        let auth = h[40] != 0;
        let mut rd = Rd(&h[41..]);
        let (ls, le, nl, hd, _vocab) = (rd.u32()?, rd.u32()?, rd.u32()?, rd.u32()?, rd.u32()?);
        let sfp = rd.u64()?;
        ensure!(
            sfp == fp,
            "stage {addr} serves a different pack (fingerprint {sfp:016x}, ours {fp:016x})"
        );
        ensure!(
            hd as usize == hidden,
            "stage {addr} has hidden size {hd}, ours {hidden}"
        );
        let key = self.cfg.key.as_deref();
        ensure!(
            !auth || key.is_some(),
            "stage {addr} requires a key (--key-file)"
        );
        let dn = nonce()?;
        let mut ans = Vec::with_capacity(72);
        ans.extend_from_slice(MAGIC);
        ans.extend_from_slice(&mac(if auth { key } else { None }, sn, b"driver"));
        ans.extend_from_slice(&dn);
        w.write_all(&ans)?;
        w.flush()?;
        let mut proof = [0u8; 32];
        r.read_exact(&mut proof)
            .with_context(|| format!("stage {addr} refused the handshake (wrong key?)"))?;
        if auth && !mac_ok(key, &dn, b"stage", &proof) {
            bail!("stage {addr} failed to prove the key");
        }
        let _ = nl;
        // a step can take long (a big prefill), so wait for replies without a deadline
        c.set_read_timeout(None)?;
        Ok((
            Conn {
                r,
                w,
                addr: addr.to_string(),
            },
            (ls as usize, le as usize),
        ))
    }

    fn call(&mut self, kind: u8, body: &[u8], stats: &mut PipeStats) -> Result<Vec<u8>> {
        let c = self.conn.as_mut().context("not connected")?;
        write_frame(&mut c.w, kind, body)?;
        let (k, b) = read_frame(&mut c.r)?;
        stats.wire_bytes += (body.len() + b.len() + 10) as u64;
        match k {
            K_OK => Ok(b),
            K_ERR => Err(StageError(String::from_utf8_lossy(&b).into_owned()).into()),
            k => bail!("unexpected reply kind {k}"),
        }
    }
}

/// An error the stage reported (as opposed to a lost connection): not retried.
#[derive(Debug)]
pub struct StageError(pub String);
impl std::fmt::Display for StageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "stage error: {}", self.0)
    }
}
impl std::error::Error for StageError {}

enum Reply {
    Hidden(Vec<f32>),
    Out(StepOut),
}

/// The driver of a split model: runs the first stage locally and every remote stage in turn.
pub struct Pipeline {
    /// The local first stage (layers `0..k`).
    pub model: Arc<Model>,
    /// The local stage's session.
    pub sess: Session,
    /// Forward options of the local stage.
    pub opts: RunOpts,
    /// Width of hidden states on the wire.
    pub wire: Wire,
    /// How lost stage state is rebuilt.
    pub replay: Replay,
    /// Ask remote stages to checkpoint every this many positions (0: never).
    pub ckpt_every: usize,
    /// How long to keep retrying a lost stage (each address in turn) before giving up.
    pub recover_for: Duration,
    /// Counters.
    pub stats: PipeStats,
    sid: u64,
    epoch: u64,
    kv: KvMode,
    fp: u64,
    remotes: Vec<Client>,
    /// tokens committed at every stage, in order (the session's history)
    history: Vec<u32>,
    last_ckpt: usize,
}

fn kv_code(k: KvMode) -> u8 {
    match k {
        KvMode::F32 => 0,
        KvMode::Q4 => 1,
        KvMode::K8V4 => 2,
    }
}

impl Pipeline {
    /// Connect to the remote stages (each in order of `remotes`) and open session `sid` on all
    /// of them with ownership `epoch`. The stages' layer ranges must continue the local one
    /// without gaps up to the last layer.
    #[allow(clippy::too_many_arguments)]
    pub fn connect(
        model: Arc<Model>,
        fingerprint: u64,
        remotes: Vec<Remote>,
        sid: u64,
        epoch: u64,
        kv: KvMode,
        opts: RunOpts,
        wire: Wire,
    ) -> Result<Self> {
        let mut p = Self::connect_raw(model, fingerprint, remotes, sid, epoch, kv, opts, wire)?;
        for i in 0..p.remotes.len() {
            let have = p.open(i)?;
            ensure!(
                have == 0,
                "fresh session {sid:x} already has state; use resume"
            );
        }
        Ok(p)
    }

    /// Positions committed at every stage.
    pub fn len(&self) -> usize {
        self.history.len()
    }

    /// Whether no position is committed yet.
    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    /// The tokens committed so far.
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// The session id.
    pub fn sid(&self) -> u64 {
        self.sid
    }

    fn open(&mut self, i: usize) -> Result<usize> {
        let mut b = Vec::new();
        b.extend_from_slice(&self.sid.to_le_bytes());
        b.extend_from_slice(&self.epoch.to_le_bytes());
        b.push(kv_code(self.kv));
        put_tokens(&mut b, &self.history);
        let r = self.remotes[i].call(K_OPEN, &b, &mut self.stats)?;
        let mut rd = Rd(&r);
        Ok(rd.u64()? as usize)
    }

    fn step_body(&self, pos: usize, tokens: &[u32], payload: &[u8], flags: u8) -> Vec<u8> {
        let mut b = Vec::with_capacity(payload.len() + 40 + 4 * tokens.len());
        b.extend_from_slice(&self.sid.to_le_bytes());
        b.extend_from_slice(&self.epoch.to_le_bytes());
        b.extend_from_slice(&(pos as u64).to_le_bytes());
        b.push(flags);
        b.push(self.wire.code());
        put_tokens(&mut b, tokens);
        b.extend_from_slice(payload);
        b
    }

    /// Send one step to remote `i`, recovering the stage (reconnect or replacement + replay)
    /// if the connection is lost.
    fn send_step(
        &mut self,
        i: usize,
        pos: usize,
        tokens: &[u32],
        payload: &[u8],
        flags: u8,
    ) -> Result<Vec<u8>> {
        let body = self.step_body(pos, tokens, payload, flags);
        let deadline = Instant::now() + self.recover_for;
        loop {
            let res = if self.remotes[i].conn.is_some() {
                self.remotes[i].call(K_STEP, &body, &mut self.stats)
            } else {
                Err(anyhow::anyhow!("not connected"))
            };
            match res {
                Ok(r) => return Ok(r),
                Err(e) if e.downcast_ref::<StageError>().is_some() => return Err(e),
                Err(e) => {
                    self.remotes[i].conn = None;
                    eprintln!("pipeline: stage {i} lost ({e:#}); recovering");
                    let t0 = Instant::now();
                    let r = self.recover(i, pos, deadline);
                    self.stats.recovery_secs += t0.elapsed().as_secs_f64();
                    r?;
                }
            }
        }
    }

    /// Reconnect remote `i` (its address, then each replacement, until `deadline`), open the
    /// session, and replay the logged steps it is missing below `pos`.
    fn recover(&mut self, i: usize, pos: usize, deadline: Instant) -> Result<()> {
        let mut wait = Duration::from_millis(100);
        let mut last_err = None;
        loop {
            let addrs = self.remotes[i].cfg.addrs.clone();
            for a in &addrs {
                match self.remotes[i].connect(a, self.fp, self.model.cfg.hidden) {
                    Ok((c, layers)) => {
                        if layers != self.remotes[i].layers {
                            last_err = Some(anyhow::anyhow!(
                                "replacement {a} holds layers {}..{}, need {}..{}",
                                layers.0,
                                layers.1,
                                self.remotes[i].layers.0,
                                self.remotes[i].layers.1
                            ));
                            continue;
                        }
                        self.remotes[i].conn = Some(c);
                        self.stats.reconnects += 1;
                        match self.rebuild(i, pos) {
                            Ok(()) => {
                                eprintln!("pipeline: stage {i} back on {a}");
                                return Ok(());
                            }
                            Err(e) if e.downcast_ref::<StageError>().is_some() => return Err(e),
                            Err(e) => {
                                self.remotes[i].conn = None;
                                last_err = Some(e);
                            }
                        }
                    }
                    Err(e) => last_err = Some(e),
                }
            }
            if Instant::now() + wait > deadline {
                return Err(last_err
                    .unwrap_or_else(|| anyhow::anyhow!("no address"))
                    .context(format!("stage {i} could not be recovered")));
            }
            std::thread::sleep(wait);
            wait = (wait * 2).min(Duration::from_secs(2));
        }
    }

    /// Open the session on remote `i` and resend what it lacks below `pos`.
    fn rebuild(&mut self, i: usize, pos: usize) -> Result<()> {
        // the OPEN carries only positions every stage committed; `pos` may be one step ahead
        let committed = self.history.len();
        let have = self.open(i)?.min(committed);
        // logged chunks cover 0..pos for this stage; start at the chunk holding `have`
        let log = &self.remotes[i].log;
        let first = log.partition_point(|s| s.pos + s.tokens.len() <= have);
        let chunks: Vec<(usize, Vec<u32>, Vec<u8>)> = log[first..]
            .iter()
            .filter(|s| s.pos < pos)
            .map(|s| (s.pos, s.tokens.clone(), s.payload.clone()))
            .collect();
        if chunks.is_empty() {
            return Ok(());
        }
        let n: usize = chunks.iter().map(|c| c.1.len()).sum();
        self.stats.replayed_positions += n as u64;
        // flags 4: prefill precision (a coalesced replay is a prefill, as on the first pass)
        let send = |p: &mut Self, at: usize, t: &[u32], pl: &[u8], flags: u8| -> Result<()> {
            let b = p.step_body(at, t, pl, flags);
            p.remotes[i].call(K_STEP, &b, &mut p.stats).map(|_| ())
        };
        match self.replay {
            Replay::Steps => {
                for (at, t, pl) in &chunks {
                    send(self, *at, t, pl, 0)?;
                }
            }
            Replay::Batch => {
                let at = chunks[0].0;
                let t: Vec<u32> = chunks.iter().flat_map(|c| c.1.iter().copied()).collect();
                let pl: Vec<u8> = chunks.iter().flat_map(|c| c.2.iter().copied()).collect();
                send(self, at, &t, &pl, 4)?;
            }
        }
        Ok(())
    }

    /// Run `tokens` (the next positions of the session) through every stage. Returns what the
    /// last stage gives for the step's last token.
    pub fn step(&mut self, tokens: &[u32], want: Want) -> Result<StepOut> {
        ensure!(!tokens.is_empty(), "empty step");
        let pos = self.history.len();
        let tk: Vec<(usize, u32)> = tokens.iter().map(|&t| (0, t)).collect();
        let mut out =
            self.model
                .forward_stage(&mut [&mut self.sess], &tk, None, &self.opts, false, None);
        let nr = self.remotes.len();
        if nr == 0 {
            let StageOut::Logits(mut l) = out else {
                bail!("the local model is not the whole model and no remote stage is set")
            };
            self.history.extend_from_slice(tokens);
            let l = l.pop().unwrap();
            return Ok(match want {
                Want::Logits => StepOut::Logits(l),
                Want::Top1 => {
                    let t = argmax(&l);
                    StepOut::Top1(t, logprob(&l, t))
                }
            });
        }
        let mut res = None;
        for i in 0..nr {
            let StageOut::Hidden(hs) = out else {
                bail!("stage {i} returned logits before the last stage")
            };
            let payload = self.wire.encode(&hs);
            let last = i + 1 == nr;
            let flags = if last && want == Want::Logits { 2 } else { 0 };
            let r = self.send_step(i, pos, tokens, &payload, flags)?;
            // keep what was sent, for replay; a retried position replaces its old chunk
            let log = &mut self.remotes[i].log;
            log.truncate(log.partition_point(|s| s.pos < pos));
            log.push(Sent {
                pos,
                tokens: tokens.to_vec(),
                payload,
            });
            match self.parse_reply(i, pos, tokens.len(), &r)? {
                Reply::Hidden(x) => out = StageOut::Hidden(x),
                Reply::Out(o) => {
                    ensure!(last, "a middle stage returned a result");
                    res = Some(o);
                    out = StageOut::Logits(Vec::new());
                }
            }
        }
        self.history.extend_from_slice(tokens);
        if self.ckpt_every > 0 && self.history.len() >= self.last_ckpt + self.ckpt_every {
            self.checkpoint()?;
        }
        res.context("the last stage returned no result")
    }

    fn parse_reply(&mut self, i: usize, pos: usize, n: usize, r: &[u8]) -> Result<Reply> {
        let mut rd = Rd(r);
        let rpos = rd.u64()? as usize;
        ensure!(
            rpos == pos,
            "stage {i} answered position {rpos}, expected {pos}"
        );
        self.stats.remote_compute_secs += rd.u64()? as f64 / 1e6;
        let rss = rd.u64()?;
        self.stats.remote_peak_rss[i] = self.stats.remote_peak_rss[i].max(rss);
        Ok(match rd.u8()? {
            0 => {
                let w = Wire::from_code(rd.u8()?)?;
                let rows = rd.u32()? as usize;
                ensure!(rows == n, "stage {i} returned {rows} rows for {n} tokens");
                let h = self.model.cfg.hidden;
                Reply::Hidden(w.decode(rd.take(n * h * w.width())?))
            }
            1 => {
                let rows = rd.u32()? as usize;
                let v = self.model.cfg.vocab;
                ensure!(rows >= 1, "no logits");
                let b = rd.take(rows * v * 4)?;
                let last = &b[(rows - 1) * v * 4..];
                Reply::Out(StepOut::Logits(Wire::F32.decode(last)))
            }
            2 => {
                let rows = rd.u32()? as usize;
                ensure!(rows >= 1, "no rows");
                let mut tt = (0, 0.0);
                for _ in 0..rows {
                    tt = (rd.u32()?, rd.f32()? as f64);
                }
                Reply::Out(StepOut::Top1(tt.0, tt.1))
            }
            k => bail!("unknown result kind {k}"),
        })
    }

    /// Ask every remote stage to checkpoint the session now. A stage that fails to is reported
    /// and skipped (it is replayed from the log instead).
    pub fn checkpoint(&mut self) -> Result<()> {
        self.last_ckpt = self.history.len();
        let mut b = Vec::new();
        b.extend_from_slice(&self.sid.to_le_bytes());
        b.extend_from_slice(&self.epoch.to_le_bytes());
        for i in 0..self.remotes.len() {
            match self.remotes[i].call(K_CKPT, &b, &mut self.stats) {
                Ok(_) => self.stats.checkpoints += 1,
                Err(e) => eprintln!("pipeline: stage {i} did not checkpoint: {e:#}"),
            }
        }
        Ok(())
    }

    /// Rebuild a driver that crashed: replay `history` (from its journal) through the local
    /// stage, open the session on every remote with a newer `epoch` (which locks out the old
    /// driver), and send each remote only the positions it lacks. Also returns the last
    /// stage's result for the history's last token, to continue generating from.
    #[allow(clippy::too_many_arguments)]
    pub fn resume(
        model: Arc<Model>,
        fingerprint: u64,
        remotes: Vec<Remote>,
        sid: u64,
        epoch: u64,
        kv: KvMode,
        opts: RunOpts,
        wire: Wire,
        history: &[u32],
        want: Want,
    ) -> Result<(Self, Option<StepOut>)> {
        // connect without the fresh-session check, then rebuild from the history
        let mut p = Self::connect_raw(model, fingerprint, remotes, sid, epoch, kv, opts, wire)?;
        if history.is_empty() {
            for i in 0..p.remotes.len() {
                p.open(i)?;
            }
            return Ok((p, None));
        }
        let mut haves = Vec::new();
        p.history = history.to_vec();
        for i in 0..p.remotes.len() {
            haves.push(p.open(i)?.min(history.len()));
        }
        p.history.clear();
        // the local stage recomputes everything (its KV died with the old driver); every
        // remote then gets positions start.. where start is the least any of them holds
        // the last position is always resent: its result is where generation continues
        let start = haves
            .iter()
            .copied()
            .min()
            .unwrap_or(0)
            .min(history.len() - 1);
        let tk: Vec<(usize, u32)> = history.iter().map(|&t| (0, t)).collect();
        let t0 = Instant::now();
        let mut res = None;
        let mut out =
            p.model
                .forward_stage(&mut [&mut p.sess], &tk, None, &p.opts, true, Some(false));
        let h = p.model.cfg.hidden;
        for i in 0..p.remotes.len() {
            let StageOut::Hidden(hs) = out else {
                bail!("local stage returned logits")
            };
            let payload = p.wire.encode(&hs[start * h..]);
            let toks = &history[start..];
            p.history = history[..start].to_vec();
            let last = i + 1 == p.remotes.len();
            let flags = if last && want == Want::Logits { 2 } else { 0 } | 4;
            let r = p.send_step(i, start, toks, &payload, flags)?;
            p.stats.replayed_positions += toks.len() as u64;
            p.remotes[i].log = vec![Sent {
                pos: start,
                tokens: toks.to_vec(),
                payload,
            }];
            match p.parse_reply(i, start, toks.len(), &r)? {
                Reply::Hidden(x) => {
                    // the next stage is sent positions start.. only; pad the front
                    let mut full = vec![0f32; start * h];
                    full.extend_from_slice(&x);
                    out = StageOut::Hidden(full);
                }
                Reply::Out(o) => {
                    ensure!(last, "a middle stage returned a result");
                    res = Some(o);
                    out = StageOut::Logits(Vec::new());
                }
            }
        }
        p.history = history.to_vec();
        p.last_ckpt = history.len();
        p.stats.recovery_secs += t0.elapsed().as_secs_f64();
        Ok((p, res))
    }

    #[allow(clippy::too_many_arguments)]
    fn connect_raw(
        model: Arc<Model>,
        fingerprint: u64,
        remotes: Vec<Remote>,
        sid: u64,
        epoch: u64,
        kv: KvMode,
        opts: RunOpts,
        wire: Wire,
    ) -> Result<Self> {
        // like `connect` but without opening: reuse it with an empty history and no check
        let mut next = model.layers.end;
        let mut cl = Vec::new();
        for r in remotes {
            ensure!(!r.addrs.is_empty(), "a remote stage needs an address");
            let mut c = Client {
                cfg: r,
                conn: None,
                log: Vec::new(),
                layers: (0, 0),
            };
            let (conn, layers) =
                c.connect(&c.cfg.addrs[0].clone(), fingerprint, model.cfg.hidden)?;
            ensure!(
                layers.0 == next,
                "stage {} does not continue at layer {next}",
                conn.addr
            );
            next = layers.1;
            c.conn = Some(conn);
            c.layers = layers;
            cl.push(c);
        }
        ensure!(next == model.cfg.layers, "the stages end at layer {next}");
        let sess = model.new_session(kv);
        let n = cl.len();
        Ok(Self {
            model,
            sess,
            opts,
            wire,
            replay: Replay::Steps,
            ckpt_every: 0,
            recover_for: Duration::from_secs(30),
            stats: PipeStats {
                remote_peak_rss: vec![0; n],
                ..Default::default()
            },
            sid,
            epoch,
            kv,
            fp: fingerprint,
            remotes: cl,
            history: Vec::new(),
            last_ckpt: 0,
        })
    }

    /// Forget the session on every remote stage (and their checkpoints).
    pub fn close(mut self) -> Result<()> {
        let mut b = Vec::new();
        b.extend_from_slice(&self.sid.to_le_bytes());
        b.extend_from_slice(&self.epoch.to_le_bytes());
        for i in 0..self.remotes.len() {
            self.remotes[i].call(K_CLOSE, &b, &mut self.stats)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- the driver's journal

/// An append-only journal that lets a driver restart without repeating work or tool actions:
/// it records the session id, every ownership epoch, every committed token, and each tool
/// action as an intent before it runs and as done after.
///
/// Actions are at most once: an action whose intent is recorded is never started again, even
/// if the crash came before it finished (it is reported as unknown instead), because repeating
/// a side effect such as a payment or an e-mail is worse than asking.
pub struct Journal {
    file: std::fs::File,
    /// Session id.
    pub sid: u64,
    /// Highest epoch recorded.
    pub epoch: u64,
    /// Committed tokens, in order.
    pub tokens: Vec<u32>,
    intents: HashSet<String>,
    done: HashSet<String>,
}

impl Journal {
    /// Open or create the journal at `path`. A new journal records `sid`; an existing one keeps
    /// its own. Either way a new epoch is started and recorded.
    pub fn open(path: &Path, sid: u64) -> Result<Self> {
        let mut j = Self {
            file: std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .read(true)
                .open(path)
                .with_context(|| format!("open journal {}", path.display()))?,
            sid,
            epoch: 0,
            tokens: Vec::new(),
            intents: HashSet::new(),
            done: HashSet::new(),
        };
        let r = BufReader::new(std::fs::File::open(path)?);
        let mut have_sid = false;
        for (ln, line) in r.lines().enumerate() {
            let line = line?;
            let mut it = line.split_whitespace();
            match (it.next(), it.next(), it.next()) {
                (Some("sid"), Some(s), None) => {
                    j.sid = u64::from_str_radix(s, 16)?;
                    have_sid = true;
                }
                (Some("epoch"), Some(e), None) => j.epoch = j.epoch.max(e.parse()?),
                (Some("tok"), Some(p), Some(t)) => {
                    let p: usize = p.parse()?;
                    // a torn write can only be the last line; positions must follow on
                    ensure!(
                        p == j.tokens.len(),
                        "journal line {}: token at {p}, expected {}",
                        ln + 1,
                        j.tokens.len()
                    );
                    j.tokens.push(t.parse()?);
                }
                (Some("act"), Some(id), None) => {
                    j.intents.insert(id.to_string());
                }
                (Some("done"), Some(id), None) => {
                    j.done.insert(id.to_string());
                }
                (None, _, _) => {}
                _ => eprintln!("journal line {}: ignored {line:?}", ln + 1),
            }
        }
        if !have_sid {
            j.write(&format!("sid {:016x}", j.sid))?;
        }
        j.epoch += 1;
        let e = j.epoch;
        j.write(&format!("epoch {e}"))?;
        Ok(j)
    }

    fn write(&mut self, line: &str) -> Result<()> {
        self.file.write_all(format!("{line}\n").as_bytes())?;
        self.file.sync_data()?;
        Ok(())
    }

    /// Record committed tokens at positions `self.tokens.len()..`.
    pub fn commit(&mut self, toks: &[u32]) -> Result<()> {
        let mut s = String::new();
        for &t in toks {
            s.push_str(&format!("tok {} {t}\n", self.tokens.len()));
            self.tokens.push(t);
        }
        self.file.write_all(s.as_bytes())?;
        self.file.sync_data()?;
        Ok(())
    }

    /// Run action `id` at most once: if its intent is already recorded this returns `Skipped`
    /// (done before) or `Unknown` (started before a crash, maybe not finished) without calling
    /// `f`; otherwise it records the intent, calls `f`, and records it done.
    pub fn action(&mut self, id: &str, f: impl FnOnce() -> Result<()>) -> Result<ActionRun> {
        ensure!(
            !id.contains(char::is_whitespace),
            "action ids have no spaces"
        );
        if self.done.contains(id) {
            return Ok(ActionRun::Skipped);
        }
        if self.intents.contains(id) {
            return Ok(ActionRun::Unknown);
        }
        self.write(&format!("act {id}"))?;
        self.intents.insert(id.to_string());
        f()?;
        self.write(&format!("done {id}"))?;
        self.done.insert(id.to_string());
        Ok(ActionRun::Ran)
    }
}

/// What [`Journal::action`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionRun {
    /// The action ran now.
    Ran,
    /// It had run to completion before; not repeated.
    Skipped,
    /// It had started before a crash and may or may not have finished; not repeated.
    Unknown,
}

/// A session id from the clock and the process id, for drivers that do not pick one.
pub fn new_sid() -> u64 {
    static N: AtomicU64 = AtomicU64::new(0);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    t ^ ((std::process::id() as u64) << 32)
        ^ N.fetch_add(1, Relaxed).wrapping_mul(0x9e3779b97f4a7c15)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_round_trips() {
        let x = [1.0f32, -2.5, 3.25e-3, 65504.0];
        assert_eq!(Wire::F32.decode(&Wire::F32.encode(&x)), x);
        let y = Wire::F16.decode(&Wire::F16.encode(&x));
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() <= a.abs() * 1e-3);
        }
    }

    #[test]
    fn mac_needs_the_key() {
        let n = [7u8; 32];
        let m = mac(Some(b"0123456789abcdef"), &n, b"driver");
        assert!(mac_ok(Some(b"0123456789abcdef"), &n, b"driver", &m));
        assert!(!mac_ok(Some(b"0123456789abcdeX"), &n, b"driver", &m));
        assert!(!mac_ok(Some(b"0123456789abcdef"), &n, b"stage", &m));
    }

    #[test]
    fn short_messages_fail_cleanly() {
        let mut r = Rd(&[1, 2, 3]);
        assert!(r.u64().is_err());
        assert!(read_frame(&mut &[0u8, 0, 0, 0][..]).is_err());
        assert!(read_frame(&mut &[255u8, 255, 255, 255, 1][..]).is_err());
    }

    #[test]
    fn journal_runs_actions_at_most_once() {
        let d = std::env::temp_dir().join(format!("tidal-journal-{}", std::process::id()));
        let _ = std::fs::remove_file(&d);
        let mut runs = 0;
        {
            let mut j = Journal::open(&d, 42).unwrap();
            assert_eq!((j.sid, j.epoch), (42, 1));
            j.commit(&[5, 6, 7]).unwrap();
            assert_eq!(
                j.action("a1", || {
                    runs += 1;
                    Ok(())
                })
                .unwrap(),
                ActionRun::Ran
            );
            // a crash between intent and done: simulate by writing the intent only
            j.write("act a2").unwrap();
        }
        let mut j = Journal::open(&d, 99).unwrap();
        assert_eq!((j.sid, j.epoch, j.tokens.clone()), (42, 2, vec![5, 6, 7]));
        assert_eq!(
            j.action("a1", || {
                runs += 1;
                Ok(())
            })
            .unwrap(),
            ActionRun::Skipped
        );
        assert_eq!(
            j.action("a2", || {
                runs += 1;
                Ok(())
            })
            .unwrap(),
            ActionRun::Unknown
        );
        assert_eq!(
            j.action("a3", || {
                runs += 1;
                Ok(())
            })
            .unwrap(),
            ActionRun::Ran
        );
        assert_eq!(runs, 2);
        let _ = std::fs::remove_file(&d);
    }
}
