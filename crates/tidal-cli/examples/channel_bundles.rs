// SPDX-License-Identifier: AGPL-3.0-only
//! Channel-bundle lab: does refining a few 64-channel slices of the top expert in time beat a
//! whole-expert refinement that arrives late, or none at all?
//!
//! A SwiGLU expert's output is a sum over its intermediate channels. A *bundle* is the low
//! (refinement) plane of 64 channels: those rows of gate and up and those columns of down. For
//! OLMoE that is 96 KiB, 1/16 of an expert's 1.5 MiB refinement record.
//!
//! Subcommands (all write JSON lines to stdout or `--out`):
//!   iobench  --file PACK/low.bin [--qd 1,4] [--reps 200]     O_DIRECT read latency per size
//!   trace    --pack P --text F [--tokens 256] [engine opts]   real Tidal decode: per-layer times,
//!                                                            routes, look-ahead predictions, and
//!                                                            whether the top expert was ready
//!   calib    --pack P --text F --out ORDER.bin [--tokens 512] per-expert channel order by the
//!                                                            refinement error of each channel
//!   ref      --pack P --text F --out-dir D                   exact 4-bit reference: log-softmax
//!                                                            and routes for every step
//!   eval     --pack P --text F --ref-dir D --trace T --policy none|whole|chunked|bundles:K
//!            [--order ORDER.bin|native] [--routing fixed|normal] [--refine-top 1]
//!            [--cache-mb 200] [--budget-mb 25] [--dev-overhead-us 100] [--dev-mbps 1000]
//!            [--dev-servers 1] [--deadline-scale 1] [--jitter 0] [--seed 1]
//!            [--log FILE] [--replay FILE] [--gen N]
//!
//! `eval` runs teacher-forced decode one token at a time. The experts run in this file; the SSD
//! is simulated in virtual time with per-layer deadlines replayed from a `trace` run and a device
//! model fitted to `iobench`. Every policy is non-blocking (an expert runs with whatever planes
//! have arrived), so all policies have the same decode latency; they differ in quality and bytes.
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tidal_core::config::ModelConfig;
use tidal_core::dio::{AlignedBuf, DirectFile};
use tidal_core::kv::KvMode;
use tidal_core::model::{expert_ffn, Hook, Model, MoeHook, Precision, RunOpts};
use tidal_core::pack::PackMeta;
use tidal_core::quant::{self, dot_nested, matmul_nested, Xq, BASE_GROUP, G, LOW_GROUP};

// ------------------------------------------------------------------ args

struct Args(HashMap<String, String>, String);
impl Args {
    fn parse() -> Result<Self> {
        let v: Vec<String> = std::env::args().skip(1).collect();
        let cmd = v.first().cloned().context("subcommand")?;
        let mut m = HashMap::new();
        let mut i = 1;
        while i < v.len() {
            let k = v[i]
                .strip_prefix("--")
                .context("expected --flag")?
                .to_string();
            let val = v.get(i + 1).cloned().context("flag without value")?;
            m.insert(k, val);
            i += 2;
        }
        Ok(Self(m, cmd))
    }
    fn s(&self, k: &str, d: &str) -> String {
        self.0.get(k).cloned().unwrap_or_else(|| d.to_string())
    }
    fn req(&self, k: &str) -> Result<String> {
        self.0
            .get(k)
            .cloned()
            .with_context(|| format!("--{k} required"))
    }
    fn n<T: std::str::FromStr>(&self, k: &str, d: T) -> Result<T> {
        match self.0.get(k) {
            None => Ok(d),
            Some(v) => v
                .parse()
                .map_err(|_| anyhow::anyhow!("--{k} {v}: bad number")),
        }
    }
}

fn out_writer(a: &Args) -> Result<Box<dyn Write>> {
    Ok(match a.0.get("out-json") {
        Some(p) => Box::new(fs::File::create(p)?),
        None => Box::new(std::io::stdout()),
    })
}

fn tokens(pack: &Path, text: &Path, skip_chars: usize) -> Result<Vec<u32>> {
    let tk = tokenizers::Tokenizer::from_file(pack.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let t = fs::read_to_string(text)?;
    let t: String = t.chars().skip(skip_chars).take(400_000).collect();
    Ok(tk
        .encode(t, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec())
}

/// Passages of `len` tokens from the token stream, spaced `stride` apart.
fn passages(ids: &[u32], count: usize, len: usize) -> Vec<Vec<u32>> {
    let stride = (ids.len() / count.max(1)).max(len);
    (0..count)
        .filter_map(|p| ids.get(p * stride..p * stride + len).map(|s| s.to_vec()))
        .collect()
}

fn logsoftmax(v: &[f32]) -> Vec<f32> {
    let mx = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let z: f64 = v.iter().map(|x| ((x - mx) as f64).exp()).sum();
    let lz = mx as f64 + z.ln();
    v.iter().map(|&x| (x as f64 - lz) as f32).collect()
}

fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..v.len() {
        if v[i] > v[b] {
            b = i;
        }
    }
    b
}

/// xorshift64*: small deterministic RNG for jitter
struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.f().max(1e-12), self.f());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

// ------------------------------------------------------------------ iobench

fn cmd_iobench(a: &Args) -> Result<()> {
    let path = PathBuf::from(a.req("file")?);
    let f = Arc::new(DirectFile::open(&path, true)?);
    if !f.direct {
        bail!("O_DIRECT not available on {}", path.display());
    }
    let len = fs::metadata(&path)?.len();
    let reps: usize = a.n("reps", 200)?;
    let sizes_kib = [4usize, 16, 32, 64, 96, 192, 384, 768, 1536];
    let qds: Vec<usize> = a
        .s("qd", "1,4")
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let mut w = out_writer(a)?;
    for &qd in &qds {
        for &kib in &sizes_kib {
            let size = kib * 1024;
            let t0 = Instant::now();
            let lats: Vec<f64> = (0..qd)
                .into_par_iter()
                .flat_map(|th| {
                    let mut rng = Rng(0x9E37_79B9 ^ (th as u64 + 1) * 7919 ^ kib as u64);
                    let mut buf = AlignedBuf::new(size);
                    let mut v = Vec::with_capacity(reps);
                    for _ in 0..reps {
                        let blocks = (len - size as u64) / 4096;
                        let off = (rng.f() * blocks as f64) as u64 * 4096;
                        let t = Instant::now();
                        f.read_at(buf.as_mut_slice(), off).unwrap();
                        v.push(t.elapsed().as_secs_f64() * 1e6);
                    }
                    v
                })
                .collect();
            let wall = t0.elapsed().as_secs_f64();
            let mut s = lats.clone();
            s.sort_by(|x, y| x.total_cmp(y));
            let q = |p: f64| s[((s.len() - 1) as f64 * p) as usize];
            let mean = s.iter().sum::<f64>() / s.len() as f64;
            writeln!(
                w,
                "{}",
                serde_json::json!({"qd": qd, "kib": kib, "n": s.len(), "mean_us": mean,
                "p50_us": q(0.5), "p90_us": q(0.9), "p99_us": q(0.99),
                "agg_mbps": (s.len() * size) as f64 / wall / 1e6})
            )?;
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ hook state

/// What the hook does at each layer.
#[derive(Clone, Copy, PartialEq)]
enum Role {
    /// engine computes; record times, routes, predictions and plane states (trace)
    Trace,
    /// engine computes (exact 4-bit); record routes (ref) and optionally inputs (calib)
    Record,
    /// this file computes the experts under a simulated SSD (eval)
    Policy,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Pol {
    None,
    Whole,
    Chunked,
    Bundles(usize),
}

struct Dev {
    /// per-request overhead (s), bandwidth (bytes/s), parallel servers
    o: f64,
    bw: f64,
    free: Vec<f64>,
    jitter: f64,
    rng: Rng,
}
impl Dev {
    fn submit(&mut self, t: f64, bytes: usize) -> f64 {
        let (i, _) = self
            .free
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let start = self.free[i].max(t);
        let mut dur = self.o + bytes as f64 / self.bw;
        if self.jitter > 0.0 {
            dur *= (self.jitter * self.rng.normal() - 0.5 * self.jitter * self.jitter).exp();
        }
        self.free[i] = start + dur;
        start + dur
    }
}

/// Virtual-time SSD + refinement cache. Masks are bundle bitmasks (bit c = bundle c refined).
struct Sim {
    pol: Pol,
    nb: usize,
    bundle_bytes: usize,
    now: f64,
    dev: Dev,
    /// (finish, key, mask)
    inflight: Vec<(f64, u32, u32)>,
    pending: HashMap<u32, u32>,
    cache: HashMap<u32, (u32, u64)>,
    clock: u64,
    used: usize,
    cap: usize,
    budget: usize,
    budget_left: usize,
    refine_top: usize,
    /// per-layer deadlines from the trace: deltas[token][l] = time from layer l-1's start to
    /// layer l's start (l = 0: from the previous token's last layer)
    deltas: Vec<Vec<f64>>,
    scale: f64,
    bytes_read: u64,
    /// stats: top-R candidate uses, refined bundles over them
    cand_uses: u64,
    cand_bundles: u64,
    cand_full: u64,
    cand_none: u64,
}

impl Sim {
    fn all(&self) -> u32 {
        ((1u64 << self.nb) - 1) as u32
    }
    fn complete(&mut self) {
        let now = self.now;
        let mut done = Vec::new();
        self.inflight.retain(|&(f, k, m)| {
            if f <= now {
                done.push((f, k, m));
                false
            } else {
                true
            }
        });
        done.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, k, m) in done {
            if let Some(p) = self.pending.get_mut(&k) {
                *p &= !m;
            }
            self.clock += 1;
            let e = self.cache.entry(k).or_insert((0, 0));
            let add = (m & !e.0).count_ones() as usize * self.bundle_bytes;
            e.0 |= m;
            e.1 = self.clock;
            self.used += add;
            self.evict(k);
        }
    }
    fn evict(&mut self, keep: u32) {
        while self.used > self.cap {
            let victim = self
                .cache
                .iter()
                .filter(|(k, _)| **k != keep)
                .min_by_key(|(_, v)| v.1)
                .map(|(k, _)| *k);
            match victim {
                Some(k) => {
                    let (m, _) = self.cache.remove(&k).unwrap();
                    self.used -= m.count_ones() as usize * self.bundle_bytes;
                }
                None => break,
            }
        }
    }
    fn have(&mut self, k: u32) -> u32 {
        self.clock += 1;
        let c = self.clock;
        match self.cache.get_mut(&k) {
            Some(e) => {
                e.1 = c;
                e.0
            }
            None => 0,
        }
    }
    /// Queue the reads policy `pol` makes for expert key `k`, in bundle order.
    fn request(&mut self, k: u32) {
        let have =
            self.cache.get(&k).map_or(0, |e| e.0) | self.pending.get(&k).copied().unwrap_or(0);
        let missing = self.all() & !have;
        if missing == 0 {
            return;
        }
        let bb = self.bundle_bytes;
        match self.pol {
            Pol::None => {}
            Pol::Whole => {
                // one read of the whole record; usable only when complete
                if have != 0 || self.budget_left < bb * self.nb {
                    return;
                }
                self.budget_left -= bb * self.nb;
                let f = self.dev.submit(self.now, bb * self.nb);
                self.bytes_read += (bb * self.nb) as u64;
                self.inflight.push((f, k, self.all()));
                *self.pending.entry(k).or_insert(0) |= self.all();
            }
            Pol::Chunked | Pol::Bundles(_) => {
                let lim = match self.pol {
                    Pol::Bundles(n) => n,
                    _ => self.nb,
                };
                let mut issued = 0;
                for c in 0..self.nb {
                    if issued == lim || self.budget_left < bb {
                        break;
                    }
                    if missing & (1 << c) == 0 {
                        continue;
                    }
                    self.budget_left -= bb;
                    let f = self.dev.submit(self.now, bb);
                    self.bytes_read += bb as u64;
                    self.inflight.push((f, k, 1 << c));
                    *self.pending.entry(k).or_insert(0) |= 1 << c;
                    issued += 1;
                }
            }
        }
    }
}

struct Lab {
    role: Role,
    cfg: ModelConfig,
    experts: usize,
    /// every low plane, by key, stride `rec`
    low: Vec<u8>,
    rec: usize,
    /// channel order per key (len inter); bundle c = order[c*64..(c+1)*64]
    order: Option<Vec<Vec<u16>>>,
    step: AtomicUsize,
    fixed: Option<Vec<Vec<Vec<(usize, f32)>>>>,
    st: Mutex<LabState>,
    t0: Instant,
    calib_k: usize,
}

#[derive(Default)]
struct LabState {
    /// [step][layer] -> route
    routes: Vec<Vec<Vec<(usize, f32)>>>,
    /// trace: [step][layer] times (s), predicted next-layer experts, plane states of routed
    times: Vec<Vec<f64>>,
    preds: Vec<Vec<Vec<usize>>>,
    states: Vec<Vec<Vec<u8>>>,
    /// calib inputs per key
    calib: HashMap<u32, Vec<Vec<f32>>>,
    sim: Option<Sim>,
    /// decisions: [step][layer] -> (expert, mask) for every routed expert
    log: Vec<Vec<Vec<(u16, u32)>>>,
    replay: Option<Vec<Vec<Vec<(u16, u32)>>>>,
}

fn ensure<T: Default>(v: &mut Vec<Vec<T>>, s: usize, layers: usize) {
    while v.len() <= s {
        v.push((0..layers).map(|_| T::default()).collect());
    }
}

impl Lab {
    fn low(&self, k: usize) -> &[u8] {
        &self.low[k * self.rec..(k + 1) * self.rec]
    }

    /// The expert's output for one token with the bundles in `mask` refined.
    fn ffn_mask(&self, m: &Model, l: usize, e: usize, mask: u32, x: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let k = l * self.experts + e;
        let base = m.store.base(l, e);
        let nb = cfg.inter / G;
        let all = ((1u64 << nb) - 1) as u32;
        if mask == 0 {
            return expert_ffn(cfg, base, None, x, 1);
        }
        let low = self.low(k);
        if mask == all {
            return expert_ffn(cfg, base, Some(low), x, 1);
        }
        self.ffn_partial(m, l, e, mask, x)
    }

    /// The bundle path for any mask (used directly by `check` with every bundle set).
    fn ffn_partial(&self, m: &Model, l: usize, e: usize, mask: u32, x: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let k = l * self.experts + e;
        let base = m.store.base(l, e);
        let nb = cfg.inter / G;
        let low = self.low(k);
        let (h, inter) = (cfg.hidden, cfg.inter);
        let (bo, lo) = PackMeta::expert_offsets(cfg);
        let chans: Vec<usize> = (0..nb)
            .filter(|c| mask & (1 << c) != 0)
            .flat_map(|c| match &self.order {
                Some(o) => o[k][c * G..(c + 1) * G]
                    .iter()
                    .map(|&j| j as usize)
                    .collect::<Vec<_>>(),
                None => (c * G..(c + 1) * G).collect(),
            })
            .collect();
        let xq = Xq::new(x, 1, h);
        let (bpr, lpr) = ((h / G) * BASE_GROUP, (h / G) * LOW_GROUP);
        let mut g = vec![0f32; inter];
        let mut u = vec![0f32; inter];
        let bg = &base[bo[0]..bo[1]];
        let bu = &base[bo[1]..bo[2]];
        matmul_nested(bg, None, inter, h, &xq, &mut g);
        matmul_nested(bu, None, inter, h, &xq, &mut u);
        let lg = &low[lo[0]..lo[1]];
        let lu = &low[lo[1]..lo[2]];
        for &j in &chans {
            g[j] = dot_nested(
                &bg[j * bpr..(j + 1) * bpr],
                Some(&lg[j * lpr..(j + 1) * lpr]),
                &xq.qs,
                &xq.d,
                &xq.sum,
            );
            u[j] = dot_nested(
                &bu[j * bpr..(j + 1) * bpr],
                Some(&lu[j * lpr..(j + 1) * lpr]),
                &xq.qs,
                &xq.d,
                &xq.sum,
            );
        }
        let a: Vec<f32> = (0..inter)
            .map(|j| g[j] / (1.0 + (-g[j]).exp()) * u[j])
            .collect();
        let aq = Xq::new(&a, 1, inter);
        let mut y = vec![0f32; h];
        let bd = &base[bo[2]..bo[2] + quant::base_bytes(h, inter)];
        matmul_nested(bd, None, h, inter, &aq, &mut y);
        // down: refined columns add scale * (lo - 1.5) * a_j on top of the base midpoint
        let ld = &low[lo[2]..lo[2] + quant::low_bytes(h, inter)];
        let gpr = inter / G;
        for (r, yr) in y.iter_mut().enumerate() {
            let mut acc = 0f32;
            for &j in &chans {
                let (gi, p) = (j / G, j % G);
                let bi = (r * gpr + gi) * BASE_GROUP;
                let s = half::f16::from_le_bytes([bd[bi], bd[bi + 1]]).to_f32();
                let code = (ld[(r * gpr + gi) * LOW_GROUP + p % 16] >> (2 * (p / 16))) & 3;
                acc += s * (code as f32 - 1.5) * a[j];
            }
            *yr += acc;
        }
        y
    }
}

impl MoeHook for Lab {
    fn layer(
        &self,
        m: &Model,
        l: usize,
        x: &[f32],
        n: usize,
        decode: bool,
        routes: &mut Vec<Vec<(usize, f32)>>,
    ) -> Option<Vec<f32>> {
        assert!(n == 1 && decode, "the lab decodes one token at a time");
        let s = self.step.load(Relaxed);
        let layers = self.cfg.layers;
        let mut st = self.st.lock().unwrap();
        if let Some(f) = &self.fixed {
            routes[0] = f[s][l].clone();
        }
        ensure(&mut st.routes, s, layers);
        st.routes[s][l] = routes[0].clone();
        match self.role {
            Role::Trace => {
                let t = self.t0.elapsed().as_secs_f64();
                ensure(&mut st.times, s, layers);
                ensure(&mut st.preds, s, layers);
                ensure(&mut st.states, s, layers);
                st.times[s][l] = t;
                st.states[s][l] = routes[0]
                    .iter()
                    .map(|&(e, _)| m.store.state(l, e))
                    .collect();
                if l + 1 < layers {
                    st.preds[s][l] = m.route(l + 1, x, 1)[0].iter().map(|p| p.0).collect();
                }
                None
            }
            Role::Record => {
                if self.calib_k > 0 {
                    for &(e, _) in &routes[0] {
                        let v = st.calib.entry((l * self.experts + e) as u32).or_default();
                        if v.len() < self.calib_k {
                            v.push(x.to_vec());
                        }
                    }
                }
                None
            }
            Role::Policy => {
                let mut r = routes[0].clone();
                r.sort_by(|a, b| b.1.total_cmp(&a.1));
                let masks: Vec<u32> = if let Some(rp) = &st.replay {
                    let d = &rp[s][l];
                    r.iter()
                        .map(|&(e, _)| d.iter().find(|p| p.0 as usize == e).map_or(0, |p| p.1))
                        .collect()
                } else {
                    let pred = if l + 1 < layers {
                        Some(m.route(l + 1, x, 1).remove(0))
                    } else {
                        None
                    };
                    let ex = self.experts;
                    let sim = st.sim.as_mut().unwrap();
                    // advance virtual time to this layer's start
                    let dl = sim.deltas[s % sim.deltas.len()][l] * sim.scale;
                    sim.now += dl;
                    if l == 0 {
                        sim.budget_left = sim.budget;
                    }
                    sim.complete();
                    let masks: Vec<u32> = r
                        .iter()
                        .map(|&(e, _)| sim.have((l * ex + e) as u32))
                        .collect();
                    for (rank, &mk) in masks.iter().enumerate().take(sim.refine_top) {
                        sim.cand_uses += 1;
                        sim.cand_bundles += mk.count_ones() as u64;
                        if mk == sim.all() {
                            sim.cand_full += 1;
                        } else if mk == 0 {
                            sim.cand_none += 1;
                        }
                        let _ = rank;
                    }
                    // look-ahead first (as the engine does), then this layer's misses
                    if let Some(mut p) = pred {
                        p.sort_by(|a, b| b.1.total_cmp(&a.1));
                        for &(e, _) in p.iter().take(sim.refine_top) {
                            sim.request(((l + 1) * ex + e) as u32);
                        }
                    }
                    for &(e, _) in r.iter().take(sim.refine_top) {
                        sim.request((l * ex + e) as u32);
                    }
                    masks
                };
                ensure(&mut st.log, s, layers);
                st.log[s][l] = r
                    .iter()
                    .zip(&masks)
                    .map(|(&(e, _), &mk)| (e as u16, mk))
                    .collect();
                drop(st);
                let h = self.cfg.hidden;
                let ys: Vec<Vec<f32>> = r
                    .par_iter()
                    .zip(masks.par_iter())
                    .map(|(&(e, w), &mk)| {
                        let mut y = self.ffn_mask(m, l, e, mk, x);
                        y.iter_mut().for_each(|v| *v *= w);
                        y
                    })
                    .collect();
                let mut out = vec![0f32; h];
                for y in ys {
                    for j in 0..h {
                        out[j] += y[j];
                    }
                }
                Some(out)
            }
        }
    }
}

// ------------------------------------------------------------------ model setup

fn load(a: &Args, cache_mb: f64) -> Result<(Model, PathBuf)> {
    let pack = PathBuf::from(a.req("pack")?);
    let m = Model::load(
        &pack,
        (cache_mb * 1e6) as usize,
        a.n("readers", 4usize)?,
        true,
    )?;
    Ok((m, pack))
}

fn new_lab(m: &Model, pack: &Path, role: Role, read_low: bool) -> Result<Lab> {
    let low = if read_low {
        fs::read(pack.join("low.bin"))?
    } else {
        Vec::new()
    };
    Ok(Lab {
        role,
        cfg: m.cfg.clone(),
        experts: m.cfg.experts,
        low,
        rec: m.store.low_rec,
        order: None,
        step: AtomicUsize::new(0),
        fixed: None,
        st: Mutex::new(LabState::default()),
        t0: Instant::now(),
        calib_k: 0,
    })
}

fn engine_opts(a: &Args, mode: Precision) -> Result<RunOpts> {
    Ok(RunOpts {
        decode: mode,
        prefill_full: false,
        refine_top: a.n("refine-top", 2usize)?,
        budget_bytes: (a.n("budget-mb", 25.0f64)? * 1e6) as usize,
        refine_rank: tidal_core::model::RefineRank::Gate,
        ..Default::default()
    })
}

/// Teacher-forced decode of passages; `f(step, logits, target)` sees every step's logits.
fn decode_passages(
    m: &Model,
    lab: &Arc<Lab>,
    opts: &RunOpts,
    ps: &[Vec<u32>],
    mut f: impl FnMut(usize, &[f32], u32),
) {
    let mut step = 0;
    for p in ps {
        let mut sess = m.new_session(KvMode::Q4);
        for i in 0..p.len() - 1 {
            lab.step.store(step, Relaxed);
            let lg = m.forward(&mut sess, &[p[i]], opts, false);
            f(step, &lg, p[i + 1]);
            step += 1;
        }
    }
}

fn eval_passages(a: &Args, _m: &Model, pack: &Path) -> Result<Vec<Vec<u32>>> {
    let ids = tokens(pack, Path::new(&a.req("text")?), a.n("skip-chars", 0usize)?)?;
    Ok(passages(
        &ids,
        a.n("passages", 8usize)?,
        a.n("len", 193usize)?,
    ))
}

// ------------------------------------------------------------------ trace

fn cmd_trace(a: &Args) -> Result<()> {
    let (m, pack) = load(a, a.n("cache-mb", 200.0)?)?;
    let lab = Arc::new(new_lab(&m, &pack, Role::Trace, false)?);
    let mut opts = engine_opts(a, Precision::Tidal)?;
    opts.hook = Some(Hook(lab.clone()));
    let ps = eval_passages(a, &m, &pack)?;
    let b0 = m.store.stats.bytes_read.load(Relaxed);
    decode_passages(&m, &lab, &opts, &ps, |_, _, _| {});
    let st = lab.st.lock().unwrap();
    let mut w = out_writer(a)?;
    for s in 0..st.times.len() {
        writeln!(
            w,
            "{}",
            serde_json::json!({"step": s, "t": st.times[s], "routes": st.routes[s],
                "pred": st.preds[s], "state": st.states[s]})
        )?;
    }
    eprintln!(
        "trace: {} steps, {:.1} MB read",
        st.times.len(),
        (m.store.stats.bytes_read.load(Relaxed) - b0) as f64 / 1e6
    );
    Ok(())
}

// ------------------------------------------------------------------ calib

fn cmd_calib(a: &Args) -> Result<()> {
    let (m, pack) = load(a, 2000.0)?;
    let mut lab = new_lab(&m, &pack, Role::Record, true)?;
    lab.calib_k = a.n("per-expert", 24usize)?;
    let lab = Arc::new(lab);
    let mut opts = engine_opts(a, Precision::Full)?;
    opts.hook = Some(Hook(lab.clone()));
    let ids = tokens(&pack, Path::new(&a.req("text")?), 0)?;
    let ps = passages(&ids, a.n("passages", 8usize)?, a.n("len", 129usize)?);
    decode_passages(&m, &lab, &opts, &ps, |_, _, _| {});
    let calib = std::mem::take(&mut lab.st.lock().unwrap().calib);
    let cfg = &m.cfg;
    let (h, inter, ex) = (cfg.hidden, cfg.inter, cfg.experts);
    let (bo, lo) = PackMeta::expert_offsets(cfg);
    let keys = cfg.layers * ex;
    let covered = calib.len();
    let scores: Vec<Vec<f64>> = (0..keys)
        .into_par_iter()
        .map(|k| {
            let (l, e) = (k / ex, k % ex);
            let xs = match calib.get(&(k as u32)) {
                Some(v) if !v.is_empty() => v,
                _ => return Vec::new(),
            };
            let base = m.store.base(l, e);
            let low = lab.low(k);
            let deq = |bofs: usize, lofs: usize, rows: usize, cols: usize, full: bool| {
                let (bpr, lpr) = ((cols / G) * BASE_GROUP, (cols / G) * LOW_GROUP);
                let mut w = vec![0f32; rows * cols];
                for r in 0..rows {
                    quant::dequant_row_nested(
                        &base[bofs + r * bpr..bofs + (r + 1) * bpr],
                        if full {
                            Some(&low[lofs + r * lpr..lofs + (r + 1) * lpr])
                        } else {
                            None
                        },
                        &mut w[r * cols..(r + 1) * cols],
                    );
                }
                w
            };
            let (gf, gb) = (
                deq(bo[0], lo[0], inter, h, true),
                deq(bo[0], lo[0], inter, h, false),
            );
            let (uf, ub) = (
                deq(bo[1], lo[1], inter, h, true),
                deq(bo[1], lo[1], inter, h, false),
            );
            let (df, db) = (
                deq(bo[2], lo[2], h, inter, true),
                deq(bo[2], lo[2], h, inter, false),
            );
            // column stats of down: |Wf_j|^2, <Wf_j, Wb_j>, |Wb_j|^2
            let mut sff = vec![0f64; inter];
            let mut sfb = vec![0f64; inter];
            let mut sbb = vec![0f64; inter];
            for r in 0..h {
                for j in 0..inter {
                    let (f, b) = (df[r * inter + j] as f64, db[r * inter + j] as f64);
                    sff[j] += f * f;
                    sfb[j] += f * b;
                    sbb[j] += b * b;
                }
            }
            let dot = |w: &[f32], j: usize, x: &[f32]| -> f64 {
                w[j * h..(j + 1) * h]
                    .iter()
                    .zip(x)
                    .map(|(a, b)| (*a * *b) as f64)
                    .sum()
            };
            let silu = |v: f64| v / (1.0 + (-v).exp());
            let mut score = vec![0f64; inter];
            for x in xs {
                for j in 0..inter {
                    let af = silu(dot(&gf, j, x)) * dot(&uf, j, x);
                    let ab = silu(dot(&gb, j, x)) * dot(&ub, j, x);
                    score[j] += af * af * sff[j] - 2.0 * af * ab * sfb[j] + ab * ab * sbb[j];
                }
            }
            score
        })
        .collect();
    // channel order: every channel by its own score. group order: the model's native 64-channel
    // groups by summed score, channels inside a group in native order (no permutation needed)
    let group = a.s("group", "off") == "on";
    let orders: Vec<Vec<u16>> = scores
        .iter()
        .map(|score| {
            if score.is_empty() {
                return (0..inter as u16).collect();
            }
            if group {
                let gs: Vec<f64> = (0..inter / G)
                    .map(|g| score[g * G..(g + 1) * G].iter().sum())
                    .collect();
                let mut gi: Vec<usize> = (0..inter / G).collect();
                gi.sort_by(|&p, &q| gs[q].total_cmp(&gs[p]));
                gi.iter()
                    .flat_map(|&g| (g * G..(g + 1) * G).map(|j| j as u16))
                    .collect()
            } else {
                let mut idx: Vec<u16> = (0..inter as u16).collect();
                idx.sort_by(|&p, &q| score[q as usize].total_cmp(&score[p as usize]));
                idx
            }
        })
        .collect();
    let mut bytes = Vec::with_capacity(keys * inter * 2);
    for o in &orders {
        for &j in o {
            bytes.extend_from_slice(&j.to_le_bytes());
        }
    }
    fs::write(a.req("out")?, bytes)?;
    if let Some(p) = a.0.get("scores-out") {
        fs::write(p, serde_json::to_vec(&scores)?)?;
    }
    eprintln!("calib: {covered}/{keys} experts seen; order written");
    Ok(())
}

fn read_order(path: &str, keys: usize, inter: usize) -> Result<Vec<Vec<u16>>> {
    let b = fs::read(path)?;
    if b.len() != keys * inter * 2 {
        bail!("{path}: wrong size");
    }
    Ok((0..keys)
        .map(|k| {
            (0..inter)
                .map(|j| u16::from_le_bytes([b[(k * inter + j) * 2], b[(k * inter + j) * 2 + 1]]))
                .collect()
        })
        .collect())
}

// ------------------------------------------------------------------ ref

fn cmd_ref(a: &Args) -> Result<()> {
    let (m, pack) = load(a, 2000.0)?;
    let lab = Arc::new(new_lab(&m, &pack, Role::Record, false)?);
    let mut opts = engine_opts(a, Precision::Full)?;
    opts.hook = Some(Hook(lab.clone()));
    let ps = eval_passages(a, &m, &pack)?;
    let dir = PathBuf::from(a.req("out-dir")?);
    fs::create_dir_all(&dir)?;
    let mut lf = std::io::BufWriter::new(fs::File::create(dir.join("logp.f32"))?);
    let mut nll = 0f64;
    let mut cnt = 0usize;
    decode_passages(&m, &lab, &opts, &ps, |_, lg, t| {
        let lp = logsoftmax(lg);
        nll -= lp[t as usize] as f64;
        cnt += 1;
        for v in &lp {
            lf.write_all(&v.to_le_bytes()).unwrap();
        }
    });
    lf.flush()?;
    let st = lab.st.lock().unwrap();
    fs::write(dir.join("routes.json"), serde_json::to_vec(&st.routes)?)?;
    println!(
        "{}",
        serde_json::json!({"ref": "full", "steps": cnt, "ppl": (nll / cnt as f64).exp()})
    );
    Ok(())
}

// ------------------------------------------------------------------ eval

fn read_deltas(path: &str, layers: usize) -> Result<Vec<Vec<f64>>> {
    let txt = fs::read_to_string(path)?;
    let mut times: Vec<Vec<f64>> = Vec::new();
    for line in txt.lines() {
        let v: serde_json::Value = serde_json::from_str(line)?;
        times.push(
            v["t"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect(),
        );
    }
    // drop the first step of each passage boundary jump by clamping to the 99th percentile
    let mut d: Vec<Vec<f64>> = Vec::new();
    for s in 1..times.len() {
        let mut row = vec![0f64; layers];
        row[0] = times[s][0] - times[s - 1][layers - 1];
        for l in 1..layers {
            row[l] = times[s][l] - times[s][l - 1];
        }
        d.push(row);
    }
    let mut all0: Vec<f64> = d.iter().map(|r| r[0]).collect();
    all0.sort_by(|x, y| x.total_cmp(y));
    let cap = all0[(all0.len() - 1) * 99 / 100];
    for r in d.iter_mut() {
        r[0] = r[0].min(cap);
    }
    Ok(d)
}

fn parse_pol(s: &str) -> Result<Pol> {
    Ok(match s {
        "none" => Pol::None,
        "whole" => Pol::Whole,
        "chunked" => Pol::Chunked,
        o => match o.strip_prefix("bundles:").and_then(|n| n.parse().ok()) {
            Some(k) => Pol::Bundles(k),
            None => bail!("--policy {o}"),
        },
    })
}

fn cmd_eval(a: &Args) -> Result<()> {
    let (m, pack) = load(a, 1.0)?;
    let cfg = m.cfg.clone();
    let mut lab = new_lab(&m, &pack, Role::Policy, true)?;
    let keys = cfg.layers * cfg.experts;
    let order_s = a.s("order", "native");
    if order_s != "native" {
        lab.order = Some(read_order(&order_s, keys, cfg.inter)?);
    }
    let ref_dir = PathBuf::from(a.req("ref-dir")?);
    let routing = a.s("routing", "fixed");
    if routing == "fixed" {
        lab.fixed = Some(serde_json::from_slice(&fs::read(
            ref_dir.join("routes.json"),
        )?)?);
    }
    let pol = parse_pol(&a.s("policy", "whole"))?;
    let nb = cfg.inter / G;
    let bundle_bytes = quant::low_bytes(2 * G, cfg.hidden) + quant::low_bytes(cfg.hidden, G);
    let servers: usize = a.n("dev-servers", 1)?;
    lab.st.lock().unwrap().sim = Some(Sim {
        pol,
        nb,
        bundle_bytes,
        now: 0.0,
        dev: Dev {
            o: a.n("dev-overhead-us", 100.0f64)? * 1e-6,
            bw: a.n("dev-mbps", 1000.0f64)? * 1e6,
            free: vec![0.0; servers],
            jitter: a.n("jitter", 0.0)?,
            rng: Rng(a.n("seed", 1u64)? * 0x9E3779B97F4A7C15 | 1),
        },
        inflight: Vec::new(),
        pending: HashMap::new(),
        cache: HashMap::new(),
        clock: 0,
        used: 0,
        cap: (a.n("cache-mb", 200.0f64)? * 1e6) as usize,
        budget: (a.n("budget-mb", 25.0f64)? * 1e6) as usize,
        budget_left: 0,
        refine_top: a.n("refine-top", 1usize)?,
        deltas: read_deltas(&a.req("trace")?, cfg.layers)?,
        scale: a.n("deadline-scale", 1.0)?,
        bytes_read: 0,
        cand_uses: 0,
        cand_bundles: 0,
        cand_full: 0,
        cand_none: 0,
    });
    if let Some(r) = a.0.get("replay") {
        lab.st.lock().unwrap().replay = Some(serde_json::from_slice(&fs::read(r)?)?);
    }
    let lab = Arc::new(lab);
    let mut opts = engine_opts(a, Precision::Base)?;
    opts.hook = Some(Hook(lab.clone()));
    let ps = eval_passages(a, &m, &pack)?;
    let warm: usize = a.n("warm", 32usize)?;
    let gen: usize = a.n("gen", 0usize)?;
    if gen > 0 {
        // free-running greedy generation from each passage's first `warm` tokens
        if routing == "fixed" {
            bail!("--gen needs --routing normal");
        }
        let mut outs: Vec<Vec<u32>> = Vec::new();
        let mut step = 0;
        for p in &ps {
            let mut sess = m.new_session(KvMode::Q4);
            let mut lg = Vec::new();
            for &t in &p[..warm] {
                lab.step.store(step, Relaxed);
                lg = m.forward(&mut sess, &[t], &opts, false);
                step += 1;
            }
            let mut o = Vec::new();
            for _ in 0..gen {
                let t = argmax(&lg) as u32;
                o.push(t);
                lab.step.store(step, Relaxed);
                lg = m.forward(&mut sess, &[t], &opts, false);
                step += 1;
            }
            outs.push(o);
        }
        let st = lab.st.lock().unwrap();
        let sim = st.sim.as_ref().unwrap();
        println!(
            "{}",
            serde_json::json!({"policy": a.s("policy", "whole"), "gen": gen,
            "jitter": sim.dev.jitter, "seed": a.n("seed", 1u64)?, "replay": a.0.contains_key("replay"),
            "ssd_mb_per_tok": sim.bytes_read as f64 / 1e6 / step.max(1) as f64})
        );
        fs::write(a.req("gen-out")?, serde_json::to_vec(&outs)?)?;
        if let Some(p) = a.0.get("log") {
            fs::write(p, serde_json::to_vec(&st.log)?)?;
        }
        return Ok(());
    }
    let vocab = cfg.vocab;
    let reff = fs::File::open(ref_dir.join("logp.f32"))?;
    let refmap = unsafe { memmap2::Mmap::map(&reff)? };
    let refv: &[f32] =
        unsafe { std::slice::from_raw_parts(refmap.as_ptr() as *const f32, refmap.len() / 4) };
    let (mut nll, mut kl, mut agree, mut cnt) = (0f64, 0f64, 0usize, 0usize);
    let mut per_step: Vec<(f32, f32)> = Vec::new();
    let mut pos = 0usize;
    let t0 = Instant::now();
    let plen = ps[0].len() - 1;
    decode_passages(&m, &lab, &opts, &ps, |s, lg, t| {
        let lp = logsoftmax(lg);
        let r = &refv[s * vocab..(s + 1) * vocab];
        let k: f64 = r
            .iter()
            .zip(&lp)
            .map(|(&p, &q)| (p.exp() as f64) * (p - q) as f64)
            .sum();
        per_step.push((lp[t as usize], k as f32));
        if pos % plen >= warm {
            nll -= lp[t as usize] as f64;
            kl += k;
            agree += (argmax(&lp) == argmax(r)) as usize;
            cnt += 1;
        }
        pos += 1;
    });
    let st = lab.st.lock().unwrap();
    let sim = st.sim.as_ref().unwrap();
    let steps = per_step.len();
    let res = serde_json::json!({
        "policy": a.s("policy", "whole"), "order": order_s, "routing": routing,
        "refine_top": sim.refine_top, "cache_mb": sim.cap as f64 / 1e6,
        "dev_overhead_us": sim.dev.o * 1e6, "dev_mbps": sim.dev.bw / 1e6, "dev_servers": servers,
        "deadline_scale": sim.scale, "jitter": sim.dev.jitter, "seed": a.n("seed", 1u64)?,
        "replay": a.0.contains_key("replay"),
        "scored": cnt, "ppl": (nll / cnt.max(1) as f64).exp(), "kl": kl / cnt.max(1) as f64,
        "top1_vs_ref": agree as f64 / cnt.max(1) as f64,
        "ssd_mb_per_tok": sim.bytes_read as f64 / 1e6 / steps.max(1) as f64,
        "cand_bundle_frac": sim.cand_bundles as f64 / (sim.cand_uses.max(1) * nb as u64) as f64,
        "cand_full_frac": sim.cand_full as f64 / sim.cand_uses.max(1) as f64,
        "cand_none_frac": sim.cand_none as f64 / sim.cand_uses.max(1) as f64,
        "seconds": t0.elapsed().as_secs_f64(),
    });
    println!("{res}");
    if let Some(p) = a.0.get("log") {
        fs::write(p, serde_json::to_vec(&st.log)?)?;
    }
    if let Some(p) = a.0.get("steps-out") {
        fs::write(p, serde_json::to_vec(&per_step)?)?;
    }
    Ok(())
}

/// Self-check: the bundle path with every bundle refined must match the exact 4-bit expert, and
/// with one bundle it must sit between base and exact (closer to exact on those channels).
fn cmd_check(a: &Args) -> Result<()> {
    let (m, pack) = load(a, 1.0)?;
    let mut lab = new_lab(&m, &pack, Role::Policy, true)?;
    if let Some(o) = a.0.get("order") {
        lab.order = Some(read_order(o, m.cfg.layers * m.cfg.experts, m.cfg.inter)?);
    }
    let h = m.cfg.hidden;
    let nb = m.cfg.inter / G;
    let mut rng = Rng(7);
    let rel = |p: &[f32], q: &[f32]| -> f64 {
        let num: f64 = p.iter().zip(q).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let den: f64 = q.iter().map(|b| (*b as f64).powi(2)).sum();
        (num / den).sqrt()
    };
    let mut worst = 0f64;
    for t in 0..8 {
        let (l, e) = (t * 2 % m.cfg.layers, (t * 13) % m.cfg.experts);
        let x: Vec<f32> = (0..h).map(|_| rng.normal() as f32).collect();
        let full = lab.ffn_mask(&m, l, e, ((1u64 << nb) - 1) as u32, &x);
        let base = lab.ffn_mask(&m, l, e, 0, &x);
        let gen = lab.ffn_partial(&m, l, e, ((1u64 << nb) - 1) as u32, &x);
        let half = lab.ffn_partial(&m, l, e, ((1u64 << (nb / 2)) - 1) as u32, &x);
        let (eg, eb, eh) = (rel(&gen, &full), rel(&base, &full), rel(&half, &full));
        println!(
            "{}",
            serde_json::json!({"l": l, "e": e, "all_bundles_vs_full": eg, "base_vs_full": eb, "half_vs_full": eh})
        );
        worst = worst.max(eg / eb);
        assert!(
            eh < eb,
            "half the bundles should be closer to exact than base"
        );
    }
    assert!(
        worst < 0.05,
        "bundle path with every bundle differs from exact: {worst}"
    );
    println!(
        "check ok: all-bundle error is at most {:.3} of base error",
        worst
    );
    Ok(())
}

fn main() -> Result<()> {
    let a = Args::parse()?;
    if let Some(t) = a.0.get("threads") {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t.parse()?)
            .build_global()?;
    }
    match a.1.as_str() {
        "iobench" => cmd_iobench(&a),
        "trace" => cmd_trace(&a),
        "calib" => cmd_calib(&a),
        "ref" => cmd_ref(&a),
        "eval" => cmd_eval(&a),
        "check" => cmd_check(&a),
        o => bail!("unknown subcommand {o}"),
    }
}
