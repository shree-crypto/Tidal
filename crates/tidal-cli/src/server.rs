// SPDX-License-Identifier: AGPL-3.0-only
//! `tidal serve`: a local HTTP server on the engine.
//!
//! One engine thread owns the model and a fixed number of session slots (a
//! [`sched::Engine`]). Connection threads parse requests, tokenize, and put jobs on a bounded
//! queue; the engine admits a job into a free slot, prefills it on its own, then decodes every
//! running job together with [`Model::forward_batch`] (continuous batching, as in llama.cpp's
//! server and vLLM). Each job streams its tokens back over its own channel. A job ends at an
//! end-of-sequence token, a stop string, its token limit, the context limit, its deadline, or
//! when its client disconnects; its slot is then reset, so no state carries over between
//! requests.
//!
//! A request may name a `session_id`. When its job ends, the slot is parked instead of reset:
//! the engine pauses it with [`sched::Engine::pause`], which writes its KV cache to SSD and lends
//! the RAM to the expert cache (the agent is waiting on a tool or on its user). The next request
//! with that id resumes the slot, keeps the KV for the longest common prefix with its prompt
//! and prefills only the rest. A request with an `Idempotency-Key` header is recorded; a retry
//! with the same key gets the recorded reply instead of running again, and a client that drops
//! such a request does not cancel it. So an agent that retries after a dropped connection sees
//! the same tool calls, with the same ids, and runs each tool once.
//!
//! The native endpoint follows llama.cpp's server (`POST /completion` with `prompt`,
//! `n_predict`, `stream`; `GET /health`), so its clients work unchanged. `POST
//! /v1/chat/completions` and `GET /v1/models` follow OpenAI's API (see [`chat`]).

mod chat;

use crate::http::{self, Request};
use crate::{default_spill_dir, kv_mode, load_model, run_opts, tokenizer, Args};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::{IpAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tidal_core::kv::KvMode;
use tidal_core::model::{argmax, Model, RunOpts, Session};
use tidal_core::sched;
use tidal_core::spec::Guesser;
use tokenizers::Tokenizer;

/// Sampling and stopping for one job.
#[derive(Clone, Debug)]
pub struct GenParams {
    pub max_tokens: usize,
    /// 0: greedy.
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    /// Stop strings; the text up to the first one is returned.
    pub stop: Vec<String>,
    /// Keep going past end-of-sequence tokens (llama.cpp's `ignore_eos`).
    pub ignore_eos: bool,
}

/// A request for the engine.
pub struct Job {
    pub prompt: Vec<u32>,
    pub params: GenParams,
    pub received: Instant,
    pub deadline: Instant,
    /// Set by the connection when the client goes away.
    pub cancel: Arc<AtomicBool>,
    pub tx: mpsc::Sender<Event>,
    /// Keep the slot's KV for the next request with this id.
    pub session: Option<String>,
    /// Given this job's reply, how the session's next prompt is expected to begin.
    pub next: Option<Next>,
}

/// See [`Job::next`].
pub type Next = Box<dyn FnOnce(&str) -> Vec<u32> + Send>;

/// Requests to the engine besides jobs.
pub enum Control {
    /// Forget a parked session; answers whether there was one.
    Drop(String, mpsc::Sender<bool>),
}

/// What the engine sends back for a job.
pub enum Event {
    /// New text, and the tokens it came from (text can lag tokens by a partial character or a
    /// held-back stop-string prefix).
    Delta {
        text: String,
        ids: Vec<u32>,
    },
    Done(Summary),
    /// The job never ran.
    Error {
        code: u16,
        msg: String,
    },
}

/// How a job ended.
#[derive(Clone, Debug, Default)]
pub struct Summary {
    /// `stop` (end-of-sequence token or stop string), `length` (token or context limit),
    /// `deadline`, `cancelled` or `disconnected`.
    pub finish: &'static str,
    pub prompt_tokens: usize,
    /// Prompt tokens whose KV came from the session instead of a prefill.
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    /// The whole generated text.
    pub text: String,
    pub queue_ms: f64,
    pub prompt_ms: f64,
    pub gen_ms: f64,
}

/// Counters shared between the engine and the connections, shown by `GET /health`.
#[derive(Default)]
pub struct Status {
    pub ready: AtomicBool,
    pub slots: AtomicUsize,
    pub busy: AtomicUsize,
    pub queued: AtomicUsize,
    pub connections: AtomicUsize,
    pub completed: AtomicU64,
    pub cancelled: AtomicU64,
    pub expired: AtomicU64,
    pub rejected: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub generated_tokens: AtomicU64,
    /// sessions parked (KV kept, on SSD with lending) for their next request
    pub parked: AtomicUsize,
    pub resumed: AtomicU64,
    pub cached_tokens: AtomicU64,
    /// parked sessions dropped for room, by age, or on request
    pub evicted: AtomicU64,
    pub spill_bytes: AtomicU64,
    pub restore_bytes: AtomicU64,
    /// refinement cache capacity now (grows while sessions are parked)
    pub cache_bytes: AtomicU64,
}

/// What every connection thread shares.
struct Shared {
    tk: Arc<Tokenizer>,
    jobs: SyncSender<Job>,
    st: Arc<Status>,
    ctx: usize,
    vocab: usize,
    family: String,
    max_deadline: Duration,
    default_max_tokens: usize,
    /// share of the context a trimmed conversation keeps (0: a full context is an error)
    trim_to: f64,
    /// get a session's next prompt ready while its client runs a tool (`--ahead`)
    ahead: bool,
    /// the pack's chat template, for `/v1/chat/completions`
    chat: Option<Arc<chat::Template>>,
    /// the model id reported by the OpenAI endpoints
    model_name: String,
    control: mpsc::Sender<Control>,
    /// cancel flags of running requests, by session id
    running: Mutex<HashMap<String, Arc<AtomicBool>>>,
    idem: Idem,
}

/// Recorded replies by idempotency key.
#[derive(Default)]
struct Idem {
    map: Mutex<HashMap<String, IdemEntry>>,
    done: Condvar,
}

struct IdemEntry {
    /// hash of the request path and body: a key may only be reused for the same request
    hash: u64,
    rec: Option<http::Recording>,
    at: Instant,
}

/// How long recorded replies are kept, and how many.
const IDEM_TTL: Duration = Duration::from_secs(600);
const IDEM_MAX: usize = 1024;

/// `tidal serve`: load the model, bind, and serve until killed.
pub fn cmd_serve(a: &Args) -> Result<()> {
    let host: IpAddr = a
        .s("host", "127.0.0.1")
        .parse()
        .context("--host must be an IP address")?;
    // shortcut: no authentication or TLS, so only loopback; put a proxy in front for more
    anyhow::ensure!(
        host.is_loopback(),
        "--host {host}: the server has no authentication, so it binds to loopback only"
    );
    let port: u16 = a.n("port", 8080)?;
    let slots: usize = a.n("slots", 4)?;
    let queue: usize = a.n("queue", 16)?;
    let ctx: usize = a.n("ctx", 4096)?;
    let draft: usize = a.n("draft", 0)?;
    anyhow::ensure!(slots > 0 && ctx > 1, "--slots and --ctx must be positive");
    let opts = run_opts(a)?;
    let kv = kv_mode(a)?;
    let pack = PathBuf::from(a.req("pack")?);
    let tk = Arc::new(tokenizer(&pack)?);
    let chat = chat::Template::load(&pack, a.get("chat-template"))?;
    if chat.is_none() {
        eprintln!("note: the pack has no chat template, so /v1/chat/completions needs --chat-template FILE");
    }
    let model_name = a.s(
        "alias",
        &pack
            .canonicalize()
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "tidal".into()),
    );
    let st = Arc::new(Status::default());
    st.slots.store(slots, Relaxed);
    let (jobs, rx) = mpsc::sync_channel::<Job>(queue);
    let (control, crx) = mpsc::channel::<Control>();
    let park_ttl = Duration::from_secs_f64(a.n("park-ttl-s", 600.0f64)?);
    let trim_to: f64 = a.n("trim-to", 0.0f64)?;
    anyhow::ensure!((0.0..1.0).contains(&trim_to), "--trim-to must be in 0..1");
    let restore_slots: usize = if a.on("restore", false) {
        a.n("restore-slots", 256usize)?
    } else {
        0
    };
    // the engine thread owns the model from here on
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(usize, String)>>();
    let mut eng_cfg = EngineCfg {
        slots,
        ctx,
        kv,
        mem_gb: a.n("mem-gb", 0.0)?,
        reserve: (a.n("reserve-mb", 300.0f64)? * 1e6) as usize,
        cache_mb: a.n("cache-mb", 1024.0f64)?,
        lending: a.on("lending", true),
        guard: a.n("guard", 0.25f64)?,
        spill: PathBuf::from(a.s("spill-dir", &default_spill_dir().display().to_string())),
    };
    let m = load_model(a)?;
    let ctx = m.gpu_ctx().map_or(ctx, |gpu| ctx.min(gpu));
    eng_cfg.ctx = ctx;
    let (st2, tk2) = (st.clone(), tk.clone());
    std::thread::Builder::new()
        .name("tidal-engine".into())
        .spawn(move || match build_engine(m, &eng_cfg) {
            Ok(mut eng) => {
                eng.restore_slots = restore_slots;
                let info = (eng.model.cfg.vocab, eng.model.cfg.family.clone());
                // ready before the main thread hears of it, so /health never says "loading" after
                // the address is printed
                st2.ready.store(true, Relaxed);
                ready_tx.send(Ok(info)).ok();
                let lim = Limits {
                    kv,
                    ctx,
                    draft,
                    park_ttl,
                };
                run_engine(eng, &tk2, &opts, &lim, rx, crx, &st2);
            }
            Err(e) => {
                ready_tx.send(Err(e)).ok();
            }
        })?;
    let (vocab, family) = ready_rx.recv().context("engine thread died")??;
    let listener =
        TcpListener::bind((host, port)).with_context(|| format!("bind {host}:{port}"))?;
    eprintln!(
        "listening on http://{} ({slots} slots, queue {queue}, context {ctx})",
        listener.local_addr()?
    );
    let sh = Arc::new(Shared {
        tk,
        jobs,
        st,
        ctx,
        vocab,
        family,
        max_deadline: Duration::from_secs_f64(a.n("deadline-s", 600.0f64)?),
        default_max_tokens: a.n("max-tokens", 512usize)?,
        trim_to,
        ahead: a.on("ahead", true),
        chat: chat.map(Arc::new),
        model_name,
        control,
        running: Mutex::new(HashMap::new()),
        idem: Idem::default(),
    });
    let max_conns = slots + queue + 16;
    for conn in listener.incoming() {
        let Ok(s) = conn else { continue };
        let sh = sh.clone();
        if sh.st.connections.fetch_add(1, Relaxed) >= max_conns {
            sh.st.connections.fetch_sub(1, Relaxed);
            http::error(&s, 503, "too many connections").ok();
            continue;
        }
        std::thread::spawn(move || {
            s.set_read_timeout(Some(Duration::from_secs(30))).ok();
            s.set_nodelay(true).ok();
            handle(&s, &sh);
            sh.st.connections.fetch_sub(1, Relaxed);
        });
    }
    Ok(())
}

struct EngineCfg {
    slots: usize,
    ctx: usize,
    kv: KvMode,
    mem_gb: f64,
    reserve: usize,
    cache_mb: f64,
    lending: bool,
    guard: f64,
    spill: PathBuf,
}

fn build_engine(m: Model, c: &EngineCfg) -> Result<sched::Engine> {
    // same RAM budget rule as `tidal bench`: --mem-gb, or room for --cache-mb with all slots busy
    let budget = if c.mem_gb > 0.0 {
        (c.mem_gb * 1e9) as usize
    } else {
        let kvb = c.slots * c.ctx * m.new_session(c.kv).kv.bytes_per_token();
        m.dense_bytes() + m.store.base_bytes_total() + c.reserve + kvb + (c.cache_mb * 1e6) as usize
    };
    sched::Engine::new(
        m,
        c.slots,
        c.kv,
        c.ctx,
        budget,
        c.reserve,
        c.lending,
        c.guard,
        c.spill.clone(),
    )
}

fn handle(s: &TcpStream, sh: &Shared) {
    let req = match http::read_request(s) {
        Ok(r) => r,
        Err(Some(http::BadRequest(code, msg))) => {
            http::error(s, code, &msg).ok();
            return;
        }
        Err(None) => return,
    };
    let m = req.method.as_str();
    if let Some(rest) = req.path.strip_prefix("/v1/sessions/") {
        sessions(s, sh, m, rest).ok();
        return;
    }
    let r = match (m, req.path.as_str()) {
        ("GET", "/health") => http::json(s, 200, &health(sh)),
        ("POST", "/completion") | ("POST", "/completions") => {
            keyed(s, sh, &req, |out| completion(out, sh, &req));
            Ok(())
        }
        ("POST", "/v1/chat/completions") => {
            keyed(s, sh, &req, |out| chat::chat(out, sh, &req));
            Ok(())
        }
        ("GET", "/v1/models") => chat::models(s, sh),
        (_, "/health" | "/completion" | "/completions" | "/v1/chat/completions" | "/v1/models") => {
            http::error(s, 405, "method not allowed")
        }
        _ => http::error(s, 404, &format!("no route {} {}", req.method, req.path)),
    };
    r.ok();
}

/// `POST /v1/sessions/{id}/cancel` stops the session's running request (it ends with
/// `cancelled`); `DELETE /v1/sessions/{id}` forgets a parked session.
fn sessions(s: &TcpStream, sh: &Shared, method: &str, rest: &str) -> std::io::Result<()> {
    match (method, rest.strip_suffix("/cancel")) {
        ("POST", Some(id)) => match sh.running.lock().unwrap().get(id) {
            Some(c) => {
                c.store(true, Relaxed);
                http::json(s, 200, &json!({"id": id, "cancelled": true}))
            }
            None => http::error(s, 404, "no running request for that session"),
        },
        ("DELETE", None) if !rest.is_empty() && !rest.contains('/') => {
            let (tx, rx) = mpsc::channel();
            sh.control.send(Control::Drop(rest.to_string(), tx)).ok();
            match rx.recv_timeout(Duration::from_secs(10)) {
                Ok(true) => http::json(s, 200, &json!({"id": rest, "deleted": true})),
                Ok(false) => http::error(s, 404, "no parked session with that id"),
                Err(_) => http::error(s, 503, "the engine did not answer"),
            }
        }
        _ => http::error(
            s,
            404,
            "use POST /v1/sessions/{id}/cancel or DELETE /v1/sessions/{id}",
        ),
    }
}

fn body_hash(req: &Request) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    req.path.hash(&mut h);
    req.body.hash(&mut h);
    h.finish()
}

/// Run `f` for a request, honouring an `Idempotency-Key` header: the first request with a key
/// runs and its reply is recorded; a retry with the same key waits for that reply if needed and
/// gets it again; the same key on a different request is refused.
fn keyed(s: &TcpStream, sh: &Shared, req: &Request, f: impl FnOnce(&mut http::Out)) {
    let Some(key) = req.header("idempotency-key").map(String::from) else {
        f(&mut http::Out::new(s, false));
        return;
    };
    if key.is_empty() || key.len() > 256 {
        http::error(s, 400, "Idempotency-Key must be 1 to 256 characters").ok();
        return;
    }
    let hash = body_hash(req);
    let wait_until = Instant::now() + sh.max_deadline;
    let mut map = sh.idem.map.lock().unwrap();
    loop {
        let now = Instant::now();
        map.retain(|_, e| e.rec.is_none() || now - e.at < IDEM_TTL);
        match map.get(&key) {
            None => break,
            Some(e) if e.hash != hash => {
                drop(map);
                http::error(
                    s,
                    422,
                    "this Idempotency-Key was used for a different request",
                )
                .ok();
                return;
            }
            Some(IdemEntry { rec: Some(r), .. }) => {
                let r = r.clone();
                drop(map);
                http::replay(s, &r).ok();
                return;
            }
            // the first request is still running: wait for its reply
            Some(_) => {
                if now >= wait_until {
                    drop(map);
                    http::error(s, 504, "the first request with this key is still running").ok();
                    return;
                }
                map = sh
                    .idem
                    .done
                    .wait_timeout(map, Duration::from_millis(200))
                    .unwrap()
                    .0;
            }
        }
    }
    if map.len() >= IDEM_MAX {
        // drop the oldest recorded replies
        let mut done: Vec<(Instant, String)> = map
            .iter()
            .filter(|(_, e)| e.rec.is_some())
            .map(|(k, e)| (e.at, k.clone()))
            .collect();
        done.sort();
        for (_, k) in done.iter().take(map.len() + 1 - IDEM_MAX) {
            map.remove(k);
        }
    }
    map.insert(
        key.clone(),
        IdemEntry {
            hash,
            rec: None,
            at: Instant::now(),
        },
    );
    drop(map);
    let mut out = http::Out::new(s, true);
    f(&mut out);
    let mut map = sh.idem.map.lock().unwrap();
    match out.rec {
        // only finished replies are kept; after an error the next try runs again
        r @ (http::Recording::Json(200, _) | http::Recording::Events(_)) => {
            if let Some(e) = map.get_mut(&key) {
                e.rec = Some(r);
                e.at = Instant::now();
            }
        }
        _ => {
            map.remove(&key);
        }
    }
    drop(map);
    sh.idem.done.notify_all();
}

fn health(sh: &Shared) -> Value {
    let st = &sh.st;
    json!({
        "status": if st.ready.load(Relaxed) { "ok" } else { "loading" },
        "model": sh.family,
        "slots": st.slots.load(Relaxed),
        "slots_busy": st.busy.load(Relaxed),
        "queued": st.queued.load(Relaxed),
        "connections": st.connections.load(Relaxed),
        "completed": st.completed.load(Relaxed),
        "cancelled": st.cancelled.load(Relaxed),
        "expired": st.expired.load(Relaxed),
        "rejected": st.rejected.load(Relaxed),
        "prompt_tokens": st.prompt_tokens.load(Relaxed),
        "generated_tokens": st.generated_tokens.load(Relaxed),
        "sessions_parked": st.parked.load(Relaxed),
        "sessions_resumed": st.resumed.load(Relaxed),
        "sessions_evicted": st.evicted.load(Relaxed),
        "cached_tokens": st.cached_tokens.load(Relaxed),
        "kv_spill_bytes": st.spill_bytes.load(Relaxed),
        "kv_restore_bytes": st.restore_bytes.load(Relaxed),
        "expert_cache_bytes": st.cache_bytes.load(Relaxed),
    })
}

/// A request field read as a number, with a default.
fn num(v: &Value, keys: &[&str], d: f64) -> Result<f64, String> {
    for k in keys {
        match v.get(*k) {
            None | Some(Value::Null) => continue,
            Some(x) => return x.as_f64().ok_or(format!("{k} must be a number")),
        }
    }
    Ok(d)
}

/// Sampling fields shared by the native and OpenAI endpoints.
fn gen_params(sh: &Shared, b: &Value, temp: f64, max_keys: &[&str]) -> Result<GenParams, String> {
    let max_tokens = num(b, max_keys, sh.default_max_tokens as f64)?;
    if max_tokens < 1.0 {
        return Err("the token limit must be at least 1".into());
    }
    let stop = match b.get("stop") {
        None | Some(Value::Null) => vec![],
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| x.as_str().map(String::from).ok_or("stop must hold strings"))
            .collect::<Result<_, _>>()?,
        _ => return Err("stop must be a string or an array of strings".into()),
    };
    let stop: Vec<String> = stop.into_iter().filter(|s| !s.is_empty()).collect();
    let temperature = num(b, &["temperature"], temp)? as f32;
    let top_p = num(b, &["top_p"], 1.0)? as f32;
    if !(0.0..=100.0).contains(&temperature) || !(top_p > 0.0 && top_p <= 1.0) {
        return Err("temperature must be in 0..100 and top_p in (0, 1]".into());
    }
    let seed = match b.get("seed") {
        Some(v) if !v.is_null() => v.as_u64().ok_or("seed must be a non-negative integer")?,
        _ => std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1),
    };
    Ok(GenParams {
        max_tokens: max_tokens as usize,
        temperature,
        top_p,
        seed,
        stop,
        ignore_eos: b
            .get("ignore_eos")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    })
}

/// Tokens of a `prompt` field: a string, or an array of token ids.
fn prompt_ids(sh: &Shared, p: Option<&Value>) -> Result<Vec<u32>, String> {
    let ids = match p {
        Some(Value::String(t)) => sh
            .tk
            .encode(t.as_str(), false)
            .map_err(|e| format!("tokenizer: {e}"))?
            .get_ids()
            .to_vec(),
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| match x.as_u64() {
                Some(t) if (t as usize) < sh.vocab => Ok(t as u32),
                _ => Err(format!("token ids must be integers below {}", sh.vocab)),
            })
            .collect::<Result<_, _>>()?,
        _ => return Err("prompt must be a string or an array of token ids".into()),
    };
    check_len(sh, ids.len())?;
    Ok(ids)
}

fn check_len(sh: &Shared, n: usize) -> Result<(), String> {
    if n == 0 {
        return Err("the prompt is empty".into());
    }
    if n >= sh.ctx {
        return Err(format!(
            "the prompt has {n} tokens; the context is {} (start the server with a larger --ctx)",
            sh.ctx
        ));
    }
    Ok(())
}

fn parse_body(out: &mut http::Out, req: &Request) -> Option<Value> {
    match serde_json::from_slice::<Value>(&req.body) {
        Ok(v) if v.is_object() => Some(v),
        _ => {
            out.error(400, "the body must be a JSON object");
            None
        }
    }
}

/// A job ready to submit, and the receiving end of its events.
pub struct Pending {
    job: Job,
    rx: Receiver<Event>,
    cancel: Arc<AtomicBool>,
}

fn new_job(sh: &Shared, b: &Value, prompt: Vec<u32>, params: GenParams) -> Result<Pending, String> {
    let received = Instant::now();
    let dl = num(b, &["deadline_ms"], sh.max_deadline.as_secs_f64() * 1e3)?;
    if dl <= 0.0 {
        return Err("deadline_ms must be positive".into());
    }
    let deadline = received + Duration::from_secs_f64(dl / 1e3).min(sh.max_deadline);
    let session = match b.get("session_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(id)) if !id.is_empty() && id.len() <= 256 && !id.contains('/') => {
            Some(id.clone())
        }
        _ => return Err("session_id must be a string of 1 to 256 characters without '/'".into()),
    };
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    Ok(Pending {
        job: Job {
            prompt,
            params,
            received,
            deadline,
            cancel: cancel.clone(),
            tx,
            session,
            next: None,
        },
        rx,
        cancel,
    })
}

/// Queue a job and hand each of its events to `f`, which writes the reply and returns false
/// once the client has gone. A full queue answers 503. A client that leaves cancels its job,
/// unless the request is keyed: then the job runs on and its reply is recorded for a retry.
fn drive(
    out: &mut http::Out,
    sh: &Shared,
    p: Pending,
    mut f: impl FnMut(&mut http::Out, Event) -> bool,
) {
    let session = p.job.session.clone();
    if let Some(id) = &session {
        let mut run = sh.running.lock().unwrap();
        if run.contains_key(id) {
            drop(run);
            out.error(409, "this session already has a request running");
            return;
        }
        run.insert(id.clone(), p.cancel.clone());
    }
    let Pending { job, rx, cancel } = p;
    sh.st.queued.fetch_add(1, Relaxed);
    if let Err(e) = sh.jobs.try_send(job) {
        sh.st.queued.fetch_sub(1, Relaxed);
        sh.st.rejected.fetch_add(1, Relaxed);
        let msg = match e {
            TrySendError::Full(_) => "the request queue is full; retry shortly",
            TrySendError::Disconnected(_) => "the engine has stopped",
        };
        out.error(503, msg);
    } else {
        let unregister = || {
            if let Some(id) = &session {
                sh.running.lock().unwrap().remove(id);
            }
        };
        relay(out, rx, &cancel, &mut |out: &mut http::Out, ev| {
            // before the last event goes out, so the client's next turn is never refused as busy
            if !matches!(ev, Event::Delta { .. }) {
                unregister();
            }
            f(out, ev)
        });
    }
    if let Some(id) = &session {
        sh.running.lock().unwrap().remove(id);
    }
}

/// Wait for a job's events and hand each to `f`. While waiting, notice a client that has gone
/// away and cancel its job (keyed requests excepted).
fn relay(
    out: &mut http::Out,
    rx: Receiver<Event>,
    cancel: &AtomicBool,
    f: &mut impl FnMut(&mut http::Out, Event) -> bool,
) {
    loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(ev) => {
                let last = !matches!(ev, Event::Delta { .. });
                if !f(out, ev) && !out.keyed {
                    cancel.store(true, Relaxed);
                    return;
                }
                if last {
                    return;
                }
            }
            Err(RecvTimeoutError::Timeout) => {
                if !out.keyed && !http::client_alive(out.s) {
                    cancel.store(true, Relaxed);
                    return;
                }
            }
            Err(RecvTimeoutError::Disconnected) => {
                out.error(500, "the engine dropped the request");
                return;
            }
        }
    }
}

fn timings(sm: &Summary) -> Value {
    json!({
        "queue_ms": sm.queue_ms,
        "prompt_n": sm.prompt_tokens,
        "prompt_ms": sm.prompt_ms,
        "prompt_per_second": sm.prompt_tokens as f64 / (sm.prompt_ms / 1e3).max(1e-9),
        "predicted_n": sm.completion_tokens,
        "predicted_ms": sm.gen_ms,
        "predicted_per_second": sm.completion_tokens as f64 / (sm.gen_ms / 1e3).max(1e-9),
    })
}

fn final_fields(sm: &Summary) -> Value {
    json!({
        "stop": true,
        "stop_type": sm.finish,
        "tokens_predicted": sm.completion_tokens,
        "tokens_evaluated": sm.prompt_tokens,
        "tokens_cached": sm.cached_tokens,
        "timings": timings(sm),
    })
}

/// `POST /completion`, in llama.cpp's server format.
fn completion(out: &mut http::Out, sh: &Shared, req: &Request) {
    let Some(b) = parse_body(out, req) else {
        return;
    };
    let built = prompt_ids(sh, b.get("prompt")).and_then(|ids| {
        let n_prompt = ids.len();
        let mut p = gen_params(sh, &b, 0.0, &["n_predict", "max_tokens"])?;
        p.max_tokens = p.max_tokens.min(sh.ctx - n_prompt);
        new_job(sh, &b, ids, p)
    });
    let p = match built {
        Ok(p) => p,
        Err(m) => {
            out.error(400, &m);
            return;
        }
    };
    let stream = b.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut started = false;
    drive(out, sh, p, |out, ev| match ev {
        Event::Error { code, msg } => out.error(code, &msg),
        Event::Done(sm) if !stream => {
            let mut j = final_fields(&sm);
            j["content"] = sm.text.into();
            out.json(200, &j)
        }
        _ if !stream => true,
        ev => {
            if !started {
                started = true;
                out.start_events();
            }
            match ev {
                Event::Delta { text, ids } => {
                    out.event(&json!({"content": text, "tokens": ids, "stop": false}).to_string())
                }
                Event::Done(sm) => {
                    let mut j = final_fields(&sm);
                    j["content"] = "".into();
                    out.event(&j.to_string())
                }
                Event::Error { .. } => unreachable!(),
            }
        }
    });
}

// ---------------------------------------------------------------- engine thread

/// A job holding a slot.
struct Active {
    job: Job,
    slot: usize,
    /// logits for the next token
    logits: Vec<f32>,
    guess: Guesser,
    out: Vec<u32>,
    /// tokens not yet reported in a delta
    pending_ids: Vec<u32>,
    text: String,
    /// bytes of `text` already sent
    sent: usize,
    rng: u64,
    cached: usize,
    queue_ms: f64,
    prompt_ms: f64,
    t_gen: Instant,
}

/// Engine-wide settings for the slots.
struct Limits {
    kv: KvMode,
    ctx: usize,
    /// most tokens guessed per pass and job ([`tidal_core::spec`])
    draft: usize,
    /// a parked session older than this is dropped
    park_ttl: Duration,
}

/// What a slot holds.
enum Slot {
    Free,
    Busy,
    /// a session kept for its next request
    Parked {
        id: String,
        since: Instant,
        /// how its next prompt goes on after what the session holds: run while nothing else
        /// does, and only then paused
        todo: Vec<u32>,
    },
}

/// Tokens of a parked session's next prompt run at a time, between looks at the queue. A pass that
/// streams experts from the SSD reads most of them whatever its size, so it takes more tokens.
fn ahead_step(m: &Model) -> usize {
    let all = m.store.layers * m.store.experts * m.store.low_rec;
    if m.store.capacity() >= all {
        64
    } else {
        256
    }
}

/// Common tokens at the start of two lists.
fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Pause slot `i`'s session until its next request, or forget it if its KV cannot be written.
fn park(eng: &mut sched::Engine, slots: &mut [Slot], i: usize, kv: KvMode) {
    if eng.pause(i).is_err() {
        reset(eng, i, kv);
        slots[i] = Slot::Free;
    }
}

/// Drop agent `i`'s KV, so the next job starts clean and the RAM is free.
fn reset(eng: &mut sched::Engine, i: usize, kv: KvMode) {
    eng.discard(i);
    eng.agents[i].sess = eng.model.new_session(kv);
}

fn publish(eng: &sched::Engine, slots: &[Slot], st: &Status) {
    let parked = slots
        .iter()
        .filter(|s| matches!(s, Slot::Parked { todo, .. } if todo.is_empty()))
        .count();
    st.parked.store(parked, Relaxed);
    st.spill_bytes.store(eng.stats.spill_bytes, Relaxed);
    st.restore_bytes.store(eng.stats.restore_bytes, Relaxed);
    st.cache_bytes
        .store(eng.model.store.capacity() as u64, Relaxed);
}

/// Forget parked slot `i`: delete its KV snapshot and give the lent RAM back.
fn evict(eng: &mut sched::Engine, slots: &mut [Slot], i: usize, kv: KvMode, st: &Status) {
    reset(eng, i, kv);
    slots[i] = Slot::Free;
    st.evicted.fetch_add(1, Relaxed);
    publish(eng, slots, st);
}

fn run_engine(
    mut eng: sched::Engine,
    tk: &Tokenizer,
    opts: &RunOpts,
    lim: &Limits,
    rx: Receiver<Job>,
    control: Receiver<Control>,
    st: &Status,
) {
    let n = eng.agents.len();
    let eos = eng.model.cfg.eos.clone();
    let mut slots: Vec<Slot> = (0..n).map(|_| Slot::Free).collect();
    let mut act: Vec<Active> = Vec::new();
    publish(&eng, &slots, st);
    loop {
        // parked sessions past their age, and requests to drop one
        let now = Instant::now();
        for i in 0..n {
            if matches!(&slots[i], Slot::Parked { since, .. } if now - *since > lim.park_ttl) {
                evict(&mut eng, &mut slots, i, lim.kv, st);
            }
        }
        while let Ok(Control::Drop(id, reply)) = control.try_recv() {
            let i = slots
                .iter()
                .position(|s| matches!(s, Slot::Parked { id: p, .. } if *p == id));
            if let Some(i) = i {
                evict(&mut eng, &mut slots, i, lim.kv, st);
            }
            reply.send(i.is_some()).ok();
        }
        let ahead = |s: &Slot| matches!(s, Slot::Parked { todo, .. } if !todo.is_empty());
        // admit queued jobs while a slot is free or parked; wait only when nothing runs
        while slots.iter().any(|s| !matches!(s, Slot::Busy)) {
            let job = if act.is_empty() && !slots.iter().any(ahead) {
                match rx.recv_timeout(Duration::from_millis(200)) {
                    Ok(j) => j,
                    Err(RecvTimeoutError::Timeout) => break,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            } else {
                match rx.try_recv() {
                    Ok(j) => j,
                    Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
                }
            };
            st.queued.fetch_sub(1, Relaxed);
            // its own parked slot, else a free one, else the longest-parked one
            let own = job.session.as_ref().and_then(|id| {
                slots
                    .iter()
                    .position(|s| matches!(s, Slot::Parked { id: p, .. } if p == id))
            });
            let slot = own.unwrap_or_else(|| {
                slots
                    .iter()
                    .position(|s| matches!(s, Slot::Free))
                    .unwrap_or_else(|| {
                        let (i, _) = slots
                            .iter()
                            .enumerate()
                            .filter_map(|(i, s)| match s {
                                Slot::Parked { since, .. } => Some((i, *since)),
                                _ => None,
                            })
                            .min_by_key(|x| x.1)
                            .expect("a slot that is not busy");
                        evict(&mut eng, &mut slots, i, lim.kv, st);
                        i
                    })
            });
            if let Some(a) = start(&mut eng, job, slot, own.is_some(), lim, opts, st) {
                slots[slot] = Slot::Busy;
                act.push(a);
            }
            publish(&eng, &slots, st);
        }
        st.busy.store(act.len(), Relaxed);
        // sample one token for every running job, and retire the ones that are done
        let mut k = 0;
        while k < act.len() {
            let a = &mut act[k];
            let len = eng.agents[a.slot].sess.kv.len - a.guess.held();
            match a.step(tk, &eos, len, lim.ctx) {
                None => k += 1,
                Some(why) => {
                    let mut a = act.swap_remove(k);
                    let slot = a.slot;
                    eng.agents[slot].sess.rollback(len);
                    let keep = a.job.session.clone().filter(|_| {
                        // a cancelled job's client never saw the end of its output
                        !matches!(why, "cancelled" | "disconnected")
                    });
                    let next = a.job.next.take().map(|f| (f, a.text.clone()));
                    // before the reply ends, so a client that asks `/health` next sees it
                    st.busy.store(act.len(), Relaxed);
                    a.finish(why, st);
                    if let Some(id) = keep {
                        let sess = &mut eng.agents[slot].sess;
                        let mut todo = next.map_or(Vec::new(), |(f, text)| f(&text));
                        if todo.len() >= lim.ctx {
                            todo.clear(); // will be refused when it comes
                        }
                        let same = common_prefix(&sess.tokens, &todo);
                        todo.drain(..same);
                        if !todo.is_empty() {
                            sess.rollback(same);
                        }
                        let paused = todo.is_empty();
                        let since = Instant::now();
                        slots[slot] = Slot::Parked { id, since, todo };
                        if paused {
                            park(&mut eng, &mut slots, slot, lim.kv);
                        }
                    } else {
                        reset(&mut eng, slot, lim.kv);
                        slots[slot] = Slot::Free;
                    }
                    publish(&eng, &slots, st);
                }
            }
        }
        st.busy.store(act.len(), Relaxed);
        if act.is_empty() {
            // nothing runs: go on with a parked session's next prompt
            let i = slots.iter().position(ahead);
            if let Some((i, Slot::Parked { todo, .. })) = i.map(|i| (i, &mut slots[i])) {
                let sched::Engine { model, agents, .. } = &mut eng;
                let step = ahead_step(model).min(todo.len());
                let part: Vec<u32> = todo.drain(..step).collect();
                let done = todo.is_empty();
                model.prefill(&mut agents[i].sess, &part, opts, false);
                if done {
                    park(&mut eng, &mut slots, i, lim.kv);
                    publish(&eng, &slots, st);
                }
            }
            continue;
        }
        // one batched decode pass over every running job
        let sched::Engine { model, agents, .. } = &mut eng;
        let mut by_slot = vec![None; n];
        for (i, a) in act.iter_mut().enumerate() {
            let sess = &mut agents[a.slot].sess;
            let len = sess.kv.len - a.guess.held();
            // the last pass may have run this token already, as a right guess
            if let Some(logits) = a.guess.ready(*a.out.last().unwrap()) {
                a.logits = logits;
            } else {
                sess.rollback(len);
                by_slot[a.slot] = Some(i);
            }
        }
        let mut idx = Vec::with_capacity(act.len());
        let mut refs: Vec<&mut Session> = Vec::with_capacity(act.len());
        for (slot, ag) in agents.iter_mut().enumerate() {
            if let Some(i) = by_slot[slot] {
                idx.push(i);
                refs.push(&mut ag.sess);
            }
        }
        if idx.is_empty() {
            continue;
        }
        let plans: Vec<Vec<u32>> = idx
            .iter()
            .zip(&refs)
            .map(|(&i, sess)| {
                let a = &act[i];
                let left = a.job.params.max_tokens - a.out.len();
                let room = (left - 1).min(lim.ctx.saturating_sub(sess.kv.len + 1));
                a.guess.plan(*a.out.last().unwrap(), room)
            })
            .collect();
        let toks: Vec<(usize, u32)> = plans
            .iter()
            .enumerate()
            .flat_map(|(r, p)| p.iter().map(move |&t| (r, t)))
            .collect();
        let t = Instant::now();
        let out = model.decode_batch(&mut refs, &toks, opts);
        // a pass shared by several jobs does not say what one job's guesses cost
        let secs = (idx.len() == 1).then(|| t.elapsed().as_secs_f64());
        for ((i, plan), rows) in idx.into_iter().zip(&plans).zip(out) {
            act[i].logits = act[i].guess.ran(plan, rows, secs);
        }
    }
}

/// Admit a job: check it is still wanted, then prefill. A job resuming its parked session
/// (`resume`) gets the session's KV back and keeps the part that matches its prompt.
fn start(
    eng: &mut sched::Engine,
    job: Job,
    slot: usize,
    resume: bool,
    lim: &Limits,
    opts: &RunOpts,
    st: &Status,
) -> Option<Active> {
    let now = Instant::now();
    if job.cancel.load(Relaxed) {
        st.cancelled.fetch_add(1, Relaxed);
        return None;
    }
    if now >= job.deadline {
        st.expired.fetch_add(1, Relaxed);
        job.tx
            .send(Event::Error {
                code: 504,
                msg: "the deadline passed while the request was queued".into(),
            })
            .ok();
        return None;
    }
    let t = Instant::now();
    let mut keep = 0;
    if resume {
        // reads of the session's refinements first (with --restore), then its KV; a session
        // still working on this prompt was not paused
        eng.prepare_resume(slot);
        if !eng.agents[slot].paused || eng.resume(slot).is_ok() {
            let sess = &eng.agents[slot].sess;
            // at least one prompt token is prefilled, for its logits
            keep = common_prefix(&sess.tokens, &job.prompt).min(job.prompt.len() - 1);
        } else if eng.agents[slot].paused {
            eng.discard(slot);
        }
        st.resumed.fetch_add(1, Relaxed);
    }
    let sched::Engine { model, agents, .. } = eng;
    let sess = &mut agents[slot].sess;
    if keep == 0 {
        *sess = model.new_session(lim.kv);
    } else {
        sess.rollback(keep);
    }
    let logits = model.prefill(sess, &job.prompt[keep..], opts, false);
    st.prompt_tokens
        .fetch_add((job.prompt.len() - keep) as u64, Relaxed);
    st.cached_tokens.fetch_add(keep as u64, Relaxed);
    let rng = job.params.seed ^ 0x9E37_79B9_7F4A_7C15;
    Some(Active {
        guess: Guesser::new(lim.draft, &job.prompt),
        queue_ms: (t - job.received).as_secs_f64() * 1e3,
        prompt_ms: t.elapsed().as_secs_f64() * 1e3,
        job,
        slot,
        logits,
        out: Vec::new(),
        pending_ids: Vec::new(),
        text: String::new(),
        sent: 0,
        rng,
        cached: keep,
        t_gen: Instant::now(),
    })
}

impl Active {
    /// Pick the next token and report new text. Returns why the job ends, if it does.
    /// `kv_len` is the session's length, `ctx` the slot's context.
    fn step(
        &mut self,
        tk: &Tokenizer,
        eos: &[u32],
        kv_len: usize,
        ctx: usize,
    ) -> Option<&'static str> {
        if self.job.cancel.load(Relaxed) {
            return Some("cancelled");
        }
        if Instant::now() >= self.job.deadline {
            return Some("deadline");
        }
        let p = &self.job.params;
        let t = sample(&self.logits, p.temperature, p.top_p, &mut self.rng);
        if eos.contains(&t) && !p.ignore_eos {
            return Some("stop");
        }
        self.out.push(t);
        self.pending_ids.push(t);
        let text = tk.decode(&self.out, true).unwrap_or_default();
        // a token can end inside a multi-byte character: wait for the rest
        if !text.ends_with('\u{FFFD}') {
            self.text = text;
        }
        if let Some(cut) = first_stop(&self.text, &self.job.params.stop, self.sent) {
            self.text.truncate(cut);
            return Some("stop");
        }
        // hold back what could still become a stop string
        let hold = self
            .job
            .params
            .stop
            .iter()
            .map(|s| s.len())
            .max()
            .unwrap_or(1)
            - 1;
        let mut upto = self.text.len().saturating_sub(hold).max(self.sent);
        while !self.text.is_char_boundary(upto) {
            upto -= 1;
        }
        if (upto > self.sent || hold == 0) && !self.emit(upto) {
            return Some("disconnected");
        }
        if self.out.len() >= self.job.params.max_tokens || kv_len + 1 >= ctx {
            return Some("length");
        }
        None
    }

    /// Send text up to byte `upto` and the tokens since the last delta.
    fn emit(&mut self, upto: usize) -> bool {
        let text = self.text[self.sent..upto].to_string();
        let ids = std::mem::take(&mut self.pending_ids);
        self.sent = upto;
        if text.is_empty() && ids.is_empty() {
            return true;
        }
        self.job.tx.send(Event::Delta { text, ids }).is_ok()
    }

    fn finish(mut self, why: &'static str, st: &Status) {
        match why {
            "cancelled" | "disconnected" => {
                st.cancelled.fetch_add(1, Relaxed);
            }
            "deadline" => {
                st.expired.fetch_add(1, Relaxed);
                st.completed.fetch_add(1, Relaxed);
            }
            _ => {
                st.completed.fetch_add(1, Relaxed);
            }
        }
        st.generated_tokens
            .fetch_add(self.out.len() as u64, Relaxed);
        let end = self.text.len();
        self.emit(end);
        let sm = Summary {
            finish: why,
            prompt_tokens: self.job.prompt.len(),
            cached_tokens: self.cached,
            completion_tokens: self.out.len(),
            text: std::mem::take(&mut self.text),
            queue_ms: self.queue_ms,
            prompt_ms: self.prompt_ms,
            gen_ms: self.t_gen.elapsed().as_secs_f64() * 1e3,
        };
        self.job.tx.send(Event::Done(sm)).ok();
    }
}

/// Byte offset of the earliest stop string in `text`, searching from a little before `from`.
fn first_stop(text: &str, stop: &[String], from: usize) -> Option<usize> {
    let max = stop.iter().map(|s| s.len()).max()?;
    let mut start = from.saturating_sub(max);
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    stop.iter()
        .filter_map(|s| text[start..].find(s.as_str()).map(|i| start + i))
        .min()
}

/// splitmix64
fn next_u64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Greedy at temperature 0, otherwise temperature and nucleus (top-p) sampling.
fn sample(logits: &[f32], temperature: f32, top_p: f32, rng: &mut u64) -> u32 {
    if temperature <= 0.0 {
        return argmax(logits);
    }
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<(f32, u32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (((l - mx) / temperature).exp(), i as u32))
        .collect();
    let mut total: f32 = p.iter().map(|x| x.0).sum();
    if top_p < 1.0 {
        p.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut acc, mut keep) = (0f32, p.len());
        for (i, x) in p.iter().enumerate() {
            acc += x.0;
            if acc >= top_p * total {
                keep = i + 1;
                break;
            }
        }
        p.truncate(keep);
        total = acc.min(total);
    }
    let r = (next_u64(rng) >> 11) as f32 / (1u64 << 53) as f32 * total;
    let mut acc = 0f32;
    for &(w, i) in &p {
        acc += w;
        if acc >= r {
            return i;
        }
    }
    p.last().map(|x| x.1).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_strings_are_found_across_deltas() {
        let stop = vec!["END".to_string(), "\n\n".to_string()];
        assert_eq!(first_stop("abc EN", &stop, 4), None);
        assert_eq!(first_stop("abc END more", &stop, 5), Some(4));
        assert_eq!(first_stop("x\n\ny END", &stop, 0), Some(1));
        assert_eq!(first_stop("héllo END", &stop, 3), Some(7));
    }

    #[test]
    fn sampling_is_greedy_at_zero_and_seeded_otherwise() {
        let l = [0.1f32, 3.0, 0.5, 2.9];
        let mut r = 7;
        assert_eq!(sample(&l, 0.0, 1.0, &mut r), 1);
        let draw = |seed| {
            let mut r = seed;
            (0..50)
                .map(|_| sample(&l, 1.0, 1.0, &mut r))
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(3), draw(3), "same seed, same draws");
        assert!(draw(3).contains(&3), "temperature 1 explores");
        // top_p small enough keeps only the best token
        let mut r = 5;
        assert!((0..50).all(|_| sample(&l, 1.0, 0.3, &mut r) == 1));
    }
}
