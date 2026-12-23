// SPDX-License-Identifier: AGPL-3.0-only
//! `tidal serve` end to end on a tiny random checkpoint: health, streamed and plain completions,
//! four concurrent requests with isolated sessions, the queue bound, deadlines and cleanup after
//! a client disconnects.

#[path = "../../tidal-core/tests/common/mod.rs"]
#[allow(dead_code)]
mod common;

use common::{temp_dir, write_checkpoint, write_tokenizer, Family, Tiny};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn packed(root: &Path) -> PathBuf {
    packed_with(root, None)
}

/// A pack, with `template` as the chat template in its `tokenizer_config.json`.
fn packed_with(root: &Path, template: Option<&str>) -> PathBuf {
    let t = Tiny::new(Family::Qwen3Moe);
    let (src, out) = (root.join("src"), root.join("pack"));
    std::fs::create_dir_all(&src).unwrap();
    write_checkpoint(&src, &t, 5);
    write_tokenizer(&src, t.vocab);
    if let Some(tpl) = template {
        let cfg = json!({"chat_template": tpl, "eos_token": "w254"});
        std::fs::write(src.join("tokenizer_config.json"), cfg.to_string()).unwrap();
    }
    let o = Command::new(env!("CARGO_BIN_EXE_tidal"))
        .args([
            "pack",
            "--src",
            src.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ])
        .args(["--dense", "bf16"])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    out
}

/// A running server; killed on drop.
struct Server {
    child: Child,
    port: u16,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.child.kill().ok();
        self.child.wait().ok();
    }
}

fn serve(root: &Path, pack: &Path, extra: &[&str]) -> Server {
    let mut child = Command::new(env!("CARGO_BIN_EXE_tidal"))
        .args(["serve", "--pack", pack.to_str().unwrap(), "--port", "0"])
        .args([
            "--mode", "full", "--kv", "f32", "--direct", "off", "--ctx", "2048",
        ])
        .args(["--spill-dir", root.join("spill").to_str().unwrap()])
        .args(extra)
        .env_remove("TIDAL_IO")
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut err = BufReader::new(child.stderr.take().unwrap());
    let mut line = String::new();
    let port = loop {
        line.clear();
        assert!(err.read_line(&mut line).unwrap() > 0, "server exited");
        if let Some(rest) = line.split("http://").nth(1) {
            let addr = rest.split_whitespace().next().unwrap();
            break addr.rsplit(':').next().unwrap().parse().unwrap();
        }
    };
    // keep draining stderr so the server never blocks on a full pipe
    std::thread::spawn(move || std::io::copy(&mut err, &mut std::io::sink()));
    Server { child, port }
}

/// Send a request; return the open stream positioned after the response head, and the status.
fn send(port: u16, method: &str, path: &str, body: Option<&Value>) -> (u16, BufReader<TcpStream>) {
    let (code, _, r) = send_h(port, method, path, body, &[]);
    (code, r)
}

/// `send` with extra request headers; also returns the response headers.
fn send_h(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&Value>,
    headers: &[(&str, &str)],
) -> (u16, String, BufReader<TcpStream>) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    let b = body.map(|b| b.to_string()).unwrap_or_default();
    let extra: String = headers
        .iter()
        .map(|(k, v)| format!("{k}: {v}\r\n"))
        .collect();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n{extra}Content-Length: {}\r\n\r\n{b}",
        b.len()
    )
    .unwrap();
    let mut r = BufReader::new(s);
    let mut line = String::new();
    r.read_line(&mut line).unwrap();
    let code = line.split_whitespace().nth(1).unwrap().parse().unwrap();
    let mut head = String::new();
    loop {
        line.clear();
        r.read_line(&mut line).unwrap();
        if line == "\r\n" {
            break;
        }
        head.push_str(&line);
    }
    (code, head, r)
}

fn call(port: u16, method: &str, path: &str, body: Option<&Value>) -> (u16, Value) {
    let (code, mut r) = send(port, method, path, body);
    let mut s = String::new();
    r.read_to_string(&mut s).unwrap();
    (code, serde_json::from_str(&s).unwrap())
}

/// Read server-sent events until the stream ends; returns every `data:` payload (`[DONE]` as
/// a JSON string).
fn events(mut r: BufReader<TcpStream>) -> Vec<Value> {
    let mut out = Vec::new();
    let mut line = String::new();
    while r.read_line(&mut line).unwrap() > 0 {
        if let Some(d) = line.trim_end().strip_prefix("data: ") {
            out.push(serde_json::from_str(d).unwrap_or_else(|_| Value::String(d.into())));
        }
        line.clear();
    }
    out
}

fn health(port: u16) -> Value {
    call(port, "GET", "/health", None).1
}

fn wait_for(port: u16, what: &str, ok: impl Fn(&Value) -> bool) -> Value {
    let t = Instant::now();
    loop {
        let h = health(port);
        if ok(&h) {
            return h;
        }
        assert!(
            t.elapsed() < Duration::from_secs(30),
            "timed out waiting for {what}: {h}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Stream a completion; return the text joined from the deltas, the token ids and the final event.
fn stream(port: u16, prompt: &str, n: usize) -> (String, Vec<u64>, Value) {
    let (code, r) = send(
        port,
        "POST",
        "/completion",
        Some(&json!({"prompt": prompt, "n_predict": n, "stream": true, "ignore_eos": true})),
    );
    assert_eq!(code, 200);
    let ev = events(r);
    let last = ev.last().unwrap().clone();
    assert_eq!(last["stop"], true);
    let text: String = ev.iter().map(|e| e["content"].as_str().unwrap()).collect();
    let ids = ev
        .iter()
        .flat_map(|e| e["tokens"].as_array().cloned().unwrap_or_default())
        .map(|t| t.as_u64().unwrap())
        .collect();
    (text, ids, last)
}

#[test]
fn health_completion_and_concurrent_isolated_sessions() {
    let plain = sessions_together("serve", &["--slots", "4"]);
    // guessing ahead changes no text
    let guessed = sessions_together("serve-draft", &["--slots", "4", "--draft", "8"]);
    assert_eq!(plain, guessed);
}

fn sessions_together(dir: &str, args: &[&str]) -> Vec<String> {
    let root = temp_dir(dir);
    let pack = packed(&root);
    let srv = serve(&root, &pack, args);
    let p = srv.port;
    let h = health(p);
    assert_eq!(h["status"], "ok");
    assert_eq!(h["slots"], 4);

    // four requests at once
    let prompts = ["w1 w2 w3", "w9 w8", "w100 w5 w5 w5 w7", "w42"];
    let n = 24;
    let together: Vec<_> = prompts
        .iter()
        .map(|&q| std::thread::spawn(move || stream(p, q, n)))
        .collect::<Vec<_>>()
        .into_iter()
        .map(|t| t.join().unwrap())
        .collect();
    for (text, ids, last) in &together {
        // the tiny model has no end-of-sequence token, so every request runs to its limit
        assert_eq!(last["stop_type"], "length");
        assert_eq!(last["tokens_predicted"], n);
        assert_eq!(ids.len(), n, "every token is reported once");
        assert_eq!(text.split_whitespace().count(), n, "{text:?}");
    }
    // each alone, and as a plain (non-streamed) reply: the same output, so no state leaked
    // between the sessions that ran together
    for (q, (text, _, last)) in prompts.iter().zip(&together) {
        let (code, j) = call(
            p,
            "POST",
            "/completion",
            Some(&json!({"prompt": q, "n_predict": n, "ignore_eos": true})),
        );
        assert_eq!(code, 200);
        assert_eq!(&j["content"], text, "prompt {q:?}");
        assert_eq!(j["tokens_evaluated"], last["tokens_evaluated"]);
        assert!(j["timings"]["predicted_per_second"].as_f64().unwrap() > 0.0);
    }
    // token-id prompts and stop strings
    let (_, j) = call(
        p,
        "POST",
        "/completion",
        Some(&json!({"prompt": [1, 2, 3], "n_predict": 4, "ignore_eos": true})),
    );
    assert_eq!(j["tokens_evaluated"], 3);
    let first = together[0].0.split_whitespace().nth(2).unwrap().to_string();
    let (_, j) = call(
        p,
        "POST",
        "/completion",
        Some(
            &json!({"prompt": prompts[0], "n_predict": n, "stop": [first.clone()], "ignore_eos": true}),
        ),
    );
    assert_eq!(j["stop_type"], "stop");
    assert!(!j["content"].as_str().unwrap().contains(&first));

    // the slot is freed just after the last reply goes out
    let h = wait_for(p, "a free slot", |h| h["slots_busy"] == 0);
    assert_eq!(h["completed"], 10);
    assert_eq!(
        h["generated_tokens"].as_u64().unwrap() as usize,
        8 * n + 4 + j["tokens_predicted"].as_u64().unwrap() as usize
    );
    drop(srv);
    std::fs::remove_dir_all(&root).ok();
    together.into_iter().map(|(text, ..)| text).collect()
}

#[test]
fn bad_requests() {
    let root = temp_dir("serve-bad");
    let pack = packed(&root);
    let srv = serve(&root, &pack, &[]);
    let p = srv.port;
    assert_eq!(call(p, "GET", "/nope", None).0, 404);
    assert_eq!(call(p, "GET", "/completion", None).0, 405);
    let bad = |body: Value| call(p, "POST", "/completion", Some(&body)).0;
    assert_eq!(bad(json!("text")), 400);
    assert_eq!(bad(json!({"prompt": ""})), 400);
    assert_eq!(bad(json!({"prompt": [100000]})), 400);
    assert_eq!(bad(json!({"prompt": "w1", "n_predict": 0})), 400);
    assert_eq!(bad(json!({"prompt": "w1", "temperature": -1})), 400);
    let long: Vec<u32> = (0..2048).map(|i| i % 200).collect();
    let (code, j) = call(p, "POST", "/completion", Some(&json!({"prompt": long})));
    assert_eq!(code, 400);
    assert!(j["error"]["message"].as_str().unwrap().contains("context"));
    drop(srv);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn queue_bound_deadline_and_disconnect_cleanup() {
    let root = temp_dir("serve-queue");
    let pack = packed(&root);
    let srv = serve(&root, &pack, &["--slots", "1", "--queue", "1"]);
    let p = srv.port;
    let long = json!({"prompt": "w1 w2", "n_predict": 2000, "stream": true, "ignore_eos": true});
    // one running job holds the only slot
    let (code, mut first) = send(p, "POST", "/completion", Some(&long));
    assert_eq!(code, 200);
    let mut l = String::new();
    first.read_line(&mut l).unwrap();
    assert!(l.starts_with("data: "), "{l:?}");
    // a second waits in the queue (the request is sent; its reply comes later)
    let mut queued = TcpStream::connect(("127.0.0.1", p)).unwrap();
    let b = json!({"prompt": "w3", "n_predict": 3}).to_string();
    write!(
        queued,
        "POST /completion HTTP/1.1\r\nContent-Length: {}\r\n\r\n{b}",
        b.len()
    )
    .unwrap();
    wait_for(p, "the second request to queue", |h| h["queued"] == 1);
    // a third finds the queue full
    let (code, j) = call(p, "POST", "/completion", Some(&json!({"prompt": "w4"})));
    assert_eq!(code, 503, "{j}");
    // the first client goes away: its job is cancelled and the queued one runs
    drop(first);
    let h = wait_for(p, "the cancelled job to free its slot", |h| {
        h["cancelled"] == 1 && h["completed"] == 1
    });
    assert_eq!(h["rejected"], 1);
    let mut reply = String::new();
    queued.read_to_string(&mut reply).unwrap();
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");

    // a deadline ends a long job early, with what it made so far
    let (code, j) = call(
        p,
        "POST",
        "/completion",
        Some(&json!({"prompt": "w1", "n_predict": 2000, "deadline_ms": 150, "ignore_eos": true})),
    );
    assert_eq!(code, 200);
    assert_eq!(j["stop_type"], "deadline");
    let made = j["tokens_predicted"].as_u64().unwrap();
    assert!(made > 0 && made < 2000, "{made}");
    let h = wait_for(p, "idle", |h| h["slots_busy"] == 0 && h["connections"] == 1);
    assert_eq!(h["queued"], 0);
    drop(srv);
    std::fs::remove_dir_all(&root).ok();
}

/// A chat template over the tiny tokenizer's words: role markers are words it knows.
/// Like real templates, the generation prompt (`w2`) is how an assistant turn starts, so a
/// conversation's next prompt extends the last one.
const TEMPLATE: &str = "{% if tools %}w3 {% endif %}{% for m in messages %}{{ 'w1' if m.role == 'user' else 'w2' }} {{ m.content }} {% endfor %}{% if add_generation_prompt %}w2{% endif %}";

#[test]
fn openai_chat_completions() {
    let root = temp_dir("serve-chat");
    let pack = packed_with(&root, Some(TEMPLATE));
    let srv = serve(&root, &pack, &["--alias", "tiny-moe"]);
    let p = srv.port;
    let (code, m) = call(p, "GET", "/v1/models", None);
    assert_eq!(code, 200);
    assert_eq!(m["data"][0]["id"], "tiny-moe");

    let msgs = json!([
        {"role": "user", "content": "w10 w11"},
        {"role": "assistant", "content": "w12"},
        {"role": "user", "content": [{"type": "text", "text": "w13"}]},
    ]);
    let body = json!({"model": "tiny-moe", "messages": msgs, "max_tokens": 12,
                      "temperature": 0, "ignore_eos": true});
    let (code, j) = call(p, "POST", "/v1/chat/completions", Some(&body));
    assert_eq!(code, 200, "{j}");
    assert_eq!(j["object"], "chat.completion");
    assert!(j["id"].as_str().unwrap().starts_with("chatcmpl-"));
    let msg = &j["choices"][0]["message"];
    assert_eq!(msg["role"], "assistant");
    assert_eq!(j["choices"][0]["finish_reason"], "length");
    assert_eq!(j["usage"]["completion_tokens"], 12);
    // the template's prompt, sent as a plain completion, gives the same text
    let (_, c) = call(
        p,
        "POST",
        "/completion",
        Some(
            &json!({"prompt": "w1 w10 w11 w2 w12 w1 w13 w2", "n_predict": 12, "ignore_eos": true}),
        ),
    );
    assert_eq!(c["content"], msg["content"]);
    assert_eq!(j["usage"]["prompt_tokens"], c["tokens_evaluated"]);

    // streamed: a role chunk, content chunks, a finish chunk, usage, [DONE]
    let mut sb = body.clone();
    sb["stream"] = true.into();
    sb["stream_options"] = json!({"include_usage": true});
    let (code, r) = send(p, "POST", "/v1/chat/completions", Some(&sb));
    assert_eq!(code, 200);
    let ev = events(r);
    assert_eq!(ev.last().unwrap(), "[DONE]");
    assert_eq!(ev[0]["choices"][0]["delta"]["role"], "assistant");
    let text: String = ev
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, msg["content"].as_str().unwrap());
    let fin = &ev[ev.len() - 3];
    assert_eq!(fin["choices"][0]["finish_reason"], "length");
    assert_eq!(
        ev[ev.len() - 2]["usage"]["total_tokens"],
        j["usage"]["total_tokens"]
    );
    assert!(ev.iter().all(|e| e == "[DONE]" || e["id"] == ev[0]["id"]));

    // tools reach the template; with no tool call in the output the reply is plain content
    let mut tb = body.clone();
    tb["tools"] = json!([{"type": "function", "function": {"name": "f", "parameters": {}}}]);
    let (_, t) = call(p, "POST", "/v1/chat/completions", Some(&tb));
    assert_eq!(
        t["usage"]["prompt_tokens"].as_u64().unwrap(),
        j["usage"]["prompt_tokens"].as_u64().unwrap() + 1
    );
    assert!(t["choices"][0]["message"].get("tool_calls").is_none());

    for bad in [
        json!({"messages": []}),
        json!({"messages": msgs, "n": 2}),
        json!({"messages": [{"content": "x"}]}),
    ] {
        assert_eq!(
            call(p, "POST", "/v1/chat/completions", Some(&bad)).0,
            400,
            "{bad}"
        );
    }
    drop(srv);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn chat_needs_a_template() {
    let root = temp_dir("serve-notpl");
    let pack = packed(&root);
    let srv = serve(&root, &pack, &[]);
    let (code, j) = call(
        srv.port,
        "POST",
        "/v1/chat/completions",
        Some(&json!({"messages": [{"role": "user", "content": "w1"}]})),
    );
    assert_eq!(code, 400);
    assert!(j["error"]["message"]
        .as_str()
        .unwrap()
        .contains("--chat-template"));
    drop(srv);
    std::fs::remove_dir_all(&root).ok();
}

fn chat_body(session: Option<&str>, msgs: &Value, n: usize) -> Value {
    let mut b = json!({"messages": msgs, "max_tokens": n, "temperature": 0, "ignore_eos": true});
    if let Some(id) = session {
        b["session_id"] = id.into();
    }
    b
}

#[test]
fn sessions_park_on_ssd_and_resume_exactly() {
    let root = temp_dir("serve-sess");
    let pack = packed_with(&root, Some(TEMPLATE));
    let srv = serve(&root, &pack, &["--slots", "2", "--draft", "8"]);
    let p = srv.port;
    let cache0 = health(p)["expert_cache_bytes"].as_u64().unwrap();
    // turn 1: the agent asks; its slot parks while it would run a tool
    let m1 = json!([{"role": "user", "content": "w10 w11"}]);
    let (code, r1) = call(
        p,
        "POST",
        "/v1/chat/completions",
        Some(&chat_body(Some("a"), &m1, 8)),
    );
    assert_eq!(code, 200, "{r1}");
    // the slot parks right after the reply goes out
    let h = wait_for(p, "the session to park", |h| h["sessions_parked"] == 1);
    assert!(
        h["kv_spill_bytes"].as_u64().unwrap() > 0,
        "the KV went to SSD: {h}"
    );
    assert!(
        h["expert_cache_bytes"].as_u64().unwrap() > cache0,
        "its RAM was lent: {h}"
    );
    // turn 2: the tool result comes back
    let a1 = r1["choices"][0]["message"]["content"].as_str().unwrap();
    let m2 = json!([
        {"role": "user", "content": "w10 w11"},
        {"role": "assistant", "content": a1},
        {"role": "user", "content": "w20 w21 w22"},
    ]);
    let (_, r2) = call(
        p,
        "POST",
        "/v1/chat/completions",
        Some(&chat_body(Some("a"), &m2, 8)),
    );
    let cached = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    let prompt = r2["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(
        cached >= 3 && cached < prompt,
        "cached {cached} of {prompt}"
    );
    let h = wait_for(p, "parked again after turn 2", |h| {
        h["sessions_parked"] == 1 && h["slots_busy"] == 0
    });
    assert_eq!(h["sessions_resumed"], 1);
    assert!(h["kv_restore_bytes"].as_u64().unwrap() > 0, "{h}");
    // the same turn from scratch gives the same reply: the restored KV is exact
    let (_, cold) = call(
        p,
        "POST",
        "/v1/chat/completions",
        Some(&chat_body(None, &m2, 8)),
    );
    assert_eq!(cold["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(
        cold["choices"][0]["message"]["content"],
        r2["choices"][0]["message"]["content"]
    );
    drop(srv);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_full_conversation_is_trimmed_and_read_again_during_the_pause() {
    let root = temp_dir("serve-trim");
    let pack = packed_with(&root, Some(TEMPLATE));
    let args = ["--slots", "2", "--ctx", "400", "--max-tokens", "100"];
    let words = |t: usize, n: usize| -> String {
        let w = (0..n).map(|i| format!("w{}", (t * 7 + i * 3) % 200 + 20));
        w.collect::<Vec<_>>().join(" ")
    };
    let user = |t: usize, n: usize| json!({"role": "user", "content": words(t, n)});
    // off by default: a conversation that does not fit is refused
    let srv = serve(&root, &pack, &args);
    let body = chat_body(None, &json!([user(0, 420)]), 4);
    let (code, r) = call(srv.port, "POST", "/v1/chat/completions", Some(&body));
    assert_eq!(code, 400, "{r}");
    drop(srv);
    for ahead in ["on", "off"] {
        let more = ["--trim-to", "0.6", "--ahead", ahead];
        let srv = serve(&root, &pack, &[&args[..], &more].concat());
        let p = srv.port;
        let mut msgs = vec![user(0, 2)];
        let (mut last, mut cuts) = (0, 0);
        for t in 1..20 {
            let ask = |id| {
                let body = chat_body(id, &json!(msgs), 40);
                let (code, r) = call(p, "POST", "/v1/chat/completions", Some(&body));
                assert_eq!(code, 200, "{r}");
                r
            };
            let r = ask(Some("a"));
            let u = &r["usage"];
            let gone = u["tidal_dropped_messages"].as_u64().unwrap_or(0);
            if gone > last {
                cuts += 1;
                let cached = u["prompt_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap();
                let prompt = u["prompt_tokens"].as_u64().unwrap();
                // on: only the new message and the template's words around it were left to run
                assert_eq!(prompt - cached <= 24, ahead == "on", "{cached} of {prompt}");
                // the cut prompt was run exactly: a session that starts with it agrees
                let cold = ask(None);
                assert_eq!(cold["choices"][0]["message"], r["choices"][0]["message"]);
            }
            last = gone;
            msgs.push(r["choices"][0]["message"].clone());
            msgs.push(user(t, 20));
            wait_for(p, "the session to park", |h| h["sessions_parked"] == 1);
        }
        assert!((3..=8).contains(&cuts), "{cuts} cuts");
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_retry_after_a_dropped_connection_runs_the_job_once() {
    let root = temp_dir("serve-retry");
    let pack = packed_with(&root, Some(TEMPLATE));
    let srv = serve(&root, &pack, &["--slots", "2"]);
    let p = srv.port;
    let msgs = json!([{"role": "user", "content": "w30 w31"}]);
    let mut body = chat_body(Some("agent"), &msgs, 200);
    body["stream"] = true.into();
    let key = [("Idempotency-Key", "turn-1")];
    // the connection drops after the first chunk
    let (code, _, mut r) = send_h(p, "POST", "/v1/chat/completions", Some(&body), &key);
    assert_eq!(code, 200);
    let mut first = String::new();
    r.read_line(&mut first).unwrap();
    let id0: Value =
        serde_json::from_str(first.trim_end().strip_prefix("data: ").unwrap()).unwrap();
    drop(r);
    // a keyed job is not cancelled by the drop: it finishes and its reply is kept
    wait_for(p, "the dropped job to finish", |h| h["completed"] == 1);
    // the agent retries with the same key: the same reply, not a second run
    let mut actions: std::collections::HashMap<String, u32> = Default::default();
    for _ in 0..2 {
        let (code, head, r) = send_h(p, "POST", "/v1/chat/completions", Some(&body), &key);
        assert_eq!(code, 200);
        assert!(head.contains("Idempotent-Replay: true"), "{head}");
        let ev = events(r);
        assert_eq!(ev.last().unwrap(), "[DONE]");
        assert!(ev.iter().all(|e| e == "[DONE]" || e["id"] == id0["id"]));
        // the mock tool runs once per reply id, however often the reply arrives
        let rid = ev[0]["id"].as_str().unwrap().to_string();
        *actions.entry(rid).or_default() += 1;
    }
    assert_eq!(actions.len(), 1, "one reply, so one tool action");
    let h = wait_for(p, "the session to park", |h| h["sessions_parked"] == 1);
    assert_eq!(h["completed"], 1, "the engine ran the job once: {h}");
    // the same key on another request is refused
    let other = chat_body(
        Some("agent"),
        &json!([{"role": "user", "content": "w9"}]),
        4,
    );
    let (code, _, _) = send_h(p, "POST", "/v1/chat/completions", Some(&other), &key);
    assert_eq!(code, 422);
    // a retry that arrives while the first try still runs waits for its reply
    let long = json!({"prompt": "w5 w6", "n_predict": 1500, "ignore_eos": true});
    let k2 = [("Idempotency-Key", "turn-2")];
    let body2 = long.clone();
    let t = std::thread::spawn(move || {
        let (_, _, mut r) = send_h(p, "POST", "/completion", Some(&body2), &k2);
        let mut s = String::new();
        r.read_to_string(&mut s).unwrap();
        s
    });
    wait_for(p, "the first try to start", |h| h["slots_busy"] == 1);
    let (code, head, mut r) = send_h(p, "POST", "/completion", Some(&long), &k2);
    assert_eq!(code, 200);
    assert!(head.contains("Idempotent-Replay"), "{head}");
    let mut again = String::new();
    r.read_to_string(&mut again).unwrap();
    assert_eq!(again, t.join().unwrap());
    assert_eq!(health(p)["completed"], 2);
    drop(srv);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn cancel_delete_evict_and_busy_sessions() {
    let root = temp_dir("serve-cancel");
    let pack = packed(&root);
    let srv = serve(&root, &pack, &["--slots", "1", "--queue", "4"]);
    let p = srv.port;
    // cancel a running request by its session
    let long = json!({"prompt": "w1 w2", "n_predict": 2000, "stream": true,
                      "ignore_eos": true, "session_id": "c"});
    let (code, r) = send(p, "POST", "/completion", Some(&long));
    assert_eq!(code, 200);
    wait_for(p, "the job to run", |h| h["slots_busy"] == 1);
    // the same session cannot run twice at once
    let (code, _) = call(
        p,
        "POST",
        "/completion",
        Some(&json!({"prompt": "w3", "session_id": "c"})),
    );
    assert_eq!(code, 409);
    let (code, _) = call(p, "POST", "/v1/sessions/c/cancel", None);
    assert_eq!(code, 200);
    let last = events(r).pop().unwrap();
    assert_eq!(last["stop_type"], "cancelled");
    assert!(last["tokens_predicted"].as_u64().unwrap() < 2000);
    let h = wait_for(p, "the slot to free", |h| h["slots_busy"] == 0);
    assert_eq!(h["sessions_parked"], 0, "a cancelled session is not kept");
    assert_eq!(call(p, "POST", "/v1/sessions/c/cancel", None).0, 404);
    // park, then delete
    let short =
        |id: &str| json!({"prompt": "w4 w5", "n_predict": 3, "ignore_eos": true, "session_id": id});
    call(p, "POST", "/completion", Some(&short("d")));
    wait_for(p, "the session to park", |h| h["sessions_parked"] == 1);
    assert_eq!(call(p, "DELETE", "/v1/sessions/d", None).0, 200);
    let h = health(p);
    assert_eq!(h["sessions_parked"], 0);
    assert_eq!(h["sessions_evicted"], 1);
    assert_eq!(call(p, "DELETE", "/v1/sessions/d", None).0, 404);
    // with one slot, a new request takes a parked session's slot
    let (_, e1) = call(p, "POST", "/completion", Some(&short("e")));
    wait_for(p, "the session to park", |h| h["sessions_parked"] == 1);
    call(
        p,
        "POST",
        "/completion",
        Some(&json!({"prompt": "w7", "n_predict": 2})),
    );
    let h = health(p);
    assert_eq!(h["sessions_parked"], 0);
    assert_eq!(h["sessions_evicted"], 2);
    // the evicted session starts over, with the same result
    let (_, e2) = call(p, "POST", "/completion", Some(&short("e")));
    assert_eq!(e2["tokens_cached"], 0);
    assert_eq!(e2["content"], e1["content"]);
    assert_eq!(call(p, "GET", "/v1/sessions/e/cancel", None).0, 404);
    drop(srv);
    std::fs::remove_dir_all(&root).ok();
}
