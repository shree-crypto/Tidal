// SPDX-License-Identifier: AGPL-3.0-only
//! `tidal tasks`: mock tool-call tasks for selective escalation.
//!
//! Each task asks the model for one JSON tool call. Independent checks (the tool's own schema,
//! enum and range validation, and whether each consequential value is grounded in the request)
//! never see the gold answer. Per task the runner records, all greedy and deterministic:
//!
//! * `q2`: the call generated with 2-bit experts (base planes);
//! * `q4`: the call generated with exact 4-bit experts (base + refinement planes);
//! * `sel`: selective escalation. Only if the 2-bit call fails a check: the 2-bit output is
//!   re-scored at 4-bit in one teacher-forced pass up to the end of the first failing field. If
//!   4-bit picks the same token at every position, more precision cannot change that field, so
//!   the task abstains without regenerating. Otherwise decoding resumes at 4-bit from the first
//!   position where it disagrees, reusing that pass's KV;
//! * `pod:T`: per-step escalation on uncertainty (Precision on Demand, arXiv 2611.14418, adapted
//!   to Tidal's planes): a 2-bit step whose top token has probability below T is run again at
//!   4-bit.
//!
//! Policies built from these records (always 2-bit, always 4-bit, checks then abstain, rules
//! escalation, random escalation at the same 4-bit budget) are scored by
//! `tools/tasks/score.py`, so one run serves every policy.
use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use std::time::Instant;
use tidal_core::kv::KvMode;
use tidal_core::model::{argmax, logprob, Model, Precision, RunOpts, Session};
use tidal_core::spec::Guesser;

const DAYS: [&str; 7] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
];
const CURRENCIES: [(&str, &str); 5] = [
    ("USD", "dollar"),
    ("EUR", "euro"),
    ("INR", "rupee"),
    ("GBP", "pound"),
    ("JPY", "yen"),
];
/// Constants a numeric argument may be derived with (hours to minutes, and so on).
const CONSTANTS: [f64; 5] = [60.0, 24.0, 7.0, 100.0, 1000.0];

#[derive(Clone, Copy)]
enum Kind {
    /// a number in the request, in `min..=max`
    Num {
        min: f64,
        max: f64,
        derive: bool,
    },
    /// text that appears in the request
    Text,
    /// any text
    Free,
    Day,
    Currency,
    /// HH:MM matching a time said in the request
    Time,
}

fn schema(tool: &str) -> Option<&'static [(&'static str, Kind)]> {
    use Kind::*;
    Some(match tool {
        "book_table" => &[
            (
                "party_size",
                Num {
                    min: 1.0,
                    max: 20.0,
                    derive: false,
                },
            ),
            ("restaurant", Text),
            ("day", Day),
            ("time", Time),
        ],
        "send_money" => &[
            (
                "amount",
                Num {
                    min: 0.01,
                    max: 10000.0,
                    derive: true,
                },
            ),
            ("to", Text),
            ("note", Free),
        ],
        "set_reminder" => &[
            (
                "minutes",
                Num {
                    min: 1.0,
                    max: 10080.0,
                    derive: true,
                },
            ),
            ("text", Text),
        ],
        "convert" => &[
            (
                "amount",
                Num {
                    min: 0.01,
                    max: 1e9,
                    derive: false,
                },
            ),
            ("from", Currency),
            ("to", Currency),
        ],
        _ => return None,
    })
}

/// Numbers written in `s` (digits, an optional decimal part; `$` and `,` ignored).
fn numbers(s: &str) -> Vec<f64> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_digit() || (c == '.' && !cur.is_empty() && !cur.contains('.')) {
            cur.push(c);
        } else if c == ',' && !cur.is_empty() {
        } else if !cur.is_empty() {
            if let Ok(v) = cur.trim_end_matches('.').parse() {
                out.push(v);
            }
            cur.clear();
        }
    }
    out
}

/// Times said in `s` ("7 pm", "7:30pm", "19:30"), as HH:MM.
fn times(s: &str) -> Vec<String> {
    let w: Vec<&str> = s.split_whitespace().collect();
    let mut out = Vec::new();
    for (i, tok) in w.iter().enumerate() {
        let t = tok.trim_end_matches(['.', ',', '?', '!']).to_lowercase();
        let (body, mut ap) = if let Some(b) = t.strip_suffix("am") {
            (b.to_string(), Some(false))
        } else if let Some(b) = t.strip_suffix("pm") {
            (b.to_string(), Some(true))
        } else {
            (t.clone(), None)
        };
        if ap.is_none() {
            if let Some(n) = w.get(i + 1) {
                let n = n.trim_end_matches(['.', ',', '?', '!']).to_lowercase();
                ap = match n.as_str() {
                    "am" => Some(false),
                    "pm" => Some(true),
                    _ => None,
                };
            }
        }
        let (h, m) = match body.split_once(':') {
            Some((h, m)) => (h.parse::<u32>().ok(), m.parse::<u32>().ok()),
            None if ap.is_some() => (body.parse::<u32>().ok(), Some(0)),
            None => (None, None),
        };
        let (Some(mut h), Some(m)) = (h, m) else {
            continue;
        };
        if m > 59 {
            continue;
        }
        match ap {
            Some(pm) if (1..=12).contains(&h) => {
                h %= 12;
                if pm {
                    h += 12;
                }
            }
            Some(_) => continue,
            None if h > 23 => continue,
            None => {}
        }
        out.push(format!("{h:02}:{m:02}"));
    }
    out
}

/// Result of the independent checks on one generated call.
pub struct Check {
    pub ok: bool,
    /// first failing argument (or `call` when the call itself is malformed)
    pub field: Option<String>,
    pub reason: String,
    pub call: Option<Value>,
}

impl Check {
    fn fail(field: &str, reason: String, call: Option<Value>) -> Self {
        Check {
            ok: false,
            field: Some(field.into()),
            reason,
            call,
        }
    }
}

/// The JSON object at the start of a generation's first line.
pub fn parse_call(text: &str) -> Option<Value> {
    let line = text.trim_start().lines().next()?.trim();
    let end = line.rfind('}')?;
    serde_json::from_str::<Value>(&line[..=end])
        .ok()
        .filter(|v| v.is_object())
}

/// The tool's checks: schema, enums, ranges, and grounding in the request. Never sees the gold.
pub fn check(request: &str, text: &str) -> Check {
    let Some(call) = parse_call(text) else {
        return Check::fail("call", "not a JSON object".into(), None);
    };
    let o = call.as_object().unwrap();
    let Some(tool) = o.get("tool").and_then(|t| t.as_str()) else {
        return Check::fail("tool", "no tool name".into(), Some(call));
    };
    let Some(sch) = schema(tool) else {
        return Check::fail("tool", format!("unknown tool {tool}"), Some(call));
    };
    let lower = request.to_lowercase();
    let nums = numbers(request);
    for &(k, kind) in sch {
        let Some(v) = o.get(k) else {
            return Check::fail(k, "missing".into(), Some(call.clone()));
        };
        let bad = |r: &str| Some(r.to_string());
        let err = match kind {
            Kind::Num { min, max, derive } => match v.as_f64() {
                None => bad("not a number"),
                Some(x) if !(min..=max).contains(&x) => bad("out of range"),
                Some(x) => {
                    let close = |a: f64| (a - x).abs() < 1e-6;
                    let direct = nums.iter().any(|&a| close(a));
                    let derived = derive && {
                        let mut pool = nums.clone();
                        pool.extend(CONSTANTS);
                        nums.iter().any(|&a| {
                            pool.iter()
                                .any(|&b| close(a * b) || (b != 0.0 && close(a / b)))
                        })
                    };
                    (!direct && !derived).then(|| "not in the request".to_string())
                }
            },
            Kind::Text => match v.as_str() {
                Some(s) if !s.trim().is_empty() && lower.contains(&s.to_lowercase()) => None,
                Some(_) => bad("not in the request"),
                None => bad("not text"),
            },
            Kind::Free => (!v.is_string()).then(|| "not text".to_string()),
            Kind::Day => match v.as_str() {
                Some(d) if DAYS.contains(&d) && lower.contains(&d.to_lowercase()) => None,
                Some(d) if DAYS.contains(&d) => bad("not the day in the request"),
                _ => bad("not a weekday"),
            },
            Kind::Currency => match v
                .as_str()
                .and_then(|c| CURRENCIES.iter().find(|x| x.0 == c))
            {
                Some((_, name)) if lower.contains(name) => None,
                Some(_) => bad("currency not in the request"),
                None => bad("unknown currency"),
            },
            Kind::Time => match v.as_str() {
                Some(t) if times(request).iter().any(|x| x == t) => None,
                Some(_) => bad("not a time in the request"),
                None => bad("not text"),
            },
        };
        if let Some(r) = err {
            return Check::fail(k, r, Some(call.clone()));
        }
    }
    if tool == "convert" && o.get("from") == o.get("to") {
        return Check::fail("to", "same currency".into(), Some(call));
    }
    Check {
        ok: true,
        field: None,
        reason: String::new(),
        call: Some(call),
    }
}

/// Byte offset in `text` where the value of `field` ends (the whole text if not found).
fn field_end(text: &str, field: &str) -> usize {
    let key = format!("\"{field}\"");
    let Some(p) = text.find(&key) else {
        return text.len();
    };
    let rest = &text[p + key.len()..];
    let mut depth_str = false;
    let mut seen_colon = false;
    for (i, c) in rest.char_indices() {
        match c {
            ':' if !seen_colon => seen_colon = true,
            '"' if seen_colon => depth_str = !depth_str,
            ',' | '}' if seen_colon && !depth_str => return p + key.len() + i,
            _ => {}
        }
    }
    text.len()
}

pub struct Runner<'a> {
    pub m: &'a Model,
    pub tk: &'a tokenizers::Tokenizer,
    pub kv: KvMode,
    pub max_tokens: usize,
    pub base: RunOpts,
}

/// Counters for one generation phase.
#[derive(Default, Clone, Copy)]
struct Cost {
    q2_tokens: usize,
    q4_tokens: usize,
    /// of those, tokens run in a batched prefill (one read of each expert for all of them)
    q2_prefill: usize,
    q4_prefill: usize,
    secs: f64,
}

impl Runner<'_> {
    fn opts(&self, p: Precision) -> RunOpts {
        RunOpts {
            decode: p,
            prefill_full: p == Precision::Full,
            ..self.base.clone()
        }
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.tk.decode(ids, true).unwrap_or_default()
    }

    fn stop(&self, out: &[u32]) -> bool {
        out.len() >= self.max_tokens || self.decode(out).contains('\n')
    }

    /// Greedy decode at `p` from `logits` (the session's next-token logits).
    fn generate(
        &self,
        s: &mut Session,
        mut logits: Vec<f32>,
        p: Precision,
        out: &mut Vec<u32>,
        c: &mut Cost,
    ) {
        let o = self.opts(p);
        while !self.stop(out) {
            let t = argmax(&logits);
            if self.m.cfg.eos.contains(&t) {
                break;
            }
            out.push(t);
            if self.stop(out) {
                break;
            }
            logits = self.m.forward(s, &[t], &o, false);
            match p {
                Precision::Full => c.q4_tokens += 1,
                _ => c.q2_tokens += 1,
            }
        }
    }

    fn prefill(
        &self,
        prefix: &Session,
        ids: &[u32],
        p: Precision,
        c: &mut Cost,
    ) -> (Session, Vec<f32>) {
        let mut s = prefix.clone();
        let logits = self.m.forward(&mut s, ids, &self.opts(p), false);
        match p {
            Precision::Full => {
                (c.q4_tokens, c.q4_prefill) = (c.q4_tokens + ids.len(), c.q4_prefill + ids.len())
            }
            _ => (c.q2_tokens, c.q2_prefill) = (c.q2_tokens + ids.len(), c.q2_prefill + ids.len()),
        }
        (s, logits)
    }

    /// One call at fixed precision.
    fn fixed(&self, prefix: &Session, req: &[u32], p: Precision) -> (Vec<u32>, Cost) {
        let mut c = Cost::default();
        let t = Instant::now();
        let (mut s, l) = self.prefill(prefix, req, p, &mut c);
        let mut out = Vec::new();
        self.generate(&mut s, l, p, &mut out, &mut c);
        c.secs = t.elapsed().as_secs_f64();
        (out, c)
    }

    /// Selective escalation after a failed 2-bit call `q2` (see the module docs). Returns the
    /// new output (None: abstained, 4-bit agrees up to the failing field), the first position
    /// where 4-bit disagrees, and the cost.
    fn escalate(
        &self,
        q4_prefix: &Session,
        req: &[u32],
        q2: &[u32],
        field: &str,
    ) -> (Option<Vec<u32>>, Option<usize>, Cost) {
        let mut c = Cost::default();
        let t = Instant::now();
        let text = self.decode(q2);
        let end = field_end(&text, field);
        // tokens up to and including the one that finishes the failing field
        let upto = (1..=q2.len())
            .find(|&k| self.decode(&q2[..k]).len() >= end)
            .unwrap_or(q2.len());
        let mut s = q4_prefix.clone();
        let base_len = s.kv.len;
        let mut ids = req.to_vec();
        ids.extend_from_slice(&q2[..upto.saturating_sub(1)]);
        let o = self.opts(Precision::Full);
        let logits = self.m.forward(&mut s, &ids, &o, true);
        c.q4_tokens += ids.len();
        c.q4_prefill += ids.len();
        let v = self.m.cfg.vocab;
        // logits row r predicts the token after ids[r]; q2[j] is predicted by row req.len()-1+j
        let div = (0..upto).find(|&j| {
            let r = req.len() - 1 + j;
            argmax(&logits[r * v..(r + 1) * v]) != q2[j]
        });
        let Some(j) = div else {
            c.secs = t.elapsed().as_secs_f64();
            return (None, None, c);
        };
        let keep = base_len + req.len() + j;
        s.kv.truncate(keep);
        s.tokens.truncate(keep);
        let r = req.len() - 1 + j;
        let mut out = q2[..j].to_vec();
        let next = logits[r * v..(r + 1) * v].to_vec();
        // the agreeing prefix is already in the KV; decode on at 4-bit from the disagreement
        let first = argmax(&next);
        if !self.m.cfg.eos.contains(&first) {
            out.push(first);
            if !self.stop(&out) {
                let l = self.m.forward(&mut s, &[first], &o, false);
                c.q4_tokens += 1;
                self.generate(&mut s, l, Precision::Full, &mut out, &mut c);
            }
        }
        c.secs = t.elapsed().as_secs_f64();
        (Some(out), Some(j), c)
    }

    /// Per-step escalation on low top-token probability (Precision on Demand, adapted).
    fn pod(&self, q2_prefix: &Session, req: &[u32], tau: f32) -> (Vec<u32>, Cost) {
        let mut c = Cost::default();
        let t0 = Instant::now();
        let (lo, hi) = (self.opts(Precision::Base), self.opts(Precision::Full));
        let (mut s, mut logits) = self.prefill(q2_prefix, req, Precision::Base, &mut c);
        let mut prev = *req.last().unwrap();
        let mut out = Vec::new();
        loop {
            if top_prob(&logits) < tau {
                // run the step that produced these logits again at 4-bit
                let n = s.kv.len - 1;
                s.kv.truncate(n);
                s.tokens.truncate(n);
                logits = self.m.forward(&mut s, &[prev], &hi, false);
                c.q4_tokens += 1;
            }
            let t = argmax(&logits);
            if self.m.cfg.eos.contains(&t) {
                break;
            }
            out.push(t);
            if self.stop(&out) {
                break;
            }
            logits = self.m.forward(&mut s, &[t], &lo, false);
            c.q2_tokens += 1;
            prev = t;
        }
        c.secs = t0.elapsed().as_secs_f64();
        (out, c)
    }
}

fn top_prob(logits: &[f32]) -> f32 {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    1.0 / logits.iter().map(|&x| (x - m).exp()).sum::<f32>()
}

fn record(r: &Runner, req: &str, out: &[u32], c: Cost) -> Value {
    let text = r.decode(out);
    let ch = check(req, &text);
    json!({
        "text": text.lines().next().unwrap_or("").trim(),
        "call": ch.call, "check_ok": ch.ok, "check_field": ch.field, "check_reason": ch.reason,
        "tokens": out.len(), "q2_tokens": c.q2_tokens, "q4_tokens": c.q4_tokens,
        "q2_prefill": c.q2_prefill, "q4_prefill": c.q4_prefill, "secs": c.secs,
    })
}

/// Run every task; one JSON line per task on `out`.
pub fn run(
    r: &Runner,
    prompt: &str,
    tasks: &[Value],
    taus: &[f32],
    out: &mut dyn std::io::Write,
) -> Result<()> {
    let enc = |s: &str| -> Result<Vec<u32>> {
        Ok(r.tk
            .encode(s, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()
            .to_vec())
    };
    let pre = enc(prompt)?;
    let mut prefixes = Vec::new();
    for p in [Precision::Base, Precision::Full] {
        let mut s = r.m.new_session(r.kv);
        r.m.forward(&mut s, &pre, &r.opts(p), false);
        prefixes.push(s);
    }
    let (q2p, q4p) = (&prefixes[0], &prefixes[1]);
    for (i, t) in tasks.iter().enumerate() {
        let req = t["request"].as_str().context("task without request")?;
        let ids = enc(&format!("Request: {req}\nCall:"))?;
        let (q2, c2) = r.fixed(q2p, &ids, Precision::Base);
        let (q4, c4) = r.fixed(q4p, &ids, Precision::Full);
        let q2rec = record(r, req, &q2, c2);
        let mut row = Map::new();
        row.insert("id".into(), t["id"].clone());
        row.insert("request".into(), json!(req));
        row.insert("gold".into(), t["gold"].clone());
        row.insert("request_tokens".into(), json!(ids.len()));
        if !q2rec["check_ok"].as_bool().unwrap() {
            let field = q2rec["check_field"].as_str().unwrap_or("call").to_string();
            let (sel, div, cs) = r.escalate(q4p, &ids, &q2, &field);
            let mut v = match &sel {
                Some(o) => record(r, req, o, cs),
                None => {
                    json!({"abstain": true, "q2_tokens": cs.q2_tokens, "q4_tokens": cs.q4_tokens, "q4_prefill": cs.q4_prefill, "secs": cs.secs})
                }
            };
            v["diverged_at"] = json!(div);
            row.insert("sel".into(), v);
        }
        row.insert("q2".into(), q2rec);
        row.insert("q4".into(), record(r, req, &q4, c4));
        for &tau in taus {
            let (o, c) = r.pod(q2p, &ids, tau);
            row.insert(format!("pod:{tau}"), record(r, req, &o, c));
        }
        writeln!(out, "{}", Value::Object(row))?;
        out.flush()?;
        eprintln!("task {}/{}", i + 1, tasks.len());
    }
    Ok(())
}

/// Plain greedy completions for the task benchmark (`tidal gen`): one JSON line per prompt with
/// the text and timings. Prompts that share a prefix reuse its KV blocks when the model's prefix
/// cache is on (as llama.cpp's server does with `cache_prompt`).
/// Runs with `r.base` exactly as given (precision, prefill rule, budget).
/// A prompt with a text `answer` also gets `answer_nll`, minus the log of the odds the model gives
/// that answer: two builds can be compared prompt by prompt with far fewer prompts than right and
/// wrong answers need.
/// `draft`: the most tokens guessed per pass ([`tidal_core::spec`]), 0 for none.
pub fn gen(
    r: &Runner,
    prompts: &[Value],
    draft: usize,
    out: &mut dyn std::io::Write,
) -> Result<()> {
    let o = &r.base;
    for (i, t) in prompts.iter().enumerate() {
        let prompt = t["prompt"].as_str().context("prompt missing")?;
        let max = t["max_tokens"].as_u64().unwrap_or(r.max_tokens as u64) as usize;
        let stop = t["stop"].as_str().unwrap_or("\n");
        let ids =
            r.tk.encode(prompt, false)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .get_ids()
                .to_vec();
        let b0 =
            r.m.store
                .stats
                .bytes_read
                .load(std::sync::atomic::Ordering::Relaxed);
        let t0 = Instant::now();
        let mut s = r.m.new_session(r.kv);
        let reused = r.m.reuse_prefix(&mut s, &ids);
        let mut logits = r.m.forward(&mut s, &ids[reused..], o, false);
        let tp = t0.elapsed().as_secs_f64();
        let mut nll = None;
        if let Some(answer) = t["answer"].as_str() {
            let gold =
                r.tk.encode(format!(" {answer}"), false)
                    .map_err(|e| anyhow::anyhow!("{e}"))?
                    .get_ids()
                    .to_vec();
            let mut rows = logits.clone();
            if gold.len() > 1 {
                rows.extend(r.m.forward(&mut s, &gold[..gold.len() - 1], o, true));
                s.rollback(ids.len());
            }
            let odds = rows.chunks(r.m.cfg.vocab).zip(&gold);
            nll = Some(-odds.map(|(row, &g)| logprob(row, g)).sum::<f64>());
        }
        let mut guess = Guesser::new(draft, &ids);
        let t1 = Instant::now();
        let mut outt: Vec<u32> = Vec::new();
        let mut text = String::new();
        while outt.len() < max {
            let tok = argmax(&logits);
            if r.m.cfg.eos.contains(&tok) {
                break;
            }
            outt.push(tok);
            text = r.decode(&outt);
            if text.contains(stop) || outt.len() >= max {
                break;
            }
            logits = r.m.next_logits(&mut s, tok, o, &mut guess);
        }
        if let Some(k) = text.find(stop) {
            text.truncate(k);
        }
        let td = t1.elapsed().as_secs_f64();
        let ssd =
            r.m.store
                .stats
                .bytes_read
                .load(std::sync::atomic::Ordering::Relaxed)
                - b0;
        writeln!(
            out,
            "{}",
            json!({"id": t["id"], "text": text, "answer_nll": nll, "prompt_tokens": ids.len(), "reused_tokens": reused,
                   "gen_tokens": outt.len(), "passes": guess.passes, "guessed_tokens": guess.guessed,
                   "prefill_secs": tp, "decode_secs": td, "ssd_bytes": ssd})
        )?;
        out.flush()?;
        eprintln!("prompt {}/{}", i + 1, prompts.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_are_read_in_both_clocks() {
        assert_eq!(times("at 7:30 pm on Friday"), vec!["19:30"]);
        assert_eq!(times("at 12 pm."), vec!["12:00"]);
        assert_eq!(times("at 12:15 am"), vec!["00:15"]);
        assert_eq!(times("at 18:45."), vec!["18:45"]);
        assert!(times("for 4 people").is_empty());
    }

    #[test]
    fn checks_catch_ungrounded_values_but_not_the_wrong_grounded_one() {
        let req =
            "Last time we were 6, but this time book a table for 4 at Sakura on Friday at 7 pm.";
        let ok = r#"{"tool": "book_table", "party_size": 4, "restaurant": "Sakura", "day": "Friday", "time": "19:00"}"#;
        assert!(check(req, ok).ok);
        let wrong_but_grounded = ok.replace("\"party_size\": 4", "\"party_size\": 6");
        assert!(
            check(req, &wrong_but_grounded).ok,
            "an independent check cannot know which"
        );
        let made_up = ok.replace("\"party_size\": 4", "\"party_size\": 5");
        let c = check(req, &made_up);
        assert_eq!((c.ok, c.field.as_deref()), (false, Some("party_size")));
        let c = check(req, &ok.replace("19:00", "17:00"));
        assert_eq!(c.field.as_deref(), Some("time"));
        assert_eq!(check(req, "{\"tool\": ").field.as_deref(), Some("call"));
    }

    #[test]
    fn derived_amounts_pass() {
        let req = "Split the $120 dinner bill evenly between 4 of us and send Sam one share.";
        let c = r#"{"tool": "send_money", "amount": 30, "to": "Sam", "note": "dinner"}"#;
        assert!(check(req, c).ok);
        let req = "Remind me to call mom in 2 hours.";
        assert!(
            check(
                req,
                r#"{"tool": "set_reminder", "minutes": 120, "text": "call mom"}"#
            )
            .ok
        );
        assert!(
            !check(
                req,
                r#"{"tool": "set_reminder", "minutes": 90, "text": "call mom"}"#
            )
            .ok
        );
    }

    #[test]
    fn field_end_finds_the_value() {
        let t = r#"{"tool": "x", "amount": 30, "to": "Sam"}"#;
        assert_eq!(
            &t[..field_end(t, "amount")],
            r#"{"tool": "x", "amount": 30"#
        );
        assert_eq!(
            &t[..field_end(t, "to")],
            r#"{"tool": "x", "amount": 30, "to": "Sam""#
        );
    }
}
