// SPDX-License-Identifier: AGPL-3.0-only
//! OpenAI-compatible `POST /v1/chat/completions` and `GET /v1/models`.
//!
//! Messages are turned into a prompt with the model's own chat template, rendered the way
//! Hugging Face transformers' `apply_chat_template` does (Jinja with `trim_blocks`,
//! `lstrip_blocks`, loop controls, `raise_exception`, `strftime_now` and a Python-style
//! `tojson`), using minijinja. Tools are passed to the template; tool calls in the reply are
//! parsed from the two common formats (Hermes/Qwen `<tool_call>{...}</tool_call>` and Mistral
//! `[TOOL_CALLS] [...]`) into OpenAI `tool_calls`.

use super::{check_len, drive, gen_params, new_job, num, parse_body, Event, Shared, Summary};
use crate::http::{self, Out, Request};
use anyhow::{Context, Result};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::{json, Map, Value};
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use tokenizers::Tokenizer;

/// Markers that start a tool call in the model's output.
const TOOL_MARKERS: [&str; 2] = ["<tool_call>", "[TOOL_CALLS]"];

/// A compiled chat template and the special tokens it may refer to.
pub struct Template {
    env: Environment<'static>,
    bos: String,
    eos: String,
}

/// A `tokenizer_config.json` token entry: a string or `{"content": ...}`.
fn token_str(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(o)) => o
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        _ => String::new(),
    }
}

impl Template {
    /// The template from `file`, else the pack's `chat_template.jinja`, else the
    /// `chat_template` in its `tokenizer_config.json`. `None` if there is none.
    pub fn load(pack: &Path, file: Option<&str>) -> Result<Option<Self>> {
        let cfg: Value = std::fs::read_to_string(pack.join("tokenizer_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(Value::Null);
        let src = if let Some(f) = file {
            Some(std::fs::read_to_string(f).with_context(|| format!("read {f}"))?)
        } else if let Ok(s) = std::fs::read_to_string(pack.join("chat_template.jinja")) {
            Some(s)
        } else {
            match cfg.get("chat_template") {
                Some(Value::String(s)) => Some(s.clone()),
                // a list of named templates: take "default", else the first
                Some(Value::Array(a)) => a
                    .iter()
                    .find(|t| t["name"] == "default")
                    .or(a.first())
                    .and_then(|t| t["template"].as_str())
                    .map(String::from),
                _ => None,
            }
        };
        let Some(src) = src else { return Ok(None) };
        Ok(Some(Self::new(
            src,
            token_str(cfg.get("bos_token")),
            token_str(cfg.get("eos_token")),
        )?))
    }

    pub fn new(src: String, bos: String, eos: String) -> Result<Self> {
        let mut env = Environment::new();
        // the same settings transformers compiles chat templates with
        env.set_syntax(
            minijinja::syntax::SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .expect("default delimiters"),
        );
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", |fmt: String| strftime_now(&fmt));
        env.add_filter(
            "tojson",
            |v: minijinja::Value, indent: Option<usize>| -> Result<String, Error> {
                let j = serde_json::to_value(&v)
                    .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
                Ok(py_json(&j, indent, 0))
            },
        );
        env.add_template_owned("chat", generation_blocks(&src))
            .context("compile the chat template")?;
        Ok(Self { env, bos, eos })
    }

    /// Render the prompt for `messages`; `reply` ends it with the start of the assistant's turn.
    pub fn render(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        extra: &Map<String, Value>,
        reply: bool,
    ) -> Result<String, String> {
        let mut ctx = Map::new();
        ctx.insert("messages".into(), messages.into());
        if let Some(t) = tools {
            ctx.insert("tools".into(), t.clone());
        }
        ctx.insert("add_generation_prompt".into(), reply.into());
        ctx.insert("bos_token".into(), self.bos.clone().into());
        ctx.insert("eos_token".into(), self.eos.clone().into());
        for (k, v) in extra {
            ctx.insert(k.clone(), v.clone());
        }
        let t = self.env.get_template("chat").map_err(|e| e.to_string())?;
        t.render(minijinja::value::Serde(ctx))
            .map_err(|e| format!("chat template: {e}"))
    }
}

/// transformers' `{% generation %}...{% endgeneration %}` (it marks assistant tokens for
/// training masks and renders its body unchanged) as `{% if true %}...{% endif %}`, keeping any
/// whitespace control.
fn generation_blocks(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(i) = rest.find("{%") {
        let Some(j) = rest[i..].find("%}") else { break };
        let tag = &rest[i..i + j + 2];
        let word =
            tag[2..tag.len() - 2].trim_matches(|c: char| c == '-' || c == '+' || c.is_whitespace());
        out.push_str(&rest[..i]);
        match word {
            "generation" => out.push_str(&tag.replacen("generation", "if true", 1)),
            "endgeneration" => out.push_str(&tag.replacen("endgeneration", "endif", 1)),
            _ => out.push_str(tag),
        }
        rest = &rest[i + j + 2..];
    }
    out.push_str(rest);
    out
}

/// `json.dumps(v, ensure_ascii=False, indent=indent)`, which is what transformers' `tojson` does.
fn py_json(v: &Value, indent: Option<usize>, depth: usize) -> String {
    let (nl, pad, inner, sep) = match indent {
        Some(n) => (
            "\n",
            " ".repeat(n * depth),
            " ".repeat(n * (depth + 1)),
            ",",
        ),
        None => ("", String::new(), String::new(), ", "),
    };
    match v {
        Value::Array(a) if !a.is_empty() => {
            let items: Vec<String> = a
                .iter()
                .map(|x| format!("{inner}{}", py_json(x, indent, depth + 1)))
                .collect();
            format!("[{nl}{}{nl}{pad}]", items.join(&format!("{sep}{nl}")))
        }
        Value::Object(o) if !o.is_empty() => {
            let items: Vec<String> = o
                .iter()
                .map(|(k, x)| {
                    format!(
                        "{inner}{}: {}",
                        Value::String(k.clone()),
                        py_json(x, indent, depth + 1)
                    )
                })
                .collect();
            format!("{{{nl}{}{nl}{pad}}}", items.join(&format!("{sep}{nl}")))
        }
        other => other.to_string(),
    }
}

/// The few `strftime` fields chat templates use for today's date (UTC).
fn strftime_now(fmt: &str) -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    // days to civil date (Howard Hinnant's algorithm)
    let z = secs.div_euclid(86400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let name = MONTHS[(m - 1) as usize];
    fmt.replace("%d", &format!("{d:02}"))
        .replace("%m", &format!("{m:02}"))
        .replace("%Y", &y.to_string())
        .replace("%B", name)
        .replace("%b", &name[..3])
}

/// OpenAI messages as chat templates expect them: text parts joined into one string, and tool
/// call arguments given as JSON strings parsed into objects (as vLLM does).
fn prepare_messages(m: &Value) -> Result<Vec<Value>, String> {
    let arr = m
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or("messages must be a non-empty array")?;
    let mut out = Vec::with_capacity(arr.len());
    for msg in arr {
        let mut o = msg
            .as_object()
            .cloned()
            .ok_or("each message must be an object")?;
        if !o.get("role").is_some_and(Value::is_string) {
            return Err("each message needs a role".into());
        }
        if let Some(Value::Array(parts)) = o.get("content") {
            let mut text = String::new();
            for p in parts {
                match (p["type"].as_str(), p["text"].as_str()) {
                    (Some("text"), Some(t)) => text.push_str(t),
                    _ => return Err("only text content parts are supported".into()),
                }
            }
            o.insert("content".into(), text.into());
        }
        if let Some(Value::Array(calls)) = o.get_mut("tool_calls") {
            for c in calls {
                if let Some(args) = c.pointer_mut("/function/arguments") {
                    if let Some(parsed) = args.as_str().and_then(|s| serde_json::from_str(s).ok()) {
                        *args = parsed;
                    }
                }
            }
        }
        out.push(Value::Object(o));
    }
    Ok(out)
}

/// Which messages a conversation keeps in a context of `budget` tokens: everything up to the
/// first user message, and everything from the returned index on (that same point if nothing is
/// dropped). `tokens` holds each message's size.
///
/// The conversation is replayed from its start: whenever it outgrows `budget`, the oldest turns
/// go until `to * budget` is left, and that cut stays until the budget is full again. So the
/// prompt's beginning changes once per many turns, not on every turn. This is the trimming rule of
/// ESPA's Log-Structured Context (arXiv 2612.29160, section 3.3). Added here: the cut depends only
/// on the messages, not on server state, and it is made after an assistant message once a tenth
/// of the budget or less is free. So the server knows the next prompt's beginning as soon as its
/// reply ends, and can run it while the client's tool does (see [`Convo::after`]).
///
/// Cuts fall before assistant messages, so a tool result never loses its call and user and
/// assistant turns still alternate.
fn trim(msgs: &[Value], tokens: &[usize], budget: usize, to: f64) -> (usize, usize) {
    let assistant = |i: usize| msgs[i]["role"] == "assistant";
    let first = msgs.iter().position(|m| m["role"] == "user");
    let head = first.map_or(msgs.len(), |i| i + 1);
    let mut start = head;
    let mut total: usize = tokens[..head].iter().sum();
    for i in head..msgs.len() {
        total += tokens[i];
        let room = if assistant(i) {
            budget / 10 * 9
        } else {
            budget
        };
        while total > room {
            let (mut left, mut cut) = (total, start);
            for c in start + 1..=i {
                left -= tokens[c - 1];
                if assistant(c) {
                    cut = c;
                    if left as f64 <= to * budget as f64 {
                        break;
                    }
                }
            }
            if cut == start {
                break; // nothing left to drop
            }
            total -= tokens[start..cut].iter().sum::<usize>();
            start = cut;
        }
    }
    (head, start)
}

/// A conversation and what turns it into a prompt.
struct Convo {
    tk: Arc<Tokenizer>,
    tpl: Arc<Template>,
    /// all messages of the request, as the template takes them
    msgs: Vec<Value>,
    tools: Option<Value>,
    extra: Map<String, Value>,
    /// tokens a conversation may fill, and the share a trimmed one keeps (0: never trim)
    budget: usize,
    trim_to: f64,
}

impl Convo {
    fn ids(&self, text: &str) -> Result<Vec<u32>, String> {
        let e = self.tk.encode(text, false);
        Ok(e.map_err(|e| format!("tokenizer: {e}"))?.get_ids().to_vec())
    }

    /// The prompt's tokens and how many messages were dropped to fit it. `reply`: end with the
    /// start of the assistant's turn.
    fn prompt(&self, reply: bool) -> Result<(Vec<u32>, usize), String> {
        let (mut head, mut start) = (0, 0);
        if self.trim_to > 0.0 {
            let size = |v: &Value| {
                let text = v.as_str().map_or_else(|| v.to_string(), String::from);
                self.ids(&text).map_or(0, |ids| ids.len())
            };
            // the template's own words around a message: about 8 tokens
            let of = |m: &Value| 8 + size(&m["content"]) + m.get("tool_calls").map_or(0, size);
            let mut tokens: Vec<usize> = self.msgs.iter().map(of).collect();
            tokens[0] += self.tools.as_ref().map_or(0, size);
            (head, start) = trim(&self.msgs, &tokens, self.budget, self.trim_to);
        }
        let kept = [&self.msgs[..head], &self.msgs[start..]].concat();
        // the template writes any BOS token itself
        let text = self
            .tpl
            .render(&kept, self.tools.as_ref(), &self.extra, reply)?;
        Ok((self.ids(&text)?, start - head))
    }

    /// How the next prompt begins once the client has added this reply `text` to the
    /// conversation: everything up to the message that is still to come.
    fn after(mut self, text: &str) -> Vec<u32> {
        let (msg, _) = reply_message(text, self.tools.is_some());
        let Ok(mut msg) = prepare_messages(&json!([msg])) else {
            return Vec::new();
        };
        self.msgs.append(&mut msg);
        self.prompt(false).map_or(Vec::new(), |p| p.0)
    }
}

/// The assistant message for a finished reply, and its tool calls.
fn reply_message(text: &str, tools: bool) -> (Value, Vec<Value>) {
    let (content, calls) = if tools {
        parse_tool_calls(text)
    } else {
        (text.to_string(), vec![])
    };
    let mut msg = json!({"role": "assistant", "content": content});
    if !calls.is_empty() {
        if content.is_empty() {
            msg["content"] = Value::Null;
        }
        msg["tool_calls"] = calls.clone().into();
    }
    (msg, calls)
}

static IDS: AtomicU64 = AtomicU64::new(0);

/// A fresh id such as `chatcmpl-...` or `call_...`.
pub fn fresh_id(prefix: &str) -> String {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut s = t ^ IDS
        .fetch_add(1, Relaxed)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let a = super::next_u64(&mut s);
    let b = super::next_u64(&mut s);
    format!("{prefix}{a:016x}{:08x}", b as u32)
}

fn now_s() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Split model output into content and OpenAI tool calls.
pub fn parse_tool_calls(text: &str) -> (String, Vec<Value>) {
    let Some((at, marker)) = TOOL_MARKERS
        .iter()
        .filter_map(|m| text.find(m).map(|i| (i, *m)))
        .min()
    else {
        return (text.to_string(), vec![]);
    };
    let content = text[..at].trim_end().to_string();
    let mut calls = Vec::new();
    let mut push = |v: &Value| {
        let Some(name) = v["name"].as_str() else {
            return;
        };
        let args = v
            .get("arguments")
            .or(v.get("parameters"))
            .cloned()
            .unwrap_or(json!({}));
        let args = match args {
            Value::String(s) => s,
            o => o.to_string(),
        };
        calls.push(json!({
            "id": fresh_id("call_"),
            "type": "function",
            "function": {"name": name, "arguments": args},
        }));
    };
    let rest = &text[at..];
    if marker == "<tool_call>" {
        for block in rest.split("<tool_call>").skip(1) {
            let body = block.split("</tool_call>").next().unwrap_or("").trim();
            if let Ok(v) = serde_json::from_str::<Value>(body) {
                push(&v);
            }
        }
    } else if let Ok(v) = serde_json::from_str::<Value>(rest[marker.len()..].trim()) {
        match v {
            Value::Array(a) => a.iter().for_each(&mut push),
            o => push(&o),
        }
    }
    if calls.is_empty() {
        // no parsable call: give the text back unchanged
        return (text.to_string(), vec![]);
    }
    (content, calls)
}

/// Streams content but holds back anything that may be a tool-call marker, and everything
/// after one.
#[derive(Default)]
struct Gate {
    buf: String,
    sent: usize,
    closed: bool,
}

impl Gate {
    /// Add text; return what can go out now.
    fn push(&mut self, t: &str) -> String {
        self.buf.push_str(t);
        if self.closed {
            return String::new();
        }
        if let Some(i) = TOOL_MARKERS.iter().filter_map(|m| self.buf.find(m)).min() {
            self.closed = true;
            let out = self.buf[self.sent..i.max(self.sent)].to_string();
            self.sent = i.max(self.sent);
            return out;
        }
        // hold back a tail that could be the start of a marker
        let mut upto = self.buf.len();
        for m in TOOL_MARKERS {
            for k in (1..m.len()).rev() {
                if self.buf.ends_with(&m[..k]) {
                    upto = upto.min(self.buf.len() - k);
                    break;
                }
            }
        }
        let upto = upto.max(self.sent);
        let out = self.buf[self.sent..upto].to_string();
        self.sent = upto;
        out
    }
}

/// OpenAI's finish reasons; the engine's own reason goes in `tidal_finish`.
fn finish_reason(sm: &Summary, tools: bool) -> &'static str {
    match sm.finish {
        _ if tools => "tool_calls",
        "length" | "deadline" => "length",
        _ => "stop",
    }
}

fn usage(sm: &Summary, dropped: usize) -> Value {
    let mut u = json!({
        "prompt_tokens": sm.prompt_tokens,
        "completion_tokens": sm.completion_tokens,
        "total_tokens": sm.prompt_tokens + sm.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": sm.cached_tokens},
    });
    if dropped > 0 {
        u["tidal_dropped_messages"] = dropped.into();
    }
    u
}

/// `GET /v1/models`
pub fn models(s: &TcpStream, sh: &Shared) -> std::io::Result<()> {
    http::json(
        s,
        200,
        &json!({"object": "list", "data": [{
            "id": sh.model_name, "object": "model", "created": 0, "owned_by": "tidal",
        }]}),
    )
}

/// `POST /v1/chat/completions`
pub fn chat(out: &mut Out, sh: &Shared, req: &Request) {
    let Some(b) = parse_body(out, req) else {
        return;
    };
    let Some(tpl) = &sh.chat else {
        out.error(
            400,
            "this pack has no chat template; start the server with --chat-template FILE",
        );
        return;
    };
    let tools = b
        .get("tools")
        .filter(|t| t.as_array().is_some_and(|a| !a.is_empty()))
        .filter(|_| b.get("tool_choice").and_then(Value::as_str) != Some("none"));
    let mut dropped = 0;
    let built = (|| {
        if num(&b, &["n"], 1.0)? != 1.0 {
            return Err("only n = 1 is supported".to_string());
        }
        let extra = b.get("chat_template_kwargs").and_then(Value::as_object);
        let convo = Convo {
            tk: sh.tk.clone(),
            tpl: tpl.clone(),
            msgs: prepare_messages(b.get("messages").unwrap_or(&Value::Null))?,
            tools: tools.cloned(),
            extra: extra.cloned().unwrap_or_default(),
            // room for a reply; fixed, so the cut does not move with each request's own limit
            budget: sh.ctx - sh.default_max_tokens.min(sh.ctx / 4),
            trim_to: sh.trim_to,
        };
        let (ids, gone) = convo.prompt(true)?;
        dropped = gone;
        check_len(sh, ids.len())?;
        let mut p = gen_params(sh, &b, 1.0, &["max_completion_tokens", "max_tokens"])?;
        p.max_tokens = p.max_tokens.min(sh.ctx - ids.len());
        let mut pending = new_job(sh, &b, ids, p)?;
        if sh.ahead && pending.job.session.is_some() {
            pending.job.next = Some(Box::new(|text: &str| convo.after(text)));
        }
        Ok(pending)
    })();
    let p = match built {
        Ok(p) => p,
        Err(m) => {
            out.error(400, &m);
            return;
        }
    };
    let stream = b.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = b
        .pointer("/stream_options/include_usage")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let id = fresh_id("chatcmpl-");
    let created = now_s();
    let model = sh.model_name.clone();
    let chunk = |delta: Value, finish: Value| {
        json!({
            "id": id, "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        })
        .to_string()
    };
    let mut started = false;
    let mut gate = Gate::default();
    drive(out, sh, p, |out, ev| match ev {
        Event::Error { code, msg } => out.error(code, &msg),
        Event::Done(sm) if !stream => {
            let (msg, calls) = reply_message(&sm.text, tools.is_some());
            out.json(
                200,
                &json!({
                    "id": id, "object": "chat.completion", "created": created,
                    "model": model,
                    "choices": [{"index": 0, "message": msg,
                                 "finish_reason": finish_reason(&sm, !calls.is_empty())}],
                    "usage": usage(&sm, dropped),
                    "tidal_finish": sm.finish,
                }),
            )
        }
        _ if !stream => true,
        ev => {
            if !started {
                started = true;
                out.start_events();
                out.event(&chunk(
                    json!({"role": "assistant", "content": ""}),
                    Value::Null,
                ));
            }
            match ev {
                Event::Delta { text, .. } => {
                    let o = if tools.is_some() {
                        gate.push(&text)
                    } else {
                        text
                    };
                    o.is_empty() || out.event(&chunk(json!({"content": o}), Value::Null))
                }
                Event::Done(sm) => {
                    let calls = if tools.is_some() {
                        parse_tool_calls(&sm.text).1
                    } else {
                        vec![]
                    };
                    if calls.is_empty() && tools.is_some() {
                        // held-back text that was not a tool call after all
                        let rest = sm.text.get(gate.sent..).unwrap_or("");
                        if !rest.is_empty() {
                            out.event(&chunk(json!({"content": rest}), Value::Null));
                        }
                    }
                    if !calls.is_empty() {
                        let deltas: Vec<Value> = calls
                            .iter()
                            .enumerate()
                            .map(|(i, c)| {
                                let mut c = c.clone();
                                c["index"] = i.into();
                                c
                            })
                            .collect();
                        out.event(&chunk(json!({"tool_calls": deltas}), Value::Null));
                    }
                    let fin = finish_reason(&sm, !calls.is_empty());
                    out.event(&chunk(json!({}), fin.into()));
                    if include_usage {
                        out.event(
                            &json!({"id": id, "object": "chat.completion.chunk",
                                    "created": created, "model": model, "choices": [],
                                    "usage": usage(&sm, dropped)})
                            .to_string(),
                        );
                    }
                    out.event("[DONE]")
                }
                Event::Error { .. } => unreachable!(),
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_style_json() {
        let v = json!({"name": "f", "p": {"a": [1, 2], "b": "é<"}, "e": {}});
        assert_eq!(
            py_json(&v, None, 0),
            r#"{"name": "f", "p": {"a": [1, 2], "b": "é<"}, "e": {}}"#
        );
        assert_eq!(
            py_json(&json!({"a": [1]}), Some(2), 0),
            "{\n  \"a\": [\n    1\n  ]\n}"
        );
    }

    #[test]
    fn renders_a_chatml_template_with_tools() {
        // the shape of Qwen's template: tools, tool calls and tool replies
        let src = r#"{%- if tools %}<|im_start|>system
{% for tool in tools %}{{ tool | tojson }}
{% endfor %}<|im_end|>
{% endif %}
{%- for message in messages %}
{%- if message.role == "assistant" and message.tool_calls %}<|im_start|>assistant
{% for tc in message.tool_calls %}{% set tc = tc.function %}<tool_call>
{"name": "{{ tc.name }}", "arguments": {{ tc.arguments | tojson }}}
</tool_call>{% endfor %}<|im_end|>
{% else %}<|im_start|>{{ message.role }}
{{ message.content | trim }}<|im_end|>
{% endif %}
{%- endfor %}
{%- if add_generation_prompt %}<|im_start|>assistant
{% endif %}"#;
        let t = Template::new(src.into(), String::new(), "<|im_end|>".into()).unwrap();
        let msgs = prepare_messages(&json!([
            {"role": "user", "content": [{"type": "text", "text": " Weather? "}]},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function",
              "function": {"name": "get", "arguments": "{\"city\": \"Gangtok\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "12C"},
        ]))
        .unwrap();
        let tools = json!([{"type": "function", "function": {"name": "get"}}]);
        let out = t.render(&msgs, Some(&tools), &Map::new(), true).unwrap();
        assert_eq!(
            out,
            "<|im_start|>system\n{\"type\": \"function\", \"function\": {\"name\": \"get\"}}\n<|im_end|>\n\
             <|im_start|>user\nWeather?<|im_end|>\n\
             <|im_start|>assistant\n<tool_call>\n{\"name\": \"get\", \"arguments\": {\"city\": \"Gangtok\"}}\n</tool_call><|im_end|>\n\
             <|im_start|>tool\n12C<|im_end|>\n<|im_start|>assistant\n"
        );
        // raise_exception surfaces as an error
        let bad = Template::new(
            "{{ raise_exception('no') }}".into(),
            String::new(),
            String::new(),
        )
        .unwrap();
        assert!(bad
            .render(&msgs, None, &Map::new(), true)
            .unwrap_err()
            .contains("no"));
    }

    /// Real templates (Qwen3-MoE, Mixtral-Instruct, OLMoE-Instruct) give exactly the prompt
    /// transformers' `apply_chat_template` gives; the fixture holds both.
    #[test]
    fn real_templates_match_transformers() {
        let fx: Value =
            serde_json::from_str(include_str!("../../tests/chat_templates.json")).unwrap();
        let cases = fx["cases"].as_array().unwrap();
        assert!(cases.len() >= 6);
        for c in cases {
            let t = &fx["templates"][c["dir"].as_str().unwrap()];
            let tpl = Template::new(
                t["template"].as_str().unwrap().into(),
                t["bos_token"].as_str().unwrap().into(),
                t["eos_token"].as_str().unwrap().into(),
            )
            .unwrap();
            let msgs = prepare_messages(&c["messages"]).unwrap();
            let tools = c.get("tools").filter(|t| !t.is_null());
            let got = tpl
                .render(&msgs, tools, c["kwargs"].as_object().unwrap(), true)
                .unwrap();
            assert_eq!(got, c["expected"].as_str().unwrap(), "{}", c["dir"]);
        }
    }

    #[test]
    fn tool_calls_are_parsed_from_both_formats() {
        let (c, calls) = parse_tool_calls(
            "Let me check.\n<tool_call>\n{\"name\": \"get\", \"arguments\": {\"city\": \"Gangtok\"}}\n</tool_call>\n<tool_call>{\"name\": \"t\", \"arguments\": {}}</tool_call>",
        );
        assert_eq!(c, "Let me check.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["function"]["name"], "get");
        assert_eq!(calls[0]["function"]["arguments"], "{\"city\":\"Gangtok\"}");
        assert!(calls[0]["id"].as_str().unwrap().starts_with("call_"));
        assert_ne!(calls[0]["id"], calls[1]["id"]);
        let (c, calls) =
            parse_tool_calls("[TOOL_CALLS] [{\"name\": \"f\", \"arguments\": {\"x\": 1}}]");
        assert_eq!((c.as_str(), calls.len()), ("", 1));
        // not a call: the text stays
        let (c, calls) = parse_tool_calls("use <tool_call> tags");
        assert_eq!((c.as_str(), calls.len()), ("use <tool_call> tags", 0));
    }

    #[test]
    fn trimming_is_rare_keeps_calls_with_results_and_needs_no_state() {
        let mut msgs = vec![json!({"role": "system"}), json!({"role": "user"})];
        let mut last = 2;
        let mut cuts = 0;
        for turn in 0..40 {
            for r in ["assistant", "tool", "tool"] {
                msgs.push(json!({"role": r}));
            }
            let sizes = vec![10; msgs.len()];
            let (head, start) = trim(&msgs, &sizes, 300, 0.6);
            assert_eq!(head, 2);
            // the reply already decides the cut: the tool results after it (20 of 300) do not
            let reply = msgs.len() - 2;
            assert_eq!(trim(&msgs[..reply], &sizes[..reply], 300, 0.6), (2, start));
            assert!(start == 2 || msgs[start]["role"] == "assistant");
            let kept = head + msgs.len() - start;
            assert!(kept <= 30, "turn {turn}: {kept} messages kept");
            assert!(start >= last);
            cuts += usize::from(start > last);
            last = start;
        }
        // 122 messages through a room for 30, cut to about 18 each time
        assert!((6..=10).contains(&cuts), "{cuts} cuts");
        // fits: nothing goes; no user message: nothing can
        assert_eq!(trim(&msgs[..5], &[10; 5], 300, 0.6), (2, 2));
        assert_eq!(trim(&msgs[2..4], &[900; 2], 300, 0.6), (2, 2));
        // one message over the budget by itself stays, for the length check to refuse
        assert_eq!(trim(&msgs[..5], &[10, 10, 10, 10, 900], 300, 0.6), (2, 2));
    }

    #[test]
    fn the_gate_holds_back_markers() {
        let mut g = Gate::default();
        assert_eq!(g.push("Hello <"), "Hello ");
        assert_eq!(g.push("b>"), "<b>");
        assert_eq!(g.push(" ok <tool_"), " ok ");
        assert_eq!(g.push("call>{\"name\""), "");
        assert_eq!(g.push("...}"), "");
        assert!(g.closed);
    }

    #[test]
    fn dates() {
        let d = strftime_now("%d %b %Y");
        assert_eq!(d.len(), 11, "{d}");
        assert!(d[7..].parse::<u32>().unwrap() >= 2026, "{d}");
    }
}
