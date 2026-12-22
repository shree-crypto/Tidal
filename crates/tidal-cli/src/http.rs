// SPDX-License-Identifier: AGPL-3.0-only
//! The little HTTP/1.1 that `tidal serve` needs: one request per connection (every response
//! closes it), `Content-Length` bodies, JSON replies and server-sent events. Written on the
//! standard library so the server adds no dependency; it binds to loopback only.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;

/// Largest request head (request line and headers) accepted.
const MAX_HEAD: usize = 16 << 10;
/// Largest request body accepted.
pub const MAX_BODY: usize = 8 << 20;

/// A parsed request.
pub struct Request {
    pub method: String,
    /// Path without the query string.
    pub path: String,
    /// Header names lower-cased.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

/// Why a request could not be read: the status to answer with and a message.
pub struct BadRequest(pub u16, pub String);

/// Read one request. `Err(None)` means the client closed before sending anything.
pub fn read_request(s: &TcpStream) -> Result<Request, Option<BadRequest>> {
    let bad = |c: u16, m: &str| Some(BadRequest(c, m.into()));
    let mut r = BufReader::new(s);
    let mut head = 0usize;
    let mut line = String::new();
    let mut next_line =
        |r: &mut BufReader<&TcpStream>, line: &mut String| -> Result<usize, Option<BadRequest>> {
            line.clear();
            let n = r
                .by_ref()
                .take((MAX_HEAD - head) as u64 + 1)
                .read_line(line)
                .map_err(|_| None)?;
            head += n;
            if head > MAX_HEAD {
                return Err(bad(431, "request head too large"));
            }
            Ok(n)
        };
    if next_line(&mut r, &mut line)? == 0 {
        return Err(None);
    }
    let mut parts = line.split_whitespace();
    let (method, target) = match (parts.next(), parts.next(), parts.next()) {
        (Some(m), Some(t), Some(v)) if v.starts_with("HTTP/1.") => (m.to_string(), t.to_string()),
        _ => return Err(bad(400, "malformed request line")),
    };
    let path = target.split('?').next().unwrap_or("").to_string();
    let mut headers = Vec::new();
    loop {
        if next_line(&mut r, &mut line)? == 0 {
            return Err(bad(400, "headers cut short"));
        }
        let l = line.trim_end_matches(['\r', '\n']);
        if l.is_empty() {
            break;
        }
        let Some((k, v)) = l.split_once(':') else {
            return Err(bad(400, "malformed header"));
        };
        headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
    }
    let mut req = Request {
        method,
        path,
        headers,
        body: Vec::new(),
    };
    if req.header("transfer-encoding").is_some() {
        // shortcut: no chunked request bodies; every HTTP client library sends Content-Length
        return Err(bad(411, "send the body with Content-Length"));
    }
    let len: usize = match req.header("content-length") {
        None => 0,
        Some(v) => v.parse().map_err(|_| bad(400, "bad Content-Length"))?,
    };
    if len > MAX_BODY {
        return Err(bad(413, "request body too large"));
    }
    if len > 0
        && req
            .header("expect")
            .is_some_and(|e| e.eq_ignore_ascii_case("100-continue"))
    {
        let mut w: &TcpStream = r.get_ref();
        w.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .map_err(|_| None)?;
    }
    req.body = vec![0; len];
    r.read_exact(&mut req.body)
        .map_err(|_| bad(400, "body shorter than Content-Length"))?;
    Ok(req)
}

fn reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        410 => "Gone",
        411 => "Length Required",
        413 => "Payload Too Large",
        422 => "Unprocessable Content",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Error",
    }
}

/// Write a whole JSON response and close.
pub fn json(s: &TcpStream, code: u16, v: &serde_json::Value) -> io::Result<()> {
    let mut s = s;
    json_with(s, code, v, &[])?;
    s.flush()
}

/// Write a whole JSON response with extra headers.
pub fn json_with(
    s: &TcpStream,
    code: u16,
    v: &serde_json::Value,
    extra: &[(&str, &str)],
) -> io::Result<()> {
    let body = v.to_string();
    let mut h = format!(
        "HTTP/1.1 {code} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        reason(code),
        body.len()
    );
    for (k, v) in extra {
        h.push_str(&format!("{k}: {v}\r\n"));
    }
    h.push_str("\r\n");
    let mut s = s;
    s.write_all(h.as_bytes())?;
    s.write_all(body.as_bytes())
}

/// An error in the OpenAI shape, which llama.cpp's server also uses.
pub fn error(s: &TcpStream, code: u16, msg: &str) -> io::Result<()> {
    let kind = match code {
        400 | 411 | 413 | 422 | 431 => "invalid_request_error",
        404 => "not_found_error",
        503 => "unavailable_error",
        504 => "timeout_error",
        _ => "server_error",
    };
    let v = serde_json::json!({"error": {"code": code, "message": msg, "type": kind}});
    if code == 503 {
        json_with(s, code, &v, &[("Retry-After", "1")])
    } else {
        json(s, code, &v)
    }
}

/// Start a server-sent event stream; the body runs until the connection closes.
pub fn start_events(mut s: &TcpStream) -> io::Result<()> {
    s.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
    )
}

/// One `data:` event.
pub fn event(mut s: &TcpStream, data: &str) -> io::Result<()> {
    s.write_all(format!("data: {data}\n\n").as_bytes())?;
    s.flush()
}

/// Whether the client is still connected. A closed socket reads as end of file at once; an
/// open one would block, so look without blocking.
pub fn client_alive(s: &TcpStream) -> bool {
    if s.set_nonblocking(true).is_err() {
        return false;
    }
    let alive = match s.peek(&mut [0u8; 1]) {
        Ok(0) => false,
        Ok(_) => true,
        Err(e) => e.kind() == io::ErrorKind::WouldBlock,
    };
    s.set_nonblocking(false).is_ok() && alive
}

/// What a response wrote, so a retried request with the same idempotency key can get it again.
#[derive(Clone, Debug, Default)]
pub enum Recording {
    #[default]
    None,
    Json(u16, String),
    /// A server-sent event stream: the `data:` payloads in order.
    Events(Vec<String>),
}

/// A response being written to a client, and optionally recorded. After a failed write
/// (the client left) it keeps recording without writing.
pub struct Out<'a> {
    pub s: &'a TcpStream,
    /// Record the response (the request has an idempotency key).
    pub keyed: bool,
    broken: bool,
    pub rec: Recording,
}

impl<'a> Out<'a> {
    pub fn new(s: &'a TcpStream, keyed: bool) -> Self {
        Self {
            s,
            keyed,
            broken: false,
            rec: Recording::None,
        }
    }

    fn write(&mut self, f: impl FnOnce(&TcpStream) -> io::Result<()>) -> bool {
        if !self.broken && f(self.s).is_err() {
            self.broken = true;
        }
        !self.broken
    }

    pub fn json(&mut self, code: u16, v: &serde_json::Value) -> bool {
        if self.keyed {
            self.rec = Recording::Json(code, v.to_string());
        }
        self.write(|s| json(s, code, v))
    }

    pub fn error(&mut self, code: u16, msg: &str) -> bool {
        if self.keyed {
            // errors are not replayed: a retry runs again
            self.rec = Recording::None;
        }
        self.write(|s| error(s, code, msg))
    }

    pub fn start_events(&mut self) -> bool {
        if self.keyed {
            self.rec = Recording::Events(Vec::new());
        }
        self.write(start_events)
    }

    pub fn event(&mut self, data: &str) -> bool {
        if let Recording::Events(v) = &mut self.rec {
            v.push(data.to_string());
        }
        self.write(|s| event(s, data))
    }
}

/// Send a recorded response again.
pub fn replay(s: &TcpStream, r: &Recording) -> io::Result<()> {
    match r {
        Recording::None => error(s, 500, "nothing was recorded"),
        Recording::Json(code, body) => {
            let mut w = s;
            write!(
                w,
                "HTTP/1.1 {code} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nIdempotent-Replay: true\r\nConnection: close\r\n\r\n{body}",
                reason(*code),
                body.len()
            )?;
            w.flush()
        }
        Recording::Events(v) => {
            let mut w = s;
            w.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nIdempotent-Replay: true\r\nConnection: close\r\n\r\n",
            )?;
            for d in v {
                event(s, d)?;
            }
            Ok(())
        }
    }
}
