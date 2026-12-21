//! HTTP serving layer over the continuous-batching scheduler (`engrammer_gpu::sched`), std only.
//!
//! Endpoints
//!   POST /v1/chat/completions   messages[{role,content}], max_tokens (default 256, max --max-new-cap), stream (bool)
//!   POST /v1/completions        prompt (string), max_tokens, stream
//!   GET  /metrics | /stats      JSON: active, queued, KV pages used, free VRAM, tok/s over the last 10 s, counters
//!   GET  /health                "ok"
//! Sampling is greedy (temperature and similar fields are ignored). Stop ids are `SchedConfig::default().stop_ids`.
//!
//! Threads: one scheduler thread owns `GpuModel` and `Scheduler` and runs `step`; each HTTP connection runs on its own
//! thread, submits through an mpsc channel (`Cmd`) and receives its tokens on a per-request channel (`Ev`). Admission
//! fails fast with 503 when the queue is full or when the request's KV pages or VRAM are not available now. A queued
//! request that waits longer than `--req-timeout-s` (from arrival) is cancelled with an error. A client that disconnects
//! is detected on write or with a peek of the socket; its request is cancelled and its sequence released.
//!
//! Usage (the caller holds the GPU lock; the binary does not take it):
//!   flock $CLAUDE_JOB_DIR/tmp/gpu.lock target/release/examples/serve_http --port 8080 --mapped 18 --slots 0 \
//!       --kv-pages 1024 --chunk 512 --cap 8
//! Flags: --host (127.0.0.1), --port (8080), --mapped M (18), --slots S (0 = dynamic), --kv-pages (1024),
//! --chunk (512), --cap b_max (8), --queue-max (64), --req-timeout-s (900), --max-new-cap (4096),
//! --vram-floor-mib (24), --seq-vram-mib (64). Env: ENGRAMMER_GGUF_DIR (model directory).
//! Logs: one line per finished request on stderr (id, prompt tokens, output tokens, TTFT, total, finish reason).
//!
//! Tests (no GPU): cargo test -p engrammer-gpu --example serve_http

use std::collections::{HashMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use engrammer_gpu::forward::{GpuModel, Limits, Sizing};
use engrammer_gpu::sched::{admission_check, Refusal, Request, SchedConfig, Scheduler, StopReason, Stats, MIB};
use engrammer_tokenizer::{chat, Tokenizer};

use json::Json;

const PAGE_SIZE: usize = 128;
const MODEL_NAME: &str = "qwen4-35b-a3b";
const DEFAULT_MAX_NEW: usize = 256;
const MAX_BODY: usize = 8 << 20;
const MAX_HEAD: usize = 64 << 10;
const MAX_CONNS: usize = 256;
const RATE_WINDOW: Duration = Duration::from_secs(10);
const SSE_HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
                        Connection: close\r\n\r\n";

// ---------------------------------------------------------------------------------------------------------------------
// JSON (parser and serializer, std only)
// ---------------------------------------------------------------------------------------------------------------------

mod json {
    use std::fmt::Write as _;

    #[derive(Clone, Debug, PartialEq)]
    pub enum Json {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<Json>),
        Obj(Vec<(String, Json)>),
    }

    impl Json {
        pub fn obj(fields: Vec<(&str, Json)>) -> Json {
            Json::Obj(fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
        }
        pub fn s(v: impl Into<String>) -> Json {
            Json::Str(v.into())
        }
        pub fn n(v: f64) -> Json {
            Json::Num(v)
        }
        /// First field named `key` of an object (None for other kinds).
        pub fn get(&self, key: &str) -> Option<&Json> {
            match self {
                Json::Obj(f) => f.iter().find(|(k, _)| k == key).map(|(_, v)| v),
                _ => None,
            }
        }
        pub fn as_str(&self) -> Option<&str> {
            if let Json::Str(s) = self { Some(s) } else { None }
        }
        pub fn as_f64(&self) -> Option<f64> {
            if let Json::Num(x) = self { Some(*x) } else { None }
        }
        pub fn as_bool(&self) -> Option<bool> {
            if let Json::Bool(b) = self { Some(*b) } else { None }
        }
        pub fn as_arr(&self) -> Option<&[Json]> {
            if let Json::Arr(v) = self { Some(v) } else { None }
        }
        /// A non-negative integer number.
        pub fn as_u64(&self) -> Option<u64> {
            let x = self.as_f64()?;
            if x >= 0.0 && x.fract() == 0.0 && x <= 9.0e15 { Some(x as u64) } else { None }
        }
        pub fn to_json(&self) -> String {
            let mut out = String::new();
            self.write(&mut out);
            out
        }
        fn write(&self, out: &mut String) {
            match self {
                Json::Null => out.push_str("null"),
                Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
                Json::Num(x) => write_num(*x, out),
                Json::Str(s) => write_str(s, out),
                Json::Arr(v) => {
                    out.push('[');
                    for (i, x) in v.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        x.write(out);
                    }
                    out.push(']');
                }
                Json::Obj(f) => {
                    out.push('{');
                    for (i, (k, v)) in f.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        write_str(k, out);
                        out.push(':');
                        v.write(out);
                    }
                    out.push('}');
                }
            }
        }
    }

    /// Integers print without a fraction; non-finite numbers print as null (JSON has no NaN or infinity).
    fn write_num(x: f64, out: &mut String) {
        if !x.is_finite() {
            out.push_str("null");
        } else if x.fract() == 0.0 && x.abs() < 1e15 {
            let _ = write!(out, "{}", x as i64);
        } else {
            let _ = write!(out, "{x}");
        }
    }

    pub fn write_str(s: &str, out: &mut String) {
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    const MAX_DEPTH: usize = 128;

    /// Parses one JSON document (RFC 8259). Rejects trailing characters, control characters in strings, lone
    /// surrogates and nesting deeper than 128.
    pub fn parse(src: &str) -> Result<Json, String> {
        let mut p = Parser { b: src.as_bytes(), i: 0, depth: 0 };
        let v = p.value()?;
        p.ws();
        if p.i != p.b.len() {
            return Err(p.err("trailing characters"));
        }
        Ok(v)
    }

    struct Parser<'a> {
        b: &'a [u8],
        i: usize,
        depth: usize,
    }

    impl Parser<'_> {
        fn err(&self, what: &str) -> String {
            format!("json: {what} at byte {}", self.i)
        }
        fn ws(&mut self) {
            while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
                self.i += 1;
            }
        }
        fn peek(&self) -> Option<u8> {
            self.b.get(self.i).copied()
        }
        fn lit(&mut self, word: &str, v: Json) -> Result<Json, String> {
            if self.b[self.i..].starts_with(word.as_bytes()) {
                self.i += word.len();
                Ok(v)
            } else {
                Err(self.err("invalid literal"))
            }
        }
        fn value(&mut self) -> Result<Json, String> {
            self.ws();
            match self.peek() {
                None => Err(self.err("unexpected end of input")),
                Some(b'{') => self.nested(Self::object),
                Some(b'[') => self.nested(Self::array),
                Some(b'"') => {
                    self.i += 1;
                    Ok(Json::Str(self.string()?))
                }
                Some(b't') => self.lit("true", Json::Bool(true)),
                Some(b'f') => self.lit("false", Json::Bool(false)),
                Some(b'n') => self.lit("null", Json::Null),
                Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
                Some(_) => Err(self.err("unexpected character")),
            }
        }
        fn nested(&mut self, f: fn(&mut Self) -> Result<Json, String>) -> Result<Json, String> {
            self.depth += 1;
            if self.depth > MAX_DEPTH {
                return Err(self.err("nesting too deep"));
            }
            let r = f(self);
            self.depth -= 1;
            r
        }
        fn object(&mut self) -> Result<Json, String> {
            self.i += 1;
            let mut fields = Vec::new();
            self.ws();
            if self.peek() == Some(b'}') {
                self.i += 1;
                return Ok(Json::Obj(fields));
            }
            loop {
                self.ws();
                if self.peek() != Some(b'"') {
                    return Err(self.err("expected object key"));
                }
                self.i += 1;
                let k = self.string()?;
                self.ws();
                if self.peek() != Some(b':') {
                    return Err(self.err("expected ':'"));
                }
                self.i += 1;
                let v = self.value()?;
                fields.push((k, v));
                self.ws();
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b'}') => {
                        self.i += 1;
                        return Ok(Json::Obj(fields));
                    }
                    _ => return Err(self.err("expected ',' or '}'")),
                }
            }
        }
        fn array(&mut self) -> Result<Json, String> {
            self.i += 1;
            let mut items = Vec::new();
            self.ws();
            if self.peek() == Some(b']') {
                self.i += 1;
                return Ok(Json::Arr(items));
            }
            loop {
                items.push(self.value()?);
                self.ws();
                match self.peek() {
                    Some(b',') => self.i += 1,
                    Some(b']') => {
                        self.i += 1;
                        return Ok(Json::Arr(items));
                    }
                    _ => return Err(self.err("expected ',' or ']'")),
                }
            }
        }
        fn digits(&mut self) -> Result<(), String> {
            let s = self.i;
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
            if self.i == s { Err(self.err("expected digit")) } else { Ok(()) }
        }
        fn number(&mut self) -> Result<Json, String> {
            let start = self.i;
            if self.peek() == Some(b'-') {
                self.i += 1;
            }
            match self.peek() {
                Some(b'0') => self.i += 1,
                Some(c) if c.is_ascii_digit() => self.digits()?,
                _ => return Err(self.err("bad number")),
            }
            if self.peek() == Some(b'.') {
                self.i += 1;
                self.digits()?;
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.i += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.i += 1;
                }
                self.digits()?;
            }
            let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|_| self.err("bad number"))?;
            s.parse::<f64>().map(Json::Num).map_err(|_| self.err("bad number"))
        }
        fn hex4(&mut self) -> Result<u32, String> {
            if self.i + 4 > self.b.len() {
                return Err(self.err("short \\u escape"));
            }
            let h = &self.b[self.i..self.i + 4];
            if !h.iter().all(|c| c.is_ascii_hexdigit()) {
                return Err(self.err("bad \\u escape"));
            }
            self.i += 4;
            Ok(u32::from_str_radix(std::str::from_utf8(h).expect("ascii hex"), 16).expect("hex"))
        }
        /// After the opening quote.
        fn string(&mut self) -> Result<String, String> {
            let mut out: Vec<u8> = Vec::new();
            loop {
                let c = self.peek().ok_or_else(|| self.err("unterminated string"))?;
                self.i += 1;
                match c {
                    b'"' => return String::from_utf8(out).map_err(|_| self.err("invalid utf-8")),
                    b'\\' => {
                        let e = self.peek().ok_or_else(|| self.err("bad escape"))?;
                        self.i += 1;
                        let ch = match e {
                            b'"' => '"',
                            b'\\' => '\\',
                            b'/' => '/',
                            b'b' => '\u{8}',
                            b'f' => '\u{c}',
                            b'n' => '\n',
                            b'r' => '\r',
                            b't' => '\t',
                            b'u' => {
                                let hi = self.hex4()?;
                                if (0xD800..0xDC00).contains(&hi) {
                                    if !self.b[self.i..].starts_with(b"\\u") {
                                        return Err(self.err("lone surrogate"));
                                    }
                                    self.i += 2;
                                    let lo = self.hex4()?;
                                    if !(0xDC00..0xE000).contains(&lo) {
                                        return Err(self.err("bad surrogate pair"));
                                    }
                                    char::from_u32(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00))
                                        .ok_or_else(|| self.err("bad surrogate pair"))?
                                } else {
                                    char::from_u32(hi).ok_or_else(|| self.err("lone surrogate"))?
                                }
                            }
                            _ => return Err(self.err("bad escape")),
                        };
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                    c if c < 0x20 => return Err(self.err("control character in string")),
                    c => out.push(c),
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// SSE framing and incremental text
// ---------------------------------------------------------------------------------------------------------------------

/// One server-sent event with a single-line JSON payload (JSON strings escape newlines, so one `data:` line suffices).
fn sse(data: &str) -> String {
    format!("data: {data}\n\n")
}

/// Incremental text of a growing token list. Byte-level BPE needs the whole list to decode, so every push decodes all
/// ids and emits the part past what was already sent. Text that ends in U+FFFD (an incomplete UTF-8 sequence) is held
/// back until a later token completes it; `finish` flushes everything.
#[derive(Default)]
struct TextStream {
    ids: Vec<u32>,
    sent: usize,
}

impl TextStream {
    fn push(&mut self, id: u32, decode: impl Fn(&[u32]) -> String) -> String {
        self.ids.push(id);
        let text = decode(&self.ids);
        if text.ends_with('\u{FFFD}') {
            return String::new();
        }
        self.emit(&text)
    }

    fn finish(&mut self, decode: impl Fn(&[u32]) -> String) -> String {
        let text = decode(&self.ids);
        self.emit(&text)
    }

    fn emit(&mut self, text: &str) -> String {
        if text.len() > self.sent && text.is_char_boundary(self.sent) {
            let s = text[self.sent..].to_string();
            self.sent = text.len();
            s
        } else {
            String::new()
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// HTTP/1.1 request reading and responses (Connection: close on every response)
// ---------------------------------------------------------------------------------------------------------------------

struct HttpReq {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpReq {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

type HttpErr = (u16, String);

/// Parses a request head (without the final blank line). Header names are lower-cased.
fn parse_head(head: &str) -> Result<(String, String, Vec<(String, String)>), HttpErr> {
    let mut lines = head.split("\r\n");
    let line = lines.next().unwrap_or("");
    let mut parts = line.split(' ');
    let method = parts.next().filter(|s| !s.is_empty()).ok_or((400, "bad request line".to_string()))?;
    let path = parts.next().filter(|s| s.starts_with('/')).ok_or((400, "bad request target".to_string()))?;
    match parts.next() {
        Some("HTTP/1.1") | Some("HTTP/1.0") => {}
        _ => return Err((400, "unsupported HTTP version".into())),
    }
    let mut headers = Vec::new();
    for l in lines.filter(|l| !l.is_empty()) {
        let (k, v) = l.split_once(':').ok_or((400, "bad header line".to_string()))?;
        headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
    }
    Ok((method.to_string(), path.to_string(), headers))
}

fn read_request(s: &mut TcpStream) -> Result<HttpReq, HttpErr> {
    let mut buf: Vec<u8> = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p;
        }
        if buf.len() > MAX_HEAD {
            return Err((431, "request head too large".into()));
        }
        let n = s.read(&mut chunk).map_err(|_| (400, "read failed".to_string()))?;
        if n == 0 {
            return Err((400, "connection closed before end of head".into()));
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = std::str::from_utf8(&buf[..head_end]).map_err(|_| (400, "head is not utf-8".to_string()))?;
    let (method, path, headers) = parse_head(head)?;
    let req = HttpReq { method, path, headers, body: Vec::new() };
    if req.header("transfer-encoding").is_some() {
        return Err((411, "chunked request bodies are not supported; send Content-Length".into()));
    }
    let len = match req.header("content-length") {
        None => 0,
        Some(v) => v.parse::<usize>().map_err(|_| (400, "bad Content-Length".to_string()))?,
    };
    if len > MAX_BODY {
        return Err((413, format!("body larger than {MAX_BODY} bytes")));
    }
    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < len {
        let n = s.read(&mut chunk).map_err(|_| (400, "read failed".to_string()))?;
        if n == 0 {
            return Err((400, "connection closed before end of body".into()));
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(len);
    Ok(HttpReq { body, ..req })
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Unknown",
    }
}

fn respond(s: &mut TcpStream, status: u16, ctype: &str, extra: &str, body: &str) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n",
        reason(status),
        body.len()
    );
    s.write_all(head.as_bytes())?;
    s.write_all(body.as_bytes())
}

fn respond_json(s: &mut TcpStream, status: u16, body: &Json) -> std::io::Result<()> {
    respond(s, status, "application/json", "", &body.to_json())
}

fn err_json(code: &str, msg: &str) -> Json {
    Json::obj(vec![("error", Json::obj(vec![("type", Json::s(code)), ("message", Json::s(msg))]))])
}

/// True when the peer has closed the connection (EOF, reset or write error). Non-blocking peek; pending data is ignored.
fn client_gone(s: &TcpStream) -> bool {
    if s.set_nonblocking(true).is_err() {
        return false;
    }
    let mut b = [0u8; 1];
    let gone = match s.peek(&mut b) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => !matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted),
    };
    let _ = s.set_nonblocking(false);
    gone
}

// ---------------------------------------------------------------------------------------------------------------------
// Channels between connection threads and the scheduler thread
// ---------------------------------------------------------------------------------------------------------------------

/// A refused or failed request: HTTP status, error type, message.
#[derive(Clone, Debug)]
struct Reject {
    status: u16,
    code: &'static str,
    msg: String,
}

enum Cmd {
    Submit {
        prompt: Vec<u32>,
        max_new: usize,
        share: Option<usize>,
        events: mpsc::Sender<Ev>,
        reply: mpsc::Sender<Result<u64, Reject>>,
    },
    Cancel { id: u64, why: &'static str },
}

enum Ev {
    Token(u32),
    Done { stop: StopReason, arrived: Instant, first_token: Instant },
    Error(Reject),
}

/// Queue-head wait tracking (pure). `state` is (head id, when it became the head). Returns the new state and the id to
/// reject once the head has waited at least `wait` (the head then leaves the queue, so the requests behind it proceed).
pub fn head_check(state: Option<(u64, Instant)>, head: Option<u64>, now: Instant, wait: Duration)
    -> (Option<(u64, Instant)>, Option<u64>) {
    match head {
        None => (None, None),
        Some(id) => {
            let since = match state {
                Some((h, t)) if h == id => t,
                _ => now,
            };
            if now.duration_since(since) >= wait { (None, Some(id)) } else { (Some((id, since)), None) }
        }
    }
}

/// Fail-fast admission at submit time (pure). Pages and VRAM short: 503 now. All slots busy: the request queues, unless
/// the queue head has already waited `queue_wait` (then 503, rather than waiting behind a stuck head).
#[allow(clippy::too_many_arguments)]
fn precheck(cfg: &SchedConfig, queued: usize, queue_max: usize, active: usize, reserved: usize, need: usize,
            kv_pages: usize, free_vram: usize, head_waited: Duration, queue_wait: Duration) -> Result<(), Reject> {
    if queued >= queue_max {
        return Err(Reject { status: 503, code: "queue_full", msg: format!("queue is full ({queued} queued)") });
    }
    match admission_check(cfg, active, reserved, need, kv_pages, free_vram) {
        Ok(()) => Ok(()),
        Err(Refusal::Slots) if head_waited < queue_wait => Ok(()),
        Err(Refusal::Slots) => Err(Reject {
            status: 503,
            code: "queue_wait_exceeded",
            msg: format!("the queue head has waited {:.1} s (limit {:.1} s)", head_waited.as_secs_f64(),
                         queue_wait.as_secs_f64()),
        }),
        Err(Refusal::Pages) => Err(Reject {
            status: 503,
            code: "kv_pages_unavailable",
            msg: format!("request needs {need} KV pages, {reserved} of {kv_pages} are reserved"),
        }),
        Err(Refusal::Vram) => Err(Reject {
            status: 503,
            code: "vram_unavailable",
            msg: format!("free VRAM {} MiB is below the admission floor", free_vram / MIB),
        }),
    }
}

/// Snapshot published by the scheduler thread for /metrics.
#[derive(Clone, Default)]
struct Snap {
    uptime_s: f64,
    active: usize,
    queued: usize,
    kv_pages_used: usize,
    kv_pages_total: usize,
    free_vram_mib: usize,
    total_vram_mib: usize,
    tok_s: f64,
    rate_window_s: f64,
    completed: u64,
    rejected_503: u64,
    rejected_other: u64,
    timeouts: u64,
    cancelled: u64,
    sched_steps: u64,
    max_batch_seen: usize,
    cap: usize,
    queue_max: usize,
    chunk: usize,
    req_timeout_s: f64,
    queue_wait_s: f64,
    queue_head_wait_s: f64,
    ckpt_budget_mib: usize,
    ckpt_entries: usize,
    ckpt_bytes: usize,
    ckpt_hits: u64,
    ckpt_misses: u64,
    ckpt_tokens_restored: u64,
    ckpt_stored: u64,
    ckpt_evicted: u64,
    ckpt_skipped: u64,
    ckpt_store_ms: f64,
    ckpt_restore_ms: f64,
    ckpt_gpu_budget_mib: usize,
    ckpt_ssd_budget_mib: usize,
    ckpt_gpu_bytes: usize,
    ckpt_host_bytes: usize,
    ckpt_ssd_bytes: usize,
    ckpt_restores_gpu: u64,
    ckpt_restores_host: u64,
    ckpt_restores_ssd: u64,
    ckpt_dedup_hits: u64,
    ckpt_dedup_bytes: u64,
    ckpt_demoted: u64,
}

impl Snap {
    fn to_json(&self) -> Json {
        let n = |x: usize| Json::n(x as f64);
        let f = |x: f64| Json::n((x * 100.0).round() / 100.0);
        Json::obj(vec![
            ("uptime_s", f(self.uptime_s)),
            ("active", n(self.active)),
            ("queued", n(self.queued)),
            ("kv_pages_used", n(self.kv_pages_used)),
            ("kv_pages_total", n(self.kv_pages_total)),
            ("free_vram_mib", n(self.free_vram_mib)),
            ("total_vram_mib", n(self.total_vram_mib)),
            ("tok_s", f(self.tok_s)),
            ("rate_window_s", f(self.rate_window_s)),
            ("completed", Json::n(self.completed as f64)),
            ("rejected_503", Json::n(self.rejected_503 as f64)),
            ("rejected_other", Json::n(self.rejected_other as f64)),
            ("timeouts", Json::n(self.timeouts as f64)),
            ("cancelled", Json::n(self.cancelled as f64)),
            ("sched_steps", Json::n(self.sched_steps as f64)),
            ("max_batch_seen", n(self.max_batch_seen)),
            ("queue_head_wait_s", f(self.queue_head_wait_s)),
            ("checkpoints", Json::obj(vec![
                ("hits", Json::n(self.ckpt_hits as f64)),
                ("misses", Json::n(self.ckpt_misses as f64)),
                ("tokens_restored", Json::n(self.ckpt_tokens_restored as f64)),
                ("entries", n(self.ckpt_entries)),
                ("bytes_used", n(self.ckpt_bytes)),
                ("bytes_used_mib", n(self.ckpt_bytes / MIB)),
                ("budget_mib", n(self.ckpt_budget_mib)),
                ("stored", Json::n(self.ckpt_stored as f64)),
                ("evicted", Json::n(self.ckpt_evicted as f64)),
                ("skipped", Json::n(self.ckpt_skipped as f64)),
                ("store_ms_total", f(self.ckpt_store_ms)),
                ("gpu_budget_mib", n(self.ckpt_gpu_budget_mib)),
                ("ssd_budget_mib", n(self.ckpt_ssd_budget_mib)),
                ("gpu_bytes", n(self.ckpt_gpu_bytes)),
                ("host_bytes", n(self.ckpt_host_bytes)),
                ("ssd_bytes", n(self.ckpt_ssd_bytes)),
                ("restores_gpu", Json::n(self.ckpt_restores_gpu as f64)),
                ("restores_host", Json::n(self.ckpt_restores_host as f64)),
                ("restores_ssd", Json::n(self.ckpt_restores_ssd as f64)),
                ("dedup_hits", Json::n(self.ckpt_dedup_hits as f64)),
                ("bytes_deduplicated", Json::n(self.ckpt_dedup_bytes as f64)),
                ("demoted", Json::n(self.ckpt_demoted as f64)),
                ("restore_ms_total", f(self.ckpt_restore_ms)),
            ])),
            ("config", Json::obj(vec![
                ("cap", n(self.cap)),
                ("queue_max", n(self.queue_max)),
                ("chunk", n(self.chunk)),
                ("req_timeout_s", f(self.req_timeout_s)),
                ("queue_wait_s", f(self.queue_wait_s)),
            ])),
        ])
    }
}

#[derive(Clone)]
struct Args {
    host: String,
    port: u16,
    mapped: usize,
    slots: usize,
    kv_pages: usize,
    chunk: usize,
    cap: usize,
    queue_max: usize,
    req_timeout: Duration,
    max_new_cap: usize,
    vram_floor_mib: usize,
    seq_vram_mib: usize,
    queue_wait: Duration,
    /// --ckpt-mib (host RAM for checkpoints); None = ckpt_ram_frac of MemAvailable at startup.
    ckpt_mib: Option<usize>,
    ckpt_ram_frac: f64,
    ckpt_host_mib: usize,
    ckpt_gpu_mib: usize,
    ckpt_ssd_mib: usize,
    ckpt_ssd_dir: Option<PathBuf>,
    shards: Vec<PathBuf>,
}

/// MemAvailable of /proc/meminfo in MiB (0 when unknown).
fn mem_available_mib() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|t| t.lines().find(|l| l.starts_with("MemAvailable:")).map(|l| l.to_string()))
        .and_then(|l| l.split_whitespace().nth(1).and_then(|kb| kb.parse::<usize>().ok()))
        .map(|kb| kb / 1024)
        .unwrap_or(0)
}

/// Free space of the file system holding `dir`, in bytes (`df`), or None when it cannot be read.
fn dir_avail_bytes(dir: &std::path::Path) -> Option<u64> {
    let out = std::process::Command::new("df").args(["-B1", "--output=avail"]).arg(dir).output().ok()?;
    String::from_utf8_lossy(&out.stdout).lines().last()?.trim().parse::<u64>().ok()
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let mut a = Args {
        host: "127.0.0.1".into(),
        port: 8080,
        mapped: 18,
        slots: 0,
        kv_pages: 1024,
        chunk: 512,
        cap: 8,
        queue_max: 64,
        req_timeout: Duration::from_secs(900),
        max_new_cap: 4096,
        vram_floor_mib: 24,
        seq_vram_mib: 64,
        queue_wait: Duration::from_secs(60),
        ckpt_mib: None,
        ckpt_ram_frac: 0.5,
        ckpt_host_mib: 0,
        ckpt_gpu_mib: 0,
        ckpt_ssd_mib: 0,
        ckpt_ssd_dir: None,
        shards: vec![
            PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
            PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
        ],
    };
    let mut i = 0;
    while i < argv.len() {
        let flag = argv[i].as_str();
        let val = || argv.get(i + 1).cloned().ok_or_else(|| format!("{flag} needs a value"));
        let num = |v: String| v.parse::<usize>().map_err(|_| format!("{flag}: not a number: {v}"));
        match flag {
            "--host" => a.host = val()?,
            "--port" => a.port = num(val()?)? as u16,
            "--mapped" => a.mapped = num(val()?)?,
            "--slots" => a.slots = num(val()?)?,
            "--kv-pages" => a.kv_pages = num(val()?)?,
            "--chunk" => a.chunk = num(val()?)?,
            "--cap" => a.cap = num(val()?)?,
            "--queue-max" => a.queue_max = num(val()?)?,
            "--req-timeout-s" => a.req_timeout = Duration::from_secs(num(val()?)? as u64),
            "--max-new-cap" => a.max_new_cap = num(val()?)?,
            "--vram-floor-mib" => a.vram_floor_mib = num(val()?)?,
            "--seq-vram-mib" => a.seq_vram_mib = num(val()?)?,
            "--queue-wait-s" => a.queue_wait = Duration::from_secs(num(val()?)? as u64),
            "--ckpt-mib" => a.ckpt_mib = Some(num(val()?)?),
            "--ckpt-ram-frac" => {
                a.ckpt_ram_frac = val()?.parse::<f64>().map_err(|_| "--ckpt-ram-frac: not a number".to_string())?
            }
            "--ckpt-gpu-mib" => a.ckpt_gpu_mib = num(val()?)?,
            "--ckpt-ssd-mib" => a.ckpt_ssd_mib = num(val()?)?,
            "--ckpt-ssd-dir" => a.ckpt_ssd_dir = Some(PathBuf::from(val()?)),
            "-h" | "--help" => return Err("usage: serve_http [--host H] [--port P] [--mapped M] [--slots S] [--kv-pages N] \
                 [--chunk C] [--cap B] [--queue-max Q] [--req-timeout-s T] [--queue-wait-s W] [--ckpt-mib K] \
                 [--max-new-cap N] [--vram-floor-mib F] [--seq-vram-mib V]".into()),
            other => return Err(format!("unknown flag {other}")),
        }
        i += 2;
    }
    if a.cap == 0 || a.chunk == 0 || a.kv_pages == 0 || a.queue_max == 0 || a.max_new_cap == 0 {
        return Err("--cap, --chunk, --kv-pages, --queue-max and --max-new-cap must be at least 1".into());
    }
    if !(0.0..=1.0).contains(&a.ckpt_ram_frac) {
        return Err("--ckpt-ram-frac must be in 0..1".into());
    }
    if a.ckpt_ssd_mib > 0 && a.ckpt_ssd_dir.is_none() {
        return Err("--ckpt-ssd-mib needs --ckpt-ssd-dir".into());
    }
    a.ckpt_host_mib = a.ckpt_mib.unwrap_or_else(|| (mem_available_mib() as f64 * a.ckpt_ram_frac) as usize);
    Ok(a)
}

/// Owns the GPU model: opens it, warms it up, then runs the command loop until the process exits.
fn scheduler_thread(a: Args, rx: mpsc::Receiver<Cmd>, ready: mpsc::Sender<Result<(), String>>,
                    metrics: Arc<Mutex<Snap>>) {
    let limits = Limits { max_tokens: a.chunk, page_size: PAGE_SIZE, kv_pages: a.kv_pages, mapped_expert_layers: a.mapped };
    let sizing = Sizing { expert_slots: if a.slots == 0 { None } else { Some(a.slots) }, ..Default::default() };
    let mut m = match GpuModel::open_sized(&a.shards, 0, limits, sizing) {
        Ok(m) => m,
        Err(e) => return drop(ready.send(Err(format!("open model: {e}")))),
    };
    if let Err(e) = m.prepare_batched(a.cap) {
        return drop(ready.send(Err(format!("prepare_batched({}): {e}", a.cap))));
    }
    let cfg = SchedConfig {
        b_max: a.cap,
        vram_floor: a.vram_floor_mib * MIB,
        seq_vram_bytes: a.seq_vram_mib * MIB,
        chunk: a.chunk,
        prefill_budget: a.chunk,
        ..Default::default()
    };
    let total_vram = m.vram_free_total().1;
    let mut sched = Scheduler::new(cfg.clone());
    // warm-up request, not reported
    let warm = (|| -> Result<(), String> {
        sched.submit(&m, Request { id: u64::MAX, prompt: vec![1, 2, 3, 4], max_new: 2 })?;
        while !sched.is_idle() {
            sched.step(&mut m)?;
            sched.take_finished();
            sched.take_emitted();
        }
        Ok(())
    })();
    if let Err(e) = warm {
        return drop(ready.send(Err(format!("warm-up: {e}"))));
    }
    // checkpoints start after the warm-up (its prompt is not a conversation); stats count the served requests only
    sched.cfg.ckpt_budget = a.ckpt_host_mib * MIB;
    sched.cfg.ckpt_gpu_budget = a.ckpt_gpu_mib * MIB;
    sched.cfg.ckpt_ssd_budget = a.ckpt_ssd_mib * MIB;
    sched.cfg.ckpt_ssd_dir = a.ckpt_ssd_dir.clone();
    sched.stats = Stats { min_free_vram: usize::MAX, ..Default::default() };
    let _ = ready.send(Ok(()));

    let started = Instant::now();
    let mut snap = Snap {
        kv_pages_total: a.kv_pages,
        total_vram_mib: total_vram / MIB,
        cap: a.cap,
        queue_max: a.queue_max,
        chunk: a.chunk,
        req_timeout_s: a.req_timeout.as_secs_f64(),
        queue_wait_s: a.queue_wait.as_secs_f64(),
        ckpt_budget_mib: a.ckpt_host_mib,
        ckpt_gpu_budget_mib: a.ckpt_gpu_mib,
        ckpt_ssd_budget_mib: a.ckpt_ssd_mib,
        ..Default::default()
    };
    let mut head: Option<(u64, Instant)> = None;
    let mut inflight: HashMap<u64, Inflight> = HashMap::new();
    let mut next_id: u64 = 1;
    let mut tok_times: VecDeque<Instant> = VecDeque::new();
    let mut free_vram = m.vram_free_total().0;
    let mut last_vram = Instant::now();
    let mut last_pub = Instant::now() - Duration::from_secs(1);

    loop {
        // (1) commands: block briefly only when the scheduler has nothing to do
        let mut cmds = Vec::new();
        if sched.is_idle() {
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(c) => cmds.push(c),
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
        }
        while let Ok(c) = rx.try_recv() {
            cmds.push(c);
        }
        for c in cmds {
            match c {
                Cmd::Submit { prompt, max_new, share, events, reply } => {
                    let need = (prompt.len() + max_new).div_ceil(PAGE_SIZE);
                    let free = m.vram_free_total().0;
                    let head_waited = head.map(|(_, t)| t.elapsed()).unwrap_or_default();
                    let res = precheck(&cfg, sched.queued(), a.queue_max, sched.active_len(), sched.reserved_pages(),
                                       need, a.kv_pages, free, head_waited, a.queue_wait)
                        .and_then(|()| {
                            let id = next_id;
                            next_id += 1;
                            let req = Request { id, prompt, max_new };
                            let sent = match share {
                                Some(n) => sched.submit_shared(&m, req, vec![n]),
                                None => sched.submit(&m, req),
                            };
                            sent.map_err(|e| Reject { status: 413, code: "request_too_large", msg: e })?;
                            inflight.insert(id, Inflight { events, deadline: Instant::now() + a.req_timeout });
                            Ok(id)
                        });
                    match &res {
                        Err(r) if r.status == 503 => snap.rejected_503 += 1,
                        Err(_) => snap.rejected_other += 1,
                        Ok(_) => {}
                    }
                    let _ = reply.send(res);
                }
                Cmd::Cancel { id, why } => {
                    if inflight.remove(&id).is_some() {
                        if let Err(e) = sched.cancel(&mut m, id) {
                            fatal(&format!("cancel {id}: {e}"), &mut inflight);
                        }
                        snap.cancelled += 1;
                        eprintln!("cancel req={id} reason={why}");
                    }
                }
            }
        }

        // (2) one scheduler step
        let mut progressed = false;
        if !sched.is_idle() {
            match sched.step(&mut m) {
                Ok(rep) => {
                    progressed = rep.admitted > 0 || rep.prefill_tokens > 0 || rep.decode_b > 0 || rep.finished > 0;
                    snap.max_batch_seen = snap.max_batch_seen.max(rep.decode_b);
                }
                Err(e) => fatal(&format!("scheduler step: {e}"), &mut inflight),
            }
            snap.sched_steps = sched.stats.steps;
        }

        // queue head: a head that has waited queue_wait is rejected so the requests behind it can proceed
        let (hs, reject) = head_check(head, sched.queue_head_id(), Instant::now(), a.queue_wait);
        head = hs;
        if let Some(id) = reject {
            if let Some(inf) = inflight.remove(&id) {
                if let Err(e) = sched.cancel(&mut m, id) {
                    fatal(&format!("cancel queued {id}: {e}"), &mut inflight);
                }
                snap.rejected_503 += 1;
                eprintln!("reject req={id} reason=queue_wait_exceeded");
                let _ = inf.events.send(Ev::Error(Reject {
                    status: 503,
                    code: "queue_wait_exceeded",
                    msg: format!("the queue head waited {} s without being admitted", a.queue_wait.as_secs()),
                }));
            }
        }

        // (3) deliver tokens, then completions (a sequence's last token is always emitted before its Done)
        let now = Instant::now();
        let mut gone: Vec<u64> = Vec::new();
        for (id, tok) in sched.take_emitted() {
            tok_times.push_back(now);
            if let Some(inf) = inflight.get(&id) {
                if inf.events.send(Ev::Token(tok)).is_err() {
                    gone.push(id);
                }
            }
        }
        for f in sched.take_finished() {
            if let Some(inf) = inflight.remove(&f.id) {
                snap.completed += 1;
                let _ = inf.events.send(Ev::Done { stop: f.stop, arrived: f.arrived, first_token: f.first_token });
            }
        }

        // (4) timeouts (queued or active, measured from arrival) and receivers that went away
        let expired: Vec<u64> = inflight.iter().filter(|(_, f)| now >= f.deadline).map(|(id, _)| *id).collect();
        for id in expired {
            if let Some(inf) = inflight.remove(&id) {
                let _ = sched.cancel(&mut m, id);
                snap.timeouts += 1;
                let _ = inf.events.send(Ev::Error(Reject {
                    status: 504,
                    code: "timeout",
                    msg: format!("request exceeded {} s and was cancelled", a.req_timeout.as_secs()),
                }));
                eprintln!("cancel req={id} reason=timeout");
            }
        }
        for id in gone {
            if inflight.remove(&id).is_some() {
                let _ = sched.cancel(&mut m, id);
                snap.cancelled += 1;
                eprintln!("cancel req={id} reason=client_gone");
            }
        }

        // (5) metrics, about 5 times per second
        if now.duration_since(last_pub) >= Duration::from_millis(200) {
            last_pub = now;
            if now.duration_since(last_vram) >= Duration::from_secs(1) {
                last_vram = now;
                free_vram = m.vram_free_total().0;
            }
            while tok_times.front().is_some_and(|t| now.duration_since(*t) > RATE_WINDOW) {
                tok_times.pop_front();
            }
            let window = RATE_WINDOW.as_secs_f64().min(started.elapsed().as_secs_f64()).max(1e-3);
            snap.uptime_s = started.elapsed().as_secs_f64();
            snap.active = sched.active_len();
            snap.queued = sched.queued();
            snap.kv_pages_used = sched.reserved_pages();
            snap.free_vram_mib = free_vram / MIB;
            snap.tok_s = tok_times.len() as f64 / window;
            snap.rate_window_s = window;
            snap.queue_head_wait_s = head.map(|(_, t)| t.elapsed().as_secs_f64()).unwrap_or(0.0);
            let (entries, bytes) = sched.checkpoint_info();
            snap.ckpt_entries = entries;
            snap.ckpt_bytes = bytes;
            snap.ckpt_hits = sched.stats.checkpoint_hits;
            snap.ckpt_misses = sched.stats.checkpoint_misses;
            snap.ckpt_tokens_restored = sched.stats.checkpoint_tokens;
            snap.ckpt_stored = sched.stats.checkpoint_stored;
            snap.ckpt_evicted = sched.stats.checkpoint_evicted;
            snap.ckpt_skipped = sched.stats.checkpoint_skipped;
            snap.ckpt_store_ms = sched.stats.checkpoint_store_ms;
            snap.ckpt_restore_ms = sched.stats.checkpoint_restore_ms;
            let (g, h, sd) = sched.checkpoint_bytes_by_tier();
            snap.ckpt_gpu_bytes = g;
            snap.ckpt_host_bytes = h;
            snap.ckpt_ssd_bytes = sd;
            snap.ckpt_restores_gpu = sched.stats.restores_gpu;
            snap.ckpt_restores_host = sched.stats.restores_host;
            snap.ckpt_restores_ssd = sched.stats.restores_ssd;
            snap.ckpt_dedup_hits = sched.stats.dedup_hits;
            snap.ckpt_dedup_bytes = sched.stats.bytes_deduplicated;
            snap.ckpt_demoted = sched.stats.demoted;
            *metrics.lock().expect("metrics lock") = snap.clone();
        }

        if !progressed && !sched.is_idle() {
            thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Per-request state kept by the scheduler thread.
struct Inflight {
    events: mpsc::Sender<Ev>,
    deadline: Instant,
}

/// The GPU state is unknown after a failed device call: fail every request and end the process.
fn fatal(msg: &str, inflight: &mut HashMap<u64, Inflight>) -> ! {
    eprintln!("FATAL {msg}");
    for (_, inf) in inflight.drain() {
        let _ = inf.events.send(Ev::Error(Reject { status: 500, code: "internal", msg: "scheduler failed".into() }));
    }
    std::process::exit(2)
}

// ---------------------------------------------------------------------------------------------------------------------
// Connection handling
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Endpoint {
    Chat,
    Text,
}

struct Ctx {
    chunk: usize,
    cmd: mpsc::Sender<Cmd>,
    tok: Arc<Tokenizer>,
    metrics: Arc<Mutex<Snap>>,
    max_new_cap: usize,
}

struct Parsed {
    prompt: Vec<u32>,
    max_new: usize,
    stream: bool,
    share: Option<usize>,
}

fn role_of(s: &str) -> Option<chat::Role> {
    Some(match s {
        "system" => chat::Role::System,
        "developer" => chat::Role::Developer,
        "user" => chat::Role::User,
        "assistant" => chat::Role::Assistant,
        "tool" => chat::Role::Tool,
        _ => return None,
    })
}

/// Text of a message `content`: a string, or an array of parts whose type is "text" (or absent).
fn content_text(c: Option<&Json>) -> Result<String, String> {
    match c {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::Str(s)) => Ok(s.clone()),
        Some(Json::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                match p.get("type").and_then(Json::as_str) {
                    None | Some("text") => {
                        out.push_str(p.get("text").and_then(Json::as_str).ok_or("content part needs a text string")?)
                    }
                    Some(t) => return Err(format!("content part type {t} is not supported")),
                }
            }
            Ok(out)
        }
        Some(_) => Err("message content must be a string or an array of text parts".into()),
    }
}

fn parse_completion(ctx: &Ctx, body: &[u8], ep: Endpoint) -> Result<Parsed, String> {
    let text = std::str::from_utf8(body).map_err(|_| "body is not utf-8".to_string())?;
    let v = json::parse(text)?;
    if !matches!(v, Json::Obj(_)) {
        return Err("body must be a JSON object".into());
    }
    let stream = match v.get("stream") {
        None | Some(Json::Null) => false,
        Some(x) => x.as_bool().ok_or("stream must be a boolean")?,
    };
    let max_new = match v.get("max_tokens") {
        None | Some(Json::Null) => DEFAULT_MAX_NEW.min(ctx.max_new_cap),
        Some(x) => {
            let n = x.as_u64().ok_or("max_tokens must be an integer")? as usize;
            if n == 0 || n > ctx.max_new_cap {
                return Err(format!("max_tokens must be in 1..={}", ctx.max_new_cap));
            }
            n
        }
    };
    let prompt_text = match ep {
        Endpoint::Chat => {
            let msgs = v.get("messages").and_then(Json::as_arr).ok_or("messages must be an array")?;
            if msgs.is_empty() {
                return Err("messages must not be empty".into());
            }
            let mut out = Vec::with_capacity(msgs.len());
            for m in msgs {
                let role = m.get("role").and_then(Json::as_str).ok_or("message.role must be a string")?;
                let role = role_of(role).ok_or_else(|| format!("unknown role {role}"))?;
                out.push(chat::Message::new(role, content_text(m.get("content"))?));
            }
            chat::render_prompt(&out, true)
        }
        Endpoint::Text => v.get("prompt").and_then(Json::as_str).ok_or("prompt must be a string")?.to_string(),
    };
    let prompt = ctx.tok.encode(&prompt_text);
    if prompt.is_empty() {
        return Err("prompt tokenizes to zero tokens".into());
    }
    // share_prefix_tokens (not part of the OpenAI API): store one checkpoint for the first N prompt tokens, shared
    let share = match v.get("share_prefix_tokens") {
        None | Some(Json::Null) => None,
        Some(x) => {
            let n = x.as_u64().ok_or("share_prefix_tokens must be an integer")? as usize;
            if n == 0 || n % ctx.chunk != 0 || n >= prompt.len() {
                return Err(format!("share_prefix_tokens must be a multiple of {} inside the prompt ({} tokens)",
                                   ctx.chunk, prompt.len()));
            }
            Some(n)
        }
    };
    Ok(Parsed { prompt, max_new, stream, share })
}

fn finish_reason(stop: StopReason) -> &'static str {
    match stop {
        StopReason::Eog => "stop",
        StopReason::MaxNew => "length",
    }
}

fn chunk_json(id: u64, ep: Endpoint, created: u64, delta: &str, first: bool, finish: Option<&str>) -> Json {
    let fin = finish.map(Json::s).unwrap_or(Json::Null);
    match ep {
        Endpoint::Chat => {
            let mut d = Vec::new();
            if first {
                d.push(("role", Json::s("assistant")));
            }
            d.push(("content", Json::s(delta)));
            let delta_obj = if finish.is_some() { Json::obj(vec![]) } else { Json::obj(d) };
            Json::obj(vec![
                ("id", Json::s(format!("chatcmpl-{id}"))),
                ("object", Json::s("chat.completion.chunk")),
                ("created", Json::n(created as f64)),
                ("model", Json::s(MODEL_NAME)),
                ("choices", Json::Arr(vec![Json::obj(vec![
                    ("index", Json::n(0.0)),
                    ("delta", delta_obj),
                    ("finish_reason", fin),
                ])])),
            ])
        }
        Endpoint::Text => Json::obj(vec![
            ("id", Json::s(format!("cmpl-{id}"))),
            ("object", Json::s("text_completion")),
            ("created", Json::n(created as f64)),
            ("model", Json::s(MODEL_NAME)),
            ("choices", Json::Arr(vec![Json::obj(vec![
                ("index", Json::n(0.0)),
                ("text", Json::s(delta)),
                ("finish_reason", fin),
            ])])),
        ]),
    }
}

fn usage(prompt: usize, completion: usize) -> Json {
    Json::obj(vec![
        ("prompt_tokens", Json::n(prompt as f64)),
        ("completion_tokens", Json::n(completion as f64)),
        ("total_tokens", Json::n((prompt + completion) as f64)),
    ])
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn log_done(id: u64, ep: Endpoint, stream: bool, prompt: usize, out: usize, ttft_ms: Option<f64>, total: Duration,
            finish: &str) {
    let ttft = ttft_ms.map(|x| format!("{x:.1}")).unwrap_or_else(|| "-".into());
    eprintln!("req id={id} endpoint={} stream={stream} prompt_tokens={prompt} output_tokens={out} ttft_ms={ttft} \
               total_ms={:.1} finish={finish}", if ep == Endpoint::Chat { "chat" } else { "completions" },
              total.as_secs_f64() * 1e3);
}

fn completion(s: &mut TcpStream, ctx: &Ctx, body: &[u8], ep: Endpoint) {
    let t0 = Instant::now();
    let p = match parse_completion(ctx, body, ep) {
        Ok(p) => p,
        Err(msg) => {
            let _ = respond_json(s, 400, &err_json("invalid_request", &msg));
            return;
        }
    };
    let prompt_len = p.prompt.len();
    let streaming = p.stream;
    let (ev_tx, ev_rx) = mpsc::channel();
    let (rep_tx, rep_rx) = mpsc::channel();
    if ctx.cmd.send(Cmd::Submit { prompt: p.prompt, max_new: p.max_new, share: p.share, events: ev_tx, reply: rep_tx })
        .is_err()
    {
        let _ = respond_json(s, 503, &err_json("unavailable", "scheduler is not running"));
        return;
    }
    let id = match rep_rx.recv() {
        Ok(Ok(id)) => id,
        Ok(Err(r)) => {
            let extra = if r.status == 503 { "Retry-After: 1\r\n" } else { "" };
            let _ = respond(s, r.status, "application/json", extra, &err_json(r.code, &r.msg).to_json());
            eprintln!("reject endpoint={} status={} reason={} prompt_tokens={prompt_len}",
                      if ep == Endpoint::Chat { "chat" } else { "completions" }, r.status, r.code);
            return;
        }
        Err(_) => {
            let _ = respond_json(s, 500, &err_json("internal", "scheduler thread exited"));
            return;
        }
    };
    let _ = s.set_nodelay(true);
    let created = now_unix();
    let mut text = TextStream::default();
    let mut ids: Vec<u32> = Vec::new();
    let mut headers_sent = false;
    let tok = ctx.tok.clone();
    let decode = |x: &[u32]| tok.decode(x);
    let cancel = |why: &'static str| {
        let _ = ctx.cmd.send(Cmd::Cancel { id, why });
    };
    loop {
        match ev_rx.recv_timeout(Duration::from_millis(250)) {
            Ok(Ev::Token(t)) => {
                ids.push(t);
                if !streaming {
                    continue;
                }
                if !headers_sent {
                    if s.write_all(SSE_HEAD.as_bytes()).is_err() {
                        cancel("client_gone");
                        return;
                    }
                    headers_sent = true;
                }
                let delta = text.push(t, decode);
                let ev = sse(&chunk_json(id, ep, created, &delta, ids.len() == 1, None).to_json());
                if s.write_all(ev.as_bytes()).is_err() {
                    cancel("client_gone");
                    eprintln!("req id={id} client write failed; cancelled");
                    return;
                }
            }
            Ok(Ev::Done { stop, arrived, first_token }) => {
                let fin = finish_reason(stop);
                let total = t0.elapsed();
                let ttft = (first_token - arrived).as_secs_f64() * 1e3;
                if streaming {
                    if !headers_sent {
                        let _ = s.write_all(SSE_HEAD.as_bytes());
                    }
                    let rest = text.finish(decode);
                    let mut last = chunk_json(id, ep, created, &rest, ids.is_empty(), Some(fin));
                    if let Json::Obj(f) = &mut last {
                        f.push(("usage".into(), usage(prompt_len, ids.len())));
                    }
                    let _ = s.write_all(sse(&last.to_json()).as_bytes());
                    let _ = s.write_all(sse("[DONE]").as_bytes());
                } else {
                    let full = tok.decode(&ids);
                    let body_json = if ep == Endpoint::Chat {
                        Json::obj(vec![
                            ("id", Json::s(format!("chatcmpl-{id}"))),
                            ("object", Json::s("chat.completion")),
                            ("created", Json::n(created as f64)),
                            ("model", Json::s(MODEL_NAME)),
                            ("choices", Json::Arr(vec![Json::obj(vec![
                                ("index", Json::n(0.0)),
                                ("message", Json::obj(vec![("role", Json::s("assistant")), ("content", Json::s(full))])),
                                ("finish_reason", Json::s(fin)),
                            ])])),
                            ("usage", usage(prompt_len, ids.len())),
                        ])
                    } else {
                        Json::obj(vec![
                            ("id", Json::s(format!("cmpl-{id}"))),
                            ("object", Json::s("text_completion")),
                            ("created", Json::n(created as f64)),
                            ("model", Json::s(MODEL_NAME)),
                            ("choices", Json::Arr(vec![Json::obj(vec![
                                ("index", Json::n(0.0)),
                                ("text", Json::s(full)),
                                ("finish_reason", Json::s(fin)),
                            ])])),
                            ("usage", usage(prompt_len, ids.len())),
                        ])
                    };
                    let _ = respond_json(s, 200, &body_json);
                }
                log_done(id, ep, streaming, prompt_len, ids.len(), Some(ttft), total, fin);
                return;
            }
            Ok(Ev::Error(r)) => {
                if headers_sent {
                    let _ = s.write_all(sse(&err_json(r.code, &r.msg).to_json()).as_bytes());
                    let _ = s.write_all(sse("[DONE]").as_bytes());
                } else {
                    let _ = respond_json(s, r.status, &err_json(r.code, &r.msg));
                }
                log_done(id, ep, streaming, prompt_len, ids.len(), None, t0.elapsed(), r.code);
                return;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if client_gone(s) {
                    cancel("client_gone");
                    log_done(id, ep, streaming, prompt_len, ids.len(), None, t0.elapsed(), "client_gone");
                    return;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        }
    }
}

fn handle_conn(mut s: TcpStream, ctx: &Ctx) {
    let _ = s.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = s.set_write_timeout(Some(Duration::from_secs(30)));
    let req = match read_request(&mut s) {
        Ok(r) => r,
        Err((st, msg)) => {
            let _ = respond_json(&mut s, st, &err_json("invalid_request", &msg));
            return;
        }
    };
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/metrics") | ("GET", "/stats") => {
            let snap = ctx.metrics.lock().expect("metrics lock").clone();
            let _ = respond_json(&mut s, 200, &snap.to_json());
        }
        ("GET", "/health") => {
            let _ = respond(&mut s, 200, "text/plain", "", "ok\n");
        }
        ("POST", "/v1/chat/completions") => completion(&mut s, ctx, &req.body, Endpoint::Chat),
        ("POST", "/v1/completions") => completion(&mut s, ctx, &req.body, Endpoint::Text),
        (_, "/metrics" | "/stats" | "/health" | "/v1/chat/completions" | "/v1/completions") => {
            let _ = respond_json(&mut s, 405, &err_json("method_not_allowed", "wrong method for this path"));
        }
        _ => {
            let _ = respond_json(&mut s, 404, &err_json("not_found", "unknown path"));
        }
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_args(&argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(64);
        }
    };
    if let Some(dir) = &args.ckpt_ssd_dir {
        if let Err(e) = std::fs::create_dir_all(dir) {
            eprintln!("--ckpt-ssd-dir {}: {e}", dir.display());
            std::process::exit(64);
        }
        let want = args.ckpt_ssd_mib as u64 * MIB as u64;
        match dir_avail_bytes(dir) {
            Some(avail) if avail >= want => {}
            avail => {
                eprintln!("--ckpt-ssd-dir {}: {} MiB free, {} MiB requested", dir.display(),
                          avail.unwrap_or(0) / MIB as u64, args.ckpt_ssd_mib);
                std::process::exit(64);
            }
        }
    }
    let tok = match Tokenizer::open(&args.shards) {
        Ok(t) => Arc::new(t),
        Err(e) => {
            eprintln!("tokenizer: {e}");
            std::process::exit(1);
        }
    };
    let listener = match TcpListener::bind((args.host.as_str(), args.port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("bind {}:{}: {e}", args.host, args.port);
            std::process::exit(1);
        }
    };
    let metrics = Arc::new(Mutex::new(Snap::default()));
    let (cmd_tx, cmd_rx) = mpsc::channel();
    let (ready_tx, ready_rx) = mpsc::channel();
    {
        let a = args.clone();
        let metrics = metrics.clone();
        thread::spawn(move || scheduler_thread(a, cmd_rx, ready_tx, metrics));
    }
    match ready_rx.recv() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            eprintln!("startup failed: {e}");
            std::process::exit(1);
        }
        Err(_) => {
            eprintln!("startup failed: scheduler thread exited");
            std::process::exit(1);
        }
    }
    println!("READY http://{}:{} cap={} chunk={} kv_pages={} mapped={} slots={} queue_max={} req_timeout_s={}",
             args.host, args.port, args.cap, args.chunk, args.kv_pages, args.mapped, args.slots, args.queue_max,
             args.req_timeout.as_secs());
    let _ = std::io::stdout().flush();

    let conns = Arc::new(AtomicUsize::new(0));
    let ctx = Arc::new(Ctx { chunk: args.chunk, cmd: cmd_tx, tok, metrics, max_new_cap: args.max_new_cap });
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        if conns.load(Ordering::SeqCst) >= MAX_CONNS {
            let mut s = stream;
            let _ = respond_json(&mut s, 503, &err_json("too_many_connections", "connection limit reached"));
            continue;
        }
        conns.fetch_add(1, Ordering::SeqCst);
        let ctx = ctx.clone();
        let conns = conns.clone();
        thread::spawn(move || {
            handle_conn(stream, &ctx);
            conns.fetch_sub(1, Ordering::SeqCst);
        });
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tests (no GPU)
// ---------------------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_ok(s: &str) -> Json {
        json::parse(s).unwrap_or_else(|e| panic!("{s:?}: {e}"))
    }

    #[test]
    fn json_parses_all_kinds() {
        let v = parse_ok(r#" {"a": [1, -2.5, 3e2, true, false, null], "b": {"c": "x"}, "d": []} "#);
        assert_eq!(v.get("a").unwrap().as_arr().unwrap()[1], Json::Num(-2.5));
        assert_eq!(v.get("a").unwrap().as_arr().unwrap()[2], Json::Num(300.0));
        assert_eq!(v.get("a").unwrap().as_arr().unwrap()[3], Json::Bool(true));
        assert_eq!(v.get("a").unwrap().as_arr().unwrap()[5], Json::Null);
        assert_eq!(v.get("b").unwrap().get("c").unwrap().as_str(), Some("x"));
        assert_eq!(v.get("d").unwrap().as_arr().unwrap().len(), 0);
        assert_eq!(v.get("missing"), None);
    }

    #[test]
    fn json_string_escapes_and_surrogates() {
        let v = parse_ok(r#""a\"b\\c\/d\n\t\u00e9\ud83d\ude00\b\f\r""#);
        assert_eq!(v.as_str().unwrap(), "a\"b\\c/d\n\té\u{1F600}\u{8}\u{c}\r");
        // raw multi-byte UTF-8 passes through
        assert_eq!(parse_ok("\"\u{4e2d}\u{6587}\"").as_str(), Some("\u{4e2d}\u{6587}"));
    }

    #[test]
    fn json_rejects_malformed() {
        for bad in ["", "{", "[1,]", "{\"a\" 1}", "{\"a\":1,}", "01", "1.", "-", "1e", "tru", "\"abc",
                    "\"\\x\"", "\"\\ud83d\"", "\"\\ude00\"", "\"a\u{1}b\"", "1 2", "{\"a\":1} x", "\"\\u12G4\""] {
            assert!(json::parse(bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn json_depth_limit() {
        let ok = format!("{}{}", "[".repeat(100), "]".repeat(100));
        assert!(json::parse(&ok).is_ok());
        let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        assert!(json::parse(&deep).is_err());
    }

    #[test]
    fn json_serializes_and_round_trips() {
        let v = Json::obj(vec![
            ("s", Json::s("q\"\\\n\t\u{1}\u{e9}")),
            ("n", Json::n(3.0)),
            ("f", Json::n(2.5)),
            ("nan", Json::n(f64::NAN)),
            ("b", Json::Bool(false)),
            ("z", Json::Null),
            ("a", Json::Arr(vec![Json::n(-7.0)])),
        ]);
        let text = v.to_json();
        assert_eq!(text, "{\"s\":\"q\\\"\\\\\\n\\t\\u0001\u{e9}\",\"n\":3,\"f\":2.5,\"nan\":null,\"b\":false,\"z\":null,\"a\":[-7]}");
        let back = parse_ok(&text);
        assert_eq!(back.get("s").unwrap().as_str(), Some("q\"\\\n\t\u{1}\u{e9}"));
        assert_eq!(back.get("n").unwrap().as_u64(), Some(3));
        assert_eq!(Json::n(-1.0).as_u64(), None);
        assert_eq!(Json::n(1.5).as_u64(), None);
    }

    #[test]
    fn sse_framing_is_one_line_per_event() {
        let payload = Json::obj(vec![("content", Json::s("line1\nline2"))]).to_json();
        let frame = sse(&payload);
        assert_eq!(frame, "data: {\"content\":\"line1\\nline2\"}\n\n");
        assert_eq!(frame.matches('\n').count(), 2);
        assert_eq!(sse("[DONE]"), "data: [DONE]\n\n");
    }

    /// Decoder for the tests: token ids are raw bytes.
    fn bytes_decode(ids: &[u32]) -> String {
        let b: Vec<u8> = ids.iter().map(|&i| i as u8).collect();
        String::from_utf8_lossy(&b).into_owned()
    }

    #[test]
    fn text_stream_holds_back_partial_utf8() {
        let mut t = TextStream::default();
        // U+00E9 is C3 A9: the first byte alone is held back, the pair is emitted once complete
        assert_eq!(t.push(b'a' as u32, bytes_decode), "a");
        assert_eq!(t.push(0xC3, bytes_decode), "");
        assert_eq!(t.push(0xA9, bytes_decode), "\u{e9}");
        assert_eq!(t.push(b'b' as u32, bytes_decode), "b");
        // U+4E2D is E4 B8 AD across three tokens
        assert_eq!(t.push(0xE4, bytes_decode), "");
        assert_eq!(t.push(0xB8, bytes_decode), "");
        assert_eq!(t.push(0xAD, bytes_decode), "\u{4e2d}");
        assert_eq!(t.finish(bytes_decode), "");
    }

    #[test]
    fn text_stream_finish_flushes_incomplete_tail() {
        let mut t = TextStream::default();
        assert_eq!(t.push(0xE4, bytes_decode), "");
        assert_eq!(t.finish(bytes_decode), "\u{FFFD}");
        assert_eq!(t.finish(bytes_decode), "");
    }

    #[test]
    fn text_stream_concatenation_equals_full_decode() {
        let ids: Vec<u32> = "hello, \u{4e16}\u{754c}!".bytes().map(|b| b as u32).collect();
        let mut t = TextStream::default();
        let mut got = String::new();
        for &i in &ids {
            got.push_str(&t.push(i, bytes_decode));
        }
        got.push_str(&t.finish(bytes_decode));
        assert_eq!(got, "hello, \u{4e16}\u{754c}!");
    }

    #[test]
    fn parse_head_accepts_request_line_and_headers() {
        let (m, p, h) = parse_head("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 12\r\n").unwrap();
        assert_eq!((m.as_str(), p.as_str()), ("POST", "/v1/chat/completions"));
        assert_eq!(h[1], ("content-length".to_string(), "12".to_string()));
        assert!(parse_head("GET / HTTP/2.0").is_err());
        assert!(parse_head("GET nopath HTTP/1.1").is_err());
        assert!(parse_head("GET / HTTP/1.1\r\nbadheader\r\n").is_err());
    }

    #[test]
    fn admission_precheck_order_and_codes() {
        let cfg = SchedConfig { vram_floor: 24 * MIB, seq_vram_bytes: 64 * MIB, b_max: 2, ..Default::default() };
        let ok_free = 1000 * MIB;
        let w = Duration::from_secs(60);
        let none = Duration::ZERO;
        // queue full wins
        let r = precheck(&cfg, 4, 4, 0, 0, 1, 100, ok_free, none, w).unwrap_err();
        assert_eq!((r.status, r.code), (503, "queue_full"));
        // pages: 90 reserved + 11 needed > 100
        let r = precheck(&cfg, 0, 4, 0, 90, 11, 100, ok_free, none, w).unwrap_err();
        assert_eq!((r.status, r.code), (503, "kv_pages_unavailable"));
        assert!(precheck(&cfg, 0, 4, 0, 89, 11, 100, ok_free, none, w).is_ok());
        // VRAM: floor 24 + seq 64 = 88 MiB needed
        let r = precheck(&cfg, 0, 4, 0, 0, 1, 100, 87 * MIB, none, w).unwrap_err();
        assert_eq!((r.status, r.code), (503, "vram_unavailable"));
        assert!(precheck(&cfg, 0, 4, 0, 0, 1, 100, 88 * MIB, none, w).is_ok());
        // all slots busy: queue while the head is young, 503 once it has waited queue_wait
        assert!(precheck(&cfg, 0, 4, 2, 0, 1, 100, ok_free, Duration::from_secs(59), w).is_ok());
        let r = precheck(&cfg, 1, 4, 2, 0, 1, 100, ok_free, Duration::from_secs(60), w).unwrap_err();
        assert_eq!((r.status, r.code), (503, "queue_wait_exceeded"));
    }

    #[test]
    fn head_check_rejects_only_a_stuck_head() {
        let t0 = Instant::now();
        let w = Duration::from_secs(60);
        // first sighting of head 7 starts its clock
        let (st, rej) = head_check(None, Some(7), t0, w);
        assert_eq!((st.map(|s| s.0), rej), (Some(7), None));
        // still waiting before the limit
        let (st, rej) = head_check(st, Some(7), t0 + Duration::from_secs(59), w);
        assert_eq!((st.map(|s| s.0), rej), (Some(7), None));
        // at the limit: rejected, and the state is cleared
        let (st, rej) = head_check(st, Some(7), t0 + w, w);
        assert_eq!((st, rej), (None, Some(7)));
        // a new head after an admission starts its own clock
        let (st, rej) = head_check(Some((7, t0)), Some(8), t0 + Duration::from_secs(50), w);
        assert_eq!((st.map(|s| s.0), rej), (Some(8), None));
        // empty queue clears the state
        assert_eq!(head_check(Some((8, t0)), None, t0 + w, w), (None, None));
    }

    #[test]
    fn parse_args_defaults_and_errors() {
        let a = parse_args(&["--port".into(), "9000".into(), "--cap".into(), "4".into()]).unwrap();
        assert_eq!((a.port, a.cap, a.chunk), (9000, 4, 512));
        assert_eq!(a.req_timeout, Duration::from_secs(900));
        assert!(parse_args(&["--port".into()]).is_err());
        assert!(parse_args(&["--bogus".into(), "1".into()]).is_err());
        assert!(parse_args(&["--cap".into(), "0".into()]).is_err());
    }
}
