//! Quality suite: GPU greedy generation vs the CPU Rust reference (engrammer_model::forward::Qwen4) over the prompt set
//! in docs/quality/prompts.json, plus the layer-wise residual error for the 5-token reference prompt. See docs/QUALITY.md.
//!
//! Phases (scratch files in $CLAUDE_JOB_DIR/tmp/qs):
//!   quality_suite tokens                  print prompt token counts (no model)
//!   quality_suite gpu                     greedy generation on the GPU for every prompt (run under flock; GPU only)
//!   quality_suite gpu-layers              GPU residual trace of the 5-token ref prompt (under flock)
//!   quality_suite cpu [--only a,b]        CPU reference, teacher-forced on the GPU ids for the first 32 decode positions;
//!                                         writes qs/results/<id>.json (no GPU; several processes may run in parallel)
//!   quality_suite cpu-layers              CPU residual trace of the 5-token ref prompt (no GPU)
//!   quality_suite report                  merge results and layer tables into docs/measurements/quality_suite.json
//! Model shards: ENGRAMMER_GGUF_DIR (default: the engram_exp model directory). Reference dumps: $CLAUDE_JOB_DIR/tmp/ref5.
//!
//! Teacher forcing: the CPU is fed the GPU's generated ids, so position i compares both paths on the same context. The
//! first divergence is the first position where the CPU argmax differs from the GPU token (identical to the first
//! divergence of two free greedy runs, because the contexts agree up to that point).

use engrammer_gpu::forward::{GpuModel, Limits};
use engrammer_model::forward::{Qwen4, Trace};
use engrammer_tokenizer::{chat, sampling, Tokenizer};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Decode positions compared on the CPU (CPU cost is ~4 s per token).
const CMP: usize = 32;
/// Positions in the summary table (first 16 decode positions).
const SUMMARY_POS: usize = 16;
/// 5-token reference prompt of the llama.cpp dumps in $CLAUDE_JOB_DIR/tmp/ref5.
const REF_TOKENS: [u32; 5] = [760, 6511, 314, 9338, 369];
const N_LAYER: usize = 40;

// ---------- minimal JSON reader (the gpu crate has no serde dependency) ----------

#[derive(Debug, Clone)]
enum J {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}
static NULL: J = J::Null;

impl J {
    fn get(&self, k: &str) -> &J {
        match self {
            J::Obj(v) => v.iter().find(|(kk, _)| kk == k).map(|(_, x)| x).unwrap_or(&NULL),
            _ => &NULL,
        }
    }
    fn s(&self) -> &str {
        if let J::Str(s) = self { s } else { "" }
    }
    fn n(&self) -> f64 {
        if let J::Num(x) = self { *x } else { f64::NAN }
    }
    fn arr(&self) -> &[J] {
        if let J::Arr(v) = self { v } else { &[] }
    }
    fn parse(text: &str) -> J {
        let mut p = Parser { s: text.as_bytes(), i: 0 };
        p.val()
    }
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn val(&mut self) -> J {
        self.ws();
        match self.s[self.i] {
            b'{' => {
                self.i += 1;
                let mut v = Vec::new();
                loop {
                    self.ws();
                    if self.s[self.i] == b'}' {
                        self.i += 1;
                        break;
                    }
                    let k = self.string();
                    self.ws();
                    assert_eq!(self.s[self.i], b':', "json: expected ':'");
                    self.i += 1;
                    let x = self.val();
                    v.push((k, x));
                    self.ws();
                    if self.s[self.i] == b',' {
                        self.i += 1;
                    }
                }
                J::Obj(v)
            }
            b'[' => {
                self.i += 1;
                let mut v = Vec::new();
                loop {
                    self.ws();
                    if self.s[self.i] == b']' {
                        self.i += 1;
                        break;
                    }
                    v.push(self.val());
                    self.ws();
                    if self.s[self.i] == b',' {
                        self.i += 1;
                    }
                }
                J::Arr(v)
            }
            b'"' => J::Str(self.string()),
            b't' => {
                self.i += 4;
                J::Bool(true)
            }
            b'f' => {
                self.i += 5;
                J::Bool(false)
            }
            b'n' => {
                self.i += 4;
                J::Null
            }
            _ => {
                let st = self.i;
                while self.i < self.s.len() && matches!(self.s[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                    self.i += 1;
                }
                J::Num(std::str::from_utf8(&self.s[st..self.i]).unwrap().parse().expect("json number"))
            }
        }
    }
    fn string(&mut self) -> String {
        assert_eq!(self.s[self.i], b'"', "json: expected string");
        self.i += 1;
        let mut out = String::new();
        loop {
            match self.s[self.i] {
                b'"' => {
                    self.i += 1;
                    break;
                }
                b'\\' => {
                    let e = self.s[self.i + 1];
                    self.i += 2;
                    match e {
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'r' => out.push('\r'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'u' => {
                            let h = u32::from_str_radix(std::str::from_utf8(&self.s[self.i..self.i + 4]).unwrap(), 16).unwrap();
                            self.i += 4;
                            out.push(char::from_u32(h).unwrap_or('\u{fffd}'));
                        }
                        c => out.push(c as char), // \" \\ \/
                    }
                }
                _ => {
                    let st = self.i;
                    self.i += 1;
                    while self.i < self.s.len() && (self.s[self.i] & 0xC0) == 0x80 {
                        self.i += 1;
                    }
                    out.push_str(std::str::from_utf8(&self.s[st..self.i]).unwrap());
                }
            }
        }
        out
    }
}

// ---------- JSON writing ----------

fn jstr(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}
fn jnum<T: std::fmt::Display>(v: &[T]) -> String {
    format!("[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))
}
fn fe(x: f64) -> String {
    if x.is_finite() { format!("{x:.6e}") } else { "null".into() }
}

// ---------- shared helpers ----------

struct Prompt {
    id: String,
    category: String,
    raw: bool,
    max_new: usize,
    turns: Vec<String>,
    /// Expected answer of an exact-answer item (accuracy is reported per category).
    answer: Option<String>,
    /// Unit tests appended to the extracted code (code prompts; language from the id suffix _py / _rs).
    tests: Option<String>,
    /// Substring checks on turn texts: (turn index, any of the |-separated alternatives must occur).
    context: Vec<(usize, String)>,
}

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel)
}
fn job_tmp() -> PathBuf {
    PathBuf::from(std::env::var("CLAUDE_JOB_DIR").expect("CLAUDE_JOB_DIR not set")).join("tmp")
}
fn qs_dir() -> PathBuf {
    let d = job_tmp().join("qs");
    std::fs::create_dir_all(d.join("results")).expect("create qs dir");
    d
}
fn gguf_shards() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ]
}
fn gpu_limits() -> Limits {
    // max_tokens bounds one prefill call: the 600-token passages and multi-turn histories need 1024.
    Limits { max_tokens: 1024, page_size: 128, kv_pages: 16, mapped_expert_layers: 3 }
}
fn load_prompts() -> Vec<Prompt> {
    let text = std::fs::read_to_string(repo_path("docs/quality/prompts.json")).expect("read docs/quality/prompts.json");
    let j = J::parse(&text);
    j.get("prompts")
        .arr()
        .iter()
        .map(|p| Prompt {
            id: p.get("id").s().to_string(),
            category: p.get("category").s().to_string(),
            raw: matches!(p.get("raw"), J::Bool(true)),
            max_new: p.get("max_new").n() as usize,
            turns: p.get("turns").arr().iter().map(|t| t.s().to_string()).collect(),
            answer: match p.get("answer") {
                J::Str(s) => Some(s.clone()),
                _ => None,
            },
            tests: match p.get("tests") {
                J::Str(s) => Some(s.clone()),
                _ => None,
            },
            context: p
                .get("context")
                .arr()
                .iter()
                .map(|c| (c.get("turn").n() as usize, c.get("any_of").s().to_string()))
                .collect(),
        })
        .collect()
}
fn read_f32(path: &Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn write_f32(path: &Path, v: &[f32]) {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path, bytes).expect("write f32 file");
}
fn log_softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b as f64));
    let lse = m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
    x.iter().map(|&v| v as f64 - lse).collect()
}
/// Top-k of a teacher-forced CPU position with the log-softmax of the chosen (GPU) token, as one JSON object.
const TOPK: usize = 20;
fn topk_ref(i: usize, logits: &[f32], chosen: Option<u32>) -> String {
    let lp = log_softmax(logits);
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let top: Vec<String> = idx[..TOPK]
        .iter()
        .map(|&t| format!("[{t},{},{}]", fe(logits[t] as f64), fe(lp[t])))
        .collect();
    let chosen_lp = chosen.map(|c| lp[c as usize]).unwrap_or(f64::NAN);
    let chosen_s = chosen.map(|c| c.to_string()).unwrap_or_else(|| "null".into());
    format!("{{\"i\":{i},\"chosen\":{chosen_s},\"chosen_logprob\":{},\"topk\":[{}]}}", fe(chosen_lp), top.join(","))
}

/// KL(p_cpu || p_gpu) in nats over the full vocabulary.
fn kl_cpu_gpu(cpu: &[f32], gpu: &[f32]) -> f64 {
    let (lp, lq) = (log_softmax(cpu), log_softmax(gpu));
    lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum()
}
fn top1_gap(x: &[f32]) -> f32 {
    let (mut a, mut b) = (f32::MIN, f32::MIN);
    for &v in x {
        if v > a {
            b = a;
            a = v;
        } else if v > b {
            b = v;
        }
    }
    a - b
}
/// (max abs difference, max abs difference / max |reference|, cosine similarity)
fn compare(a: &[f32], reference: &[f32]) -> (f64, f64, f64) {
    assert_eq!(a.len(), reference.len(), "length mismatch");
    let (mut dmax, mut smax, mut dot, mut na, mut nb) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(reference) {
        let (x, y) = (*x as f64, *y as f64);
        dmax = dmax.max((x - y).abs());
        smax = smax.max(y.abs());
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    (dmax, dmax / smax.max(1e-30), dot / (na.sqrt() * nb.sqrt()).max(1e-30))
}

// ---------- phase: tokens ----------

fn phase_tokens() {
    let tok = Tokenizer::open(&gguf_shards()).expect("tokenizer");
    for p in load_prompts() {
        let text = if p.raw { p.turns[0].clone() } else { chat::render_prompt(&[chat::Message::user(p.turns[0].clone())], true) };
        println!("{:<18} {:<17} turns {}  first-turn prompt tokens {}", p.id, p.category, p.turns.len(), tok.encode(&text).len());
    }
}

// ---------- phase: gpu ----------

fn phase_gpu() {
    let prompts = load_prompts();
    let tok = Tokenizer::open(&gguf_shards()).expect("tokenizer");
    let mut m = GpuModel::open(&gguf_shards(), 0, gpu_limits()).expect("gpu model");
    let dir = qs_dir();
    for p in &prompts {
        let mut history: Vec<chat::Message> = Vec::new();
        for (k, user) in p.turns.iter().enumerate() {
            let text = if p.raw {
                user.clone()
            } else {
                let mut msgs = history.clone();
                msgs.push(chat::Message::user(user.clone()));
                chat::render_prompt(&msgs, true)
            };
            let prompt_ids = tok.encode(&text);
            let t0 = Instant::now();
            let mut seq = m.new_sequence().expect("sequence");
            let mut logits = m.forward(&mut seq, &prompt_ids).expect("prefill");
            let (mut gen, mut rows, mut gaps) = (Vec::<u32>::new(), Vec::<f32>::new(), Vec::<f32>::new());
            let mut stop = "max_new";
            for i in 0..p.max_new {
                let id = sampling::argmax(&logits);
                if sampling::is_end_of_generation(id) {
                    stop = "eos";
                    break;
                }
                if i < CMP {
                    rows.extend_from_slice(&logits);
                    gaps.push(top1_gap(&logits));
                }
                gen.push(id);
                if i + 1 < p.max_new {
                    logits = m.forward(&mut seq, &[id]).expect("decode");
                }
            }
            m.release_sequence(seq).expect("release");
            let n_rows = gaps.len();
            let vocab = if n_rows > 0 { rows.len() / n_rows } else { 0 };
            let decoded = tok.decode(&gen);
            let stem = format!("gpu_{}_t{k}", p.id);
            write_f32(&dir.join(format!("{stem}.logits.bin")), &rows);
            let meta = format!(
                "{{\"id\":{},\"turn\":{k},\"prompt_text\":{},\"prompt_ids\":{},\"gen_ids\":{},\"stop\":{},\"text\":{},\"n_rows\":{n_rows},\"vocab\":{vocab},\"gap\":{},\"seconds\":{:.2}}}\n",
                jstr(&p.id),
                jstr(&text),
                jnum(&prompt_ids),
                jnum(&gen),
                jstr(stop),
                jstr(&decoded),
                jnum(&gaps.iter().map(|g| format!("{g:.6}")).collect::<Vec<_>>()),
                t0.elapsed().as_secs_f64()
            );
            std::fs::write(dir.join(format!("{stem}.json")), meta).expect("write meta");
            eprintln!(
                "[gpu] {} turn {k}: prompt {} tokens, generated {} ({stop}), {:.1}s",
                p.id,
                prompt_ids.len(),
                gen.len(),
                t0.elapsed().as_secs_f64()
            );
            if !p.raw {
                history.push(chat::Message::user(user.clone()));
                history.push(chat::Message::assistant(decoded));
            }
        }
    }
}

// ---------- phase: gpu-layers / cpu-layers ----------

fn phase_gpu_layers() {
    let mut m = GpuModel::open(&gguf_shards(), 0, gpu_limits()).expect("gpu model");
    let mut seq = m.new_sequence().expect("sequence");
    let (_logits, tr) = m.forward_traced(&mut seq, &REF_TOKENS).expect("traced forward");
    assert_eq!(tr.len(), N_LAYER);
    let dir = qs_dir();
    for (il, layer) in tr.iter().enumerate() {
        write_f32(&dir.join(format!("layer_gpu_{il}.bin")), layer);
    }
    eprintln!("[gpu-layers] wrote {} layers", tr.len());
}

fn phase_cpu_layers() {
    let mut m = Qwen4::open(&gguf_shards(), 64, 512).expect("cpu model");
    let mut sess = m.new_session().expect("session");
    let mut tr = Trace { layers: Vec::new(), hc_init: Vec::new() };
    let t0 = Instant::now();
    m.forward(&mut sess, &REF_TOKENS, Some(&mut tr)).expect("cpu forward");
    eprintln!("[cpu-layers] forward of 5 tokens in {:.1}s", t0.elapsed().as_secs_f64());
    let dir = qs_dir();
    write_f32(&dir.join("hc_cpu.bin"), &tr.hc_init);
    for (il, layer) in tr.layers.iter().enumerate() {
        write_f32(&dir.join(format!("layer_cpu_{il}.bin")), layer);
    }
}

// ---------- phase: cpu ----------

fn phase_cpu(only: Option<Vec<String>>) {
    let prompts = load_prompts();
    let dir = qs_dir();
    let mut m = Qwen4::open(&gguf_shards(), 64, 1024).expect("cpu model");
    for p in &prompts {
        if let Some(o) = &only {
            if !o.iter().any(|x| x == &p.id) {
                continue;
            }
        }
        let mut turns_json = Vec::new();
        for k in 0..p.turns.len() {
            let stem = format!("gpu_{}_t{k}", p.id);
            let meta = J::parse(&std::fs::read_to_string(dir.join(format!("{stem}.json"))).expect("run the gpu phase first"));
            let prompt_ids: Vec<u32> = meta.get("prompt_ids").arr().iter().map(|x| x.n() as u32).collect();
            let gen_ids: Vec<u32> = meta.get("gen_ids").arr().iter().map(|x| x.n() as u32).collect();
            let n_rows = meta.get("n_rows").n() as usize;
            let vocab = meta.get("vocab").n() as usize;
            let rows = read_f32(&dir.join(format!("{stem}.logits.bin")));
            assert_eq!(rows.len(), n_rows * vocab);

            let t0 = Instant::now();
            let mut sess = m.new_session().expect("session");
            let mut cl = m.forward(&mut sess, &prompt_ids, None).expect("cpu prefill");
            let mut pos = Vec::new();
            let mut refpos = Vec::new();
            let (mut agree, mut div) = (0usize, None::<usize>);
            for i in 0..n_rows {
                if i > 0 {
                    cl = m.forward(&mut sess, &[gen_ids[i - 1]], None).expect("cpu decode");
                }
                let g = &rows[i * vocab..(i + 1) * vocab];
                let (ct, gt) = (sampling::argmax(&cl), sampling::argmax(g));
                let max_cpu = cl.iter().fold(0f32, |a, &v| a.max(v.abs()));
                let (dmax, _, _) = compare(g, &cl);
                let rel = dmax / (max_cpu as f64).max(1e-30);
                let kl = kl_cpu_gpu(&cl, g);
                refpos.push(topk_ref(i, &cl, gen_ids.get(i).copied()));
                if ct == gt {
                    agree += 1;
                } else if div.is_none() {
                    div = Some(i);
                }
                pos.push(format!(
                    "{{\"i\":{i},\"gpu_top1\":{gt},\"cpu_top1\":{ct},\"max_abs\":{},\"rel\":{},\"kl\":{}}}",
                    fe(dmax),
                    fe(rel),
                    fe(kl)
                ));
            }
            let agree_frac = if n_rows > 0 { agree as f64 / n_rows as f64 } else { f64::NAN };
            // saved CPU reference (docs/quality/ref): token ids, top-k logits and log-softmax of the chosen token
            let ref_dir = repo_path("docs/quality/ref");
            std::fs::create_dir_all(&ref_dir).expect("ref dir");
            std::fs::write(
                ref_dir.join(format!("{}_t{k}.json", p.id)),
                format!(
                    "{{\"id\":{},\"turn\":{k},\"topk\":{TOPK},\"prompt_ids\":{},\"gen_ids\":{},\"positions\":[{}]}}\n",
                    jstr(&p.id),
                    jnum(&prompt_ids),
                    jnum(&gen_ids),
                    refpos.join(",")
                ),
            )
            .expect("write ref");
            eprintln!(
                "[cpu] {} turn {k}: {n_rows} positions, top1 agree {agree}/{n_rows}, first divergence {:?}, {:.0}s",
                p.id,
                div,
                t0.elapsed().as_secs_f64()
            );
            turns_json.push(format!(
                "{{\"turn\":{k},\"prompt_text\":{},\"prompt_tokens\":{},\"gen_tokens\":{},\"stop\":{},\"text\":{},\"n_cmp\":{n_rows},\"divergence\":{},\"top1_agree\":{},\"positions\":[{}]}}",
                jstr(meta.get("prompt_text").s()),
                prompt_ids.len(),
                gen_ids.len(),
                jstr(meta.get("stop").s()),
                jstr(meta.get("text").s()),
                div.map(|d| d.to_string()).unwrap_or_else(|| "null".into()),
                fe(agree_frac),
                pos.join(",")
            ));
        }
        let out = format!(
            "{{\"id\":{},\"category\":{},\"turns\":[{}]}}\n",
            jstr(&p.id),
            jstr(&p.category),
            turns_json.join(",")
        );
        std::fs::write(dir.join("results").join(format!("{}.json", p.id)), out).expect("write result");
    }
}

// ---------- phase: report ----------

/// Layer table: GPU and CPU residuals against the llama.cpp dumps, and GPU against CPU.
fn layer_table() -> Vec<String> {
    let dir = qs_dir();
    let refdir = job_tmp().join("ref5");
    let mut rows = Vec::new();
    let hc_ref = read_f32(&refdir.join("hc_init.bin"));
    let (d, r, c) = compare(&read_f32(&dir.join("hc_cpu.bin")), &hc_ref);
    rows.push(format!(
        "{{\"layer\":\"hc_init\",\"gpu_vs_ref\":null,\"cpu_vs_ref\":{{\"max_abs\":{},\"rel\":{},\"cos\":{}}},\"gpu_vs_cpu\":null}}",
        fe(d),
        fe(r),
        fe(c)
    ));
    for il in 0..N_LAYER {
        let rf = read_f32(&refdir.join(format!("l_last_{il}.bin")));
        let g = read_f32(&dir.join(format!("layer_gpu_{il}.bin")));
        let cpu = read_f32(&dir.join(format!("layer_cpu_{il}.bin")));
        let (gd, gr, gc) = compare(&g, &rf);
        let (cd, cr, cc) = compare(&cpu, &rf);
        let (xd, xr, xc) = compare(&g, &cpu);
        rows.push(format!(
            "{{\"layer\":{il},\"gpu_vs_ref\":{{\"max_abs\":{},\"rel\":{},\"cos\":{}}},\"cpu_vs_ref\":{{\"max_abs\":{},\"rel\":{},\"cos\":{}}},\"gpu_vs_cpu\":{{\"max_abs\":{},\"rel\":{},\"cos\":{}}}}}",
            fe(gd), fe(gr), fe(gc), fe(cd), fe(cr), fe(cc), fe(xd), fe(xr), fe(xc)
        ));
        eprintln!(
            "layer {il:>2}  gpu-ref rel {gr:.3e}  cpu-ref rel {cr:.3e}  gpu-cpu max_abs {xd:.3e} rel {xr:.3e}"
        );
    }
    rows
}

/// Whole-word, case-insensitive match of `answer` in `text` (words split on non-alphanumeric characters).
fn contains_word(text: &str, answer: &str) -> bool {
    text.split(|c: char| !c.is_alphanumeric()).any(|w| w.eq_ignore_ascii_case(answer))
}

/// Case-insensitive substring match against any of the `|`-separated alternatives.
fn contains_any(text: &str, any_of: &str) -> bool {
    let t = text.to_lowercase();
    any_of.split('|').any(|a| t.contains(&a.to_lowercase()))
}

/// Body of the first fenced code block tagged `lang` in a reply.
fn first_block(text: &str, lang: &str) -> Option<String> {
    let tag = format!("```{lang}");
    let start = text.find(&tag)? + tag.len();
    let rest = &text[start..];
    let body = &rest[rest.find('\n')? + 1..];
    Some(body[..body.find("```")?].to_string())
}

/// Runs `prog` under `timeout` with a cleared environment in `dir`. Returns (exit ok, last output line).
fn run_sandboxed(dir: &Path, prog: &str, args: &[&str], secs: u64) -> (bool, String) {
    let out = std::process::Command::new("/usr/bin/timeout")
        .arg(secs.to_string())
        .arg(prog)
        .args(args)
        .current_dir(dir)
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .output();
    match out {
        Ok(o) => {
            let text = String::from_utf8_lossy(&o.stdout).to_string() + &String::from_utf8_lossy(&o.stderr);
            (o.status.success(), text.lines().last().unwrap_or("").to_string())
        }
        Err(e) => (false, format!("spawn failed: {e}")),
    }
}

fn sandbox_dir(id: &str) -> PathBuf {
    let d = job_tmp().join("sandbox").join(id);
    std::fs::create_dir_all(&d).expect("sandbox dir");
    d
}

/// Python: the extracted function plus the unit tests run in a fresh isolated interpreter; pass = tests print TESTS-OK.
fn check_python(id: &str, reply: &str, tests: &str) -> (bool, String) {
    let Some(code) = first_block(reply, "python") else { return (false, "no python block".into()) };
    let dir = sandbox_dir(id);
    std::fs::write(dir.join("prog.py"), format!("{code}\n\n{tests}\n")).expect("write prog.py");
    let (ok, last) = run_sandboxed(&dir, "python3", &["-I", "prog.py"], 10);
    (ok && last.contains("TESTS-OK"), last)
}

/// Rust: the extracted code plus #[test] functions, built with rustc --test and run; pass = exit 0.
fn check_rust(id: &str, reply: &str, tests: &str) -> (bool, String) {
    let Some(code) = first_block(reply, "rust") else { return (false, "no rust block".into()) };
    let dir = sandbox_dir(id);
    std::fs::write(dir.join("prog.rs"), format!("{code}\n\n{tests}\n")).expect("write prog.rs");
    let rustc = format!("{}/.cargo/bin/rustc", std::env::var("HOME").expect("HOME"));
    let (ok, msg) = run_sandboxed(&dir, &rustc, &["--test", "--edition", "2021", "-o", "prog_test", "prog.rs"], 120);
    if !ok {
        return (false, format!("compile failed: {msg}"));
    }
    run_sandboxed(&dir, "./prog_test", &[], 10)
}

/// Per-turn record of a result file.
struct TurnRec {
    turn: usize,
    text: String,
    gen: usize,
    div: Option<usize>,
    agree: f64,
    kl16_mean: f64,
    kl16_max: f64,
    kl32_max: f64,
    rel16_max: f64,
}

fn turn_recs(j: &J) -> Vec<TurnRec> {
    j.get("turns")
        .arr()
        .iter()
        .map(|t| {
            let positions = t.get("positions").arr();
            let kl: Vec<f64> = positions.iter().map(|x| x.get("kl").n()).collect();
            let kl16 = &kl[..kl.len().min(SUMMARY_POS)];
            TurnRec {
                turn: t.get("turn").n() as usize,
                text: t.get("text").s().to_string(),
                gen: t.get("gen_tokens").n() as usize,
                div: match t.get("divergence") {
                    J::Num(x) => Some(*x as usize),
                    _ => None,
                },
                agree: t.get("top1_agree").n(),
                kl16_mean: kl16.iter().sum::<f64>() / kl16.len().max(1) as f64,
                kl16_max: kl16.iter().cloned().fold(0f64, f64::max),
                kl32_max: kl.iter().cloned().fold(0f64, f64::max),
                rel16_max: positions.iter().take(SUMMARY_POS).map(|x| x.get("rel").n()).fold(0f64, f64::max),
            }
        })
        .collect()
}

fn phase_report(tag: Option<String>) {
    let prompts = load_prompts();
    let dir = qs_dir();
    let mut turn_json = Vec::new();
    let mut prompt_json = Vec::new();
    let mut details = Vec::new();
    // category -> (correct, total) over the exact-answer items
    let mut acc: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    println!(
        "{:<18} {:>3} {:>5} {:>5} {:>8} {:>10} {:>10} {:>10} {:>8}",
        "prompt", "trn", "gen", "div", "top1/32", "KL16 mean", "KL16 max", "KL32 max", "rel16 max"
    );
    for p in &prompts {
        let path = dir.join("results").join(format!("{}.json", p.id));
        let Ok(text) = std::fs::read_to_string(&path) else {
            println!("{:<18} missing (cpu phase not run)", p.id);
            continue;
        };
        let j = J::parse(&text);
        details.push(text.trim().to_string());
        let recs = turn_recs(&j);
        for r in &recs {
            println!(
                "{:<18} {:>3} {:>5} {:>5} {:>8.4} {:>10.3e} {:>10.3e} {:>10.3e} {:>9.3e}",
                p.id,
                r.turn,
                r.gen,
                r.div.map(|d| d.to_string()).unwrap_or_else(|| "none".into()),
                r.agree,
                r.kl16_mean,
                r.kl16_max,
                r.kl32_max,
                r.rel16_max
            );
            turn_json.push(format!(
                "{{\"id\":{},\"category\":{},\"turn\":{},\"gen_tokens\":{},\"divergence\":{},\"top1_agree_32\":{},\"kl16_mean\":{},\"kl16_max\":{},\"kl32_max\":{},\"rel16_max\":{}}}",
                jstr(&p.id),
                jstr(&p.category),
                r.turn,
                r.gen,
                r.div.map(|d| d.to_string()).unwrap_or_else(|| "null".into()),
                fe(r.agree),
                fe(r.kl16_mean),
                fe(r.kl16_max),
                fe(r.kl32_max),
                fe(r.rel16_max)
            ));
        }

        // task checks on the first turn (exact answer, code tests, reading facts), then the context checks of later turns
        let t0 = recs.first().map(|r| r.text.as_str()).unwrap_or("");
        // Unicode subscript digits (H₂O) are normalised to ASCII before the exact match
        let t0_ascii: String = t0.chars().map(|c| match c { '₀'..='₉' => char::from(b'0' + (c as u32 - '₀' as u32) as u8), c => c }).collect();
        let answer_ok = p.answer.as_ref().map(|a| contains_word(&t0_ascii, a));
        if let Some(c) = answer_ok {
            let e = acc.entry(p.category.clone()).or_insert((0, 0));
            e.1 += 1;
            if c {
                e.0 += 1;
            }
        }
        let code_ok = p.tests.as_ref().map(|tests| {
            if p.id.ends_with("_py") {
                check_python(&p.id, t0, tests)
            } else {
                check_rust(&p.id, t0, tests)
            }
        });
        let ctx: Vec<(usize, String, bool)> = p
            .context
            .iter()
            .map(|(ti, any)| {
                let txt = recs.iter().find(|r| r.turn == *ti).map(|r| r.text.as_str()).unwrap_or("");
                (*ti, any.clone(), contains_any(txt, any))
            })
            .collect();
        // CPU agreement: every compared position of every turn has the same argmax on CPU and GPU
        let cpu_agree = recs.iter().all(|r| r.div.is_none());
        let mut fails: Vec<String> = Vec::new();
        if answer_ok == Some(false) {
            fails.push("answer".into());
        }
        if let Some((ok, _)) = &code_ok {
            if !ok {
                fails.push("code".into());
            }
        }
        if ctx.iter().any(|c| !c.2) {
            fails.push("context".into());
        }
        if !cpu_agree {
            fails.push("cpu-top1".into());
        }
        let has_check = answer_ok.is_some() || code_ok.is_some() || !ctx.is_empty();
        let verdict = if !fails.is_empty() {
            format!("FAIL ({})", fails.join(","))
        } else if has_check {
            "PASS".to_string()
        } else {
            "UNCHECKED (judged by reading)".to_string()
        };
        println!(
            "  -> {:<18} answer {:<5} code {:<22} context {:<8} cpu-top1 {:<3} {}",
            p.id,
            match answer_ok {
                Some(true) => "yes".to_string(),
                Some(false) => "no".to_string(),
                None => "-".to_string(),
            },
            match &code_ok {
                Some((ok, msg)) => format!("{} {}", if *ok { "pass" } else { "fail" }, msg.chars().take(14).collect::<String>()),
                None => "-".to_string(),
            },
            if ctx.is_empty() {
                "-".to_string()
            } else {
                format!("{}/{}", ctx.iter().filter(|c| c.2).count(), ctx.len())
            },
            if cpu_agree { "all" } else { "no" },
            verdict
        );
        let ctx_json: Vec<String> = ctx
            .iter()
            .map(|(ti, any, ok)| format!("{{\"turn\":{ti},\"any_of\":{},\"pass\":{ok}}}", jstr(any)))
            .collect();
        prompt_json.push(format!(
            "{{\"id\":{},\"category\":{},\"answer\":{},\"answer_pass\":{},\"code_pass\":{},\"code_detail\":{},\"context\":[{}],\"cpu_top1_all_positions\":{},\"verdict\":{}}}",
            jstr(&p.id),
            jstr(&p.category),
            p.answer.as_ref().map(|a| jstr(a)).unwrap_or_else(|| "null".into()),
            answer_ok.map(|b| b.to_string()).unwrap_or_else(|| "null".into()),
            code_ok.as_ref().map(|(b, _)| b.to_string()).unwrap_or_else(|| "null".into()),
            code_ok.as_ref().map(|(_, m)| jstr(m)).unwrap_or_else(|| "null".into()),
            ctx_json.join(","),
            cpu_agree,
            jstr(&verdict)
        ));
    }
    println!("\naccuracy on exact-answer items (whole-word match of the expected answer in the GPU greedy text):");
    let mut acc_json = Vec::new();
    for (cat, (c, n)) in &acc {
        println!("  {cat:<14} {c}/{n} = {:.3}", *c as f64 / *n as f64);
        acc_json.push(format!("{}:{{\"correct\":{c},\"total\":{n},\"accuracy\":{}}}", jstr(cat), fe(*c as f64 / *n as f64)));
    }
    let layers = layer_table();
    let out = format!(
        "{{\n\"description\": \"Quality suite. Reference: the CPU Rust path (engrammer_model::forward::Qwen4). GPU = engrammer_gpu::forward::GpuModel (greedy, forward). The CPU is teacher-forced on the GPU ids for the first {CMP} decode positions. logit rel = max_abs / max|cpu logit|; kl = KL(p_cpu || p_gpu) in nats per position; KL16 = first {SUMMARY_POS} positions. Layer rel = max_abs / max|reference|. Expert-selection agreement is not measured (the CPU path has no route trace).\",\n\"accuracy\": {{{}}},\n\"prompt_checks\": [\n{}\n],\n\"turn_summary\": [\n{}\n],\n\"layers\": [\n{}\n],\n\"details\": [\n{}\n]\n}}\n",
        acc_json.join(","),
        prompt_json.join(",\n"),
        turn_json.join(",\n"),
        layers.join(",\n"),
        details.join(",\n")
    );
    let dest = match &tag {
        Some(t) => repo_path(&format!("docs/quality/report_{t}.json")),
        None => repo_path("docs/measurements/quality_suite.json"),
    };
    std::fs::create_dir_all(dest.parent().unwrap()).expect("measurements dir");
    std::fs::write(&dest, out).expect("write quality_suite.json");
    println!("wrote {} ({} turns, {} layer rows)", dest.display(), turn_json.len(), layers.len());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let only = args.iter().position(|a| a == "--only").map(|i| args[i + 1].split(',').map(|s| s.to_string()).collect::<Vec<_>>());
    match args.get(1).map(|s| s.as_str()) {
        Some("tokens") => phase_tokens(),
        Some("gpu") => phase_gpu(),
        Some("gpu-layers") => phase_gpu_layers(),
        Some("cpu") => phase_cpu(only),
        Some("cpu-layers") => phase_cpu_layers(),
        Some("report") => phase_report(args.iter().position(|a| a == "--tag").map(|i| args[i + 1].clone())),
        _ => eprintln!("usage: quality_suite <tokens|gpu|gpu-layers|cpu [--only a,b]|cpu-layers|report>"),
    }
}
