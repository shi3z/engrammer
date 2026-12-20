//! Storage-precision study of the linear-attention state (recurrent [32][128][128] and conv [8192][3]) on the
//! single-sequence GPU path. Compute stays f32; after every forward call each linear layer's state is rounded to
//! FP16 or BF16 and back (round-trip simulation of f16/bf16 storage, done on the host through pinned memory).
//!
//! Modes (each a fresh sequence, same model, same prompt, greedy decode of 98 ids):
//!   f32_standard  batched prefill (the production path; no rounding)           -- gate reference path
//!   f32_control   per-token prefill and decode, no rounding                    -- the "f32-state run"
//!   f16_rec / f16_conv / f16_all, bf16_rec / bf16_conv / bf16_all              -- rounding of recurrent / conv / both
//! Per-token prefill is used for the rounded modes so that the state is rounded after every token, as storage would.
//!
//! Gate: all ids identical to the reference ids in $CLAUDE_JOB_DIR/tmp/gen128.log ("ids: " line).
//! Logit differences are reported at every step where the mode's ids so far equal the control's (same context).
//! Writes docs/measurements/state_fp16.json (repo root, found from CARGO_MANIFEST_DIR).
//! Run: flock $CLAUDE_JOB_DIR/tmp/gpu.lock target/release/examples/state_fp16_study
use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gpu::forward::{GpuModel, Limits, Sequence};
use engrammer_tokenizer::{chat, sampling, Tokenizer};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Fmt {
    F16,
    Bf16,
}

impl Fmt {
    fn name(self) -> &'static str {
        match self {
            Fmt::F16 => "f16",
            Fmt::Bf16 => "bf16",
        }
    }
}

/// Stored precision of a state tensor, rounded after each call; None keeps f32.
#[derive(Clone, Copy)]
struct Mode {
    name: &'static str,
    batched_prefill: bool,
    rec: Option<Fmt>,
    conv: Option<Fmt>,
}

const MODES: [Mode; 8] = [
    Mode { name: "f32_standard", batched_prefill: true, rec: None, conv: None },
    Mode { name: "f32_control", batched_prefill: false, rec: None, conv: None },
    Mode { name: "f16_rec", batched_prefill: false, rec: Some(Fmt::F16), conv: None },
    Mode { name: "f16_conv", batched_prefill: false, rec: None, conv: Some(Fmt::F16) },
    Mode { name: "f16_all", batched_prefill: false, rec: Some(Fmt::F16), conv: Some(Fmt::F16) },
    Mode { name: "bf16_rec", batched_prefill: false, rec: Some(Fmt::Bf16), conv: None },
    Mode { name: "bf16_conv", batched_prefill: false, rec: None, conv: Some(Fmt::Bf16) },
    Mode { name: "bf16_all", batched_prefill: false, rec: Some(Fmt::Bf16), conv: Some(Fmt::Bf16) },
];

// ---- numeric formats (round to nearest, ties to even) ----

fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let full = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let mut q = full >> shift;
        let rem = full & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        if rem > half || (rem == half && q & 1 == 1) {
            q += 1;
        }
        return sign | q as u16;
    }
    let mut q = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && q & 1 == 1) {
        q += 1;
    }
    sign | q as u16
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal: man * 2^-24
            let v = man as f32 * (1.0 / 16777216.0);
            return if sign != 0 { -v } else { v };
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_bf16(f: f32) -> u16 {
    let x = f.to_bits();
    if f.is_nan() {
        return ((x >> 16) | 0x40) as u16;
    }
    let r = 0x7fff + ((x >> 16) & 1);
    ((x + r) >> 16) as u16
}

fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

fn round_trip(f: f32, fmt: Fmt) -> f32 {
    match fmt {
        Fmt::F16 => f16_to_f32(f32_to_f16(f)),
        Fmt::Bf16 => bf16_to_f32(f32_to_bf16(f)),
    }
}

/// Rounds a device f32 tensor to `fmt` and back, in place, through a pinned host copy.
/// Returns (values that became +-inf, nonzero values that flushed to zero, max |value| before rounding).
fn round_buf(gpu: &Gpu, s: &Stream, buf: &DeviceBuf, fmt: Fmt) -> Result<(usize, usize, f32), String> {
    let mut pin = gpu.pinned(buf.bytes)?;
    gpu.d2h_async(pin.as_mut_slice().as_mut_ptr(), buf.ptr, buf.bytes, s)?;
    s.sync()?;
    let (mut ovf, mut udf, mut mx) = (0usize, 0usize, 0f32);
    for c in pin.as_mut_slice().chunks_exact_mut(4) {
        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        mx = mx.max(v.abs());
        let r = round_trip(v, fmt);
        if r.is_infinite() && v.is_finite() {
            ovf += 1;
        }
        if r == 0.0 && v != 0.0 {
            udf += 1;
        }
        c.copy_from_slice(&r.to_le_bytes());
    }
    gpu.h2d_async(buf.ptr, pin.as_slice().as_ptr(), buf.bytes, s)?;
    s.sync()?;
    Ok((ovf, udf, mx))
}

#[derive(Default, Clone, Copy)]
struct RoundStats {
    overflow: usize,
    underflow: usize,
    max_abs: f32,
}

/// Applies the mode's rounding to every linear layer's state of `seq`.
fn round_state(gpu: &Gpu, s: &Stream, seq: &mut Sequence, mode: Mode, st: &mut RoundStats) -> Result<(), String> {
    for lin in seq.lin.iter().flatten() {
        if let Some(f) = mode.rec {
            let (o, u, m) = round_buf(gpu, s, &lin.recurrent, f)?;
            st.overflow += o;
            st.underflow += u;
            st.max_abs = st.max_abs.max(m);
        }
        if let Some(f) = mode.conv {
            let (o, u, m) = round_buf(gpu, s, &lin.conv, f)?;
            st.overflow += o;
            st.underflow += u;
            st.max_abs = st.max_abs.max(m);
        }
    }
    Ok(())
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn reference_ids(log: &str) -> Vec<u32> {
    let line = log.lines().find(|l| l.starts_with("ids: ")).expect("no 'ids: ' line in reference log");
    let inner = line.trim_start_matches("ids: ").trim().trim_start_matches('[').trim_end_matches(']');
    inner.split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().expect("reference id")).collect()
}

struct RunResult {
    ids: Vec<u32>,
    logits: Vec<Vec<f32>>,
    stats: RoundStats,
    secs: f64,
}

fn run_mode(m: &mut GpuModel, s: &Stream, prompt: &[u32], n: usize, mode: Mode) -> Result<RunResult, String> {
    let mut seq = m.new_sequence()?;
    let mut st = RoundStats::default();
    let t0 = Instant::now();
    let mut logits = if mode.batched_prefill {
        m.forward(&mut seq, prompt)?
    } else {
        let mut last = Vec::new();
        for &tok in prompt {
            last = m.forward(&mut seq, &[tok])?;
            round_state(&m.gpu, s, &mut seq, mode, &mut st)?;
        }
        last
    };
    let mut ids = Vec::new();
    let mut all_logits = Vec::new();
    for _ in 0..n {
        let id = sampling::argmax(&logits);
        if sampling::is_end_of_generation(id) {
            break;
        }
        ids.push(id);
        all_logits.push(logits.clone());
        logits = m.forward(&mut seq, &[id])?;
        round_state(&m.gpu, s, &mut seq, mode, &mut st)?;
    }
    let secs = t0.elapsed().as_secs_f64();
    m.release_sequence(seq)?;
    Ok(RunResult { ids, logits: all_logits, stats: st, secs })
}

fn json_f32s(v: &[f32]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        if x.is_finite() {
            let _ = write!(s, "{x:e}");
        } else {
            s.push_str("null");
        }
    }
    s.push(']');
    s
}

fn json_fmt(f: Option<Fmt>) -> String {
    match f {
        Some(f) => format!("\"{}\"", f.name()),
        None => "null".into(),
    }
}

fn json_u32s(v: &[u32]) -> String {
    let parts: Vec<String> = v.iter().map(|x| x.to_string()).collect();
    format!("[{}]", parts.join(","))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let job = std::env::var("CLAUDE_JOB_DIR").expect("CLAUDE_JOB_DIR not set");
    let ref_path = arg_value(&args, "--ref").unwrap_or_else(|| format!("{job}/tmp/gen128.log"));
    let reference = reference_ids(&std::fs::read_to_string(&ref_path).expect("read reference log"));
    let n = reference.len();
    let prompt_msg = "Explain in three sentences what a KV cache is in a transformer.";

    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let tok = Tokenizer::open(&shards).expect("tokenizer");
    let prompt = tok.encode(&chat::single_user_prompt(prompt_msg));
    eprintln!("prompt tokens: {}  reference ids: {n}", prompt.len());

    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 16, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards, 0, limits).expect("gpu model");
    let s = m.gpu.stream().expect("stream");
    let free_after_open = m.vram_free_total().0;

    // device bytes of one sequence (f32 layout): delta of free memory between the first and second sequence
    let a = m.new_sequence().expect("seq a");
    let f1 = m.vram_free_total().0;
    let b = m.new_sequence().expect("seq b");
    let f2 = m.vram_free_total().0;
    let per_seq_f32 = f1 - f2;
    m.release_sequence(b).expect("release b");
    m.release_sequence(a).expect("release a");
    eprintln!("free VRAM after open {} MiB; per-sequence device bytes (f32 layout) {} MiB", free_after_open >> 20, per_seq_f32 >> 20);

    let mut results: Vec<(Mode, RunResult)> = Vec::new();
    for mode in MODES {
        let r = run_mode(&mut m, &s, &prompt, n, mode).expect("run");
        eprintln!("{:<14} ids {} secs {:.1} overflow {} underflow {} max|state| {:.3e}", mode.name, r.ids.len(),
                  r.secs, r.stats.overflow, r.stats.underflow, r.stats.max_abs);
        results.push((mode, r));
    }

    let control = &results.iter().find(|(m, _)| m.name == "f32_control").unwrap().1;
    let gaps: Vec<f32> = control
        .logits
        .iter()
        .map(|l| {
            let (mut a, mut b) = (f32::MIN, f32::MIN);
            for &v in l {
                if v > a {
                    b = a;
                    a = v;
                } else if v > b {
                    b = v;
                }
            }
            a - b
        })
        .collect();
    let mut json = String::new();
    let _ = write!(json, "{{\n  \"prompt\": \"{prompt_msg}\",\n  \"prompt_tokens\": {},\n  \"reference_ids\": {},\n", prompt.len(), json_u32s(&reference));
    let _ = write!(json, "  \"free_vram_after_open_bytes\": {free_after_open},\n  \"per_sequence_f32_bytes\": {per_seq_f32},\n  \"modes\": [\n");
    for (k, (mode, r)) in results.iter().enumerate() {
        let gate_ok = r.ids.len() == reference.len() && r.ids == reference;
        let first_div = (0..reference.len().max(r.ids.len())).find(|&i| r.ids.get(i) != reference.get(i));
        let common = r.ids.iter().zip(&control.ids).take_while(|(a, b)| a == b).count();
        let mut max_abs = Vec::new();
        let mut rel = Vec::new();
        // steps 0..=common: at step `common` the context is identical, so the logits are comparable even when the
        // argmax differs there (that is the first divergence)
        for i in 0..(common + 1).min(r.logits.len()).min(control.logits.len()) {
            let (a, b) = (&r.logits[i], &control.logits[i]);
            let d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let mag = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            max_abs.push(d);
            rel.push(d / mag);
        }
        let worst = max_abs.iter().cloned().fold(0f32, f32::max);
        println!("{:<14} gate {} first_divergence {:?} identical_prefix_vs_control {} max_logit_abs_diff {:.4e}",
                 mode.name, if gate_ok { "PASS" } else { "FAIL" }, first_div, common, worst);
        let _ = write!(json, "    {{\"name\": \"{}\", \"batched_prefill\": {}, \"rec_fmt\": {}, \"conv_fmt\": {}, \"secs\": {:.2},\n",
                       mode.name, mode.batched_prefill, json_fmt(mode.rec), json_fmt(mode.conv), r.secs);
        let _ = write!(json, "     \"gate_pass\": {gate_ok}, \"first_divergence\": {}, \"overflow\": {}, \"underflow\": {}, \"max_abs_state\": {:e},\n",
                       first_div.map(|x| x.to_string()).unwrap_or("null".into()), r.stats.overflow, r.stats.underflow, r.stats.max_abs);
        let _ = write!(json, "     \"ids\": {},\n     \"identical_prefix_vs_control\": {common},\n", json_u32s(&r.ids));
        let _ = write!(json, "     \"logit_max_abs_diff_vs_control\": {},\n     \"logit_rel_diff_vs_control\": {}}}{}\n",
                       json_f32s(&max_abs), json_f32s(&rel), if k + 1 < results.len() { "," } else { "" });
    }
    let _ = write!(json, "  ],\n  \"control_top1_top2_logit_gap\": {}\n}}\n", json_f32s(&gaps));
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/measurements/state_fp16.json");
    std::fs::create_dir_all(out.parent().unwrap()).expect("mkdir docs/measurements");
    std::fs::write(&out, json).expect("write json");
    eprintln!("wrote {}", out.display());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_known_values() {
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(0.1), 0x2e66);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);
        assert_eq!(f32_to_f16(65520.0), 0x7c00); // rounds to infinity
        assert_eq!(f32_to_f16(1.0 / 16777216.0), 0x0001); // smallest subnormal
        assert_eq!(f32_to_f16(1.0 / 33554432.0), 0x0000); // tie to even at zero
        assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3c00); // tie to even
        assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x0001), 1.0 / 16777216.0);
    }

    #[test]
    fn f16_round_trip_is_idempotent_and_close() {
        let mut s = 7u32;
        for _ in 0..100_000 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
            let r = round_trip(v, Fmt::F16);
            assert_eq!(round_trip(r, Fmt::F16), r);
            assert!((r - v).abs() <= v.abs() / 2048.0 + 1e-7);
        }
    }

    #[test]
    fn bf16_known_values() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(1.0 + 1.0 / 256.0), 0x3f80); // tie to even
        assert_eq!(f32_to_bf16(1.0 + 3.0 / 256.0), 0x3f82);
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }
}
