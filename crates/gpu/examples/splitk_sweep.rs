//! Split-K sweep of the dense GEMM paths (gemm_b) and of the expert GEMVs (moe_b), with the errors of every split against the
//! ks = 1 output and against an f64 reference. Writes docs/measurements/splitk.json and prints the tables.
//!
//! Dense: shapes of the production model (Qwen4-35B-A3B). For each shape and B in {1, 2, 4, 8, 16, 24, 32}: the ks = 1
//! production path (gemm_b_path with pick), then ks in {2, 4, 8, 16, 32} on the small path (B <= 8: TwoStage, Persistent,
//! LastBlock) or the mma path (B > 8: TwoStage). Invalid (K, ks) combinations are reported as n/a.
//! Errors: B in {1, 8, 32}, every valid variant, relative L2 and max abs against ks = 1 and against f64 (first 128 rows).
//! MoE: layer 0 (resident experts) at B in {8, 16, 32}, expert-parallel (ks = 1, production) against split-K for the gate/up
//! and down GEMVs over ks in {2, 4, 8} (gate/up) and {2} (down, K = 512 holds two superblocks).
//!
//! Timing: CUDA events, median of 20 calls after 3 warm-up calls, under the GPU lock:
//!   flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example splitk_sweep
//! Env: ENGRAMMER_GGUF_DIR (MoE section). Weight values: f16 scales 0.0625 (timings representative, values synthetic).
use std::fmt::Write as _;
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::gemm_b::{gemm_b_path, gemm_b_small_splitk, gemm_b_split, pick, Path, SkVariant};
use engrammer_gpu::gemv::WKind;
use engrammer_gpu::moe::MoeLayer;
use engrammer_gpu::moe_b::{self, MoeBScratch};
use engrammer_gpu::splitk::{self, reference, Scratch};
use engrammer_model::hparams::Hparams;

const RUNS: usize = 20;
const BATCHES: [usize; 7] = [1, 2, 4, 8, 16, 24, 32];
const KS: [usize; 5] = [2, 4, 8, 16, 32];
const ERR_BATCHES: [usize; 3] = [1, 8, 32];
const NREF: usize = 128;

struct Shape {
    name: &'static str,
    kind: WKind,
    rows: usize,
    k: usize,
}

const SHAPES: [Shape; 11] = [
    Shape { name: "qkvz 2048->12288", kind: WKind::Q8_0, rows: 12288, k: 2048 },
    Shape { name: "attn out / linattn out 4096->2048", kind: WKind::Q8_0, rows: 2048, k: 4096 },
    Shape { name: "attn q 2048->8192", kind: WKind::Q8_0, rows: 8192, k: 2048 },
    Shape { name: "attn k,v 2048->512", kind: WKind::Q8_0, rows: 512, k: 2048 },
    Shape { name: "shared gate,up 2048->512", kind: WKind::Q8_0, rows: 512, k: 2048 },
    Shape { name: "shared down 512->2048", kind: WKind::Q8_0, rows: 2048, k: 512 },
    Shape { name: "expert gate/up 2048->512 Q4_K", kind: WKind::Q4K, rows: 512, k: 2048 },
    Shape { name: "expert gate/up 2048->512 Q5_K", kind: WKind::Q5K, rows: 512, k: 2048 },
    Shape { name: "expert down 512->2048 Q5_K", kind: WKind::Q5K, rows: 2048, k: 512 },
    Shape { name: "expert down 512->2048 Q6_K", kind: WKind::Q6K, rows: 2048, k: 512 },
    Shape { name: "LM head 2048->248320 Q6_K", kind: WKind::Q6K, rows: 248320, k: 2048 },
];

fn kind_label(kind: WKind) -> &'static str {
    match kind {
        WKind::Q8_0 => "Q8_0",
        WKind::Q4K => "Q4_K",
        WKind::Q5K => "Q5_K",
        WKind::Q6K => "Q6_K",
        WKind::F32 => "F32",
        WKind::BF16 => "BF16",
    }
}

fn variant_label(v: SkVariant) -> &'static str {
    match v {
        SkVariant::TwoStage => "two_stage",
        SkVariant::Persistent(_) => "persistent",
        SkVariant::LastBlock => "last_block",
    }
}

/// Uniform values in [-1, 1) (deterministic).
fn uniform(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

fn upload_bytes(gpu: &Gpu, s: &Stream, bytes: &[u8]) -> Result<DeviceBuf, String> {
    let d = gpu.alloc(bytes.len())?;
    gpu.h2d_async(d.ptr, bytes.as_ptr(), bytes.len(), s)?;
    s.sync()?;
    Ok(d)
}

fn upload_f32(gpu: &Gpu, s: &Stream, v: &[f32]) -> Result<DeviceBuf, String> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload_bytes(gpu, s, &bytes)
}

fn download_f32(gpu: &Gpu, s: &Stream, src: &DeviceBuf, n: usize) -> Result<Vec<f32>, String> {
    let mut h = vec![0u8; n * 4];
    gpu.d2h_async(h.as_mut_ptr(), src.ptr, n * 4, s)?;
    s.sync()?;
    Ok(h.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Median over RUNS timed calls (ms); the stream is synchronised once per series.
fn median_ms(s: &Stream, mut f: impl FnMut() -> Result<(), String>) -> Result<f64, String> {
    for _ in 0..3 {
        f()?;
    }
    s.sync()?;
    let mut evs = Vec::with_capacity(RUNS);
    for _ in 0..RUNS {
        let (a, b) = (Event::new()?, Event::new()?);
        a.record(s)?;
        f()?;
        b.record(s)?;
        evs.push((a, b));
    }
    evs.last().unwrap().1.synchronize()?;
    let mut t: Vec<f64> = evs.iter().map(|(a, b)| b.elapsed_ms(a).map(|v| v as f64)).collect::<Result<_, _>>()?;
    t.sort_by(|x, y| x.partial_cmp(y).unwrap());
    Ok(t[RUNS / 2])
}

/// One timed configuration: `first` runs once to validate (Err = n/a), then the median.
fn time_or_na(s: &Stream, mut f: impl FnMut() -> Result<(), String>) -> Result<Option<f64>, String> {
    match f() {
        Err(_) => Ok(None),
        Ok(()) => {
            s.sync()?;
            Ok(Some(median_ms(s, f)?))
        }
    }
}

/// One dense call: the path of the variant, on ks parts. Path::Mma for B > 8, the small path otherwise.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Call {
    Base,
    Small(SkVariant, usize),
    Mma(usize),
}

impl Call {
    fn label(self) -> (&'static str, &'static str, usize) {
        match self {
            Call::Base => ("production", "single", 1),
            Call::Small(v, ks) => ("small", variant_label(v), ks),
            Call::Mma(ks) => ("mma", "two_stage", ks),
        }
    }
}

struct Ctx<'a> {
    gpu: &'a Gpu,
    s: &'a Stream,
    w: CUdev,
    x: CUdev,
    y: CUdev,
    part: u64,
    cnt: u64,
    kind: WKind,
    rows: usize,
    k: usize,
}

type CUdev = u64;

fn run_call(c: &Ctx, call: Call, b: usize) -> Result<(), String> {
    match call {
        Call::Base => gemm_b_path(c.gpu, pick(c.kind, b), c.kind, c.w, c.x, c.y, c.rows, c.k, b, c.s),
        Call::Small(v, ks) => gemm_b_small_splitk(c.gpu, v, c.kind, c.w, c.x, c.y, c.part, c.cnt, c.rows, c.k, b, ks, c.s),
        Call::Mma(ks) => gemm_b_split(c.gpu, Path::Mma, c.kind, c.w, c.x, c.y, c.part, c.rows, c.k, b, ks, c.s),
    }
}

/// Calls of one (shape, B): the production path, then the split variants valid on that batch.
fn calls_for(b: usize, persist: u32) -> Vec<Call> {
    let mut v = vec![Call::Base];
    for &ks in &KS {
        if b <= 8 {
            v.push(Call::Small(SkVariant::TwoStage, ks));
            v.push(Call::Small(SkVariant::Persistent(persist), ks));
            v.push(Call::Small(SkVariant::LastBlock, ks));
        } else {
            v.push(Call::Mma(ks));
        }
    }
    v
}

#[derive(Clone)]
struct Timed {
    shape: &'static str,
    kind: &'static str,
    rows: usize,
    k: usize,
    b: usize,
    path: &'static str,
    variant: &'static str,
    ks: usize,
    ms: Option<f64>,
    gbs: Option<f64>,
    speedup: Option<f64>,
}

#[derive(Clone)]
struct Err3 {
    shape: &'static str,
    b: usize,
    path: &'static str,
    variant: &'static str,
    ks: usize,
    rel_l2_vs_ks1: f64,
    max_abs_vs_ks1: f64,
    rel_l2_vs_f64: f64,
    max_abs_vs_f64: f64,
    bitwise_vs_two_stage: Option<bool>,
}

fn main() -> Result<(), String> {
    let gpu = Gpu::open(0)?;
    let s = gpu.stream()?;
    let sm = splitk::sm_count(&gpu)?;
    let persist = sm * 4;
    println!("device: {sm} SMs; persistent grid = {persist} blocks (4 per SM)");
    let mut timed: Vec<Timed> = Vec::new();
    let mut errs: Vec<Err3> = Vec::new();
    let mut scratch_info = String::new();

    for sh in SHAPES.iter() {
        let (kind, rows, k) = (sh.kind, sh.rows, sh.k);
        let kq = matches!(kind, WKind::Q4K | WKind::Q5K | WKind::Q6K);
        let wbytes = kind.row_bytes(k) * rows;
        let wh = reference::synth_quant(kind, rows, k, 0x5157_0000 ^ rows as u32 ^ (k as u32) << 8);
        let w = upload_bytes(&gpu, &s, &wh)?;
        let xv = uniform(32 * k, 0x2468_0000 ^ k as u32);
        let x = upload_f32(&gpu, &s, &xv)?;
        let y = gpu.alloc(32 * rows * 4)?;
        let max_ks = if kq { 8 } else { 32 };
        let sc = Scratch::new(&gpu, &s, rows, 32, max_ks)?;
        let _ = write!(scratch_info, "{}: {} bytes; ", sh.name, sc.bytes());
        let ctx = Ctx { gpu: &gpu, s: &s, w: w.ptr, x: x.ptr, y: y.ptr, part: sc.part(), cnt: sc.cnt(), kind, rows, k };

        for &b in BATCHES.iter() {
            let mut base_ms = f64::NAN;
            for call in calls_for(b, persist) {
                let ms = time_or_na(&s, || run_call(&ctx, call, b))?;
                let (path, variant, ks) = call.label();
                if call == Call::Base {
                    base_ms = ms.unwrap_or(f64::NAN);
                }
                let gbs = ms.map(|t| wbytes as f64 / (t * 1e-3) / 1e9);
                let speedup = ms.map(|t| base_ms / t);
                timed.push(Timed { shape: sh.name, kind: kind_label(kind), rows, k, b, path, variant, ks, ms, gbs, speedup });
            }
            // best split per (shape, B) printed as it goes
            let best = timed.iter().rev().take_while(|t| t.b == b && t.shape == sh.name).filter(|t| t.ks > 1 && t.ms.is_some())
                .min_by(|a, b2| a.ms.partial_cmp(&b2.ms).unwrap()).cloned();
            match best {
                Some(t) => println!("{:<34} {:<6} B={:>2}  base {:8.4} ms  best ks={:>2} {:<10} {:8.4} ms  x{:5.2}  {:7.1} GB/s",
                                    sh.name, kind_label(kind), b, base_ms, t.ks, t.variant, t.ms.unwrap(),
                                    base_ms / t.ms.unwrap(), t.gbs.unwrap()),
                None => println!("{:<34} {:<6} B={:>2}  base {:8.4} ms  no valid split", sh.name, kind_label(kind), b, base_ms),
            }
        }

        // errors: ks = 1 (production) and f64 reference over the first NREF rows
        for &b in ERR_BATCHES.iter() {
            let xs = &xv[..b * k];
            let want = reference::gemm_f64(kind, &wh, rows, NREF.min(rows), k, xs, b);
            let nref = NREF.min(rows);
            let sub = |full: &[f32]| -> Vec<f32> {
                let mut out = Vec::with_capacity(b * nref);
                for t in 0..b {
                    out.extend_from_slice(&full[t * rows..t * rows + nref]);
                }
                out
            };
            run_call(&ctx, Call::Base, b)?;
            s.sync()?;
            let base_full = download_f32(&gpu, &s, &y, b * rows)?;
            let base_sub = sub(&base_full);
            let (base_rel, base_max) = reference::errors(&base_sub, &want);
            errs.push(Err3 { shape: sh.name, b, path: "production", variant: "single", ks: 1, rel_l2_vs_ks1: 0.0,
                             max_abs_vs_ks1: 0.0, rel_l2_vs_f64: base_rel, max_abs_vs_f64: base_max, bitwise_vs_two_stage: None });
            let mut two_stage: Option<Vec<f32>> = None;
            for call in calls_for(b, persist).into_iter().skip(1) {
                let (path, variant, ks) = call.label();
                // only the calls that run (valid), then download
                if run_call(&ctx, call, b).is_err() {
                    continue;
                }
                s.sync()?;
                let got_full = download_f32(&gpu, &s, &y, b * rows)?;
                let got = sub(&got_full);
                let (rel_k, max_k) = reference::errors(&got, &sub(&base_full).iter().map(|v| *v as f64).collect::<Vec<f64>>());
                let (rel_f, max_f) = reference::errors(&got, &want);
                let bitwise = if variant == "two_stage" && path == "small" {
                    two_stage = Some(got.clone());
                    None
                } else if path == "small" && variant != "two_stage" {
                    // persistent / last-block must equal two-stage bit for bit (same partials, same order)
                    let ref_ts = {
                        run_call(&ctx, Call::Small(SkVariant::TwoStage, ks), b)?;
                        s.sync()?;
                        sub(&download_f32(&gpu, &s, &y, b * rows)?)
                    };
                    run_call(&ctx, call, b)?;
                    s.sync()?;
                    let again = sub(&download_f32(&gpu, &s, &y, b * rows)?);
                    Some(again.iter().zip(&ref_ts).all(|(a, c)| a.to_bits() == c.to_bits()))
                } else {
                    None
                };
                errs.push(Err3 { shape: sh.name, b, path, variant, ks, rel_l2_vs_ks1: rel_k, max_abs_vs_ks1: max_k,
                                 rel_l2_vs_f64: rel_f, max_abs_vs_f64: max_f, bitwise_vs_two_stage: bitwise });
            }
            let _ = two_stage;
        }
        sc.free(&gpu)?;
        gpu.free(w)?;
        gpu.free(x)?;
        gpu.free(y)?;
    }

    // ---- MoE: expert-parallel (ks = 1) vs split-K on layer 0 --------------------------------------------------------
    let moe_rows = moe_section(&gpu, &s, persist)?;

    // ---- JSON --------------------------------------------------------------------------------------------------------
    let mut j = String::new();
    j.push_str("{\n  \"device\": \"RTX 3090 sm_86\",\n");
    let _ = writeln!(j, "  \"sms\": {sm},\n  \"runs_median_of\": {RUNS},\n  \"persistent_grid\": {persist},");
    let _ = writeln!(j, "  \"scratch\": \"{}\",", scratch_info.trim_end_matches([';', ' ']));
    j.push_str("  \"dense\": [\n");
    for (i, t) in timed.iter().enumerate() {
        let f = |v: Option<f64>| v.map(|x| format!("{x:.5}")).unwrap_or_else(|| "null".into());
        let _ = write!(j, "    {{\"shape\":\"{}\",\"kind\":\"{}\",\"rows\":{},\"k\":{},\"b\":{},\"path\":\"{}\",\"variant\":\"{}\",\"ks\":{},\"ms\":{},\"gbs\":{},\"speedup\":{}}}{}\n",
                       t.shape, t.kind, t.rows, t.k, t.b, t.path, t.variant, t.ks, f(t.ms), f(t.gbs), f(t.speedup),
                       if i + 1 < timed.len() { "," } else { "" });
    }
    j.push_str("  ],\n  \"errors\": [\n");
    for (i, e) in errs.iter().enumerate() {
        let bw = match e.bitwise_vs_two_stage { Some(v) => v.to_string(), None => "null".into() };
        let _ = write!(j, "    {{\"shape\":\"{}\",\"b\":{},\"path\":\"{}\",\"variant\":\"{}\",\"ks\":{},\"rel_l2_vs_ks1\":{:.3e},\"max_abs_vs_ks1\":{:.3e},\"rel_l2_vs_f64\":{:.3e},\"max_abs_vs_f64\":{:.3e},\"bitwise_equal_two_stage\":{}}}{}\n",
                       e.shape, e.b, e.path, e.variant, e.ks, e.rel_l2_vs_ks1, e.max_abs_vs_ks1, e.rel_l2_vs_f64, e.max_abs_vs_f64, bw,
                       if i + 1 < errs.len() { "," } else { "" });
    }
    j.push_str("  ],\n  \"moe\": [\n");
    for (i, m) in moe_rows.iter().enumerate() {
        let _ = write!(j, "    {}{}\n", m, if i + 1 < moe_rows.len() { "," } else { "" });
    }
    j.push_str("  ]\n}\n");
    let out = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/measurements/splitk.json");
    std::fs::write(out, j).map_err(|e| format!("write {out}: {e}"))?;
    println!("wrote {out}");
    Ok(())
}

/// Expert GEMVs of layer 0 (resident experts): expert-parallel (ks = 1) against split-K. Returns JSON objects.
fn moe_section(gpu: &Gpu, s: &Stream, _persist: u32) -> Result<Vec<String>, String> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let paths: Vec<PathBuf> = ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"]
        .iter()
        .map(|f| PathBuf::from(&dir).join(f))
        .collect();
    let mut g = GgufFile::open(&paths).map_err(|e| format!("open GGUF: {e}"))?;
    let hp = Hparams::from_gguf(&g)?;
    let l = MoeLayer::load(gpu, &mut g, 0, &hp)?;
    let (d, ff) = (l.n_embd, l.n_ff);
    let max_b = 32;
    let sc = MoeBScratch::new(gpu, &l, max_b)?;
    let x_h = uniform(max_b * d, 0x0b0b_0000);
    let x = upload_f32(gpu, s, &x_h)?;
    let out = gpu.alloc(max_b * d * 4)?;
    let gate_bytes = ff * l.gate_kind.row_bytes(d);
    let up_bytes = ff * l.up_kind.row_bytes(d);
    let down_bytes = d * l.down_kind.row_bytes(ff);
    let mut rows = Vec::new();
    for b in [8usize, 16, 32] {
        let mut base: Option<Vec<f32>> = None;
        let mut base_ms = f64::NAN;
        for (ks_gu, ks_dn) in [(1, 1), (2, 1), (4, 1), (8, 1), (2, 2), (4, 2), (8, 2)] {
            let f = || moe_b::forward_splitk(gpu, &l, &sc, x.ptr, out.ptr, b, 4, ks_gu, ks_dn, s);
            let ms = match f() {
                Err(e) => {
                    rows.push(format!("{{\"b\":{b},\"ks_gate_up\":{ks_gu},\"ks_down\":{ks_dn},\"ms\":null,\"note\":\"{}\"}}", e.replace('"', "'")));
                    continue;
                }
                Ok(()) => median_ms(s, f)?,
            };
            s.sync()?;
            // unique experts of the last call (host read, measurement only) for the expert byte model
            let nu = moe_b::unique_experts(gpu, &sc, s)? as usize;
            let touched = nu as f64 * (gate_bytes + up_bytes + down_bytes) as f64;
            let gbs = touched / (ms * 1e-3) / 1e9;
            let got = download_f32(gpu, s, &out, b * d)?;
            let (rel, mx) = match &base {
                None => {
                    base = Some(got.clone());
                    base_ms = ms;
                    (0.0, 0.0)
                }
                Some(bv) => {
                    let want: Vec<f64> = bv.iter().map(|v| *v as f64).collect();
                    reference::errors(&got, &want)
                }
            };
            let variant = if ks_gu == 1 && ks_dn == 1 { "expert_parallel" } else { "split_k" };
            rows.push(format!(
                "{{\"b\":{b},\"variant\":\"{variant}\",\"ks_gate_up\":{ks_gu},\"ks_down\":{ks_dn},\"ms\":{ms:.5},\"speedup_vs_expert_parallel\":{:.3},\"unique_experts\":{nu},\"expert_gbs\":{gbs:.1},\"rel_l2_vs_ks1\":{rel:.3e},\"max_abs_vs_ks1\":{mx:.3e}}}",
                base_ms / ms
            ));
            println!("MoE layer0 B={b:>2} ks_gu={ks_gu} ks_dn={ks_dn}: {ms:8.4} ms  x{:5.2}  unique {nu:>3}  {gbs:7.1} GB/s  rel-L2 {rel:.2e}",
                     base_ms / ms);
        }
    }
    sc.free(gpu)?;
    gpu.free(x)?;
    gpu.free(out)?;
    Ok(rows)
}
