//! Layout experiment (docs/LAYOUT.md): bandwidth of the five arrangements of the same quantised values, VRAM per layout,
//! split-K / expert-grid scheduling, conversion and on-disk cache timings on real tensors. Writes docs/measurements/layout.json.
//! Run through the GPU lock (one lock hold for the whole measurement):
//!   flock $CLAUDE_JOB_DIR/tmp/gpu.lock ./target/release/examples/layout_bench
//! Build first (outside the lock): cargo build --release -p engrammer-gpu --example layout_bench
//! Timing: CUDA events around each call, median of 20 after 3 warm-up calls. GB/s = GGUF weight bytes / time (the same
//! numerator for every layout). Weight values are random with valid f16 headers (timings are representative, values not).
use std::collections::BTreeMap;
use std::process::Command;
use std::time::Instant;

use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::{GgmlType, GgufFile};
use engrammer_gpu::gemm_b::gemm_b;
use engrammer_gpu::gemv::{gemv as prod_gemv, WKind};
use engrammer_gpu::layout::{self, CacheKey, Layout, LayoutTensor, Sched};
use engrammer_gpu::mem::{upload_tensor, DeviceTensor};

const RUNS: usize = 20;
const WARM: usize = 3;
const SMS: f64 = 82.0; // RTX 3090 SM count
const F16_PATTERNS: [[u8; 2]; 6] = [[0x00, 0x34], [0x00, 0x38], [0x00, 0x3C], [0x00, 0x30], [0x00, 0xB4], [0x00, 0x3A]];

#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    kind: WKind,
    rows: usize,
    k: usize,
}

const SHAPES: [Shape; 6] = [
    Shape { name: "qkvz_q8_2048x12288", kind: WKind::Q8_0, rows: 12288, k: 2048 },
    Shape { name: "out_q8_4096x2048", kind: WKind::Q8_0, rows: 2048, k: 4096 },
    Shape { name: "gate_q4k_expert_1", kind: WKind::Q4K, rows: 512, k: 2048 },
    Shape { name: "gate_q4k_expert_8", kind: WKind::Q4K, rows: 8 * 512, k: 2048 },
    Shape { name: "down_q6k_512x2048", kind: WKind::Q6K, rows: 2048, k: 512 },
    Shape { name: "lm_head_q6k_2048x248320", kind: WKind::Q6K, rows: 248320, k: 2048 },
];

fn stem(kind: WKind) -> &'static str {
    match kind {
        WKind::Q8_0 => "q8",
        WKind::Q4K => "q4k",
        WKind::Q5K => "q5k",
        _ => "q6k",
    }
}

fn ggml_type(kind: WKind) -> GgmlType {
    match kind {
        WKind::Q8_0 => GgmlType::Q8_0,
        WKind::Q4K => GgmlType::Q4K,
        WKind::Q5K => GgmlType::Q5K,
        _ => GgmlType::Q6K,
    }
}

/// Register count per kernel from the cubin's resource usage (cuobjdump).
fn regs_table() -> BTreeMap<String, u32> {
    let cubin = concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/cuda/layout_test.cubin");
    let out = Command::new("/usr/local/cuda-12.8/bin/cuobjdump").args(["--dump-resource-usage", cubin]).output()
        .expect("cuobjdump");
    let mut m = BTreeMap::new();
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        if let Some(rest) = line.trim().strip_prefix("Function ") {
            let name = rest.split(':').next().unwrap_or("").to_string();
            if let Some(p) = rest.find("REG:") {
                let n: String = rest[p + 4..].chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(r) = n.parse() {
                    m.insert(name, r);
                }
            }
        }
    }
    m
}

/// Resident blocks per SM on sm_86 from the register count (no shared memory in these kernels): 65536 registers,
/// registers allocated per warp in units of 256, at most 1536 threads and 16 blocks per SM.
fn occupancy(regs: u32, threads: usize) -> usize {
    let warps = threads / 32;
    let per_warp = (regs as usize * 32).div_ceil(256) * 256;
    let by_regs = 65536 / (warps * per_warp).max(1);
    by_regs.min(1536 / threads).min(16)
}

fn gguf_weights(kind: WKind, rows: usize, k: usize, seed: u32) -> Vec<u8> {
    let vps = if kind == WKind::Q8_0 { 32 } else { 256 };
    let blk = kind.row_bytes(vps);
    let n = rows * (k / vps) * blk;
    let mut s = seed | 1;
    let mut w = vec![0u8; n];
    for b in w.iter_mut() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        *b = (s >> 11) as u8;
    }
    let hdr: &[usize] = match kind {
        WKind::Q8_0 => &[0],
        WKind::Q4K | WKind::Q5K => &[0, 2],
        _ => &[208],
    };
    for b in (0..n).step_by(blk) {
        for &o in hdr {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let p = F16_PATTERNS[(s % 6) as usize];
            w[b + o..b + o + 2].copy_from_slice(&p);
        }
    }
    w
}

fn rand_f32(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed | 1;
    (0..n).flat_map(|_| {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5).to_le_bytes()
    }).collect()
}

fn upload(gpu: &Gpu, s: &Stream, bytes: &[u8]) -> Result<DeviceBuf, String> {
    let d = gpu.alloc(bytes.len())?;
    let mut h = gpu.pinned(bytes.len())?;
    h.as_mut_slice().copy_from_slice(bytes);
    gpu.h2d_async(d.ptr, h.as_slice().as_ptr(), bytes.len(), s)?;
    s.sync()?;
    Ok(d)
}

fn download(gpu: &Gpu, s: &Stream, p: CUdeviceptr, n: usize) -> Result<Vec<f32>, String> {
    let mut h = gpu.pinned(n * 4)?;
    gpu.d2h_async(h.as_mut_slice().as_mut_ptr(), p, n * 4, s)?;
    s.sync()?;
    Ok(h.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// Median of RUNS timed calls (CUDA events around each call, after WARM untimed calls).
fn median_ms(gpu: &Gpu, s: &Stream, runs: usize, f: &mut dyn FnMut() -> Result<(), String>) -> Result<f64, String> {
    for _ in 0..WARM {
        f()?;
    }
    s.sync()?;
    let (e0, e1) = (Event::new()?, Event::new()?);
    let mut t = Vec::with_capacity(runs);
    for _ in 0..runs {
        e0.record(s)?;
        f()?;
        e1.record(s)?;
        e1.synchronize()?;
        t.push(e1.elapsed_ms(&e0)? as f64);
    }
    let _ = gpu;
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(t[t.len() / 2])
}

fn gbps(bytes: f64, ms: f64) -> f64 {
    bytes / (ms * 1e-3) / 1e9
}

/// Bytes read from the field arrays per launch (the model): GGUF blocks for Gguf, used field bytes otherwise (padding
/// of SoaAligned is never read).
fn model_dram_bytes(lay: Layout, kind: WKind, rows: usize, k: usize) -> usize {
    let vps = if kind == WKind::Q8_0 { 32 } else { 256 };
    let nsb = k / vps;
    match lay {
        Layout::Gguf => rows * nsb * kind.row_bytes(vps),
        _ => rows * nsb * layout::field_sizes(kind).iter().sum::<usize>(),
    }
}

fn js(v: &str) -> String {
    format!("\"{v}\"")
}

fn jn(v: f64) -> String {
    if v.is_finite() { format!("{v:.6}") } else { "null".into() }
}

fn bitwise_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn max_rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30) as f64;
    a.iter().zip(b).fold(0f64, |m, (x, y)| m.max(((x - y).abs()) as f64)) / scale
}

/// Converts each layout, timing the conversion (5 runs, buffers freed), and returns the kept tensors in Layout::ALL order.
fn convert_all(gpu: &Gpu, s: &Stream, src: &DeviceTensor, kind: WKind, rows: usize, k: usize)
    -> Result<(Vec<LayoutTensor>, Vec<f64>), String> {
    let mut lts = Vec::new();
    let mut times = Vec::new();
    for lay in Layout::ALL {
        let mut ts = Vec::new();
        for _ in 0..5 {
            let (e0, e1) = (Event::new()?, Event::new()?);
            e0.record(s)?;
            let lt = layout::convert(gpu, src, kind, rows, k, lay, s)?;
            e1.record(s)?;
            e1.synchronize()?;
            ts.push(e1.elapsed_ms(&e0)? as f64);
            gpu.free(lt.buf)?;
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        times.push(ts[2]);
        lts.push(layout::convert(gpu, src, kind, rows, k, lay, s)?);
    }
    Ok((lts, times))
}

fn main() -> Result<(), String> {
    let gpu = Gpu::open(0)?;
    let s = gpu.stream()?;
    let regs = regs_table();
    let reg = |name: String| regs.get(&name).copied();
    let mut vram = Vec::new();
    let mut bw = Vec::new();
    let mut exps = Vec::new();
    let mut real = Vec::new();

    // ---- 1. VRAM per tensor class (exact field geometry)
    let classes: [(&str, Shape); 7] = [
        ("qkvz", SHAPES[0]),
        ("attn_out", SHAPES[1]),
        ("expert_gate_1", SHAPES[2]),
        ("expert_gate_256", Shape { name: "expert_gate_256", kind: WKind::Q4K, rows: 256 * 512, k: 2048 }),
        ("expert_down_q5k_256", Shape { name: "expert_down_q5k_256", kind: WKind::Q5K, rows: 256 * 2048, k: 512 }),
        ("expert_down_q6k_1", SHAPES[4]),
        ("lm_head", SHAPES[5]),
    ];
    for (cls, sh) in classes.iter() {
        let g0 = layout::geometry(Layout::Gguf, sh.kind, sh.rows, sh.k)?.total;
        let mut cols = Vec::new();
        for lay in Layout::ALL {
            let b = layout::stored_bytes(lay, sh.kind, sh.rows, sh.k)?;
            cols.push(format!("{{\"layout\":{},\"bytes\":{b},\"delta_vs_gguf_pct\":{}}}", js(lay.name()),
                              jn((b as f64 - g0 as f64) / g0 as f64 * 100.0)));
        }
        vram.push(format!("{{\"class\":{},\"kind\":{},\"rows\":{},\"k\":{},\"gguf_bytes\":{g0},\"layouts\":[{}]}}",
                          js(cls), js(&format!("{:?}", sh.kind)), sh.rows, sh.k, cols.join(",")));
        println!("vram {cls}: gguf {g0}");
    }

    // ---- 2. GEMV / GEMM bandwidth on the real shapes (plain schedule, 256 threads per block)
    for sh in SHAPES.iter() {
        let t0 = Instant::now();
        let gbytes = gguf_weights(sh.kind, sh.rows, sh.k, 1000 + sh.rows as u32);
        let gbuf = upload(&gpu, &s, &gbytes)?;
        let gbytes_n = gbytes.len();
        drop(gbytes);
        let src = DeviceTensor { buf: DeviceBuf { ptr: gbuf.ptr, bytes: gbuf.bytes }, ty: ggml_type(sh.kind), dims: vec![sh.k as u64, sh.rows as u64] };
        let (lts, conv_ms) = convert_all(&gpu, &s, &src, sh.kind, sh.rows, sh.k)?;
        println!("{}: gguf upload + {} conversions in {:.1}s", sh.name, lts.len(), t0.elapsed().as_secs_f64());
        let kind_name = format!("{:?}", sh.kind);
        for &b in &[1usize, 8, 64] {
            let xbytes = rand_f32(b * sh.k, 7 + b as u32);
            let xp = upload(&gpu, &s, &xbytes)?;
            let mut outs: Vec<Vec<f32>> = Vec::new();
            let mut vars = Vec::new();
            let mut ref_out: Vec<f32> = Vec::new();
            for (i, lt) in lts.iter().enumerate() {
                let yb = gpu.alloc(b * sh.rows * 4)?;
                let ms = median_ms(&gpu, &s, RUNS, &mut || layout::gemv(&gpu, lt, xp.ptr, yb.ptr, 0, b, Sched::Plain, 256, &s))?;
                let y = download(&gpu, &s, yb.ptr, b * sh.rows)?;
                if i == 0 {
                    ref_out = y.clone();
                }
                let eq = bitwise_eq(&y, &ref_out);
                let kname = format!("lt_gemv_{}_{}_b{}", stem(sh.kind), lt.layout.tag(), b);
                let r = reg(kname.clone());
                let occ = r.map(|r| occupancy(r, 256));
                let blocks = sh.rows.div_ceil(256);
                let model = model_dram_bytes(lt.layout, sh.kind, sh.rows, sh.k);
                vars.push(format!(
                    "{{\"layout\":{},\"kernel\":{},\"ms\":{},\"gbps\":{},\"stored_bytes\":{},\"model_dram_bytes\":{model},\"regs\":{},\"shared_bytes\":0,\"blocks_per_sm\":{},\"grid_blocks\":{blocks},\"sm_util\":{},\"bitwise_eq_gguf\":{eq}}}",
                    js(lt.layout.name()), js(&kname), jn(ms), jn(gbps(gbytes_n as f64, ms)), lt.bytes(),
                    r.map(|v| v.to_string()).unwrap_or("null".into()), occ.map(|v| v.to_string()).unwrap_or("null".into()),
                    jn(blocks as f64 / SMS)));
                println!("{} B={b} {}: {ms:.4} ms, {:.1} GB/s, eq_gguf={eq}", sh.name, lt.layout.name(), gbps(gbytes_n as f64, ms));
                outs.push(y);
                gpu.free(yb)?;
            }
            // Current production kernels on the GGUF layout (K1 gemv for B=1, K2 gemm_b for B>1).
            let yb = gpu.alloc(b * sh.rows * 4)?;
            let cur_ms = median_ms(&gpu, &s, RUNS, &mut || {
                if b == 1 {
                    prod_gemv(&gpu, sh.kind, gbuf.ptr, xp.ptr, yb.ptr, sh.rows, sh.k, &s)
                } else {
                    gemm_b(&gpu, sh.kind, gbuf.ptr, xp.ptr, yb.ptr, sh.rows, sh.k, b, &s)
                }
            })?;
            let cur = download(&gpu, &s, yb.ptr, b * sh.rows)?;
            let cur_err = max_rel(&cur, &ref_out);
            println!("{} B={b} current production kernel: {cur_ms:.4} ms, {:.1} GB/s, max rel vs GGUF variant {cur_err:.2e}",
                     sh.name, gbps(gbytes_n as f64, cur_ms));
            gpu.free(yb)?;
            bw.push(format!(
                "{{\"shape\":{},\"kind\":{},\"rows\":{},\"k\":{},\"batch\":{b},\"gguf_bytes\":{gbytes_n},\"variants\":[{}],\"current_production\":{{\"kernel\":{},\"ms\":{},\"gbps\":{},\"max_rel_vs_gguf_variant\":{}}}}}",
                js(sh.name), js(&kind_name), sh.rows, sh.k, vars.join(","),
                js(if b == 1 { "gemv_quant (K1)" } else { "gemm_b (K2)" }), jn(cur_ms), jn(gbps(gbytes_n as f64, cur_ms)), jn(cur_err)));
            drop(outs);
            gpu.free(xp)?;
        }
        let conv_json: Vec<String> = Layout::ALL.iter().zip(&conv_ms).map(|(l, t)| format!("{{\"layout\":{},\"convert_ms_gpu\":{}}}", js(l.name()), jn(*t))).collect();
        real.push(format!("{{\"shape_conversion\":{},\"items\":[{}]}}", js(sh.name), conv_json.join(",")));
        for lt in lts {
            gpu.free(lt.buf)?;
        }
        gpu.free(gbuf)?;
    }

    // ---- 3. Scheduling experiments: plain, split-K (2, 4, 8), expert grid, for the 512-row and 2048-row shapes.
    //         E = 8 stacks 8 experts along the row axis (weights of expert e are rows e*R..(e+1)*R).
    let exp_shapes = [("rows512_q4k_k2048", WKind::Q4K, 512usize, 2048usize), ("rows2048_q8_k4096", WKind::Q8_0, 2048, 4096)];
    let threads = 64usize;
    for (name, kind, rpe, k) in exp_shapes {
        let stacked = gguf_weights(kind, 8 * rpe, k, 4242);
        let e1_bytes = &stacked[..stacked.len() / 8];
        let g1 = upload(&gpu, &s, e1_bytes)?;
        let g8 = upload(&gpu, &s, &stacked)?;
        let src1 = DeviceTensor { buf: DeviceBuf { ptr: g1.ptr, bytes: g1.bytes }, ty: ggml_type(kind), dims: vec![k as u64, rpe as u64] };
        let src8 = DeviceTensor { buf: DeviceBuf { ptr: g8.ptr, bytes: g8.bytes }, ty: ggml_type(kind), dims: vec![k as u64, (8 * rpe) as u64] };
        for lay in Layout::ALL {
            let l1 = layout::convert(&gpu, &src1, kind, rpe, k, lay, &s)?;
            let l8 = layout::convert(&gpu, &src8, kind, 8 * rpe, k, lay, &s)?;
            for &b in &[1usize, 8] {
                let xp = upload(&gpu, &s, &rand_f32(b * k, 55 + b as u32))?;
                let yb1 = gpu.alloc(b * rpe * 4)?;
                let yb8 = gpu.alloc(8 * b * rpe * 4)?;
                let scratch = gpu.alloc(8 * b * 8 * rpe * 4)?;
                let cfgs: Vec<(String, &LayoutTensor, Sched, usize)> = vec![
                    ("plain_1expert".into(), &l1, Sched::Plain, 1),
                    ("splitk2_1expert".into(), &l1, Sched::SplitK { ks: 2 }, 2),
                    ("splitk4_1expert".into(), &l1, Sched::SplitK { ks: 4 }, 4),
                    ("splitk8_1expert".into(), &l1, Sched::SplitK { ks: 8 }, 8),
                    ("plain_8expert_stacked".into(), &l8, Sched::Plain, 1),
                    ("expert_grid_8".into(), &l8, Sched::ExpertGrid { experts: 8 }, 8),
                ];
                let mut base_plain: Vec<f32> = Vec::new();
                let mut base8: Vec<f32> = Vec::new();
                for (cname, lt, sched, _) in cfgs.iter() {
                    let yb = if lt.rows == rpe { yb1.ptr } else { yb8.ptr };
                    let slices = match sched { Sched::ExpertGrid { experts } => *experts, _ => 1 };
                    let per = lt.rows / slices;
                    let grid_y = match sched { Sched::SplitK { ks } => *ks, Sched::ExpertGrid { experts } => *experts, _ => 1 };
                    let ms = median_ms(&gpu, &s, RUNS, &mut || layout::gemv(&gpu, lt, xp.ptr, yb, scratch.ptr, b, *sched, threads as u32, &s))?;
                    let out = download(&gpu, &s, yb, slices * b * per)?;
                    let blocks = per.div_ceil(threads) * grid_y;
                    let kname = format!("lt_gemv_{}_{}_b{}", stem(kind), lt.layout.tag(), b);
                    let occ = reg(kname.clone()).map(|r| occupancy(r, threads));
                    let (eq_note, rel) = match sched {
                        Sched::Plain if lt.rows == rpe => { base_plain = out.clone(); ("ref".to_string(), 0.0) }
                        Sched::Plain => { base8 = out.clone(); ("ref8".to_string(), 0.0) }
                        Sched::SplitK { .. } => ("order_changed".to_string(), max_rel(&out, &base_plain)),
                        Sched::ExpertGrid { .. } => {
                            // expert output [e][b][local] vs plain stacked [b][r]
                            let mut eq = true;
                            if !base8.is_empty() {
                                for e in 0..8 { for bb in 0..b { for l in 0..rpe {
                                    if out[(e * b + bb) * rpe + l].to_bits() != base8[bb * 8 * rpe + e * rpe + l].to_bits() { eq = false; }
                                } } }
                            }
                            (format!("bitwise_eq_plain_stacked={eq}"), 0.0)
                        }
                    };
                    println!("exp {name} {} B={b} {cname}: {ms:.4} ms, {:.1} GB/s, blocks {blocks} util {:.2}, {eq_note} rel {rel:.2e}",
                             lt.layout.name(), gbps(model_gguf(kind, lt.rows, k) as f64, ms), blocks as f64 / SMS);
                    exps.push(format!(
                        "{{\"shape\":{},\"layout\":{},\"batch\":{b},\"config\":{},\"rows\":{},\"rows_per_slice\":{per},\"slices\":{slices},\"grid_y\":{grid_y},\"threads\":{threads},\"ms\":{},\"gguf_bytes\":{},\"gbps\":{},\"grid_blocks\":{blocks},\"sm_util\":{},\"blocks_per_sm\":{},\"regs\":{},\"check\":{},\"max_rel_vs_plain\":{}}}",
                        js(name), js(lt.layout.name()), js(cname), lt.rows, jn(ms), model_gguf(kind, lt.rows, k),
                        jn(gbps(model_gguf(kind, lt.rows, k) as f64, ms)), jn(blocks as f64 / SMS),
                        occ.map(|v| v.to_string()).unwrap_or("null".into()),
                        reg(kname).map(|v| v.to_string()).unwrap_or("null".into()), js(&eq_note), jn(rel)));
                }
                gpu.free(yb1)?;
                gpu.free(yb8)?;
                gpu.free(scratch)?;
                gpu.free(xp)?;
            }
            gpu.free(l1.buf)?;
            gpu.free(l8.buf)?;
        }
        gpu.free(g1)?;
        gpu.free(g8)?;
    }

    // ---- 4. Real tensors: conversion (device), disk cache write and load, bytes on disk.
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = [format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")];
    let mut g = GgufFile::open(&shards).map_err(|e| e.to_string())?;
    let cache_dir = std::path::PathBuf::from(std::env::var("CLAUDE_JOB_DIR").unwrap_or_default()).join("tmp/layout_cache");
    let mut cache_rows = Vec::new();
    for name in ["blk.0.attn_qkv_gate.weight", "blk.0.ffn_gate_exps.weight", "output.weight"] {
        let info = g.tensors.get(name).ok_or("missing tensor")?.clone();
        let kind = match info.ty {
            GgmlType::Q8_0 => WKind::Q8_0,
            GgmlType::Q4K => WKind::Q4K,
            GgmlType::Q5K => WKind::Q5K,
            GgmlType::Q6K => WKind::Q6K,
            _ => return Err(format!("{name}: unsupported type")),
        };
        let k = info.dims[0] as usize;
        let rows: usize = info.dims[1..].iter().map(|v| *v as usize).product();
        let t0 = Instant::now();
        let t = upload_tensor(&gpu, &mut g, name)?;
        let gguf_load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (lts, conv_ms) = convert_all(&gpu, &s, &t, kind, rows, k)?;
        let key = CacheKey::new(std::path::Path::new(&shards[info.file]), name, info.n_bytes)?;
        let mut items = Vec::new();
        for (lt, cms) in lts.into_iter().zip(conv_ms) {
            let lay = lt.layout;
            let w0 = Instant::now();
            let bytes_disk = layout::cache_save(&gpu, &cache_dir, &key, &lt, &s)?;
            let write_ms = w0.elapsed().as_secs_f64() * 1e3;
            let payload = lt.bytes();
            gpu.free(lt.buf)?;
            let l0 = Instant::now();
            let back = layout::cache_load(&gpu, &cache_dir, &key, lay, kind, rows, k, &s)?.ok_or("cache miss after save")?;
            let load_ms = l0.elapsed().as_secs_f64() * 1e3;
            let hit = back.bytes() == payload;
            gpu.free(back.buf)?;
            items.push(format!("{{\"layout\":{},\"convert_ms_gpu\":{},\"cache_write_ms\":{},\"cache_load_ms\":{},\"payload_bytes\":{payload},\"file_bytes\":{bytes_disk},\"load_hit\":{hit}}}",
                               js(lay.name()), jn(cms), jn(write_ms), jn(load_ms)));
            println!("cache {name} {}: convert {cms:.2} ms, write {write_ms:.1} ms, load {load_ms:.1} ms, file {bytes_disk} B",
                     lay.name());
        }
        cache_rows.push(format!("{{\"tensor\":{},\"kind\":{},\"rows\":{rows},\"k\":{k},\"gguf_load_ms_wall\":{},\"gguf_bytes\":{},\"items\":[{}]}}",
                                js(name), js(&format!("{kind:?}")), jn(gguf_load_ms), t.bytes(), items.join(",")));
        gpu.free(t.buf)?;
    }

    let json = format!(
        "{{\n\"device\":\"RTX 3090 (sm_86)\",\"runs\":{RUNS},\"warmup\":{WARM},\"timing\":\"CUDA events, median\",\n\"gbps_definition\":\"GGUF weight bytes / median time (same numerator for all layouts)\",\n\"occupancy_model\":\"65536 regs/SM, 256-reg allocation granularity per warp, 1536 threads, 16 blocks; no shared memory\",\n\"warp_stalls\":\"not measured (Nsight Compute counters not available)\",\n\"dram_bytes\":\"model: field bytes read per launch (GGUF blocks for gguf; used field bytes otherwise, SoaAligned padding excluded); not a counter\",\n\"vram\":[{}],\n\"bandwidth\":[{}],\n\"scheduling\":[{}],\n\"conversion_summary\":[{}],\n\"real_tensors\":[{}]\n}}\n",
        vram.join(","), bw.join(",\n"), exps.join(",\n"), real.join(","), cache_rows.join(",\n"));
    let out = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/measurements/layout.json");
    std::fs::write(out, json).map_err(|e| e.to_string())?;
    println!("wrote {out}");
    Ok(())
}

fn model_gguf(kind: WKind, rows: usize, k: usize) -> usize {
    let vps = if kind == WKind::Q8_0 { 32 } else { 256 };
    rows * (k / vps) * kind.row_bytes(vps)
}
