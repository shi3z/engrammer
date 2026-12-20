//! Benchmark of the batched decode GEMM (gemm_b) against B calls of the existing per-row GEMV.
//! Run through the GPU lock: flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example gemm_b_bench
//! Timing: CUDA events around each call, median of 20 (after 3 warm-up calls). Weight bytes are random with f16 headers
//! set to 1.0; the timings are representative, the values are not meaningful.
//! Prints per shape and B: ms per call for the baseline (B gemv launches), the small path, the tile path, and the
//! path chosen by `pick`; effective GB/s on the weight bytes (read once per call); GFLOP/s; speed-up over the baseline.
use std::collections::BTreeMap;

use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gpu::gemm_b::{argmax_scratch_bytes, gemm_b_split, lm_head_argmax, pick, split_scratch_bytes, Path, SMALL_MAX_B};
use engrammer_gpu::gemv::{gemv, WKind};

const F16_ONE: [u8; 2] = [0x00, 0x3C];
const BATCHES: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
const RUNS: usize = 20;

fn header(kind: WKind) -> (usize, &'static [usize]) {
    match kind {
        WKind::Q8_0 => (34, &[0]),
        WKind::Q4K => (144, &[0, 2]),
        WKind::Q5K => (176, &[0, 2]),
        WKind::Q6K => (210, &[208]),
        _ => (0, &[]),
    }
}

/// Random weight bytes with the f16 scale fields set to 1.0.
fn weights(kind: WKind, rows: usize, k: usize, seed: u32) -> Vec<u8> {
    let n = kind.row_bytes(k) * rows;
    let (blk, hdr) = header(kind);
    let mut s = seed | 1;
    let mut v: Vec<u8> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 3) as u8
        })
        .collect();
    for b in (0..n).step_by(blk) {
        for &o in hdr {
            if b + o + 2 <= n {
                v[b + o..b + o + 2].copy_from_slice(&F16_ONE);
            }
        }
    }
    v
}

fn upload(gpu: &Gpu, s: &Stream, bytes: &[u8]) -> Result<DeviceBuf, String> {
    let d = gpu.alloc(bytes.len())?;
    let mut h = gpu.pinned(bytes.len())?;
    h.as_mut_slice().copy_from_slice(bytes);
    gpu.h2d_async(d.ptr, h.as_slice().as_ptr(), bytes.len(), s)?;
    s.sync()?;
    Ok(d)
}

/// Median over `RUNS` timed calls. Each call is enqueued with its own event pair; the stream is synchronised once.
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

fn main() -> Result<(), String> {
    let gpu = Gpu::open(0)?;
    let s = gpu.stream()?;
    // (name, kind, rows, K)
    let shapes: [(&str, WKind, usize, usize); 7] = [
        ("linattn qkvz [2048 -> 12288]", WKind::Q8_0, 12288, 2048),
        ("attn/ssm out [4096 -> 2048]", WKind::Q8_0, 2048, 4096),
        ("expert gate dense [2048 -> 512]", WKind::Q4K, 512, 2048),
        ("expert gate dense [2048 -> 512]", WKind::Q5K, 512, 2048),
        ("expert down dense [512 -> 2048]", WKind::Q5K, 2048, 512),
        ("expert down dense [512 -> 2048]", WKind::Q6K, 2048, 512),
        ("LM head [2048 -> 248320]", WKind::Q6K, 248320, 2048),
    ];
    // Sums over the dense shapes (LM head excluded) per (kind, B, path): path = base / small / tile / mma (best split).
    let mut totals: BTreeMap<(&str, usize, &str), f64> = BTreeMap::new();
    let mut add = |key: (&'static str, usize, &'static str), v: f64| {
        *totals.entry(key).or_insert(0.0) += v;
    };
    let ks_valid = |kind: WKind, k: usize, ks: usize| -> bool {
        let gran = if matches!(kind, WKind::Q4K | WKind::Q5K | WKind::Q6K) { 256 } else { 64 };
        k % (gran * ks) == 0
    };

    println!("median of {RUNS} CUDA-event timings per call; GB/s on the weight bytes read once per call");
    println!("columns: base = B gemv launches; small = Path::Small; tile = f32 Tile; mma = split-f16 mma (ks=1);");
    println!("mma* = best split-K among ks in {{1,2,4,8}} (chosen ks shown); mmaf = single-f16 mma (ks=1, measurement only);");
    println!("best = fastest of small / tile / mma* (the path pick() should choose); GFLOP/s of best.");
    for (name, kind, rows, k) in shapes {
        let lm = rows == 248320;
        let wbytes = kind.row_bytes(k) * rows;
        let w = upload(&gpu, &s, &weights(kind, rows, k, 0x1234_5678 ^ rows as u32))?;
        let xv: Vec<u8> = (0..64 * k).flat_map(|i| (((i * 7919) % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect();
        let x = upload(&gpu, &s, &xv)?;
        let y = gpu.alloc(64 * rows * 4)?;
        let ids = gpu.alloc(64 * 4)?;
        let ks_max = 8usize;
        let scratch = gpu.alloc(argmax_scratch_bytes(rows, 64).max(split_scratch_bytes(rows, 64, ks_max)).max(4))?;
        println!("\n{name}  {}  rows={rows} K={k}  weight bytes {:.2} MB", kind_label(kind), wbytes as f64 / 1e6);
        println!("{:>3} | {:>8} {:>8} {:>8} {:>8} {:>6} {:>8} | {:>8} {:>6} {:>8} {:>8} {:>8}",
                 "B", "base", "small", "tile", "mma", "mma*ks", "mmaf", "best", "path", "GB/s", "GFLOP/s", "speedup");
        for &b in &BATCHES {
            if lm { break; }
            let base = median_ms(&s, || {
                for i in 0..b {
                    gemv(&gpu, kind, w.ptr, x.ptr + (i * k * 4) as CUdeviceptr, y.ptr + (i * rows * 4) as CUdeviceptr, rows, k, &s)?;
                }
                Ok(())
            })?;
            let small = if b <= SMALL_MAX_B {
                Some(median_ms(&s, || gemm_b_split(&gpu, Path::Small, kind, w.ptr, x.ptr, y.ptr, scratch.ptr, rows, k, b, 1, &s))?)
            } else { None };
            let tile = median_ms(&s, || gemm_b_split(&gpu, Path::Tile, kind, w.ptr, x.ptr, y.ptr, scratch.ptr, rows, k, b, 1, &s))?;
            let mma1 = median_ms(&s, || gemm_b_split(&gpu, Path::Mma, kind, w.ptr, x.ptr, y.ptr, scratch.ptr, rows, k, b, 1, &s))?;
            let mut mma_best = (mma1, 1usize);
            for ks in [2usize, 4, 8] {
                if !ks_valid(kind, k, ks) { continue; }
                let t = median_ms(&s, || gemm_b_split(&gpu, Path::Mma, kind, w.ptr, x.ptr, y.ptr, scratch.ptr, rows, k, b, ks, &s))?;
                if t < mma_best.0 { mma_best = (t, ks); }
            }
            let mmaf = median_ms(&s, || gemm_b_split(&gpu, Path::MmaF16, kind, w.ptr, x.ptr, y.ptr, scratch.ptr, rows, k, b, 1, &s))?;
            // fastest of the three (split-K mma only counts as mma*)
            let mut best = (tile, "Tile");
            if mma_best.0 < best.0 { best = (mma_best.0, "Mma"); }
            if let Some(v) = small { if v < best.0 { best = (v, "Small"); } }
            let ms = best.0;
            let gbs = wbytes as f64 / (ms * 1e-3) / 1e9;
            let gflops = 2.0 * b as f64 * rows as f64 * k as f64 / (ms * 1e-3) / 1e9;
            let fo = |v: Option<f64>| v.map(|t| format!("{t:8.4}")).unwrap_or_else(|| format!("{:>8}", "-"));
            println!("{b:>3} | {base:8.4} {} {tile:8.4} {mma1:8.4} {:>6} {mmaf:8.4} | {ms:8.4} {:>6} {gbs:8.1} {gflops:8.0} {:8.2}",
                     fo(small), format!("{:.4}/{}", mma_best.0, mma_best.1), best.1, base / ms);
            add((kind_label(kind), b, "base"), base);
            if let Some(v) = small { add((kind_label(kind), b, "small"), v); }
            add((kind_label(kind), b, "tile"), tile);
            add((kind_label(kind), b, "mma"), mma_best.0);
        }
        if lm {
            println!("LM head with argmax (ids only, no logits written); base = B gemv + nothing:");
            println!("{:>3} | {:>9} {:>9} {:>9} | {:>8} {:>8}", "B", "base", "argmax", "GB/s", "speedup", "path");
            for &b in &BATCHES {
                let base = median_ms(&s, || {
                    for i in 0..b {
                        gemv(&gpu, kind, w.ptr, x.ptr + (i * k * 4) as CUdeviceptr, y.ptr + (i * rows * 4) as CUdeviceptr, rows, k, &s)?;
                    }
                    Ok(())
                })?;
                let am = median_ms(&s, || lm_head_argmax(&gpu, kind, w.ptr, x.ptr, ids.ptr, scratch.ptr, rows, k, b, &s))?;
                let path = if b <= SMALL_MAX_B { "small+rowargmax" } else { "mma argmax" };
                println!("{b:>3} | {base:9.4} {am:9.4} {:9.1} {:8.2} {path:>8}", wbytes as f64 / (am * 1e-3) / 1e9, base / am);
            }
        }
        for d in [w, x, y, ids, scratch] {
            gpu.free(d)?;
        }
    }

    println!("\nsum over the dense shapes of each kind (ms per call, summed over shapes):");
    for ((kind, b, path), t) in &totals {
        println!("{kind:<6} B={b:<3} {path:<6} {t:9.4}");
    }
    Ok(())
}
