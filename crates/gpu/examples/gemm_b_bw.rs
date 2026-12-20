//! Bandwidth table of gemm_b: GB/s on the weight bytes (read once per call) per shape, kind and batch B, for each path
//! and for the path `pick` chooses. Run through the GPU lock:
//!   flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example gemm_b_bw
//! Timing: CUDA events around each call, median of 20 (after 3 warm-up calls), stream synchronised once per series.
//! Columns (ms per call; GB/s in the second table):
//!   small  = Path::Small (B <= 8 only)      tile = Path::Tile (f32 FMA)
//!   mma    = Path::Mma, ks = 1             mmaK = Path::Mma, best split-K among ks in {2, 4, 8} (ks shown; 1 if none helps)
//!   pick   = gemm_b (pick(kind, B), ks = 1)
//! Weight values are random with f16 scale fields set to 1.0: the timings are representative, the values are not.
use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gpu::gemm_b::{argmax_scratch_bytes, gemm_b, gemm_b_split, lm_head_argmax, pick, split_scratch_bytes, Path, SMALL_MAX_B};
use engrammer_gpu::gemv::WKind;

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

/// Median over `RUNS` timed calls (ms). Each call has its own event pair; the stream is synchronised once.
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

fn path_label(p: Path) -> &'static str {
    match p {
        Path::Small => "Small",
        Path::Tile => "Tile",
        Path::Mma => "Mma",
        Path::MmaF16 => "MmaF16",
    }
}

fn main() -> Result<(), String> {
    let gpu = Gpu::open(0)?;
    let s = gpu.stream()?;
    // (name, kind, rows, K)
    let shapes: [(&str, WKind, usize, usize); 7] = [
        ("qkvz      [2048 -> 12288]", WKind::Q8_0, 12288, 2048),
        ("attn out  [4096 -> 2048]", WKind::Q8_0, 2048, 4096),
        ("gate/up   [2048 -> 512]", WKind::Q4K, 512, 2048),
        ("gate/up   [2048 -> 512]", WKind::Q5K, 512, 2048),
        ("down      [512 -> 2048]", WKind::Q5K, 2048, 512),
        ("down      [512 -> 2048]", WKind::Q6K, 2048, 512),
        ("LM head   [2048 -> 248320]", WKind::Q6K, 248320, 2048),
    ];
    let mut gbs_rows: Vec<String> = Vec::new();
    let ks_ok = |kind: WKind, k: usize, ks: usize| -> bool {
        let gran = if matches!(kind, WKind::Q4K | WKind::Q5K | WKind::Q6K) { 256 } else { 64 };
        k % (gran * ks) == 0
    };
    println!("median of {RUNS} CUDA-event timings per call; ms per call");
    println!("{:<28} {:<5} {:>3} | {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} | {:<7}",
             "shape", "kind", "B", "small", "tile", "mma", "mmaK", "pick", "ks", "pick-path");
    for (name, kind, rows, k) in shapes {
        let lm = rows == 248320;
        let wbytes = kind.row_bytes(k) * rows;
        let w = upload(&gpu, &s, &weights(kind, rows, k, 0x1234_5678 ^ rows as u32))?;
        let xv: Vec<u8> = (0..64 * k).flat_map(|i| (((i * 7919) % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect();
        let x = upload(&gpu, &s, &xv)?;
        let y = gpu.alloc(64 * rows * 4)?;
        let ids = gpu.alloc(64 * 4)?;
        let scratch = gpu.alloc(argmax_scratch_bytes(rows, 64).max(split_scratch_bytes(rows, 64, 8)).max(4))?;
        for &b in &BATCHES {
            let fmt = |v: Option<f64>| v.map(|t| format!("{t:8.4}")).unwrap_or_else(|| format!("{:>8}", "-"));
            if lm {
                let am = median_ms(&s, || lm_head_argmax(&gpu, kind, w.ptr, x.ptr, ids.ptr, scratch.ptr, rows, k, b, &s))?;
                // logits-writing paths for the same shape (argmax is the production call; these show the cutoff)
                let sm = if b <= SMALL_MAX_B {
                    Some(median_ms(&s, || gemm_b_split(&gpu, Path::Small, kind, w.ptr, x.ptr, y.ptr, scratch.ptr, rows, k, b, 1, &s))?)
                } else { None };
                let mm = median_ms(&s, || gemm_b_split(&gpu, Path::Mma, kind, w.ptr, x.ptr, y.ptr, scratch.ptr, rows, k, b, 1, &s))?;
                let sm_s = sm.map(|v| format!("{v:8.4}")).unwrap_or_else(|| format!("{:>8}", "-"));
                println!("{:<28} {:<5} {b:>3} | LM head ms: argmax {am:8.4} (production) | logits: small {sm_s} mma {mm:8.4}",
                         name, kind_label(kind));
                gbs_rows.push(format!("{:<28} {:<5} {b:>3} | argmax {am:8.4} ms {:7.1} GB/s", name, kind_label(kind), wbytes as f64 / (am * 1e-3) / 1e9));
                continue;
            }
            let small = if b <= SMALL_MAX_B {
                Some(median_ms(&s, || gemm_b_split(&gpu, Path::Small, kind, w.ptr, x.ptr, y.ptr, scratch.ptr, rows, k, b, 1, &s))?)
            } else { None };
            let tile = median_ms(&s, || gemm_b_split(&gpu, Path::Tile, kind, w.ptr, x.ptr, y.ptr, scratch.ptr, rows, k, b, 1, &s))?;
            let mma = median_ms(&s, || gemm_b_split(&gpu, Path::Mma, kind, w.ptr, x.ptr, y.ptr, scratch.ptr, rows, k, b, 1, &s))?;
            let mut mma_k = (mma, 1usize);
            for ks in [2usize, 4, 8] {
                if !ks_ok(kind, k, ks) { continue; }
                let t = median_ms(&s, || gemm_b_split(&gpu, Path::Mma, kind, w.ptr, x.ptr, y.ptr, scratch.ptr, rows, k, b, ks, &s))?;
                if t < mma_k.0 { mma_k = (t, ks); }
            }
            let p = pick(kind, b);
            let pk = median_ms(&s, || gemm_b(&gpu, kind, w.ptr, x.ptr, y.ptr, rows, k, b, &s))?;
            println!("{:<28} {:<5} {b:>3} | {} {tile:8.4} {mma:8.4} {:8.4} {pk:8.4} {:>8} | {:<7}",
                     name, kind_label(kind), fmt(small), mma_k.0, format!("{}", mma_k.1), path_label(p));
            let gb = |ms: f64| wbytes as f64 / (ms * 1e-3) / 1e9;
            gbs_rows.push(format!("{:<28} {:<5} {b:>3} | small {:>7} tile {:>7.1} mma {:>7.1} mmaK {:>7.1} (ks {}) pick {:>7.1} GB/s [{}]",
                                  name, kind_label(kind), small.map(|v| format!("{:.1}", gb(v))).unwrap_or_else(|| "-".into()),
                                  gb(tile), gb(mma), gb(mma_k.0), mma_k.1, gb(pk), path_label(p)));
        }
        for d in [w, x, y, ids, scratch] {
            gpu.free(d)?;
        }
    }
    println!("\nweight GB/s (weight bytes / time):");
    for r in gbs_rows {
        println!("{r}");
    }
    Ok(())
}
