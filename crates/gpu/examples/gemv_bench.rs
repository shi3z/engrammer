//! Micro-benchmark of the quantized GEMV kernels at the shapes used by Qwen4-35B-A3B.
//! Run: cargo run --release -p engrammer-gpu --example gemv_bench
//! Weights are random bytes with valid f16 headers (scales = 1.0), so the timings are representative but the
//! values are not meaningful. Prints us per launch, effective GB/s (weight bytes read per launch / time) and an
//! output checksum (to compare kernel revisions).
use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gpu::gemv::{gemv, WKind};
use engrammer_gpu::moe::gemv_sel;

const F16_ONE: [u8; 2] = [0x00, 0x3C];

fn row_bytes(kind: WKind, k: usize) -> usize {
    kind.row_bytes(k)
}

/// Random bytes with the f16 header fields set to 1.0. `blk` = block bytes, `hdr` = byte offsets of f16 fields.
fn weights(n_bytes: usize, blk: usize, hdr: &[usize], seed: u32) -> Vec<u8> {
    let mut s = seed | 1;
    let mut v: Vec<u8> = (0..n_bytes)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 3) as u8
        })
        .collect();
    for b in (0..n_bytes).step_by(blk) {
        for &o in hdr {
            if b + o + 2 <= n_bytes {
                v[b + o..b + o + 2].copy_from_slice(&F16_ONE);
            }
        }
    }
    v
}

fn header_offsets(kind: WKind) -> (usize, Vec<usize>) {
    match kind {
        WKind::Q8_0 => (34, vec![0]),
        WKind::Q4K => (144, vec![0, 2]),
        WKind::Q5K => (176, vec![0, 2]),
        WKind::Q6K => (210, vec![208]),
        _ => (0, vec![]),
    }
}

fn upload(gpu: &Gpu, s: &Stream, bytes: &[u8]) -> Result<DeviceBuf, String> {
    let d = gpu.alloc(bytes.len())?;
    let mut h = gpu.pinned(bytes.len())?;
    h.as_mut_slice().copy_from_slice(bytes);
    gpu.h2d_async(d.ptr, h.as_slice().as_ptr(), bytes.len(), s)?;
    s.sync()?;
    Ok(d)
}

fn upload_f32(gpu: &Gpu, s: &Stream, v: &[f32]) -> Result<DeviceBuf, String> {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload(gpu, s, &b)
}

fn download_f32(gpu: &Gpu, s: &Stream, d: &DeviceBuf, n: usize) -> Result<Vec<f32>, String> {
    let mut h = gpu.pinned(n * 4)?;
    gpu.d2h_async(h.as_mut_slice().as_mut_ptr(), d.ptr, n * 4, s)?;
    s.sync()?;
    Ok(h.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// Average us per launch over `iters` launches after a warm-up.
fn time_us(_gpu: &Gpu, s: &Stream, iters: usize, mut f: impl FnMut() -> Result<(), String>) -> Result<f64, String> {
    for _ in 0..3 {
        f()?;
    }
    s.sync()?;
    let (a, b) = (Event::new()?, Event::new()?);
    a.record(s)?;
    for _ in 0..iters {
        f()?;
    }
    b.record(s)?;
    b.synchronize()?;
    Ok(b.elapsed_ms(&a)? as f64 * 1000.0 / iters as f64)
}

fn report(name: &str, us: f64, bytes: usize, y: &[f32]) {
    let gbs = bytes as f64 / (us * 1e-6) / 1e9;
    let sum: f64 = y.iter().map(|v| *v as f64).sum();
    let abs: f64 = y.iter().map(|v| v.abs() as f64).sum();
    println!("{name:<44} {us:>10.1} us  {gbs:>8.1} GB/s  sum {sum:>14.4e}  abs {abs:>14.4e}");
}

fn main() -> Result<(), String> {
    let gpu = Gpu::open(0)?;
    let s = gpu.stream()?;
    let iters = 50;
    println!("{:<44} {:>13}  {:>12}  checksum", "kernel [rows x K]", "time", "bandwidth");

    // Dense: y = W x with W [rows x K] in block format. x is K floats.
    let dense = [
        ("dense Q6_K LM head [2048 -> 248320]", WKind::Q6K, 248320usize, 2048usize),
        ("dense Q8_0 [2048 -> 12288]", WKind::Q8_0, 12288, 2048),
        ("dense Q8_0 [4096 -> 2048]", WKind::Q8_0, 2048, 4096),
    ];
    for (name, kind, rows, k) in dense {
        let nbytes = rows * row_bytes(kind, k);
        let (blk, hdr) = header_offsets(kind);
        let w = upload(&gpu, &s, &weights(nbytes, blk, &hdr, 0x1234_5678))?;
        let xv: Vec<f32> = (0..k).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
        let x = upload_f32(&gpu, &s, &xv)?;
        let y = gpu.alloc(rows * 4)?;
        let us = time_us(&gpu, &s, iters, || gemv(&gpu, kind, w.ptr, x.ptr, y.ptr, rows, k, &s))?;
        let yv = download_f32(&gpu, &s, &y, rows)?;
        report(name, us, nbytes, &yv);
        for b in [w, x, y] {
            gpu.free(b)?;
        }
    }

    // Selected experts: 8 (token, slot) pairs of one token, each reads a random expert of 256.
    let n_pairs = 8usize;
    let n_slots = 8usize;
    let n_expert = 256usize;
    let sel = [
        ("expert gate Q4_K [2048 -> 512] x8", WKind::Q4K, 512usize, 2048usize, false),
        ("expert gate Q5_K [2048 -> 512] x8", WKind::Q5K, 512, 2048, false),
        ("expert down Q5_K [512 -> 2048] x8", WKind::Q5K, 2048, 512, true),
        ("expert down Q6_K [512 -> 2048] x8", WKind::Q6K, 2048, 512, true),
    ];
    for (name, kind, rows, k, x_per_pair) in sel {
        let eb = rows * row_bytes(kind, k);
        let (blk, hdr) = header_offsets(kind);
        let w = upload(&gpu, &s, &weights(n_expert * eb, blk, &hdr, 0x9e37_79b9))?;
        let xn = if x_per_pair { n_pairs } else { 1 };
        let xv: Vec<f32> = (0..xn * k).map(|i| ((i * 104729) % 2003) as f32 / 1000.0 - 1.0).collect();
        let x = upload_f32(&gpu, &s, &xv)?;
        let ids: Vec<u8> = (0..n_pairs).flat_map(|p| (((p * 37 + 11) % n_expert) as i32).to_le_bytes()).collect();
        let ids_d = upload(&gpu, &s, &ids)?;
        let y = gpu.alloc(n_pairs * rows * 4)?;
        let us = time_us(&gpu, &s, iters, || {
            gemv_sel(&gpu, kind, w.ptr, x.ptr, y.ptr, ids_d.ptr, rows, k, n_pairs, n_slots, x_per_pair, eb as u64, &s)
        })?;
        let yv = download_f32(&gpu, &s, &y, n_pairs * rows)?;
        report(name, us, n_pairs * eb, &yv);
        for b in [w, x, y, ids_d] {
            gpu.free(b)?;
        }
    }
    Ok(())
}
