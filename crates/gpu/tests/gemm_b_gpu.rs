//! gemm_b against a CPU reference: rows dequantised on the CPU (independent GGUF formulas, f16 headers decoded by hand),
//! dot products in f64. Covers every kind, the small path (B <= 8), the tile path (B up to 64), ragged row counts,
//! and the LM-head argmax variant. Error metric: max |got - ref| / max |ref| over the whole output.
//! The f32 path must stay below 1e-5 (the test asserts it).
use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gpu::gemm_b::{argmax_scratch_bytes, gemm_b_split, lm_head_argmax, split_scratch_bytes, Path};
use engrammer_gpu::gemv::WKind;

fn lcg(seed: u32) -> impl FnMut() -> u32 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        s
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as f32;
    if exp == 0 {
        sign * man * 2f32.powi(-24)
    } else if exp == 31 {
        sign * f32::INFINITY
    } else {
        sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15)
    }
}

/// Random weight bytes. f16 header fields are set to 0.0625 (0x2C00) so that the dot products stay well scaled.
fn synth_quant(kind: WKind, rows: usize, k: usize, seed: u32) -> Vec<u8> {
    let (blk, hdr): (usize, &[usize]) = match kind {
        WKind::Q8_0 => (34, &[0]),
        WKind::Q4K => (144, &[0, 2]),
        WKind::Q5K => (176, &[0, 2]),
        WKind::Q6K => (210, &[208]),
        _ => unreachable!(),
    };
    let n = kind.row_bytes(k) * rows;
    let mut next = lcg(seed);
    let mut v: Vec<u8> = (0..n).map(|_| (next() >> 3) as u8).collect();
    for b in (0..n).step_by(blk) {
        for &o in hdr {
            if b + o + 2 <= n {
                v[b + o..b + o + 2].copy_from_slice(&0x2C00u16.to_le_bytes());
            }
        }
    }
    v
}

fn synth_f32_rows(rows: usize, k: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
    let mut next = lcg(seed);
    let v: Vec<f32> = (0..rows * k).map(|_| (next() >> 8) as f32 / (1 << 23) as f32 - 1.0).collect();
    (v.iter().flat_map(|x| x.to_le_bytes()).collect(), v)
}

/// BF16 rows: upper halves of random f32 values. Returns (device bytes, the exact f32 values they represent).
fn synth_bf16_rows(rows: usize, k: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
    let (_, f) = synth_f32_rows(rows, k, seed);
    let bits: Vec<u16> = f.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
    let exact: Vec<f32> = bits.iter().map(|b| f32::from_bits((*b as u32) << 16)).collect();
    (bits.iter().flat_map(|b| b.to_le_bytes()).collect(), exact)
}

/// CPU dequantisation of one GGUF row of `k` values (independent implementation of the block formulas).
fn dequant_row(kind: WKind, row: &[u8], k: usize) -> Vec<f64> {
    let h16 = |o: usize| f16_to_f32(u16::from_le_bytes([row[o], row[o + 1]])) as f64;
    let mut out = vec![0f64; k];
    match kind {
        WKind::Q8_0 => {
            for b in 0..k / 32 {
                let blk = &row[b * 34..];
                let d = h16(0);
                for i in 0..32 {
                    out[b * 32 + i] = d * (blk[2 + i] as i8) as f64;
                }
            }
        }
        WKind::Q4K | WKind::Q5K => {
            let is5 = kind == WKind::Q5K;
            let bs = if is5 { 176 } else { 144 };
            for b in 0..k / 256 {
                let blk = &row[b * bs..];
                let d = h16(b * bs);
                let dmin = h16(b * bs + 2);
                let scales = &blk[4..16];
                for s in 0..8 {
                    let (sc, m) = if s < 4 {
                        (scales[s] & 63, scales[s + 4] & 63)
                    } else {
                        (
                            (scales[s + 4] & 0xf) | ((scales[s - 4] >> 6) << 4),
                            (scales[s + 4] >> 4) | ((scales[s] >> 6) << 4),
                        )
                    };
                    let c = s / 2;
                    let hi = s % 2 == 1;
                    for l in 0..32 {
                        let (qs_off, qh_off) = if is5 { (48, 16) } else { (16, 0) };
                        let byte = blk[qs_off + c * 32 + l];
                        let mut nib = if hi { (byte >> 4) as i32 } else { (byte & 0xf) as i32 };
                        if is5 && (blk[qh_off + l] >> s) & 1 == 1 {
                            nib += 16;
                        }
                        out[b * 256 + s * 32 + l] = d * sc as f64 * nib as f64 - dmin * m as f64;
                    }
                }
            }
        }
        WKind::Q6K => {
            for b in 0..k / 256 {
                let blk = &row[b * 210..];
                let d = h16(b * 210 + 208);
                for e in 0..256 {
                    let h = e / 128;
                    let r = e % 128;
                    let qq = r / 32;
                    let l = r % 32;
                    let src = blk[h * 64 + (qq & 1) * 32 + l];
                    let nib = if qq >= 2 { src >> 4 } else { src & 0xf } as i32;
                    let hi2 = ((blk[128 + h * 32 + l] >> (2 * qq)) & 3) as i32;
                    let q = nib + (hi2 << 4) - 32;
                    let sc = blk[192 + h * 8 + 2 * qq + l / 16] as i8;
                    out[b * 256 + e] = d * sc as f64 * q as f64;
                }
            }
        }
        WKind::F32 | WKind::BF16 => unreachable!(),
    }
    out
}

fn upload(gpu: &Gpu, s: &Stream, bytes: &[u8]) -> DeviceBuf {
    let dev = gpu.alloc(bytes.len().max(4)).unwrap();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(bytes);
    gpu.h2d_async(dev.ptr, pin.as_slice().as_ptr(), bytes.len(), s).unwrap();
    s.sync().unwrap();
    dev
}

fn download(gpu: &Gpu, s: &Stream, dev: &DeviceBuf, bytes: usize) -> Vec<u8> {
    let mut pin = gpu.pinned(bytes).unwrap();
    gpu.d2h_async(pin.as_mut_slice().as_mut_ptr(), dev.ptr, bytes, s).unwrap();
    s.sync().unwrap();
    pin.as_slice().to_vec()
}

fn to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn to_i32(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Reference Y[b][r] in f64 from the dequantised rows.
fn reference(rows_deq: &[Vec<f64>], x: &[f32], b: usize, k: usize) -> Vec<f64> {
    let rows = rows_deq.len();
    let mut y = vec![0f64; b * rows];
    for t in 0..b {
        let xt = &x[t * k..(t + 1) * k];
        for (r, w) in rows_deq.iter().enumerate() {
            y[t * rows + r] = w.iter().zip(xt).map(|(a, c)| a * *c as f64).sum();
        }
    }
    y
}

fn rel_err(got: &[f32], want: &[f64]) -> f64 {
    let abs = got.iter().zip(want).map(|(g, w)| (*g as f64 - w).abs()).fold(0f64, f64::max);
    let mag = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    abs / mag
}

/// Runs one case on the given path and returns the relative error against the CPU reference.
#[allow(clippy::too_many_arguments)]
fn run_case(gpu: &Gpu, s: &Stream, path: Path, kind: WKind, rows: usize, k: usize, b: usize, seed: u32) -> f64 {
    run_case_ks(gpu, s, path, kind, rows, k, b, 1, seed)
}

#[allow(clippy::too_many_arguments)]
fn run_case_ks(gpu: &Gpu, s: &Stream, path: Path, kind: WKind, rows: usize, k: usize, b: usize, ks: usize, seed: u32) -> f64 {
    let (w_bytes, w_rows): (Vec<u8>, Vec<Vec<f64>>) = match kind {
        WKind::F32 => {
            let (bytes, exact) = synth_f32_rows(rows, k, seed);
            let rows_deq = exact.chunks(k).map(|r| r.iter().map(|v| *v as f64).collect()).collect();
            (bytes, rows_deq)
        }
        WKind::BF16 => {
            let (bytes, exact) = synth_bf16_rows(rows, k, seed);
            let rows_deq = exact.chunks(k).map(|r| r.iter().map(|v| *v as f64).collect()).collect();
            (bytes, rows_deq)
        }
        _ => {
            let bytes = synth_quant(kind, rows, k, seed);
            let rb = kind.row_bytes(k);
            let rows_deq = (0..rows).map(|r| dequant_row(kind, &bytes[r * rb..(r + 1) * rb], k)).collect();
            (bytes, rows_deq)
        }
    };
    let mut next = lcg(seed.wrapping_add(99));
    let x: Vec<f32> = (0..b * k).map(|_| (next() >> 8) as f32 / (1 << 23) as f32 - 1.0).collect();
    let want = reference(&w_rows, &x, b, k);

    let w = upload(gpu, s, &w_bytes);
    let xd = upload(gpu, s, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let yd = gpu.alloc(b * rows * 4).unwrap();
    let sc = gpu.alloc(split_scratch_bytes(rows, b, ks).max(4)).unwrap();
    gemm_b_split(gpu, path, kind, w.ptr, xd.ptr, yd.ptr, sc.ptr, rows, k, b, ks, s).unwrap();
    let got = to_f32(&download(gpu, s, &yd, b * rows * 4));
    let e = rel_err(&got, &want);
    for d in [w, xd, yd, sc] {
        gpu.free(d).unwrap();
    }
    e
}

const KINDS: [WKind; 6] = [WKind::Q8_0, WKind::Q4K, WKind::Q5K, WKind::Q6K, WKind::F32, WKind::BF16];

#[test]
fn small_path_matches_cpu_reference() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let mut worst = 0f64;
    for kind in KINDS {
        for (i, &(rows, k, b)) in [(64usize, 256usize, 1usize), (100, 512, 2), (513, 1024, 4), (37, 2048, 8)].iter().enumerate() {
            let e = run_case(&gpu, &s, Path::Small, kind, rows, k, b, 10 + i as u32);
            println!("small {kind:?} rows={rows} K={k} B={b}: rel {e:.3e}");
            worst = worst.max(e);
        }
    }
    println!("small path worst relative error {worst:.3e}");
    assert!(worst < 1e-5, "relative error {worst}");
}

#[test]
fn tile_path_matches_cpu_reference() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let mut worst = 0f64;
    // B covers each tile width (16, 32, 64) and the ragged cases; rows not a multiple of 64 hits the row guards.
    for kind in KINDS {
        for (i, &(rows, k, b)) in [(128usize, 256usize, 1usize), (100, 512, 9), (320, 1024, 16), (65, 2048, 17), (192, 512, 33), (256, 1024, 64)]
            .iter()
            .enumerate()
        {
            let e = run_case(&gpu, &s, Path::Tile, kind, rows, k, b, 100 + i as u32);
            println!("tile {kind:?} rows={rows} K={k} B={b}: rel {e:.3e}");
            worst = worst.max(e);
        }
    }
    println!("tile path worst relative error {worst:.3e}");
    assert!(worst < 1e-5, "relative error {worst}");
}

#[test]
fn lm_head_argmax_matches_cpu_reference() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let (rows, k) = (1000usize, 512usize);
    for b in [1usize, 5, 8, 9, 64] {
        let kind = WKind::Q6K;
        let w_bytes = synth_quant(kind, rows, k, 777 + b as u32);
        let rb = kind.row_bytes(k);
        let w_rows: Vec<Vec<f64>> = (0..rows).map(|r| dequant_row(kind, &w_bytes[r * rb..(r + 1) * rb], k)).collect();
        let mut next = lcg(4242 + b as u32);
        let x: Vec<f32> = (0..b * k).map(|_| (next() >> 8) as f32 / (1 << 23) as f32 - 1.0).collect();
        let want = reference(&w_rows, &x, b, k);
        let want_ids: Vec<i32> = (0..b)
            .map(|t| {
                let row = &want[t * rows..(t + 1) * rows];
                let mut best = 0;
                for r in 1..rows {
                    if row[r] > row[best] {
                        best = r;
                    }
                }
                best as i32
            })
            .collect();

        let w = upload(&gpu, &s, &w_bytes);
        let xd = upload(&gpu, &s, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let ids = gpu.alloc(b * 4).unwrap();
        let scratch = gpu.alloc(argmax_scratch_bytes(rows, b)).unwrap();
        lm_head_argmax(&gpu, kind, w.ptr, xd.ptr, ids.ptr, scratch.ptr, rows, k, b, &s).unwrap();
        let got_ids = to_i32(&download(&gpu, &s, &ids, b * 4));
        println!("argmax B={b}: gpu {got_ids:?} cpu {want_ids:?}");
        // A near-tie can legitimately flip under f32 rounding; accept only if the GPU pick is within 1e-5 of the max.
        for t in 0..b {
            let row = &want[t * rows..(t + 1) * rows];
            let top = row[want_ids[t] as usize];
            let picked = row[got_ids[t] as usize];
            assert!((top - picked).abs() <= 1e-5 * top.abs().max(1.0), "token {t}: picked {} (value {picked}) vs top {} ({top})", got_ids[t], want_ids[t]);
        }
        for d in [w, xd, ids, scratch] {
            gpu.free(d).unwrap();
        }
    }
}

#[test]
fn mma_path_matches_cpu_reference() {
    // Split f16 operands (Path::Mma): target < 2e-5. Includes B = 8 (narrowest tile), ragged B, and split-K.
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let mut worst = 0f64;
    for kind in KINDS {
        for (i, &(rows, k, b, ks)) in [(128usize, 256usize, 8usize, 1usize), (100, 512, 9, 1), (320, 1024, 16, 2), (65, 2048, 17, 1),
                                       (192, 512, 33, 2), (256, 1024, 64, 4), (512, 2048, 64, 4)].iter().enumerate()
        {
            let e = run_case_ks(&gpu, &s, Path::Mma, kind, rows, k, b, ks, 300 + i as u32);
            println!("mma {kind:?} rows={rows} K={k} B={b} ks={ks}: rel {e:.3e}");
            worst = worst.max(e);
        }
    }
    println!("mma path worst relative error {worst:.3e}");
    assert!(worst < 2e-5, "relative error {worst}");
}

#[test]
fn mma_f16_only_error_report() {
    // Single f16 rounding of W and X (Path::MmaF16). Measurement only: the error is reported, not asserted.
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    for kind in [WKind::Q8_0, WKind::Q6K] {
        let e = run_case(&gpu, &s, Path::MmaF16, kind, 256, 1024, 64, 400);
        println!("mma-f16-only {kind:?} rows=256 K=1024 B=64: rel {e:.3e}");
    }
}
