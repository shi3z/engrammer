//! gemm_b bandwidth-path checks (mma v2 for Q8_0 / Q4_K / Q5_K / Q6_K): the benchmark shapes of `examples/gemm_b_bw.rs`
//! against an f64 CPU reference, split-K on the 512-row and 2048-row shapes, the Q6_K rows at the end of the tensor
//! (byte-wise staging), the Q8_0 K % 256 guard of the mma path, and the thresholds of `pick`.
//! Error metric: max |got - ref| / max |ref| over the whole output. The mma path must stay below 2e-5 (asserted).
use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gpu::gemm_b::{argmax_scratch_bytes, gemm_b_split, lm_head_argmax, pick, split_scratch_bytes, Path};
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
    } else {
        sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15)
    }
}

/// Random weight bytes with the f16 header fields set to 0.0625 (keeps the dot products well scaled).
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

/// CPU dequantisation of one GGUF row (independent implementation of the block formulas, f64 out).
fn dequant_row(kind: WKind, row: &[u8], k: usize) -> Vec<f64> {
    let h16 = |o: usize| f16_to_f32(u16::from_le_bytes([row[o], row[o + 1]])) as f64;
    let mut out = vec![0f64; k];
    match kind {
        WKind::Q8_0 => {
            for b in 0..k / 32 {
                let blk = &row[b * 34..];
                let d = h16(b * 34);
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
                        ((scales[s + 4] & 0xf) | ((scales[s - 4] >> 6) << 4), (scales[s + 4] >> 4) | ((scales[s] >> 6) << 4))
                    };
                    for l in 0..32 {
                        let (qs_off, qh_off) = if is5 { (48, 16) } else { (16, 0) };
                        let byte = blk[qs_off + (s / 2) * 32 + l];
                        let mut nib = if s % 2 == 1 { (byte >> 4) as i32 } else { (byte & 0xf) as i32 };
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
                    let (h, r) = (e / 128, e % 128);
                    let (qq, l) = (r / 32, r % 32);
                    let src = blk[h * 64 + (qq & 1) * 32 + l];
                    let nib = if qq >= 2 { src >> 4 } else { src & 0xf } as i32;
                    let hi2 = ((blk[128 + h * 32 + l] >> (2 * qq)) & 3) as i32;
                    let sc = blk[192 + h * 8 + 2 * qq + l / 16] as i8;
                    out[b * 256 + e] = d * sc as f64 * (nib + (hi2 << 4) - 32) as f64;
                }
            }
        }
        _ => unreachable!(),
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

/// One case on `path` with `ks` splits. Returns (relative error vs the CPU reference, result of the call).
#[allow(clippy::too_many_arguments)]
fn run(gpu: &Gpu, s: &Stream, path: Path, kind: WKind, rows: usize, k: usize, b: usize, ks: usize, seed: u32)
       -> (f64, Result<(), String>) {
    let w_bytes = synth_quant(kind, rows, k, seed);
    let rb = kind.row_bytes(k);
    let w_rows: Vec<Vec<f64>> = (0..rows).map(|r| dequant_row(kind, &w_bytes[r * rb..(r + 1) * rb], k)).collect();
    let mut next = lcg(seed.wrapping_add(99));
    let x: Vec<f32> = (0..b * k).map(|_| (next() >> 8) as f32 / (1 << 23) as f32 - 1.0).collect();
    let mut want = vec![0f64; b * rows];
    for t in 0..b {
        for (r, w) in w_rows.iter().enumerate() {
            want[t * rows + r] = w.iter().zip(&x[t * k..(t + 1) * k]).map(|(a, c)| a * *c as f64).sum();
        }
    }
    let w = upload(gpu, s, &w_bytes);
    let xd = upload(gpu, s, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let yd = gpu.alloc(b * rows * 4).unwrap();
    let sc = gpu.alloc(split_scratch_bytes(rows, b, ks).max(4)).unwrap();
    let res = gemm_b_split(gpu, path, kind, w.ptr, xd.ptr, yd.ptr, sc.ptr, rows, k, b, ks, s);
    let got: Vec<f32> = if res.is_ok() {
        download(gpu, s, &yd, b * rows * 4).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    } else {
        vec![0f32; b * rows]
    };
    let abs = got.iter().zip(&want).map(|(g, w)| (*g as f64 - w).abs()).fold(0f64, f64::max);
    let mag = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    for d in [w, xd, yd, sc] {
        gpu.free(d).unwrap();
    }
    (abs / mag, res)
}

const MMA_KINDS: [WKind; 4] = [WKind::Q8_0, WKind::Q4K, WKind::Q5K, WKind::Q6K];

#[test]
fn mma_v2_bench_shapes_match_cpu_reference() {
    // Shapes of the benchmark: 512-row and 2048-row (split-K), K = 2048 and 512, B up to 64.
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let mut worst = 0f64;
    for kind in MMA_KINDS {
        let cases: &[(usize, usize, usize, usize)] = &[
            // (rows, K, B, ks)
            (512, 2048, 64, 1),
            (512, 2048, 64, 4),
            (512, 2048, 16, 8),
            (2048, 512, 64, 2),
            (2048, 512, 33, 1),
            (192, 2048, 9, 1),
        ];
        for (i, &(rows, k, b, ks)) in cases.iter().enumerate() {
            if kind == WKind::Q8_0 && (k / ks) % 256 != 0 {
                continue;
            }
            let (e, res) = run(&gpu, &s, Path::Mma, kind, rows, k, b, ks, 500 + i as u32);
            res.unwrap();
            println!("mma v2 {kind:?} rows={rows} K={k} B={b} ks={ks}: rel {e:.3e}");
            worst = worst.max(e);
        }
    }
    println!("mma v2 bench-shape worst relative error {worst:.3e}");
    assert!(worst < 2e-5, "relative error {worst}");
}

#[test]
fn mma_v2_tail_rows_and_q6_window_match_cpu_reference() {
    // Ragged row counts: the last rows of the tensor use the byte-wise Q6_K staging; rows beyond `rows` are zeroed.
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let mut worst = 0f64;
    for kind in MMA_KINDS {
        for (i, &(rows, k, b)) in [(1usize, 256usize, 8usize), (3, 512, 17), (63, 1024, 64), (65, 768, 33)].iter().enumerate() {
            if kind == WKind::Q8_0 && k % 256 != 0 {
                continue;
            }
            let (e, res) = run(&gpu, &s, Path::Mma, kind, rows, k, b, 1, 700 + i as u32);
            res.unwrap();
            println!("mma v2 tail {kind:?} rows={rows} K={k} B={b}: rel {e:.3e}");
            worst = worst.max(e);
        }
    }
    println!("mma v2 tail worst relative error {worst:.3e}");
    assert!(worst < 2e-5, "relative error {worst}");
}

#[test]
fn mma_q8_rejects_k_not_multiple_of_256() {
    // The Q8_0 mma path stages 256-value superblocks: K = 320 (not a multiple of 256) is an error, not a wrong answer.
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let (_, res) = run(&gpu, &s, Path::Mma, WKind::Q8_0, 64, 320, 16, 1, 900);
    assert!(res.is_err(), "expected an error for Q8_0 mma with K = 320");
    // The small path still takes K % 64 == 0 for Q8_0.
    let (e, res) = run(&gpu, &s, Path::Small, WKind::Q8_0, 64, 320, 4, 1, 901);
    res.unwrap();
    assert!(e < 1e-6, "small path relative error {e}");
}

#[test]
fn lm_head_argmax_mma_still_matches_reference() {
    // B > 8 goes through the mma argmax variant (v2 kernel); B <= 8 through the small path.
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let (rows, k) = (1000usize, 512usize);
    for b in [9usize, 33, 64] {
        let kind = WKind::Q6K;
        let w_bytes = synth_quant(kind, rows, k, 1234 + b as u32);
        let rb = kind.row_bytes(k);
        let w_rows: Vec<Vec<f64>> = (0..rows).map(|r| dequant_row(kind, &w_bytes[r * rb..(r + 1) * rb], k)).collect();
        let mut next = lcg(77 + b as u32);
        let x: Vec<f32> = (0..b * k).map(|_| (next() >> 8) as f32 / (1 << 23) as f32 - 1.0).collect();
        let w = upload(&gpu, &s, &w_bytes);
        let xd = upload(&gpu, &s, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let ids = gpu.alloc(b * 4).unwrap();
        let scratch = gpu.alloc(argmax_scratch_bytes(rows, b)).unwrap();
        lm_head_argmax(&gpu, kind, w.ptr, xd.ptr, ids.ptr, scratch.ptr, rows, k, b, &s).unwrap();
        let got: Vec<i32> = download(&gpu, &s, &ids, b * 4).chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        for t in 0..b {
            let row: Vec<f64> = (0..rows).map(|r| w_rows[r].iter().zip(&x[t * k..(t + 1) * k]).map(|(a, c)| a * *c as f64).sum()).collect();
            let top = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let picked = row[got[t] as usize];
            assert!((top - picked).abs() <= 2e-5 * top.abs().max(1.0), "B={b} token {t}: picked value {picked} vs top {top}");
        }
        for d in [w, xd, ids, scratch] {
            gpu.free(d).unwrap();
        }
    }
}

#[test]
fn pick_thresholds() {
    // Measured thresholds (see `pick` in src/gemm_b.rs and examples/gemm_b_bw.rs).
    for kind in [WKind::Q8_0, WKind::Q4K, WKind::Q5K, WKind::Q6K] {
        for b in 1..=8 {
            assert_eq!(pick(kind, b), Path::Small, "{kind:?} B={b}");
        }
        for b in 9..=64 {
            assert_eq!(pick(kind, b), Path::Mma, "{kind:?} B={b}");
        }
    }
    for b in 1..=4 {
        assert_eq!(pick(WKind::F32, b), Path::Small);
    }
    for b in 5..=64 {
        assert_eq!(pick(WKind::BF16, b), Path::Mma);
    }
}
