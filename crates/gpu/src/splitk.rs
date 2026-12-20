//! Split-K plans and the scratch they need (kernels: kernels/cuda/gemm_b.cu and moe_b.cu; docs: docs/SPLITK.md).
//!
//! A split-K call divides the K dimension of a GEMV / GEMM into `ks` parts. Part z reduces K in
//! [z * K / ks, (z + 1) * K / ks) into an f32 partial output; a second stage sums the parts. The summation order differs
//! from the ks = 1 path (the parts are summed in a fixed order, but each part's inner sum is shorter), so the result is
//! not bitwise equal to ks = 1. ks = 1 is always the unchanged production kernel.
//!
//! `choose` returns the measured best plan for (kind, rows, K, batch) from `TABLE`, which was produced by
//! `examples/splitk_sweep.rs` (docs/measurements/splitk.json). Scratch is allocated once, at open, with `Scratch::new`
//! for the largest shape and batch of the caller; launches allocate nothing.
use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};

use crate::gemv::WKind;

/// Largest number of parts the dispatch table ever selects (the scratch of the MoE layers is sized for it).
pub const TABLE_MAX_KS: usize = 8;

/// How the parts are summed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// ks = 1: the production kernel, no partials.
    Single,
    /// Partials, then a separate reduction kernel (gemm_b_splitk_reduce).
    TwoStage,
    /// Small path: a grid of SMs x occupancy blocks loops over the (row group, part) items.
    Persistent,
    /// Small path: the last part to finish a row sums the partials (atomic counter, reset by that block).
    LastBlock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitKPlan {
    pub ks: usize,
    pub variant: Variant,
    /// Partial-output bytes of this call (ks * batch * rows * 4; 0 for ks = 1).
    pub scratch_bytes: usize,
}

impl SplitKPlan {
    pub const SINGLE: SplitKPlan = SplitKPlan { ks: 1, variant: Variant::Single, scratch_bytes: 0 };
}

/// Partial-output bytes of a dense split-K call.
pub fn part_bytes(rows: usize, batch: usize, ks: usize) -> usize {
    if ks <= 1 { 0 } else { ks * batch * rows * 4 }
}

/// One measured row of the table: for kind, rows and K, batches in [bmin, bmax] use `ks` parts with `variant`.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub kind: WKind,
    pub rows: usize,
    pub k: usize,
    pub bmin: usize,
    pub bmax: usize,
    pub ks: usize,
    pub variant: Variant,
}

/// Measured best plans (filled from docs/measurements/splitk.json; see docs/SPLITK.md). A (kind, rows, K, batch) with no
/// entry runs the production path (ks = 1).
pub const TABLE: &[Entry] = &[
    // qkvz 2048 -> 12288 Q8_0 (B16 x1.12 at ks 8; B24, B32 x1.08-1.09 at ks 2)
    Entry { kind: WKind::Q8_0, rows: 12288, k: 2048, bmin: 16, bmax: 16, ks: 8, variant: Variant::TwoStage },
    Entry { kind: WKind::Q8_0, rows: 12288, k: 2048, bmin: 24, bmax: 32, ks: 2, variant: Variant::TwoStage },
    // attn out / linattn out 4096 -> 2048 Q8_0 (B4 x1.11 last-block; B16-32 x2.1 at ks 4 on mma)
    Entry { kind: WKind::Q8_0, rows: 2048, k: 4096, bmin: 4, bmax: 4, ks: 2, variant: Variant::LastBlock },
    Entry { kind: WKind::Q8_0, rows: 2048, k: 4096, bmin: 16, bmax: 32, ks: 4, variant: Variant::TwoStage },
    // k, v and shared gate/up 2048 -> 512 Q8_0 (B2-8 x1.14-1.36 small last-block; B16-32 x3.1-3.5 at ks 8 on mma)
    Entry { kind: WKind::Q8_0, rows: 512, k: 2048, bmin: 2, bmax: 2, ks: 4, variant: Variant::LastBlock },
    Entry { kind: WKind::Q8_0, rows: 512, k: 2048, bmin: 4, bmax: 4, ks: 2, variant: Variant::LastBlock },
    Entry { kind: WKind::Q8_0, rows: 512, k: 2048, bmin: 8, bmax: 8, ks: 4, variant: Variant::LastBlock },
    Entry { kind: WKind::Q8_0, rows: 512, k: 2048, bmin: 16, bmax: 32, ks: 8, variant: Variant::TwoStage },
    // shared down 512 -> 2048 Q8_0 (B16-32 x1.07-1.15 at ks 2 on mma)
    Entry { kind: WKind::Q8_0, rows: 2048, k: 512, bmin: 16, bmax: 32, ks: 2, variant: Variant::TwoStage },
];

/// Measured best plans of the MoE expert GEMVs (gate/up and down, per (kind, rows, K, B)); see `choose_moe`.
pub const MOE_TABLE: &[Entry] = &[
    // expert gate and up, 2048 -> 512 (B16, B32 x1.09 at ks 2 on the expert kernels; B8 never gains: expert-parallel)
    Entry { kind: WKind::Q4K, rows: 512, k: 2048, bmin: 16, bmax: 32, ks: 2, variant: Variant::TwoStage },
    Entry { kind: WKind::Q5K, rows: 512, k: 2048, bmin: 16, bmax: 32, ks: 2, variant: Variant::TwoStage },
];

/// Plan for one expert projection of moe_b (`moe_b` takes the parts from here, two-stage only).
pub fn choose_moe(kind: WKind, rows: usize, k: usize, batch: usize) -> SplitKPlan {
    for e in MOE_TABLE {
        if e.kind == kind && e.rows == rows && e.k == k && batch >= e.bmin && batch <= e.bmax {
            return SplitKPlan { ks: e.ks, variant: Variant::TwoStage, scratch_bytes: part_bytes(rows, batch, e.ks) };
        }
    }
    SplitKPlan::SINGLE
}

/// Plan for a dense GEMM / GEMV of `batch` tokens on a [rows, k] weight of `kind`. `tokens_per_expert` is the expected
/// pairs per expert for the MoE callers (0 for dense); the dense table does not use it.
pub fn choose(kind: WKind, rows: usize, k: usize, batch: usize, _tokens_per_expert: usize) -> SplitKPlan {
    for e in TABLE {
        if e.kind == kind && e.rows == rows && e.k == k && batch >= e.bmin && batch <= e.bmax {
            return SplitKPlan { ks: e.ks, variant: e.variant, scratch_bytes: part_bytes(rows, batch, e.ks) };
        }
    }
    SplitKPlan::SINGLE
}

/// Scratch of the dense split-K paths: `part` holds max_ks * max_b * max_rows f32 partials, `cnt` one u32 counter per row
/// (LastBlock variant; zero when allocated, and every counter is reset to zero by its last block). Allocated once.
pub struct Scratch {
    part: DeviceBuf,
    cnt: DeviceBuf,
    pub max_rows: usize,
    pub max_b: usize,
    pub max_ks: usize,
}

impl Scratch {
    pub fn new(gpu: &Gpu, s: &Stream, max_rows: usize, max_b: usize, max_ks: usize) -> Result<Self, String> {
        if max_rows == 0 || max_b == 0 || max_ks == 0 {
            return Err("splitk scratch: zero size".into());
        }
        let part = gpu.alloc(max_ks * max_b * max_rows * 4)?;
        let cnt = gpu.alloc(max_rows * 4)?;
        gpu.memset_async(cnt.ptr, 0, max_rows * 4, s)?;
        s.sync()?;
        Ok(Self { part, cnt, max_rows, max_b, max_ks })
    }

    pub fn part(&self) -> CUdeviceptr {
        self.part.ptr
    }

    pub fn cnt(&self) -> CUdeviceptr {
        self.cnt.ptr
    }

    /// Total device bytes of this scratch.
    pub fn bytes(&self) -> usize {
        self.part.bytes + self.cnt.bytes
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        gpu.free(self.part)?;
        gpu.free(self.cnt)
    }
}

extern "C" {
    fn cuDeviceGetAttribute(pi: *mut i32, attrib: i32, dev: i32) -> i32;
}

/// Streaming multiprocessors of the device (CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).
pub fn sm_count(gpu: &Gpu) -> Result<u32, String> {
    let mut v: i32 = 0;
    let rc = unsafe { cuDeviceGetAttribute(&mut v, 16, gpu.dev as i32) };
    if rc != 0 || v <= 0 {
        return Err(format!("cuDeviceGetAttribute(MULTIPROCESSOR_COUNT) failed: rc {rc}, value {v}"));
    }
    Ok(v as u32)
}

/// CPU reference for the tests and the sweep: f64 dequantisation and dot products of GGUF rows (independent of the GPU
/// formulas: written from the block layouts).
pub mod reference {
    use crate::gemv::WKind;

    /// Random u32 stream (xorshift32).
    pub fn lcg(seed: u32) -> impl FnMut() -> u32 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        }
    }

    pub fn f16_to_f32(h: u16) -> f32 {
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

    /// Random weight bytes. f16 header fields are set to 0.0625 so that the dot products stay well scaled.
    pub fn synth_quant(kind: WKind, rows: usize, k: usize, seed: u32) -> Vec<u8> {
        let (blk, hdr): (usize, &[usize]) = match kind {
            WKind::Q8_0 => (34, &[0]),
            WKind::Q4K => (144, &[0, 2]),
            WKind::Q5K => (176, &[0, 2]),
            WKind::Q6K => (210, &[208]),
            _ => unreachable!("synth_quant: quantized kinds only"),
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

    /// Dequantised f64 values of one GGUF row of `k` values.
    pub fn dequant_row(kind: WKind, row: &[u8], k: usize) -> Vec<f64> {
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
            WKind::F32 | WKind::BF16 => unreachable!("dequant_row: quantized kinds only"),
        }
        out
    }

    /// f64 reference Y[b][r] = dot(dequant(W[r]), X[b]) for the first `nrows` rows. `w` is the full weight byte array.
    pub fn gemm_f64(kind: WKind, w: &[u8], rows: usize, nrows: usize, k: usize, x: &[f32], b: usize) -> Vec<f64> {
        let rb = kind.row_bytes(k);
        let mut y = vec![0f64; b * nrows];
        for r in 0..nrows.min(rows) {
            let wd = dequant_row(kind, &w[r * rb..(r + 1) * rb], k);
            for t in 0..b {
                let xs = &x[t * k..(t + 1) * k];
                y[t * nrows + r] = wd.iter().zip(xs).map(|(a, &c)| a * c as f64).sum();
            }
        }
        y
    }

    /// (relative L2, max absolute) error of `got` against `want` over the first `n` values.
    pub fn errors(got: &[f32], want: &[f64]) -> (f64, f64) {
        let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
        for (g, w) in got.iter().zip(want) {
            let d = *g as f64 - w;
            num += d * d;
            den += w * w;
            mx = mx.max(d.abs());
        }
        ((num / den.max(1e-300)).sqrt(), mx)
    }
}
