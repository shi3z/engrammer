//! Batched decode GEMM: Y[B][rows] = X[B][K] * W^T with W quantized (Q8_0, Q4_K, Q5_K, Q6_K) or F32 / BF16.
//! Each weight row is read from VRAM once per call for the whole batch (B <= 64). Kernels: kernels/cuda/gemm_b.cu
//! (module "gemm_b"). Activations and accumulation are f32 on every path (no f16 rounding).
//!
//! Paths: `Path::Small` (B <= 8, one warp per row, all B dot products in registers) and `Path::Tile` (64 rows per
//! block, the batch as a register tile, dequantised weights staged in shared memory). `pick` chooses per (kind, B).
//! Launches allocate nothing on the host and never synchronise.
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::CUdeviceptr;

use crate::gemv::WKind;

/// Largest batch the kernels take.
pub const MAX_BATCH: usize = 64;
/// Largest batch of the small path.
pub const SMALL_MAX_B: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    /// One warp per row, B <= 8.
    Small,
    /// f32 FMA tile, 64 rows per block.
    Tile,
    /// mma.sync m16n8k16 tile, f16 hi/lo split of both W and X (about 2^-22 relative per operand); split-K via `ks`.
    Mma,
    /// mma.sync tile with single f16 rounding of W and X (no lo parts). Measurement only.
    MmaF16,
}

/// Path per (kind, B). Measured with `examples/gemm_b_bw.rs` (RTX 3090, ms summed over the dense shapes of each kind,
/// ks = 1 on the mma path because `gemm_b` has no scratch for split-K):
///   Q8_0: Small for B <= 8 (B = 8: small 0.139 ms vs mma 0.147 ms), Mma for B >= 16.
///   Q4_K, Q5_K: Small for B <= 8 (B = 8: Q4 0.022 vs 0.047 ms, Q5 0.038 vs 0.076 ms), Mma for B >= 16.
///   Q6_K: Small for B <= 8 (B = 8: 0.011 vs 0.015 ms), Mma for B >= 16.
///   F32 / BF16 (router, indexer): not re-measured; Small for B <= 4, Mma otherwise.
/// Path::Tile (f32 FMA) is never the fastest measured path (up to 0.7 ms at B = 64), so it is not selected here.
pub fn pick(kind: WKind, b: usize) -> Path {
    let small_max = match kind {
        WKind::Q8_0 | WKind::Q4K | WKind::Q5K | WKind::Q6K => SMALL_MAX_B,
        WKind::F32 | WKind::BF16 => 4,
    };
    if b <= small_max { Path::Small } else { Path::Mma }
}

/// Tokens per tile launch: the smallest of 16 / 32 / 64 that holds `b`.
fn tile_bt(b: usize) -> usize {
    if b <= 16 {
        16
    } else if b <= 32 {
        32
    } else {
        64
    }
}

fn suffix(kind: WKind) -> &'static str {
    match kind {
        WKind::Q8_0 => "q8_0",
        WKind::Q4K => "q4_k",
        WKind::Q5K => "q5_k",
        WKind::Q6K => "q6_k",
        WKind::F32 => "f32",
        WKind::BF16 => "bf16",
    }
}

// Kernel names as static strings (no allocation on the launch path). Small kernels exist for batch widths 1, 2, 4, 8.
fn small_name(kind: WKind, bm: usize) -> &'static str {
    match (kind, bm) {
        (WKind::Q8_0, 1) => "gemm_b_small1_q8_0",
        (WKind::Q8_0, 2) => "gemm_b_small2_q8_0",
        (WKind::Q8_0, 4) => "gemm_b_small4_q8_0",
        (WKind::Q8_0, _) => "gemm_b_small8_q8_0",
        (WKind::Q4K, 1) => "gemm_b_small1_q4_k",
        (WKind::Q4K, 2) => "gemm_b_small2_q4_k",
        (WKind::Q4K, 4) => "gemm_b_small4_q4_k",
        (WKind::Q4K, _) => "gemm_b_small8_q4_k",
        (WKind::Q5K, 1) => "gemm_b_small1_q5_k",
        (WKind::Q5K, 2) => "gemm_b_small2_q5_k",
        (WKind::Q5K, 4) => "gemm_b_small4_q5_k",
        (WKind::Q5K, _) => "gemm_b_small8_q5_k",
        (WKind::Q6K, 1) => "gemm_b_small1_q6_k",
        (WKind::Q6K, 2) => "gemm_b_small2_q6_k",
        (WKind::Q6K, 4) => "gemm_b_small4_q6_k",
        (WKind::Q6K, _) => "gemm_b_small8_q6_k",
        (WKind::F32, 1) => "gemm_b_small1_f32",
        (WKind::F32, 2) => "gemm_b_small2_f32",
        (WKind::F32, 4) => "gemm_b_small4_f32",
        (WKind::F32, _) => "gemm_b_small8_f32",
        (WKind::BF16, 1) => "gemm_b_small1_bf16",
        (WKind::BF16, 2) => "gemm_b_small2_bf16",
        (WKind::BF16, 4) => "gemm_b_small4_bf16",
        (WKind::BF16, _) => "gemm_b_small8_bf16",
    }
}

fn tile_name(kind: WKind, bt: usize) -> &'static str {
    match (kind, bt) {
        (WKind::Q8_0, 16) => "gemm_b_tile16_q8_0",
        (WKind::Q8_0, 32) => "gemm_b_tile32_q8_0",
        (WKind::Q8_0, _) => "gemm_b_tile64_q8_0",
        (WKind::Q4K, 16) => "gemm_b_tile16_q4_k",
        (WKind::Q4K, 32) => "gemm_b_tile32_q4_k",
        (WKind::Q4K, _) => "gemm_b_tile64_q4_k",
        (WKind::Q5K, 16) => "gemm_b_tile16_q5_k",
        (WKind::Q5K, 32) => "gemm_b_tile32_q5_k",
        (WKind::Q5K, _) => "gemm_b_tile64_q5_k",
        (WKind::Q6K, 16) => "gemm_b_tile16_q6_k",
        (WKind::Q6K, 32) => "gemm_b_tile32_q6_k",
        (WKind::Q6K, _) => "gemm_b_tile64_q6_k",
        (WKind::F32, 16) => "gemm_b_tile16_f32",
        (WKind::F32, 32) => "gemm_b_tile32_f32",
        (WKind::F32, _) => "gemm_b_tile64_f32",
        (WKind::BF16, 16) => "gemm_b_tile16_bf16",
        (WKind::BF16, 32) => "gemm_b_tile32_bf16",
        (WKind::BF16, _) => "gemm_b_tile64_bf16",
    }
}

/// mma tile kernel names. variant: 0 = split f16 (plain), 1 = single f16, 2 = split f16 with row argmax.
fn mma_name(kind: WKind, bt: usize, variant: u8) -> &'static str {
    match (kind, bt, variant) {
        (WKind::Q8_0, 8, 0) => "gemm_b_mma8_q8_0",
        (WKind::Q8_0, 16, 0) => "gemm_b_mma16_q8_0",
        (WKind::Q8_0, 32, 0) => "gemm_b_mma32_q8_0",
        (WKind::Q8_0, _, 0) => "gemm_b_mma64_q8_0",
        (WKind::Q8_0, 8, 1) => "gemm_b_mmaf8_q8_0",
        (WKind::Q8_0, 16, 1) => "gemm_b_mmaf16_q8_0",
        (WKind::Q8_0, 32, 1) => "gemm_b_mmaf32_q8_0",
        (WKind::Q8_0, _, 1) => "gemm_b_mmaf64_q8_0",
        (WKind::Q8_0, 8, _) => "gemm_b_mmaargmax8_q8_0",
        (WKind::Q8_0, 16, _) => "gemm_b_mmaargmax16_q8_0",
        (WKind::Q8_0, 32, _) => "gemm_b_mmaargmax32_q8_0",
        (WKind::Q8_0, _, _) => "gemm_b_mmaargmax64_q8_0",
        (WKind::Q4K, 8, 0) => "gemm_b_mma8_q4_k",
        (WKind::Q4K, 16, 0) => "gemm_b_mma16_q4_k",
        (WKind::Q4K, 32, 0) => "gemm_b_mma32_q4_k",
        (WKind::Q4K, _, 0) => "gemm_b_mma64_q4_k",
        (WKind::Q4K, 8, 1) => "gemm_b_mmaf8_q4_k",
        (WKind::Q4K, 16, 1) => "gemm_b_mmaf16_q4_k",
        (WKind::Q4K, 32, 1) => "gemm_b_mmaf32_q4_k",
        (WKind::Q4K, _, 1) => "gemm_b_mmaf64_q4_k",
        (WKind::Q4K, 8, _) => "gemm_b_mmaargmax8_q4_k",
        (WKind::Q4K, 16, _) => "gemm_b_mmaargmax16_q4_k",
        (WKind::Q4K, 32, _) => "gemm_b_mmaargmax32_q4_k",
        (WKind::Q4K, _, _) => "gemm_b_mmaargmax64_q4_k",
        (WKind::Q5K, 8, 0) => "gemm_b_mma8_q5_k",
        (WKind::Q5K, 16, 0) => "gemm_b_mma16_q5_k",
        (WKind::Q5K, 32, 0) => "gemm_b_mma32_q5_k",
        (WKind::Q5K, _, 0) => "gemm_b_mma64_q5_k",
        (WKind::Q5K, 8, 1) => "gemm_b_mmaf8_q5_k",
        (WKind::Q5K, 16, 1) => "gemm_b_mmaf16_q5_k",
        (WKind::Q5K, 32, 1) => "gemm_b_mmaf32_q5_k",
        (WKind::Q5K, _, 1) => "gemm_b_mmaf64_q5_k",
        (WKind::Q5K, 8, _) => "gemm_b_mmaargmax8_q5_k",
        (WKind::Q5K, 16, _) => "gemm_b_mmaargmax16_q5_k",
        (WKind::Q5K, 32, _) => "gemm_b_mmaargmax32_q5_k",
        (WKind::Q5K, _, _) => "gemm_b_mmaargmax64_q5_k",
        (WKind::Q6K, 8, 0) => "gemm_b_mma8_q6_k",
        (WKind::Q6K, 16, 0) => "gemm_b_mma16_q6_k",
        (WKind::Q6K, 32, 0) => "gemm_b_mma32_q6_k",
        (WKind::Q6K, _, 0) => "gemm_b_mma64_q6_k",
        (WKind::Q6K, 8, 1) => "gemm_b_mmaf8_q6_k",
        (WKind::Q6K, 16, 1) => "gemm_b_mmaf16_q6_k",
        (WKind::Q6K, 32, 1) => "gemm_b_mmaf32_q6_k",
        (WKind::Q6K, _, 1) => "gemm_b_mmaf64_q6_k",
        (WKind::Q6K, 8, _) => "gemm_b_mmaargmax8_q6_k",
        (WKind::Q6K, 16, _) => "gemm_b_mmaargmax16_q6_k",
        (WKind::Q6K, 32, _) => "gemm_b_mmaargmax32_q6_k",
        (WKind::Q6K, _, _) => "gemm_b_mmaargmax64_q6_k",
        (WKind::F32, 8, 0) => "gemm_b_mma8_f32",
        (WKind::F32, 16, 0) => "gemm_b_mma16_f32",
        (WKind::F32, 32, 0) => "gemm_b_mma32_f32",
        (WKind::F32, _, 0) => "gemm_b_mma64_f32",
        (WKind::F32, 8, 1) => "gemm_b_mmaf8_f32",
        (WKind::F32, 16, 1) => "gemm_b_mmaf16_f32",
        (WKind::F32, 32, 1) => "gemm_b_mmaf32_f32",
        (WKind::F32, _, 1) => "gemm_b_mmaf64_f32",
        (WKind::F32, 8, _) => "gemm_b_mmaargmax8_f32",
        (WKind::F32, 16, _) => "gemm_b_mmaargmax16_f32",
        (WKind::F32, 32, _) => "gemm_b_mmaargmax32_f32",
        (WKind::F32, _, _) => "gemm_b_mmaargmax64_f32",
        (WKind::BF16, 8, 0) => "gemm_b_mma8_bf16",
        (WKind::BF16, 16, 0) => "gemm_b_mma16_bf16",
        (WKind::BF16, 32, 0) => "gemm_b_mma32_bf16",
        (WKind::BF16, _, 0) => "gemm_b_mma64_bf16",
        (WKind::BF16, 8, 1) => "gemm_b_mmaf8_bf16",
        (WKind::BF16, 16, 1) => "gemm_b_mmaf16_bf16",
        (WKind::BF16, 32, 1) => "gemm_b_mmaf32_bf16",
        (WKind::BF16, _, 1) => "gemm_b_mmaf64_bf16",
        (WKind::BF16, 8, _) => "gemm_b_mmaargmax8_bf16",
        (WKind::BF16, 16, _) => "gemm_b_mmaargmax16_bf16",
        (WKind::BF16, 32, _) => "gemm_b_mmaargmax32_bf16",
        (WKind::BF16, _, _) => "gemm_b_mmaargmax64_bf16",
    }
}

/// mma tile width: 8 / 16 / 32 / 64 tokens (smallest that holds b).
fn mma_bt(b: usize) -> usize {
    if b <= 8 { 8 } else if b <= 16 { 16 } else if b <= 32 { 32 } else { 64 }
}

fn argmax_name(kind: WKind, bt: usize) -> &'static str {
    match (kind, bt) {
        (WKind::Q8_0, 16) => "gemm_b_argmax16_q8_0",
        (WKind::Q8_0, 32) => "gemm_b_argmax32_q8_0",
        (WKind::Q8_0, _) => "gemm_b_argmax64_q8_0",
        (WKind::Q4K, 16) => "gemm_b_argmax16_q4_k",
        (WKind::Q4K, 32) => "gemm_b_argmax32_q4_k",
        (WKind::Q4K, _) => "gemm_b_argmax64_q4_k",
        (WKind::Q5K, 16) => "gemm_b_argmax16_q5_k",
        (WKind::Q5K, 32) => "gemm_b_argmax32_q5_k",
        (WKind::Q5K, _) => "gemm_b_argmax64_q5_k",
        (WKind::Q6K, 16) => "gemm_b_argmax16_q6_k",
        (WKind::Q6K, 32) => "gemm_b_argmax32_q6_k",
        (WKind::Q6K, _) => "gemm_b_argmax64_q6_k",
        (WKind::F32, 16) => "gemm_b_argmax16_f32",
        (WKind::F32, 32) => "gemm_b_argmax32_f32",
        (WKind::F32, _) => "gemm_b_argmax64_f32",
        (WKind::BF16, 16) => "gemm_b_argmax16_bf16",
        (WKind::BF16, 32) => "gemm_b_argmax32_bf16",
        (WKind::BF16, _) => "gemm_b_argmax64_bf16",
    }
}

fn check_shape(kind: WKind, rows: usize, k: usize, b: usize) -> Result<(), String> {
    check_shape_ks(kind, rows, k, b, 1)
}

/// As `check_shape`, for a K split into `ks` parts (each part must keep the block granularity).
fn check_shape_ks(kind: WKind, rows: usize, k: usize, b: usize, ks: usize) -> Result<(), String> {
    if b == 0 || b > MAX_BATCH {
        return Err(format!("gemm_b batch {b} outside 1..={MAX_BATCH}"));
    }
    if rows == 0 || ks == 0 {
        return Err("gemm_b with zero rows or zero splits".into());
    }
    let kq = matches!(kind, WKind::Q4K | WKind::Q5K | WKind::Q6K);
    let gran = if kq { 256 } else { 64 };
    if k % (gran * ks) != 0 {
        return Err(format!("gemm_b K={k} with {ks} splits: parts must be multiples of {gran} for {kind:?}"));
    }
    Ok(())
}

/// Y[b * rows + r] = sum_k X[b * k + j] * dequant(W[r][j]) for b in 0..batch, r in 0..rows, on the path `pick(kind, batch)`.
/// `w`: `rows` consecutive GGUF rows of `k` values (F32 / BF16 rows as in gemv.rs); `x`: batch * k f32; `y`: batch * rows f32.
pub fn gemm_b(gpu: &Gpu, kind: WKind, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, rows: usize, k: usize,
              batch: usize, s: &Stream) -> Result<(), String> {
    gemm_b_path(gpu, pick(kind, batch), kind, w, x, y, rows, k, batch, s)
}

/// As `gemm_b`, on an explicit path (used by the benchmark and the tests). No split-K, no scratch.
#[allow(clippy::too_many_arguments)]
pub fn gemm_b_path(gpu: &Gpu, path: Path, kind: WKind, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, rows: usize,
                   k: usize, batch: usize, s: &Stream) -> Result<(), String> {
    gemm_b_split(gpu, path, kind, w, x, y, 0, rows, k, batch, 1, s)
}

/// Full form: `ks` splits of K (mma paths only; ks > 1 needs `scratch` of `split_scratch_bytes(rows, batch, ks)` bytes).
#[allow(clippy::too_many_arguments)]
pub fn gemm_b_split(gpu: &Gpu, path: Path, kind: WKind, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, scratch: CUdeviceptr,
                    rows: usize, k: usize, batch: usize, ks: usize, s: &Stream) -> Result<(), String> {
    check_shape_ks(kind, rows, k, batch, ks)?;
    let args = [Arg::Ptr(w), Arg::Ptr(x), Arg::Ptr(y), Arg::I32(rows as i32), Arg::I32(k as i32), Arg::I32(batch as i32)];
    match path {
        Path::Small => {
            if ks != 1 { return Err("small path takes no split-K".into()); }
            if batch > SMALL_MAX_B {
                return Err(format!("small path takes B <= {SMALL_MAX_B}, got {batch}"));
            }
            let bm = batch.next_power_of_two();
            gpu.launch("gemm_b", small_name(kind, bm), [rows.div_ceil(8) as u32, 1, 1], [256, 1, 1], 0, s, &args)
        }
        Path::Tile => {
            if ks != 1 { return Err("tile path takes no split-K".into()); }
            let bt = tile_bt(batch);
            gpu.launch("gemm_b", tile_name(kind, bt), [rows.div_ceil(64) as u32, 1, 1], [256, 1, 1], 0, s, &args)
        }
        Path::Mma | Path::MmaF16 => {
            // The v2 mma kernels stage 256-value superblocks: Q8_0 needs each K part to be a multiple of 256.
            if kind == WKind::Q8_0 && (k / ks) % 256 != 0 {
                return Err(format!("gemm_b mma path: Q8_0 needs K / splits multiple of 256, got K={k} splits={ks}"));
            }
            let variant = if path == Path::Mma { 0 } else { 1 };
            let bt = mma_bt(batch);
            let grid = [rows.div_ceil(64) as u32, 1, ks as u32];
            if ks == 1 {
                return gpu.launch("gemm_b", mma_name(kind, bt, variant), grid, [128, 1, 1], 0, s, &args);
            }
            let need = split_scratch_bytes(rows, batch, ks);
            if scratch == 0 || need == 0 {
                return Err("split-K needs scratch".into());
            }
            gpu.launch("gemm_b", mma_name(kind, bt, variant), grid, [128, 1, 1], 0, s,
                       &[Arg::Ptr(w), Arg::Ptr(x), Arg::Ptr(scratch), Arg::I32(rows as i32), Arg::I32(k as i32),
                         Arg::I32(batch as i32)])?;
            let n = batch * rows;
            gpu.launch("gemm_b", "gemm_b_splitk_reduce", [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
                       &[Arg::Ptr(scratch), Arg::Ptr(y), Arg::I32(n as i32), Arg::I32(ks as i32)])
        }
    }
}

/// Partial-output scratch of a split-K launch: ks * batch * rows f32. Zero for ks == 1.
pub fn split_scratch_bytes(rows: usize, batch: usize, ks: usize) -> usize {
    if ks <= 1 { 0 } else { ks * batch * rows * 4 }
}

/// Scratch needed by `lm_head_argmax`: the logits of the small path (batch * rows f32) followed by the per-block
/// partials of the tile path (batch * ceil(rows / 64) * 8 bytes).
pub fn argmax_scratch_bytes(rows: usize, batch: usize) -> usize {
    batch * rows * 4 + batch * rows.div_ceil(64) * 8
}

/// Top-1 row per token: ids[t] (i32, device) = argmax_r sum_k X[t][k] * W[r][k]. Ties go to the lowest index.
/// batch <= 8: the small GEMV path writes the logits into `scratch`, then a row-wise argmax reduces them.
/// batch > 8: the mma tile (split f16 operands) reduces each 64-row block on the fly; logits are never written.
/// `scratch` holds `argmax_scratch_bytes(rows, batch)` bytes.
#[allow(clippy::too_many_arguments)]
pub fn lm_head_argmax(gpu: &Gpu, kind: WKind, w: CUdeviceptr, x: CUdeviceptr, ids: CUdeviceptr, scratch: CUdeviceptr,
                      rows: usize, k: usize, batch: usize, s: &Stream) -> Result<(), String> {
    check_shape(kind, rows, k, batch)?;
    if batch <= SMALL_MAX_B {
        let logits = scratch;
        gemm_b_path(gpu, Path::Small, kind, w, x, logits, rows, k, batch, s)?;
        return gpu.launch("gemm_b", "gemm_b_rows_argmax", [batch as u32, 1, 1], [256, 1, 1], 0, s,
                          &[Arg::Ptr(logits), Arg::I32(rows as i32), Arg::Ptr(ids)]);
    }
    if kind == WKind::Q8_0 && k % 256 != 0 {
        return Err(format!("lm_head_argmax mma path: Q8_0 needs K multiple of 256, got {k}"));
    }
    let nblk = rows.div_ceil(64);
    let pval = scratch;
    let pidx = scratch + (batch * rows * 4) as CUdeviceptr;
    let bt = mma_bt(batch);
    gpu.launch("gemm_b", mma_name(kind, bt, 2), [nblk as u32, 1, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(w), Arg::Ptr(x), Arg::Ptr(pval), Arg::Ptr(pidx), Arg::I32(rows as i32), Arg::I32(k as i32),
                 Arg::I32(batch as i32)])?;
    gpu.launch("gemm_b", "gemm_b_argmax_final", [batch as u32, 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(pval), Arg::Ptr(pidx), Arg::I32(nblk as i32), Arg::Ptr(ids)])
}

/// Name of the kind for diagnostics.
pub fn kind_name(kind: WKind) -> &'static str {
    suffix(kind)
}

/// Summation variant of the split-K small path (kernels/cuda/gemm_b.cu, "split-K small path"). The partials are the same
/// in all three; only the second stage differs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkVariant {
    /// gemm_b_sksmall (grid = row groups x ks) then gemm_b_splitk_reduce.
    TwoStage,
    /// gemm_b_sksmall with this many blocks, each looping over (row group, part) items; then gemm_b_splitk_reduce.
    Persistent(u32),
    /// gemm_b_skdone: per-row atomic counter; the last part to finish sums the partials and resets the counter.
    LastBlock,
}

/// Static kernel names of the split-K small path (done = gemm_b_skdone, else gemm_b_sksmall).
fn sk_small_name(kind: WKind, bm: usize, done: bool) -> &'static str {
    match (kind, bm, done) {
        (WKind::Q8_0, 1, false) => "gemm_b_sksmall1_q8_0",
        (WKind::Q8_0, 2, false) => "gemm_b_sksmall2_q8_0",
        (WKind::Q8_0, 4, false) => "gemm_b_sksmall4_q8_0",
        (WKind::Q8_0, _, false) => "gemm_b_sksmall8_q8_0",
        (WKind::Q8_0, 1, true) => "gemm_b_skdone1_q8_0",
        (WKind::Q8_0, 2, true) => "gemm_b_skdone2_q8_0",
        (WKind::Q8_0, 4, true) => "gemm_b_skdone4_q8_0",
        (WKind::Q8_0, _, true) => "gemm_b_skdone8_q8_0",
        (WKind::Q4K, 1, false) => "gemm_b_sksmall1_q4_k",
        (WKind::Q4K, 2, false) => "gemm_b_sksmall2_q4_k",
        (WKind::Q4K, 4, false) => "gemm_b_sksmall4_q4_k",
        (WKind::Q4K, _, false) => "gemm_b_sksmall8_q4_k",
        (WKind::Q4K, 1, true) => "gemm_b_skdone1_q4_k",
        (WKind::Q4K, 2, true) => "gemm_b_skdone2_q4_k",
        (WKind::Q4K, 4, true) => "gemm_b_skdone4_q4_k",
        (WKind::Q4K, _, true) => "gemm_b_skdone8_q4_k",
        (WKind::Q5K, 1, false) => "gemm_b_sksmall1_q5_k",
        (WKind::Q5K, 2, false) => "gemm_b_sksmall2_q5_k",
        (WKind::Q5K, 4, false) => "gemm_b_sksmall4_q5_k",
        (WKind::Q5K, _, false) => "gemm_b_sksmall8_q5_k",
        (WKind::Q5K, 1, true) => "gemm_b_skdone1_q5_k",
        (WKind::Q5K, 2, true) => "gemm_b_skdone2_q5_k",
        (WKind::Q5K, 4, true) => "gemm_b_skdone4_q5_k",
        (WKind::Q5K, _, true) => "gemm_b_skdone8_q5_k",
        (WKind::Q6K, 1, false) => "gemm_b_sksmall1_q6_k",
        (WKind::Q6K, 2, false) => "gemm_b_sksmall2_q6_k",
        (WKind::Q6K, 4, false) => "gemm_b_sksmall4_q6_k",
        (WKind::Q6K, _, false) => "gemm_b_sksmall8_q6_k",
        (WKind::Q6K, 1, true) => "gemm_b_skdone1_q6_k",
        (WKind::Q6K, 2, true) => "gemm_b_skdone2_q6_k",
        (WKind::Q6K, 4, true) => "gemm_b_skdone4_q6_k",
        (WKind::Q6K, _, true) => "gemm_b_skdone8_q6_k",
        _ => unreachable!("split-K small path: quantized kinds only"),
    }
}

/// Split-K on the small path (B <= 8, Q8_0 / Q4_K / Q5_K / Q6_K): Y[b][r] = sum_k X[b][k] W[r][k], with K in `ks` parts.
/// `part`: ks * batch * rows f32 (`splitk::part_bytes`); `cnt`: rows u32 counters (LastBlock only; zero at open).
/// Each part is a whole number of blocks (32 values for Q8_0, 256 for the K-quants). Launches allocate nothing.
#[allow(clippy::too_many_arguments)]
pub fn gemm_b_small_splitk(gpu: &Gpu, v: SkVariant, kind: WKind, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr,
                           part: CUdeviceptr, cnt: CUdeviceptr, rows: usize, k: usize, batch: usize, ks: usize,
                           s: &Stream) -> Result<(), String> {
    if matches!(kind, WKind::F32 | WKind::BF16) {
        return Err(format!("split-K small path: {kind:?} is not split"));
    }
    if batch == 0 || batch > SMALL_MAX_B {
        return Err(format!("split-K small path takes B <= {SMALL_MAX_B}, got {batch}"));
    }
    if ks < 2 {
        return Err("split-K small path needs ks >= 2 (use gemm_b_path for ks = 1)".into());
    }
    check_shape_ks(kind, rows, k, batch, ks)?;
    if part == 0 {
        return Err("split-K small path needs partial scratch".into());
    }
    let bm = batch.next_power_of_two();
    let ngrp = rows.div_ceil(8);
    let nitems = ngrp * ks;
    let n = batch * rows;
    match v {
        SkVariant::TwoStage | SkVariant::Persistent(_) => {
            let grid = match v {
                SkVariant::Persistent(g) => (g.max(1) as usize).min(nitems),
                _ => nitems,
            };
            gpu.launch("gemm_b", sk_small_name(kind, bm, false), [grid as u32, 1, 1], [256, 1, 1], 0, s, &[
                Arg::Ptr(w), Arg::Ptr(x), Arg::Ptr(part), Arg::I32(rows as i32), Arg::I32(k as i32), Arg::I32(batch as i32),
                Arg::I32(ks as i32), Arg::I32(ngrp as i32), Arg::I32(nitems as i32)])?;
            gpu.launch("gemm_b", "gemm_b_splitk_reduce", [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
                       &[Arg::Ptr(part), Arg::Ptr(y), Arg::I32(n as i32), Arg::I32(ks as i32)])
        }
        SkVariant::LastBlock => {
            if cnt == 0 {
                return Err("split-K last-block variant needs the row counters".into());
            }
            gpu.launch("gemm_b", sk_small_name(kind, bm, true), [ngrp as u32, ks as u32, 1], [256, 1, 1], 0, s, &[
                Arg::Ptr(w), Arg::Ptr(x), Arg::Ptr(part), Arg::Ptr(y), Arg::Ptr(cnt), Arg::I32(rows as i32),
                Arg::I32(k as i32), Arg::I32(batch as i32), Arg::I32(ks as i32)])
        }
    }
}

/// Dense GEMM with the measured split-K plan (`splitk::choose`). `sc` is the scratch allocated once at open; the call fails
/// if it does not cover (rows, batch, plan.ks). ks = 1 is exactly `gemm_b`. Launches allocate nothing.
#[allow(clippy::too_many_arguments)]
pub fn gemm_b_auto(gpu: &Gpu, sc: &crate::splitk::Scratch, kind: WKind, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr,
                   rows: usize, k: usize, batch: usize, s: &Stream) -> Result<(), String> {
    use crate::splitk::{choose, Variant};
    let plan = choose(kind, rows, k, batch, 0);
    if plan.ks == 1 {
        return gemm_b(gpu, kind, w, x, y, rows, k, batch, s);
    }
    if rows > sc.max_rows || batch > sc.max_b || plan.ks > sc.max_ks {
        return Err(format!("gemm_b_auto: scratch ({} rows, {} batch, {} parts) too small for {rows}x{batch}x{}", sc.max_rows, sc.max_b, sc.max_ks, plan.ks));
    }
    if batch <= SMALL_MAX_B {
        let v = match plan.variant {
            Variant::LastBlock => SkVariant::LastBlock,
            Variant::Persistent => SkVariant::Persistent((crate::splitk::sm_count(gpu)? * 4).max(1)),
            _ => SkVariant::TwoStage,
        };
        gemm_b_small_splitk(gpu, v, kind, w, x, y, sc.part(), sc.cnt(), rows, k, batch, plan.ks, s)
    } else {
        gemm_b_split(gpu, Path::Mma, kind, w, x, y, sc.part(), rows, k, batch, plan.ks, s)
    }
}
