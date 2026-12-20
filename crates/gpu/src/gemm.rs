//! Grouped per-expert GEMM launches for the routed MoE block (kernels in kernels/cuda/gemm.cu, loaded with the
//! `moe` module). Used by `moe::moe_forward_grouped`; see the kernel file for the pipeline and precision notes.
//!
//! Layout conventions: pairs p = token * n_used + slot. `ids`/`list` are i32, scales f32, activations f16 (`u16` bits
//! of `__half`) with one f32 scale per row. Expert weights are GGUF block layouts; `kind` is the block format
//! (Q4K, Q5K or Q6K), `eb` the byte stride between experts.
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::CUdeviceptr;

use crate::gemv::WKind;

/// Output rows per block of the grouped GEMM kernels (2 warps x m16, 64 threads).
pub const ROWS_PER_BLOCK: usize = 32;
/// Largest number of (token, slot) pairs the build kernel handles (T <= 64 with 8 experts per token).
pub const MAX_PAIRS: usize = 512;

fn kind_code(k: WKind) -> Result<i32, String> {
    match k {
        WKind::Q4K => Ok(0),
        WKind::Q5K => Ok(1),
        WKind::Q6K => Ok(2),
        other => Err(format!("grouped gemm: unsupported kind {other:?}")),
    }
}

/// Expert groups from the top-8 ids: counts[256], offs[257] (exclusive prefix, offs[256] = np), list[np].
pub fn build_groups(gpu: &Gpu, ids: CUdeviceptr, np: usize, counts: CUdeviceptr, offs: CUdeviceptr, list: CUdeviceptr,
                    s: &Stream) -> Result<(), String> {
    if np > MAX_PAIRS {
        return Err(format!("grouped gemm: {np} pairs > {MAX_PAIRS}"));
    }
    gpu.launch("moe", "moe_gq_build", [1, 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(ids), Arg::I32(np as i32), Arg::Ptr(counts), Arg::Ptr(offs), Arg::Ptr(list)])
}

/// Per-row f16 quantisation of `rows` rows of `k` f32 values: dst[r] = src[r] / scl[r], scl[r] = max |src[r]|.
pub fn quant_rows(gpu: &Gpu, src: CUdeviceptr, dst: CUdeviceptr, scl: CUdeviceptr, rows: usize, k: usize, s: &Stream)
    -> Result<(), String> {
    gpu.launch("moe", "moe_gq_quant", [rows as u32, 1, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(src), Arg::Ptr(dst), Arg::Ptr(scl), Arg::I32(k as i32)])
}

/// hid[p, r] = silu(gate_e[r] . x) * (up_e[r] . x) for every pair p, with x = xh row p / 8 (scaled by xs[p / 8]).
/// `ff` output rows, `d` = K (n_embd). `ff` must be a multiple of 32, `d` a multiple of 256.
#[allow(clippy::too_many_arguments)]
pub fn gate_up(gpu: &Gpu, wg: CUdeviceptr, kg: WKind, ebg: u64, wu: CUdeviceptr, ku: WKind, ebu: u64, xh: CUdeviceptr,
               xs: CUdeviceptr, counts: CUdeviceptr, offs: CUdeviceptr, list: CUdeviceptr, ff: usize, d: usize,
               hid: CUdeviceptr, s: &Stream) -> Result<(), String> {
    if ff % ROWS_PER_BLOCK != 0 || d % 256 != 0 {
        return Err(format!("grouped gate_up: ff {ff} must be a multiple of 32 and d {d} of 256"));
    }
    gpu.launch("moe", "moe_gq_gateup", [(ff / ROWS_PER_BLOCK) as u32, 256, 1], [64, 1, 1], 0, s,
               &[Arg::Ptr(wg), Arg::I32(kind_code(kg)?), Arg::U64(ebg), Arg::Ptr(wu), Arg::I32(kind_code(ku)?),
                 Arg::U64(ebu), Arg::Ptr(xh), Arg::Ptr(xs), Arg::Ptr(counts), Arg::Ptr(offs), Arg::Ptr(list),
                 Arg::I32(ff as i32), Arg::I32(d as i32), Arg::Ptr(hid)])
}

/// down[p, r] = down_e[r] . (hq[p] * hs[p]) for every pair p. `d` output rows (multiple of 32), `ff` = K (multiple of 256).
#[allow(clippy::too_many_arguments)]
pub fn down(gpu: &Gpu, wd: CUdeviceptr, kd: WKind, ebd: u64, hq: CUdeviceptr, hs: CUdeviceptr, counts: CUdeviceptr,
            offs: CUdeviceptr, list: CUdeviceptr, d: usize, ff: usize, out: CUdeviceptr, s: &Stream) -> Result<(), String> {
    if d % ROWS_PER_BLOCK != 0 || ff % 256 != 0 {
        return Err(format!("grouped down: d {d} must be a multiple of 32 and ff {ff} of 256"));
    }
    gpu.launch("moe", "moe_gq_down", [(d / ROWS_PER_BLOCK) as u32, 256, 1], [64, 1, 1], 0, s,
               &[Arg::Ptr(wd), Arg::I32(kind_code(kd)?), Arg::U64(ebd), Arg::Ptr(hq), Arg::Ptr(hs), Arg::Ptr(counts),
                 Arg::Ptr(offs), Arg::Ptr(list), Arg::I32(d as i32), Arg::I32(ff as i32), Arg::Ptr(out)])
}
