//! Prefill GEMM: Y[T][rows] = X[T][K] * W^T for quantized W (Q8_0, Q4_K, Q5_K, Q6_K), reading each weight row once
//! per tile of 32 tokens instead of once per token. Kernels: kernels/cuda/prefill.cu (module "prefill").
//! Activations are f32 (no quantisation of X); accumulation is f32.
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_model::linear_attention::LinearDims;

use crate::gemv::WKind;
use crate::linattn::{LinearStateGpu, LinearWeightsGpu};

/// Tokens per block (must match PF_BT in prefill.cu).
pub const TOKENS_PER_TILE: usize = 32;
/// Weight rows per block (must match PF_BR in prefill.cu).
pub const ROWS_PER_TILE: usize = 64;

/// Y[t * rows + r] = sum_k X[t * k + j] * W[r][j] for t in 0..t_count, r in 0..rows.
///
/// `w` is a device pointer to `rows` consecutive GGUF-format rows of `k` weights; `x` holds t_count * k f32 (token-major);
/// `y` receives t_count * rows f32. Queues one launch on `s`; no synchronisation.
/// Requires rows % 64 == 0, k % 128 == 0 for every kind, and k % 256 == 0 for the K-quants.
pub fn gemm(gpu: &Gpu, kind: WKind, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, rows: usize, k: usize,
            t_count: usize, s: &Stream) -> Result<(), String> {
    let func = match kind {
        WKind::Q8_0 => "prefill_gemm_q8_0",
        WKind::Q4K => "prefill_gemm_q4_k",
        WKind::Q5K => "prefill_gemm_q5_k",
        WKind::Q6K => "prefill_gemm_q6_k",
        WKind::F32 | WKind::BF16 => return Err(format!("prefill gemm has no kernel for {kind:?}")),
    };
    if rows % ROWS_PER_TILE != 0 || k % 128 != 0 || (!matches!(kind, WKind::Q8_0) && k % 256 != 0) {
        return Err(format!("prefill gemm shape rows={rows} k={k} not supported for {kind:?}"));
    }
    if t_count == 0 {
        return Ok(());
    }
    let grid = [(rows / ROWS_PER_TILE) as u32, t_count.div_ceil(TOKENS_PER_TILE) as u32, 1];
    gpu.launch("prefill", func, grid, [256, 1, 1], 0, s,
               &[Arg::Ptr(w), Arg::Ptr(x), Arg::Ptr(y), Arg::I32(rows as i32), Arg::I32(k as i32), Arg::I32(t_count as i32)])
}

// ---------------------------------------------------------------------------------------------------------------
// Linear-attention block with the GEMM projections. Same kernels and state as crates/gpu/src/linattn.rs (module
// "linattn"); only the three per-token GEMV loops are replaced by one `gemm` call each.

const D_MODEL: usize = 2048;
const QKVZ_ROWS: usize = 12288;
const BA_ROWS: usize = 64;
const N_V: usize = 32;
const CONV_CH: usize = 8192;
const VALUE_DIM: usize = 4096;

/// Per-token intermediates of the linear-attention block, for up to `max_t` tokens. Same layout as linattn::LinearScratch.
pub struct LinearPrefillScratch {
    pub max_t: usize,
    pub qkvz: DeviceBuf,
    pub ba: DeviceBuf,
    pub beta: DeviceBuf,
    pub decay: DeviceBuf,
    pub cv: DeviceBuf,
    pub gated: DeviceBuf,
}

impl LinearPrefillScratch {
    pub fn new(gpu: &Gpu, max_t: usize) -> Result<Self, String> {
        Ok(Self {
            max_t,
            qkvz: gpu.alloc(max_t * QKVZ_ROWS * 4)?,
            ba: gpu.alloc(max_t * BA_ROWS * 4)?,
            beta: gpu.alloc(max_t * N_V * 4)?,
            decay: gpu.alloc(max_t * N_V * 4)?,
            cv: gpu.alloc(max_t * CONV_CH * 4)?,
            gated: gpu.alloc(max_t * VALUE_DIM * 4)?,
        })
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        for b in [self.qkvz, self.ba, self.beta, self.decay, self.cv, self.gated] {
            gpu.free(b)?;
        }
        Ok(())
    }
}

/// Sequential gated delta rule over `t` tokens (one block per value head). Reads `sc.cv`, `sc.decay`, `sc.beta`, `sc.qkvz`
/// (z part) and writes `sc.gated`; updates `st.recurrent`. Launch only, no synchronisation.
pub fn delta_rule_sequential(gpu: &Gpu, s: &Stream, d: &LinearDims, w: &LinearWeightsGpu, st: &mut LinearStateGpu,
                             sc: &LinearPrefillScratch, t: usize) -> Result<(), String> {
    assert!(t >= 1 && t <= sc.max_t);
    gpu.launch("linattn", "linattn_delta", [N_V as u32, 1, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(sc.cv.ptr), Arg::Ptr(sc.decay.ptr), Arg::Ptr(sc.beta.ptr), Arg::Ptr(st.recurrent.ptr),
                 Arg::Ptr(sc.qkvz.ptr), Arg::Ptr(w.norm.ptr()), Arg::Ptr(sc.gated.ptr), Arg::F32(d.eps),
                 Arg::I32(t as i32)])
}

/// Linear-attention block over `t` tokens: x [t][2048] f32 -> y [t][2048] f32 (before the residual), state updated.
/// Projections use the tiled GEMM; the rest is the linattn.cu pipeline.
#[allow(clippy::too_many_arguments)]
pub fn linattn_block(gpu: &Gpu, s: &Stream, d: &LinearDims, w: &LinearWeightsGpu, st: &mut LinearStateGpu,
                     sc: &LinearPrefillScratch, x: CUdeviceptr, y: CUdeviceptr, t: usize) -> Result<(), String> {
    assert!(t >= 1 && t <= sc.max_t, "t = {t} exceeds scratch capacity {}", sc.max_t);
    assert_eq!(d.d_model, D_MODEL);
    let tu = t as u32;
    gemm(gpu, w.qkvz.wkind().unwrap(), w.qkvz.ptr(), x, sc.qkvz.ptr, QKVZ_ROWS, D_MODEL, t, s)?;
    gemm(gpu, w.ba.wkind().unwrap(), w.ba.ptr(), x, sc.ba.ptr, BA_ROWS, D_MODEL, t, s)?;

    let n = t * N_V;
    gpu.launch("linattn", "linattn_gates", [(n as u32).div_ceil(128), 1, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(sc.ba.ptr), Arg::Ptr(w.dt_bias.ptr()), Arg::Ptr(w.a.ptr()), Arg::Ptr(sc.beta.ptr),
                 Arg::Ptr(sc.decay.ptr), Arg::I32(tu as i32)])?;
    let n = t * CONV_CH;
    gpu.launch("linattn", "linattn_conv", [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(sc.qkvz.ptr), Arg::Ptr(st.conv.ptr), Arg::Ptr(w.conv_w.ptr()), Arg::Ptr(sc.cv.ptr),
                 Arg::I32(tu as i32)])?;
    gpu.launch("linattn", "linattn_conv_state", [(CONV_CH as u32).div_ceil(128), 1, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(sc.qkvz.ptr), Arg::Ptr(st.conv.ptr), Arg::I32(tu as i32)])?;
    gpu.launch("linattn", "linattn_l2", [tu, 32, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(sc.cv.ptr), Arg::F32(d.eps), Arg::I32(tu as i32)])?;
    delta_rule_sequential(gpu, s, d, w, st, sc, t)?;
    gemm(gpu, w.out.wkind().unwrap(), w.out.ptr(), sc.gated.ptr, y, D_MODEL, VALUE_DIM, t, s)
}
