//! Batched decode (T = 1) of the linear attention block (gated delta net) for B sequences in two launches per call,
//! independent of B. Kernels: kernels/cuda/linattn_b.cu (module "linattn_b").
//!
//! Split: the projections are not done here. The caller's batched GEMM writes `qkvz` [B x 12288] (qkv 8192 | z 4096)
//! and `ba` [B x 64] (beta 32 | alpha 32). `decode_batch` runs conv + state shift, then L2 + gated delta + gated norm,
//! and leaves `gated` [B x 4096] in `LinearBatchScratch`. The output projection (ssm_out, `LinearWeightsGpu::out`) is
//! applied by the caller's batched GEMM to `gated`.
//!
//! Per sequence the arithmetic is that of linattn.cu (decode), so each output row equals `linattn::decode` bitwise.
//! Sequence state is addressed through device pointer tables: `conv_tbl` and `rec_tbl` are u64 arrays of length B
//! (device memory, one entry per sequence) holding the conv state [8192][3] f32 and the recurrent state
//! [32][128][128] f32 of that sequence for this layer, in the layout of `linattn::LinearStateGpu`.
//! No allocation and no host synchronisation happen in `decode_batch`.
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_model::linear_attention::LinearDims;

use crate::linattn::LinearWeightsGpu;

const N_V: usize = 32;
const CONV_CH: usize = 8192;
const VALUE_DIM: usize = 4096;
const HEAD_DIM: usize = 128;

/// Per-call intermediates for up to `max_b` sequences. Allocate once and reuse.
pub struct LinearBatchScratch {
    pub max_b: usize,
    cv: DeviceBuf,
    gated: DeviceBuf,
}

impl LinearBatchScratch {
    pub fn new(gpu: &Gpu, max_b: usize) -> Result<Self, String> {
        assert!(max_b >= 1);
        Ok(Self { max_b, cv: gpu.alloc(max_b * CONV_CH * 4)?, gated: gpu.alloc(max_b * VALUE_DIM * 4)? })
    }

    /// Device pointer of gated [B x 4096] f32 (valid for the first B rows after `decode_batch`).
    pub fn gated_ptr(&self) -> CUdeviceptr {
        self.gated.ptr
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        gpu.free(self.cv)?;
        gpu.free(self.gated)
    }
}

fn check_dims(d: &LinearDims) {
    assert_eq!(d.d_model, 2048);
    assert_eq!(d.n_k_heads, 16);
    assert_eq!(d.n_v_heads, N_V);
    assert_eq!(d.head_dim, HEAD_DIM);
    assert_eq!(d.conv_kernel, 4);
}

/// One decode step of the linear attention core for `b` sequences, one token each.
/// - `qkvz`: device f32 [b x 12288] projections (qkv | z) of this step's tokens.
/// - `ba`: device f32 [b x 64] (beta_raw | alpha) of this step's tokens.
/// - `conv_tbl`, `rec_tbl`: device u64 [b] pointer tables to each sequence's conv and recurrent state (updated in place).
/// - Output: `sc.gated_ptr()` holds [b x 4096] f32, the input of ssm_out.
/// Exactly 2 kernel launches for any `b`.
#[allow(clippy::too_many_arguments)]
pub fn decode_batch(gpu: &Gpu, s: &Stream, d: &LinearDims, w: &LinearWeightsGpu, sc: &mut LinearBatchScratch,
                    b: usize, qkvz: CUdeviceptr, ba: CUdeviceptr, conv_tbl: CUdeviceptr,
                    rec_tbl: CUdeviceptr) -> Result<(), String> {
    check_dims(d);
    assert!(b >= 1 && b <= sc.max_b, "b = {b} exceeds scratch capacity {}", sc.max_b);
    let bi = b as i32;

    // conv (reads and shifts each sequence's conv state) + silu
    let n = b * CONV_CH;
    gpu.launch("linattn_b", "linattn_b_conv", [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(qkvz), Arg::Ptr(conv_tbl), Arg::Ptr(w.conv_w.ptr()), Arg::Ptr(sc.cv.ptr), Arg::I32(bi)])?;

    // gates, L2 of q/k, gated delta rule and gated rmsnorm; one block per (value head, sequence)
    gpu.launch("linattn_b", "linattn_b_delta", [N_V as u32, b as u32, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(sc.cv.ptr), Arg::Ptr(qkvz), Arg::Ptr(ba), Arg::Ptr(w.dt_bias.ptr()), Arg::Ptr(w.a.ptr()),
                 Arg::Ptr(w.norm.ptr()), Arg::Ptr(rec_tbl), Arg::Ptr(sc.gated.ptr), Arg::F32(d.eps)])
}
