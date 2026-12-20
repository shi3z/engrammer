//! Batched decode (T = 1) of the linear attention block (gated delta net) for B sequences in two launches per call,
//! independent of B. Kernels: kernels/cuda/linattn_b.cu (module "linattn_b").
//!
//! Split: the projections are not done here. The caller's batched GEMM writes `qkvz` [B x 12288] (qkv 8192 | z 4096)
//! and `ba` [B x 64] (beta 32 | alpha 32). `decode_batch` is one launch (kernel `linattn_b_fused`): conv + state shift,
//! gates, L2, gated delta rule and gated rmsnorm; it leaves `gated` [B x 4096] in `LinearBatchScratch`.
//! `decode_batch_reference` is the earlier two-launch core, kept as the baseline for tests and benches. The output projection (ssm_out, `LinearWeightsGpu::out`) is
//! applied by the caller's batched GEMM to `gated`.
//!
//! Per sequence the arithmetic is that of linattn.cu (decode): the conv output is bitwise equal (measured); q/k norms
//! and gates use the same formulas and reduction order; the state dot products reduce in a different order (relative
//! difference about 1e-7, see tests/linattn_g1_gpu.rs).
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

    /// Device pointer of the conv output cv [B x 8192] f32 (reference path only).
    pub fn cv_ptr(&self) -> CUdeviceptr {
        self.cv.ptr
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

/// Reference batched core (2 launches: conv, then gates/L2/delta/gated norm with one block per (sequence, value head)).
/// Kept as the baseline of the fused kernel; same arguments and output as `decode_batch`.
#[allow(clippy::too_many_arguments)]
pub fn decode_batch_reference(gpu: &Gpu, s: &Stream, d: &LinearDims, w: &LinearWeightsGpu, sc: &mut LinearBatchScratch,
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

/// One decode step of the linear attention core for `b` sequences, one token each (see module doc). One launch.
#[allow(clippy::too_many_arguments)]
pub fn decode_batch(gpu: &Gpu, s: &Stream, d: &LinearDims, w: &LinearWeightsGpu, sc: &mut LinearBatchScratch,
                    b: usize, qkvz: CUdeviceptr, ba: CUdeviceptr, conv_tbl: CUdeviceptr,
                    rec_tbl: CUdeviceptr) -> Result<(), String> {
    check_dims(d);
    assert!(b >= 1 && b <= sc.max_b, "b = {b} exceeds scratch capacity {}", sc.max_b);
    // one block per (key head, sequence) runs conv, gates, L2, the gated delta rule of value heads kh and kh+16, and
    // the gated rmsnorm; 16 x b blocks of 512 threads
    gpu.launch("linattn_b", "linattn_b_fused", [16, b as u32, 1], [512, 1, 1], 0, s,
               &[Arg::Ptr(conv_tbl), Arg::Ptr(rec_tbl), Arg::Ptr(qkvz), Arg::Ptr(ba), Arg::Ptr(w.conv_w.ptr()),
                 Arg::Ptr(w.dt_bias.ptr()), Arg::Ptr(w.a.ptr()), Arg::Ptr(w.norm.ptr()), Arg::Ptr(sc.gated.ptr),
                 Arg::F32(d.eps)])
}
