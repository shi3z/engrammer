//! GPU linear attention block (gated delta net) of Qwen4-35B-A3B, with device-resident recurrent and conv state.
//! CPU reference: engrammer_model::linear_attention. Input and output are the block's own tensors (the caller
//! applies the pre-norm and the residual). Kernels: kernels/cuda/linattn.cu (module "linattn"); the projections
//! are Q8_0 GEMVs (`gemv`), one call per token.
//!
//! Prefill over T tokens and decode (T = 1) run the same code path and update the same state.
//! Everything runs on the stream passed in; no activation returns to the host inside the block.
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_model::linear_attention::LinearDims;

use crate::gemv::gemv;
use crate::mem::{upload_tensor, DeviceTensor};

const D_MODEL: usize = 2048;
const QKVZ_ROWS: usize = 12288;
const BA_ROWS: usize = 64;
const N_V: usize = 32;
const CONV_CH: usize = 8192;
const VALUE_DIM: usize = 4096;
const CONV_HIST: usize = 3;
const HEAD_DIM: usize = 128;

/// Device copies of layer `layer`'s linear-attention tensors. Quantized GEMV weights stay in GGUF block format.
pub struct LinearWeightsGpu {
    /// attn_qkv_gate [2048, 12288] Q8_0: rows 0..8192 qkv, 8192..12288 z.
    pub qkvz: DeviceTensor,
    /// ssm_beta_alpha [2048, 64] Q8_0: rows 0..32 beta, 32..64 alpha.
    pub ba: DeviceTensor,
    /// ssm_out [4096, 2048] Q8_0.
    pub out: DeviceTensor,
    /// ssm_conv1d [4, 8192] F32: `w[c * 4 + j]`.
    pub conv_w: DeviceTensor,
    /// ssm_a [32] F32.
    pub a: DeviceTensor,
    /// ssm_dt.bias [32] F32.
    pub dt_bias: DeviceTensor,
    /// ssm_norm.weight [128] F32.
    pub norm: DeviceTensor,
}

impl LinearWeightsGpu {
    /// Uploads the seven tensors of `layer` (load time only; synchronous).
    pub fn upload(gpu: &Gpu, g: &mut GgufFile, layer: usize) -> Result<Self, String> {
        let name = |s: &str| format!("blk.{layer}.{s}");
        Ok(Self {
            qkvz: upload_tensor(gpu, g, &name("attn_qkv_gate.weight"))?,
            ba: upload_tensor(gpu, g, &name("ssm_beta_alpha.weight"))?,
            out: upload_tensor(gpu, g, &name("ssm_out.weight"))?,
            conv_w: upload_tensor(gpu, g, &name("ssm_conv1d.weight"))?,
            a: upload_tensor(gpu, g, &name("ssm_a"))?,
            dt_bias: upload_tensor(gpu, g, &name("ssm_dt.bias"))?,
            norm: upload_tensor(gpu, g, &name("ssm_norm.weight"))?,
        })
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        for t in [self.qkvz, self.ba, self.out, self.conv_w, self.a, self.dt_bias, self.norm] {
            gpu.free(t.buf)?;
        }
        Ok(())
    }
}

/// Recurrent state [32][128][128] f32 (S[j][i] at h*16384 + j*128 + i) and conv state [8192][3] f32 (oldest first).
/// Owned by the caller. `clone_on_device` makes an independent copy for branching.
pub struct LinearStateGpu {
    pub recurrent: DeviceBuf,
    pub conv: DeviceBuf,
}

impl LinearStateGpu {
    /// Zero state, memset on `s`.
    pub fn zeros(gpu: &Gpu, s: &Stream) -> Result<Self, String> {
        let st = Self {
            recurrent: gpu.alloc(N_V * HEAD_DIM * HEAD_DIM * 4)?,
            conv: gpu.alloc(CONV_CH * CONV_HIST * 4)?,
        };
        gpu.memset_async(st.recurrent.ptr, 0, st.recurrent.bytes, s)?;
        gpu.memset_async(st.conv.ptr, 0, st.conv.bytes, s)?;
        Ok(st)
    }

    /// Device-to-device copy into new buffers, queued on `s`.
    pub fn clone_on_device(&self, gpu: &Gpu, s: &Stream) -> Result<Self, String> {
        let st = Self { recurrent: gpu.alloc(self.recurrent.bytes)?, conv: gpu.alloc(self.conv.bytes)? };
        gpu.d2d_async(st.recurrent.ptr, self.recurrent.ptr, self.recurrent.bytes, s)?;
        gpu.d2d_async(st.conv.ptr, self.conv.ptr, self.conv.bytes, s)?;
        Ok(st)
    }

    /// Copies the state to the host: returns (conv, recurrent). Synchronises `s`.
    pub fn to_host(&self, gpu: &Gpu, s: &Stream) -> Result<(Vec<f32>, Vec<f32>), String> {
        let mut hc = gpu.pinned(self.conv.bytes)?;
        let mut hr = gpu.pinned(self.recurrent.bytes)?;
        gpu.d2h_async(hc.as_mut_slice().as_mut_ptr(), self.conv.ptr, self.conv.bytes, s)?;
        gpu.d2h_async(hr.as_mut_slice().as_mut_ptr(), self.recurrent.ptr, self.recurrent.bytes, s)?;
        s.sync()?;
        Ok((bytes_to_f32(hc.as_slice()), bytes_to_f32(hr.as_slice())))
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        gpu.free(self.recurrent)?;
        gpu.free(self.conv)
    }
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Per-token intermediates for up to `max_t` tokens. Allocate once and reuse for every call.
pub struct LinearScratch {
    pub max_t: usize,
    pub qkvz: DeviceBuf,
    pub ba: DeviceBuf,
    pub beta: DeviceBuf,
    pub decay: DeviceBuf,
    pub cv: DeviceBuf,
    pub gated: DeviceBuf,
}

impl LinearScratch {
    pub fn new(gpu: &Gpu, max_t: usize) -> Result<Self, String> {
        assert!(max_t >= 1);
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

fn check_dims(d: &LinearDims) {
    assert_eq!(d.d_model, D_MODEL);
    assert_eq!(d.n_k_heads, 16);
    assert_eq!(d.n_v_heads, N_V);
    assert_eq!(d.head_dim, HEAD_DIM);
    assert_eq!(d.conv_kernel, 4);
}

/// Linear attention block over `t` tokens. `x` holds t * 2048 f32 (normalised hidden states), `y` receives
/// t * 2048 f32 (block output before the residual). `st` is updated in place. `t <= sc.max_t`.
#[allow(clippy::too_many_arguments)]
pub fn prefill(gpu: &Gpu, s: &Stream, d: &LinearDims, w: &LinearWeightsGpu, st: &mut LinearStateGpu,
               sc: &mut LinearScratch, x: CUdeviceptr, y: CUdeviceptr, t: usize) -> Result<(), String> {
    check_dims(d);
    assert!(t >= 1 && t <= sc.max_t, "t = {t} exceeds scratch capacity {}", sc.max_t);
    let eps = d.eps;
    let (qkvz_kind, ba_kind, out_kind) = (w.qkvz.wkind().unwrap(), w.ba.wkind().unwrap(), w.out.wkind().unwrap());
    let tu = t as u32;

    // projections, one GEMV per token and matrix
    for i in 0..t {
        let xi = x + (i * D_MODEL * 4) as u64;
        gemv(gpu, qkvz_kind, w.qkvz.ptr(), xi, sc.qkvz.ptr + (i * QKVZ_ROWS * 4) as u64, QKVZ_ROWS, D_MODEL, s)?;
        gemv(gpu, ba_kind, w.ba.ptr(), xi, sc.ba.ptr + (i * BA_ROWS * 4) as u64, BA_ROWS, D_MODEL, s)?;
    }

    // beta and decay per (token, value head)
    let n = t * N_V;
    gpu.launch("linattn", "linattn_gates", [(n as u32).div_ceil(128), 1, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(sc.ba.ptr), Arg::Ptr(w.dt_bias.ptr()), Arg::Ptr(w.a.ptr()), Arg::Ptr(sc.beta.ptr),
                 Arg::Ptr(sc.decay.ptr), Arg::I32(tu as i32)])?;

    // causal conv + silu (reads the old conv state), then shift the conv state
    let n = t * CONV_CH;
    gpu.launch("linattn", "linattn_conv", [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(sc.qkvz.ptr), Arg::Ptr(st.conv.ptr), Arg::Ptr(w.conv_w.ptr()), Arg::Ptr(sc.cv.ptr),
                 Arg::I32(tu as i32)])?;
    gpu.launch("linattn", "linattn_conv_state", [(CONV_CH as u32).div_ceil(128), 1, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(sc.qkvz.ptr), Arg::Ptr(st.conv.ptr), Arg::I32(tu as i32)])?;

    // L2 normalisation of q and k heads
    gpu.launch("linattn", "linattn_l2", [tu, 32, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(sc.cv.ptr), Arg::F32(eps), Arg::I32(tu as i32)])?;

    // gated delta rule over the tokens, one block per value head; output is gated and normalised
    gpu.launch("linattn", "linattn_delta", [N_V as u32, 1, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(sc.cv.ptr), Arg::Ptr(sc.decay.ptr), Arg::Ptr(sc.beta.ptr), Arg::Ptr(st.recurrent.ptr),
                 Arg::Ptr(sc.qkvz.ptr), Arg::Ptr(w.norm.ptr()), Arg::Ptr(sc.gated.ptr), Arg::F32(eps),
                 Arg::I32(tu as i32)])?;

    // output projection, one GEMV per token
    for i in 0..t {
        let gi = sc.gated.ptr + (i * VALUE_DIM * 4) as u64;
        gemv(gpu, out_kind, w.out.ptr(), gi, y + (i * D_MODEL * 4) as u64, D_MODEL, VALUE_DIM, s)?;
    }
    Ok(())
}

/// Single-token decode step: `prefill` with t = 1.
#[allow(clippy::too_many_arguments)]
pub fn decode(gpu: &Gpu, s: &Stream, d: &LinearDims, w: &LinearWeightsGpu, st: &mut LinearStateGpu,
              sc: &mut LinearScratch, x: CUdeviceptr, y: CUdeviceptr) -> Result<(), String> {
    prefill(gpu, s, d, w, st, sc, x, y, 1)
}
