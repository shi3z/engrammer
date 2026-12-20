//! Device-resident MoE block of Qwen4-35B-A3B (routed experts + shared expert). Same math as the CPU reference
//! `engrammer_model::moe::moe_forward_batch`.
//!
//! Per call (all on one stream, no host synchronisation):
//! 1. router logits: F32 GEMV per token (`gemv`, WKind::F32)
//! 2. `moe_route_top8` (kernels/cuda/moe.cu): softmax over 256, top-8, renormalised weights, written to device
//! 3. `moe_gemv_q4k_sel` for gate and up, `moe_swiglu`, `moe_gemv_q5k_sel` for down: each (token, slot) pair
//!    reads its expert id from device memory and offsets into the expert tensor by `id * expert_bytes`
//! 4. shared expert: Q8_0 GEMVs (`gemv`), sigmoid gate from the F32 `ffn_gate_inp_shexp` (`gemv`, rows = 1)
//! 5. `moe_combine`: out = routed + sigmoid(gate) * shared
//!
//! Expert GEMVs cannot reuse `gemv` because its pointers are host-side: the expert index is only known on
//! the device. The selected-expert kernels in moe.cu carry the same block layouts as gemv_quant.cu.
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::{GgmlType, GgufFile};
use engrammer_model::hparams::Hparams;

use crate::gemv::{gemv, WKind};
use crate::mem::{upload_tensor, DeviceTensor};

/// Device tensors of one layer's MoE block, uploaded in GGUF block format.
pub struct MoeLayer {
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_ff_shexp: usize,
    pub n_expert: usize,
    pub n_used: usize,
    /// F32 [n_embd, n_expert]
    pub router: DeviceTensor,
    /// Q4_K [n_embd, n_ff, n_expert]
    pub gate_exps: DeviceTensor,
    /// Q4_K [n_embd, n_ff, n_expert]
    pub up_exps: DeviceTensor,
    /// Q5_K [n_ff, n_embd, n_expert]
    pub down_exps: DeviceTensor,
    /// Q8_0 [n_embd, n_ff_shexp]
    pub gate_shexp: DeviceTensor,
    /// Q8_0 [n_embd, n_ff_shexp]
    pub up_shexp: DeviceTensor,
    /// Q8_0 [n_ff_shexp, n_embd]
    pub down_shexp: DeviceTensor,
    /// F32 [n_embd]
    pub gate_inp_shexp: DeviceTensor,
}

fn check_tensor(t: &DeviceTensor, name: &str, ty: GgmlType, dims: &[u64]) -> Result<(), String> {
    if t.ty != ty || t.dims != dims {
        return Err(format!("{name}: type {:?} dims {:?}, expected {:?} {:?}", t.ty, t.dims, ty, dims));
    }
    Ok(())
}

impl MoeLayer {
    /// Uploads the MoE tensors of `layer` (about 0.5 GB for the Qwen4-35B-A3B experts).
    /// The kernels assume 256 experts and top-8 routing.
    pub fn load(gpu: &Gpu, g: &mut GgufFile, layer: usize, hp: &Hparams) -> Result<Self, String> {
        if hp.n_expert != 256 || hp.n_expert_used != 8 {
            return Err(format!("moe_gpu: kernels need n_expert 256 and n_expert_used 8, got {} / {}", hp.n_expert, hp.n_expert_used));
        }
        let (d, ff, ffs, ne) = (hp.n_embd as u64, hp.n_ff_exp as u64, hp.n_ff_shexp as u64, hp.n_expert as u64);
        let name = |s: &str| format!("blk.{layer}.{s}.weight");
        let l = MoeLayer {
            n_embd: hp.n_embd,
            n_ff: hp.n_ff_exp,
            n_ff_shexp: hp.n_ff_shexp,
            n_expert: hp.n_expert,
            n_used: hp.n_expert_used,
            router: upload_tensor(gpu, g, &name("ffn_gate_inp"))?,
            gate_exps: upload_tensor(gpu, g, &name("ffn_gate_exps"))?,
            up_exps: upload_tensor(gpu, g, &name("ffn_up_exps"))?,
            down_exps: upload_tensor(gpu, g, &name("ffn_down_exps"))?,
            gate_shexp: upload_tensor(gpu, g, &name("ffn_gate_shexp"))?,
            up_shexp: upload_tensor(gpu, g, &name("ffn_up_shexp"))?,
            down_shexp: upload_tensor(gpu, g, &name("ffn_down_shexp"))?,
            gate_inp_shexp: upload_tensor(gpu, g, &name("ffn_gate_inp_shexp"))?,
        };
        check_tensor(&l.router, "ffn_gate_inp", GgmlType::F32, &[d, ne])?;
        check_tensor(&l.gate_exps, "ffn_gate_exps", GgmlType::Q4K, &[d, ff, ne])?;
        check_tensor(&l.up_exps, "ffn_up_exps", GgmlType::Q4K, &[d, ff, ne])?;
        check_tensor(&l.down_exps, "ffn_down_exps", GgmlType::Q5K, &[ff, d, ne])?;
        check_tensor(&l.gate_shexp, "ffn_gate_shexp", GgmlType::Q8_0, &[d, ffs])?;
        check_tensor(&l.up_shexp, "ffn_up_shexp", GgmlType::Q8_0, &[d, ffs])?;
        check_tensor(&l.down_shexp, "ffn_down_shexp", GgmlType::Q8_0, &[ffs, d])?;
        check_tensor(&l.gate_inp_shexp, "ffn_gate_inp_shexp", GgmlType::F32, &[d])?;
        Ok(l)
    }

    /// Device bytes of the expert tensors read per routed (token, expert) pair: gate + up + down.
    pub fn expert_bytes_per_pair(&self) -> usize {
        let d = self.n_embd;
        self.n_ff * WKind::Q4K.row_bytes(d) * 2 + d * WKind::Q5K.row_bytes(self.n_ff)
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        for t in [self.router, self.gate_exps, self.up_exps, self.down_exps, self.gate_shexp, self.up_shexp,
                  self.down_shexp, self.gate_inp_shexp] {
            gpu.free(t.buf)?;
        }
        Ok(())
    }
}

/// Caller-owned scratch buffers, allocated once for up to `max_t` tokens (8 experts per token).
pub struct MoeScratch {
    pub max_t: usize,
    /// router logits [max_t, n_expert] f32
    pub logits: DeviceBuf,
    /// selected expert ids [max_t, n_used] i32, descending probability
    pub ids: DeviceBuf,
    /// renormalised routing weights [max_t, n_used] f32
    pub wts: DeviceBuf,
    /// [max_t * n_used, n_ff] f32, gate / up / silu(gate)*up
    pub gate: DeviceBuf,
    pub up: DeviceBuf,
    pub hid: DeviceBuf,
    /// per (token, slot) expert output [max_t * n_used, n_embd] f32
    pub down: DeviceBuf,
    /// shared expert: [max_t, n_ff_shexp] x3, [max_t, n_embd], [max_t] sigmoid input
    pub sh_gate: DeviceBuf,
    pub sh_up: DeviceBuf,
    pub sh_hid: DeviceBuf,
    pub sh_out: DeviceBuf,
    pub sh_logit: DeviceBuf,
}

impl MoeScratch {
    pub fn new(gpu: &Gpu, l: &MoeLayer, max_t: usize) -> Result<Self, String> {
        let f = |n: usize| gpu.alloc(n * 4);
        let np = max_t * l.n_used;
        Ok(Self {
            max_t,
            logits: f(max_t * l.n_expert)?,
            ids: f(max_t * l.n_used)?,
            wts: f(max_t * l.n_used)?,
            gate: f(np * l.n_ff)?,
            up: f(np * l.n_ff)?,
            hid: f(np * l.n_ff)?,
            down: f(np * l.n_embd)?,
            sh_gate: f(max_t * l.n_ff_shexp)?,
            sh_up: f(max_t * l.n_ff_shexp)?,
            sh_hid: f(max_t * l.n_ff_shexp)?,
            sh_out: f(max_t * l.n_embd)?,
            sh_logit: f(max_t)?,
        })
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        for b in [self.logits, self.ids, self.wts, self.gate, self.up, self.hid, self.down, self.sh_gate, self.sh_up,
                  self.sh_hid, self.sh_out, self.sh_logit] {
            gpu.free(b)?;
        }
        Ok(())
    }
}

/// MoE block for `t` tokens (1 <= t <= sc.max_t). `x` and `out` are device f32 buffers [t, n_embd]
/// (x is the normalised FFN input). Queued on `s`; nothing is read back to the host.
pub fn moe_forward(gpu: &Gpu, l: &MoeLayer, sc: &MoeScratch, x: CUdeviceptr, out: CUdeviceptr, t: usize, s: &Stream) -> Result<(), String> {
    if t == 0 || t > sc.max_t {
        return Err(format!("moe_forward: t = {t} outside 1..={}", sc.max_t));
    }
    let (d, ff, ffs, ne, nu) = (l.n_embd, l.n_ff, l.n_ff_shexp, l.n_expert, l.n_used);
    let np = t * nu;
    let f = 4u64; // bytes per f32

    // 1. router logits, one GEMV per token
    for i in 0..t {
        gemv(gpu, WKind::F32, l.router.ptr(), x + i as u64 * d as u64 * f, sc.logits.ptr + i as u64 * ne as u64 * f,
             ne, d, s)?;
    }
    // 2. softmax + top-8 on the device
    gpu.launch("moe", "moe_route_top8", [t as u32, 1, 1], [ne as u32, 1, 1], 0, s,
               &[Arg::Ptr(sc.logits.ptr), Arg::Ptr(sc.ids.ptr), Arg::Ptr(sc.wts.ptr)])?;

    // 3. routed experts: gate and up read token rows of x, down reads the per-pair hidden rows
    let gate_eb = (ff * WKind::Q4K.row_bytes(d)) as u64;
    let down_eb = (d * WKind::Q5K.row_bytes(ff)) as u64;
    let sel = |func: &'static str, w: CUdeviceptr, xin: CUdeviceptr, y: CUdeviceptr, rows: usize, k: usize,
               x_per_pair: i32, eb: u64| -> Result<(), String> {
        gpu.launch("moe", func, [rows.div_ceil(8) as u32, np as u32, 1], [256, 1, 1], 0, s,
                   &[Arg::Ptr(w), Arg::Ptr(xin), Arg::Ptr(y), Arg::Ptr(sc.ids.ptr), Arg::I32(rows as i32),
                     Arg::I32(k as i32), Arg::I32(nu as i32), Arg::I32(x_per_pair), Arg::U64(eb)])
    };
    sel("moe_gemv_q4k_sel", l.gate_exps.ptr(), x, sc.gate.ptr, ff, d, 0, gate_eb)?;
    sel("moe_gemv_q4k_sel", l.up_exps.ptr(), x, sc.up.ptr, ff, d, 0, gate_eb)?;
    let swiglu = |g: CUdeviceptr, u: CUdeviceptr, h: CUdeviceptr, n: usize| -> Result<(), String> {
        gpu.launch("moe", "moe_swiglu", [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
                   &[Arg::Ptr(g), Arg::Ptr(u), Arg::Ptr(h), Arg::I32(n as i32)])
    };
    swiglu(sc.gate.ptr, sc.up.ptr, sc.hid.ptr, np * ff)?;
    sel("moe_gemv_q5k_sel", l.down_exps.ptr(), sc.hid.ptr, sc.down.ptr, d, ff, 1, down_eb)?;

    // 4. shared expert (Q8_0 GEMVs, per token) and its sigmoid gate
    for i in 0..t {
        let xi = x + i as u64 * d as u64 * f;
        gemv(gpu, WKind::Q8_0, l.gate_shexp.ptr(), xi, sc.sh_gate.ptr + i as u64 * ffs as u64 * f, ffs, d, s)?;
        gemv(gpu, WKind::Q8_0, l.up_shexp.ptr(), xi, sc.sh_up.ptr + i as u64 * ffs as u64 * f, ffs, d, s)?;
        gemv(gpu, WKind::F32, l.gate_inp_shexp.ptr(), xi, sc.sh_logit.ptr + i as u64 * f, 1, d, s)?;
    }
    swiglu(sc.sh_gate.ptr, sc.sh_up.ptr, sc.sh_hid.ptr, t * ffs)?;
    for i in 0..t {
        gemv(gpu, WKind::Q8_0, l.down_shexp.ptr(), sc.sh_hid.ptr + i as u64 * ffs as u64 * f,
             sc.sh_out.ptr + i as u64 * d as u64 * f, d, ffs, s)?;
    }

    // 5. out = sum_k w_k * expert_k + sigmoid(gate) * shared
    gpu.launch("moe", "moe_combine", [t as u32, 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(sc.down.ptr), Arg::Ptr(sc.wts.ptr), Arg::Ptr(sc.sh_out.ptr), Arg::Ptr(sc.sh_logit.ptr),
                 Arg::Ptr(out), Arg::I32(d as i32), Arg::I32(nu as i32)])
}
