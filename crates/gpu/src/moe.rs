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

use crate::expert_cache::{ExpertCache, LayerSpec};
use crate::gemv::{gemv, WKind};
use crate::mem::{upload_tensor, DeviceTensor};

/// Grouped per-expert GEMM launches (kernels/cuda/gemm.cu).
#[path = "gemm.rs"]
pub mod gemm;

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
    /// Quantization kind of the routed tensors (varies per layer in the UD mix: gate/up Q4_K or Q5_K, down Q5_K or Q6_K)
    pub gate_kind: WKind,
    pub up_kind: WKind,
    pub down_kind: WKind,
    /// Host backing of the routed experts when they are not resident in VRAM (empty when resident).
    pub backing: Vec<engrammer_backend_cuda::runtime::MappedBuf>,
}

fn expert_kind(t: &DeviceTensor, name: &str, allowed: &[WKind]) -> Result<WKind, String> {
    let k = t.wkind().ok_or_else(|| format!("{name}: no kernel for {:?}", t.ty))?;
    if !allowed.contains(&k) {
        return Err(format!("{name}: unsupported type {:?}", t.ty));
    }
    Ok(k)
}

/// Warps (= output rows) per block of the selected-expert kernels; must stay in sync with nothing else: the kernels
/// take their row count from blockDim.
pub const MOE_ROWS_PER_BLOCK: usize = 8;

/// Selected-expert GEMV: for each of `n_pairs` (token, slot) pairs p, y[p, r] = dot(W[ids[p]][r], x_p) for r in 0..rows.
/// `x_per_pair = false`: x_p = X[p / n_slots] (one input row per token); `true`: x_p = X[p].
/// `expert_bytes` is the byte stride between experts in `w`. Only Q4K, Q5K and Q6K are supported.
pub fn gemv_sel(gpu: &Gpu, kind: WKind, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, ids: CUdeviceptr, rows: usize,
                k: usize, n_pairs: usize, n_slots: usize, x_per_pair: bool, expert_bytes: u64, s: &Stream) -> Result<(), String> {
    let func = match kind {
        WKind::Q4K => "moe_gemv_q4k_sel",
        WKind::Q5K => "moe_gemv_q5k_sel",
        WKind::Q6K => "moe_gemv_q6k_sel",
        other => return Err(format!("gemv_sel: unsupported kind {other:?}")),
    };
    // one warp per row, MOE_ROWS_PER_BLOCK rows per block share the staged input vector (K floats of shared memory)
    gpu.launch("moe", func, [rows.div_ceil(MOE_ROWS_PER_BLOCK) as u32, n_pairs as u32, 1],
               [(MOE_ROWS_PER_BLOCK * 32) as u32, 1, 1], (k * 4) as u32, s,
               &[Arg::Ptr(w), Arg::Ptr(x), Arg::Ptr(y), Arg::Ptr(ids), Arg::I32(rows as i32), Arg::I32(k as i32),
                 Arg::I32(n_slots as i32), Arg::I32(x_per_pair as i32), Arg::U64(expert_bytes)])
}

/// Pointer-table selected-expert GEMV: for each pair p, y[p, r] = dot(W_p[r], x_p) where W_p is the expert tensor at the
/// device address `tab[p * 3 + proj]` (u64 table, e.g. written by `ExpertCache::issue`). Same contract otherwise as
/// `gemv_sel` (`x_per_pair`, `n_slots`, grid = n_pairs in y).
pub fn gemv_ptr(gpu: &Gpu, kind: WKind, tab: CUdeviceptr, proj: usize, x: CUdeviceptr, y: CUdeviceptr, rows: usize,
                k: usize, n_pairs: usize, n_slots: usize, x_per_pair: bool, s: &Stream) -> Result<(), String> {
    let func = match kind {
        WKind::Q4K => "moe_gemv_q4k_ptr",
        WKind::Q5K => "moe_gemv_q5k_ptr",
        WKind::Q6K => "moe_gemv_q6k_ptr",
        other => return Err(format!("gemv_ptr: unsupported kind {other:?}")),
    };
    gpu.launch("moe", func, [rows.div_ceil(MOE_ROWS_PER_BLOCK) as u32, n_pairs as u32, 1],
               [(MOE_ROWS_PER_BLOCK * 32) as u32, 1, 1], (k * 4) as u32, s,
               &[Arg::Ptr(tab), Arg::Ptr(x), Arg::Ptr(y), Arg::I32(proj as i32), Arg::I32(rows as i32),
                 Arg::I32(k as i32), Arg::I32(n_slots as i32), Arg::I32(x_per_pair as i32)])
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
        Self::load_with(gpu, g, layer, hp, false)
    }

    /// `mapped = true` keeps the routed experts in mapped host memory (zero-copy, read over PCIe by the kernels).
    pub fn load_with(gpu: &Gpu, g: &mut GgufFile, layer: usize, hp: &Hparams, mapped: bool) -> Result<Self, String> {
        if hp.n_expert != 256 || hp.n_expert_used != 8 {
            return Err(format!("moe_gpu: kernels need n_expert 256 and n_expert_used 8, got {} / {}", hp.n_expert, hp.n_expert_used));
        }
        let (d, ff, ffs, ne) = (hp.n_embd as u64, hp.n_ff_exp as u64, hp.n_ff_shexp as u64, hp.n_expert as u64);
        let name = |s: &str| format!("blk.{layer}.{s}.weight");
        let mut backing = Vec::new();
        let (gate_exps, up_exps, down_exps) = if mapped {
            let mut take = |n: &str| -> Result<DeviceTensor, String> {
                let (t, m) = crate::mem::upload_tensor_mapped(gpu, g, &name(n))?;
                backing.push(m);
                Ok(t)
            };
            (take("ffn_gate_exps")?, take("ffn_up_exps")?, take("ffn_down_exps")?)
        } else {
            (upload_tensor(gpu, g, &name("ffn_gate_exps"))?, upload_tensor(gpu, g, &name("ffn_up_exps"))?,
             upload_tensor(gpu, g, &name("ffn_down_exps"))?)
        };
        let l = MoeLayer {
            n_embd: hp.n_embd,
            n_ff: hp.n_ff_exp,
            n_ff_shexp: hp.n_ff_shexp,
            n_expert: hp.n_expert,
            n_used: hp.n_expert_used,
            router: upload_tensor(gpu, g, &name("ffn_gate_inp"))?,
            gate_exps,
            up_exps,
            down_exps,
            gate_shexp: upload_tensor(gpu, g, &name("ffn_gate_shexp"))?,
            up_shexp: upload_tensor(gpu, g, &name("ffn_up_shexp"))?,
            down_shexp: upload_tensor(gpu, g, &name("ffn_down_shexp"))?,
            gate_inp_shexp: upload_tensor(gpu, g, &name("ffn_gate_inp_shexp"))?,
            gate_kind: WKind::Q4K,
            up_kind: WKind::Q4K,
            down_kind: WKind::Q5K,
            backing,
        };
        check_tensor(&l.router, "ffn_gate_inp", GgmlType::F32, &[d, ne])?;
        check_tensor(&l.gate_exps, "ffn_gate_exps", l.gate_exps.ty, &[d, ff, ne])?;
        check_tensor(&l.up_exps, "ffn_up_exps", l.up_exps.ty, &[d, ff, ne])?;
        check_tensor(&l.down_exps, "ffn_down_exps", l.down_exps.ty, &[ff, d, ne])?;
        check_tensor(&l.gate_shexp, "ffn_gate_shexp", GgmlType::Q8_0, &[d, ffs])?;
        check_tensor(&l.up_shexp, "ffn_up_shexp", GgmlType::Q8_0, &[d, ffs])?;
        check_tensor(&l.down_shexp, "ffn_down_shexp", GgmlType::Q8_0, &[ffs, d])?;
        check_tensor(&l.gate_inp_shexp, "ffn_gate_inp_shexp", GgmlType::F32, &[d])?;
        let mut l = l;
        l.gate_kind = expert_kind(&l.gate_exps, "ffn_gate_exps", &[WKind::Q4K, WKind::Q5K])?;
        l.up_kind = expert_kind(&l.up_exps, "ffn_up_exps", &[WKind::Q4K, WKind::Q5K])?;
        l.down_kind = expert_kind(&l.down_exps, "ffn_down_exps", &[WKind::Q5K, WKind::Q6K])?;
        Ok(l)
    }

    /// Device bytes of the expert tensors read per routed (token, expert) pair: gate + up + down.
    pub fn expert_bytes_per_pair(&self) -> usize {
        let d = self.n_embd;
        self.n_ff * self.gate_kind.row_bytes(d) * 2 + d * self.down_kind.row_bytes(self.n_ff)
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        // mapped expert tensors are owned by `backing` (dropped with self), not by the device allocator
        let mapped = !self.backing.is_empty();
        for t in [self.router, self.gate_exps, self.up_exps, self.down_exps, self.gate_shexp, self.up_shexp,
                  self.down_shexp, self.gate_inp_shexp] {
            let is_expert = matches!(t.ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K) && t.dims.len() == 3;
            if mapped && is_expert {
                continue;
            }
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
    /// grouped path: f16 activations [max_t, n_embd] and their per-token f32 scale [max_t]
    pub xh: DeviceBuf,
    pub xs: DeviceBuf,
    /// grouped path: f16 hidden per pair [max_t * n_used, n_ff] and per-pair f32 scale [max_t * n_used]
    pub hq: DeviceBuf,
    pub hs: DeviceBuf,
    /// grouped path: experts' pair counts [256], exclusive offsets [257], pair lists [max_t * n_used] (i32)
    pub counts: DeviceBuf,
    pub offs: DeviceBuf,
    pub list: DeviceBuf,
    /// cached path: per (pair, projection) device address of the expert tensor, u64 [max_t * n_used * 3]
    pub ptab: DeviceBuf,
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
            xh: gpu.alloc(max_t * l.n_embd * 2)?,
            xs: f(max_t)?,
            hq: gpu.alloc(np * l.n_ff * 2)?,
            hs: f(np)?,
            counts: gpu.alloc(256 * 4)?,
            offs: gpu.alloc(257 * 4)?,
            list: f(np)?,
            ptab: gpu.alloc(np * 3 * 8)?,
        })
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        for b in [self.logits, self.ids, self.wts, self.gate, self.up, self.hid, self.down, self.sh_gate, self.sh_up,
                  self.sh_hid, self.sh_out, self.sh_logit, self.xh, self.xs, self.hq, self.hs, self.counts,
                  self.offs, self.list, self.ptab] {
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
    let (d, ff, ne, nu) = (l.n_embd, l.n_ff, l.n_expert, l.n_used);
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
    let gate_eb = (ff * l.gate_kind.row_bytes(d)) as u64;
    let up_eb = (ff * l.up_kind.row_bytes(d)) as u64;
    let down_eb = (d * l.down_kind.row_bytes(ff)) as u64;
    gemv_sel(gpu, l.gate_kind, l.gate_exps.ptr(), x, sc.gate.ptr, sc.ids.ptr, ff, d, np, nu, false, gate_eb, s)?;
    gemv_sel(gpu, l.up_kind, l.up_exps.ptr(), x, sc.up.ptr, sc.ids.ptr, ff, d, np, nu, false, up_eb, s)?;
    let swiglu = |g: CUdeviceptr, u: CUdeviceptr, h: CUdeviceptr, n: usize| -> Result<(), String> {
        gpu.launch("moe", "moe_swiglu", [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
                   &[Arg::Ptr(g), Arg::Ptr(u), Arg::Ptr(h), Arg::I32(n as i32)])
    };
    swiglu(sc.gate.ptr, sc.up.ptr, sc.hid.ptr, np * ff)?;
    gemv_sel(gpu, l.down_kind, l.down_exps.ptr(), sc.hid.ptr, sc.down.ptr, sc.ids.ptr, d, ff, np, nu, true, down_eb, s)?;

    shared_and_combine(gpu, l, sc, x, out, t, s)
}

/// Steps 4-5 of the MoE block, common to both routed paths: shared expert (Q8_0 GEMVs, per token) with its sigmoid
/// gate, then out = sum_k w_k * expert_k + sigmoid(gate) * shared. Expects sc.down to hold the routed outputs.
fn shared_and_combine(gpu: &Gpu, l: &MoeLayer, sc: &MoeScratch, x: CUdeviceptr, out: CUdeviceptr, t: usize, s: &Stream)
    -> Result<(), String> {
    shared_expert(gpu, l, sc, x, t, s)?;
    combine(gpu, l, sc, out, t, s)
}

/// Step 4: shared expert (independent of the routing) -> sc.sh_out [t, d] and the sigmoid input sc.sh_logit [t].
fn shared_expert(gpu: &Gpu, l: &MoeLayer, sc: &MoeScratch, x: CUdeviceptr, t: usize, s: &Stream) -> Result<(), String> {
    let (d, ffs) = (l.n_embd, l.n_ff_shexp);
    let f = 4u64;
    for i in 0..t {
        let xi = x + i as u64 * d as u64 * f;
        gemv(gpu, WKind::Q8_0, l.gate_shexp.ptr(), xi, sc.sh_gate.ptr + i as u64 * ffs as u64 * f, ffs, d, s)?;
        gemv(gpu, WKind::Q8_0, l.up_shexp.ptr(), xi, sc.sh_up.ptr + i as u64 * ffs as u64 * f, ffs, d, s)?;
        gemv(gpu, WKind::F32, l.gate_inp_shexp.ptr(), xi, sc.sh_logit.ptr + i as u64 * f, 1, d, s)?;
    }
    let swiglu_n = t * ffs;
    gpu.launch("moe", "moe_swiglu", [(swiglu_n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(sc.sh_gate.ptr), Arg::Ptr(sc.sh_up.ptr), Arg::Ptr(sc.sh_hid.ptr), Arg::I32(swiglu_n as i32)])?;
    for i in 0..t {
        gemv(gpu, WKind::Q8_0, l.down_shexp.ptr(), sc.sh_hid.ptr + i as u64 * ffs as u64 * f,
             sc.sh_out.ptr + i as u64 * d as u64 * f, d, ffs, s)?;
    }
    Ok(())
}

/// Step 5: out = sum_k w_k * expert_k + sigmoid(gate) * shared. Expects sc.down (routed) and sc.sh_out / sc.sh_logit.
fn combine(gpu: &Gpu, l: &MoeLayer, sc: &MoeScratch, out: CUdeviceptr, t: usize, s: &Stream) -> Result<(), String> {
    let (d, nu) = (l.n_embd, l.n_used);
    gpu.launch("moe", "moe_combine", [t as u32, 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(sc.down.ptr), Arg::Ptr(sc.wts.ptr), Arg::Ptr(sc.sh_out.ptr), Arg::Ptr(sc.sh_logit.ptr),
                 Arg::Ptr(out), Arg::I32(d as i32), Arg::I32(nu as i32)])
}

/// Same contract as `moe_forward`, but the routed experts run as grouped GEMMs: every expert's weights are read once
/// per call (per block of 64 rows) and reused for all tokens routed to it. Requires t <= 64 (build kernel limit).
/// Activations are rounded to f16 with one f32 scale per row before the tensor-core products; see kernels/cuda/gemm.cu.
pub fn moe_forward_grouped(gpu: &Gpu, l: &MoeLayer, sc: &MoeScratch, x: CUdeviceptr, out: CUdeviceptr, t: usize,
                           s: &Stream) -> Result<(), String> {
    if t == 0 || t > sc.max_t || t > gemm::MAX_PAIRS / l.n_used {
        return Err(format!("moe_forward_grouped: t = {t} outside 1..={}", sc.max_t.min(gemm::MAX_PAIRS / l.n_used)));
    }
    let (d, ff, ne, nu) = (l.n_embd, l.n_ff, l.n_expert, l.n_used);
    let np = t * nu;
    let f = 4u64;
    // 1. router logits and top-8 (as in moe_forward)
    for i in 0..t {
        gemv(gpu, WKind::F32, l.router.ptr(), x + i as u64 * d as u64 * f, sc.logits.ptr + i as u64 * ne as u64 * f,
             ne, d, s)?;
    }
    gpu.launch("moe", "moe_route_top8", [t as u32, 1, 1], [ne as u32, 1, 1], 0, s,
               &[Arg::Ptr(sc.logits.ptr), Arg::Ptr(sc.ids.ptr), Arg::Ptr(sc.wts.ptr)])?;
    // 2. group the pairs by expert (device only)
    gemm::build_groups(gpu, sc.ids.ptr, np, sc.counts.ptr, sc.offs.ptr, sc.list.ptr, s)?;
    // 3. gate/up over the tokens of each expert, SwiGLU in the epilogue -> sc.hid [np, ff]
    gemm::quant_rows(gpu, x, sc.xh.ptr, sc.xs.ptr, t, d, s)?;
    let gate_eb = (ff * l.gate_kind.row_bytes(d)) as u64;
    let up_eb = (ff * l.up_kind.row_bytes(d)) as u64;
    let down_eb = (d * l.down_kind.row_bytes(ff)) as u64;
    gemm::gate_up(gpu, l.gate_exps.ptr(), l.gate_kind, gate_eb, l.up_exps.ptr(), l.up_kind, up_eb, sc.xh.ptr, sc.xs.ptr,
                  sc.counts.ptr, sc.offs.ptr, sc.list.ptr, ff, d, sc.hid.ptr, s)?;
    // 4. down projection over the hidden rows of each expert -> sc.down [np, d]
    gemm::quant_rows(gpu, sc.hid.ptr, sc.hq.ptr, sc.hs.ptr, np, ff, s)?;
    gemm::down(gpu, l.down_exps.ptr(), l.down_kind, down_eb, sc.hq.ptr, sc.hs.ptr, sc.counts.ptr, sc.offs.ptr,
               sc.list.ptr, d, ff, sc.down.ptr, s)?;
    // 5. shared expert and combine
    shared_and_combine(gpu, l, sc, x, out, t, s)
}

/// Cached variant of `moe_forward` for a host-mapped layer. `cache` layer `layer_index` must have been built from this
/// layer's expert tensors (checked against the host addresses and bytes per expert). The router and top-8 run as in
/// `moe_forward`; `ExpertCache::issue` makes the routed experts resident (fills from host memory on the cache's copy
/// stream) and writes their device addresses into `sc.ptab`; the expert GEMVs read through that table. The shared
/// expert does not depend on the routing, so it is queued while the fill runs. The host never reads the routing.
/// Output is bitwise equal to `moe_forward` on the same input (same arithmetic, same expert bytes).
pub fn moe_forward_cached(gpu: &Gpu, l: &MoeLayer, sc: &MoeScratch, cache: &mut ExpertCache, layer_index: usize,
                          x: CUdeviceptr, out: CUdeviceptr, t: usize, s: &Stream) -> Result<(), String> {
    cached_impl(gpu, l, sc, cache, layer_index, x, out, t, s, true)
}

/// `moe_forward_cached` with the shared expert queued after the fill wait, i.e. without overlap. Measurement only.
pub fn moe_forward_cached_serial(gpu: &Gpu, l: &MoeLayer, sc: &MoeScratch, cache: &mut ExpertCache, layer_index: usize,
                                 x: CUdeviceptr, out: CUdeviceptr, t: usize, s: &Stream) -> Result<(), String> {
    cached_impl(gpu, l, sc, cache, layer_index, x, out, t, s, false)
}

fn cached_impl(gpu: &Gpu, l: &MoeLayer, sc: &MoeScratch, cache: &mut ExpertCache, layer_index: usize, x: CUdeviceptr,
               out: CUdeviceptr, t: usize, s: &Stream, overlap: bool) -> Result<(), String> {
    if t == 0 || t > sc.max_t {
        return Err(format!("moe_forward_cached: t = {t} outside 1..={}", sc.max_t));
    }
    if layer_index >= cache.n_layers() {
        return Err(format!("moe_forward_cached: cache layer {layer_index} of {}", cache.n_layers()));
    }
    let want = LayerSpec::from_moe(l);
    let have = cache.spec(layer_index);
    if have.host != want.host || have.bytes != want.bytes {
        return Err(format!("moe_forward_cached: cache layer {layer_index} was built from other expert tensors"));
    }
    let (d, ff, ne, nu) = (l.n_embd, l.n_ff, l.n_expert, l.n_used);
    let np = t * nu;
    let f = 4u64;
    // 1. router logits and top-8 on the device (as in moe_forward)
    for i in 0..t {
        gemv(gpu, WKind::F32, l.router.ptr(), x + i as u64 * d as u64 * f, sc.logits.ptr + i as u64 * ne as u64 * f,
             ne, d, s)?;
    }
    gpu.launch("moe", "moe_route_top8", [t as u32, 1, 1], [ne as u32, 1, 1], 0, s,
               &[Arg::Ptr(sc.logits.ptr), Arg::Ptr(sc.ids.ptr), Arg::Ptr(sc.wts.ptr)])?;
    // 2. make the routed experts resident; sc.ptab[p * 3 + proj] = address to read
    cache.issue(gpu, s, layer_index, sc.ids.ptr, np, sc.ptab.ptr)?;
    // 3. shared expert (independent of the routing) and the fill wait
    if overlap {
        shared_expert(gpu, l, sc, x, t, s)?;
        cache.wait_fill(s, layer_index)?;
    } else {
        cache.wait_fill(s, layer_index)?;
        shared_expert(gpu, l, sc, x, t, s)?;
    }
    // 4. routed experts through the pointer table
    gemv_ptr(gpu, l.gate_kind, sc.ptab.ptr, 0, x, sc.gate.ptr, ff, d, np, nu, false, s)?;
    gemv_ptr(gpu, l.up_kind, sc.ptab.ptr, 1, x, sc.up.ptr, ff, d, np, nu, false, s)?;
    gpu.launch("moe", "moe_swiglu", [((np * ff) as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(sc.gate.ptr), Arg::Ptr(sc.up.ptr), Arg::Ptr(sc.hid.ptr), Arg::I32((np * ff) as i32)])?;
    gemv_ptr(gpu, l.down_kind, sc.ptab.ptr, 2, sc.hid.ptr, sc.down.ptr, d, ff, np, nu, true, s)?;
    combine(gpu, l, sc, out, t, s)
}
