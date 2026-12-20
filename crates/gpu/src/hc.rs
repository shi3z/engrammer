//! GPU hyper-connection (4-stream residual), same math as `engrammer_model::hyperconnection` (see its docs).
//! Kernels are in kernels/cuda/hc.cu (module "hc"). For Q8_0 projections (the GGUF type of every hc tensor) and token
//! counts >= FUSE_MIN_T, a mix is three or four launches: the RMS norm (or `hc_combine_norm` inside
//! `hc_combine_mix`), the down projection as one `gemm_b_split` (split-K 16) and `hc_up_gate_q8` (up projection,
//! silu, gated mean and inject in one kernel). Other types and small token counts use the per-row GEMV path
//! (`mix_core`), kept as `hc_mix_unfused` etc. All activations are f32 device buffers owned by the caller. Nothing here
//! allocates on the device except the load-time `load_*` functions and `HcScratch::new`, which the caller calls once.
//!
//! Buffer layouts (per token t, `dim = hc * n_embd`): residual `[T, hc, n_embd]` stream-major; `mixed` `[T, n_embd]`;
//! `inject` `[T, hc]`. All functions take the token count `t` and launch on the stream `s`.
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_model::hyperconnection::HcConfig;

use crate::gemm_b::{gemm_b_split, split_scratch_bytes, Path};
use crate::gemv::{gemv, WKind};
use crate::mem::{upload_tensor, DeviceTensor};

const BLOCK: u32 = 256;

/// Device weights of one hc mixer. For `hc_mix` (attn/ffn) `down` is `P_down_inject` with `low_rank + hc` rows;
/// for `hc_head` it is `output_hc_down` with `low_rank` rows.
pub struct HcWeights {
    pub norm: DeviceTensor,
    pub down: DeviceTensor,
    pub down_kind: WKind,
    pub down_rows: usize,
    pub up: DeviceTensor,
    pub up_kind: WKind,
}

impl HcWeights {
    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        gpu.free(self.norm.buf)?;
        gpu.free(self.down.buf)?;
        gpu.free(self.up.buf)
    }
}

fn load_matrix(gpu: &Gpu, g: &mut GgufFile, name: &str, k: usize, rows: usize) -> Result<(DeviceTensor, WKind), String> {
    let t = upload_tensor(gpu, g, name)?;
    if t.dims.len() != 2 || t.dims[0] as usize != k || t.dims[1] as usize != rows {
        return Err(format!("{name}: dims {:?}, expected [{k}, {rows}]", t.dims));
    }
    let kind = t.wkind().ok_or_else(|| format!("{name}: no gemv kernel for {:?}", t.ty))?;
    if t.bytes() != rows * kind.row_bytes(k) {
        return Err(format!("{name}: {} bytes, expected {}", t.bytes(), rows * kind.row_bytes(k)));
    }
    Ok((t, kind))
}

fn load_norm(gpu: &Gpu, g: &mut GgufFile, name: &str, dim: usize) -> Result<DeviceTensor, String> {
    let t = upload_tensor(gpu, g, name)?;
    if t.bytes() != dim * 4 {
        return Err(format!("{name}: {} bytes, expected {} (f32 [hc*n_embd])", t.bytes(), dim * 4));
    }
    Ok(t)
}

/// Uploads `P_norm`, `P_down_inject` and `P_up` for `prefix` = `blk.N.hc_attn` or `blk.N.hc_ffn`. Load time only.
pub fn load_mix(gpu: &Gpu, g: &mut GgufFile, cfg: &HcConfig, prefix: &str) -> Result<HcWeights, String> {
    let (dim, lr, hc) = (cfg.dim(), cfg.low_rank, cfg.hc);
    let norm = load_norm(gpu, g, &format!("{prefix}_norm.weight"), dim)?;
    let (down, down_kind) = load_matrix(gpu, g, &format!("{prefix}_down_inject.weight"), dim, lr + hc)?;
    let (up, up_kind) = load_matrix(gpu, g, &format!("{prefix}_up.weight"), lr, dim)?;
    Ok(HcWeights { norm, down, down_kind, down_rows: lr + hc, up, up_kind })
}

/// Uploads the output head mixer (`output_hc_norm`, `output_hc_down`, `output_hc_up`). Load time only.
pub fn load_head(gpu: &Gpu, g: &mut GgufFile, cfg: &HcConfig) -> Result<HcWeights, String> {
    let (dim, lr) = (cfg.dim(), cfg.low_rank);
    let norm = load_norm(gpu, g, "output_hc_norm.weight", dim)?;
    let (down, down_kind) = load_matrix(gpu, g, "output_hc_down.weight", dim, lr)?;
    let (up, up_kind) = load_matrix(gpu, g, "output_hc_up.weight", lr, dim)?;
    Ok(HcWeights { norm, down, down_kind, down_rows: lr, up, up_kind })
}

/// Device scratch for up to `max_t` tokens. Allocate once and reuse.
pub struct HcScratch {
    pub max_t: usize,
    pub(crate) xn: DeviceBuf,
    pub(crate) li: DeviceBuf,
    pub(crate) lo: DeviceBuf,
    pub(crate) gate: DeviceBuf,
    pub(crate) part: DeviceBuf,
}

impl HcScratch {
    pub fn new(gpu: &Gpu, cfg: &HcConfig, max_t: usize) -> Result<Self, String> {
        let (dim, lr, hc) = (cfg.dim(), cfg.low_rank, cfg.hc);
        Ok(Self {
            max_t,
            xn: gpu.alloc(max_t * dim * 4)?,
            li: gpu.alloc(max_t * (lr + hc) * 4)?,
            lo: gpu.alloc(max_t * lr * 4)?,
            gate: gpu.alloc(max_t * dim * 4)?,
            part: gpu.alloc(split_scratch_bytes(lr + hc, max_t, DOWN_KS).max(4))?,
        })
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        gpu.free(self.xn)?;
        gpu.free(self.li)?;
        gpu.free(self.lo)?;
        gpu.free(self.gate)?;
        gpu.free(self.part)
    }
}

fn grid_for(total: usize) -> [u32; 3] {
    [(total as u32).div_ceil(BLOCK).max(1), 1, 1]
}

fn check_t(scratch: &HcScratch, t: usize) -> Result<(), String> {
    if t == 0 || t > scratch.max_t {
        return Err(format!("token count {t} outside 1..={}", scratch.max_t));
    }
    Ok(())
}

/// Broadcast `emb` `[T, n_embd]` into the streams `out` `[T, hc, n_embd]`.
pub fn hc_init(gpu: &Gpu, cfg: &HcConfig, t: usize, emb: CUdeviceptr, out: CUdeviceptr, s: &Stream) -> Result<(), String> {
    let total = t * cfg.dim();
    gpu.launch("hc", "hc_init", grid_for(total), [BLOCK, 1, 1], 0, s,
               &[Arg::Ptr(emb), Arg::Ptr(out), Arg::I32(t as i32), Arg::I32(cfg.n_embd as i32), Arg::I32(cfg.hc as i32)])
}

/// `out[t,s,c] = x[t,s,c] + block[t,c] * 2 * sigmoid(inject[t,s])`. `out` may equal `x`.
pub fn hc_combine(gpu: &Gpu, cfg: &HcConfig, t: usize, x: CUdeviceptr, block_out: CUdeviceptr, inject: CUdeviceptr,
                  out: CUdeviceptr, s: &Stream) -> Result<(), String> {
    let total = t * cfg.dim();
    gpu.launch("hc", "hc_combine", grid_for(total), [BLOCK, 1, 1], 0, s,
               &[Arg::Ptr(x), Arg::Ptr(block_out), Arg::Ptr(inject), Arg::Ptr(out),
                 Arg::I32(t as i32), Arg::I32(cfg.n_embd as i32), Arg::I32(cfg.hc as i32)])
}

/// Attention/FFN hc mix: `x` `[T, hc, n]` -> `mixed` `[T, n]` (sub-block input) and `inject` `[T, hc]` (for `hc_combine`).
pub fn hc_mix(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, scratch: &HcScratch, t: usize, x: CUdeviceptr,
              mixed: CUdeviceptr, inject: CUdeviceptr, s: &Stream) -> Result<(), String> {
    if w.down_rows != cfg.low_rank + cfg.hc {
        return Err("hc_mix needs the P_down_inject weights (low_rank + hc rows)".into());
    }
    mix_dispatch(gpu, cfg, w, scratch, t, x, mixed, Some(inject), s, false)
}

/// `hc_mix` on the fused path whatever the token count (for the equivalence tests).
#[allow(clippy::too_many_arguments)]
pub fn hc_mix_fused(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, scratch: &HcScratch, t: usize, x: CUdeviceptr,
                    mixed: CUdeviceptr, inject: CUdeviceptr, s: &Stream) -> Result<(), String> {
    mix_dispatch(gpu, cfg, w, scratch, t, x, mixed, Some(inject), s, true)
}

/// Output head mixer: `x` `[T, hc, n]` -> `out` `[T, n]`. No inject.
pub fn hc_head(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, scratch: &HcScratch, t: usize, x: CUdeviceptr,
               out: CUdeviceptr, s: &Stream) -> Result<(), String> {
    if w.down_rows != cfg.low_rank {
        return Err("hc_head needs the output_hc_down weights (low_rank rows)".into());
    }
    mix_dispatch(gpu, cfg, w, scratch, t, x, out, None, s, false)
}

#[allow(clippy::too_many_arguments)]
fn mix_core(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, scratch: &HcScratch, t: usize, x: CUdeviceptr,
            mixed: CUdeviceptr, inject: Option<CUdeviceptr>, s: &Stream) -> Result<(), String> {
    check_t(scratch, t)?;
    let (dim, lr, hc, n) = (cfg.dim(), cfg.low_rank, cfg.hc, cfg.n_embd);
    let (xn, li, lo, gate) = (scratch.xn.ptr, scratch.li.ptr, scratch.lo.ptr, scratch.gate.ptr);
    let rows_down = w.down_rows;

    // 1. grouped RMS norm, one block per (token, stream)
    gpu.launch("hc", "hc_rms_norm", [hc as u32, t as u32, 1], [BLOCK, 1, 1], 0, s,
               &[Arg::Ptr(x), Arg::Ptr(w.norm.ptr()), Arg::Ptr(xn), Arg::I32(n as i32), Arg::I32(hc as i32),
                 Arg::F32(cfg.eps)])?;

    // 2. down projection, one GEMV per token: li[t] = W_down xn[t]
    for tok in 0..t {
        gemv(gpu, w.down_kind, w.down.ptr(), xn + (tok * dim * 4) as u64, li + (tok * rows_down * 4) as u64,
             rows_down, dim, s)?;
    }

    // 3. scale by 1/hc, lo = silu(li[..lr]), inject = li[lr..]
    let with_inject = inject.is_some();
    let inject_ptr = inject.unwrap_or(0);
    let width = lr + if with_inject { hc } else { 0 };
    gpu.launch("hc", "hc_down_split", grid_for(t * width), [BLOCK, 1, 1], 0, s,
               &[Arg::Ptr(li), Arg::Ptr(lo), Arg::Ptr(inject_ptr), Arg::I32(t as i32), Arg::I32(lr as i32),
                 Arg::I32(hc as i32), Arg::I32(rows_down as i32), Arg::I32(with_inject as i32)])?;

    // 4. up projection, one GEMV per token: gate[t] = W_up lo[t]
    for tok in 0..t {
        gemv(gpu, w.up_kind, w.up.ptr(), lo + (tok * lr * 4) as u64, gate + (tok * dim * 4) as u64, dim, lr, s)?;
    }

    // 5. mixed[t,c] = (1/hc) sum_s xn[t,s,c] * sigmoid(gate[t,s,c])
    gpu.launch("hc", "hc_gated_mean", [(n as u32).div_ceil(128), t as u32, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(xn), Arg::Ptr(gate), Arg::Ptr(mixed), Arg::I32(n as i32), Arg::I32(hc as i32)])
}

/// Fused path (Q8_0 down and up, as stored in the GGUF): RMS norm, the down projection as one batched GEMM over the
/// rows (`gemm_b`, weights read once per call), then `hc_up_gate_q8` (silu, up GEMV, gated mean and inject in one
/// launch). Otherwise the unfused per-row path (`mix_core`).
#[allow(clippy::too_many_arguments)]
fn mix_dispatch(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, scratch: &HcScratch, t: usize, x: CUdeviceptr,
                mixed: CUdeviceptr, inject: Option<CUdeviceptr>, s: &Stream, force: bool) -> Result<(), String> {
    if !fused_ok(cfg, w) || (!force && t < FUSE_MIN_T) {
        return mix_core(gpu, cfg, w, scratch, t, x, mixed, inject, s);
    }
    check_t(scratch, t)?;
    launch_norm(gpu, cfg, w, t, x, scratch.xn.ptr, s)?;
    mix_projections(gpu, cfg, w, scratch, t, mixed, inject, s)
}

/// Fused path with the preceding `hc_combine` in front: `out = x + block * 2 sigmoid(inject)` and the RMS norm of the
/// new residual in one launch (`hc_combine_norm`), then the same projections as `hc_mix` (or `hc_head`, when `w` is the
/// output head: then `inject` is read but no inject is written). `out` may equal `x`. The inject buffer is read by the
/// combine before the projections write it, so one buffer serves both. Outputs equal `hc_combine` followed by
/// `hc_mix` / `hc_head` (the combine and norm bit for bit; the GEMM down projection within f32 mma rounding).
#[allow(clippy::too_many_arguments)]
pub fn hc_combine_mix(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, scratch: &HcScratch, t: usize, x: CUdeviceptr,
                      block_out: CUdeviceptr, inject: CUdeviceptr, out: CUdeviceptr, mixed: CUdeviceptr,
                      s: &Stream) -> Result<(), String> {
    combine_mix_impl(gpu, cfg, w, scratch, t, x, block_out, inject, out, mixed, s, false)
}

/// `hc_combine_mix` on the fused path whatever the token count (for the equivalence tests).
#[allow(clippy::too_many_arguments)]
pub fn hc_combine_mix_fused(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, scratch: &HcScratch, t: usize, x: CUdeviceptr,
                            block_out: CUdeviceptr, inject: CUdeviceptr, out: CUdeviceptr, mixed: CUdeviceptr,
                            s: &Stream) -> Result<(), String> {
    combine_mix_impl(gpu, cfg, w, scratch, t, x, block_out, inject, out, mixed, s, true)
}

#[allow(clippy::too_many_arguments)]
fn combine_mix_impl(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, scratch: &HcScratch, t: usize, x: CUdeviceptr,
                    block_out: CUdeviceptr, inject: CUdeviceptr, out: CUdeviceptr, mixed: CUdeviceptr,
                    s: &Stream, force: bool) -> Result<(), String> {
    check_t(scratch, t)?;
    let is_mix = w.down_rows == cfg.low_rank + cfg.hc;
    let is_head = w.down_rows == cfg.low_rank;
    if !is_mix && !is_head {
        return Err(format!("hc_combine_mix: down weights have {} rows", w.down_rows));
    }
    let n = cfg.n_embd;
    if !fused_ok(cfg, w) || (!force && t < FUSE_MIN_T) {
        hc_combine(gpu, cfg, t, x, block_out, inject, out, s)?;
        let inj = if is_mix { Some(inject) } else { None };
        return mix_core(gpu, cfg, w, scratch, t, out, mixed, inj, s);
    }
    gpu.launch("hc", "hc_combine_norm", [cfg.hc as u32, t as u32, 1], [BLOCK, 1, 1], 0, s,
               &[Arg::Ptr(x), Arg::Ptr(block_out), Arg::Ptr(inject), Arg::Ptr(out), Arg::Ptr(w.norm.ptr()),
                 Arg::Ptr(scratch.xn.ptr), Arg::I32(n as i32), Arg::I32(cfg.hc as i32), Arg::F32(cfg.eps)])?;
    let inj = if is_mix { Some(inject) } else { None };
    mix_projections(gpu, cfg, w, scratch, t, mixed, inj, s)
}

/// Unfused reference of `hc_mix` (per-row GEMVs). Kept for the equivalence tests and the benchmark.
#[allow(clippy::too_many_arguments)]
pub fn hc_mix_unfused(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, scratch: &HcScratch, t: usize, x: CUdeviceptr,
                      mixed: CUdeviceptr, inject: CUdeviceptr, s: &Stream) -> Result<(), String> {
    mix_core(gpu, cfg, w, scratch, t, x, mixed, Some(inject), s)
}

/// Unfused reference of `hc_combine_mix`: `hc_combine` then `mix_core` (per-row GEMVs).
#[allow(clippy::too_many_arguments)]
pub fn hc_combine_mix_unfused(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, scratch: &HcScratch, t: usize, x: CUdeviceptr,
                              block_out: CUdeviceptr, inject: CUdeviceptr, out: CUdeviceptr, mixed: CUdeviceptr,
                              s: &Stream) -> Result<(), String> {
    check_t(scratch, t)?;
    hc_combine(gpu, cfg, t, x, block_out, inject, out, s)?;
    let inj = if w.down_rows == cfg.low_rank + cfg.hc { Some(inject) } else { None };
    mix_core(gpu, cfg, w, scratch, t, out, mixed, inj, s)
}

fn fused_ok(cfg: &HcConfig, w: &HcWeights) -> bool {
    w.down_kind == WKind::Q8_0 && w.up_kind == WKind::Q8_0 && cfg.low_rank == 256 && cfg.hc == 4
        && cfg.n_embd % HC_UP_CB == 0
}

fn launch_norm(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, t: usize, x: CUdeviceptr, xn: CUdeviceptr, s: &Stream)
    -> Result<(), String> {
    let (n, hc) = (cfg.n_embd, cfg.hc);
    gpu.launch("hc", "hc_rms_norm", [hc as u32, t as u32, 1], [BLOCK, 1, 1], 0, s,
               &[Arg::Ptr(x), Arg::Ptr(w.norm.ptr()), Arg::Ptr(xn), Arg::I32(n as i32), Arg::I32(hc as i32),
                 Arg::F32(cfg.eps)])
}

/// Down projection (`gemm_b`, batches of 64 rows), then the fused up / gated-mean kernel. `xn` is `scratch.xn`.
#[allow(clippy::too_many_arguments)]
fn mix_projections(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, scratch: &HcScratch, t: usize, mixed: CUdeviceptr,
                   inject: Option<CUdeviceptr>, s: &Stream) -> Result<(), String> {
    let (dim, lr, hc, n) = (cfg.dim(), cfg.low_rank, cfg.hc, cfg.n_embd);
    let (xn, li) = (scratch.xn.ptr, scratch.li.ptr);
    let rows_down = w.down_rows;
    let mut c0 = 0usize;
    while c0 < t {
        let c = (t - c0).min(64);
        // split-K over the mma path: rows_down / 64 row blocks alone leave the GPU idle (measured: 0.128 ms at B=24 with
        // ks 1, 0.021 ms with ks 8). Small path for one or two tokens.
        let (path, ks) = if c <= 2 { (Path::Small, 1) } else { (Path::Mma, DOWN_KS) };
        gemm_b_split(gpu, path, w.down_kind, w.down.ptr(), xn + (c0 * dim * 4) as u64,
                     li + (c0 * rows_down * 4) as u64, scratch.part.ptr, rows_down, dim, c, ks, s)?;
        c0 += c;
    }
    let with_inject = inject.is_some();
    gpu.launch("hc", "hc_up_gate_q8", [(n / HC_UP_CB) as u32, 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(li), Arg::I32(rows_down as i32), Arg::Ptr(xn), Arg::Ptr(w.up.ptr()), Arg::Ptr(mixed),
                 Arg::Ptr(inject.unwrap_or(0)), Arg::I32(t as i32), Arg::I32(n as i32), Arg::I32(hc as i32),
                 Arg::I32(lr as i32), Arg::I32(with_inject as i32)])
}

const HC_UP_CB: usize = 8; // columns per block in hc_up_gate_q8
const DOWN_KS: usize = 16; // split-K of the down projection on the mma path
/// Below this token count the per-row GEMV path is faster (measured: B=2 unfused 0.041 ms, fused 0.050 ms; B=3 0.056 vs 0.045).
const FUSE_MIN_T: usize = 3;

/// Unfused reference of `hc_head` (per-row GEMVs). Kept for the equivalence tests and the benchmark.
pub fn hc_head_unfused(gpu: &Gpu, cfg: &HcConfig, w: &HcWeights, scratch: &HcScratch, t: usize, x: CUdeviceptr,
                       out: CUdeviceptr, s: &Stream) -> Result<(), String> {
    mix_core(gpu, cfg, w, scratch, t, x, out, None, s)
}
