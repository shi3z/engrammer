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

// ---------------------------------------------------------------------------------------------------------------
// Batched projections for any weight kind, and the hyper-connection mix over T rows with batched down/up projections.

/// Tokens per `gemm_b` launch (its batch limit) and per MoE chunk of the prefill path (`moe_b` batch limit).
pub const GEMM_B_CHUNK: usize = 64;
pub const MOE_CHUNK: usize = 64;
/// Tokens per MoE chunk through the expert cache (its pair capacity is MAX_BATCH * n_expert_used = 256).
pub const MOE_CHUNK_CACHED: usize = 32;
/// `moe_b` f32 threshold used by the prefill path: at most 64 pairs per expert, so every expert takes the f32 path,
/// which is bitwise equal to the per-pair kernels (see moe_b.rs).
pub const MOE_F32_TH: u32 = 64;

/// Y[t][rows] = X[t][k] * W^T for any weight kind: `gemm` (tiled, exact) when the kind and shape allow it, else `gemm_b`
/// in chunks of `GEMM_B_CHUNK` tokens (F32, BF16, and rows not a multiple of 64, e.g. the hc mixer). Queues on `s`.
pub fn project(gpu: &Gpu, s: &Stream, kind: WKind, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, rows: usize, k: usize,
               t: usize) -> Result<(), String> {
    let tiled = match kind {
        WKind::Q8_0 => rows % ROWS_PER_TILE == 0 && k % 128 == 0,
        WKind::Q4K | WKind::Q5K | WKind::Q6K => rows % ROWS_PER_TILE == 0 && k % 256 == 0,
        WKind::F32 | WKind::BF16 => false,
    };
    if tiled {
        return gemm(gpu, kind, w, x, y, rows, k, t, s);
    }
    let mut c0 = 0;
    while c0 < t {
        let c = (t - c0).min(GEMM_B_CHUNK);
        crate::gemm_b::gemm_b(gpu, kind, w, x + (c0 * k * 4) as u64, y + (c0 * rows * 4) as u64, rows, k, c, s)?;
        c0 += c;
    }
    Ok(())
}

/// Scratch of `hc_mix_pf` for up to `max_t` tokens (same layout as hc::HcScratch).
pub struct HcPfScratch {
    pub max_t: usize,
    xn: DeviceBuf,
    li: DeviceBuf,
    lo: DeviceBuf,
    gate: DeviceBuf,
}

impl HcPfScratch {
    pub fn new(gpu: &Gpu, cfg: &engrammer_model::hyperconnection::HcConfig, max_t: usize) -> Result<Self, String> {
        let (dim, lr, hc) = (cfg.dim(), cfg.low_rank, cfg.hc);
        Ok(Self {
            max_t,
            xn: gpu.alloc(max_t * dim * 4)?,
            li: gpu.alloc(max_t * (lr + hc) * 4)?,
            lo: gpu.alloc(max_t * lr * 4)?,
            gate: gpu.alloc(max_t * dim * 4)?,
        })
    }
}

/// `hc::hc_mix` over `t` rows with the down and up projections as `project` GEMMs (hc::hc_mix issues one GEMV per row).
/// Same kernels and math for the rest. `x` `[T, hc, n]` -> `mixed` `[T, n]`, `inject` `[T, hc]`.
#[allow(clippy::too_many_arguments)]
pub fn hc_mix_pf(gpu: &Gpu, cfg: &engrammer_model::hyperconnection::HcConfig, w: &crate::hc::HcWeights, sc: &HcPfScratch,
                 t: usize, x: CUdeviceptr, mixed: CUdeviceptr, inject: CUdeviceptr, s: &Stream) -> Result<(), String> {
    if t == 0 || t > sc.max_t {
        return Err(format!("hc_mix_pf: token count {t} outside 1..={}", sc.max_t));
    }
    if w.down_rows != cfg.low_rank + cfg.hc {
        return Err("hc_mix_pf needs the P_down_inject weights (low_rank + hc rows)".into());
    }
    let (dim, lr, hc, n) = (cfg.dim(), cfg.low_rank, cfg.hc, cfg.n_embd);
    let rows_down = w.down_rows;
    let grid = |total: usize| [(total as u32).div_ceil(256).max(1), 1, 1];
    gpu.launch("hc", "hc_rms_norm", [hc as u32, t as u32, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(x), Arg::Ptr(w.norm.ptr()), Arg::Ptr(sc.xn.ptr), Arg::I32(n as i32), Arg::I32(hc as i32),
                 Arg::F32(cfg.eps)])?;
    project(gpu, s, w.down_kind, w.down.ptr(), sc.xn.ptr, sc.li.ptr, rows_down, dim, t)?;
    gpu.launch("hc", "hc_down_split", grid(t * (lr + hc)), [256, 1, 1], 0, s,
               &[Arg::Ptr(sc.li.ptr), Arg::Ptr(sc.lo.ptr), Arg::Ptr(inject), Arg::I32(t as i32), Arg::I32(lr as i32),
                 Arg::I32(hc as i32), Arg::I32(rows_down as i32), Arg::I32(1)])?;
    project(gpu, s, w.up_kind, w.up.ptr(), sc.lo.ptr, sc.gate.ptr, dim, lr, t)?;
    gpu.launch("hc", "hc_gated_mean", [(n as u32).div_ceil(128), t as u32, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(sc.xn.ptr), Arg::Ptr(sc.gate.ptr), Arg::Ptr(mixed), Arg::I32(n as i32), Arg::I32(hc as i32)])
}

// ---------------------------------------------------------------------------------------------------------------
// Full attention with GEMM projections. Same kernel sequence as `FullAttnLayer::forward` (module "fullattn"); the
// per-token GEMV loops of the projections (q, k, v, indexer q/k, output) are `project` GEMMs. The scratch is owned
// here because the fullattn scratch fields are private to fullattn.rs.

/// Activation scratch of `fullattn_pf` for up to `max_tokens` tokens and `max_ctx` positions (same layout as
/// fullattn::FullAttnScratch).
pub struct AttnPfScratch {
    pub max_tokens: usize,
    pub max_ctx: usize,
    max_blocks: usize,
    qf: DeviceBuf,
    q: DeviceBuf,
    kraw: DeviceBuf,
    kn: DeviceBuf,
    vraw: DeviceBuf,
    iqraw: DeviceBuf,
    iq: DeviceBuf,
    ikraw: DeviceBuf,
    scores: DeviceBuf,
    mask: DeviceBuf,
    attn: DeviceBuf,
    pages: DeviceBuf,
}

impl AttnPfScratch {
    pub fn new(gpu: &Gpu, cfg: &engrammer_model::full_attention::FullAttnConfig, page_size: usize, max_tokens: usize,
               max_ctx: usize) -> Result<Self, String> {
        let f = |n: usize| gpu.alloc(n.max(1) * 4);
        let qw = cfg.n_head * cfg.head_dim;
        let kvw = cfg.n_head_kv * cfg.head_dim;
        let iqw = cfg.idx_n_head * cfg.idx_dim;
        let max_blocks = if cfg.kpool > 0 { (max_ctx / cfg.kpool).max(1) } else { 1 };
        let ix = cfg.kpool > 0;
        Ok(Self {
            max_tokens,
            max_ctx,
            max_blocks,
            qf: f(max_tokens * 2 * qw)?,
            q: f(max_tokens * qw)?,
            kraw: f(max_tokens * kvw)?,
            kn: f(max_tokens * kvw)?,
            vraw: f(max_tokens * kvw)?,
            iqraw: f(if ix { max_tokens * iqw } else { 0 })?,
            iq: f(if ix { max_tokens * iqw } else { 0 })?,
            ikraw: f(if ix { max_tokens * cfg.idx_dim } else { 0 })?,
            scores: f(if ix { max_tokens * max_blocks } else { 0 })?,
            mask: gpu.alloc((if ix { max_tokens * max_blocks } else { 0 }).max(1))?,
            attn: f(max_tokens * qw)?,
            pages: gpu.alloc(max_ctx.div_ceil(page_size) * 4)?,
        })
    }
}

/// `FullAttnLayer::forward` for `t` tokens at `start_pos` with the projections as GEMMs. `x` and `y` are device buffers
/// of t * n_embd f32. Queues on `s`; no synchronisation. Same checks and kernels as fullattn.rs.
#[allow(clippy::too_many_arguments)]
pub fn fullattn_pf(gpu: &Gpu, s: &Stream, fa: &crate::fullattn::FullAttnLayer, pool: &mut crate::fullattn::KvPool,
                   table: &mut crate::fullattn::PageTable, sc: &mut AttnPfScratch, start_pos: usize, t: usize,
                   x: CUdeviceptr, y: CUdeviceptr) -> Result<(), String> {
    use crate::mem::DeviceTensor;
    let c = &fa.cfg;
    if t == 0 {
        return Ok(());
    }
    if t > sc.max_tokens || start_pos + t > sc.max_ctx {
        return Err(format!("fullattn_pf: {t} tokens at {start_pos} exceed scratch ({} tokens, {} positions)", sc.max_tokens, sc.max_ctx));
    }
    if start_pos > table.len() {
        return Err(format!("start position {start_pos} beyond sequence length {}", table.len()));
    }
    let pc = pool.cfg;
    let kvw = c.n_head_kv * c.head_dim;
    if pc.page_size != table.page_size() || fa.kv_layer >= pc.n_layers || pc.kv_dim() != kvw
        || (c.kpool > 0 && pc.idx_dim != c.idx_dim) || (c.kpool > 0 && pc.page_size % c.kpool != 0)
    {
        return Err("page store does not match this layer".into());
    }
    let ix = fa.w.indexer.as_ref();
    if c.kpool > 0 && ix.is_none() {
        return Err("QSA layer without indexer weights".into());
    }
    table.reserve(gpu, pool, s, start_pos + t)?;
    let pages: Vec<u32> = table.pages().to_vec();
    gpu.h2d_async(sc.pages.ptr, pages.as_ptr() as *const u8, pages.len() * 4, s)?;

    let ne = c.n_embd;
    let hd = c.head_dim;
    let qw = c.n_head * hd;
    let qf_w = 2 * qw;
    let iqw = c.idx_n_head * c.idx_dim;
    let kind = |d: &DeviceTensor, n: &str| d.wkind().ok_or_else(|| format!("{n}: no GEMV kernel for this type"));
    let at = |b: &DeviceBuf, off: usize| b.ptr + (off * 4) as u64;
    let w = &fa.w;

    // 1. projections as GEMMs over the t tokens
    project(gpu, s, kind(&w.wq, "attn_q")?, w.wq.ptr(), x, sc.qf.ptr, qf_w, ne, t)?;
    project(gpu, s, kind(&w.wk, "attn_k")?, w.wk.ptr(), x, sc.kraw.ptr, kvw, ne, t)?;
    project(gpu, s, kind(&w.wv, "attn_v")?, w.wv.ptr(), x, sc.vraw.ptr, kvw, ne, t)?;
    if let Some(ix) = ix {
        project(gpu, s, kind(&ix.q_proj, "indexer.q_proj")?, ix.q_proj.ptr(), x, sc.iqraw.ptr, iqw, ne, t)?;
        project(gpu, s, kind(&ix.k_proj, "indexer.k_proj")?, ix.k_proj.ptr(), x, sc.ikraw.ptr, c.idx_dim, ne, t)?;
    }
    let (ps, pf, sf) = (pc.page_size as i32, pc.page_floats() as i64, pc.slot_floats() as i32);
    let layer = fa.kv_layer as i32;
    let (nr, fb, eps) = (c.n_rot as i32, c.freq_base, c.rms_eps);
    let p0 = start_pos as i32;
    let tt = t as u32;
    let launch = |name: &str, grid: [u32; 3], block: u32, args: &[Arg]| gpu.launch("fullattn", name, grid, [block, 1, 1], 0, s, args);

    // 2. per-head RMSNorm + RoPE
    launch("fa_norm_rope", [tt, c.n_head as u32, 1], 256, &[
        Arg::Ptr(sc.qf.ptr), Arg::I64(qf_w as i64), Arg::I64(hd as i64 * 2),
        Arg::Ptr(w.q_norm.ptr()), Arg::Ptr(sc.q.ptr), Arg::I64(qw as i64), Arg::I64(hd as i64),
        Arg::I32(hd as i32), Arg::I32(nr), Arg::I32(p0), Arg::F32(fb), Arg::F32(eps),
    ])?;
    launch("fa_norm_rope", [tt, c.n_head_kv as u32, 1], 256, &[
        Arg::Ptr(sc.kraw.ptr), Arg::I64(kvw as i64), Arg::I64(hd as i64),
        Arg::Ptr(w.k_norm.ptr()), Arg::Ptr(sc.kn.ptr), Arg::I64(kvw as i64), Arg::I64(hd as i64),
        Arg::I32(hd as i32), Arg::I32(nr), Arg::I32(p0), Arg::F32(fb), Arg::F32(eps),
    ])?;
    if let Some(ix) = ix {
        launch("fa_norm_rope", [tt, c.idx_n_head as u32, 1], 256, &[
            Arg::Ptr(sc.iqraw.ptr), Arg::I64(iqw as i64), Arg::I64(c.idx_dim as i64),
            Arg::Ptr(ix.q_norm.ptr()), Arg::Ptr(sc.iq.ptr), Arg::I64(iqw as i64), Arg::I64(c.idx_dim as i64),
            Arg::I32(c.idx_dim as i32), Arg::I32(nr), Arg::I32(p0), Arg::F32(fb), Arg::F32(eps),
        ])?;
    }

    // 3. write K, V and the raw indexer key into the pool
    let idx_dim = if ix.is_some() { c.idx_dim as i32 } else { 0 };
    let ikraw_ptr = if ix.is_some() { sc.ikraw.ptr } else { sc.kn.ptr };
    launch("fa_store_kv", [tt, 1, 1], 256, &[
        Arg::Ptr(sc.kn.ptr), Arg::Ptr(sc.vraw.ptr), Arg::Ptr(ikraw_ptr), Arg::Ptr(pool.buf.ptr),
        Arg::Ptr(sc.pages.ptr), Arg::I32(ps), Arg::I64(pf), Arg::I32(sf), Arg::I32(layer), Arg::I32(kvw as i32),
        Arg::I32(idx_dim), Arg::I32(p0),
    ])?;

    if c.kpool > 0 {
        let kp = c.kpool;
        let kp_i = kp as i32;
        // 4. pooled keys of the blocks completed by this call
        let (b_lo, b_hi) = (start_pos / kp, (start_pos + t) / kp);
        if b_hi > b_lo {
            launch("fa_pool_keys", [(b_hi - b_lo) as u32, 1, 1], 128, &[
                Arg::Ptr(pool.buf.ptr), Arg::Ptr(sc.pages.ptr), Arg::I32(ps), Arg::I64(pf), Arg::I32(sf),
                Arg::I32(layer), Arg::I32(kvw as i32), Arg::I32(c.idx_dim as i32), Arg::I32(kp_i), Arg::I32(nr),
                Arg::F32(fb), Arg::F32(eps), Arg::Ptr(ix.unwrap().k_norm.ptr()), Arg::I32(b_lo as i32),
            ])?;
        }
        // 5. indexer scores and top-k selection
        let nb_max = (start_pos + t) / kp;
        let idx_scale = 1.0f32 / (c.idx_dim as f32).sqrt();
        let grid_y = nb_max.div_ceil(128).max(1) as u32;
        launch("fa_scores", [tt, grid_y, 1], 128, &[
            Arg::Ptr(sc.iq.ptr), Arg::Ptr(pool.buf.ptr), Arg::Ptr(sc.pages.ptr), Arg::I32(ps), Arg::I64(pf),
            Arg::I32(sf), Arg::I32(layer), Arg::I32(kvw as i32), Arg::I32(c.idx_dim as i32),
            Arg::I32(c.idx_n_head as i32), Arg::I32(kp_i), Arg::I32(p0), Arg::I32(sc.max_blocks as i32),
            Arg::F32(idx_scale), Arg::Ptr(sc.scores.ptr),
        ])?;
        let budget = (c.top_k / kp) as i32;
        launch("fa_select", [tt, 1, 1], 256, &[
            Arg::Ptr(sc.scores.ptr), Arg::Ptr(sc.mask.ptr), Arg::I32(sc.max_blocks as i32), Arg::I32(p0),
            Arg::I32(kp_i), Arg::I32(budget),
        ])?;
    }

    // 6. attention over the selected keys, then the output projection as one GEMM
    let mask_ptr = if c.kpool > 0 { sc.mask.ptr } else { sc.pages.ptr };
    launch("fa_attn", [tt, c.n_head as u32, 1], hd as u32, &[
        Arg::Ptr(sc.q.ptr), Arg::Ptr(sc.qf.ptr), Arg::Ptr(pool.buf.ptr), Arg::Ptr(sc.pages.ptr),
        Arg::Ptr(mask_ptr), Arg::Ptr(sc.attn.ptr), Arg::I32(ps), Arg::I64(pf), Arg::I32(sf), Arg::I32(layer),
        Arg::I32(c.n_head as i32), Arg::I32(c.n_head_kv as i32), Arg::I32(hd as i32), Arg::I32(kvw as i32),
        Arg::I32(c.kpool as i32), Arg::I32(p0), Arg::I32(sc.max_blocks as i32), Arg::F32(c.kq_scale()),
    ])?;
    project(gpu, s, kind(&w.wo, "attn_output")?, w.wo.ptr(), at(&sc.attn, 0), y, ne, qw, t)
}
