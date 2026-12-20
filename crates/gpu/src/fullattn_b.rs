//! Batched decode (one new token per sequence) of one QSA full-attention layer: B sequences, one set of launches per
//! stage, independent of B. Same math as `fullattn::FullAttnLayer::forward` with t = 1. Kernels: kernels/cuda/fullattn_b.cu
//! (module "fullattn_b").
//!
//! Data (all device memory, allocated once by the caller):
//! - `BatchTables`: seq_len[B] (i32, length after this token) and seq_pages[B][max_pages] (u32, physical pages, row-major).
//!   Both are rewritten per step by `upload` (one H2D copy). Pages must already be reserved for seq_len[b] positions.
//! - `KvPool` (fullattn.rs): the shared page pool, same byte layout as the single-sequence path.
//! - `BatchScratch`: compact per-row inputs (qf, kraw, vraw, iqraw, ikraw: the projected q with gate, k, v, indexer q and
//!   indexer k; filled by the caller or by `project_rows`), the normalized activations, scores, the block mask, and the
//!   gated attention output `attn[B][n_head * head_dim]` (`out_rows` maps it to [B][n_embd]).
//!
//! `decode` queues 6 launches whatever B is. `project_rows` (5 GEMVs per row) and `out_rows` (1 per row) are per-row
//! placeholders for the batched GEMM of the W1 kernel family.
use engrammer_backend_cuda::runtime::{Arg, Gpu, PinnedBuf, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_model::full_attention::FullAttnConfig;

use crate::fullattn::{FullAttnLayer, KvPool};
use crate::gemv::{gemv, WKind};
use crate::mem::DeviceTensor;

const MOD: &str = "fullattn_b";

fn kind_of(t: &DeviceTensor, name: &str) -> Result<WKind, String> {
    t.wkind().ok_or_else(|| format!("{name}: no GEMV kernel for this type"))
}

/// Per-sequence device tables: seq_len[max_b] (i32) followed by seq_pages[max_b][max_pages] (u32), one allocation.
pub struct BatchTables {
    pub max_b: usize,
    pub max_pages: usize,
    pub page_size: usize,
    buf: DeviceBuf,
    /// Pinned staging of the whole table region (the H2D copy of a step reads it; see `upload`).
    stage: PinnedBuf,
}

impl BatchTables {
    pub fn new(gpu: &Gpu, max_b: usize, max_pages: usize, page_size: usize) -> Result<Self, String> {
        let bytes = max_b * 4 + max_b * max_pages * 4;
        let buf = gpu.alloc(bytes)?;
        let stage = gpu.pinned(bytes)?;
        Ok(Self { max_b, max_pages, page_size, buf, stage })
    }

    /// Device pointer of seq_len[max_b] (i32).
    pub fn len_ptr(&self) -> CUdeviceptr {
        self.buf.ptr
    }

    /// Device pointer of seq_pages[max_b][max_pages] (u32).
    pub fn pages_ptr(&self) -> CUdeviceptr {
        self.buf.ptr + (self.max_b * 4) as u64
    }

    /// Writes the step's tables with one H2D copy from the pinned staging buffer. `lens[b]` = seq_len after this token;
    /// `pages[b]` = physical pages of sequence b (at least ceil(lens[b] / page_size) entries). Rows >= lens.len() are not
    /// read by the kernels. The staging buffer is rewritten here: the previous step's copy must have completed (its
    /// stream synchronized) before the next `upload`.
    pub fn upload(&mut self, gpu: &Gpu, s: &Stream, lens: &[usize], pages: &[&[u32]]) -> Result<(), String> {
        let b = lens.len();
        if b != pages.len() || b > self.max_b {
            return Err(format!("upload: {b} lengths, {} page rows, capacity {}", pages.len(), self.max_b));
        }
        let bytes = self.max_b * 4 + b * self.max_pages * 4;
        let st = self.stage.as_mut_slice();
        for (i, &l) in lens.iter().enumerate() {
            st[i * 4..i * 4 + 4].copy_from_slice(&(l as i32).to_le_bytes());
        }
        let base = self.max_b * 4;
        for (i, row) in pages.iter().enumerate() {
            if row.len() > self.max_pages || lens[i].div_ceil(self.page_size) > row.len() {
                return Err(format!("sequence {i}: {} pages for length {}", row.len(), lens[i]));
            }
            for (j, p) in row.iter().enumerate() {
                let o = base + (i * self.max_pages + j) * 4;
                st[o..o + 4].copy_from_slice(&p.to_le_bytes());
            }
        }
        gpu.h2d_async(self.buf.ptr, self.stage.as_slice().as_ptr(), bytes, s)
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        gpu.free(self.buf)
    }
}

/// Activation buffers for up to `max_b` sequences and `max_len` positions. Row b of each input starts at b * width.
pub struct BatchScratch {
    pub max_b: usize,
    pub max_len: usize,
    /// Stride (in blocks) of the score and mask rows: max_len / kpool.
    pub max_blocks: usize,
    /// Raw attn_q output [B][2 * n_head * head_dim] (query then gate, per head).
    pub qf: DeviceBuf,
    /// Raw key projection [B][n_head_kv * head_dim].
    pub kraw: DeviceBuf,
    /// Raw value projection [B][n_head_kv * head_dim].
    pub vraw: DeviceBuf,
    /// Raw indexer query projection [B][idx_n_head * idx_dim].
    pub iqraw: DeviceBuf,
    /// Raw indexer key projection [B][idx_dim].
    pub ikraw: DeviceBuf,
    /// Output of `decode`: gated attention [B][n_head * head_dim].
    pub attn: DeviceBuf,
    q: DeviceBuf,
    kn: DeviceBuf,
    iq: DeviceBuf,
    scores: DeviceBuf,
    mask: DeviceBuf,
}

impl BatchScratch {
    pub fn new(gpu: &Gpu, c: &FullAttnConfig, max_b: usize, max_len: usize) -> Result<Self, String> {
        if c.kpool == 0 {
            return Err("fullattn_b: dense layers (kpool 0) are not supported".into());
        }
        let qw = c.n_head * c.head_dim;
        let kvw = c.n_head_kv * c.head_dim;
        let iqw = c.idx_n_head * c.idx_dim;
        let max_blocks = (max_len / c.kpool).max(1);
        let f = |n: usize| gpu.alloc(n.max(1) * 4);
        Ok(Self {
            max_b,
            max_len,
            max_blocks,
            qf: f(max_b * 2 * qw)?,
            kraw: f(max_b * kvw)?,
            vraw: f(max_b * kvw)?,
            iqraw: f(max_b * iqw)?,
            ikraw: f(max_b * c.idx_dim)?,
            attn: f(max_b * qw)?,
            q: f(max_b * qw)?,
            kn: f(max_b * kvw)?,
            iq: f(max_b * iqw)?,
            scores: f(max_b * max_blocks)?,
            mask: gpu.alloc((max_b * max_blocks).max(1))?,
        })
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        for b in [self.qf, self.kraw, self.vraw, self.iqraw, self.ikraw, self.attn, self.q, self.kn, self.iq, self.scores, self.mask] {
            gpu.free(b)?;
        }
        Ok(())
    }
}

fn launch(gpu: &Gpu, s: &Stream, name: &str, grid: [u32; 3], block: u32, args: &[Arg]) -> Result<(), String> {
    gpu.launch(MOD, name, grid, [block, 1, 1], 0, s, args)
}

/// Projections of B rows: x[b] (device [B][n_embd]) -> qf, kraw, vraw, iqraw, ikraw rows b. One GEMV per row and
/// projection (5B launches). Placeholder for the batched GEMM.
pub fn project_rows(layer: &FullAttnLayer, gpu: &Gpu, s: &Stream, x: CUdeviceptr, b: usize, sc: &BatchScratch) -> Result<(), String> {
    let c = &layer.cfg;
    let ne = c.n_embd;
    let qw2 = 2 * c.n_head * c.head_dim;
    let kvw = c.n_head_kv * c.head_dim;
    let ix = layer.w.indexer.as_ref().ok_or("QSA layer without indexer weights")?;
    let iqw = c.idx_n_head * c.idx_dim;
    let (wq, wk, wv) = (&layer.w.wq, &layer.w.wk, &layer.w.wv);
    for i in 0..b {
        let xi = x + (i * ne * 4) as u64;
        gemv(gpu, kind_of(wq, "attn_q")?, wq.ptr(), xi, sc.qf.ptr + (i * qw2 * 4) as u64, qw2, ne, s)?;
        gemv(gpu, kind_of(wk, "attn_k")?, wk.ptr(), xi, sc.kraw.ptr + (i * kvw * 4) as u64, kvw, ne, s)?;
        gemv(gpu, kind_of(wv, "attn_v")?, wv.ptr(), xi, sc.vraw.ptr + (i * kvw * 4) as u64, kvw, ne, s)?;
        gemv(gpu, kind_of(&ix.q_proj, "indexer.q_proj")?, ix.q_proj.ptr(), xi, sc.iqraw.ptr + (i * iqw * 4) as u64, iqw, ne, s)?;
        gemv(gpu, kind_of(&ix.k_proj, "indexer.k_proj")?, ix.k_proj.ptr(), xi, sc.ikraw.ptr + (i * c.idx_dim * 4) as u64, c.idx_dim, ne, s)?;
    }
    Ok(())
}

/// Output projection of B rows: y[b] = wo * attn[b] (device [B][n_embd]). One GEMV per row (B launches).
pub fn out_rows(layer: &FullAttnLayer, gpu: &Gpu, s: &Stream, sc: &BatchScratch, b: usize, y: CUdeviceptr) -> Result<(), String> {
    let c = &layer.cfg;
    let qw = c.n_head * c.head_dim;
    let wo = &layer.w.wo;
    let k = kind_of(wo, "attn_output")?;
    for i in 0..b {
        gemv(gpu, k, wo.ptr(), sc.attn.ptr + (i * qw * 4) as u64, y + (i * c.n_embd * 4) as u64, c.n_embd, qw, s)?;
    }
    Ok(())
}

/// One decode step of the layer for `b` sequences (rows 0..b of the tables and of the scratch inputs). Writes the new
/// K, V and raw indexer key into each sequence's page slot, then computes the gated attention into `sc.attn`.
///
/// `max_len` is a host-side upper bound on seq_len[b] over the batch (it sizes the score grid; the scheduler knows it).
/// Queues 6 launches on `s`; no synchronization and no allocation.
pub fn decode(layer: &FullAttnLayer, gpu: &Gpu, s: &Stream, pool: &KvPool, tables: &BatchTables, sc: &BatchScratch,
              b: usize, max_len: usize) -> Result<(), String> {
    let c = &layer.cfg;
    let kp = c.kpool;
    if kp == 0 {
        return Err("fullattn_b: dense layers (kpool 0) are not supported".into());
    }
    let ix = layer.w.indexer.as_ref().ok_or("QSA layer without indexer weights")?;
    let pc = pool.cfg;
    let hd = c.head_dim;
    if hd > 256 || hd % 32 != 0 || c.idx_dim > 256 || c.n_rot > c.idx_dim || c.n_head % c.n_head_kv != 0
        || c.idx_n_head > 8 || c.idx_n_head * c.idx_dim > 1024
    {
        return Err("fullattn_b: head_dim multiple of 32 and <= 256, idx_dim <= 256, idx_n_head <= 8, idx_n_head * idx_dim <= 1024".into());
    }
    let kvw = c.n_head_kv * hd;
    if pc.page_size != tables.page_size || layer.kv_layer >= pc.n_layers || pc.kv_dim() != kvw
        || pc.idx_dim != c.idx_dim || pc.page_size % kp != 0
    {
        return Err("page store does not match this layer".into());
    }
    if b == 0 {
        return Ok(());
    }
    if b > tables.max_b || b > sc.max_b || max_len == 0 || max_len > sc.max_len || max_len > tables.max_pages * tables.page_size {
        return Err(format!("batch {b} / length {max_len} exceeds tables ({} rows, {} pages) or scratch ({} rows, {} positions)",
                           tables.max_b, tables.max_pages, sc.max_b, sc.max_len));
    }
    let (ps, pf, sf) = (pc.page_size as i32, pc.page_floats() as i64, pc.slot_floats() as i32);
    let layer_i = layer.kv_layer as i32;
    let (nr, fb, eps) = (c.n_rot as i32, c.freq_base, c.rms_eps);
    let (len_p, pages_p, mp) = (tables.len_ptr(), tables.pages_ptr(), tables.max_pages as i32);
    let bb = b as u32;

    // 1. per-head RMSNorm + RoPE of queries, keys and indexer queries (one grid, y selects the segment)
    launch(gpu, s, "fab_norm_rope", [bb, (c.n_head + c.n_head_kv + c.idx_n_head) as u32, 1], 256, &[
        Arg::Ptr(sc.qf.ptr), Arg::Ptr(sc.kraw.ptr), Arg::Ptr(sc.iqraw.ptr),
        Arg::Ptr(layer.w.q_norm.ptr()), Arg::Ptr(layer.w.k_norm.ptr()), Arg::Ptr(ix.q_norm.ptr()),
        Arg::Ptr(sc.q.ptr), Arg::Ptr(sc.kn.ptr), Arg::Ptr(sc.iq.ptr), Arg::Ptr(len_p),
        Arg::I32(c.n_head as i32), Arg::I32(c.n_head_kv as i32), Arg::I32(c.idx_n_head as i32), Arg::I32(hd as i32),
        Arg::I32(c.idx_dim as i32), Arg::I32(nr), Arg::F32(fb), Arg::F32(eps),
    ])?;
    // 2. K, V, raw indexer key of each sequence's new token into its slot
    launch(gpu, s, "fab_store_kv", [bb, 1, 1], 256, &[
        Arg::Ptr(sc.kn.ptr), Arg::Ptr(sc.vraw.ptr), Arg::Ptr(sc.ikraw.ptr), Arg::Ptr(pool.buf.ptr), Arg::Ptr(pages_p),
        Arg::I32(mp), Arg::Ptr(len_p), Arg::I32(ps), Arg::I64(pf), Arg::I32(sf), Arg::I32(layer_i), Arg::I32(kvw as i32),
        Arg::I32(c.idx_dim as i32),
    ])?;
    // 3. pooled key of the block each sequence completes with this token (if any)
    launch(gpu, s, "fab_pool_keys", [bb, 1, 1], 128, &[
        Arg::Ptr(pool.buf.ptr), Arg::Ptr(pages_p), Arg::I32(mp), Arg::Ptr(len_p), Arg::I32(ps), Arg::I64(pf),
        Arg::I32(sf), Arg::I32(layer_i), Arg::I32(kvw as i32), Arg::I32(c.idx_dim as i32), Arg::I32(kp as i32),
        Arg::I32(nr), Arg::F32(fb), Arg::F32(eps), Arg::Ptr(ix.k_norm.ptr()),
    ])?;
    // 4. indexer scores over the completed blocks of each sequence
    let grid_y = (max_len / kp).div_ceil(128).max(1) as u32;
    let idx_scale = 1.0f32 / (c.idx_dim as f32).sqrt();
    launch(gpu, s, "fab_scores", [bb, grid_y, 1], 128, &[
        Arg::Ptr(sc.iq.ptr), Arg::Ptr(pool.buf.ptr), Arg::Ptr(pages_p), Arg::I32(mp), Arg::Ptr(len_p), Arg::I32(ps),
        Arg::I64(pf), Arg::I32(sf), Arg::I32(layer_i), Arg::I32(kvw as i32), Arg::I32(c.idx_dim as i32),
        Arg::I32(c.idx_n_head as i32), Arg::I32(kp as i32), Arg::F32(idx_scale), Arg::I32(sc.max_blocks as i32),
        Arg::Ptr(sc.scores.ptr),
    ])?;
    // 5. top-(top_k / kp) blocks per sequence
    let budget = (c.top_k / kp) as i32;
    launch(gpu, s, "fab_select", [bb, 1, 1], 256, &[
        Arg::Ptr(sc.scores.ptr), Arg::Ptr(sc.mask.ptr), Arg::I32(sc.max_blocks as i32), Arg::Ptr(len_p),
        Arg::I32(kp as i32), Arg::I32(budget),
    ])?;
    // 6. attention over the kept blocks and the tail, gated
    launch(gpu, s, "fab_attn", [bb, c.n_head as u32, 1], 256, &[
        Arg::Ptr(sc.q.ptr), Arg::Ptr(sc.qf.ptr), Arg::Ptr(pool.buf.ptr), Arg::Ptr(pages_p), Arg::I32(mp),
        Arg::Ptr(sc.mask.ptr), Arg::I32(sc.max_blocks as i32), Arg::Ptr(len_p), Arg::Ptr(sc.attn.ptr), Arg::I32(ps),
        Arg::I64(pf), Arg::I32(sf), Arg::I32(layer_i), Arg::I32(c.n_head as i32), Arg::I32(c.n_head_kv as i32),
        Arg::I32(hd as i32), Arg::I32(kvw as i32), Arg::I32(kp as i32), Arg::F32(c.kq_scale()),
    ])?;
    Ok(())
}
