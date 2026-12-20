//! GPU full-attention block (QSA indexer on compress_ratio > 0 layers, plain causal attention otherwise), same math as
//! `engrammer_model::full_attention::FullAttention::forward`. Kernels: kernels/cuda/fullattn.cu (module "fullattn").
//!
//! Pieces owned by the caller, allocated once:
//! - `KvPool`: fixed-capacity device page pool. Byte layout is the CPU `PagePool` layout (f32, see `paged_kv.rs`):
//!   page p at `p * page_floats`, slot (layer, s) at `(layer * page_size + s) * slot_floats`, fields K | V | IdxRaw |
//!   IdxPool. A page exported from the GPU pool (`export_page_host`) can be imported into a CPU `PagePool` unchanged.
//! - `PageTable`: logical page -> physical page, host side. Its page ids are uploaded per call as a small u32 list.
//!   It mirrors `paged_kv::PageTable` for the no-sharing, no-eviction case (no copy-on-write, no `evict_page`).
//! - `FullAttnScratch`: every activation buffer for up to `max_tokens` tokens and `max_ctx` positions.
//!
//! `FullAttnLayer::forward` runs prefill (t > 1) or decode (t = 1) entirely on the device: the activations never return
//! to the host. The only host-to-device traffic is the page-id list. All work is queued on the given stream.
use engrammer_backend_cuda::runtime::{Arg, Gpu, PinnedBuf, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_model::full_attention::paged_kv::{PagedKvConfig, SUPPORTED_PAGE_SIZES};
use engrammer_model::full_attention::{FullAttention, FullAttnConfig};

use crate::gemv::{gemv, WKind};
use crate::mem::{upload_tensor, DeviceTensor};

const MOD: &str = "fullattn";

/// Device-side QSA indexer weights (BF16 projections, F32 norms).
pub struct IndexerDev {
    pub q_proj: DeviceTensor,
    pub k_proj: DeviceTensor,
    pub q_norm: DeviceTensor,
    pub k_norm: DeviceTensor,
}

/// Device-side attention weights of one layer. Projections keep their GGUF block format.
pub struct FullAttnWeightsDev {
    pub wq: DeviceTensor,
    pub wk: DeviceTensor,
    pub wv: DeviceTensor,
    pub wo: DeviceTensor,
    pub q_norm: DeviceTensor,
    pub k_norm: DeviceTensor,
    pub indexer: Option<IndexerDev>,
}

fn kind_of(t: &DeviceTensor, name: &str) -> Result<WKind, String> {
    t.wkind().ok_or_else(|| format!("{name}: no GEMV kernel for this type"))
}

impl FullAttnWeightsDev {
    /// Uploads blk.<il>.* attention tensors (and indexer tensors when kpool > 0). Shapes are checked against `cfg`.
    pub fn load(gpu: &Gpu, g: &mut GgufFile, il: usize, cfg: &FullAttnConfig) -> Result<Self, String> {
        let t = |s: &str| format!("blk.{il}.{s}");
        let hd = cfg.head_dim;
        let ne = cfg.n_embd as u64;
        let up = |g: &mut GgufFile, s: &str, want: &[u64]| -> Result<DeviceTensor, String> {
            let name = t(s);
            let d = upload_tensor(gpu, g, &name)?;
            if d.dims.as_slice() != want {
                return Err(format!("{name}: dims {:?}, expected {want:?}", d.dims));
            }
            Ok(d)
        };
        let wq = up(g, "attn_q.weight", &[ne, (cfg.n_head * 2 * hd) as u64])?;
        let wk = up(g, "attn_k.weight", &[ne, (cfg.n_head_kv * hd) as u64])?;
        let wv = up(g, "attn_v.weight", &[ne, (cfg.n_head_kv * hd) as u64])?;
        let wo = up(g, "attn_output.weight", &[(cfg.n_head * hd) as u64, ne])?;
        let q_norm = up(g, "attn_q_norm.weight", &[hd as u64])?;
        let k_norm = up(g, "attn_k_norm.weight", &[hd as u64])?;
        for (n, d) in [("attn_q", &wq), ("attn_k", &wk), ("attn_v", &wv), ("attn_output", &wo)] {
            kind_of(d, n)?;
        }
        let indexer = if cfg.kpool > 0 {
            let idq = cfg.idx_n_head * cfg.idx_dim;
            let ix = IndexerDev {
                q_proj: up(g, "indexer.q_proj.weight", &[ne, idq as u64])?,
                k_proj: up(g, "indexer.k_proj.weight", &[ne, cfg.idx_dim as u64])?,
                q_norm: up(g, "indexer.q_norm.weight", &[cfg.idx_dim as u64])?,
                k_norm: up(g, "indexer.k_norm.weight", &[cfg.idx_dim as u64])?,
            };
            kind_of(&ix.q_proj, "indexer.q_proj")?;
            kind_of(&ix.k_proj, "indexer.k_proj")?;
            Some(ix)
        } else {
            None
        };
        Ok(Self { wq, wk, wv, wo, q_norm, k_norm, indexer })
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        let mut all = vec![self.wq, self.wk, self.wv, self.wo, self.q_norm, self.k_norm];
        if let Some(ix) = self.indexer {
            all.extend([ix.q_proj, ix.k_proj, ix.q_norm, ix.k_norm]);
        }
        for d in all {
            gpu.free(d.buf)?;
        }
        Ok(())
    }
}

/// Page-store configuration for a layer set (same as `FullAttention::kv_config`).
pub fn kv_config(cfg: &FullAttnConfig, page_size: usize, n_layers: usize) -> Result<PagedKvConfig, String> {
    FullAttention::kv_config(cfg, page_size, n_layers).map_err(|e| e.to_string())
}

/// Fixed-capacity device page pool. One allocation at construction; pages are handed out lowest id first.
pub struct KvPool {
    pub cfg: PagedKvConfig,
    pub capacity: usize,
    pub buf: DeviceBuf,
    free: Vec<u32>,
}

impl KvPool {
    pub fn new(gpu: &Gpu, cfg: PagedKvConfig, capacity: usize) -> Result<Self, String> {
        if !SUPPORTED_PAGE_SIZES.contains(&cfg.page_size) {
            return Err(format!("page size {} not supported", cfg.page_size));
        }
        let buf = gpu.alloc(capacity * cfg.page_bytes())?;
        let free = (0..capacity as u32).rev().collect();
        Ok(Self { cfg, capacity, buf, free })
    }

    pub fn n_free(&self) -> usize {
        self.free.len()
    }

    pub fn page_ptr(&self, p: u32) -> CUdeviceptr {
        self.buf.ptr + (p as u64) * (self.cfg.page_bytes() as u64)
    }

    /// Takes a free page and zeroes it (the CPU pool also starts pages at zero).
    fn alloc(&mut self, gpu: &Gpu, s: &Stream) -> Result<u32, String> {
        let p = self.free.pop().ok_or_else(|| "KV pool exhausted".to_string())?;
        gpu.memset_async(self.page_ptr(p), 0, self.cfg.page_bytes(), s)?;
        Ok(p)
    }

    fn release(&mut self, p: u32) {
        debug_assert!(!self.free.contains(&p));
        self.free.push(p);
    }

    /// Takes a free page without zeroing it (the residency driver overwrites it with a restore, or it is the dummy).
    pub(crate) fn take_raw(&mut self) -> Option<u32> {
        self.free.pop()
    }

    /// Returns a page to the free list (residency driver: after its image was copied to the host).
    pub(crate) fn give(&mut self, p: u32) {
        self.release(p);
    }

    /// Deterministic shuffle of the free list (the relocation test gives restored pages other ids).
    pub(crate) fn shuffle_free(&mut self, mut seed: u64) {
        for i in (1..self.free.len()).rev() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let j = (seed >> 33) as usize % (i + 1);
            self.free.swap(i, j);
        }
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        gpu.free(self.buf)
    }
}

/// Logical page -> physical page for one sequence (no sharing, no eviction).
pub struct PageTable {
    page_size: usize,
    pages: Vec<u32>,
    len: usize,
    /// Residency hook (kernels `fa_hook` etc.): None = every page resident, the unchanged path.
    pub(crate) hook: Option<ResidencyHook>,
}

/// Device state of the page-residency hook of one sequence (docs/VCE.md section 9).
///
/// Residency is per logical page and is shared by all full-attention layers (a page holds every full layer's slots).
/// `resident` is the host mirror of `res`; the device bitmap is the input of `fa_hook`. Evicted logical pages point at
/// `dummy` in the page table; no kernel reads them (their blocks are masked and the indexer reads `shadow`).
pub struct ResidencyHook {
    pub n_layers: usize,
    pub kp: usize,
    pub idx_dim: usize,
    pub max_pages: usize,
    /// Stride of the score, selection and attention-mask rows (equal to FullAttnScratch::max_blocks).
    pub max_blocks: usize,
    pub dummy: u32,
    pub resident: Vec<bool>,
    /// u8 [max_pages]: 1 = resident.
    pub(crate) res: DeviceBuf,
    /// u32 cnt[max_pages] | u32 miss[max_pages] | f32 mass[max_pages], accumulated over the layers of a step.
    pub(crate) stats: DeviceBuf,
    /// u8 [max_blocks]: attention mask of the decode query (selected and resident).
    pub(crate) amask: DeviceBuf,
    /// f32 [n_layers][max_blocks][idx_dim]: pooled indexer keys of every completed block, never paged.
    pub(crate) shadow: DeviceBuf,
    /// Pinned staging for the bitmap upload and the stats download.
    pub(crate) stage_res: PinnedBuf,
    pub(crate) stage_stats: PinnedBuf,
}

impl ResidencyHook {
    pub fn stats_bytes(&self) -> usize {
        self.max_pages * 12
    }
}

impl PageTable {
    pub fn new(page_size: usize) -> Result<Self, String> {
        if !SUPPORTED_PAGE_SIZES.contains(&page_size) {
            return Err(format!("page size {page_size} not supported"));
        }
        Ok(Self { page_size, pages: Vec::new(), len: 0, hook: None })
    }
    pub fn page_size(&self) -> usize {
        self.page_size
    }
    pub fn hook(&self) -> Option<&ResidencyHook> {
        self.hook.as_ref()
    }
    /// Physical id of logical page j (the dummy id when the page is evicted).
    pub fn phys(&self, j: usize) -> u32 {
        self.pages[j]
    }
    /// Turns the residency hook on: every page resident, the indexer shadow allocated (not filled; see
    /// `FullAttnLayer::fill_shadow`). `dummy` is a pool page reserved for evicted entries (never handed out again).
    pub fn enable_hook(&mut self, gpu: &Gpu, n_layers: usize, kp: usize, idx_dim: usize, max_pages: usize,
                       max_blocks: usize, dummy: u32) -> Result<(), String> {
        if self.hook.is_some() {
            return Err("residency hook already enabled".into());
        }
        if kp == 0 || idx_dim == 0 || max_blocks == 0 || max_pages == 0 {
            return Err("residency hook needs kpool, idx_dim, max_blocks and max_pages > 0".into());
        }
        let h = ResidencyHook {
            n_layers,
            kp,
            idx_dim,
            max_pages,
            max_blocks,
            dummy,
            resident: vec![true; self.pages.len()],
            res: gpu.alloc(max_pages)?,
            stats: gpu.alloc(max_pages * 12)?,
            amask: gpu.alloc(max_blocks)?,
            shadow: gpu.alloc(n_layers * max_blocks * idx_dim * 4)?,
            stage_res: gpu.pinned(max_pages)?,
            stage_stats: gpu.pinned(max_pages * 12)?,
        };
        self.hook = Some(h);
        Ok(())
    }
    /// Releases the sequence's pages (resident ones to the pool, evicted ones are skipped; the dummy goes back too) and
    /// frees the hook's device buffers. Use instead of `release_all` when the hook is on.
    pub fn release_hooked(&mut self, gpu: &Gpu, pool: &mut KvPool) -> Result<(), String> {
        let Some(h) = self.hook.take() else {
            self.release_all(pool);
            return Ok(());
        };
        let ResidencyHook { res, stats, amask, shadow, resident, dummy, .. } = h;
        for (j, p) in self.pages.drain(..).enumerate() {
            if resident[j] {
                pool.release(p);
            }
        }
        pool.release(dummy);
        for b in [res, stats, amask, shadow] {
            gpu.free(b)?;
        }
        self.len = 0;
        Ok(())
    }
    /// Marks logical page j evicted: returns its old physical id and points the table entry at the dummy page.
    pub fn unmap(&mut self, j: usize) -> Result<u32, String> {
        let h = self.hook.as_mut().ok_or("unmap without residency hook")?;
        if !h.resident[j] {
            return Err(format!("page {j} already evicted"));
        }
        h.resident[j] = false;
        let old = self.pages[j];
        self.pages[j] = h.dummy;
        Ok(old)
    }
    /// Marks logical page j resident again at physical id p.
    pub fn map(&mut self, j: usize, p: u32) -> Result<(), String> {
        let h = self.hook.as_mut().ok_or("map without residency hook")?;
        if h.resident[j] {
            return Err(format!("page {j} already resident"));
        }
        h.resident[j] = true;
        self.pages[j] = p;
        Ok(())
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Physical page ids of logical pages 0..ceil(len / page_size).
    pub fn pages(&self) -> &[u32] {
        &self.pages
    }
    /// Extends the sequence to `new_len` positions, allocating (and zeroing) the pages they need. All-or-nothing.
    pub fn reserve(&mut self, gpu: &Gpu, pool: &mut KvPool, s: &Stream, new_len: usize) -> Result<(), String> {
        if new_len <= self.len {
            return Ok(());
        }
        let need = new_len.div_ceil(self.page_size);
        let n_new = need - self.pages.len();
        if n_new > pool.n_free() {
            return Err(format!("out of KV pages: need {n_new}, {} free", pool.n_free()));
        }
        for _ in 0..n_new {
            let p = pool.alloc(gpu, s)?;
            self.pages.push(p);
            if let Some(h) = self.hook.as_mut() {
                h.resident.push(true);
            }
        }
        self.len = new_len;
        Ok(())
    }
    /// Returns every page of the sequence to the pool.
    pub fn release_all(&mut self, pool: &mut KvPool) {
        for (j, p) in self.pages.drain(..).enumerate() {
            // an evicted entry holds the dummy id, not a page of this sequence
            if self.hook.as_ref().is_some_and(|h| !h.resident[j]) {
                continue;
            }
            pool.release(p);
        }
        if let Some(h) = self.hook.as_mut() {
            pool.release(h.dummy);
            h.resident.clear();
        }
        self.len = 0;
    }
}

/// All per-call activation buffers, allocated once. Sized for up to `max_tokens` tokens per call and `max_ctx` positions.
pub struct FullAttnScratch {
    pub max_tokens: usize,
    pub max_ctx: usize,
    /// Stride (in blocks) of the score and mask rows: max_ctx / kpool (1 for dense layers).
    pub max_blocks: usize,
    pub(crate) qf: DeviceBuf,
    pub(crate) q: DeviceBuf,
    pub(crate) kraw: DeviceBuf,
    pub(crate) kn: DeviceBuf,
    pub(crate) vraw: DeviceBuf,
    pub(crate) iqraw: DeviceBuf,
    pub(crate) iq: DeviceBuf,
    pub(crate) ikraw: DeviceBuf,
    pub(crate) scores: DeviceBuf,
    pub(crate) mask: DeviceBuf,
    pub(crate) attn: DeviceBuf,
    pub(crate) pages: DeviceBuf,
}

impl FullAttnScratch {
    pub fn new(gpu: &Gpu, cfg: &FullAttnConfig, page_size: usize, max_tokens: usize, max_ctx: usize) -> Result<Self, String> {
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

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        for b in [self.qf, self.q, self.kraw, self.kn, self.vraw, self.iqraw, self.iq, self.ikraw, self.scores, self.mask, self.attn, self.pages] {
            gpu.free(b)?;
        }
        Ok(())
    }
}

/// One full-attention layer on the device. `kv_layer` is its layer index inside the page store.
pub struct FullAttnLayer {
    pub cfg: FullAttnConfig,
    pub kv_layer: usize,
    pub w: FullAttnWeightsDev,
}

fn launch(gpu: &Gpu, s: &Stream, name: &str, grid: [u32; 3], block: u32, args: &[Arg]) -> Result<(), String> {
    gpu.launch(MOD, name, grid, [block, 1, 1], 0, s, args)
}

impl FullAttnLayer {
    pub fn load(gpu: &Gpu, g: &mut GgufFile, il: usize, cfg: FullAttnConfig, kv_layer: usize) -> Result<Self, String> {
        cfg.check()?;
        if cfg.head_dim > 256 || cfg.idx_dim > 256 || cfg.head_dim % 32 != 0 {
            return Err("kernels need head_dim, idx_dim <= 256 and head_dim a multiple of 32".into());
        }
        let w = FullAttnWeightsDev::load(gpu, g, il, &cfg)?;
        Ok(Self { cfg, kv_layer, w })
    }

    /// Forward over `t` tokens at positions [start_pos, start_pos + t). `x` and `y` are device buffers of t * n_embd
    /// f32 (y receives the output before any residual). `table.len()` must equal `start_pos`. Keys, values and raw
    /// indexer keys are written to the pool before attention, so the causal and top-k masks apply to the same positions
    /// as on the CPU. Queues work on `s`; it does not synchronize.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, gpu: &Gpu, s: &Stream, pool: &mut KvPool, table: &mut PageTable, sc: &mut FullAttnScratch,
                   start_pos: usize, t: usize, x: CUdeviceptr, y: CUdeviceptr) -> Result<(), String> {
        let c = &self.cfg;
        if t == 0 {
            return Ok(());
        }
        if t > sc.max_tokens || start_pos + t > sc.max_ctx {
            return Err(format!("call of {t} tokens at {start_pos} exceeds scratch ({} tokens, {} positions)", sc.max_tokens, sc.max_ctx));
        }
        // shared page table: the first full layer of a call extends it; later layers see the same start (<= length)
        if start_pos > table.len() {
            return Err(format!("start position {start_pos} beyond sequence length {}", table.len()));
        }
        let pc = pool.cfg;
        let kvw = c.n_head_kv * c.head_dim;
        if pc.page_size != table.page_size() || self.kv_layer >= pc.n_layers || pc.kv_dim() != kvw
            || (c.kpool > 0 && pc.idx_dim != c.idx_dim) || (c.kpool > 0 && pc.page_size % c.kpool != 0)
        {
            return Err("page store does not match this layer".into());
        }
        if c.kpool > 0 && self.w.indexer.is_none() {
            return Err("QSA layer without indexer weights".into());
        }
        if let Some(h) = table.hook.as_ref() {
            if t != 1 || c.kpool == 0 || h.kp != c.kpool || h.idx_dim != c.idx_dim || h.max_blocks != sc.max_blocks
                || self.kv_layer >= h.n_layers
            {
                return Err("residency hook: needs a decode call (t = 1) on QSA layers with the hook's shape".into());
            }
        }
        table.reserve(gpu, pool, s, start_pos + t)?;
        let pages: Vec<u32> = table.pages().to_vec();
        // pageable source: the copy is staged before the call returns, so `pages` may be dropped right away
        gpu.h2d_async(sc.pages.ptr, pages.as_ptr() as *const u8, pages.len() * 4, s)?;

        let ne = c.n_embd;
        let hd = c.head_dim;
        let qw = c.n_head * hd;
        let qf_w = 2 * qw;
        let iqw = c.idx_n_head * c.idx_dim;
        let ix = self.w.indexer.as_ref();
        let kind = |d: &DeviceTensor, n: &str| kind_of(d, n);
        let at = |b: &DeviceBuf, off: usize| b.ptr + (off * 4) as u64;
        let xa = |i: usize| x + (i * ne * 4) as u64;

        // 1. projections (one GEMV per token)
        for i in 0..t {
            gemv(gpu, kind(&self.w.wq, "attn_q")?, self.w.wq.ptr(), xa(i), at(&sc.qf, i * qf_w), qf_w, ne, s)?;
            gemv(gpu, kind(&self.w.wk, "attn_k")?, self.w.wk.ptr(), xa(i), at(&sc.kraw, i * kvw), kvw, ne, s)?;
            gemv(gpu, kind(&self.w.wv, "attn_v")?, self.w.wv.ptr(), xa(i), at(&sc.vraw, i * kvw), kvw, ne, s)?;
            if let Some(ix) = ix {
                gemv(gpu, kind(&ix.q_proj, "indexer.q_proj")?, ix.q_proj.ptr(), xa(i), at(&sc.iqraw, i * iqw), iqw, ne, s)?;
                gemv(gpu, kind(&ix.k_proj, "indexer.k_proj")?, ix.k_proj.ptr(), xa(i), at(&sc.ikraw, i * c.idx_dim), c.idx_dim, ne, s)?;
            }
        }
        let (ps, pf, sf) = (pc.page_size as i32, pc.page_floats() as i64, pc.slot_floats() as i32);
        let layer = self.kv_layer as i32;
        let (nr, fb, eps) = (c.n_rot as i32, c.freq_base, c.rms_eps);
        let p0 = start_pos as i32;
        let tt = t as u32;

        // 2. per-head RMSNorm + RoPE: queries (into sc.q), keys (into sc.kn), indexer queries (into sc.iq)
        launch(gpu, s, "fa_norm_rope", [tt, c.n_head as u32, 1], 256, &[
            Arg::Ptr(sc.qf.ptr), Arg::I64(qf_w as i64), Arg::I64(hd as i64 * 2),
            Arg::Ptr(self.w.q_norm.ptr()), Arg::Ptr(sc.q.ptr), Arg::I64(qw as i64), Arg::I64(hd as i64),
            Arg::I32(hd as i32), Arg::I32(nr), Arg::I32(p0), Arg::F32(fb), Arg::F32(eps),
        ])?;
        launch(gpu, s, "fa_norm_rope", [tt, c.n_head_kv as u32, 1], 256, &[
            Arg::Ptr(sc.kraw.ptr), Arg::I64(kvw as i64), Arg::I64(hd as i64),
            Arg::Ptr(self.w.k_norm.ptr()), Arg::Ptr(sc.kn.ptr), Arg::I64(kvw as i64), Arg::I64(hd as i64),
            Arg::I32(hd as i32), Arg::I32(nr), Arg::I32(p0), Arg::F32(fb), Arg::F32(eps),
        ])?;
        if let Some(ix) = ix {
            launch(gpu, s, "fa_norm_rope", [tt, c.idx_n_head as u32, 1], 256, &[
                Arg::Ptr(sc.iqraw.ptr), Arg::I64(iqw as i64), Arg::I64(c.idx_dim as i64),
                Arg::Ptr(ix.q_norm.ptr()), Arg::Ptr(sc.iq.ptr), Arg::I64(iqw as i64), Arg::I64(c.idx_dim as i64),
                Arg::I32(c.idx_dim as i32), Arg::I32(nr), Arg::I32(p0), Arg::F32(fb), Arg::F32(eps),
            ])?;
        }

        // 3. write K, V and the raw indexer key of the new tokens into the pool
        let idx_dim = if ix.is_some() { c.idx_dim as i32 } else { 0 };
        let ikraw_ptr = if ix.is_some() { sc.ikraw.ptr } else { sc.kn.ptr };
        launch(gpu, s, "fa_store_kv", [tt, 1, 1], 256, &[
            Arg::Ptr(sc.kn.ptr), Arg::Ptr(sc.vraw.ptr), Arg::Ptr(ikraw_ptr), Arg::Ptr(pool.buf.ptr),
            Arg::Ptr(sc.pages.ptr), Arg::I32(ps), Arg::I64(pf), Arg::I32(sf), Arg::I32(layer), Arg::I32(kvw as i32),
            Arg::I32(idx_dim), Arg::I32(p0),
        ])?;

        if c.kpool > 0 {
            let kp = c.kpool;
            let kp_i = kp as i32;
            // 4. pooled keys of the blocks completed by this call: blocks [start/kp, (start+t)/kp)
            let (b_lo, b_hi) = (start_pos / kp, (start_pos + t) / kp);
            if b_hi > b_lo {
                launch(gpu, s, "fa_pool_keys", [(b_hi - b_lo) as u32, 1, 1], 128, &[
                    Arg::Ptr(pool.buf.ptr), Arg::Ptr(sc.pages.ptr), Arg::I32(ps), Arg::I64(pf), Arg::I32(sf),
                    Arg::I32(layer), Arg::I32(kvw as i32), Arg::I32(c.idx_dim as i32), Arg::I32(kp_i), Arg::I32(nr),
                    Arg::F32(fb), Arg::F32(eps), Arg::Ptr(ix.unwrap().k_norm.ptr()), Arg::I32(b_lo as i32),
                ])?;
                if let Some(h) = table.hook.as_ref() {
                    self.launch_shadow_copy(gpu, s, pool, sc, h, b_lo, b_hi - b_lo)?;
                }
            }
            // 5. indexer scores over completed blocks, then top-k selection per query
            let nb_max = (start_pos + t) / kp;
            let idx_scale = 1.0f32 / (c.idx_dim as f32).sqrt();
            let grid_y = nb_max.div_ceil(128).max(1) as u32;
            let hook = table.hook.as_ref();
            match hook {
                None => launch(gpu, s, "fa_scores", [tt, grid_y, 1], 128, &[
                    Arg::Ptr(sc.iq.ptr), Arg::Ptr(pool.buf.ptr), Arg::Ptr(sc.pages.ptr), Arg::I32(ps), Arg::I64(pf),
                    Arg::I32(sf), Arg::I32(layer), Arg::I32(kvw as i32), Arg::I32(c.idx_dim as i32),
                    Arg::I32(c.idx_n_head as i32), Arg::I32(kp_i), Arg::I32(p0), Arg::I32(sc.max_blocks as i32),
                    Arg::F32(idx_scale), Arg::Ptr(sc.scores.ptr),
                ])?,
                Some(h) => launch(gpu, s, "fa_scores_sh", [tt, grid_y, 1], 128, &[
                    Arg::Ptr(sc.iq.ptr), Arg::Ptr(self.shadow_ptr(h)), Arg::I32(c.idx_dim as i32),
                    Arg::I32(c.idx_n_head as i32), Arg::I32(kp_i), Arg::I32(p0), Arg::I32(sc.max_blocks as i32),
                    Arg::F32(idx_scale), Arg::Ptr(sc.scores.ptr),
                ])?,
            }
            let budget = (c.top_k / kp) as i32;
            launch(gpu, s, "fa_select", [tt, 1, 1], 256, &[
                Arg::Ptr(sc.scores.ptr), Arg::Ptr(sc.mask.ptr), Arg::I32(sc.max_blocks as i32), Arg::I32(p0),
                Arg::I32(kp_i), Arg::I32(budget),
            ])?;
            // 5b. residency hook: attend only resident selected blocks; record misses and per-page selection stats
            if let Some(h) = hook {
                launch(gpu, s, "fa_hook", [tt, 1, 1], 256, &[
                    Arg::Ptr(sc.mask.ptr), Arg::Ptr(sc.scores.ptr), Arg::Ptr(h.res.ptr), Arg::Ptr(h.amask.ptr),
                    Arg::Ptr(h.stats.ptr), Arg::Ptr(h.stats.ptr + (h.max_pages * 4) as u64),
                    Arg::Ptr(h.stats.ptr + (h.max_pages * 8) as u64), Arg::I32(sc.max_blocks as i32), Arg::I32(p0),
                    Arg::I32(kp_i), Arg::I32(ps),
                ])?;
            }
        }

        // 6. attention over the selected keys, gated; then the output projection
        let mask_ptr = match (c.kpool > 0, table.hook.as_ref()) {
            (false, _) => sc.pages.ptr,
            (true, None) => sc.mask.ptr,
            (true, Some(h)) => h.amask.ptr,
        };
        let scale = c.kq_scale();
        launch(gpu, s, "fa_attn", [tt, c.n_head as u32, 1], hd as u32, &[
            Arg::Ptr(sc.q.ptr), Arg::Ptr(sc.qf.ptr), Arg::Ptr(pool.buf.ptr), Arg::Ptr(sc.pages.ptr),
            Arg::Ptr(mask_ptr), Arg::Ptr(sc.attn.ptr), Arg::I32(ps), Arg::I64(pf), Arg::I32(sf), Arg::I32(layer),
            Arg::I32(c.n_head as i32), Arg::I32(c.n_head_kv as i32), Arg::I32(hd as i32), Arg::I32(kvw as i32),
            Arg::I32(c.kpool as i32), Arg::I32(p0), Arg::I32(sc.max_blocks as i32), Arg::F32(scale),
        ])?;
        let wo_kind = kind(&self.w.wo, "attn_output")?;
        for i in 0..t {
            gemv(gpu, wo_kind, self.w.wo.ptr(), at(&sc.attn, i * qw), y + (i * ne * 4) as u64, ne, qw, s)?;
        }
        Ok(())
    }

    fn shadow_ptr(&self, h: &ResidencyHook) -> CUdeviceptr {
        h.shadow.ptr + (self.kv_layer * h.max_blocks * h.idx_dim * 4) as u64
    }

    fn launch_shadow_copy(&self, gpu: &Gpu, s: &Stream, pool: &KvPool, sc: &FullAttnScratch, h: &ResidencyHook,
                          block_lo: usize, nb: usize) -> Result<(), String> {
        let pc = pool.cfg;
        let c = &self.cfg;
        launch(gpu, s, "fa_shadow_copy", [nb as u32, 1, 1], 128, &[
            Arg::Ptr(pool.buf.ptr), Arg::Ptr(sc.pages.ptr), Arg::I32(pc.page_size as i32),
            Arg::I64(pc.page_floats() as i64), Arg::I32(pc.slot_floats() as i32), Arg::I32(self.kv_layer as i32),
            Arg::I32((c.n_head_kv * c.head_dim) as i32), Arg::I32(c.idx_dim as i32), Arg::I32(c.kpool as i32),
            Arg::I32(block_lo as i32), Arg::Ptr(self.shadow_ptr(h)),
        ])
    }

    /// Fills the indexer shadow of this layer for every completed block of the sequence (positions < table.len()).
    /// Uploads the table's current page list into `sc.pages` (queued on `s`). Needed once after `enable_hook`, when the
    /// pooled keys are already in the pool. The sequence's pages must all be resident.
    pub fn fill_shadow(&self, gpu: &Gpu, s: &Stream, pool: &KvPool, table: &PageTable, sc: &FullAttnScratch) -> Result<(), String> {
        let h = table.hook.as_ref().ok_or("fill_shadow without residency hook")?;
        if self.cfg.kpool == 0 || self.cfg.kpool != h.kp || self.kv_layer >= h.n_layers {
            return Err("fill_shadow: layer does not match the hook".into());
        }
        let nb = table.len() / self.cfg.kpool;
        if nb == 0 {
            return Ok(());
        }
        let pages = table.pages();
        gpu.h2d_async(sc.pages.ptr, pages.as_ptr() as *const u8, pages.len() * 4, s)?;
        self.launch_shadow_copy(gpu, s, pool, sc, h, 0, nb)
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        self.w.free(gpu)
    }
}
