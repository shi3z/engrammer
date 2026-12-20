//! Virtual Context Engine (VCE): a fixed-capacity GPU page pool for the full-attention KV cache, a per-sequence logical
//! page table that maps logical page -> physical page (or -> host slot when evicted), a pinned host backing store with
//! asynchronous D2H eviction and H2D restore on a dedicated copy stream, copy-on-write prefix sharing with reference
//! counts, relocation of physical pages, a pluggable eviction policy and an N-gram prefetch predictor.
//!
//! Byte layout is the one of `fullattn::KvPool` (= CPU `paged_kv::PagePool`), so a host slot holds exactly one page
//! image and a page round-trips bit for bit.
//!
//! State separation (details in docs/VCE.md):
//! - Logical position p of a token: the sequence position. RoPE, the causal mask, the indexer block boundaries and
//!   `seq_len` use p. Nothing in the VCE depends on the physical id, so relocating a page changes no output.
//! - Physical page id: any free GPU page, held only in `Seq::loc` (`Loc::Gpu`) and in the page list that `forward`
//!   uploads. Relocation, restore and copy-on-write change this id and nothing else.
//! - Per-sequence KV table (`Seq::loc`, logical page -> `Loc`): holds K, V and both indexer keys (raw and pooled) of
//!   the sequence's tokens, one slot per token and layer, inside the page. These are the only tensors the VCE moves.
//! - Recurrent and conv state of the linear-attention layers: NOT in the VCE and NOT in pages. The caller owns one
//!   `linattn::LinearStateGpu` per sequence and layer; the batched contract reads them through the pointer tables
//!   lin_rec[L][B] and lin_conv[L][B]. Eviction never touches them.
//! - PLE history: per sequence on the CPU, gathered before each step. Not in the VCE.
//!
//! Synchronisation. Every copy is queued on `copy`. Eviction first makes the copy stream wait on an event recorded on
//! the compute stream (the page must not be read by queued compute any more). A physical page leaves use only when an
//! event recorded after its last user has completed; such pages sit on a retire list and are reused after `reap`
//! (non-blocking `cuEventQuery`). A restore records two events on `copy`: one that the next `forward` of that sequence
//! waits on with `cuStreamWaitEvent`, and one that returns the host slot to the free list. The host never blocks except
//! in `checkpoint`, which is an explicit synchronisation point.
//!
//! Attention. `Vce::forward` runs the orchestration of `FullAttnLayer::forward` with the physical page list taken from
//! the sequence's page table (`fullattn::PageTable` has no way to take externally chosen physical ids, so the list is
//! uploaded per call). The same kernels in kernels/cuda/fullattn.cu are used; no kernel change is needed.
use std::collections::{HashMap, VecDeque};
use std::os::raw::{c_int, c_uint, c_void};

use engrammer_backend_cuda::runtime::{Arg, Event, Gpu, PinnedBuf, Stream};
use engrammer_backend_cuda::{check, CUdeviceptr, CUstream, DeviceBuf};
use engrammer_model::full_attention::paged_kv::PagedKvConfig;
use engrammer_model::full_attention::FullAttnConfig;

use crate::fullattn::{FullAttnLayer, KvPool};
use crate::gemv::gemv;
use crate::mem::DeviceTensor;

#[link(name = "cuda")]
extern "C" {
    fn cuStreamWaitEvent(s: CUstream, e: *mut c_void, flags: c_uint) -> c_int;
    fn cuEventQuery(e: *mut c_void) -> c_int;
}

const MOD: &str = "fullattn";

fn wait_event(s: &Stream, e: &Event) -> Result<(), String> {
    check(unsafe { cuStreamWaitEvent(s.0, e.0, 0) }, "cuStreamWaitEvent")
}

/// True when all work queued before the event has completed (never blocks).
fn event_done(e: &Event) -> bool {
    unsafe { cuEventQuery(e.0) == 0 }
}

pub type SeqId = usize;

/// Where a logical page lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loc {
    /// Physical GPU page id.
    Gpu(u32),
    /// Host backing slot id.
    Host(u32),
}

/// A demotable page as seen by a policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cand {
    pub seq: SeqId,
    pub lp: usize,
    /// Tick of the last forward that read the page.
    pub last_used: u64,
    /// Tick at which the sequence was last scheduled (`Vce::schedule`).
    pub seq_tick: u64,
}

/// Chooses which resident page to demote. Returns an index into `cands`.
pub trait EvictPolicy {
    fn name(&self) -> &'static str;
    fn choose(&mut self, cands: &[Cand]) -> Option<usize>;
}

/// Least recently used: smallest access tick first (ties: lower sequence id, then lower logical page).
pub struct LruPolicy;
impl EvictPolicy for LruPolicy {
    fn name(&self) -> &'static str {
        "lru"
    }
    fn choose(&mut self, c: &[Cand]) -> Option<usize> {
        (0..c.len()).min_by_key(|&i| (c[i].last_used, c[i].seq, c[i].lp))
    }
}

/// Pure recency of position: the oldest logical page of context goes first; access history is ignored.
pub struct RecencyPolicy;
impl EvictPolicy for RecencyPolicy {
    fn name(&self) -> &'static str {
        "recency"
    }
    fn choose(&mut self, c: &[Cand]) -> Option<usize> {
        (0..c.len()).min_by_key(|&i| (c[i].lp, c[i].seq))
    }
}

/// Sequence-level LRU over scheduling: the sequence that was scheduled longest ago loses its pages first (all of them,
/// logical pages in ascending order, before any other sequence). Ordering uses `Vce::schedule` ticks, not page touches,
/// so it is the policy for a scheduler that calls `schedule` once per turn. A demoted sequence is restored by
/// `restore_seq` when it is scheduled again.
pub struct SeqLruPolicy;
impl EvictPolicy for SeqLruPolicy {
    fn name(&self) -> &'static str {
        "seq-lru"
    }
    fn choose(&mut self, c: &[Cand]) -> Option<usize> {
        (0..c.len()).min_by_key(|&i| (c[i].seq_tick, c[i].seq, c[i].lp))
    }
}

/// N-gram predictor of the logical pages that the next tokens will need. ON HOLD (user decision): not used by any
/// policy in this crate; kept so the experiment can be rerun. An n-gram index is filled when a page is
/// complete: each n-gram whose continuation token lies in the page maps to that page. The prediction for a history is
/// the pages of the continuations of earlier occurrences of its last n tokens (most recent first), then the most recent
/// pages as a fallback.
pub struct NgramPrefetch {
    n: usize,
    index: HashMap<Vec<u32>, Vec<usize>>,
}

impl NgramPrefetch {
    pub fn new(n: usize) -> Self {
        assert!(n >= 1);
        Self { n, index: HashMap::new() }
    }

    /// Registers the n-grams whose continuation lies in logical page `lp`. `tokens` is the token history (it must cover
    /// the page).
    pub fn on_page_full(&mut self, tokens: &[u32], lp: usize, page_size: usize) {
        let start = (lp * page_size).max(self.n);
        let end = ((lp + 1) * page_size).min(tokens.len());
        for p in start..end {
            let v = self.index.entry(tokens[p - self.n..p].to_vec()).or_default();
            if v.last() != Some(&lp) {
                v.push(lp);
            }
        }
    }

    /// Up to `budget` logical pages predicted to be read next, given the token history so far.
    pub fn predict(&self, tokens: &[u32], page_size: usize, budget: usize) -> Vec<usize> {
        let mut out: Vec<usize> = Vec::new();
        if tokens.len() >= self.n {
            if let Some(v) = self.index.get(&tokens[tokens.len() - self.n..]) {
                for &lp in v.iter().rev() {
                    if out.len() >= budget {
                        break;
                    }
                    if !out.contains(&lp) {
                        out.push(lp);
                    }
                }
            }
        }
        for lp in (0..tokens.len().div_ceil(page_size)).rev() {
            if out.len() >= budget {
                break;
            }
            if !out.contains(&lp) {
                out.push(lp);
            }
        }
        out
    }
}

/// Virtual-context statistics since construction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VceStats {
    pub evictions: u64,
    pub restores: u64,
    pub cow_copies: u64,
    pub relocated_pages: u64,
    pub forwards: u64,
    pub d2h_bytes: u64,
    pub h2d_bytes: u64,
    pub d2d_bytes: u64,
    /// Page-list ring slots that were still in use by the GPU when reused (the only host wait on the forward path).
    pub ring_waits: u64,
}

/// Page-list staging ring: one pinned slot per forward call, reused after the event recorded behind its H2D copy.
const PTAB_RING: usize = 256;

pub struct VceConfig {
    pub kv: PagedKvConfig,
    /// GPU page capacity (fixed).
    pub gpu_pages: usize,
    /// Host budget for evicted pages; the number of host slots is budget / page_bytes.
    pub host_budget_bytes: usize,
    /// Shape shared by every full-attention layer served by this engine.
    pub attn: FullAttnConfig,
    pub max_tokens: usize,
    pub max_ctx: usize,
}

struct Seq {
    loc: Vec<Loc>,
    last_used: Vec<u64>,
    len: usize,
    /// Restore events the next forward of this sequence must wait for on the compute stream.
    ready: Vec<Event>,
    /// Pinned sequences are never chosen for eviction.
    pinned: bool,
    live: bool,
    /// Tick of the last `Vce::schedule` call.
    sched_tick: u64,
}

enum Retire {
    Gpu(u32),
    Host(u32),
}

/// Activation scratch of the forward (same buffers as `fullattn::FullAttnScratch`, minus the page list).
struct VceScratch {
    max_tokens: usize,
    max_ctx: usize,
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
}

impl VceScratch {
    fn new(gpu: &Gpu, cfg: &FullAttnConfig, max_tokens: usize, max_ctx: usize) -> Result<Self, String> {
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
        })
    }

    fn free(self, gpu: &Gpu) -> Result<(), String> {
        for b in [self.qf, self.q, self.kraw, self.kn, self.vraw, self.iqraw, self.iq, self.ikraw, self.scores, self.mask, self.attn] {
            gpu.free(b)?;
        }
        Ok(())
    }
}

fn launch(gpu: &Gpu, s: &Stream, name: &str, grid: [u32; 3], block: u32, args: &[Arg]) -> Result<(), String> {
    gpu.launch(MOD, name, grid, [block, 1, 1], 0, s, args)
}

/// Forward of one full-attention layer over `t` tokens at [start_pos, start_pos + t), reading and writing the pages
/// listed in `pages` (device array of physical ids, one per logical page; it must already be uploaded on `s`). Same
/// kernels and launch order as `FullAttnLayer::forward`; the caller has reserved the pages and made them writable.
#[allow(clippy::too_many_arguments)]
fn forward_paged(gpu: &Gpu, s: &Stream, layer: &FullAttnLayer, pool: &KvPool, pages: CUdeviceptr, sc: &VceScratch,
                 start_pos: usize, t: usize, x: CUdeviceptr, y: CUdeviceptr) -> Result<(), String> {
    let c = &layer.cfg;
    let w = &layer.w;
    if t == 0 {
        return Ok(());
    }
    if t > sc.max_tokens || start_pos + t > sc.max_ctx {
        return Err(format!("call of {t} tokens at {start_pos} exceeds scratch"));
    }
    let pc = pool.cfg;
    let kvw = c.n_head_kv * c.head_dim;
    if pc.kv_dim() != kvw || layer.kv_layer >= pc.n_layers || (c.kpool > 0 && pc.idx_dim != c.idx_dim)
        || (c.kpool > 0 && pc.page_size % c.kpool != 0)
    {
        return Err("page store does not match this layer".into());
    }
    if c.kpool > 0 && w.indexer.is_none() {
        return Err("QSA layer without indexer weights".into());
    }
    let ne = c.n_embd;
    let hd = c.head_dim;
    let qw = c.n_head * hd;
    let qf_w = 2 * qw;
    let iqw = c.idx_n_head * c.idx_dim;
    let ix = w.indexer.as_ref();
    let kind = |d: &DeviceTensor, n: &str| d.wkind().ok_or_else(|| format!("{n}: no GEMV kernel for this type"));
    let at = |b: &DeviceBuf, off: usize| b.ptr + (off * 4) as u64;
    let xa = |i: usize| x + (i * ne * 4) as u64;

    // 1. projections
    for i in 0..t {
        gemv(gpu, kind(&w.wq, "attn_q")?, w.wq.ptr(), xa(i), at(&sc.qf, i * qf_w), qf_w, ne, s)?;
        gemv(gpu, kind(&w.wk, "attn_k")?, w.wk.ptr(), xa(i), at(&sc.kraw, i * kvw), kvw, ne, s)?;
        gemv(gpu, kind(&w.wv, "attn_v")?, w.wv.ptr(), xa(i), at(&sc.vraw, i * kvw), kvw, ne, s)?;
        if let Some(ix) = ix {
            gemv(gpu, kind(&ix.q_proj, "indexer.q_proj")?, ix.q_proj.ptr(), xa(i), at(&sc.iqraw, i * iqw), iqw, ne, s)?;
            gemv(gpu, kind(&ix.k_proj, "indexer.k_proj")?, ix.k_proj.ptr(), xa(i), at(&sc.ikraw, i * c.idx_dim), c.idx_dim, ne, s)?;
        }
    }
    let (ps, pf, sf) = (pc.page_size as i32, pc.page_floats() as i64, pc.slot_floats() as i32);
    let layer_i = layer.kv_layer as i32;
    let (nr, fb, eps) = (c.n_rot as i32, c.freq_base, c.rms_eps);
    let p0 = start_pos as i32;
    let tt = t as u32;

    // 2. RMSNorm + RoPE
    launch(gpu, s, "fa_norm_rope", [tt, c.n_head as u32, 1], 256, &[
        Arg::Ptr(sc.qf.ptr), Arg::I64(qf_w as i64), Arg::I64(hd as i64 * 2),
        Arg::Ptr(w.q_norm.ptr()), Arg::Ptr(sc.q.ptr), Arg::I64(qw as i64), Arg::I64(hd as i64),
        Arg::I32(hd as i32), Arg::I32(nr), Arg::I32(p0), Arg::F32(fb), Arg::F32(eps),
    ])?;
    launch(gpu, s, "fa_norm_rope", [tt, c.n_head_kv as u32, 1], 256, &[
        Arg::Ptr(sc.kraw.ptr), Arg::I64(kvw as i64), Arg::I64(hd as i64),
        Arg::Ptr(w.k_norm.ptr()), Arg::Ptr(sc.kn.ptr), Arg::I64(kvw as i64), Arg::I64(hd as i64),
        Arg::I32(hd as i32), Arg::I32(nr), Arg::I32(p0), Arg::F32(fb), Arg::F32(eps),
    ])?;
    if let Some(ix) = ix {
        launch(gpu, s, "fa_norm_rope", [tt, c.idx_n_head as u32, 1], 256, &[
            Arg::Ptr(sc.iqraw.ptr), Arg::I64(iqw as i64), Arg::I64(c.idx_dim as i64),
            Arg::Ptr(ix.q_norm.ptr()), Arg::Ptr(sc.iq.ptr), Arg::I64(iqw as i64), Arg::I64(c.idx_dim as i64),
            Arg::I32(c.idx_dim as i32), Arg::I32(nr), Arg::I32(p0), Arg::F32(fb), Arg::F32(eps),
        ])?;
    }

    // 3. store K, V, raw indexer key of the new tokens
    let idx_dim = if ix.is_some() { c.idx_dim as i32 } else { 0 };
    let ikraw_ptr = if ix.is_some() { sc.ikraw.ptr } else { sc.kn.ptr };
    launch(gpu, s, "fa_store_kv", [tt, 1, 1], 256, &[
        Arg::Ptr(sc.kn.ptr), Arg::Ptr(sc.vraw.ptr), Arg::Ptr(ikraw_ptr), Arg::Ptr(pool.buf.ptr),
        Arg::Ptr(pages), Arg::I32(ps), Arg::I64(pf), Arg::I32(sf), Arg::I32(layer_i), Arg::I32(kvw as i32),
        Arg::I32(idx_dim), Arg::I32(p0),
    ])?;

    if c.kpool > 0 {
        let kp = c.kpool;
        let kp_i = kp as i32;
        let (b_lo, b_hi) = (start_pos / kp, (start_pos + t) / kp);
        if b_hi > b_lo {
            launch(gpu, s, "fa_pool_keys", [(b_hi - b_lo) as u32, 1, 1], 128, &[
                Arg::Ptr(pool.buf.ptr), Arg::Ptr(pages), Arg::I32(ps), Arg::I64(pf), Arg::I32(sf),
                Arg::I32(layer_i), Arg::I32(kvw as i32), Arg::I32(c.idx_dim as i32), Arg::I32(kp_i), Arg::I32(nr),
                Arg::F32(fb), Arg::F32(eps), Arg::Ptr(ix.unwrap().k_norm.ptr()), Arg::I32(b_lo as i32),
            ])?;
        }
        let nb_max = (start_pos + t) / kp;
        let idx_scale = 1.0f32 / (c.idx_dim as f32).sqrt();
        let grid_y = nb_max.div_ceil(128).max(1) as u32;
        launch(gpu, s, "fa_scores", [tt, grid_y, 1], 128, &[
            Arg::Ptr(sc.iq.ptr), Arg::Ptr(pool.buf.ptr), Arg::Ptr(pages), Arg::I32(ps), Arg::I64(pf),
            Arg::I32(sf), Arg::I32(layer_i), Arg::I32(kvw as i32), Arg::I32(c.idx_dim as i32),
            Arg::I32(c.idx_n_head as i32), Arg::I32(kp_i), Arg::I32(p0), Arg::I32(sc.max_blocks as i32),
            Arg::F32(idx_scale), Arg::Ptr(sc.scores.ptr),
        ])?;
        let budget = (c.top_k / kp) as i32;
        launch(gpu, s, "fa_select", [tt, 1, 1], 256, &[
            Arg::Ptr(sc.scores.ptr), Arg::Ptr(sc.mask.ptr), Arg::I32(sc.max_blocks as i32), Arg::I32(p0),
            Arg::I32(kp_i), Arg::I32(budget),
        ])?;
    }

    // 4. attention and output projection
    let mask_ptr = if c.kpool > 0 { sc.mask.ptr } else { pages };
    let scale = c.kq_scale();
    launch(gpu, s, "fa_attn", [tt, c.n_head as u32, 1], hd as u32, &[
        Arg::Ptr(sc.q.ptr), Arg::Ptr(sc.qf.ptr), Arg::Ptr(pool.buf.ptr), Arg::Ptr(pages),
        Arg::Ptr(mask_ptr), Arg::Ptr(sc.attn.ptr), Arg::I32(ps), Arg::I64(pf), Arg::I32(sf), Arg::I32(layer_i),
        Arg::I32(c.n_head as i32), Arg::I32(c.n_head_kv as i32), Arg::I32(hd as i32), Arg::I32(kvw as i32),
        Arg::I32(c.kpool as i32), Arg::I32(p0), Arg::I32(sc.max_blocks as i32), Arg::F32(scale),
    ])?;
    let wo_kind = kind(&w.wo, "attn_output")?;
    for i in 0..t {
        gemv(gpu, wo_kind, w.wo.ptr(), at(&sc.attn, i * qw), y + (i * ne * 4) as u64, ne, qw, s)?;
    }
    Ok(())
}

/// The virtual context engine. One per GPU and page layout; sequences are created with `new_seq`.
pub struct Vce<'g> {
    gpu: &'g Gpu,
    pub kv: PagedKvConfig,
    attn: FullAttnConfig,
    max_ctx: usize,
    max_tokens: usize,
    pool: KvPool,
    gpu_ref: Vec<u32>,
    gpu_free: Vec<u32>,
    host: PinnedBuf,
    host_slots: usize,
    host_free: Vec<u32>,
    copy: Stream,
    ev_pool: Vec<Event>,
    retire: Vec<(Event, Retire)>,
    seqs: Vec<Seq>,
    /// Device page list of the current forward (max_pages u32).
    pages_dev: DeviceBuf,
    max_pages: usize,
    /// Pinned staging for page lists: PTAB_RING slots of max_pages u32; `ptab_ev[i]` is recorded behind slot i's copy.
    ptab: PinnedBuf,
    ptab_ev: Vec<Option<Event>>,
    ptab_next: usize,
    scratch: VceScratch,
    tick: u64,
    /// When enabled, every eviction and restore is bracketed by events kept for later timing.
    timeline: Option<Vec<(Event, Event)>>,
    pub stats: VceStats,
}

impl<'g> Vce<'g> {
    pub fn new(gpu: &'g Gpu, cfg: VceConfig) -> Result<Self, String> {
        let kv = cfg.kv;
        if cfg.gpu_pages == 0 {
            return Err("GPU page capacity must be positive".into());
        }
        let pb = kv.page_bytes();
        let host_slots = cfg.host_budget_bytes / pb;
        let host = gpu.pinned(host_slots * pb)?;
        let pool = KvPool::new(gpu, kv, cfg.gpu_pages)?;
        let max_pages = cfg.max_ctx.div_ceil(kv.page_size);
        Ok(Self {
            gpu,
            kv,
            attn: cfg.attn,
            max_ctx: cfg.max_ctx,
            max_tokens: cfg.max_tokens,
            pool,
            gpu_ref: vec![0; cfg.gpu_pages],
            gpu_free: (0..cfg.gpu_pages as u32).rev().collect(),
            host,
            host_slots,
            host_free: (0..host_slots as u32).rev().collect(),
            copy: gpu.stream()?,
            ev_pool: Vec::new(),
            retire: Vec::new(),
            seqs: Vec::new(),
            pages_dev: gpu.alloc(max_pages * 4)?,
            max_pages,
            ptab: gpu.pinned(PTAB_RING * max_pages * 4)?,
            ptab_ev: (0..PTAB_RING).map(|_| None).collect(),
            ptab_next: 0,
            scratch: VceScratch::new(gpu, &cfg.attn, cfg.max_tokens, cfg.max_ctx)?,
            tick: 0,
            timeline: None,
            stats: VceStats::default(),
        })
    }

    /// Device address of a physical page.
    pub fn page_ptr(&self, p: u32) -> CUdeviceptr {
        self.pool.page_ptr(p)
    }
    pub fn gpu_capacity(&self) -> usize {
        self.gpu_ref.len()
    }
    pub fn host_capacity(&self) -> usize {
        self.host_slots
    }
    /// Physical pages that are free now (after `reap`).
    pub fn free_gpu_pages(&self) -> Vec<u32> {
        self.gpu_free.clone()
    }
    pub fn n_free_gpu(&self) -> usize {
        self.gpu_free.len()
    }
    pub fn n_free_host(&self) -> usize {
        self.host_free.len()
    }
    /// Pages whose release is waiting for a copy or compute event.
    pub fn n_pending(&self) -> usize {
        self.retire.len()
    }
    pub fn refcount(&self, p: u32) -> u32 {
        self.gpu_ref[p as usize]
    }
    pub fn len(&self, id: SeqId) -> usize {
        self.seqs[id].len
    }
    pub fn locs(&self, id: SeqId) -> &[Loc] {
        &self.seqs[id].loc
    }
    pub fn enable_timeline(&mut self) {
        self.timeline = Some(Vec::new());
    }
    /// (copy start event, copy end event) of every eviction and restore since `enable_timeline`.
    pub fn timeline(&self) -> &[(Event, Event)] {
        self.timeline.as_deref().unwrap_or(&[])
    }
    pub fn copy_stream(&self) -> &Stream {
        &self.copy
    }

    /// Records an access to logical page `lp` (what LRU orders by). Forward calls touch every page they read.
    pub fn touch(&mut self, id: SeqId, lp: usize) {
        self.tick += 1;
        self.seqs[id].last_used[lp] = self.tick;
    }

    pub fn new_seq(&mut self) -> SeqId {
        self.seqs.push(Seq { loc: Vec::new(), last_used: Vec::new(), len: 0, ready: Vec::new(), pinned: false, live: true, sched_tick: 0 });
        self.seqs.len() - 1
    }

    /// Stamps a sequence as scheduled now (what `SeqLruPolicy` orders by). Host-side bookkeeping only.
    pub fn schedule(&mut self, id: SeqId) {
        self.tick += 1;
        self.seqs[id].sched_tick = self.tick;
    }

    /// The batched layout of docs/BATCH_CONTRACT.md for the sequences `ids` (row b = ids[b]): seq_pages[B][max_pages]
    /// row-major, physical ids, zero after the last logical page. Host-side; the scheduler copies it with one H2D.
    /// Fails if a page is on the host (restore first).
    pub fn seq_pages_table(&self, ids: &[SeqId], max_pages: usize) -> Result<Vec<u32>, String> {
        let mut out = vec![0u32; ids.len() * max_pages];
        for (b, &id) in ids.iter().enumerate() {
            let loc = &self.seqs[id].loc;
            if loc.len() > max_pages {
                return Err(format!("seq {id} has {} pages, row holds {max_pages}", loc.len()));
            }
            for (j, l) in loc.iter().enumerate() {
                match l {
                    Loc::Gpu(p) => out[b * max_pages + j] = *p,
                    Loc::Host(_) => return Err(format!("seq {id} page {j} is evicted; restore before the step")),
                }
            }
        }
        Ok(out)
    }

    pub fn pin(&mut self, id: SeqId, pinned: bool) {
        self.seqs[id].pinned = pinned;
    }

    /// Completes the retire list: pages and host slots whose events have finished become free. Never blocks.
    pub fn reap(&mut self) {
        let items = std::mem::take(&mut self.retire);
        for (e, r) in items {
            if event_done(&e) {
                match r {
                    Retire::Gpu(p) => self.gpu_free.push(p),
                    Retire::Host(s) => self.host_free.push(s),
                }
                self.ev_pool.push(e);
            } else {
                self.retire.push((e, r));
            }
        }
    }

    /// Explicit synchronisation point: waits for both streams and reaps. Not used on the hot path.
    pub fn checkpoint(&mut self, compute: &Stream) -> Result<(), String> {
        compute.sync()?;
        self.copy.sync()?;
        self.reap();
        Ok(())
    }

    fn event(&mut self) -> Result<Event, String> {
        match self.ev_pool.pop() {
            Some(e) => Ok(e),
            None => Event::new(),
        }
    }

    fn host_ptr(&self, slot: u32) -> *mut u8 {
        unsafe { (self.host.ptr as *mut u8).add(slot as usize * self.kv.page_bytes()) }
    }

    fn pending_gpu(&self) -> usize {
        self.retire.iter().filter(|(_, r)| matches!(r, Retire::Gpu(_))).count()
    }

    /// Takes physical page `target` out of the pool: from the free list, or from the retire list while its release is
    /// still in flight. In the second case the caller must make its stream wait for the returned event (it lies behind
    /// the page's last use), then return the event to `ev_pool`.
    fn take_page(&mut self, target: u32) -> Result<Option<Event>, String> {
        if let Some(pos) = self.gpu_free.iter().position(|&x| x == target) {
            self.gpu_free.swap_remove(pos);
            return Ok(None);
        }
        let pos = self.retire.iter().position(|(_, r)| matches!(r, Retire::Gpu(p) if *p == target))
            .ok_or_else(|| format!("physical page {target} is neither free nor retiring"))?;
        Ok(Some(self.retire.swap_remove(pos).0))
    }

    /// Next page for a new use: a free page if there is one, else a retiring page (with the event to wait for).
    fn claim_gpu(&mut self) -> Option<(u32, Option<Event>)> {
        if let Some(p) = self.gpu_free.pop() {
            return Some((p, None));
        }
        let pos = self.retire.iter().rposition(|(_, r)| matches!(r, Retire::Gpu(_)))?;
        let (e, r) = self.retire.swap_remove(pos);
        match r {
            Retire::Gpu(p) => Some((p, Some(e))),
            Retire::Host(_) => unreachable!(),
        }
    }

    /// `n` restore targets: free pages first, then retiring pages (the copy stream waits for their release).
    fn pick_targets(&self, n: usize) -> Vec<u32> {
        let mut t: Vec<u32> = self.gpu_free.iter().rev().take(n).copied().collect();
        for (_, r) in &self.retire {
            if t.len() >= n {
                break;
            }
            if let Retire::Gpu(p) = r {
                t.push(*p);
            }
        }
        t
    }

    /// Demotable pages (resident, privately owned, not the tail, sequence not pinned or protected).
    pub fn candidates(&self, protect: Option<SeqId>) -> Vec<Cand> {
        let mut out = Vec::new();
        for (id, s) in self.seqs.iter().enumerate() {
            if !s.live || s.pinned || Some(id) == protect {
                continue;
            }
            // the last logical page is the tail that the next forward writes: never demoted
            for lp in 0..s.loc.len().saturating_sub(1) {
                if let Loc::Gpu(p) = s.loc[lp] {
                    if self.gpu_ref[p as usize] == 1 {
                        out.push(Cand { seq: id, lp, last_used: s.last_used[lp], seq_tick: s.sched_tick });
                    }
                }
            }
        }
        out
    }

    /// Demotes logical page `lp` of sequence `id` to a host slot. Asynchronous: the physical page is reusable after
    /// `reap` reports the copy finished.
    pub fn evict_page(&mut self, compute: &Stream, id: SeqId, lp: usize) -> Result<(), String> {
        let p = match self.seqs[id].loc.get(lp) {
            Some(Loc::Gpu(p)) => *p,
            Some(Loc::Host(_)) => return Err(format!("seq {id} page {lp} is already on the host")),
            None => return Err(format!("seq {id} has no logical page {lp}")),
        };
        if self.gpu_ref[p as usize] != 1 {
            return Err(format!("physical page {p} is shared; shared pages are not evicted"));
        }
        let slot = self.host_free.pop().ok_or_else(|| "no free host slot (budget exhausted or copies in flight)".to_string())?;
        // the copy reads the page: it must come after every compute operation queued so far
        let ec = self.event()?;
        ec.record(compute)?;
        wait_event(&self.copy, &ec)?;
        self.ev_pool.push(ec);
        let tb = self.timed_begin()?;
        let pb = self.kv.page_bytes();
        let (dst, src) = (self.host_ptr(slot), self.pool.page_ptr(p));
        self.gpu.d2h_async(dst, src, pb, &self.copy)?;
        self.timed_end(tb)?;
        let ed = self.event()?;
        ed.record(&self.copy)?;
        self.gpu_ref[p as usize] = 0;
        self.retire.push((ed, Retire::Gpu(p)));
        self.seqs[id].loc[lp] = Loc::Host(slot);
        self.stats.evictions += 1;
        self.stats.d2h_bytes += pb as u64;
        Ok(())
    }

    /// Demotes every privately owned resident page of a sequence (tail included). Returns the number demoted.
    pub fn evict_seq(&mut self, compute: &Stream, id: SeqId) -> Result<usize, String> {
        let lps: Vec<usize> = (0..self.seqs[id].loc.len())
            .filter(|&lp| matches!(self.seqs[id].loc[lp], Loc::Gpu(p) if self.gpu_ref[p as usize] == 1))
            .collect();
        for &lp in &lps {
            self.evict_page(compute, id, lp)?;
        }
        Ok(lps.len())
    }

    fn timed_begin(&mut self) -> Result<Option<Event>, String> {
        if self.timeline.is_none() {
            return Ok(None);
        }
        let e = self.event()?;
        e.record(&self.copy)?;
        Ok(Some(e))
    }

    fn timed_end(&mut self, begin: Option<Event>) -> Result<(), String> {
        if let Some(b) = begin {
            let e = self.event()?;
            e.record(&self.copy)?;
            self.timeline.as_mut().expect("timeline enabled").push((b, e));
        }
        Ok(())
    }

    /// Restores logical page `lp` of `id` into the free physical page `target` (asynchronous H2D on the copy stream).
    /// The next `forward` of the sequence waits for the copy.
    pub fn restore_page_to(&mut self, id: SeqId, lp: usize, target: u32) -> Result<(), String> {
        let slot = match self.seqs[id].loc.get(lp) {
            Some(Loc::Host(s)) => *s,
            _ => return Err(format!("seq {id} page {lp} is not on the host")),
        };
        if let Some(e) = self.take_page(target)? {
            // the page's previous user (compute read or eviction copy) is behind this event
            wait_event(&self.copy, &e)?;
            self.ev_pool.push(e);
        }
        let pb = self.kv.page_bytes();
        let tb = self.timed_begin()?;
        let (dst, src) = (self.pool.page_ptr(target), self.host_ptr(slot) as *const u8);
        self.gpu.h2d_async(dst, src, pb, &self.copy)?;
        self.timed_end(tb)?;
        let e_ready = self.event()?;
        e_ready.record(&self.copy)?;
        self.seqs[id].ready.push(e_ready);
        let e_host = self.event()?;
        e_host.record(&self.copy)?;
        self.retire.push((e_host, Retire::Host(slot)));
        self.gpu_ref[target as usize] = 1;
        self.seqs[id].loc[lp] = Loc::Gpu(target);
        self.stats.restores += 1;
        self.stats.h2d_bytes += pb as u64;
        Ok(())
    }

    /// Restores every host-resident page of `id` to free pages (the caller picks them with `free_gpu_pages`).
    pub fn restore_seq_to(&mut self, id: SeqId, targets: &[u32]) -> Result<(), String> {
        let hosts: Vec<usize> = (0..self.seqs[id].loc.len())
            .filter(|&lp| matches!(self.seqs[id].loc[lp], Loc::Host(_)))
            .collect();
        if hosts.len() > targets.len() {
            return Err(format!("{} host pages but {} targets", hosts.len(), targets.len()));
        }
        for (lp, &t) in hosts.iter().zip(targets) {
            self.restore_page_to(id, *lp, t)?;
        }
        Ok(())
    }

    /// Restores every host-resident page of `id`, demoting other unpinned pages (per `policy`) when the pool is full.
    /// Fails (without a host wait) if the free pages are still in flight: call `checkpoint` and retry.
    pub fn restore_seq(&mut self, compute: &Stream, id: SeqId, policy: &mut dyn EvictPolicy) -> Result<(), String> {
        self.reap();
        let n = (0..self.seqs[id].loc.len()).filter(|&lp| matches!(self.seqs[id].loc[lp], Loc::Host(_))).count();
        self.make_room(compute, policy, n, Some(id))?;
        if self.gpu_free.len() + self.pending_gpu() < n {
            return Err(format!("restore needs {n} pages, {} free, {} retiring", self.gpu_free.len(), self.pending_gpu()));
        }
        let targets = self.pick_targets(n);
        self.restore_seq_to(id, &targets)
    }

    /// Demotes pages (per `policy`) until `n` physical pages are free or in flight. `protect` is never demoted.
    pub fn make_room(&mut self, compute: &Stream, policy: &mut dyn EvictPolicy, n: usize, protect: Option<SeqId>) -> Result<(), String> {
        self.reap();
        loop {
            if self.gpu_free.len() + self.pending_gpu() >= n {
                return Ok(());
            }
            let cands = self.candidates(protect);
            let Some(i) = policy.choose(&cands) else { return Ok(()) };
            let c = cands[i];
            self.evict_page(compute, c.seq, c.lp)?;
        }
    }

    /// Makes logical pages up to `new_len` positions exist (fresh pages are zeroed on `compute`).
    pub fn reserve(&mut self, compute: &Stream, id: SeqId, new_len: usize, policy: &mut dyn EvictPolicy) -> Result<(), String> {
        let ps = self.kv.page_size;
        let need = new_len.div_ceil(ps);
        let have = self.seqs[id].loc.len();
        if need > have {
            self.make_room(compute, policy, need - have, Some(id))?;
            if self.gpu_free.len() + self.pending_gpu() < need - have {
                return Err(format!("out of GPU pages: need {}, {} free ({} retiring)", need - have, self.gpu_free.len(), self.pending_gpu()));
            }
            for _ in have..need {
                let (p, rel) = self.claim_gpu().expect("checked");
                if let Some(e) = rel {
                    wait_event(compute, &e)?;
                    self.ev_pool.push(e);
                }
                self.gpu_ref[p as usize] = 1;
                self.gpu.memset_async(self.pool.page_ptr(p), 0, self.kv.page_bytes(), compute)?;
                let s = &mut self.seqs[id];
                s.loc.push(Loc::Gpu(p));
                s.last_used.push(self.tick);
            }
        }
        if new_len > self.seqs[id].len {
            self.seqs[id].len = new_len;
        }
        Ok(())
    }

    /// Copy-on-write: gives `id` private copies of the shared pages that hold positions [start, end).
    pub fn prepare_write(&mut self, compute: &Stream, id: SeqId, start: usize, end: usize, policy: &mut dyn EvictPolicy) -> Result<(), String> {
        if start >= end {
            return Ok(());
        }
        let ps = self.kv.page_size;
        let (lp0, lp1) = (start / ps, (end - 1) / ps);
        let mut shared = Vec::new();
        for lp in lp0..=lp1 {
            match self.seqs[id].loc[lp] {
                Loc::Gpu(p) if self.gpu_ref[p as usize] > 1 => shared.push(lp),
                Loc::Gpu(_) => {}
                Loc::Host(_) => return Err(format!("seq {id} page {lp} is evicted; restore before writing")),
            }
        }
        if shared.is_empty() {
            return Ok(());
        }
        self.make_room(compute, policy, shared.len(), Some(id))?;
        if self.gpu_free.len() + self.pending_gpu() < shared.len() {
            return Err(format!("copy-on-write needs {} pages, {} free", shared.len(), self.gpu_free.len()));
        }
        let pb = self.kv.page_bytes();
        for lp in shared {
            let old = match self.seqs[id].loc[lp] {
                Loc::Gpu(p) => p,
                _ => unreachable!(),
            };
            let (q, rel) = self.claim_gpu().expect("checked");
            if let Some(e) = rel {
                wait_event(compute, &e)?;
                self.ev_pool.push(e);
            }
            self.gpu.d2d_async(self.pool.page_ptr(q), self.pool.page_ptr(old), pb, compute)?;
            self.gpu_ref[old as usize] -= 1;
            self.gpu_ref[q as usize] = 1;
            self.seqs[id].loc[lp] = Loc::Gpu(q);
            self.stats.cow_copies += 1;
            self.stats.d2d_bytes += pb as u64;
        }
        Ok(())
    }

    /// A new sequence that shares every resident page of `id` (reference counts +1). Host-resident pages are refused.
    pub fn fork(&mut self, id: SeqId) -> Result<SeqId, String> {
        let src = &self.seqs[id];
        if src.loc.iter().any(|l| matches!(l, Loc::Host(_))) {
            return Err("fork of a sequence with evicted pages: restore it first".into());
        }
        let loc = src.loc.clone();
        let last_used = src.last_used.clone();
        let len = src.len;
        for l in &loc {
            if let Loc::Gpu(p) = l {
                self.gpu_ref[*p as usize] += 1;
            }
        }
        self.seqs.push(Seq { loc, last_used, len, ready: Vec::new(), pinned: false, live: true, sched_tick: 0 });
        Ok(self.seqs.len() - 1)
    }

    /// Drops a sequence. Its pages go back to the pool once the compute stream (or the copy stream, for host slots)
    /// has passed the release.
    pub fn release(&mut self, compute: &Stream, id: SeqId) -> Result<(), String> {
        let locs = std::mem::take(&mut self.seqs[id].loc);
        let ready = std::mem::take(&mut self.seqs[id].ready);
        for e in ready {
            self.ev_pool.push(e);
        }
        for l in locs {
            match l {
                Loc::Gpu(p) => {
                    self.gpu_ref[p as usize] -= 1;
                    if self.gpu_ref[p as usize] == 0 {
                        let e = self.event()?;
                        e.record(compute)?;
                        self.retire.push((e, Retire::Gpu(p)));
                    }
                }
                Loc::Host(s) => {
                    let e = self.event()?;
                    e.record(&self.copy)?;
                    self.retire.push((e, Retire::Host(s)));
                }
            }
        }
        self.seqs[id].len = 0;
        self.seqs[id].last_used.clear();
        self.seqs[id].live = false;
        Ok(())
    }

    /// Moves every privately owned page of `id` to a random set of free physical pages (device-to-device copy on
    /// `compute`). Returns the number of pages moved. Every new id differs from the old one.
    pub fn relocate(&mut self, compute: &Stream, id: SeqId, seed: u64) -> Result<usize, String> {
        self.reap();
        let lps: Vec<usize> = (0..self.seqs[id].loc.len())
            .filter(|&lp| matches!(self.seqs[id].loc[lp], Loc::Gpu(p) if self.gpu_ref[p as usize] == 1))
            .collect();
        let n = lps.len();
        // targets: free pages and retiring pages (a retiring page is waited for on `compute`); live pages are never
        // candidates, so no target equals a page this call moves from
        let mut avail: Vec<u32> = self.gpu_free.clone();
        avail.extend(self.retire.iter().filter_map(|(_, r)| match r {
            Retire::Gpu(p) => Some(*p),
            Retire::Host(_) => None,
        }));
        if avail.len() < n {
            return Err(format!("relocation needs {n} pages, {} available", avail.len()));
        }
        // partial Fisher-Yates picks n distinct targets at random
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let na = avail.len();
        for i in 0..n {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let j = i + (rng as usize) % (na - i);
            avail.swap(i, j);
        }
        let targets: Vec<u32> = avail[..n].to_vec();
        let pb = self.kv.page_bytes();
        for (k, &lp) in lps.iter().enumerate() {
            let old = match self.seqs[id].loc[lp] {
                Loc::Gpu(p) => p,
                _ => unreachable!(),
            };
            let new = targets[k];
            debug_assert_ne!(old, new);
            if let Some(e) = self.take_page(new)? {
                wait_event(compute, &e)?;
                self.ev_pool.push(e);
            }
            self.gpu.d2d_async(self.pool.page_ptr(new), self.pool.page_ptr(old), pb, compute)?;
            self.gpu_ref[old as usize] = 0;
            self.gpu_ref[new as usize] = 1;
            let e = self.event()?;
            e.record(compute)?;
            self.retire.push((e, Retire::Gpu(old)));
            self.seqs[id].loc[lp] = Loc::Gpu(new);
            self.stats.relocated_pages += 1;
            self.stats.d2d_bytes += pb as u64;
        }
        Ok(n)
    }

    /// Decode or prefill of `t` tokens at [start, start + t) for sequence `id` on layer `layer`. Reserves and makes
    /// writable the pages it needs, waits for pending restores on `compute`, uploads the physical page list and runs
    /// the layer. Queues work only; the host does not wait.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&mut self, compute: &Stream, id: SeqId, layer: &FullAttnLayer, start: usize, t: usize,
                   x: CUdeviceptr, y: CUdeviceptr, policy: &mut dyn EvictPolicy) -> Result<(), String> {
        if t == 0 {
            return Ok(());
        }
        if layer.cfg != self.attn {
            return Err("layer shape differs from the engine's attention shape".into());
        }
        if start > self.seqs[id].len {
            return Err(format!("start {start} beyond sequence length {}", self.seqs[id].len));
        }
        if start + t > self.max_ctx || t > self.max_tokens {
            return Err(format!("call of {t} tokens at {start} exceeds the engine limits"));
        }
        let ps = self.kv.page_size;
        self.reserve(compute, id, start + t, policy)?;
        self.prepare_write(compute, id, start, start + t, policy)?;
        for e in std::mem::take(&mut self.seqs[id].ready) {
            wait_event(compute, &e)?;
            self.ev_pool.push(e);
        }
        // the page list goes into the next pinned ring slot; a slot is reused only after the copy behind it completed
        let slot = self.ptab_next;
        self.ptab_next = (slot + 1) % PTAB_RING;
        if let Some(e) = self.ptab_ev[slot].take() {
            if !event_done(&e) {
                e.synchronize()?;
                self.stats.ring_waits += 1;
            }
            self.ev_pool.push(e);
        }
        let dst = unsafe { (self.ptab.ptr as *mut u32).add(slot * self.max_pages) };
        let n_lp = self.seqs[id].loc.len();
        for (lp, l) in self.seqs[id].loc.iter().enumerate() {
            match l {
                Loc::Gpu(p) => unsafe { *dst.add(lp) = *p },
                Loc::Host(_) => return Err(format!("seq {id} page {lp} is evicted; restore before forward")),
            }
        }
        self.gpu.h2d_async(self.pages_dev.ptr, dst as *const u8, n_lp * 4, compute)?;
        let e = self.event()?;
        e.record(compute)?;
        self.ptab_ev[slot] = Some(e);
        self.tick += 1;
        let last_lp = (start + t - 1) / ps;
        for lp in 0..=last_lp {
            self.seqs[id].last_used[lp] = self.tick;
        }
        forward_paged(self.gpu, compute, layer, &self.pool, self.pages_dev.ptr, &self.scratch, start, t, x, y)?;
        self.stats.forwards += 1;
        Ok(())
    }

    /// Frees all device and host storage. Synchronises the copy stream first.
    pub fn free(self) -> Result<(), String> {
        let gpu = self.gpu;
        self.copy.sync()?;
        gpu.free(self.pages_dev)?;
        self.scratch.free(gpu)?;
        self.pool.free(gpu)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Step-boundary residency policies (host only). The choice is made between decode steps from the pages that the
// indexer selected in earlier steps (the union over full-attention layers, i.e. what the model read). It never runs
// inside a layer, and it does not touch the device: the caller turns the chosen set into evict/restore calls.

/// Sliding window over the decode steps' selections of one sequence: per logical page, the number of steps in the
/// window that selected it (`mass`) and the last step that selected it (`last`).
pub struct SelectionWindow {
    window: usize,
    steps: VecDeque<Vec<usize>>,
    mass: Vec<u32>,
    last: Vec<Option<u64>>,
    step: u64,
}

impl SelectionWindow {
    pub fn new(window: usize, n_pages: usize) -> Self {
        assert!(window >= 1);
        Self { window, steps: VecDeque::new(), mass: vec![0; n_pages], last: vec![None; n_pages], step: 0 }
    }

    /// Records the logical pages selected by one decode step. Duplicates are ignored.
    pub fn record(&mut self, pages: &[usize]) {
        let mut v = pages.to_vec();
        v.sort_unstable();
        v.dedup();
        for &p in &v {
            if p >= self.mass.len() {
                self.mass.resize(p + 1, 0);
                self.last.resize(p + 1, None);
            }
            self.mass[p] += 1;
            self.last[p] = Some(self.step);
        }
        self.steps.push_back(v);
        if self.steps.len() > self.window {
            for p in self.steps.pop_front().unwrap_or_default() {
                self.mass[p] -= 1;
            }
        }
        self.step += 1;
    }

    /// Steps in the window that selected logical page `p`.
    pub fn mass(&self, p: usize) -> u32 {
        self.mass.get(p).copied().unwrap_or(0)
    }

    /// Last step (0-based, absolute) that selected logical page `p`.
    pub fn last(&self, p: usize) -> Option<u64> {
        self.last.get(p).copied().flatten()
    }

    /// Pages selected by the most recent step (the prediction for the next one).
    pub fn previous(&self) -> &[usize] {
        self.steps.back().map(|v| v.as_slice()).unwrap_or(&[])
    }

    pub fn steps_recorded(&self) -> u64 {
        self.step
    }
}

/// Residency policies compared under one GPU page budget (docs/VCE.md, section 9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentPolicy {
    /// Most recently selected pages first (last-access order of the indexer selection).
    Lru,
    /// The `sinks` first pages and then the most recent pages by position; access history is ignored.
    Recency { sinks: usize },
    /// Highest selection mass over the window first (ties: more recent, then later position).
    Importance,
    /// Engramer-style: the previous step's selection is the prediction and is kept first; the rest of the budget is
    /// filled in importance order. The set is prefetched one step ahead (the transfer overlaps the step).
    Engram,
}

impl ResidentPolicy {
    pub fn name(&self) -> &'static str {
        match self {
            ResidentPolicy::Lru => "lru",
            ResidentPolicy::Recency { .. } => "recency",
            ResidentPolicy::Importance => "importance",
            ResidentPolicy::Engram => "engram",
        }
    }

    /// Logical pages to keep on the GPU for the next step, sorted ascending, at most `budget` of them. The tail page
    /// (where the next token is written) is always kept. When `n_pages <= budget` every page is kept.
    pub fn choose(&self, w: &SelectionWindow, n_pages: usize, budget: usize) -> Vec<usize> {
        if n_pages <= budget {
            return (0..n_pages).collect();
        }
        assert!(budget >= 1, "budget must hold at least the tail page");
        let tail = n_pages - 1;
        let rest = budget - 1;
        let mut keep: Vec<usize> = Vec::with_capacity(budget);
        // Candidates in preference order (most preferred first), excluding the tail.
        let by_recent = |a: &usize, b: &usize| (w.last(*b), *b).cmp(&(w.last(*a), *a));
        let by_importance = |a: &usize, b: &usize| {
            (w.mass(*b), w.last(*b), *b).cmp(&(w.mass(*a), w.last(*a), *a))
        };
        match *self {
            ResidentPolicy::Lru => {
                let mut order: Vec<usize> = (0..tail).collect();
                order.sort_by(by_recent);
                keep.extend(order.into_iter().take(rest));
            }
            ResidentPolicy::Recency { sinks } => {
                let s = sinks.min(rest).min(tail);
                keep.extend(0..s);
                keep.extend((s..tail).rev().take(rest - s));
            }
            ResidentPolicy::Importance => {
                let mut order: Vec<usize> = (0..tail).collect();
                order.sort_by(by_importance);
                keep.extend(order.into_iter().take(rest));
            }
            ResidentPolicy::Engram => {
                let mut prev: Vec<usize> = w.previous().iter().copied().filter(|&p| p < tail).collect();
                prev.sort_by(by_importance);
                prev.truncate(rest);
                let mut order: Vec<usize> = (0..tail).filter(|p| !prev.contains(p)).collect();
                order.sort_by(by_importance);
                keep.extend(prev.iter().copied());
                keep.extend(order.into_iter().take(rest - prev.len()));
            }
        }
        keep.push(tail);
        keep.sort_unstable();
        keep.dedup();
        keep
    }
}

/// Result of replaying a selection trace under one policy (`simulate`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimStats {
    pub steps: usize,
    /// Logical pages the indexer selected, summed over steps.
    pub needed: u64,
    /// Needed pages that were resident at the step.
    pub hits: u64,
    /// Needed pages that were not resident (a restore would have been needed).
    pub misses: u64,
    /// Pages moved to the GPU and off the GPU between steps.
    pub h2d_pages: u64,
    pub d2h_pages: u64,
    /// Host time spent choosing residency (plus recording the selection), summed over steps.
    pub decide_ns: u128,
    pub max_decide_ns: u128,
}

impl SimStats {
    pub fn hit_rate(&self) -> f64 {
        if self.needed == 0 { 1.0 } else { self.hits as f64 / self.needed as f64 }
    }
}

/// Replays `trace` (the logical pages selected at each decode step, tail page included) under `policy` with
/// `budget` GPU pages. Residency for step t is decided at the boundary before it, from the selections of steps < t.
/// The first step starts with an empty window.
pub fn simulate(policy: ResidentPolicy, trace: &[Vec<usize>], n_pages: usize, budget: usize, window: usize) -> SimStats {
    let mut w = SelectionWindow::new(window, n_pages);
    let mut st = SimStats::default();
    let mut resident = vec![false; n_pages];
    let t0 = std::time::Instant::now();
    for p in policy.choose(&w, n_pages, budget) {
        resident[p] = true;
        st.h2d_pages += 1;
    }
    st.decide_ns += t0.elapsed().as_nanos();
    for needed in trace {
        st.steps += 1;
        for &p in needed {
            st.needed += 1;
            if resident[p] {
                st.hits += 1;
            } else {
                st.misses += 1;
            }
        }
        let t = std::time::Instant::now();
        w.record(needed);
        let next = policy.choose(&w, n_pages, budget);
        let mut new_res = vec![false; n_pages];
        for &p in &next {
            new_res[p] = true;
            if !resident[p] {
                st.h2d_pages += 1;
            }
        }
        for p in 0..n_pages {
            if resident[p] && !new_res[p] {
                st.d2h_pages += 1;
            }
        }
        resident = new_res;
        let dt = t.elapsed().as_nanos();
        st.decide_ns += dt;
        st.max_decide_ns = st.max_decide_ns.max(dt);
    }
    st
}

#[cfg(test)]
mod residency_tests {
    use super::*;

    #[test]
    fn window_mass_expires_with_the_window() {
        let mut w = SelectionWindow::new(2, 8);
        w.record(&[1, 3, 3]);
        w.record(&[3]);
        assert_eq!((w.mass(1), w.mass(3)), (1, 2));
        w.record(&[5]);
        assert_eq!((w.mass(1), w.mass(3), w.mass(5)), (0, 1, 1));
        assert_eq!(w.last(3), Some(1));
        assert_eq!(w.last(0), None);
    }

    #[test]
    fn every_policy_keeps_tail_and_fills_budget() {
        let mut w = SelectionWindow::new(4, 10);
        w.record(&[2, 4, 7]);
        for p in [ResidentPolicy::Lru, ResidentPolicy::Recency { sinks: 2 }, ResidentPolicy::Importance, ResidentPolicy::Engram] {
            let k = p.choose(&w, 10, 5);
            assert_eq!(k.len(), 5, "{}", p.name());
            assert!(k.contains(&9), "{} must keep the tail", p.name());
            assert!(k.windows(2).all(|x| x[0] < x[1]));
        }
        assert_eq!(ResidentPolicy::Importance.choose(&w, 4, 4), vec![0, 1, 2, 3]);
    }

    #[test]
    fn importance_prefers_mass_over_recency() {
        let mut w = SelectionWindow::new(8, 10);
        for _ in 0..3 {
            w.record(&[1]);
        }
        w.record(&[6]);
        w.record(&[7]);
        // budget 3 = tail 9 + two pages. Importance: page 1 (mass 3), then 7 (mass 1, newer than 6).
        assert_eq!(ResidentPolicy::Importance.choose(&w, 10, 3), vec![1, 7, 9]);
        // LRU: the two most recently selected pages, 7 and 6.
        assert_eq!(ResidentPolicy::Lru.choose(&w, 10, 3), vec![6, 7, 9]);
    }

    #[test]
    fn recency_keeps_sinks_then_newest_positions() {
        let w = SelectionWindow::new(1, 12);
        assert_eq!(ResidentPolicy::Recency { sinks: 2 }.choose(&w, 12, 6), vec![0, 1, 8, 9, 10, 11]);
    }

    #[test]
    fn engram_keeps_previous_selection_first() {
        let mut w = SelectionWindow::new(4, 12);
        w.record(&[2, 3]);
        w.record(&[5]);
        // previous selection is {5}; it is kept although its mass is the lowest of the window's pages
        let k = ResidentPolicy::Engram.choose(&w, 12, 3);
        assert!(k.contains(&5) && k.contains(&11));
        assert_eq!(k.len(), 3);
    }

    #[test]
    fn full_budget_is_all_pages_for_every_policy() {
        let w = SelectionWindow::new(1, 4);
        for p in [ResidentPolicy::Lru, ResidentPolicy::Recency { sinks: 1 }, ResidentPolicy::Importance, ResidentPolicy::Engram] {
            assert_eq!(p.choose(&w, 4, 4), vec![0, 1, 2, 3]);
        }
    }

    #[test]
    fn simulate_counts_hits_and_moves() {
        // 4 pages, budget 2, the tail (page 3) is always resident; the trace repeats {0, 3}
        let trace: Vec<Vec<usize>> = (0..6).map(|_| vec![0, 3]).collect();
        let s = simulate(ResidentPolicy::Importance, &trace, 4, 2, 4);
        assert_eq!(s.steps, 6);
        assert_eq!(s.needed, 12);
        // step 0 starts from an empty window: the choice is by position, pages {2,3} are resident, page 0 misses
        assert_eq!(s.misses, 1);
        assert_eq!(s.hits, 11);
        assert!(s.decide_ns > 0);
    }

    #[test]
    fn simulate_with_full_budget_never_misses() {
        let trace: Vec<Vec<usize>> = vec![vec![0, 5], vec![9], vec![2, 3, 4]];
        for p in [ResidentPolicy::Lru, ResidentPolicy::Importance, ResidentPolicy::Engram] {
            let s = simulate(p, &trace, 10, 10, 2);
            assert_eq!(s.misses, 0);
            assert_eq!(s.d2h_pages, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(seq: SeqId, lp: usize, last_used: u64) -> Cand {
        Cand { seq, lp, last_used, seq_tick: 0 }
    }

    #[test]
    fn seq_lru_demotes_the_least_recently_scheduled_sequence_first() {
        // seq 1 was scheduled at tick 3, seq 0 at tick 8: seq 1's pages go first, in logical order
        let c = [Cand { seq: 0, lp: 0, last_used: 9, seq_tick: 8 }, Cand { seq: 1, lp: 2, last_used: 4, seq_tick: 3 },
                 Cand { seq: 1, lp: 0, last_used: 4, seq_tick: 3 }];
        assert_eq!(SeqLruPolicy.choose(&c), Some(2));
        assert_eq!(SeqLruPolicy.choose(&[]), None);
    }

    #[test]
    fn lru_picks_least_recently_used_across_sequences() {
        let c = [cand(0, 5, 9), cand(1, 0, 3), cand(0, 2, 7)];
        assert_eq!(LruPolicy.choose(&c), Some(1));
        assert_eq!(LruPolicy.choose(&[]), None);
    }

    #[test]
    fn recency_picks_oldest_logical_page_ignoring_access() {
        let c = [cand(0, 5, 0), cand(1, 4, 99), cand(0, 2, 50)];
        assert_eq!(RecencyPolicy.choose(&c), Some(2));
        // LRU disagrees on the same candidates: the page touched at tick 0 is the one at logical page 5
        assert_eq!(LruPolicy.choose(&c), Some(0));
    }

    #[test]
    fn ngram_predictor_follows_induction_then_recency() {
        let ps = 4;
        // pages: [1 2 3 4] [5 1 2 3] [9 9 9 9]; the bigram (1,2) continues with 3 (page 0 and page 1)
        let toks: Vec<u32> = vec![1, 2, 3, 4, 5, 1, 2, 3, 9, 9, 9, 9];
        let mut p = NgramPrefetch::new(2);
        p.on_page_full(&toks, 0, ps);
        p.on_page_full(&toks, 1, ps);
        // history ends with (1,2): continuation of the earlier (1,2) is at position 2 (page 0); the later one is at 6 (page 1)
        let hist = &toks[..7];
        assert_eq!(p.predict(hist, ps, 2), vec![1, 0]);
        // no match: recency only
        assert_eq!(p.predict(&[7, 8], ps, 2), vec![0]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// C5: page residency on the real model (GpuModel). The indexer's block selection is computed for every block; the
// attention reads only the selected blocks whose page is resident (kernel fa_hook, crates/gpu/src/fullattn.rs). The
// selection statistics of a step are read back at the step boundary (one small D2H, the only host wait), the policy
// chooses the resident set for the next step, and the difference is enqueued on the copy stream: evictions (D2H of the
// page image to pinned host memory, the GPU page is then free) and restores (H2D into a free GPU page). The next
// forward waits for the copies device-side (cuStreamWaitEvent on the compute stream); the host never waits for them.
//
// Timing caveat: the next forward's attention needs every restored page, so the compute stream waits for the whole
// restore. Overlap of the copies with the step would need the wait inside the attention kernels (forward.rs), which is
// not done here; the copy time is therefore added to the step, not hidden.
use std::time::Instant;

use crate::forward::{Attn, GpuModel, Sequence};
use crate::fullattn::PageTable;

/// Result of one step boundary.
#[derive(Clone, Copy, Debug, Default)]
pub struct BoundaryReport {
    /// Logical pages of the sequence (after the step).
    pub pages: usize,
    /// Logical pages selected by at least one block of the step (any full layer).
    pub selected_pages: usize,
    /// Of those, pages that were not resident (their selected blocks were not attended).
    pub missed_pages: usize,
    /// Selected blocks over the full layers, and those in non-resident pages.
    pub selected_blocks: u64,
    pub missed_blocks: u64,
    pub resident_after: usize,
    pub evicted: usize,
    pub restored: usize,
    pub h2d_bytes: usize,
    pub d2h_bytes: usize,
    /// Host time: waiting for the stats copy (the only host wait), policy decision, enqueueing the moves.
    pub wait_us: f64,
    pub decide_us: f64,
    pub enqueue_us: f64,
}

/// Host-side state of the residency driver of one sequence.
pub struct PageResidency {
    pub policy: ResidentPolicy,
    /// GPU pages the sequence may hold after a boundary (the tail page is always among them).
    pub budget: usize,
    pub window: SelectionWindow,
    copy: Stream,
    /// Host image of each logical page (allocated on first eviction, kept: pages are immutable once full).
    host: Vec<Option<PinnedBuf>>,
    page_bytes: usize,
    seed: u64,
}

impl PageResidency {
    fn apply(&mut self, gm: &mut GpuModel, table: &mut PageTable, keep: &[usize], cycle: bool)
        -> Result<(usize, usize, usize, usize), String> {
        // compute is idle here (the caller has synchronised): page reuse below is ordered by the copy stream only
        gm.s.sync()?;
        let n = table.pages().len();
        let mut in_keep = vec![false; n];
        for &j in keep {
            in_keep[j] = true;
        }
        let pb = self.page_bytes;
        let (mut evicted, mut restored, mut h2d, mut d2h) = (0, 0, 0, 0);
        for j in 0..n {
            let resident = table.hook().ok_or("residency: no hook")?.resident[j];
            if resident && (cycle || !in_keep[j]) {
                let p = table.unmap(j)?;
                if self.host[j].is_none() {
                    self.host[j] = Some(gm.gpu.pinned(pb)?);
                }
                let hb = self.host[j].as_ref().ok_or("host image")?;
                gm.gpu.d2h_async(hb.ptr as *mut u8, gm.pool.page_ptr(p), pb, &self.copy)?;
                gm.pool.give(p);
                evicted += 1;
                d2h += pb;
            }
        }
        if cycle {
            self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            gm.pool.shuffle_free(self.seed);
        }
        for j in 0..n {
            let resident = table.hook().ok_or("residency: no hook")?.resident[j];
            if !resident && in_keep[j] {
                let p = gm.pool.take_raw().ok_or("residency: no free GPU page for a restore")?;
                let hb = self.host[j].as_ref().ok_or("restore of a page that was never evicted")?;
                gm.gpu.h2d_async(gm.pool.page_ptr(p), hb.ptr as *const u8, pb, &self.copy)?;
                table.map(j, p)?;
                restored += 1;
                h2d += pb;
            }
        }
        if evicted + restored > 0 {
            let ev = Event::new()?;
            ev.record(&self.copy)?;
            wait_event(&gm.s, &ev)?;
        }
        // device bitmap for the next step, zeroed statistics
        let h = table.hook.as_mut().ok_or("residency: no hook")?;
        let max_pages = h.max_pages;
        {
            let st = h.stage_res.as_mut_slice();
            for (j, slot) in st.iter_mut().enumerate().take(max_pages) {
                *slot = if j < n && h.resident[j] { 1 } else { 0 };
            }
        }
        gm.gpu.h2d_async(h.res.ptr, h.stage_res.as_slice().as_ptr(), max_pages, &gm.s)?;
        gm.gpu.memset_async(h.stats.ptr, 0, h.stats_bytes(), &gm.s)?;
        let resident_after = (0..n).filter(|&j| h.resident[j]).count();
        Ok((evicted + restored, resident_after, h2d, d2h))
    }
}

impl GpuModel {
    /// Turns the residency hook on for a decoded sequence (prefill done, every page resident). Fills the indexer shadow,
    /// then applies the policy's first placement with an empty history. Requires QSA (kpool > 0) on every full layer.
    pub fn residency_enable(&mut self, seq: &mut Sequence, policy: ResidentPolicy, budget: usize, window: usize)
        -> Result<PageResidency, String> {
        let mut kp = None;
        let mut idx_dim = None;
        let mut n_full = 0usize;
        for l in &self.layers {
            if let Attn::Full(fa) = &l.attn {
                n_full += 1;
                if fa.cfg.kpool == 0 {
                    return Err("residency: a full-attention layer has no indexer (kpool 0)".into());
                }
                if kp.is_some_and(|k| k != fa.cfg.kpool) {
                    return Err("residency: full layers with different kpool".into());
                }
                kp = Some(fa.cfg.kpool);
                idx_dim = Some(fa.cfg.idx_dim);
            }
        }
        if n_full != self.pool.cfg.n_layers {
            return Err("residency: full layer count differs from the page store".into());
        }
        let (kp, idx_dim) = (kp.ok_or("no full layers")?, idx_dim.ok_or("no full layers")?);
        let ps = self.limits.page_size;
        let max_pages = self.fa_scratch.max_ctx.div_ceil(ps);
        let max_blocks = self.fa_scratch.max_blocks;
        let dummy = self.pool.take_raw().ok_or("residency: no free page for the dummy entry")?;
        seq.table.enable_hook(&self.gpu, n_full, kp, idx_dim, max_pages, max_blocks, dummy)?;
        {
            let h = seq.table.hook.as_ref().ok_or("hook")?;
            self.gpu.memset_async(h.stats.ptr, 0, h.stats_bytes(), &self.s)?;
        }
        for l in &self.layers {
            if let Attn::Full(fa) = &l.attn {
                fa.fill_shadow(&self.gpu, &self.s, &self.pool, &seq.table, &self.fa_scratch)?;
            }
        }
        let mut drv = PageResidency {
            policy,
            budget,
            window: SelectionWindow::new(window, max_pages),
            copy: self.gpu.stream()?,
            host: (0..max_pages).map(|_| None).collect(),
            page_bytes: self.pool.cfg.page_bytes(),
            seed: 0x5eed,
        };
        let n = seq.table.pages().len();
        let keep = policy.choose(&drv.window, n, budget);
        drv.apply(self, &mut seq.table, &keep, false)?;
        Ok(drv)
    }

    /// Step boundary: reads the step's selection statistics (one small D2H, the only host wait), records the selection,
    /// chooses the resident set for the next step and enqueues the moves. With `cycle`, every page is evicted and
    /// restored to other physical ids (identity test); the resident set is then all pages.
    pub fn residency_boundary(&mut self, seq: &mut Sequence, drv: &mut PageResidency, cycle: bool)
        -> Result<BoundaryReport, String> {
        let n = seq.table.pages().len();
        let (max_pages, stats_bytes) = {
            let h = seq.table.hook().ok_or("residency_boundary without hook")?;
            (h.max_pages, h.stats_bytes())
        };
        let t0 = Instant::now();
        {
            let h = seq.table.hook.as_ref().ok_or("hook")?;
            self.gpu.d2h_async(h.stage_stats.ptr as *mut u8, h.stats.ptr, stats_bytes, &self.s)?;
        }
        self.s.sync()?;
        let wait_us = t0.elapsed().as_secs_f64() * 1e6;

        let t1 = Instant::now();
        let raw = seq.table.hook().ok_or("hook")?.stage_stats.as_slice().to_vec();
        let rd_u32 = |off: usize, j: usize| u32::from_le_bytes(raw[off + j * 4..off + j * 4 + 4].try_into().unwrap());
        let mut rep = BoundaryReport { pages: n, ..Default::default() };
        let mut sel = Vec::new();
        for j in 0..n {
            let cnt = rd_u32(0, j);
            let miss = rd_u32(max_pages * 4, j);
            rep.selected_blocks += cnt as u64;
            rep.missed_blocks += miss as u64;
            if cnt > 0 {
                sel.push(j);
                rep.selected_pages += 1;
            }
            if miss > 0 {
                rep.missed_pages += 1;
            }
        }
        drv.window.record(&sel);
        let keep: Vec<usize> = if cycle { (0..n).collect() } else { drv.policy.choose(&drv.window, n, drv.budget) };
        rep.decide_us = t1.elapsed().as_secs_f64() * 1e6;

        let t2 = Instant::now();
        let (moves, resident_after, h2d, d2h) = drv.apply(self, &mut seq.table, &keep, cycle)?;
        rep.enqueue_us = t2.elapsed().as_secs_f64() * 1e6;
        rep.wait_us = wait_us;
        rep.resident_after = resident_after;
        rep.evicted = if d2h > 0 { d2h / drv.page_bytes } else { 0 };
        rep.restored = if h2d > 0 { h2d / drv.page_bytes } else { 0 };
        rep.h2d_bytes = h2d;
        rep.d2h_bytes = d2h;
        let _ = moves;
        Ok(rep)
    }

    /// Ends a sequence whose hook was on: frees the hook's device buffers and returns its pages (resident and dummy).
    pub fn residency_end(&mut self, mut seq: Sequence) -> Result<(), String> {
        seq.table.release_hooked(&self.gpu, &mut self.pool)?;
        for st in seq.lin.drain(..).flatten() {
            st.free(&self.gpu)?;
        }
        Ok(())
    }
}
