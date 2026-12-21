//! Continuous-batching scheduler over `GpuModel` (Phase B/C serving).
//!
//! Each `step`, in order:
//! (a) admit queued requests while a slot (`SchedConfig::b_max`), the KV pages of the request's worst case
//!     (prompt + max_new) and the free VRAM (`vram_floor + seq_vram_bytes`) are available (FIFO, head of line blocks).
//!     A prompt whose page-aligned prefix has a stored checkpoint starts from that checkpoint (see `Checkpoint`).
//! (b) one batched decode step for every active sequence with a pending token (the batch is rebuilt from the active
//!     set each step, so sequences may join or leave between steps);
//! (c) at most one prefill chunk: the oldest admitted sequence that still has prompt tokens to feed gets the next
//!     `min(chunk, prefill_budget)` tokens (`GpuModel::forward` advances its position). A long prompt therefore delays
//!     the other sequences' decode by at most one chunk per step. When the chunk completes the prompt, its last logits
//!     give the first generated token;
//! (d) collect the tokens, stop sequences at an end-of-generation id or at max_new, release them and free their slots.
//!
//! Generated ids exclude the stop id that ended the sequence. Sampling is greedy (lowest index on ties).
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::Instant;

use engrammer_backend_cuda::runtime::stats;
use engrammer_backend_cuda::runtime::PinnedBuf;
use engrammer_backend_cuda::DeviceBuf;

use crate::forward::{GpuModel, Sequence};
use crate::sample::STOP_IDS;

/// MiB helper for the VRAM thresholds.
pub const MIB: usize = 1 << 20;

#[derive(Clone, Debug)]
pub struct SchedConfig {
    /// Maximum number of active (admitted, not yet released) sequences.
    pub b_max: usize,
    /// Free VRAM (bytes) that admission must leave untouched.
    pub vram_floor: usize,
    /// Device bytes one new sequence allocates (linear-attention state, about 63 MiB for this model).
    pub seq_vram_bytes: usize,
    /// End-of-generation ids; a sampled id in this set finishes the sequence and is not emitted.
    pub stop_ids: Vec<u32>,
    /// Prompt tokens per prefill chunk.
    pub chunk: usize,
    /// Maximum prompt tokens fed per scheduler step (one chunk per step; the chunk is at most this long).
    pub prefill_budget: usize,
    /// Host bytes the checkpoints may hold (pinned memory; LRU). 0 = no host tier.
    pub ckpt_budget: usize,
    /// Device bytes for the GPU tier (most recent checkpoints, restored device to device). 0 = no GPU tier.
    pub ckpt_gpu_budget: usize,
    /// Bytes for the SSD tier (files in `ckpt_ssd_dir`); needs `ckpt_ssd_dir`. 0 = no SSD tier.
    pub ckpt_ssd_budget: usize,
    pub ckpt_ssd_dir: Option<PathBuf>,
}

impl SchedConfig {
    /// True when checkpoints are stored in any tier.
    pub fn ckpt_enabled(&self) -> bool {
        self.ckpt_budget > 0 || self.ckpt_gpu_budget > 0 || (self.ckpt_ssd_budget > 0 && self.ckpt_ssd_dir.is_some())
    }
}

impl Default for SchedConfig {
    fn default() -> Self {
        Self {
            b_max: 8,
            vram_floor: 256 * MIB,
            seq_vram_bytes: 80 * MIB,
            stop_ids: STOP_IDS.iter().map(|&x| x as u32).collect(),
            chunk: 64,
            prefill_budget: 128,
            ckpt_budget: 0,
            ckpt_gpu_budget: 0,
            ckpt_ssd_budget: 0,
            ckpt_ssd_dir: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub id: u64,
    pub prompt: Vec<u32>,
    pub max_new: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Eog,
    MaxNew,
}

#[derive(Clone, Debug)]
pub struct Finished {
    pub id: u64,
    pub tokens: Vec<u32>,
    pub stop: StopReason,
    pub arrived: Instant,
    pub first_token: Instant,
    pub done: Instant,
    /// Emission time of every generated token (same length as `tokens`).
    pub times: Vec<Instant>,
}

/// Where a checkpoint's state lives: device memory, pinned host memory, or a file on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Gpu,
    Host,
    Ssd,
}

/// Device-resident state of a checkpoint (GPU tier).
struct DevState {
    kv: DeviceBuf,
    lin: Vec<Option<(DeviceBuf, DeviceBuf)>>,
    ple: Option<DeviceBuf>,
}

/// Pinned host state of a checkpoint (host tier).
struct HostState {
    kv: PinnedBuf,
    lin: Vec<Option<(PinnedBuf, PinnedBuf)>>,
    ple: Option<PinnedBuf>,
}

/// Raw bytes in a file, in the order kv, then (recurrent, conv) per recurrent layer, then the PLE history (SSD tier).
/// The file is removed when the state is dropped.
struct SsdState {
    path: PathBuf,
    kv_bytes: usize,
    lin: Vec<Option<(usize, usize)>>,
    ple_bytes: usize,
}

impl Drop for SsdState {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

enum Body {
    Gpu(DevState),
    Host(HostState),
    Ssd(SsdState),
}

/// State of a sequence after exactly `tokens`: KV pages of the prefix (logical order), the recurrent and conv state of
/// every recurrent layer, the PLE history and its last ids. A restore always writes into the fresh device state of the
/// restoring sequence (device-to-device from the GPU tier, host-to-device otherwise), so no device memory is shared
/// between a checkpoint and the sequences restored from it.
pub struct Checkpoint {
    pub tokens: Vec<u32>,
    pages: usize,
    body: Body,
    ple_prev: Vec<u32>,
    size: usize,
    /// Logical clock of the last hit or store (LRU order within a tier).
    pub last_used: u64,
    /// Restores served from this entry; stores that found the same prefix already stored (dedup) count here too.
    pub refs: u64,
    /// A shared-prefix boundary (see `submit_shared`): never superseded by a conversation's turn store.
    pub shared: bool,
}

impl Checkpoint {
    /// Bytes of the state (KV pages, linear states, PLE history), in whichever tier it lives.
    pub fn bytes(&self) -> usize {
        self.size
    }

    pub fn tier(&self) -> Tier {
        match self.body {
            Body::Gpu(_) => Tier::Gpu,
            Body::Host(_) => Tier::Host,
            Body::Ssd(_) => Tier::Ssd,
        }
    }

    /// Copies the state of `seq` (which must have consumed exactly `tokens`) into pinned host memory (host tier).
    pub fn capture(m: &mut GpuModel, seq: &Sequence, tokens: &[u32]) -> Result<Self, String> {
        if tokens.is_empty() || seq.pos != tokens.len() {
            return Err(format!("checkpoint: prefix {} tokens does not match sequence position {}", tokens.len(), seq.pos));
        }
        let pages = tokens.len().div_ceil(m.limits.page_size);
        let built = host_from_seq(m, seq, pages);
        let synced = m.s.sync();
        let h = built?;
        synced?;
        Ok(Self::new(tokens, pages, Body::Host(h), seq))
    }

    fn new(tokens: &[u32], pages: usize, body: Body, seq: &Sequence) -> Self {
        let size = body_bytes(&body);
        Self { tokens: tokens.to_vec(), pages, body, ple_prev: seq.ple.prev.clone(), size, last_used: 0, refs: 0, shared: false }
    }

    /// Restores the checkpoint into a fresh sequence (from `new_sequence`, position 0, no pages): reserves the prefix
    /// pages, copies the state into the sequence's own device buffers, and sets the position to the prefix length.
    pub fn restore(&self, m: &mut GpuModel, seq: &mut Sequence) -> Result<(), String> {
        if seq.pos != 0 || !seq.table.is_empty() || seq.lin.len() != self.lin_len() {
            return Err("checkpoint restore: sequence is not fresh".into());
        }
        // reserve exactly the prefix length: the table length then equals `pos` (a page multiple would not)
        seq.table.reserve(&m.gpu, &mut m.pool, &m.s, self.tokens.len())?;
        let copied = match &self.body {
            Body::Gpu(d) => copy_in_dev(m, seq, self.pages, d),
            Body::Host(h) => copy_in_host(m, seq, self.pages, h),
            Body::Ssd(f) => {
                // read the file into pinned buffers; they must outlive the copies, so wait before they are dropped
                match ssd_read(m, f) {
                    Ok(h) => {
                        let r = copy_in_host(m, seq, self.pages, &h);
                        let sy = m.s.sync();
                        r.and(sy)
                    }
                    Err(e) => Err(e),
                }
            }
        };
        let synced = m.s.sync();
        copied?;
        synced?;
        seq.pos = self.tokens.len();
        seq.ple.prev = self.ple_prev.clone();
        Ok(())
    }

    fn lin_len(&self) -> usize {
        match &self.body {
            Body::Gpu(d) => d.lin.len(),
            Body::Host(h) => h.lin.len(),
            Body::Ssd(f) => f.lin.len(),
        }
    }

    /// Releases the state: device buffers are freed, host buffers and the SSD file are released on drop.
    pub fn free(self, m: &GpuModel) -> Result<(), String> {
        if let Body::Gpu(d) = self.body {
            free_dev(m, d)?;
        }
        Ok(())
    }
}

fn body_bytes(b: &Body) -> usize {
    match b {
        Body::Gpu(d) => dev_bytes(d),
        Body::Host(h) => host_bytes(h),
        Body::Ssd(f) => f.kv_bytes + f.lin.iter().flatten().map(|(r, c)| r + c).sum::<usize>() + f.ple_bytes,
    }
}

fn dev_bytes(d: &DevState) -> usize {
    d.kv.bytes + d.lin.iter().flatten().map(|(r, c)| r.bytes + c.bytes).sum::<usize>() + d.ple.as_ref().map_or(0, |p| p.bytes)
}

fn host_bytes(h: &HostState) -> usize {
    h.kv.bytes + h.lin.iter().flatten().map(|(r, c)| r.bytes + c.bytes).sum::<usize>() + h.ple.as_ref().map_or(0, |p| p.bytes)
}

/// Device state of `seq`'s first `pages` pages and linear states (queued on the stream; the caller syncs).
fn dev_from_seq(m: &mut GpuModel, seq: &Sequence, pages: usize) -> Result<DevState, String> {
    let pb = m.pool.cfg.page_bytes();
    let kv = m.gpu.alloc(pages * pb)?;
    for j in 0..pages {
        let src = m.pool.page_ptr(seq.table.pages()[j]);
        m.gpu.d2d_async(kv.ptr + (j * pb) as u64, src, pb, &m.s)?;
    }
    let mut lin = Vec::with_capacity(seq.lin.len());
    for st in &seq.lin {
        lin.push(match st {
            None => None,
            Some(s) => {
                let r = m.gpu.alloc(s.recurrent.bytes)?;
                let c = m.gpu.alloc(s.conv.bytes)?;
                m.gpu.d2d_async(r.ptr, s.recurrent.ptr, s.recurrent.bytes, &m.s)?;
                m.gpu.d2d_async(c.ptr, s.conv.ptr, s.conv.bytes, &m.s)?;
                Some((r, c))
            }
        });
    }
    let ple = if seq.ple.hist.bytes > 0 {
        let h = m.gpu.alloc(seq.ple.hist.bytes)?;
        m.gpu.d2d_async(h.ptr, seq.ple.hist.ptr, seq.ple.hist.bytes, &m.s)?;
        Some(h)
    } else {
        None
    };
    Ok(DevState { kv, lin, ple })
}

/// Pinned host state of `seq` (device-to-host copies queued; the caller syncs).
fn host_from_seq(m: &mut GpuModel, seq: &Sequence, pages: usize) -> Result<HostState, String> {
    let pb = m.pool.cfg.page_bytes();
    let kv = m.gpu.pinned(pages * pb)?;
    for j in 0..pages {
        let src = m.pool.page_ptr(seq.table.pages()[j]);
        m.gpu.d2h_async(unsafe { (kv.ptr as *mut u8).add(j * pb) }, src, pb, &m.s)?;
    }
    let mut lin = Vec::with_capacity(seq.lin.len());
    for st in &seq.lin {
        lin.push(match st {
            None => None,
            Some(s) => {
                let r = m.gpu.pinned(s.recurrent.bytes)?;
                let c = m.gpu.pinned(s.conv.bytes)?;
                m.gpu.d2h_async(r.ptr as *mut u8, s.recurrent.ptr, s.recurrent.bytes, &m.s)?;
                m.gpu.d2h_async(c.ptr as *mut u8, s.conv.ptr, s.conv.bytes, &m.s)?;
                Some((r, c))
            }
        });
    }
    let ple = if seq.ple.hist.bytes > 0 {
        let h = m.gpu.pinned(seq.ple.hist.bytes)?;
        m.gpu.d2h_async(h.ptr as *mut u8, seq.ple.hist.ptr, seq.ple.hist.bytes, &m.s)?;
        Some(h)
    } else {
        None
    };
    Ok(HostState { kv, lin, ple })
}

/// Pinned host copy of a device state (GPU tier to host tier); synchronises before returning.
fn host_from_dev(m: &mut GpuModel, d: &DevState, pages: usize) -> Result<HostState, String> {
    let pb = m.pool.cfg.page_bytes();
    let kv = m.gpu.pinned(d.kv.bytes)?;
    for j in 0..pages {
        m.gpu.d2h_async(unsafe { (kv.ptr as *mut u8).add(j * pb) }, d.kv.ptr + (j * pb) as u64, pb, &m.s)?;
    }
    let mut lin = Vec::with_capacity(d.lin.len());
    for st in &d.lin {
        lin.push(match st {
            None => None,
            Some((r, c)) => {
                let hr = m.gpu.pinned(r.bytes)?;
                let hc = m.gpu.pinned(c.bytes)?;
                m.gpu.d2h_async(hr.ptr as *mut u8, r.ptr, r.bytes, &m.s)?;
                m.gpu.d2h_async(hc.ptr as *mut u8, c.ptr, c.bytes, &m.s)?;
                Some((hr, hc))
            }
        });
    }
    let ple = match &d.ple {
        Some(p) => {
            let h = m.gpu.pinned(p.bytes)?;
            m.gpu.d2h_async(h.ptr as *mut u8, p.ptr, p.bytes, &m.s)?;
            Some(h)
        }
        None => None,
    };
    let synced = m.s.sync();
    synced?;
    Ok(HostState { kv, lin, ple })
}

fn free_dev(m: &GpuModel, d: DevState) -> Result<(), String> {
    m.gpu.free(d.kv)?;
    for (r, c) in d.lin.into_iter().flatten() {
        m.gpu.free(r)?;
        m.gpu.free(c)?;
    }
    if let Some(p) = d.ple {
        m.gpu.free(p)?;
    }
    Ok(())
}

fn copy_in_dev(m: &mut GpuModel, seq: &mut Sequence, pages: usize, d: &DevState) -> Result<(), String> {
    let pb = m.pool.cfg.page_bytes();
    for j in 0..pages {
        let dst = m.pool.page_ptr(seq.table.pages()[j]);
        m.gpu.d2d_async(dst, d.kv.ptr + (j * pb) as u64, pb, &m.s)?;
    }
    for (st, cp) in seq.lin.iter().zip(&d.lin) {
        match (st, cp) {
            (Some(s), Some((r, c))) => {
                m.gpu.d2d_async(s.recurrent.ptr, r.ptr, r.bytes, &m.s)?;
                m.gpu.d2d_async(s.conv.ptr, c.ptr, c.bytes, &m.s)?;
            }
            (None, None) => {}
            _ => return Err("checkpoint restore: layer kinds differ".into()),
        }
    }
    ple_check(seq, d.ple.as_ref().map(|p| p.bytes))?;
    if let Some(p) = &d.ple {
        m.gpu.d2d_async(seq.ple.hist.ptr, p.ptr, p.bytes, &m.s)?;
    }
    Ok(())
}

fn copy_in_host(m: &mut GpuModel, seq: &mut Sequence, pages: usize, h: &HostState) -> Result<(), String> {
    let pb = m.pool.cfg.page_bytes();
    for j in 0..pages {
        let dst = m.pool.page_ptr(seq.table.pages()[j]);
        m.gpu.h2d_async(dst, unsafe { (h.kv.ptr as *const u8).add(j * pb) }, pb, &m.s)?;
    }
    for (st, cp) in seq.lin.iter().zip(&h.lin) {
        match (st, cp) {
            (Some(s), Some((r, c))) => {
                m.gpu.h2d_async(s.recurrent.ptr, r.ptr as *const u8, r.bytes, &m.s)?;
                m.gpu.h2d_async(s.conv.ptr, c.ptr as *const u8, c.bytes, &m.s)?;
            }
            (None, None) => {}
            _ => return Err("checkpoint restore: layer kinds differ".into()),
        }
    }
    ple_check(seq, h.ple.as_ref().map(|p| p.bytes))?;
    if let Some(p) = &h.ple {
        m.gpu.h2d_async(seq.ple.hist.ptr, p.ptr as *const u8, p.bytes, &m.s)?;
    }
    Ok(())
}

fn ple_check(seq: &Sequence, bytes: Option<usize>) -> Result<(), String> {
    let want = bytes.unwrap_or(0);
    if seq.ple.hist.bytes != want {
        return Err("checkpoint restore: PLE history size differs".into());
    }
    Ok(())
}

/// Writes a host state to `path` (SSD tier).
fn ssd_write(path: &PathBuf, h: &HostState) -> Result<SsdState, String> {
    let mut f = std::fs::File::create(path).map_err(|e| format!("ckpt file {}: {e}", path.display()))?;
    let w = |f: &mut std::fs::File, b: &PinnedBuf| f.write_all(b.as_slice()).map_err(|e| format!("ckpt write: {e}"));
    w(&mut f, &h.kv)?;
    let mut lin = Vec::with_capacity(h.lin.len());
    for st in &h.lin {
        lin.push(match st {
            None => None,
            Some((r, c)) => {
                w(&mut f, r)?;
                w(&mut f, c)?;
                Some((r.bytes, c.bytes))
            }
        });
    }
    let ple_bytes = match &h.ple {
        Some(p) => {
            w(&mut f, p)?;
            p.bytes
        }
        None => 0,
    };
    f.sync_all().map_err(|e| format!("ckpt sync: {e}"))?;
    Ok(SsdState { path: path.clone(), kv_bytes: h.kv.bytes, lin, ple_bytes })
}

/// Reads an SSD state back into pinned host buffers.
fn ssd_read(m: &mut GpuModel, s: &SsdState) -> Result<HostState, String> {
    let mut f = std::fs::File::open(&s.path).map_err(|e| format!("ckpt file {}: {e}", s.path.display()))?;
    let mut rd = |n: usize| -> Result<PinnedBuf, String> {
        let mut b = m.gpu.pinned(n)?;
        f.read_exact(b.as_mut_slice()).map_err(|e| format!("ckpt read: {e}"))?;
        Ok(b)
    };
    let kv = rd(s.kv_bytes)?;
    let mut lin = Vec::with_capacity(s.lin.len());
    for st in &s.lin {
        lin.push(match st {
            None => None,
            Some((r, c)) => Some((rd(*r)?, rd(*c)?)),
        });
    }
    let ple = if s.ple_bytes > 0 { Some(rd(s.ple_bytes)?) } else { None };
    Ok(HostState { kv, lin, ple })
}

/// Tiered checkpoint store: entries keyed by the hash of their token prefix (a prefix is stored once and referenced).
#[derive(Default)]
pub struct CkptStore {
    map: HashMap<u64, Checkpoint>,
    clock: u64,
    ssd_seq: u64,
}

impl CkptStore {
    fn used(&self, t: Tier) -> usize {
        self.map.values().filter(|c| c.tier() == t).map(|c| c.size).sum()
    }

    /// Bytes per tier: (gpu, host, ssd).
    pub fn bytes_by_tier(&self) -> (usize, usize, usize) {
        (self.used(Tier::Gpu), self.used(Tier::Host), self.used(Tier::Ssd))
    }
}

struct Active {
    id: u64,
    prompt: Vec<u32>,
    max_new: usize,
    seq: Sequence,
    pages: usize,
    /// Admission order (the prefill chunk goes to the oldest sequence that still has prompt tokens).
    order: u64,
    /// Prompt tokens already in the sequence (from a checkpoint or from fed chunks).
    prefilled: usize,
    arrived: Instant,
    first_token: Option<Instant>,
    /// Last generated id, not yet fed to the model.
    pending: Option<u32>,
    out: Vec<u32>,
    times: Vec<Instant>,
    done: Option<StopReason>,
}

impl Active {
    /// Records a sampled id: a stop id ends the sequence (not emitted); otherwise the id is emitted and becomes pending.
    /// Returns the id when it was emitted (None for a stop id).
    fn accept(&mut self, tok: u32, stops: &[u32]) -> Option<u32> {
        self.pending = None;
        let now = Instant::now();
        if self.first_token.is_none() {
            self.first_token = Some(now);
        }
        if stops.contains(&tok) {
            self.done = Some(StopReason::Eog);
            return None;
        }
        self.out.push(tok);
        self.times.push(now);
        if self.out.len() >= self.max_new {
            self.done = Some(StopReason::MaxNew);
        } else {
            self.pending = Some(tok);
        }
        Some(tok)
    }
}

/// Why a queued request was not admitted this step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// `b_max` active sequences already.
    Slots,
    /// The request's worst case (prompt + max_new) does not fit in the KV pages left unreserved.
    Pages,
    /// Free VRAM would fall below `vram_floor` after the new sequence's state.
    Vram,
}

/// The admission rule (pure, no device access): slots, then KV pages reserved for the worst case, then VRAM.
pub fn admission_check(cfg: &SchedConfig, active: usize, reserved_pages: usize, need_pages: usize, kv_pages: usize,
                       free_vram: usize) -> Result<(), Refusal> {
    if active >= cfg.b_max {
        return Err(Refusal::Slots);
    }
    if reserved_pages + need_pages > kv_pages {
        return Err(Refusal::Pages);
    }
    if free_vram < cfg.vram_floor + cfg.seq_vram_bytes {
        return Err(Refusal::Vram);
    }
    Ok(())
}

/// Per-step report. Launch and sync counts are the process-wide counters of `runtime::stats` (deltas over the step).
#[derive(Clone, Debug, Default)]
pub struct StepReport {
    pub step: u64,
    pub admitted: usize,
    /// Prompt tokens restored from checkpoints at admission this step.
    pub restored_tokens: usize,
    /// Prefill chunk of this step (tokens and time); 0 when no sequence was prefilling.
    pub prefill_ms: f64,
    pub prefill_tokens: usize,
    /// Batch size of the decode call (0 when no sequence had a pending token).
    pub decode_b: usize,
    pub decode_ms: f64,
    pub decode_launches: u64,
    pub decode_syncs: u64,
    pub launches: u64,
    pub syncs: u64,
    pub finished: usize,
    pub active_after: usize,
    pub queued_after: usize,
    /// Why the head of the queue was not admitted this step (None when the queue is empty or it was admitted).
    pub refusal: Option<Refusal>,
    /// Free VRAM (bytes) at the last admission check of the step.
    pub free_vram: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub steps: u64,
    pub decode_steps: u64,
    pub decode_seq_sum: u64,
    pub max_active: usize,
    pub max_batch: usize,
    /// Completed prompt prefills (all chunks fed).
    pub prefills: u64,
    /// Prefill chunks run.
    pub chunks: u64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub launches: u64,
    pub syncs: u64,
    pub decode_launches: u64,
    pub decode_syncs: u64,
    /// Admissions refused by the slot / KV-page / VRAM checks (one count per refused step).
    pub deferred_pages: u64,
    pub deferred_vram: u64,
    /// Admitted prompts whose prefix (whole pages) matches an active prompt. Detected only, nothing is shared.
    pub prefix_hits: u64,
    pub prefix_shareable_tokens: u64,
    /// Admissions that started from a stored checkpoint, and the prompt tokens they skipped.
    pub checkpoint_hits: u64,
    pub checkpoint_tokens: u64,
    /// Lowest free VRAM (bytes) observed at step boundaries.
    pub min_free_vram: usize,
    /// Admissions with no usable checkpoint (every admission when checkpoints are off).
    pub checkpoint_misses: u64,
    /// Turn checkpoints stored, evicted under the budget, and skipped (budget, VRAM floor or copy failure).
    pub checkpoint_stored: u64,
    pub checkpoint_evicted: u64,
    pub checkpoint_skipped: u64,
    /// Wall time (ms) spent capturing turn checkpoints and restoring them at admission (cumulative).
    pub checkpoint_store_ms: f64,
    pub checkpoint_restore_ms: f64,
    /// Restores by the tier the entry was in.
    pub restores_gpu: u64,
    pub restores_host: u64,
    pub restores_ssd: u64,
    /// Stores that found the prefix already stored (no copy), and the bytes that were not copied.
    pub dedup_hits: u64,
    pub bytes_deduplicated: u64,
    /// Entries demoted to a lower tier (GPU to host, host to SSD).
    pub demoted: u64,
}

pub struct Scheduler {
    pub cfg: SchedConfig,
    queue: VecDeque<(Request, Instant)>,
    active: Vec<Active>,
    finished: Vec<Finished>,
    reserved_pages: usize,
    order: u64,
    ckpts: CkptStore,
    /// Shared-prefix boundaries per request id (prefix lengths to store once; see `submit_shared`).
    bounds: HashMap<u64, Vec<usize>>,
    /// Tokens emitted since the last `take_emitted` (serving layer), as (request id, token id).
    emitted: Vec<(u64, u32)>,
    pub stats: Stats,
}

/// Pages needed for `len` positions.
fn pages_for(len: usize, page_size: usize) -> usize {
    len.div_ceil(page_size)
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a over the token ids (incremental: `prefix_key(&a[..n])` = fold of `fnv_step` over the first n ids).
fn fnv_step(h: u64, t: u32) -> u64 {
    (h ^ t as u64).wrapping_mul(0x0000_0100_0000_01b3)
}

/// Hash key of a token prefix (checkpoint lookup).
pub fn prefix_key(tokens: &[u32]) -> u64 {
    tokens.iter().fold(FNV_OFFSET, |h, &t| fnv_step(h, t))
}

/// Greedy choice with the lowest index on ties (as `sample::argmax`).
pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Host bytes a checkpoint of `len` positions of `seq` will hold (the copies made by `Checkpoint::capture`).
fn ckpt_estimate(m: &GpuModel, seq: &Sequence, len: usize) -> usize {
    let pages = len.div_ceil(m.limits.page_size);
    pages * m.pool.cfg.page_bytes()
        + seq.lin.iter().flatten().map(|s| s.recurrent.bytes + s.conv.bytes).sum::<usize>()
        + seq.ple.hist.bytes
}

/// Longest strict prefix of `prompt` stored under its prefix hash: `lookup(prefix_key(prefix))` gives the stored tokens
/// of that prefix, and a hash match is confirmed by comparing the tokens. Returns the prefix length (pure).
pub fn longest_prefix_with<'a>(prompt: &[u32], lookup: impl Fn(u64) -> Option<&'a [u32]>) -> Option<usize> {
    let mut h = FNV_OFFSET;
    let mut best = None;
    for (i, &t) in prompt.iter().enumerate() {
        h = fnv_step(h, t);
        let len = i + 1;
        if len < prompt.len() && lookup(h).is_some_and(|stored| stored == &prompt[..len]) {
            best = Some(len);
        }
    }
    best
}

/// LRU eviction plan (pure). `entries` are (key, bytes, last_used); returns the keys to evict, least recently used
/// first, until `total + incoming` fits in `budget` (or no entries are left).
pub fn lru_victims(entries: &[(u64, usize, u64)], total: usize, incoming: usize, budget: usize) -> Vec<u64> {
    let mut order: Vec<&(u64, usize, u64)> = entries.iter().collect();
    order.sort_by_key(|e| e.2);
    let mut total = total;
    let mut out = Vec::new();
    for e in order {
        if total + incoming <= budget {
            break;
        }
        out.push(e.0);
        total -= e.1;
    }
    out
}

fn drop_entry(st: &mut CkptStore, m: &GpuModel, key: u64) -> Result<(), String> {
    match st.map.remove(&key) {
        Some(c) => c.free(m),
        None => Ok(()),
    }
}

fn ssd_path(cfg: &SchedConfig, st: &mut CkptStore, key: u64) -> Option<PathBuf> {
    let dir = cfg.ckpt_ssd_dir.as_ref()?;
    st.ssd_seq += 1;
    Some(dir.join(format!("ckpt-{key:016x}-{}.bin", st.ssd_seq)))
}

/// Frees room for `incoming` bytes in `tier` by demoting least recently used entries (GPU to host, host to SSD; an
/// entry that cannot move further is evicted).
fn make_room(st: &mut CkptStore, cfg: &SchedConfig, m: &mut GpuModel, stats: &mut Stats, tier: Tier,
             incoming: usize) -> Result<(), String> {
    let budget = match tier {
        Tier::Gpu => cfg.ckpt_gpu_budget,
        Tier::Host => cfg.ckpt_budget,
        Tier::Ssd => cfg.ckpt_ssd_budget,
    };
    while st.used(tier) + incoming > budget {
        let victim = st.map.iter()
            .filter(|(_, c)| c.tier() == tier)
            .min_by_key(|(_, c)| c.last_used)
            .map(|(k, _)| *k);
        match victim {
            Some(k) => demote(st, cfg, m, stats, k)?,
            None => break,
        }
    }
    Ok(())
}

/// Moves one entry down a tier (or evicts it when the lower tier has no budget for it).
fn demote(st: &mut CkptStore, cfg: &SchedConfig, m: &mut GpuModel, stats: &mut Stats, key: u64) -> Result<(), String> {
    let Some(c) = st.map.remove(&key) else { return Ok(()) };
    let Checkpoint { tokens, pages, body, ple_prev, size, last_used, refs, shared } = c;
    let body = match body {
        Body::Gpu(d) => {
            if cfg.ckpt_budget < size {
                free_dev(m, d)?;
                stats.checkpoint_evicted += 1;
                return Ok(());
            }
            make_room(st, cfg, m, stats, Tier::Host, size)?;
            let h = host_from_dev(m, &d, pages)?;
            free_dev(m, d)?;
            Body::Host(h)
        }
        Body::Host(h) => {
            let Some(path) = ssd_path(cfg, st, key).filter(|_| cfg.ckpt_ssd_budget >= size) else {
                stats.checkpoint_evicted += 1;
                return Ok(());
            };
            make_room(st, cfg, m, stats, Tier::Ssd, size)?;
            match ssd_write(&path, &h) {
                Ok(f) => Body::Ssd(f),
                Err(_) => {
                    stats.checkpoint_evicted += 1;
                    return Ok(());
                }
            }
        }
        Body::Ssd(f) => {
            // dropping the state removes its file
            drop(f);
            stats.checkpoint_evicted += 1;
            return Ok(());
        }
    };
    stats.demoted += 1;
    st.map.insert(key, Checkpoint { tokens, pages, body, ple_prev, size, last_used, refs, shared });
    Ok(())
}

/// Stores the state of `seq` after `tokens` (`seq.pos` must equal `tokens.len()`) in the fastest tier the budgets allow.
/// A prefix already stored is referenced (refs, dedup counters) and not copied. With `superseding`, stored entries that
/// are prefixes of `tokens` (earlier turns of the same conversation) are dropped first. A state that fits no tier is
/// skipped (counted, not an error).
#[allow(clippy::too_many_arguments)]
fn store_state(st: &mut CkptStore, cfg: &SchedConfig, stats: &mut Stats, m: &mut GpuModel, seq: &Sequence,
               tokens: &[u32], superseding: bool) -> Result<(), String> {
    let len = tokens.len();
    if len == 0 || seq.pos != len {
        stats.checkpoint_skipped += 1;
        return Ok(());
    }
    let key = prefix_key(tokens);
    if let Some(c) = st.map.get_mut(&key) {
        if c.tokens == tokens {
            c.refs += 1;
            stats.dedup_hits += 1;
            stats.bytes_deduplicated += c.size as u64;
            return Ok(());
        }
    }
    let size = ckpt_estimate(m, seq, len);
    let tier = if cfg.ckpt_gpu_budget >= size {
        Tier::Gpu
    } else if cfg.ckpt_budget >= size {
        Tier::Host
    } else if cfg.ckpt_ssd_budget >= size && cfg.ckpt_ssd_dir.is_some() {
        Tier::Ssd
    } else {
        stats.checkpoint_skipped += 1;
        return Ok(());
    };
    if superseding {
        let old: Vec<u64> = st.map.iter()
            .filter(|(_, c)| !c.shared && c.tokens.len() <= len && tokens.starts_with(&c.tokens))
            .map(|(k, _)| *k)
            .collect();
        for k in old {
            drop_entry(st, m, k)?;
        }
    }
    drop_entry(st, m, key)?;
    make_room(st, cfg, m, stats, tier, size)?;
    let pages = len.div_ceil(m.limits.page_size);
    let t = Instant::now();
    let body = match tier {
        Tier::Gpu => {
            let built = dev_from_seq(m, seq, pages);
            let synced = m.s.sync();
            Body::Gpu(built.and_then(|d| synced.map(|_| d))?)
        }
        Tier::Host => {
            let built = host_from_seq(m, seq, pages);
            let synced = m.s.sync();
            Body::Host(built.and_then(|h| synced.map(|_| h))?)
        }
        Tier::Ssd => {
            let built = host_from_seq(m, seq, pages);
            let synced = m.s.sync();
            let h = built.and_then(|h| synced.map(|_| h))?;
            let Some(path) = ssd_path(cfg, st, key) else {
                stats.checkpoint_skipped += 1;
                return Ok(());
            };
            match ssd_write(&path, &h) {
                Ok(f) => Body::Ssd(f),
                Err(_) => {
                    stats.checkpoint_skipped += 1;
                    return Ok(());
                }
            }
        }
    };
    let mut ck = Checkpoint::new(tokens, pages, body, seq);
    ck.shared = !superseding;
    st.clock += 1;
    ck.last_used = st.clock;
    st.map.insert(key, ck);
    stats.checkpoint_stored += 1;
    stats.checkpoint_store_ms += t.elapsed().as_secs_f64() * 1e3;
    Ok(())
}

impl Scheduler {
    pub fn new(cfg: SchedConfig) -> Self {
        Self {
            cfg,
            queue: VecDeque::new(),
            active: Vec::new(),
            finished: Vec::new(),
            reserved_pages: 0,
            order: 0,
            ckpts: CkptStore::default(),
            bounds: HashMap::new(),
            emitted: Vec::new(),
            stats: Stats { min_free_vram: usize::MAX, ..Default::default() },
        }
    }

    /// Queues a request (arrival time = now, used for TTFT). Rejects requests the pool cannot hold (empty prompt or
    /// max_new 0, or prompt + max_new beyond `page_size * kv_pages`). Prompts are fed in chunks, so their length is not
    /// bounded by `max_tokens`.
    pub fn submit(&mut self, m: &GpuModel, req: Request) -> Result<(), String> {
        if req.prompt.is_empty() || req.max_new == 0 {
            return Err(format!("request {}: empty prompt or max_new 0", req.id));
        }
        let need = pages_for(req.prompt.len() + req.max_new, m.limits.page_size);
        if need > m.limits.kv_pages {
            return Err(format!("request {}: needs {need} KV pages, pool has {}", req.id, m.limits.kv_pages));
        }
        self.queue.push_back((req, Instant::now()));
        Ok(())
    }

    /// Stores a checkpoint of `prefix` (page-aligned, non-empty) in the host tier: prefills it alone in chunks, copies
    /// the state and releases the temporary sequence. A prefix already stored is an error.
    pub fn store_checkpoint(&mut self, m: &mut GpuModel, prefix: &[u32]) -> Result<(), String> {
        let ps = m.limits.page_size;
        if prefix.is_empty() || prefix.len() % ps != 0 {
            return Err(format!("store_checkpoint: prefix {} tokens is not a positive multiple of {ps}", prefix.len()));
        }
        let key = prefix_key(prefix);
        if self.ckpts.map.contains_key(&key) {
            return Err("store_checkpoint: prefix already stored".into());
        }
        let mut seq = m.new_sequence()?;
        for c in prefix.chunks(self.cfg.chunk.max(1)) {
            m.forward(&mut seq, c)?;
        }
        let ck = Checkpoint::capture(m, &seq, prefix);
        m.release_sequence(seq)?;
        self.ckpts.clock += 1;
        let mut ck = ck?;
        ck.last_used = self.ckpts.clock;
        self.ckpts.map.insert(key, ck);
        self.stats.checkpoint_stored += 1;
        Ok(())
    }

    /// Number of stored checkpoints and their total bytes (all tiers).
    pub fn checkpoint_info(&self) -> (usize, usize) {
        (self.ckpts.map.len(), self.ckpts.map.values().map(|c| c.bytes()).sum())
    }

    /// Bytes per tier: (gpu, host, ssd).
    pub fn checkpoint_bytes_by_tier(&self) -> (usize, usize, usize) {
        self.ckpts.bytes_by_tier()
    }

    /// Frees every stored checkpoint (device memory, pinned host memory, SSD files).
    pub fn clear_checkpoints(&mut self, m: &GpuModel) -> Result<(), String> {
        let keys: Vec<u64> = self.ckpts.map.keys().copied().collect();
        for k in keys {
            drop_entry(&mut self.ckpts, m, k)?;
        }
        Ok(())
    }

    /// Tokens emitted since the last call, as (request id, token id), in emission order. A stop id is not emitted.
    pub fn take_emitted(&mut self) -> Vec<(u64, u32)> {
        std::mem::take(&mut self.emitted)
    }

    /// KV pages reserved (worst case) by the admitted sequences.
    pub fn reserved_pages(&self) -> usize {
        self.reserved_pages
    }

    /// Cancels request `id`: removed from the queue, or its active sequence is released (slot, KV pages, device state)
    /// without a `Finished` record. Returns false when the id is neither queued nor active. Call between steps only.
    pub fn cancel(&mut self, m: &mut GpuModel, id: u64) -> Result<bool, String> {
        self.bounds.remove(&id);
        if let Some(p) = self.queue.iter().position(|(r, _)| r.id == id) {
            self.queue.remove(p);
            return Ok(true);
        }
        if let Some(i) = self.active.iter().position(|a| a.id == id) {
            let a = self.active.swap_remove(i);
            self.reserved_pages -= a.pages;
            m.release_sequence(a.seq)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    /// True when nothing is queued or active.
    pub fn is_idle(&self) -> bool {
        self.queue.is_empty() && self.active.is_empty()
    }

    /// Finished requests since the last call.
    pub fn take_finished(&mut self) -> Vec<Finished> {
        std::mem::take(&mut self.finished)
    }

    /// `submit` for a request with shared prefixes: at each boundary (a multiple of the chunk size, inside the prompt)
    /// the state is stored once, under the hash of that prefix, and later requests with the same prefix restore it. A
    /// request waits in the queue while an active request is still prefilling a boundary it shares.
    pub fn submit_shared(&mut self, m: &GpuModel, req: Request, boundaries: Vec<usize>) -> Result<(), String> {
        let chunk = self.cfg.chunk.max(1);
        for &b in &boundaries {
            if b == 0 || b % chunk != 0 || b >= req.prompt.len() {
                return Err(format!("request {}: boundary {b} must be a multiple of {chunk} inside the prompt", req.id));
            }
        }
        let id = req.id;
        self.submit(m, req)?;
        if !boundaries.is_empty() {
            self.bounds.insert(id, boundaries);
        }
        Ok(())
    }

    /// True when the queue head shares a boundary with an active request that has not prefilled it yet, and no
    /// checkpoint covers it: the head waits and then restores, instead of prefilling the shared prefix again.
    fn share_pending(&self, head: &Request) -> bool {
        let Some(bs) = self.bounds.get(&head.id) else { return false };
        bs.iter().any(|&b| {
            !self.ckpts.map.contains_key(&prefix_key(&head.prompt[..b]))
                && self.active.iter().any(|a| {
                    a.prefilled < b
                        && a.prompt.len() >= b
                        && a.prompt[..b] == head.prompt[..b]
                        && self.bounds.get(&a.id).is_some_and(|x| x.contains(&b))
                })
        })
    }

    /// A new sequence for `prompt`: from the longest stored checkpoint whose tokens are a strict prefix of the prompt,
    /// else empty. Returns the sequence and the number of prompt tokens it already holds.
    fn open_sequence(&mut self, m: &mut GpuModel, prompt: &[u32]) -> Result<(Sequence, usize), String> {
        let best = longest_prefix_with(prompt, |k| self.ckpts.map.get(&k).map(|c| c.tokens.as_slice()));
        let mut seq = m.new_sequence()?;
        match best {
            Some(len) => {
                let key = prefix_key(&prompt[..len]);
                self.ckpts.clock += 1;
                let clock = self.ckpts.clock;
                let c = self.ckpts.map.get_mut(&key).expect("prefix was found in the store");
                c.last_used = clock;
                c.refs += 1;
                let tier = c.tier();
                let t = Instant::now();
                c.restore(m, &mut seq)?;
                self.stats.checkpoint_restore_ms += t.elapsed().as_secs_f64() * 1e3;
                match tier {
                    Tier::Gpu => self.stats.restores_gpu += 1,
                    Tier::Host => self.stats.restores_host += 1,
                    Tier::Ssd => self.stats.restores_ssd += 1,
                }
                self.stats.checkpoint_hits += 1;
                self.stats.checkpoint_tokens += len as u64;
                Ok((seq, len))
            }
            None => {
                self.stats.checkpoint_misses += 1;
                Ok((seq, 0))
            }
        }
    }

    /// The queue head (the request that blocks the others when it does not fit), if any.
    pub fn queue_head_id(&self) -> Option<u64> {
        self.queue.front().map(|(r, _)| r.id)
    }

    /// Stores the state of a finished turn: the tokens its sequence consumed (prompt, then the generated ids; the last
    /// generated id is not fed when the turn ended at max_new). Replaces the stored prefixes of the same conversation.
    fn store_turn(&mut self, m: &mut GpuModel, seq: &Sequence, prompt: &[u32], out: &[u32]) -> Result<(), String> {
        let len = seq.pos;
        if len == 0 || len > prompt.len() + out.len() {
            self.stats.checkpoint_skipped += 1;
            return Ok(());
        }
        let tokens: Vec<u32> = prompt.iter().chain(out).copied().take(len).collect();
        store_state(&mut self.ckpts, &self.cfg, &mut self.stats, m, seq, &tokens, true)
    }

    /// Stores the state of the active sequence `i` after its first `len` prompt tokens (a shared boundary).
    fn share_at(&mut self, m: &mut GpuModel, i: usize, len: usize) -> Result<(), String> {
        let a = &self.active[i];
        store_state(&mut self.ckpts, &self.cfg, &mut self.stats, m, &a.seq, &a.prompt[..len], false)
    }

    pub fn step(&mut self, m: &mut GpuModel) -> Result<StepReport, String> {
        if self.cfg.chunk == 0 || self.cfg.chunk > m.limits.max_tokens {
            return Err(format!("chunk {} outside 1..={}", self.cfg.chunk, m.limits.max_tokens));
        }
        let snap0 = stats::snapshot();
        let mut rep = StepReport { step: self.stats.steps, ..Default::default() };
        let ps = m.limits.page_size;
        let stops = self.cfg.stop_ids.clone();

        // (a) admission: FIFO, the head of the queue blocks the rest when it does not fit
        while let Some((r, _)) = self.queue.front() {
            if self.share_pending(r) {
                break;
            }
            let need = pages_for(r.prompt.len() + r.max_new, ps);
            let (free, _) = m.vram_free_total();
            self.note_free(free);
            rep.free_vram = free;
            if let Err(r) = admission_check(&self.cfg, self.active.len(), self.reserved_pages, need, m.limits.kv_pages, free) {
                match r {
                    Refusal::Slots => {}
                    Refusal::Pages => self.stats.deferred_pages += 1,
                    Refusal::Vram => self.stats.deferred_vram += 1,
                }
                rep.refusal = Some(r);
                break;
            }
            let (req, arrived) = self.queue.pop_front().expect("front checked");
            // prefix check: whole pages shared with an active prompt (detection only)
            let shared = self.active.iter()
                .map(|a| a.prompt.iter().zip(&req.prompt).take_while(|(x, y)| x == y).count())
                .max().unwrap_or(0);
            let shareable = shared / ps * ps;
            if shareable > 0 {
                self.stats.prefix_hits += 1;
                self.stats.prefix_shareable_tokens += shareable as u64;
            }
            let (seq, prefilled) = self.open_sequence(m, &req.prompt)?;
            rep.restored_tokens += prefilled;
            self.reserved_pages += need;
            self.order += 1;
            self.active.push(Active {
                id: req.id,
                prompt: req.prompt,
                max_new: req.max_new,
                seq,
                pages: need,
                order: self.order,
                prefilled,
                arrived,
                first_token: None,
                pending: None,
                out: Vec::with_capacity(req.max_new),
                times: Vec::with_capacity(req.max_new),
                done: None,
            });
            rep.admitted += 1;
        }
        self.stats.max_active = self.stats.max_active.max(self.active.len());

        // (b) one batched decode step over every sequence with a pending token (prompts fully fed)
        let idx: Vec<usize> = (0..self.active.len()).filter(|&i| self.active[i].pending.is_some()).collect();
        if !idx.is_empty() {
            let toks: Vec<u32> = idx.iter().map(|&i| self.active[i].pending.expect("filtered")).collect();
            let snap = stats::snapshot();
            let t = Instant::now();
            let ids = {
                let mut refs: Vec<&mut Sequence> = self.active.iter_mut()
                    .filter(|a| a.pending.is_some())
                    .map(|a| &mut a.seq)
                    .collect();
                m.decode_step_batched(&mut refs, &toks, None)?
            };
            rep.decode_ms = t.elapsed().as_secs_f64() * 1e3;
            let d = stats::snapshot();
            rep.decode_launches = d.launches - snap.launches;
            rep.decode_syncs = d.syncs - snap.syncs;
            rep.decode_b = idx.len();
            for (k, &i) in idx.iter().enumerate() {
                let id = self.active[i].id;
                if let Some(t) = self.active[i].accept(ids[k], &stops) {
                    self.emitted.push((id, t));
                }
            }
            self.stats.decode_steps += 1;
            self.stats.decode_seq_sum += idx.len() as u64;
            self.stats.max_batch = self.stats.max_batch.max(idx.len());
            self.stats.decode_ms += rep.decode_ms;
            self.stats.decode_launches += rep.decode_launches;
            self.stats.decode_syncs += rep.decode_syncs;
        }

        // (c) at most one prefill chunk: the oldest admitted sequence with prompt tokens left
        let pick = self.active.iter().enumerate()
            .filter(|(_, a)| a.prefilled < a.prompt.len())
            .min_by_key(|(_, a)| a.order)
            .map(|(i, _)| i);
        let mut share: Option<(usize, usize)> = None;
        if let Some(i) = pick {
            let a = &mut self.active[i];
            let start = a.prefilled;
            let end = (start + self.cfg.chunk.min(self.cfg.prefill_budget)).min(a.prompt.len());
            let t = Instant::now();
            let logits = m.forward(&mut a.seq, &a.prompt[start..end])?;
            rep.prefill_ms = t.elapsed().as_secs_f64() * 1e3;
            rep.prefill_tokens = end - start;
            a.prefilled = end;
            if end < a.prompt.len() && self.bounds.get(&a.id).is_some_and(|x| x.contains(&end)) {
                share = Some((i, end));
            }
            if end == a.prompt.len() {
                if let Some(t) = a.accept(argmax(&logits), &stops) {
                    self.emitted.push((a.id, t));
                }
                self.stats.prefills += 1;
            }
            self.stats.chunks += 1;
            self.stats.prefill_ms += rep.prefill_ms;
        }
        if let Some((i, len)) = share {
            if self.cfg.ckpt_enabled() {
                self.share_at(m, i, len)?;
            }
        }

        // (d) release the finished sequences and free their slots (descending, so swap_remove is safe)
        let now = Instant::now();
        for i in (0..self.active.len()).rev() {
            if self.active[i].done.is_none() {
                continue;
            }
            let a = self.active.swap_remove(i);
            self.reserved_pages -= a.pages;
            self.bounds.remove(&a.id);
            if self.cfg.ckpt_enabled() {
                self.store_turn(m, &a.seq, &a.prompt, &a.out)?;
            }
            self.finished.push(Finished {
                id: a.id,
                stop: a.done.expect("checked"),
                tokens: a.out,
                arrived: a.arrived,
                first_token: a.first_token.unwrap_or(now),
                done: now,
                times: a.times,
            });
            m.release_sequence(a.seq)?;
            rep.finished += 1;
        }
        rep.active_after = self.active.len();
        rep.queued_after = self.queue.len();

        let (free, _) = m.vram_free_total();
        self.note_free(free);
        rep.free_vram = free;
        let snap1 = stats::snapshot();
        rep.launches = snap1.launches - snap0.launches;
        rep.syncs = snap1.syncs - snap0.syncs;
        self.stats.launches += rep.launches;
        self.stats.syncs += rep.syncs;
        self.stats.steps += 1;
        Ok(rep)
    }

    fn note_free(&mut self, free: usize) {
        self.stats.min_free_vram = self.stats.min_free_vram.min(free);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Store of token prefixes keyed by their hash (stands in for the checkpoint map).
    fn store(prefixes: &[Vec<u32>]) -> HashMap<u64, Vec<u32>> {
        prefixes.iter().map(|p| (prefix_key(p), p.clone())).collect()
    }

    fn lp(prompt: &[u32], st: &HashMap<u64, Vec<u32>>) -> Option<usize> {
        longest_prefix_with(prompt, |k| st.get(&k).map(|v| v.as_slice()))
    }

    #[test]
    fn longest_prefix_picks_the_longest_stored_prefix() {
        let st = store(&[vec![1, 2], vec![1, 2, 3, 4], vec![1, 9]]);
        assert_eq!(lp(&[1, 2, 3, 4, 5, 6], &st), Some(4));
        assert_eq!(lp(&[1, 2, 3, 5], &st), Some(2));
        assert_eq!(lp(&[1, 9, 9], &st), Some(2));
        assert_eq!(lp(&[7, 8], &st), None);
    }

    #[test]
    fn longest_prefix_is_strict() {
        // a stored prefix equal to the whole prompt cannot be used: there would be no token left to produce logits
        let st = store(&[vec![1, 2, 3]]);
        assert_eq!(lp(&[1, 2, 3], &st), None);
        assert_eq!(lp(&[1, 2, 3, 4], &st), Some(3));
        assert_eq!(lp(&[], &st), None);
    }

    #[test]
    fn longest_prefix_rejects_a_hash_match_with_other_tokens() {
        // a stored entry filed under the hash of [1,2] but holding other tokens must not match
        let mut st = HashMap::new();
        st.insert(prefix_key(&[1, 2]), vec![5, 6]);
        assert_eq!(lp(&[1, 2, 3], &st), None);
    }

    #[test]
    fn longest_prefix_matches_non_page_aligned_lengths() {
        let prompt: Vec<u32> = (0..300).collect();
        let st = store(&[prompt[..137].to_vec()]);
        assert_eq!(lp(&prompt, &st), Some(137));
    }

    #[test]
    fn lru_evicts_least_recently_used_until_it_fits() {
        // (key, bytes, last_used): total 60 of budget 100, incoming 50 -> must free 10 at least
        let entries = [(1u64, 20usize, 5u64), (2, 20, 1), (3, 20, 3)];
        assert_eq!(lru_victims(&entries, 60, 50, 100), vec![2]);
        // incoming 90 needs total <= 10: frees 2 (tick 1), 3 (tick 3), then 1
        assert_eq!(lru_victims(&entries, 60, 90, 100), vec![2, 3, 1]);
    }

    #[test]
    fn lru_touch_protects_an_entry() {
        // entry 2 was used most recently (tick 9): it is the last one to go
        let entries = [(1u64, 40usize, 1u64), (2, 40, 9)];
        // incoming 60 needs total <= 40: entry 1 alone is enough
        assert_eq!(lru_victims(&entries, 80, 60, 100), vec![1]);
        // incoming 90 needs total <= 10: entry 2 goes last
        assert_eq!(lru_victims(&entries, 80, 90, 100), vec![1, 2]);
    }

    #[test]
    fn lru_nothing_to_evict_when_it_fits() {
        let entries = [(1u64, 10usize, 1u64)];
        assert!(lru_victims(&entries, 10, 80, 100).is_empty());
        // budget 0 evicts everything
        assert_eq!(lru_victims(&entries, 10, 0, 0), vec![1]);
        assert!(lru_victims(&[], 0, 0, 0).is_empty());
    }
}
