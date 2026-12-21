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
use std::time::Instant;

use engrammer_backend_cuda::runtime::stats;
use engrammer_backend_cuda::runtime::PinnedBuf;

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
    /// Device bytes the turn checkpoints may hold (LRU, see `store_turn`). 0 = no checkpoints are stored.
    pub ckpt_budget: usize,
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

/// Turn checkpoint in pinned host memory: the state of a sequence after exactly `tokens` (the KV pages of the prefix in
/// logical order, the recurrent and conv states of every recurrent layer, the PLE history and its last ids). `capture`
/// copies device to host; `restore` copies host to the device state of a fresh sequence, so every restored sequence owns
/// its device state and nothing is shared between checkpoints and sequences. Dropping the checkpoint frees the host
/// buffers (`PinnedBuf::drop`).
pub struct Checkpoint {
    pub tokens: Vec<u32>,
    pages: usize,
    kv: PinnedBuf,
    lin: Vec<Option<(PinnedBuf, PinnedBuf)>>,
    ple_hist: Option<PinnedBuf>,
    ple_bytes: usize,
    ple_prev: Vec<u32>,
    /// Logical clock of the last hit or store (LRU order under the budget).
    pub last_used: u64,
}

impl Checkpoint {
    /// Host bytes held by the checkpoint (KV pages, linear states, PLE history).
    pub fn bytes(&self) -> usize {
        self.kv.bytes
            + self.lin.iter().flatten().map(|(r, c)| r.bytes + c.bytes).sum::<usize>()
            + self.ple_bytes
    }

    /// Copies the state of `seq` (which must have consumed exactly `tokens`) to pinned host buffers.
    pub fn capture(m: &mut GpuModel, seq: &Sequence, tokens: &[u32]) -> Result<Self, String> {
        if tokens.is_empty() || seq.pos != tokens.len() {
            return Err(format!("checkpoint: prefix {} tokens does not match sequence position {}", tokens.len(), seq.pos));
        }
        // the copies are queued on the stream: wait for them before returning, also on error, so that no host buffer
        // is freed while a copy into it is still in flight
        let built = Self::copy_out(m, seq, tokens);
        let synced = m.s.sync();
        let ck = built?;
        synced?;
        Ok(ck)
    }

    fn copy_out(m: &mut GpuModel, seq: &Sequence, tokens: &[u32]) -> Result<Self, String> {
        let ps = m.limits.page_size;
        // whole pages; a partly filled last page is copied whole (positions past `pos` are not read)
        let pages = tokens.len().div_ceil(ps);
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
        let ple_bytes = seq.ple.hist.bytes;
        let ple_hist = if ple_bytes > 0 {
            let h = m.gpu.pinned(ple_bytes)?;
            m.gpu.d2h_async(h.ptr as *mut u8, seq.ple.hist.ptr, ple_bytes, &m.s)?;
            Some(h)
        } else {
            None
        };
        Ok(Self { tokens: tokens.to_vec(), pages, kv, lin, ple_hist, ple_bytes, ple_prev: seq.ple.prev.clone(), last_used: 0 })
    }

    /// Restores the checkpoint into a fresh sequence (from `new_sequence`, position 0, no pages): reserves the prefix
    /// pages, copies host to device (KV pages, linear states, PLE history) and sets the position to the prefix length.
    pub fn restore(&self, m: &mut GpuModel, seq: &mut Sequence) -> Result<(), String> {
        if seq.pos != 0 || !seq.table.is_empty() || seq.lin.len() != self.lin.len() {
            return Err("checkpoint restore: sequence is not fresh".into());
        }
        // reserve exactly the prefix length: the table length then equals `pos` (a page multiple would not)
        seq.table.reserve(&m.gpu, &mut m.pool, &m.s, self.tokens.len())?;
        let copied = self.copy_in(m, seq);
        let synced = m.s.sync();
        copied?;
        synced?;
        seq.pos = self.tokens.len();
        seq.ple.prev = self.ple_prev.clone();
        Ok(())
    }

    fn copy_in(&self, m: &mut GpuModel, seq: &mut Sequence) -> Result<(), String> {
        let pb = m.pool.cfg.page_bytes();
        for j in 0..self.pages {
            let dst = m.pool.page_ptr(seq.table.pages()[j]);
            m.gpu.h2d_async(dst, unsafe { (self.kv.ptr as *const u8).add(j * pb) }, pb, &m.s)?;
        }
        for (st, cp) in seq.lin.iter().zip(&self.lin) {
            match (st, cp) {
                (Some(s), Some((r, c))) => {
                    m.gpu.h2d_async(s.recurrent.ptr, r.ptr as *const u8, r.bytes, &m.s)?;
                    m.gpu.h2d_async(s.conv.ptr, c.ptr as *const u8, c.bytes, &m.s)?;
                }
                (None, None) => {}
                _ => return Err("checkpoint restore: layer kinds differ".into()),
            }
        }
        match &self.ple_hist {
            Some(h) => {
                if seq.ple.hist.bytes != self.ple_bytes {
                    return Err("checkpoint restore: PLE history size differs".into());
                }
                m.gpu.h2d_async(seq.ple.hist.ptr, h.ptr as *const u8, self.ple_bytes, &m.s)?;
            }
            None => {
                if seq.ple.hist.bytes != 0 {
                    return Err("checkpoint restore: PLE history size differs".into());
                }
            }
        }
        Ok(())
    }

    /// Releases the checkpoint (its host buffers are freed on drop).
    pub fn free(self, _m: &GpuModel) -> Result<(), String> {
        Ok(())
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
}

pub struct Scheduler {
    pub cfg: SchedConfig,
    queue: VecDeque<(Request, Instant)>,
    active: Vec<Active>,
    finished: Vec<Finished>,
    reserved_pages: usize,
    order: u64,
    checkpoints: HashMap<u64, Checkpoint>,
    /// Tokens emitted since the last `take_emitted` (serving layer), as (request id, token id).
    emitted: Vec<(u64, u32)>,
    ckpt_clock: u64,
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

impl Scheduler {
    pub fn new(cfg: SchedConfig) -> Self {
        Self {
            cfg,
            queue: VecDeque::new(),
            active: Vec::new(),
            finished: Vec::new(),
            reserved_pages: 0,
            order: 0,
            checkpoints: HashMap::new(),
            emitted: Vec::new(),
            ckpt_clock: 0,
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

    /// Stores a checkpoint of `prefix` (page-aligned, non-empty): prefills it alone in chunks, copies the state and
    /// releases the temporary sequence. Replaces nothing: a prefix already stored is an error.
    pub fn store_checkpoint(&mut self, m: &mut GpuModel, prefix: &[u32]) -> Result<(), String> {
        let ps = m.limits.page_size;
        if prefix.is_empty() || prefix.len() % ps != 0 {
            return Err(format!("store_checkpoint: prefix {} tokens is not a positive multiple of {ps}", prefix.len()));
        }
        let key = prefix_key(prefix);
        if self.checkpoints.contains_key(&key) {
            return Err("store_checkpoint: prefix already stored".into());
        }
        let mut seq = m.new_sequence()?;
        for c in prefix.chunks(self.cfg.chunk.max(1)) {
            m.forward(&mut seq, c)?;
        }
        let ck = Checkpoint::capture(m, &seq, prefix);
        m.release_sequence(seq)?;
        self.checkpoints.insert(key, ck?);
        Ok(())
    }

    /// Number of stored checkpoints and their total device bytes.
    pub fn checkpoint_info(&self) -> (usize, usize) {
        (self.checkpoints.len(), self.checkpoints.values().map(|c| c.bytes()).sum())
    }

    /// Frees every stored checkpoint (device memory).
    pub fn clear_checkpoints(&mut self, m: &GpuModel) -> Result<(), String> {
        for (_, c) in self.checkpoints.drain() {
            c.free(m)?;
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

    /// A new sequence for `prompt`: from the longest stored checkpoint whose tokens are a strict prefix of the prompt,
    /// else empty. Returns the sequence and the number of prompt tokens it already holds.
    fn open_sequence(&mut self, m: &mut GpuModel, prompt: &[u32]) -> Result<(Sequence, usize), String> {
        let best = longest_prefix_with(prompt, |k| self.checkpoints.get(&k).map(|c| c.tokens.as_slice()));
        let mut seq = m.new_sequence()?;
        match best {
            Some(len) => {
                let key = prefix_key(&prompt[..len]);
                self.ckpt_clock += 1;
                let clock = self.ckpt_clock;
                let c = self.checkpoints.get_mut(&key).expect("prefix was found in the store");
                c.last_used = clock;
                let t = Instant::now();
                c.restore(m, &mut seq)?;
                self.stats.checkpoint_restore_ms += t.elapsed().as_secs_f64() * 1e3;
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

    /// Stores a checkpoint of a finished turn: the state after the tokens its sequence consumed (prompt, then the
    /// generated ids; the last generated id is not fed when the turn ended at max_new). A stored checkpoint that is a
    /// prefix of the new one (an earlier turn of the same conversation) is replaced. Least recently used checkpoints
    /// are evicted to stay within `cfg.ckpt_budget`. A state that does not fit the budget or the free VRAM, or a copy
    /// that fails, is skipped (counted, not an error). A copy that fails after allocating leaks its buffers.
    fn store_turn(&mut self, m: &mut GpuModel, seq: &Sequence, prompt: &[u32], out: &[u32]) -> Result<(), String> {
        let len = seq.pos;
        if len == 0 || len > prompt.len() + out.len() {
            self.stats.checkpoint_skipped += 1;
            return Ok(());
        }
        let tokens: Vec<u32> = prompt.iter().chain(out).copied().take(len).collect();
        let est = ckpt_estimate(m, seq, len);
        if est > self.cfg.ckpt_budget {
            self.stats.checkpoint_skipped += 1;
            return Ok(());
        }
        let superseded: Vec<u64> = self.checkpoints.iter()
            .filter(|(_, c)| c.tokens.len() <= tokens.len() && tokens.starts_with(&c.tokens))
            .map(|(k, _)| *k)
            .collect();
        for k in superseded {
            self.drop_checkpoint(m, k)?;
        }
        let total: usize = self.checkpoints.values().map(|c| c.bytes()).sum();
        let entries: Vec<(u64, usize, u64)> =
            self.checkpoints.iter().map(|(k, c)| (*k, c.bytes(), c.last_used)).collect();
        for k in lru_victims(&entries, total, est, self.cfg.ckpt_budget) {
            self.drop_checkpoint(m, k)?;
            self.stats.checkpoint_evicted += 1;
        }
        let t = Instant::now();
        let mut ck = match Checkpoint::capture(m, seq, &tokens) {
            Ok(c) => c,
            Err(_) => {
                self.stats.checkpoint_skipped += 1;
                return Ok(());
            }
        };
        self.ckpt_clock += 1;
        ck.last_used = self.ckpt_clock;
        let key = prefix_key(&tokens);
        self.drop_checkpoint(m, key)?;
        self.checkpoints.insert(key, ck);
        self.stats.checkpoint_stored += 1;
        self.stats.checkpoint_store_ms += t.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    fn drop_checkpoint(&mut self, m: &GpuModel, key: u64) -> Result<(), String> {
        match self.checkpoints.remove(&key) {
            Some(c) => c.free(m),
            None => Ok(()),
        }
    }

    /// Runs one scheduler step (admission, one batched decode, at most one prefill chunk, retirement).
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
        if let Some(i) = pick {
            let a = &mut self.active[i];
            let start = a.prefilled;
            let end = (start + self.cfg.chunk.min(self.cfg.prefill_budget)).min(a.prompt.len());
            let t = Instant::now();
            let logits = m.forward(&mut a.seq, &a.prompt[start..end])?;
            rep.prefill_ms = t.elapsed().as_secs_f64() * 1e3;
            rep.prefill_tokens = end - start;
            a.prefilled = end;
            if end == a.prompt.len() {
                if let Some(t) = a.accept(argmax(&logits), &stops) {
                    self.emitted.push((a.id, t));
                }
                self.stats.prefills += 1;
            }
            self.stats.chunks += 1;
            self.stats.prefill_ms += rep.prefill_ms;
        }

        // (d) release the finished sequences and free their slots (descending, so swap_remove is safe)
        let now = Instant::now();
        for i in (0..self.active.len()).rev() {
            if self.active[i].done.is_none() {
                continue;
            }
            let a = self.active.swap_remove(i);
            self.reserved_pages -= a.pages;
            if self.cfg.ckpt_budget > 0 {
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
