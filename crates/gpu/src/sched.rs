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

/// Prefix checkpoint: the state of a sequence after exactly `tokens` (a page-aligned prefix): its KV pages (copied in
/// logical order), the linear-attention recurrent and conv states of every recurrent layer, and the PLE history.
/// All copies are device-to-device into buffers owned by the checkpoint (no page sharing, no refcounts).
/// Free with `free` (there is no Drop: the device model is not dropped per request).
pub struct Checkpoint {
    pub tokens: Vec<u32>,
    pages: usize,
    kv: DeviceBuf,
    lin: Vec<Option<(DeviceBuf, DeviceBuf)>>,
    ple_hist: DeviceBuf,
    ple_prev: Vec<u32>,
}

impl Checkpoint {
    /// Device bytes held by the checkpoint.
    pub fn bytes(&self) -> usize {
        self.kv.bytes
            + self.lin.iter().flatten().map(|(r, c)| r.bytes + c.bytes).sum::<usize>()
            + self.ple_hist.bytes
    }

    /// Copies the state of `seq` (which must have consumed exactly `tokens`, page-aligned) into a new checkpoint.
    pub fn capture(m: &mut GpuModel, seq: &Sequence, tokens: &[u32]) -> Result<Self, String> {
        let ps = m.limits.page_size;
        if tokens.is_empty() || tokens.len() % ps != 0 || seq.pos != tokens.len() {
            return Err(format!("checkpoint: prefix {} tokens (page {ps}) does not match sequence position {}",
                               tokens.len(), seq.pos));
        }
        let pages = tokens.len() / ps;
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
        let ple_hist = m.gpu.alloc(seq.ple.hist.bytes)?;
        if seq.ple.hist.bytes > 0 {
            m.gpu.d2d_async(ple_hist.ptr, seq.ple.hist.ptr, seq.ple.hist.bytes, &m.s)?;
        }
        m.s.sync()?;
        Ok(Self { tokens: tokens.to_vec(), pages, kv, lin, ple_hist, ple_prev: seq.ple.prev.clone() })
    }

    /// Restores the checkpoint into a fresh sequence (from `new_sequence`, position 0, no pages): reserves the prefix
    /// pages, copies the KV pages, the linear states and the PLE history, and sets the position to the prefix length.
    pub fn restore(&self, m: &mut GpuModel, seq: &mut Sequence) -> Result<(), String> {
        if seq.pos != 0 || !seq.table.is_empty() || seq.lin.len() != self.lin.len() {
            return Err("checkpoint restore: sequence is not fresh".into());
        }
        let ps = m.limits.page_size;
        let pb = m.pool.cfg.page_bytes();
        seq.table.reserve(&m.gpu, &mut m.pool, &m.s, self.pages * ps)?;
        for j in 0..self.pages {
            let dst = m.pool.page_ptr(seq.table.pages()[j]);
            m.gpu.d2d_async(dst, self.kv.ptr + (j * pb) as u64, pb, &m.s)?;
        }
        for (st, cp) in seq.lin.iter().zip(&self.lin) {
            if let (Some(s), Some((r, c))) = (st, cp) {
                m.gpu.d2d_async(s.recurrent.ptr, r.ptr, r.bytes, &m.s)?;
                m.gpu.d2d_async(s.conv.ptr, c.ptr, c.bytes, &m.s)?;
            } else if st.is_some() != cp.is_some() {
                return Err("checkpoint restore: layer kinds differ".into());
            }
        }
        if seq.ple.hist.bytes != self.ple_hist.bytes {
            return Err("checkpoint restore: PLE history size differs".into());
        }
        if self.ple_hist.bytes > 0 {
            m.gpu.d2d_async(seq.ple.hist.ptr, self.ple_hist.ptr, self.ple_hist.bytes, &m.s)?;
        }
        seq.ple.prev = self.ple_prev.clone();
        seq.pos = self.tokens.len();
        m.s.sync()
    }

    /// Frees the checkpoint's device buffers.
    pub fn free(self, m: &GpuModel) -> Result<(), String> {
        m.gpu.free(self.kv)?;
        for (r, c) in self.lin.into_iter().flatten() {
            m.gpu.free(r)?;
            m.gpu.free(c)?;
        }
        m.gpu.free(self.ple_hist)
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

    /// A new sequence for `prompt`: from the longest stored checkpoint whose prefix is a page-aligned, strictly shorter
    /// prefix of the prompt, else empty. Returns the sequence and the number of prompt tokens it already holds.
    fn open_sequence(&mut self, m: &mut GpuModel, prompt: &[u32]) -> Result<(Sequence, usize), String> {
        let ps = m.limits.page_size;
        let mut h = FNV_OFFSET;
        let mut best: Option<(u64, usize)> = None;
        for (i, &t) in prompt.iter().enumerate() {
            h = fnv_step(h, t);
            let len = i + 1;
            if len % ps == 0 && len < prompt.len() {
                if let Some(c) = self.checkpoints.get(&h) {
                    if c.tokens == prompt[..len] {
                        best = Some((h, len));
                    }
                }
            }
        }
        let mut seq = m.new_sequence()?;
        match best {
            Some((key, len)) => {
                self.checkpoints[&key].restore(m, &mut seq)?;
                self.stats.checkpoint_hits += 1;
                self.stats.checkpoint_tokens += len as u64;
                Ok((seq, len))
            }
            None => Ok((seq, 0)),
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
