//! Continuous-batching scheduler over `GpuModel` (Phase B serving).
//!
//! Each `step`, in order:
//! (a) admit queued requests while a slot (`SchedConfig::b_max`), the KV pages of the request's worst case
//!     (prompt + max_new) and the free VRAM (`vram_floor + seq_vram_bytes`) are available (FIFO, head of line blocks);
//! (b) prefill the newly admitted prompts, one `GpuModel::forward` per prompt; the prefill's last logits give the
//!     first generated token;
//! (c) one `decode_step_batched` for every active sequence that has a pending token (the batch is rebuilt from the
//!     active set each step, so sequences may join or leave between steps);
//! (d) collect the tokens, stop sequences at an end-of-generation id or at max_new, release them and free their slots.
//!
//! Generated ids exclude the stop id that ended the sequence. Sampling is greedy (lowest index on ties, as the
//! single-sequence reference in the tests).
use std::collections::VecDeque;
use std::time::Instant;

use engrammer_backend_cuda::runtime::stats;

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
}

impl Default for SchedConfig {
    fn default() -> Self {
        Self {
            b_max: 8,
            vram_floor: 256 * MIB,
            seq_vram_bytes: 80 * MIB,
            stop_ids: STOP_IDS.iter().map(|&x| x as u32).collect(),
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
}

struct Active {
    id: u64,
    prompt: Vec<u32>,
    max_new: usize,
    seq: Sequence,
    pages: usize,
    arrived: Instant,
    first_token: Option<Instant>,
    /// Last generated id, not yet fed to the model.
    pending: Option<u32>,
    out: Vec<u32>,
    done: Option<StopReason>,
}

impl Active {
    /// Records a sampled id: a stop id ends the sequence (not emitted); otherwise the id is emitted and becomes pending.
    fn accept(&mut self, tok: u32, stops: &[u32]) {
        self.pending = None;
        if self.first_token.is_none() {
            self.first_token = Some(Instant::now());
        }
        if stops.contains(&tok) {
            self.done = Some(StopReason::Eog);
            return;
        }
        self.out.push(tok);
        if self.out.len() >= self.max_new {
            self.done = Some(StopReason::MaxNew);
        } else {
            self.pending = Some(tok);
        }
    }
}

/// Per-step report. Launch and sync counts are the process-wide counters of `runtime::stats` (deltas over the step).
#[derive(Clone, Debug, Default)]
pub struct StepReport {
    pub step: u64,
    pub admitted: usize,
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
    pub prefills: u64,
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
    /// Lowest free VRAM (bytes) observed at step boundaries.
    pub min_free_vram: usize,
}

pub struct Scheduler {
    pub cfg: SchedConfig,
    queue: VecDeque<(Request, Instant)>,
    active: Vec<Active>,
    finished: Vec<Finished>,
    reserved_pages: usize,
    pub stats: Stats,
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

/// Pages needed for `len` positions.
fn pages_for(len: usize, page_size: usize) -> usize {
    len.div_ceil(page_size)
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
            stats: Stats { min_free_vram: usize::MAX, ..Default::default() },
        }
    }

    /// Queues a request (arrival time = now, used for TTFT). Rejects requests the model cannot serve at all (empty
    /// prompt, prompt beyond the prefill limit, prompt + max_new beyond the KV pool).
    pub fn submit(&mut self, m: &GpuModel, req: Request) -> Result<(), String> {
        if req.prompt.is_empty() || req.max_new == 0 {
            return Err(format!("request {}: empty prompt or max_new 0", req.id));
        }
        if req.prompt.len() > m.limits.max_tokens {
            return Err(format!("request {}: prompt {} > max_tokens {}", req.id, req.prompt.len(), m.limits.max_tokens));
        }
        let need = pages_for(req.prompt.len() + req.max_new, m.limits.page_size);
        if need > m.limits.kv_pages {
            return Err(format!("request {}: needs {need} KV pages, pool has {}", req.id, m.limits.kv_pages));
        }
        self.queue.push_back((req, Instant::now()));
        Ok(())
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

    /// Runs one scheduler step (admission, prefill of new arrivals, one batched decode, retirement).
    pub fn step(&mut self, m: &mut GpuModel) -> Result<StepReport, String> {
        let snap0 = stats::snapshot();
        let mut rep = StepReport { step: self.stats.steps, ..Default::default() };
        let ps = m.limits.page_size;

        // (a) admission: FIFO, the head of the queue blocks the rest when it does not fit
        let mut fresh: Vec<usize> = Vec::new();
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
            let seq = m.new_sequence()?;
            self.reserved_pages += need;
            self.active.push(Active {
                id: req.id,
                prompt: req.prompt,
                max_new: req.max_new,
                seq,
                pages: need,
                arrived,
                first_token: None,
                pending: None,
                out: Vec::with_capacity(req.max_new),
                done: None,
            });
            fresh.push(self.active.len() - 1);
            rep.admitted += 1;
        }
        self.stats.max_active = self.stats.max_active.max(self.active.len());

        // (b) prefill of the new arrivals: one forward each; the last logits give the first generated token
        for &i in &fresh {
            let a = &mut self.active[i];
            let t = Instant::now();
            let logits = m.forward(&mut a.seq, &a.prompt)?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            rep.prefill_ms += ms;
            rep.prefill_tokens += a.prompt.len();
            let stops = &self.cfg.stop_ids;
            a.accept(argmax(&logits), stops);
            self.stats.prefills += 1;
        }
        self.stats.prefill_ms += rep.prefill_ms;

        // (c) one batched decode step over every active sequence with a pending token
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
            // (d, part 1) collect the ids
            let stops = &self.cfg.stop_ids;
            for (k, &i) in idx.iter().enumerate() {
                self.active[i].accept(ids[k], stops);
            }
            self.stats.decode_steps += 1;
            self.stats.decode_seq_sum += idx.len() as u64;
            self.stats.max_batch = self.stats.max_batch.max(idx.len());
            self.stats.decode_ms += rep.decode_ms;
            self.stats.decode_launches += rep.decode_launches;
            self.stats.decode_syncs += rep.decode_syncs;
        }

        // (d, part 2) release the finished sequences and free their slots (descending, so swap_remove is safe)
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
            });
            m.release_sequence(a.seq)?;
            rep.finished += 1;
        }
        rep.active_after = self.active.len();
        rep.queued_after = self.queue.len();

        let (free, _) = m.vram_free_total();
        self.note_free(free);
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
