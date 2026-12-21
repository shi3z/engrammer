//! Device-resident expert cache for host-mapped (zero-copy) MoE layers. Each cached layer has its own slot count and an
//! optional pinned set; one slot holds one expert's GGUF blocks for one projection (gate, up, down).
//!
//! Slot layout per layer: slots [0, n_pin) hold the pinned experts (`LayerCfg::pinned`, loaded at construction and never
//! evicted); slots [n_pin, n_slots) are the LRU region. A device table maps expert -> slot (or -1); a device owner/stamp
//! array holds the LRU state. Everything is decided on the device: the host never reads the table in the hot path.
//!
//! Two entry points per layer call (ids = device i32 [n_pairs], n_pairs = tokens * 8, out = device u64 [n_pairs * 3]):
//! - `issue_batch` / `plan_batch` (batch-level, preferred): the step's experts are known after routing. One block
//!   computes the needed set, the missing experts (ascending id), the victims (LRU slots whose owner is not needed in
//!   this step) and the addresses; `issue_batch` then copies all misses with one fill launch on the copy stream. No
//!   expert is evicted while it is needed in the step, and no expert is copied twice in a step.
//! - `issue` / `resolve` (per pair, older contract, kept for `moe_b` and the earlier tests): lookups in pair order; a
//!   miss evicts the LRU slot not touched earlier in the call, so an expert needed later in the step can be evicted
//!   and re-fetched in the same step (the simulation counts this as refetches).
//! Both paths: the compute stream waits for the previous fill of the layer, the copy stream does the fill, and the
//! compute stream waits for `fill_done[layer]` before the MoE kernels read the slots.
//! The caller must keep the expert tensors (`MoeLayer` or the mapped buffers) alive while the cache exists.
use std::cell::Cell;
use std::os::raw::c_uint;

use engrammer_backend_cuda::runtime::{Arg, CUevent, Event, Gpu, PinnedBuf, Stream};
use engrammer_backend_cuda::{check, CUdeviceptr, CUstream, DeviceBuf};

use crate::moe::MoeLayer;

#[link(name = "cuda")]
extern "C" {
    fn cuStreamWaitEvent(s: CUstream, e: CUevent, flags: c_uint) -> i32;
}

fn wait(s: &Stream, e: &Event) -> Result<(), String> {
    check(unsafe { cuStreamWaitEvent(s.0, e.0, 0) }, "cuStreamWaitEvent")
}

/// Threads of the batch plan block (cache.cu PLAN_THREADS).
const PLAN_THREADS: u32 = 256;
/// Limits of the batch plan block (cache.cu PLAN_MAX_EXPERT, PLAN_MAX_SLOT).
pub const PLAN_MAX_EXPERT: usize = 1024;
pub const PLAN_MAX_SLOT: usize = 512;
const FILL_THREADS: u32 = 256;
const FILL_CHUNK: usize = 16;
/// Fill launch configuration. Default: the persistent `cache_fill_p` with 4 blocks (measured best in E12b: fill
/// 11 GB/s alone and no SM starvation of the GEMM; B=24 step 106 -> 94 ms). `ENGRAMMER_FILL_GRID=0` selects the
/// per-slot grid of `cache_fill` (previous behaviour, for comparison); `G > 0` selects `cache_fill_p` with G blocks.
fn fill_grid() -> u32 {
    static G: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("ENGRAMMER_FILL_GRID").ok().and_then(|v| v.parse().ok()).unwrap_or(4))
}

fn launch_fill(gpu: &Gpu, copy: &Stream, grid: [u32; 3], miss: CUdeviceptr, miss_count: CUdeviceptr, prm: CUdeviceptr)
    -> Result<(), String> {
    let args = [Arg::Ptr(miss), Arg::Ptr(miss_count), Arg::Ptr(prm)];
    match fill_grid() {
        0 => gpu.launch("cache", "cache_fill", grid, [FILL_THREADS, 1, 1], 0, copy, &args),
        g => gpu.launch("cache", "cache_fill_p", [g, 1, 1], [FILL_THREADS, 1, 1], 0, copy, &args),
    }
}


/// Where one cached layer's experts live: host-mapped device addresses and bytes per expert (gate, up, down).
#[derive(Clone, Copy, Debug)]
pub struct LayerSpec {
    pub host: [CUdeviceptr; 3],
    pub bytes: [usize; 3],
}

impl LayerSpec {
    pub fn from_moe(l: &MoeLayer) -> Self {
        let (d, ff) = (l.n_embd, l.n_ff);
        Self {
            host: [l.gate_exps.ptr(), l.up_exps.ptr(), l.down_exps.ptr()],
            bytes: [ff * l.gate_kind.row_bytes(d), ff * l.up_kind.row_bytes(d), d * l.down_kind.row_bytes(ff)],
        }
    }
    /// Bytes of one expert over all three projections (the amount one miss transfers).
    pub fn expert_bytes(&self) -> usize {
        self.bytes.iter().sum()
    }
}

/// Slot count and pinned experts of one layer. `pinned` are loaded into slots 0..pinned.len() at construction.
#[derive(Clone, Debug)]
pub struct LayerCfg {
    pub slots: usize,
    pub pinned: Vec<u32>,
}

/// The `f` experts with the largest counts (ties: lower id). `counts[e]` is e.g. the TRAIN decode-token frequency of
/// expert e in one layer; the result is the pinned set for `LayerCfg::pinned`.
pub fn pinned_top(counts: &[u64], f: usize) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..counts.len() as u32).collect();
    ids.sort_by(|&a, &b| counts[b as usize].cmp(&counts[a as usize]).then(a.cmp(&b)));
    ids.truncate(f);
    ids
}

struct Layer {
    spec: LayerSpec,
    n_slots: usize,
    pinned: Vec<u32>,
    /// 9 x u64 parameter block read by the kernels (host bases, slot bases, bytes per expert)
    prm: DeviceBuf,
    pool: [DeviceBuf; 3],
    /// i32 [n_expert]: slot of each expert, -1 when not resident
    table: DeviceBuf,
    /// i32 [n_slots]: expert held by each slot, -1 when empty
    owner: DeviceBuf,
    /// u32 [n_slots]: call index of the last use of each slot (LRU key)
    stamp: DeviceBuf,
    /// u32 [n_expert]: call index in which the expert was needed (batch plan)
    need: DeviceBuf,
    /// i32 [2 * max_pairs]: (expert, slot) per assigned miss of the last call of this layer; per layer so that a fill
    /// still running on the copy stream never reads a list rewritten by the next layer's plan
    miss: DeviceBuf,
    /// i32: number of assigned misses of the last call of this layer
    miss_count: DeviceBuf,
    fill_done: Event,
    /// whole-call search (`search_waves`): i32 [wmiss_waves * 512] (expert, slot) per assigned miss of each wave (wave stride
    /// 512 ints), i32 [wmiss_waves] assigned-miss count per wave. wmiss_waves = ceil(256 / LRU slots) bounds the waves of a call.
    wmiss: DeviceBuf,
    wmiss_n: DeviceBuf,
    wmiss_waves: usize,
}

pub struct ExpertCache {
    n_expert: usize,
    max_pairs: usize,
    layers: Vec<Layer>,
    copy: Stream,
    lookup_done: Event,
    /// events around the plan kernel (compute stream); read only by `last_plan_ms`
    plan_start: Event,
    plan_end: Event,
    /// events around the fill (copy stream); read only by `last_fill_ms`
    fill_start: Event,
    fill_end: Event,
    /// u64 [4]: pair hits, pair misses (pair whose expert was not resident before the call), unique fills, unique
    /// host-served experts (device side; `fill_counters` reads all four, `counters` the first two)
    counters: DeviceBuf,
    call: u32,
    /// host counts of issued events (see `event_counts`)
    n_lookup: u64,
    n_order: u64,
    n_fill: u64,
    fill_waits: Cell<u64>,
    /// compute stream, after the expert kernels of a wave of `search_waves` (the next wave's fill waits for it)
    wave_done: Event,
}

/// Events issued by one cache since construction (host-side count, no device read).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventCounts {
    pub lookups: u64,
    pub orders: u64,
    pub fills: u64,
    pub fill_waits: u64,
}

impl ExpertCache {
    /// Uniform configuration: `n_slots` LRU slots per layer, nothing pinned.
    pub fn new(gpu: &Gpu, specs: &[LayerSpec], n_expert: usize, n_slots: usize, max_pairs: usize) -> Result<Self, String> {
        let cfgs: Vec<LayerCfg> = specs.iter().map(|_| LayerCfg { slots: n_slots, pinned: Vec::new() }).collect();
        Self::with_layers(gpu, specs, &cfgs, n_expert, max_pairs)
    }

    /// One `LayerCfg` per spec. `max_pairs` = largest tokens * n_used passed to `resolve` / `issue_batch`.
    pub fn with_layers(gpu: &Gpu, specs: &[LayerSpec], cfgs: &[LayerCfg], n_expert: usize, max_pairs: usize)
                       -> Result<Self, String> {
        if specs.is_empty() || specs.len() != cfgs.len() || max_pairs == 0 || n_expert == 0 {
            return Err("expert_cache: empty layer list, mismatched configs, or zero sizes".into());
        }
        if n_expert > PLAN_MAX_EXPERT {
            return Err(format!("expert_cache: n_expert {n_expert} exceeds the plan limit {PLAN_MAX_EXPERT}"));
        }
        let copy = gpu.stream()?;
        let mut pins: Vec<PinnedBuf> = Vec::new();
        let mut layers = Vec::with_capacity(specs.len());
        for (sp, cfg) in specs.iter().zip(cfgs) {
            if sp.bytes.iter().any(|&b| b == 0 || b % 16 != 0) {
                return Err(format!("expert_cache: expert bytes {:?} must be non-zero multiples of 16", sp.bytes));
            }
            let n_slots = cfg.slots;
            if n_slots == 0 || n_slots > i32::MAX as usize {
                return Err(format!("expert_cache: slots {n_slots} out of range"));
            }
            if cfg.pinned.len() > n_slots {
                return Err(format!("expert_cache: {} pinned experts do not fit in {n_slots} slots", cfg.pinned.len()));
            }
            if n_slots - cfg.pinned.len() > PLAN_MAX_SLOT {
                return Err(format!("expert_cache: {} LRU slots exceed the plan limit {PLAN_MAX_SLOT}", n_slots - cfg.pinned.len()));
            }
            let mut seen = vec![false; n_expert];
            for &e in &cfg.pinned {
                if e as usize >= n_expert || std::mem::replace(&mut seen[e as usize], true) {
                    return Err(format!("expert_cache: pinned expert {e} out of range or repeated"));
                }
            }
            let pool = [gpu.alloc(n_slots * sp.bytes[0])?, gpu.alloc(n_slots * sp.bytes[1])?, gpu.alloc(n_slots * sp.bytes[2])?];
            let prm_host: [u64; 9] = [sp.host[0], sp.host[1], sp.host[2], pool[0].ptr, pool[1].ptr, pool[2].ptr,
                                      sp.bytes[0] as u64, sp.bytes[1] as u64, sp.bytes[2] as u64];
            let prm = gpu.alloc(72)?;
            let table = gpu.alloc(n_expert * 4)?;
            let owner = gpu.alloc(n_slots * 4)?;
            let stamp = gpu.alloc(n_slots * 4)?;
            let need = gpu.alloc(n_expert * 4)?;
            let miss = gpu.alloc(2 * max_pairs * 4)?;
            let miss_count = gpu.alloc(4)?;
            let lru = n_slots - cfg.pinned.len();
            let wmiss_waves = 256usize.div_ceil(lru.max(1));
            let wmiss = gpu.alloc(wmiss_waves * 512 * 4)?;
            let wmiss_n = gpu.alloc(wmiss_waves * 4)?;
            gpu.memset_async(stamp.ptr, 0, stamp.bytes, &copy)?;
            gpu.memset_async(need.ptr, 0, need.bytes, &copy)?;
            gpu.memset_async(miss_count.ptr, 0, 4, &copy)?;
            // pinned experts: slot i holds cfg.pinned[i]
            let mut tab_host = vec![-1i32; n_expert];
            let mut own_host = vec![-1i32; n_slots];
            for (i, &e) in cfg.pinned.iter().enumerate() {
                tab_host[e as usize] = i as i32;
                own_host[i] = e as i32;
            }
            upload_i32(gpu, table.ptr, &tab_host, &copy, &mut pins)?;
            upload_i32(gpu, owner.ptr, &own_host, &copy, &mut pins)?;
            let mut pin = gpu.pinned(72)?;
            let raw: Vec<u8> = prm_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            pin.as_mut_slice().copy_from_slice(&raw);
            gpu.h2d_async(prm.ptr, pin.as_slice().as_ptr(), 72, &copy)?;
            pins.push(pin);
            for (i, &e) in cfg.pinned.iter().enumerate() {
                for p in 0..3 {
                    let src = sp.host[p] + e as u64 * sp.bytes[p] as u64;
                    gpu.d2d_async(pool[p].ptr + (i * sp.bytes[p]) as u64, src, sp.bytes[p], &copy)?;
                }
            }
            layers.push(Layer { spec: *sp, n_slots, pinned: cfg.pinned.clone(), prm, pool, table, owner, stamp, need,
                                miss, miss_count, fill_done: Event::new()?, wmiss, wmiss_n, wmiss_waves });
        }
        let counters = gpu.alloc(32)?;
        gpu.memset_async(counters.ptr, 0, 32, &copy)?;
        copy.sync()?; // pinned staging and the pinned-expert preload are complete before the buffers are released
        drop(pins);
        Ok(Self {
            n_expert, max_pairs, layers, copy, lookup_done: Event::new()?, plan_start: Event::new()?,
            plan_end: Event::new()?, fill_start: Event::new()?, fill_end: Event::new()?, counters, call: 0,
            n_lookup: 0, n_order: 0, n_fill: 0, fill_waits: Cell::new(0), wave_done: Event::new()?,
        })
    }

    /// Host-mapped source and bytes per expert that `layer` was built with.
    pub fn spec(&self, layer: usize) -> &LayerSpec {
        &self.layers[layer].spec
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    /// Slots of `layer` (pinned + LRU).
    pub fn slots(&self, layer: usize) -> usize {
        self.layers[layer].n_slots
    }

    /// Largest slot count over the layers.
    pub fn n_slots(&self) -> usize {
        self.layers.iter().map(|l| l.n_slots).max().unwrap_or(0)
    }

    /// Pinned experts of `layer` (slot i holds `pinned(layer)[i]`).
    pub fn pinned(&self, layer: usize) -> &[u32] {
        &self.layers[layer].pinned
    }

    /// Bytes of one slot set (gate + up + down for one expert) of `layer`: the transfer of one miss.
    pub fn bytes_per_slot(&self, layer: usize) -> usize {
        self.layers[layer].spec.expert_bytes()
    }

    /// Device bytes held by the cache (slot pools plus tables): the VRAM cost of this configuration.
    pub fn vram_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.pool.iter().map(|b| b.bytes).sum::<usize>() + l.table.bytes + l.owner.bytes
            + l.stamp.bytes + l.need.bytes + l.miss.bytes + l.miss_count.bytes + l.prm.bytes).sum::<usize>()
            + self.counters.bytes
    }

    /// Batch-level plan and fill for `layer` (see the module comment). Queued on `compute` and the copy stream; no host
    /// sync. `compute` waits for the fill before the MoE kernels read the slots, as in `resolve`.
    pub fn issue_batch(&mut self, gpu: &Gpu, compute: &Stream, layer: usize, ids: CUdeviceptr, n_pairs: usize,
                       out: CUdeviceptr) -> Result<(), String> {
        self.plan_batch(gpu, compute, layer, ids, n_pairs, out)?;
        self.fill_batch(gpu, layer, None)?;
        self.wait_fill(compute, layer)
    }

    /// Plan only: decides the step (miss list, table, stamps) and writes the addresses to `out`; no copy. Follow with
    /// `fill_batch` (copy stream) and `wait_fill` (compute) before any kernel reads the slots.
    pub fn plan_batch(&mut self, gpu: &Gpu, compute: &Stream, layer: usize, ids: CUdeviceptr, n_pairs: usize,
                      out: CUdeviceptr) -> Result<(), String> {
        if layer >= self.layers.len() || n_pairs == 0 || n_pairs > self.max_pairs {
            return Err(format!("expert_cache.plan_batch: layer {layer} / n_pairs {n_pairs} out of range (max {})", self.max_pairs));
        }
        self.call = self.call.checked_add(1).ok_or("expert_cache: call counter overflow")?;
        let l = &self.layers[layer];
        wait(compute, &l.fill_done)?; // previous fill of this layer must finish before its table and slots change
        self.plan_start.record(compute)?;
        gpu.launch("cache", "cache_plan", [1, 1, 1], [PLAN_THREADS, 1, 1], 0, compute, &[
            Arg::Ptr(ids), Arg::I32(n_pairs as i32), Arg::Ptr(l.prm.ptr), Arg::Ptr(l.table.ptr), Arg::Ptr(l.owner.ptr),
            Arg::Ptr(l.stamp.ptr), Arg::Ptr(l.need.ptr), Arg::I32(self.n_expert as i32), Arg::I32(l.n_slots as i32),
            Arg::I32(l.pinned.len() as i32), Arg::U32(self.call), Arg::Ptr(out), Arg::Ptr(l.miss.ptr),
            Arg::Ptr(l.miss_count.ptr), Arg::Ptr(self.counters.ptr)])?;
        self.plan_end.record(compute)?;
        self.lookup_done.record(compute)
    }

    /// One fill launch for all misses of the last plan of `layer` (copy stream), then `fill_done[layer]`.
    /// `individual = Some(n)` (measurement only) instead launches n single-miss fills, one per miss index.
    pub fn fill_batch(&self, gpu: &Gpu, layer: usize, individual: Option<usize>) -> Result<(), String> {
        let l = &self.layers[layer];
        let max_bytes = l.spec.bytes.iter().copied().max().unwrap_or(0);
        let chunks = max_bytes.div_ceil(FILL_THREADS as usize * FILL_CHUNK) as u32;
        wait(&self.copy, &self.lookup_done)?;
        self.fill_start.record(&self.copy)?;
        match individual {
            None => launch_fill(gpu, &self.copy, [chunks, self.max_pairs.min(self.n_expert) as u32, 3],
                                l.miss.ptr, l.miss_count.ptr, l.prm.ptr)?,
            Some(n) => {
                for i in 0..n {
                    gpu.launch("cache", "cache_fill_one", [chunks, 1, 3], [FILL_THREADS, 1, 1], 0, &self.copy,
                               &[Arg::Ptr(l.miss.ptr), Arg::Ptr(l.miss_count.ptr), Arg::Ptr(l.prm.ptr), Arg::I32(i as i32)])?;
                }
            }
        }
        self.fill_end.record(&self.copy)?;
        l.fill_done.record(&self.copy)
    }

    /// Measurement only: `issue_batch` with the fill split into `count` single-miss launches. `count` must be at least
    /// the number of assigned misses of the step (the caller knows it; checked by the tests through `fill_counters`).
    #[doc(hidden)]
    pub fn issue_batch_individual(&mut self, gpu: &Gpu, compute: &Stream, layer: usize, ids: CUdeviceptr, n_pairs: usize,
                                  out: CUdeviceptr, count: usize) -> Result<(), String> {
        self.plan_batch(gpu, compute, layer, ids, n_pairs, out)?;
        self.fill_batch(gpu, layer, Some(count))?;
        self.wait_fill(compute, layer)
    }

    /// Makes the experts `ids[0..n_pairs]` of `layer` resident (or assigns slots for them) and writes the device
    /// addresses to read into `out` (u64 [n_pairs * 3]: gate, up, down per pair). Queued on `compute`; no host sync.
    /// `ids` is device i32 [n_pairs] and must hold expert indices below `n_expert`. Equivalent to `issue` followed by
    /// `wait_fill`.
    pub fn resolve(&mut self, gpu: &Gpu, compute: &Stream, layer: usize, ids: CUdeviceptr, n_pairs: usize,
                   out: CUdeviceptr) -> Result<(), String> {
        self.issue(gpu, compute, layer, ids, n_pairs, out)?;
        self.wait_fill(compute, layer)
    }

    /// Per-pair lookup (older contract): lookup and replacement on `compute`, then the fill on the copy stream. Returns
    /// without making `compute` wait for the fill; call `wait_fill` before any kernel reads `out` or the slots.
    pub fn issue(&mut self, gpu: &Gpu, compute: &Stream, layer: usize, ids: CUdeviceptr, n_pairs: usize,
                 out: CUdeviceptr) -> Result<(), String> {
        self.lookup_pairs(gpu, compute, layer, ids, n_pairs, out, 0)?;
        self.fill_wave(gpu, layer)
    }

    /// Per-pair lookup of `cache_lookup` (`protect` = 0: the contract of `issue`; 1: experts resident at the start of the call
    /// are protected from eviction by this call). Records `lookup_done`; no fill.
    #[allow(clippy::too_many_arguments)]
    fn lookup_pairs(&mut self, gpu: &Gpu, compute: &Stream, layer: usize, ids: CUdeviceptr, n_pairs: usize,
                    out: CUdeviceptr, protect: i32) -> Result<(), String> {
        if layer >= self.layers.len() || n_pairs == 0 || n_pairs > self.max_pairs {
            return Err(format!("expert_cache.resolve: layer {layer} / n_pairs {n_pairs} out of range (max {})", self.max_pairs));
        }
        self.call = self.call.checked_add(1).ok_or("expert_cache: call counter overflow")?;
        let l = &self.layers[layer];
        wait(compute, &l.fill_done)?;
        self.fill_waits.set(self.fill_waits.get() + 1);
        gpu.launch("cache", "cache_lookup", [1, 1, 1], [256, 1, 1], 0, compute, &[
            Arg::Ptr(ids), Arg::I32(n_pairs as i32), Arg::Ptr(l.prm.ptr), Arg::Ptr(l.table.ptr), Arg::Ptr(l.owner.ptr),
            Arg::Ptr(l.stamp.ptr), Arg::I32(l.n_slots as i32), Arg::I32(l.pinned.len() as i32), Arg::U32(self.call),
            Arg::Ptr(out), Arg::Ptr(l.miss.ptr), Arg::Ptr(l.miss_count.ptr), Arg::Ptr(self.counters.ptr),
            Arg::I32(protect)])?;
        self.lookup_done.record(compute)?;
        self.n_lookup += 1;
        Ok(())
    }

    /// Per-pair lookup of one wave (`cache_lookup` with `protect` = 1), without the fill: every expert resident at the start
    /// of the call is touched before the first miss, so no miss of the wave takes the slot of an expert of the same wave
    /// (the contract of `issue` can evict one that a later pair needs). A wave of at most `slots - pinned` experts always
    /// gets a slot for each miss. `compute` waits for the previous fill of `layer` first and records `lookup_done`. Then
    /// `order_wave` (compute) and `fill_wave` (copy stream). No host sync. Counters as `issue`.
    pub fn lookup_wave(&mut self, gpu: &Gpu, compute: &Stream, layer: usize, ids: CUdeviceptr, n_pairs: usize,
                       out: CUdeviceptr) -> Result<(), String> {
        self.lookup_pairs(gpu, compute, layer, ids, n_pairs, out, 1)
    }

    /// Resident-first split of the wave after `lookup_wave` (compute stream, device side): the wave's experts
    /// `uniq[u_base .. u_base + min(wave_len, *nuniq - u_base))` are written to `uniq_res` (resident before the call, in
    /// wave order) and `uniq_miss` (assigned a slot by this call), with counts in `n_res` and `n_miss` (device i32).
    /// Consumers read these lists with their own `uniq` / `nuniq` arguments; nothing is read back to the host.
    #[allow(clippy::too_many_arguments)]
    pub fn order_wave(&mut self, gpu: &Gpu, compute: &Stream, layer: usize, uniq: CUdeviceptr, nuniq: CUdeviceptr,
                      u_base: usize, wave_len: usize, uniq_res: CUdeviceptr, uniq_miss: CUdeviceptr, n_res: CUdeviceptr,
                      n_miss: CUdeviceptr) -> Result<(), String> {
        if layer >= self.layers.len() || wave_len == 0 || wave_len > 256 {
            return Err(format!("expert_cache.order_wave: layer {layer} / wave_len {wave_len} out of range (1..=256)"));
        }
        let l = &self.layers[layer];
        gpu.launch("cache", "cache_order", [1, 1, 1], [256, 1, 1], 0, compute, &[
            Arg::Ptr(uniq), Arg::Ptr(nuniq), Arg::I32(u_base as i32), Arg::I32(wave_len as i32), Arg::Ptr(l.miss.ptr),
            Arg::Ptr(l.miss_count.ptr), Arg::Ptr(uniq_res), Arg::Ptr(uniq_miss), Arg::Ptr(n_res), Arg::Ptr(n_miss)])?;
        self.n_order += 1;
        Ok(())
    }

    /// Whole-call wave search of `layer` (one kernel, cache.cu cache_waves; no host read): the `nwaves` waves of `wsz` unique
    /// experts of the call (`uniq` / `nuniq` from mb_group, pair ids `ids` [np]) get their slots, in the order of the per-wave
    /// lookups; `out` (u64 [np * 3]) gets the addresses of the pairs of each wave's experts; per wave w the lists
    /// `uniq_res[w * 256..]` / `n_res[w]` (resident) and `uniq_miss[w * 256..]` / `n_miss[w]` (assigned misses) are written.
    /// Queued on `compute` after `fill_done[layer]`; `lookup_done` is recorded. Each wave's fill is `fill_wave_at(w)`.
    #[allow(clippy::too_many_arguments)]
    pub fn search_waves(&mut self, gpu: &Gpu, compute: &Stream, layer: usize, uniq: CUdeviceptr, nuniq: CUdeviceptr,
                        ids: CUdeviceptr, np: usize, wsz: usize, nwaves: usize, out: CUdeviceptr,
                        uniq_res: CUdeviceptr, n_res: CUdeviceptr, uniq_miss: CUdeviceptr, n_miss: CUdeviceptr)
                        -> Result<(), String> {
        if layer >= self.layers.len() || np == 0 || np > self.max_pairs || self.n_expert > 256 {
            return Err(format!("expert_cache.search_waves: layer {layer} / np {np} / n_expert {} out of range", self.n_expert));
        }
        let l = &self.layers[layer];
        let lru = l.n_slots - l.pinned.len();
        if wsz == 0 || wsz > 256 || wsz != lru || lru > 512 || nwaves == 0 || nwaves > l.wmiss_waves {
            return Err(format!("expert_cache.search_waves: wave size {wsz} (LRU {lru}), waves {nwaves} (max {})", l.wmiss_waves));
        }
        self.call = self.call.checked_add(nwaves as u32).ok_or("expert_cache: call counter overflow")?;
        let call0 = self.call - nwaves as u32;
        wait(compute, &l.fill_done)?;
        self.fill_waits.set(self.fill_waits.get() + 1);
        gpu.launch("cache", "cache_waves", [1, 1, 1], [256, 1, 1], 0, compute, &[
            Arg::Ptr(uniq), Arg::Ptr(nuniq), Arg::Ptr(ids), Arg::I32(np as i32), Arg::I32(wsz as i32), Arg::I32(nwaves as i32),
            Arg::U32(call0), Arg::Ptr(l.prm.ptr), Arg::Ptr(l.table.ptr), Arg::Ptr(l.owner.ptr), Arg::Ptr(l.stamp.ptr),
            Arg::I32(l.n_slots as i32), Arg::I32(l.pinned.len() as i32), Arg::Ptr(out), Arg::Ptr(l.wmiss.ptr),
            Arg::Ptr(l.wmiss_n.ptr), Arg::Ptr(uniq_res), Arg::Ptr(uniq_miss), Arg::Ptr(n_res), Arg::Ptr(n_miss),
            Arg::Ptr(self.counters.ptr)])?;
        self.lookup_done.record(compute)?;
        self.n_lookup += 1;
        Ok(())
    }

    /// Fill of the misses of wave `w` of the last `search_waves` of `layer`, on the copy stream: wave 0 after the search,
    /// wave w after `mark_wave_done` of wave w - 1 (its victims may be experts read by that wave's kernels). Records
    /// `fill_done[layer]`; the compute stream waits on it before the wave's missed group. Grid y = wave size (device count).
    pub fn fill_wave_at(&mut self, gpu: &Gpu, layer: usize, w: usize, wsz: usize) -> Result<(), String> {
        let l = &self.layers[layer];
        if w >= l.wmiss_waves || wsz == 0 || wsz > 256 {
            return Err(format!("expert_cache.fill_wave_at: wave {w} / size {wsz} out of range"));
        }
        wait(&self.copy, if w == 0 { &self.lookup_done } else { &self.wave_done })?;
        let max_bytes = l.spec.bytes.iter().copied().max().unwrap_or(0);
        let miss = l.wmiss.ptr + (w * 512 * 4) as u64;
        let count = l.wmiss_n.ptr + (w * 4) as u64;
        self.fill_start.record(&self.copy)?;
        launch_fill(gpu, &self.copy, [max_bytes.div_ceil(4096) as u32, wsz as u32, 3], miss, count, l.prm.ptr)?;
        self.fill_end.record(&self.copy)?;
        l.fill_done.record(&self.copy)?;
        self.n_fill += 1;
        Ok(())
    }

    /// Records `wave_done` on `compute`: call after the last expert kernel of a wave (before the next wave's fill).
    pub fn mark_wave_done(&self, compute: &Stream) -> Result<(), String> {
        self.wave_done.record(compute)
    }

    /// Fill of the misses of the last `lookup_wave` of `layer` on the copy stream (after `lookup_done`), then
    /// `fill_done[layer]`. The slots it writes are victims of that lookup: not touched by the same call.
    pub fn fill_wave(&mut self, gpu: &Gpu, layer: usize) -> Result<(), String> {
        let l = &self.layers[layer];
        wait(&self.copy, &self.lookup_done)?;
        let max_bytes = l.spec.bytes.iter().copied().max().unwrap_or(0);
        self.fill_start.record(&self.copy)?;
        launch_fill(gpu, &self.copy, [max_bytes.div_ceil(4096) as u32, self.max_pairs as u32, 3],
                l.miss.ptr, l.miss_count.ptr, l.prm.ptr)?;
        self.fill_end.record(&self.copy)?;
        l.fill_done.record(&self.copy)?;
        self.n_fill += 1;
        Ok(())
    }

    /// `compute` waits (device side) for the last fill of `layer`.
    pub fn wait_fill(&self, compute: &Stream, layer: usize) -> Result<(), String> {
        self.fill_waits.set(self.fill_waits.get() + 1);
        wait(compute, &self.layers[layer].fill_done)
    }

    /// Host-side count of the events this cache issued since construction (measurement and tests): lookups (lookup_done
    /// records), order launches, fills (fill_done records), and compute-stream waits on a fill_done event.
    pub fn event_counts(&self) -> EventCounts {
        EventCounts { lookups: self.n_lookup, orders: self.n_order, fills: self.n_fill, fill_waits: self.fill_waits.get() }
    }

    /// Duration of the most recent fill in ms (CUDA events). Host wait on the fill: measurement only.
    pub fn last_fill_ms(&self) -> Result<f32, String> {
        self.fill_end.synchronize()?;
        self.fill_end.elapsed_ms(&self.fill_start)
    }

    /// Duration of the most recent plan kernel in ms (CUDA events). Host wait: measurement only.
    pub fn last_plan_ms(&self) -> Result<f32, String> {
        self.plan_end.synchronize()?;
        self.plan_end.elapsed_ms(&self.plan_start)
    }

    /// (pair hits, pair misses) accumulated since construction or the last `reset_counters`. Host read: measurement only.
    pub fn counters(&self, gpu: &Gpu) -> Result<(u64, u64), String> {
        let c = self.fill_counters(gpu)?;
        Ok((c[0], c[1]))
    }

    /// [pair hits, pair misses, unique fills, unique host-served experts]. Host read: measurement only.
    pub fn fill_counters(&self, gpu: &Gpu) -> Result<[u64; 4], String> {
        let mut h = [0u8; 32];
        gpu.d2h_async(h.as_mut_ptr(), self.counters.ptr, 32, &self.copy)?;
        self.copy.sync()?;
        let mut out = [0u64; 4];
        for (i, o) in out.iter_mut().enumerate() {
            *o = u64::from_le_bytes(h[8 * i..8 * i + 8].try_into().unwrap());
        }
        Ok(out)
    }

    /// Host read of the miss list of the last call of `layer`: (expert, slot) per assigned miss. Tests only.
    #[doc(hidden)]
    pub fn last_misses(&self, gpu: &Gpu, layer: usize) -> Result<Vec<(i32, i32)>, String> {
        let l = &self.layers[layer];
        let mut c = [0u8; 4];
        gpu.d2h_async(c.as_mut_ptr(), l.miss_count.ptr, 4, &self.copy)?;
        self.copy.sync()?;
        let n = i32::from_le_bytes(c) as usize;
        let mut m = vec![0u8; 8 * n.max(1)];
        gpu.d2h_async(m.as_mut_ptr(), l.miss.ptr, 8 * n, &self.copy)?;
        self.copy.sync()?;
        Ok((0..n).map(|i| (i32::from_le_bytes(m[8 * i..8 * i + 4].try_into().unwrap()),
                           i32::from_le_bytes(m[8 * i + 4..8 * i + 8].try_into().unwrap()))).collect())
    }

    /// Device address of the slot pool of `layer`, projection `p` (0 gate, 1 up, 2 down). Tests only.
    #[doc(hidden)]
    pub fn pool_ptr(&self, layer: usize, p: usize) -> CUdeviceptr {
        self.layers[layer].pool[p].ptr
    }

    /// Host read of the table (expert -> slot) and of the owner array (slot -> expert) of `layer`. Tests only.
    #[doc(hidden)]
    pub fn table_host(&self, gpu: &Gpu, layer: usize) -> Result<Vec<i32>, String> {
        read_i32(gpu, &self.copy, self.layers[layer].table.ptr, self.n_expert)
    }

    #[doc(hidden)]
    pub fn owner_host(&self, gpu: &Gpu, layer: usize) -> Result<Vec<i32>, String> {
        read_i32(gpu, &self.copy, self.layers[layer].owner.ptr, self.layers[layer].n_slots)
    }

    /// Host read of `bytes` bytes of the slot pool (`layer`, projection `p`) from the copy stream. Tests only.
    #[doc(hidden)]
    pub fn pool_host(&self, gpu: &Gpu, layer: usize, p: usize) -> Result<Vec<u8>, String> {
        let b = &self.layers[layer].pool[p];
        let mut v = vec![0u8; b.bytes];
        gpu.d2h_async(v.as_mut_ptr(), b.ptr, b.bytes, &self.copy)?;
        self.copy.sync()?;
        Ok(v)
    }

    pub fn reset_counters(&self, gpu: &Gpu) -> Result<(), String> {
        gpu.memset_async(self.counters.ptr, 0, 32, &self.copy)?;
        self.copy.sync()
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        for l in self.layers {
            for b in l.pool {
                gpu.free(b)?;
            }
            for b in [l.prm, l.table, l.owner, l.stamp, l.need, l.miss, l.miss_count, l.wmiss, l.wmiss_n] {
                gpu.free(b)?;
            }
        }
        gpu.free(self.counters)
    }
}

fn read_i32(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, n: usize) -> Result<Vec<i32>, String> {
    let mut raw = vec![0u8; 4 * n];
    gpu.d2h_async(raw.as_mut_ptr(), ptr, 4 * n, s)?;
    s.sync()?;
    Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// Host i32 array to device through pinned staging (kept in `pins` until the copy stream is synchronized).
fn upload_i32(gpu: &Gpu, dst: CUdeviceptr, vals: &[i32], s: &Stream, pins: &mut Vec<PinnedBuf>) -> Result<(), String> {
    let bytes = vals.len() * 4;
    let mut pin = gpu.pinned(bytes)?;
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    pin.as_mut_slice().copy_from_slice(&raw);
    gpu.h2d_async(dst, pin.as_slice().as_ptr(), bytes, s)?;
    pins.push(pin);
    Ok(())
}
