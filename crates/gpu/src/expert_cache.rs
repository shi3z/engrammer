//! Device-resident LRU cache of routed experts for host-mapped (zero-copy) MoE layers.
//!
//! Each cached layer owns a pool of `n_slots` slots per projection (gate, up, down); one slot holds one expert's
//! GGUF blocks for that projection. A device table maps expert -> slot (or -1), and a device owner/stamp array
//! implements exact LRU. Everything is decided on the device: the host never reads the table in the hot path.
//!
//! Per layer call `resolve(layer, ids, n_pairs, out)` (ids = device i32 [n_pairs], n_pairs = tokens * 8):
//! 1. compute stream waits for the previous fill of this layer (device-side event),
//! 2. `cache_lookup` (one block): hits refresh their stamp; misses evict the LRU slot not used in this call,
//!    update the table and append (expert, slot) to a device miss list; `out[pair*3+p]` gets the address the MoE
//!    kernel must read (slot for hits and assigned misses, host-mapped address only when no slot is free),
//! 3. copy stream waits for step 2, `cache_fill` copies every missed expert from the host-mapped tensor into its
//!    slot (device-side read of pinned memory, no staging buffer needed), records `fill_done[layer]`,
//! 4. compute stream waits for `fill_done[layer]` before the MoE kernels read the slots.
//! The caller must keep the expert tensors (`MoeLayer` or the mapped buffers) alive while the cache exists.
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

struct Layer {
    spec: LayerSpec,
    /// 9 x u64 parameter block read by the kernels (host bases, slot bases, bytes per expert)
    prm: DeviceBuf,
    pool: [DeviceBuf; 3],
    /// i32 [n_expert]: slot of each expert, -1 when not resident
    table: DeviceBuf,
    /// i32 [n_slots]: expert held by each slot, -1 when empty
    owner: DeviceBuf,
    /// u32 [n_slots]: call index of the last use of each slot (LRU key)
    stamp: DeviceBuf,
    fill_done: Event,
}

pub struct ExpertCache {
    n_expert: usize,
    n_slots: usize,
    max_pairs: usize,
    layers: Vec<Layer>,
    copy: Stream,
    lookup_done: Event,
    /// i32 [2 * max_pairs]: (expert, slot) per miss of the current call
    miss: DeviceBuf,
    /// i32: number of misses of the current call
    miss_count: DeviceBuf,
    /// u64 [2]: total hits, total misses (device side; read only by `counters`)
    counters: DeviceBuf,
    /// events around the last fill kernel (copy stream); read only by `last_fill_ms`
    fill_start: Event,
    fill_end: Event,
    call: u32,
}

impl ExpertCache {
    /// `n_slots` slots per layer; `max_pairs` = largest tokens * n_used passed to `resolve`.
    pub fn new(gpu: &Gpu, specs: &[LayerSpec], n_expert: usize, n_slots: usize, max_pairs: usize) -> Result<Self, String> {
        if specs.is_empty() || n_slots == 0 || max_pairs == 0 || n_expert == 0 || n_slots > i32::MAX as usize {
            return Err("expert_cache: empty layer list or zero sizes".into());
        }
        for sp in specs {
            if sp.bytes.iter().any(|&b| b == 0 || b % 16 != 0) {
                return Err(format!("expert_cache: expert bytes {:?} must be non-zero multiples of 16", sp.bytes));
            }
        }
        let copy = gpu.stream()?;
        let mut pins: Vec<PinnedBuf> = Vec::new();
        let mut layers = Vec::with_capacity(specs.len());
        for sp in specs {
            let pool = [gpu.alloc(n_slots * sp.bytes[0])?, gpu.alloc(n_slots * sp.bytes[1])?, gpu.alloc(n_slots * sp.bytes[2])?];
            let prm_host: [u64; 9] = [sp.host[0], sp.host[1], sp.host[2], pool[0].ptr, pool[1].ptr, pool[2].ptr,
                                      sp.bytes[0] as u64, sp.bytes[1] as u64, sp.bytes[2] as u64];
            let prm = gpu.alloc(72)?;
            let table = gpu.alloc(n_expert * 4)?;
            let owner = gpu.alloc(n_slots * 4)?;
            let stamp = gpu.alloc(n_slots * 4)?;
            gpu.memset_async(table.ptr, 0xff, table.bytes, &copy)?;
            gpu.memset_async(owner.ptr, 0xff, owner.bytes, &copy)?;
            gpu.memset_async(stamp.ptr, 0, stamp.bytes, &copy)?;
            let mut pin = gpu.pinned(72)?;
            let raw: Vec<u8> = prm_host.iter().flat_map(|v| v.to_le_bytes()).collect();
            pin.as_mut_slice().copy_from_slice(&raw);
            gpu.h2d_async(prm.ptr, pin.as_slice().as_ptr(), 72, &copy)?;
            pins.push(pin);
            layers.push(Layer { spec: *sp, prm, pool, table, owner, stamp, fill_done: Event::new()? });
        }
        let miss = gpu.alloc(2 * max_pairs * 4)?;
        let miss_count = gpu.alloc(4)?;
        let counters = gpu.alloc(16)?;
        gpu.memset_async(miss_count.ptr, 0, 4, &copy)?;
        gpu.memset_async(counters.ptr, 0, 16, &copy)?;
        copy.sync()?; // pinned staging for the parameter blocks is released only after the copies completed
        drop(pins);
        Ok(Self {
            n_expert, n_slots, max_pairs, layers, copy, lookup_done: Event::new()?, miss, miss_count, counters,
            fill_start: Event::new()?, fill_end: Event::new()?, call: 0,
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

    pub fn n_slots(&self) -> usize {
        self.n_slots
    }

    /// Bytes of one slot set (gate + up + down for one expert) of `layer`: the transfer of one miss.
    pub fn bytes_per_slot(&self, layer: usize) -> usize {
        self.layers[layer].spec.expert_bytes()
    }

    /// Device bytes held by the cache (slot pools plus tables): the VRAM cost of this configuration.
    pub fn vram_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.pool.iter().map(|b| b.bytes).sum::<usize>() + l.table.bytes + l.owner.bytes
            + l.stamp.bytes + l.prm.bytes).sum::<usize>() + self.miss.bytes + self.miss_count.bytes + self.counters.bytes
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

    /// Steps 1-3 of `resolve`: lookup and replacement on `compute`, then the fill on the copy stream. Returns without
    /// making `compute` wait for the fill, so work queued on `compute` after this call (that does not read the slots of
    /// this call) overlaps the copy. The caller must call `wait_fill` before any kernel reads `out` or the slots.
    pub fn issue(&mut self, gpu: &Gpu, compute: &Stream, layer: usize, ids: CUdeviceptr, n_pairs: usize,
                 out: CUdeviceptr) -> Result<(), String> {
        if layer >= self.layers.len() || n_pairs == 0 || n_pairs > self.max_pairs {
            return Err(format!("expert_cache.resolve: layer {layer} / n_pairs {n_pairs} out of range (max {})", self.max_pairs));
        }
        self.call = self.call.checked_add(1).ok_or("expert_cache: call counter overflow")?;
        let l = &self.layers[layer];
        // 1. the previous fill of this layer must be done before its table and slots change
        wait(compute, &l.fill_done)?;
        // 2. lookup and replacement on the device
        gpu.launch("cache", "cache_lookup", [1, 1, 1], [256, 1, 1], 0, compute, &[
            Arg::Ptr(ids), Arg::I32(n_pairs as i32), Arg::Ptr(l.prm.ptr), Arg::Ptr(l.table.ptr), Arg::Ptr(l.owner.ptr),
            Arg::Ptr(l.stamp.ptr), Arg::I32(self.n_slots as i32), Arg::U32(self.call), Arg::Ptr(out),
            Arg::Ptr(self.miss.ptr), Arg::Ptr(self.miss_count.ptr), Arg::Ptr(self.counters.ptr)])?;
        self.lookup_done.record(compute)?;
        // 3. fill the missed experts on the copy stream
        wait(&self.copy, &self.lookup_done)?;
        let max_bytes = l.spec.bytes.iter().copied().max().unwrap_or(0);
        self.fill_start.record(&self.copy)?;
        gpu.launch("cache", "cache_fill", [max_bytes.div_ceil(4096) as u32, self.max_pairs as u32, 3], [256, 1, 1], 0,
                   &self.copy, &[Arg::Ptr(self.miss.ptr), Arg::Ptr(self.miss_count.ptr), Arg::Ptr(l.prm.ptr)])?;
        self.fill_end.record(&self.copy)?;
        l.fill_done.record(&self.copy)
    }

    /// Step 4 of `resolve`: `compute` waits (device side) for the last fill of `layer`.
    pub fn wait_fill(&self, compute: &Stream, layer: usize) -> Result<(), String> {
        wait(compute, &self.layers[layer].fill_done)
    }

    /// Duration of the most recent fill kernel in ms (CUDA events). Host wait on the fill: measurement only.
    pub fn last_fill_ms(&self) -> Result<f32, String> {
        self.fill_end.synchronize()?;
        self.fill_end.elapsed_ms(&self.fill_start)
    }

    /// (hits, misses) accumulated since construction or the last `reset_counters`. Host read: measurement only.
    pub fn counters(&self, gpu: &Gpu) -> Result<(u64, u64), String> {
        let mut h = [0u8; 16];
        gpu.d2h_async(h.as_mut_ptr(), self.counters.ptr, 16, &self.copy)?;
        self.copy.sync()?;
        Ok((u64::from_le_bytes(h[0..8].try_into().unwrap()), u64::from_le_bytes(h[8..16].try_into().unwrap())))
    }

    pub fn reset_counters(&self, gpu: &Gpu) -> Result<(), String> {
        gpu.memset_async(self.counters.ptr, 0, 16, &self.copy)?;
        self.copy.sync()
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        for l in self.layers {
            for b in l.pool {
                gpu.free(b)?;
            }
            for b in [l.prm, l.table, l.owner, l.stamp] {
                gpu.free(b)?;
            }
        }
        for b in [self.miss, self.miss_count, self.counters] {
            gpu.free(b)?;
        }
        Ok(())
    }
}
