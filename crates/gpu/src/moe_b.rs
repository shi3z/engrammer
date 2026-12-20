//! Batched routed MoE for B <= 64 tokens (kernels in kernels/cuda/moe_b.cu, module `moe_b`). Same math as
//! `moe::moe_forward` applied to each token, with each expert's weights read once per call for all of its tokens.
//!
//! Stages (one stream, no host readback; see the kernel file for the layout):
//! router (mb_f32_rows) -> top-8 (moe_route_top8) -> device grouping (mb_group) -> pair table (mb_ptab for resident
//! layers, `ExpertCache::issue` for cached layers) -> gate/up and down per expert, f32 GEMV path when the expert has
//! <= `th` tokens, f16 tensor-core path otherwise -> shared expert (Q8_0 rows) -> combine.
//!
//! `th`: experts with at most `th` (token, slot) pairs use the f32 path (bitwise equal to the per-pair kernels on the
//! same bytes); larger groups use the f16 path. `th >= 64` gives f32 everywhere, `th = 0` gives f16 everywhere.
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};

use crate::expert_cache::{ExpertCache, LayerSpec};
use crate::gemv::WKind;
use crate::moe::MoeLayer;

/// Largest batch: 64 tokens x 8 slots = 512 pairs, one mma pass of 64 pairs per expert.
pub const MAX_B: usize = 64;
const NU: usize = 8;
const NE: usize = 256;

fn kind_code(k: WKind) -> Result<i32, String> {
    match k {
        WKind::Q4K => Ok(0),
        WKind::Q5K => Ok(1),
        WKind::Q6K => Ok(2),
        other => Err(format!("moe_b: unsupported expert kind {other:?}")),
    }
}

/// Caller-owned scratch for up to `max_b` tokens. Allocated once; nothing is allocated per call.
pub struct MoeBScratch {
    pub max_b: usize,
    logits: DeviceBuf,
    /// top-8 expert ids [max_b, 8] i32 (descending probability)
    pub ids: DeviceBuf,
    wts: DeviceBuf,
    /// pair table u64 [max_b * 8, 3] (gate, up, down expert base address per pair)
    pub ptab: DeviceBuf,
    /// per expert pair counts [256], exclusive offsets [257], pair list [max_b * 8], unique experts [256] and count [1]
    counts: DeviceBuf,
    offs: DeviceBuf,
    list: DeviceBuf,
    uniq: DeviceBuf,
    nuniq: DeviceBuf,
    /// SwiGLU hidden per pair [max_b * 8, n_ff] and routed outputs per pair [max_b * 8, n_embd]
    hid: DeviceBuf,
    dn: DeviceBuf,
    sh_g: DeviceBuf,
    sh_u: DeviceBuf,
    sh_h: DeviceBuf,
    sh_out: DeviceBuf,
    sh_logit: DeviceBuf,
}

impl MoeBScratch {
    pub fn new(gpu: &Gpu, l: &MoeLayer, max_b: usize) -> Result<Self, String> {
        if max_b == 0 || max_b > MAX_B {
            return Err(format!("moe_b: max_b {max_b} outside 1..={MAX_B}"));
        }
        let f = |n: usize| gpu.alloc(n * 4);
        let np = max_b * NU;
        Ok(Self {
            max_b,
            logits: f(max_b * NE)?,
            ids: f(np)?,
            wts: f(np)?,
            ptab: gpu.alloc(np * 3 * 8)?,
            counts: f(NE)?,
            offs: f(NE + 1)?,
            list: f(np)?,
            uniq: f(NE)?,
            nuniq: f(1)?,
            hid: f(np * l.n_ff)?,
            dn: f(np * l.n_embd)?,
            sh_g: f(max_b * l.n_ff_shexp)?,
            sh_u: f(max_b * l.n_ff_shexp)?,
            sh_h: f(max_b * l.n_ff_shexp)?,
            sh_out: f(max_b * l.n_embd)?,
            sh_logit: f(max_b)?,
        })
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        for b in [self.logits, self.ids, self.wts, self.ptab, self.counts, self.offs, self.list, self.uniq, self.nuniq,
                  self.hid, self.dn, self.sh_g, self.sh_u, self.sh_h, self.sh_out, self.sh_logit] {
            gpu.free(b)?;
        }
        Ok(())
    }
}

/// Batched MoE for `b` tokens, resident or host-mapped experts without the cache (the kernels read the expert bytes
/// wherever they are). `x` and `out` are device f32 [b, n_embd].
pub fn forward(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, x: CUdeviceptr, out: CUdeviceptr, b: usize, th: u32,
               s: &Stream) -> Result<(), String> {
    run(gpu, l, sc, None, x, out, b, th, s, &mut |_| {})
}

/// `forward` for a host-mapped layer through the device LRU cache: `cache` layer `layer` must have been built from this
/// layer's expert tensors. One `ExpertCache::issue` per call for the union of the batch's experts (the cache's lookup
/// dedupes within the call: a repeated expert is a table hit, so each expert is transferred at most once).
pub fn forward_cached(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, cache: &mut ExpertCache, layer: usize, x: CUdeviceptr,
                      out: CUdeviceptr, b: usize, th: u32, s: &Stream) -> Result<(), String> {
    run(gpu, l, sc, Some((cache, layer)), x, out, b, th, s, &mut |_| {})
}

/// Same as `forward` / `forward_cached` (`cache` = None for resident layers), calling `mark(name)` at each stage
/// boundary so that a caller can record events between stages. Measurement only.
#[allow(clippy::too_many_arguments)]
pub fn forward_marked(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, cache: Option<(&mut ExpertCache, usize)>, x: CUdeviceptr,
                      out: CUdeviceptr, b: usize, th: u32, s: &Stream, mark: &mut dyn FnMut(&'static str))
    -> Result<(), String> {
    run(gpu, l, sc, cache, x, out, b, th, s, mark)
}

#[allow(clippy::too_many_arguments)]
fn run(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, cache: Option<(&mut ExpertCache, usize)>, x: CUdeviceptr,
       out: CUdeviceptr, b: usize, th: u32, s: &Stream, mark: &mut dyn FnMut(&'static str)) -> Result<(), String> {
    if b == 0 || b > sc.max_b {
        return Err(format!("moe_b: b = {b} outside 1..={}", sc.max_b));
    }
    let (d, ff, ffs) = (l.n_embd, l.n_ff, l.n_ff_shexp);
    let np = b * NU;
    let (kg, ku, kd) = (kind_code(l.gate_kind)?, kind_code(l.up_kind)?, kind_code(l.down_kind)?);
    let n_active = np.min(256) as u32; // unique experts per call are at most min(256, pairs)
    let moe = "moe_b";

    // 1. router logits for all tokens (each router row read once)
    gpu.launch(moe, "mb_f32_rows", [(NE as u32).div_ceil(8), 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(l.router.ptr()), Arg::Ptr(x), Arg::Ptr(sc.logits.ptr), Arg::I32(NE as i32), Arg::I32(d as i32),
                 Arg::I32(b as i32)])?;
    mark("router");
    // 2. softmax + top-8 per token (module moe, shared with the single-token path)
    gpu.launch("moe", "moe_route_top8", [b as u32, 1, 1], [NE as u32, 1, 1], 0, s,
               &[Arg::Ptr(sc.logits.ptr), Arg::Ptr(sc.ids.ptr), Arg::Ptr(sc.wts.ptr)])?;
    mark("top8");
    // 3. group the pairs by expert on the device
    gpu.launch(moe, "mb_group", [1, 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(sc.ids.ptr), Arg::I32(np as i32), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
                 Arg::Ptr(sc.list.ptr), Arg::Ptr(sc.uniq.ptr), Arg::Ptr(sc.nuniq.ptr)])?;
    mark("group");
    // 4. expert addresses per pair: resident / zero-copy table, or the LRU cache (fill of the misses, one wait)
    let eb_gate = (ff * l.gate_kind.row_bytes(d)) as u64;
    let eb_up = (ff * l.up_kind.row_bytes(d)) as u64;
    let eb_down = (d * l.down_kind.row_bytes(ff)) as u64;
    let mut shared_done = false;
    match cache {
        None => {
            gpu.launch(moe, "mb_ptab", [(np as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s, &[
                Arg::Ptr(sc.ids.ptr), Arg::I32(np as i32), Arg::U64(l.gate_exps.ptr()), Arg::U64(l.up_exps.ptr()),
                Arg::U64(l.down_exps.ptr()), Arg::U64(eb_gate), Arg::U64(eb_up), Arg::U64(eb_down), Arg::Ptr(sc.ptab.ptr)])?;
        }
        Some((c, layer)) => {
            if layer >= c.n_layers() {
                return Err(format!("moe_b: cache layer {layer} of {}", c.n_layers()));
            }
            let want = LayerSpec::from_moe(l);
            let have = c.spec(layer);
            if have.host != want.host || have.bytes != want.bytes {
                return Err(format!("moe_b: cache layer {layer} was built from other expert tensors"));
            }
            c.issue(gpu, s, layer, sc.ids.ptr, np, sc.ptab.ptr)?;
            mark("cache_issue");
            // the shared expert does not depend on the routing: queued while the fill runs (as moe_forward_cached)
            shared_stage(gpu, l, sc, x, b, s)?;
            mark("shared");
            c.wait_fill(s, layer)?;
            mark("fill_wait");
            shared_done = true;
        }
    }
    mark("ptab");
    if !shared_done {
        shared_stage(gpu, l, sc, x, b, s)?;
        mark("shared");
    }
    // 5. gate/up: f32 GEMV for experts with <= th pairs, f16 tensor cores for the others (SwiGLU epilogue -> hid)
    let grid_y = n_active;
    gpu.launch(moe, "mb_gu_f32", [(ff / 8) as u32, grid_y, 1], [256, 1, 1], (4 * d * 4) as u32, s, &[
        Arg::Ptr(sc.ptab.ptr), Arg::Ptr(x), Arg::Ptr(sc.hid.ptr), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
        Arg::Ptr(sc.list.ptr), Arg::Ptr(sc.uniq.ptr), Arg::Ptr(sc.nuniq.ptr), Arg::I32(ff as i32), Arg::I32(d as i32),
        Arg::I32(th as i32), Arg::I32(kg), Arg::I32(ku)])?;
    gpu.launch(moe, "mb_gu_mma", [(ff / 64) as u32, grid_y, 1], [128, 1, 1], 0, s, &[
        Arg::Ptr(sc.ptab.ptr), Arg::Ptr(x), Arg::Ptr(sc.hid.ptr), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
        Arg::Ptr(sc.list.ptr), Arg::Ptr(sc.uniq.ptr), Arg::Ptr(sc.nuniq.ptr), Arg::I32(ff as i32), Arg::I32(d as i32),
        Arg::I32(th as i32), Arg::I32(kg), Arg::I32(ku)])?;
    mark("gate_up");
    // 6. down projection over the hidden rows of each expert -> dn [np, d]
    gpu.launch(moe, "mb_down_f32", [(d / 8) as u32, grid_y, 1], [256, 1, 1], (4 * ff * 4) as u32, s, &[
        Arg::Ptr(sc.ptab.ptr), Arg::Ptr(sc.hid.ptr), Arg::Ptr(sc.dn.ptr), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
        Arg::Ptr(sc.list.ptr), Arg::Ptr(sc.uniq.ptr), Arg::Ptr(sc.nuniq.ptr), Arg::I32(d as i32), Arg::I32(ff as i32),
        Arg::I32(th as i32), Arg::I32(kd)])?;
    gpu.launch(moe, "mb_down_mma", [(d / 64) as u32, grid_y, 1], [128, 1, 1], 0, s, &[
        Arg::Ptr(sc.ptab.ptr), Arg::Ptr(sc.hid.ptr), Arg::Ptr(sc.dn.ptr), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
        Arg::Ptr(sc.list.ptr), Arg::Ptr(sc.uniq.ptr), Arg::Ptr(sc.nuniq.ptr), Arg::I32(d as i32), Arg::I32(ff as i32),
        Arg::I32(th as i32), Arg::I32(kd)])?;
    mark("down");
    // 8. out[t] = sum_k w[t, k] dn[t * 8 + k] + sigmoid(gate_t) * shared_t
    gpu.launch("moe", "moe_combine", [b as u32, 1, 1], [256, 1, 1], 0, s, &[
        Arg::Ptr(sc.dn.ptr), Arg::Ptr(sc.wts.ptr), Arg::Ptr(sc.sh_out.ptr), Arg::Ptr(sc.sh_logit.ptr), Arg::Ptr(out),
        Arg::I32(d as i32), Arg::I32(NU as i32)])?;
    mark("combine");
    Ok(())
}

/// Shared expert (Q8_0 rows over all b tokens, one pass per matrix) and its sigmoid gate -> sc.sh_out, sc.sh_logit.
fn shared_stage(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, x: CUdeviceptr, b: usize, s: &Stream) -> Result<(), String> {
    let (d, ffs) = (l.n_embd, l.n_ff_shexp);
    let moe = "moe_b";
    let q8_rows = |w: CUdeviceptr, xi: CUdeviceptr, y: CUdeviceptr, rows: usize, k: usize| -> Result<(), String> {
        gpu.launch(moe, "mb_q8_rows", [(rows as u32).div_ceil(8), 1, 1], [256, 1, 1], 0, s,
                   &[Arg::Ptr(w), Arg::Ptr(xi), Arg::Ptr(y), Arg::I32(rows as i32), Arg::I32(k as i32), Arg::I32(b as i32)])
    };
    q8_rows(l.gate_shexp.ptr(), x, sc.sh_g.ptr, ffs, d)?;
    q8_rows(l.up_shexp.ptr(), x, sc.sh_u.ptr, ffs, d)?;
    let n = b * ffs;
    gpu.launch("moe", "moe_swiglu", [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(sc.sh_g.ptr), Arg::Ptr(sc.sh_u.ptr), Arg::Ptr(sc.sh_h.ptr), Arg::I32(n as i32)])?;
    gpu.launch(moe, "mb_f32_rows", [1, 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(l.gate_inp_shexp.ptr()), Arg::Ptr(x), Arg::Ptr(sc.sh_logit.ptr), Arg::I32(1), Arg::I32(d as i32),
                 Arg::I32(b as i32)])?;
    q8_rows(l.down_shexp.ptr(), sc.sh_h.ptr, sc.sh_out.ptr, d, ffs)
}

/// Number of distinct experts of the last call (host read after the stream completes: measurement only).
pub fn unique_experts(gpu: &Gpu, sc: &MoeBScratch, s: &Stream) -> Result<u32, String> {
    let mut h = [0u8; 4];
    gpu.d2h_async(h.as_mut_ptr(), sc.nuniq.ptr, 4, s)?;
    s.sync()?;
    Ok(i32::from_le_bytes(h) as u32)
}
