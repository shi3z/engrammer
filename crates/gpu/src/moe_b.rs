//! Batched routed MoE for B <= 64 tokens (kernels in kernels/cuda/moe_b.cu, module `moe_b`). Same math as
//! `moe::moe_forward` applied to each token, with each expert's weights read once per call for all of its tokens.
//!
//! Stages (one stream, no host readback; see the kernel file for the layout):
//! router (mb_f32_rows) -> top-8 (moe_route_top8) -> device grouping (mb_group) -> expert addresses -> gate/up and down
//! per expert, f32 GEMV path when the expert has <= `th` pairs, f16 tensor-core path otherwise -> shared expert
//! (Q8_0 rows) -> combine.
//!
//! Cached (host-mapped) layers, resident-first (default; `ENGRAMMER_RESIDENT_FIRST=0` = previous contract): the unique
//! experts are processed in waves of at most the layer's LRU slots (slots - pinned). One device search per call
//! (`ExpertCache::search_waves`, cache.cu cache_waves, one block) decides every wave's slots and addresses and splits
//! each wave on the device into resident and missed experts (`uniq_res` / `uniq_miss` with device counts; no host
//! read, no per-wave launch). Per wave: `fill_wave_at` copies the wave's misses on the copy stream (after the previous
//! wave's kernels); the resident group's expert kernels run at once, the shared expert (wave 0) overlaps the fill, and
//! only the missed group waits for the fill event. The expert kernels read the two lists in place of `uniq` / `nuniq`
//! (u_base 0), so the per-expert arithmetic and the per-pair outputs (and the combine order) are unchanged.
//! Previous contract: waves of `slots` experts, one `issue` per wave (lookup + fill), then all kernels after the wait.
//!
//! `th`: experts with at most `th` (token, slot) pairs use the f32 path (bitwise equal to the per-pair kernels on the
//! same bytes); larger groups use the f16 path. `th >= 64` gives f32 everywhere, `th = 0` gives f16 everywhere.
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};

use crate::expert_cache::{ExpertCache, LayerSpec};
use crate::gemv::WKind;
use crate::moe::MoeLayer;
use crate::splitk::{self, Variant};

/// Largest batch: 512 tokens x 8 slots = 4096 pairs (the kernels loop over tiles of 64 pairs per expert). Batches above
/// `SPLIT_MAX_B` run without split-K (the split partials are sized for `SPLIT_MAX_B`) and the shared expert in blocks.
pub const MAX_B: usize = 512;
/// Batch of the split-K scratch and of the shared expert's GEMM blocks (gemm_b takes at most 64 tokens).
const SPLIT_MAX_B: usize = 64;
/// Largest batch of the cached (host-mapped) path: the expert cache's pair capacity (see forward.rs, max_pairs).
pub const CACHED_MAX_B: usize = 512;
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

/// Number of waves a cached call uses for `b` tokens with `slots` cache slots: ceil(min(256, pairs) / slots). This is the
/// host-known upper bound; a wave beyond the actual unique-expert count is empty (lookups only, no transfer).
pub fn waves_for(b: usize, slots: usize) -> usize {
    (b * NU).min(NE).div_ceil(slots)
}

/// 8-row tiles per block of the f32 gate/up and down kernels (kernels/cuda/moe_b.cu: MB_GU_TILES, MB_DN_TILES).
const GU_TILES: usize = 1;
const DN_TILES: usize = 4;
/// Shared bytes of the f32 path's input chunk (kernels/cuda/moe_b.cu: MB_XS_BYTES); ntc = clamp(MB_XS_BYTES / (4 K), 1, 4).
const MB_XS_BYTES: usize = 24576;

/// Shared bytes of the f32 expert kernels: `tiles` weight tiles (the 8-row span of each of `nmat` matrices with kinds k0, k1,
/// input width K), then the input chunk of `ntc = min(4, 16384 / (4 K))` tokens (`mb_gemv_f32` in moe_b.cu).
fn f32_smem(nmat: usize, k0: i32, k1: i32, k: usize, tiles: usize) -> Result<u32, String> {
    let bb = |k: i32| match k { 0 => 144usize, 1 => 176, _ => 210 };
    let tile = 8 * (k / 256) * (bb(k0) + if nmat == 2 { bb(k1) } else { 0 });
    let ntc = (MB_XS_BYTES / (4 * k)).clamp(1, 4);
    let bytes = tiles * tile + ntc * k * 4;
    if bytes > 48 * 1024 {
        return Err(format!("moe_b: f32 expert tiles need {bytes} bytes of shared memory (> 48 KiB)"));
    }
    Ok(bytes as u32)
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
    /// per expert pair counts [256], exclusive offsets [257], pair list [max_b * 8], unique experts [256], count [1],
    /// uniq index of each expert [256]
    counts: DeviceBuf,
    offs: DeviceBuf,
    list: DeviceBuf,
    uniq: DeviceBuf,
    nuniq: DeviceBuf,
    rank: DeviceBuf,
    /// resident-first split of one wave (cache_order): resident and missed experts of the wave as uniq-style lists, with
    /// their device counts. The expert kernels read these in place of `uniq` / `nuniq` (u_base 0).
    uniq_res: DeviceBuf,
    uniq_miss: DeviceBuf,
    n_res: DeviceBuf,
    n_miss: DeviceBuf,
    /// pair ids of one wave for `ExpertCache::issue` [max_b * 8] i32
    ids_w: DeviceBuf,
    /// SwiGLU hidden per pair [max_b * 8, n_ff] and routed outputs per pair [max_b * 8, n_embd]
    hid: DeviceBuf,
    dn: DeviceBuf,
    sh_g: DeviceBuf,
    sh_u: DeviceBuf,
    sh_h: DeviceBuf,
    sh_out: DeviceBuf,
    sh_logit: DeviceBuf,
    /// split-K partials (kernels: mb_gu_* / mb_down_* with grid z = ks, then mb_gu_sum / mb_dn_sum). Part A: gate partials,
    /// then the down partials; part B: up partials. Sized for splitk::TABLE_MAX_KS parts (see `new`).
    part_a: DeviceBuf,
    part_b: DeviceBuf,
    /// split-K scratch of the shared expert's dense Q8_0 GEMMs (`gemm_b_auto`): rows up to max(n_embd, n_ff_shexp)
    shx: splitk::Scratch,
}

impl MoeBScratch {
    pub fn new(gpu: &Gpu, l: &MoeLayer, max_b: usize) -> Result<Self, String> {
        if max_b == 0 || max_b > MAX_B {
            return Err(format!("moe_b: max_b {max_b} outside 1..={MAX_B}"));
        }
        let f = |n: usize| gpu.alloc(n * 4);
        let np = max_b * NU;
        let np_split = np.min(SPLIT_MAX_B * NU);
        let st = gpu.stream()?;
        let shx = splitk::Scratch::new(gpu, &st, l.n_embd.max(l.n_ff_shexp), max_b.min(SPLIT_MAX_B), splitk::TABLE_MAX_KS)?;
        drop(st);
        Ok(Self {
            shx,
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
            rank: f(NE)?,
            uniq_res: f(NE * NE)?,
            uniq_miss: f(NE * NE)?,
            n_res: f(NE)?,
            n_miss: f(NE)?,
            ids_w: f(np)?,
            hid: f(np * l.n_ff)?,
            dn: f(np * l.n_embd)?,
            sh_g: f(max_b * l.n_ff_shexp)?,
            sh_u: f(max_b * l.n_ff_shexp)?,
            sh_h: f(max_b * l.n_ff_shexp)?,
            sh_out: f(max_b * l.n_embd)?,
            sh_logit: f(max_b)?,
            part_a: f(splitk::TABLE_MAX_KS * np_split * l.n_embd.max(l.n_ff))?,
            part_b: f(splitk::TABLE_MAX_KS * np_split * l.n_ff)?,
        })
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        for b in [self.logits, self.ids, self.wts, self.ptab, self.counts, self.offs, self.list, self.uniq, self.nuniq,
                  self.rank, self.uniq_res, self.uniq_miss, self.n_res, self.n_miss, self.ids_w, self.hid, self.dn, self.sh_g, self.sh_u, self.sh_h, self.sh_out, self.sh_logit,
                  self.part_a, self.part_b] {
            gpu.free(b)?;
        }
        self.shx.free(gpu)
    }
}

/// Batched MoE for `b` tokens, resident or host-mapped experts without the cache (the kernels read the expert bytes
/// wherever they are). `x` and `out` are device f32 [b, n_embd].
pub fn forward(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, x: CUdeviceptr, out: CUdeviceptr, b: usize, th: u32,
               s: &Stream) -> Result<(), String> {
    run(gpu, l, sc, None, x, out, b, th, s, None, &mut |_| {})
}

/// `forward` with explicit split-K parts for the gate/up and the down projections (`ks_gu`, `ks_dn` >= 1; 1 = the
/// expert-parallel path). Used by the sweep and the tests; `forward` takes the parts from `splitk::choose`.
#[allow(clippy::too_many_arguments)]
pub fn forward_splitk(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, x: CUdeviceptr, out: CUdeviceptr, b: usize, th: u32,
                      ks_gu: usize, ks_dn: usize, s: &Stream) -> Result<(), String> {
    run(gpu, l, sc, None, x, out, b, th, s, Some((ks_gu, ks_dn)), &mut |_| {})
}

/// `forward` for a host-mapped layer through the device LRU cache, in waves of `cache.n_slots()` experts (see the module
/// docs). `cache` layer `layer` must have been built from this layer's expert tensors.
pub fn forward_cached(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, cache: &mut ExpertCache, layer: usize, x: CUdeviceptr,
                      out: CUdeviceptr, b: usize, th: u32, s: &Stream) -> Result<(), String> {
    run(gpu, l, sc, Some((cache, layer)), x, out, b, th, s, None, &mut |_| {})
}

/// Same as `forward` / `forward_cached` (`cache` = None for resident layers), calling `mark(name)` at each stage
/// boundary so that a caller can record events between stages. Measurement only.
#[allow(clippy::too_many_arguments)]
pub fn forward_marked(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, cache: Option<(&mut ExpertCache, usize)>, x: CUdeviceptr,
                      out: CUdeviceptr, b: usize, th: u32, s: &Stream, mark: &mut dyn FnMut(&'static str))
    -> Result<(), String> {
    run(gpu, l, sc, cache, x, out, b, th, s, None, mark)
}

/// Split-K parts of one projection: `ks` must divide K into whole K-quant superblocks (and the mma chunks of 64).
fn check_ks(kind: WKind, k: usize, ks: usize) -> Result<(), String> {
    if ks == 0 || ks > splitk::TABLE_MAX_KS {
        return Err(format!("moe_b: split-K parts {ks} outside 1..={}", splitk::TABLE_MAX_KS));
    }
    let gran = if matches!(kind, WKind::Q4K | WKind::Q5K | WKind::Q6K) { 256 } else { 64 };
    if k % (gran * ks) != 0 {
        return Err(format!("moe_b: K = {k} with {ks} parts: each part must be a multiple of {gran} for {kind:?}"));
    }
    Ok(())
}

/// Cached layers: resident-first ordering (default). `ENGRAMMER_RESIDENT_FIRST=0` selects the previous per-wave contract
/// (one issue, then the fill wait, then all experts of the wave). Read once per process.
fn resident_first() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match RESIDENT_FIRST_OVERRIDE.load(Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var("ENGRAMMER_RESIDENT_FIRST").map(|v| v != "0").unwrap_or(true))
        }
    }
}

/// 0 = the environment default, 1 = previous contract, 2 = resident-first (for tests that compare both in one process).
static RESIDENT_FIRST_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Overrides the cached-layer ordering for later calls: `Some(true)` resident-first, `Some(false)` previous contract,
/// `None` the environment default.
pub fn set_resident_first(on: Option<bool>) {
    let v = match on { None => 0, Some(false) => 1, Some(true) => 2 };
    RESIDENT_FIRST_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

#[allow(clippy::too_many_arguments)]
fn run(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, cache: Option<(&mut ExpertCache, usize)>, x: CUdeviceptr,
       out: CUdeviceptr, b: usize, th: u32, s: &Stream, ks: Option<(usize, usize)>,
       mark: &mut dyn FnMut(&'static str)) -> Result<(), String> {
    if b == 0 || b > sc.max_b {
        return Err(format!("moe_b: b = {b} outside 1..={}", sc.max_b));
    }
    if cache.is_some() && b > CACHED_MAX_B {
        return Err(format!("moe_b: cached batch {b} above {CACHED_MAX_B} tokens"));
    }
    let (d, ff) = (l.n_embd, l.n_ff);
    let np = b * NU;
    let moe = "moe_b";
    let n_active = np.min(NE) as u32; // unique experts per call are at most min(256, pairs)
    // split-K plan: from the measured table (expected pairs per expert = b * 8 / 256 on average; the table is keyed by B).
    // Batches above SPLIT_MAX_B take no split-K (their partials are not allocated).
    let (ksg, ksd) = match ks {
        Some(p) => p,
        None if b > SPLIT_MAX_B => (1, 1),
        None => (splitk::choose_moe(l.gate_kind, ff, d, b).ks, splitk::choose_moe(l.down_kind, d, ff, b).ks),
    };
    if b > SPLIT_MAX_B && (ksg > 1 || ksd > 1) {
        return Err(format!("moe_b: split-K above {SPLIT_MAX_B} tokens is not allocated"));
    }
    check_ks(l.gate_kind, d, ksg)?;
    check_ks(l.up_kind, d, ksg)?;
    check_ks(l.down_kind, ff, ksd)?;
    let plan = Plan { ksg, ksd, np, variant: Variant::TwoStage };

    // 1. router logits for all tokens (each router row read once)
    gpu.launch(moe, "mb_f32_rows", [(NE as u32).div_ceil(8), b as u32, 1], [256, 1, 1], 0, s,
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
                 Arg::Ptr(sc.list.ptr), Arg::Ptr(sc.uniq.ptr), Arg::Ptr(sc.nuniq.ptr), Arg::Ptr(sc.rank.ptr)])?;
    mark("group");
    match cache {
        None => {
            // 4. expert addresses per pair from the resident / host-mapped base addresses; all experts in one pass
            let eb_gate = (ff * l.gate_kind.row_bytes(d)) as u64;
            let eb_up = (ff * l.up_kind.row_bytes(d)) as u64;
            let eb_down = (d * l.down_kind.row_bytes(ff)) as u64;
            gpu.launch(moe, "mb_ptab", [(np as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s, &[
                Arg::Ptr(sc.ids.ptr), Arg::I32(np as i32), Arg::U64(l.gate_exps.ptr()), Arg::U64(l.up_exps.ptr()),
                Arg::U64(l.down_exps.ptr()), Arg::U64(eb_gate), Arg::U64(eb_up), Arg::U64(eb_down), Arg::Ptr(sc.ptab.ptr)])?;
            mark("ptab");
            shared_stage(gpu, l, sc, x, b, s)?;
            mark("shared");
            expert_stage(gpu, l, sc, x, th, s, 0, n_active, plan, sc.uniq.ptr, sc.nuniq.ptr, mark)?;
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
            let slots = c.n_slots();
            // wave size: the layer's LRU slots (slots - pinned) on the resident-first path, where the set-level plan
            // gives every miss of a wave a victim outside the wave; `slots` on the previous contract (unchanged)
            let rf = resident_first();
            let wsz = if rf { c.slots(layer) - c.pinned(layer).len() } else { slots };
            let waves = (b * NU).min(NE).div_ceil(wsz);
            let wave_len = wsz.min(n_active as usize) as u32;
            if rf {
                // one device search for the whole call (cache.cu cache_waves): every wave's slots, addresses and resident /
                // missed lists, with device counts. Then per wave: the fill of its misses on the copy stream (after the
                // previous wave's kernels), the resident group at once (the shared expert overlaps wave 0's fill), and the
                // missed group after the fill event. No host read; the wave count is the host bound `waves`.
                c.search_waves(gpu, s, layer, sc.uniq.ptr, sc.nuniq.ptr, sc.ids.ptr, np, wsz, waves, sc.ptab.ptr,
                               sc.uniq_res.ptr, sc.n_res.ptr, sc.uniq_miss.ptr, sc.n_miss.ptr)?;
                mark("search");
                for w in 0..waves {
                    let res = sc.uniq_res.ptr + (w * NE * 4) as u64;
                    let nres = sc.n_res.ptr + (w * 4) as u64;
                    let miss = sc.uniq_miss.ptr + (w * NE * 4) as u64;
                    let nmiss = sc.n_miss.ptr + (w * 4) as u64;
                    c.fill_wave_at(gpu, layer, w, wsz)?;
                    mark("issue");
                    expert_stage(gpu, l, sc, x, th, s, 0, wave_len, plan, res, nres, mark)?;
                    if w == 0 {
                        shared_stage(gpu, l, sc, x, b, s)?;
                        mark("shared");
                    }
                    c.wait_fill(s, layer)?;
                    mark("fill_wait");
                    expert_stage(gpu, l, sc, x, th, s, 0, wave_len, plan, miss, nmiss, mark)?;
                    c.mark_wave_done(s)?;
                }
            } else {
                for w in 0..waves {
                    let u_base = w * wsz;
                    // ids of this wave's pairs (others: pad), then the lookup and the fill of its misses
                    gpu.launch(moe, "mb_wave_ids", [1, 1, 1], [256, 1, 1], 0, s, &[
                        Arg::Ptr(sc.ids.ptr), Arg::I32(np as i32), Arg::Ptr(sc.rank.ptr), Arg::Ptr(sc.uniq.ptr),
                        Arg::Ptr(sc.nuniq.ptr), Arg::I32(wsz as i32), Arg::I32(u_base as i32), Arg::Ptr(sc.ids_w.ptr)])?;
                    // previous contract (ENGRAMMER_RESIDENT_FIRST=0): one issue (lookup + fill), then all experts of the wave
                    c.issue(gpu, s, layer, sc.ids_w.ptr, np, sc.ptab.ptr)?;
                    mark("issue");
                    if w == 0 {
                        // the shared expert does not depend on the routing: queued while the first fill runs
                        shared_stage(gpu, l, sc, x, b, s)?;
                        mark("shared");
                    }
                    c.wait_fill(s, layer)?;
                    mark("fill_wait");
                    expert_stage(gpu, l, sc, x, th, s, u_base, wave_len, plan, sc.uniq.ptr, sc.nuniq.ptr, mark)?;
                }
            }
        }
    }
    // 8. out[t] = sum_k w[t, k] dn[t * 8 + k] + sigmoid(gate_t) * shared_t
    gpu.launch("moe", "moe_combine", [b as u32, 1, 1], [256, 1, 1], 0, s, &[
        Arg::Ptr(sc.dn.ptr), Arg::Ptr(sc.wts.ptr), Arg::Ptr(sc.sh_out.ptr), Arg::Ptr(sc.sh_logit.ptr), Arg::Ptr(out),
        Arg::I32(d as i32), Arg::I32(NU as i32)])?;
    mark("combine");
    Ok(())
}

/// Split-K plan of one call: parts of gate/up (`ksg`) and down (`ksd`) over K, `np` pairs. The split kernels write raw
/// partials at z * zstride; the epilogues mb_gu_sum / mb_dn_sum sum them (ks = 1 writes the outputs directly, as before).
#[derive(Clone, Copy)]
struct Plan {
    ksg: usize,
    ksd: usize,
    np: usize,
    #[allow(dead_code)]
    variant: Variant,
}

/// Gate/up (SwiGLU -> hid) and down for the unique experts `u_base .. u_base + grid_y` of the current call. The f32 or the
/// f16 path is chosen per expert by `th` on the device; experts outside the range are not touched.
#[allow(clippy::too_many_arguments)]
fn expert_stage(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, x: CUdeviceptr, th: u32, s: &Stream, u_base: usize,
                grid_y: u32, plan: Plan, uniq: CUdeviceptr, nuniq: CUdeviceptr, mark: &mut dyn FnMut(&'static str))
                -> Result<(), String> {
    let (d, ff) = (l.n_embd, l.n_ff);
    let moe = "moe_b";
    let (kg, ku, kd) = (kind_code(l.gate_kind)?, kind_code(l.up_kind)?, kind_code(l.down_kind)?);
    let ub = u_base as i32;
    let (ksg, ksd) = (plan.ksg as u32, plan.ksd as u32);
    // gate/up: outputs are hid (ksg = 1) or the gate partials (part A) with the up partials in part B (ksg > 1)
    let zs_gu = (plan.np * ff) as u64;
    let gu_out = if ksg > 1 { sc.part_a.ptr } else { sc.hid.ptr };
    let gu_zs = if ksg > 1 { zs_gu } else { 0 };
    gpu.launch(moe, "mb_gu_f32", [(ff / (8 * GU_TILES)) as u32, grid_y, ksg], [256, 1, 1],
               f32_smem(2, kg, ku, d / plan.ksg, GU_TILES)?, s, &[
        Arg::Ptr(sc.ptab.ptr), Arg::Ptr(x), Arg::Ptr(gu_out), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
        Arg::Ptr(sc.list.ptr), Arg::Ptr(uniq), Arg::Ptr(nuniq), Arg::I32(ff as i32), Arg::I32(d as i32),
        Arg::I32(th as i32), Arg::I32(kg), Arg::I32(ku), Arg::I32(ub), Arg::Ptr(sc.part_b.ptr), Arg::U64(gu_zs)])?;
    gpu.launch(moe, "mb_gu_mma", [(ff / 64) as u32, grid_y, ksg], [128, 1, 1], 0, s, &[
        Arg::Ptr(sc.ptab.ptr), Arg::Ptr(x), Arg::Ptr(gu_out), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
        Arg::Ptr(sc.list.ptr), Arg::Ptr(uniq), Arg::Ptr(nuniq), Arg::I32(ff as i32), Arg::I32(d as i32),
        Arg::I32(th as i32), Arg::I32(kg), Arg::I32(ku), Arg::I32(ub), Arg::Ptr(sc.part_b.ptr), Arg::U64(gu_zs)])?;
    if ksg > 1 {
        gpu.launch(moe, "mb_gu_sum", [(ff as u32).div_ceil(256), grid_y, 1], [256, 1, 1], 0, s, &[
            Arg::Ptr(sc.part_a.ptr), Arg::Ptr(sc.part_b.ptr), Arg::Ptr(sc.hid.ptr), Arg::Ptr(sc.counts.ptr),
            Arg::Ptr(sc.offs.ptr), Arg::Ptr(sc.list.ptr), Arg::Ptr(uniq), Arg::Ptr(nuniq), Arg::I32(ff as i32),
            Arg::I32(ksg as i32), Arg::U64(zs_gu), Arg::I32(ub)])?;
    }
    mark("gate_up");
    // down projection over the hidden rows of each expert -> dn [np, d] (ksd > 1: partials in part A, then mb_dn_sum)
    let zs_dn = (plan.np * d) as u64;
    let dn_out = if ksd > 1 { sc.part_a.ptr } else { sc.dn.ptr };
    let dn_zs = if ksd > 1 { zs_dn } else { 0 };
    gpu.launch(moe, "mb_down_f32", [(d / (8 * DN_TILES)) as u32, grid_y, ksd], [256, 1, 1],
               f32_smem(1, kd, 0, ff / plan.ksd, DN_TILES)?, s, &[
        Arg::Ptr(sc.ptab.ptr), Arg::Ptr(sc.hid.ptr), Arg::Ptr(dn_out), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
        Arg::Ptr(sc.list.ptr), Arg::Ptr(uniq), Arg::Ptr(nuniq), Arg::I32(d as i32), Arg::I32(ff as i32),
        Arg::I32(th as i32), Arg::I32(kd), Arg::I32(ub), Arg::U64(dn_zs)])?;
    gpu.launch(moe, "mb_down_mma", [(d / 64) as u32, grid_y, ksd], [128, 1, 1], 0, s, &[
        Arg::Ptr(sc.ptab.ptr), Arg::Ptr(sc.hid.ptr), Arg::Ptr(dn_out), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
        Arg::Ptr(sc.list.ptr), Arg::Ptr(uniq), Arg::Ptr(nuniq), Arg::I32(d as i32), Arg::I32(ff as i32),
        Arg::I32(th as i32), Arg::I32(kd), Arg::I32(ub), Arg::U64(dn_zs)])?;
    if ksd > 1 {
        gpu.launch(moe, "mb_dn_sum", [(d as u32).div_ceil(256), grid_y, 1], [256, 1, 1], 0, s, &[
            Arg::Ptr(sc.part_a.ptr), Arg::Ptr(sc.dn.ptr), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
            Arg::Ptr(sc.list.ptr), Arg::Ptr(uniq), Arg::Ptr(nuniq), Arg::I32(d as i32), Arg::I32(ksd as i32),
            Arg::U64(zs_dn), Arg::I32(ub)])?;
    }
    mark("down");
    Ok(())
}


/// Shared expert (Q8_0 rows over all b tokens, one pass per matrix) and its sigmoid gate -> sc.sh_out, sc.sh_logit.
fn shared_stage(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, x: CUdeviceptr, b: usize, s: &Stream) -> Result<(), String> {
    // blocks of SPLIT_MAX_B tokens (each token's result does not depend on the block it is in)
    let mut t0 = 0usize;
    while t0 < b {
        let nb = (b - t0).min(SPLIT_MAX_B);
        shared_block(gpu, l, sc, x + (t0 * l.n_embd * 4) as u64, t0, nb, s)?;
        t0 += nb;
    }
    Ok(())
}

/// Shared expert for `b` tokens at x (rows of the whole call), outputs at the rows t0.. of sc.sh_* (b <= SPLIT_MAX_B).
fn shared_block(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, x: CUdeviceptr, t0: usize, b: usize, s: &Stream)
    -> Result<(), String> {
    let (d, ffs) = (l.n_embd, l.n_ff_shexp);
    let moe = "moe_b";
    let at = |p: CUdeviceptr, floats: usize| p + (floats * 4) as u64;
    // Batched GEMM: every shared-expert weight row is read once for all b tokens (the per-token kernel re-read
    // the weights for each token: 41 ms of a 114 ms step at B=24, see docs/measurements/e11_stage_chain.md).
    let q8_rows = |w: CUdeviceptr, xi: CUdeviceptr, y: CUdeviceptr, rows: usize, k: usize| -> Result<(), String> {
        crate::gemm_b::gemm_b_auto(gpu, &sc.shx, crate::gemv::WKind::Q8_0, w, xi, y, rows, k, b, s)
    };
    q8_rows(l.gate_shexp.ptr(), x, at(sc.sh_g.ptr, t0 * ffs), ffs, d)?;
    q8_rows(l.up_shexp.ptr(), x, at(sc.sh_u.ptr, t0 * ffs), ffs, d)?;
    let n = b * ffs;
    gpu.launch("moe", "moe_swiglu", [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(at(sc.sh_g.ptr, t0 * ffs)), Arg::Ptr(at(sc.sh_u.ptr, t0 * ffs)), Arg::Ptr(at(sc.sh_h.ptr, t0 * ffs)),
                 Arg::I32(n as i32)])?;
    gpu.launch(moe, "mb_f32_rows", [1, b as u32, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(l.gate_inp_shexp.ptr()), Arg::Ptr(x), Arg::Ptr(at(sc.sh_logit.ptr, t0)), Arg::I32(1), Arg::I32(d as i32),
                 Arg::I32(b as i32)])?;
    q8_rows(l.down_shexp.ptr(), at(sc.sh_h.ptr, t0 * ffs), at(sc.sh_out.ptr, t0 * d), d, ffs)
}

/// Measurement only: per-expert pair counts [256] of the last call's groups (host read, syncs the stream).
pub fn read_counts(gpu: &Gpu, sc: &MoeBScratch, s: &Stream) -> Result<Vec<i32>, String> {
    let mut h = vec![0u8; NE * 4];
    gpu.d2h_async(h.as_mut_ptr(), sc.counts.ptr, NE * 4, s)?;
    s.sync()?;
    Ok(h.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Number of distinct experts of the last call (host read after the stream completes: measurement only).
pub fn unique_experts(gpu: &Gpu, sc: &MoeBScratch, s: &Stream) -> Result<u32, String> {
    let mut h = [0u8; 4];
    gpu.d2h_async(h.as_mut_ptr(), sc.nuniq.ptr, 4, s)?;
    s.sync()?;
    Ok(i32::from_le_bytes(h) as u32)
}

// ---- measurement helpers (examples/moe_g3_bench.rs). They bypass the router and use the same kernels and arguments as
// `run` / `expert_stage` / `shared_stage`; nothing here is on the decode path.

/// Routing from host ids (token-major, 8 per token, i32): uploads them to sc.ids, then mb_group and mb_ptab exactly as
/// `run` does for a resident layer. Returns the number of unique experts (host read, syncs the stream).
pub fn bench_route(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, ids: &[i32], s: &Stream) -> Result<u32, String> {
    let np = ids.len();
    if np == 0 || np > sc.max_b * NU {
        return Err(format!("moe_b bench: {np} pairs outside 1..={}", sc.max_b * NU));
    }
    let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut pin = gpu.pinned(bytes.len())?;
    pin.as_mut_slice().copy_from_slice(&bytes);
    gpu.h2d_async(sc.ids.ptr, pin.as_slice().as_ptr(), bytes.len(), s)?;
    let moe = "moe_b";
    gpu.launch(moe, "mb_group", [1, 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(sc.ids.ptr), Arg::I32(np as i32), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
                 Arg::Ptr(sc.list.ptr), Arg::Ptr(sc.uniq.ptr), Arg::Ptr(sc.nuniq.ptr), Arg::Ptr(sc.rank.ptr)])?;
    let eb_gate = (l.n_ff * l.gate_kind.row_bytes(l.n_embd)) as u64;
    let eb_up = (l.n_ff * l.up_kind.row_bytes(l.n_embd)) as u64;
    let eb_down = (l.n_embd * l.down_kind.row_bytes(l.n_ff)) as u64;
    gpu.launch(moe, "mb_ptab", [(np as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s, &[
        Arg::Ptr(sc.ids.ptr), Arg::I32(np as i32), Arg::U64(l.gate_exps.ptr()), Arg::U64(l.up_exps.ptr()),
        Arg::U64(l.down_exps.ptr()), Arg::U64(eb_gate), Arg::U64(eb_up), Arg::U64(eb_down), Arg::Ptr(sc.ptab.ptr)])?;
    let n = unique_experts(gpu, sc, s)?;
    drop(pin);
    Ok(n)
}

/// One expert projection kernel over all `grid_y` unique experts of the groups set by `bench_route`, ks = 1, every expert
/// on the f32 path (`mma` = false, th = 64) or on the f16 path (`mma` = true, th = 0). Gate/up reads x (pair p: row p / 8)
/// and writes sc.hid; down reads sc.hid and writes sc.dn.
pub fn bench_expert(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, x: CUdeviceptr, gate_up: bool, mma: bool, grid_y: u32,
                    s: &Stream) -> Result<(), String> {
    let (d, ff) = (l.n_embd, l.n_ff);
    let moe = "moe_b";
    let (kg, ku, kd) = (kind_code(l.gate_kind)?, kind_code(l.up_kind)?, kind_code(l.down_kind)?);
    let th: i32 = if mma { 0 } else { 64 };
    if gate_up {
        let args = [
            Arg::Ptr(sc.ptab.ptr), Arg::Ptr(x), Arg::Ptr(sc.hid.ptr), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
            Arg::Ptr(sc.list.ptr), Arg::Ptr(sc.uniq.ptr), Arg::Ptr(sc.nuniq.ptr), Arg::I32(ff as i32), Arg::I32(d as i32),
            Arg::I32(th), Arg::I32(kg), Arg::I32(ku), Arg::I32(0), Arg::Ptr(sc.part_b.ptr), Arg::U64(0)];
        if mma {
            gpu.launch(moe, "mb_gu_mma", [(ff / 64) as u32, grid_y, 1], [128, 1, 1], 0, s, &args)
        } else {
            gpu.launch(moe, "mb_gu_f32", [(ff / (8 * GU_TILES)) as u32, grid_y, 1], [256, 1, 1],
                       f32_smem(2, kg, ku, d, GU_TILES)?, s, &args)
        }
    } else {
        let args = [
            Arg::Ptr(sc.ptab.ptr), Arg::Ptr(sc.hid.ptr), Arg::Ptr(sc.dn.ptr), Arg::Ptr(sc.counts.ptr), Arg::Ptr(sc.offs.ptr),
            Arg::Ptr(sc.list.ptr), Arg::Ptr(sc.uniq.ptr), Arg::Ptr(sc.nuniq.ptr), Arg::I32(d as i32), Arg::I32(ff as i32),
            Arg::I32(th), Arg::I32(kd), Arg::I32(0), Arg::U64(0)];
        if mma {
            gpu.launch(moe, "mb_down_mma", [(d / 64) as u32, grid_y, 1], [128, 1, 1], 0, s, &args)
        } else {
            gpu.launch(moe, "mb_down_f32", [(d / (8 * DN_TILES)) as u32, grid_y, 1], [256, 1, 1],
                       f32_smem(1, kd, 0, ff, DN_TILES)?, s, &args)
        }
    }
}

/// Expert stage (gate/up, down) of `run` for the groups set by `bench_route`: `grid_y` = unique experts, the split-K
/// plan from `splitk::choose_moe` as in `run`, `th` as in `forward_b`. Output: sc.dn.
pub fn bench_stage(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, x: CUdeviceptr, b: usize, th: u32, grid_y: u32,
                   s: &Stream) -> Result<(), String> {
    let np = b * NU;
    let (ksg, ksd) = (splitk::choose_moe(l.gate_kind, l.n_ff, l.n_embd, b).ks, splitk::choose_moe(l.down_kind, l.n_embd, l.n_ff, b).ks);
    let plan = Plan { ksg, ksd, np, variant: Variant::TwoStage };
    expert_stage(gpu, l, sc, x, th, s, 0, grid_y, plan, sc.uniq.ptr, sc.nuniq.ptr, &mut |_| {})
}

/// Shared expert with `shared_stage` (`per_token` = false: gemm_b over all rows, the current code) or with the previous
/// per-token kernels (`per_token` = true: mb_q8_rows, grid (rows / 8, B), one launch per Q8_0 matrix per token block).
/// Output: sc.sh_out (and sc.sh_logit).
pub fn bench_shared(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, x: CUdeviceptr, b: usize, per_token: bool, s: &Stream)
    -> Result<(), String> {
    if !per_token {
        return shared_stage(gpu, l, sc, x, b, s);
    }
    let (d, ffs) = (l.n_embd, l.n_ff_shexp);
    let moe = "moe_b";
    let q8 = |w: CUdeviceptr, xi: CUdeviceptr, y: CUdeviceptr, rows: usize, k: usize| -> Result<(), String> {
        gpu.launch(moe, "mb_q8_rows", [(rows / MB_ROWS_HOST) as u32, b as u32, 1], [256, 1, 1], 0, s, &[
            Arg::Ptr(w), Arg::Ptr(xi), Arg::Ptr(y), Arg::I32(rows as i32), Arg::I32(k as i32), Arg::I32(b as i32)])
    };
    q8(l.gate_shexp.ptr(), x, sc.sh_g.ptr, ffs, d)?;
    q8(l.up_shexp.ptr(), x, sc.sh_u.ptr, ffs, d)?;
    let n = b * ffs;
    gpu.launch("moe", "moe_swiglu", [(n as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(sc.sh_g.ptr), Arg::Ptr(sc.sh_u.ptr), Arg::Ptr(sc.sh_h.ptr), Arg::I32(n as i32)])?;
    gpu.launch(moe, "mb_f32_rows", [1, b as u32, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(l.gate_inp_shexp.ptr()), Arg::Ptr(x), Arg::Ptr(sc.sh_logit.ptr), Arg::I32(1), Arg::I32(d as i32),
                 Arg::I32(b as i32)])?;
    q8(l.down_shexp.ptr(), sc.sh_h.ptr, sc.sh_out.ptr, d, ffs)
}

/// Rows per block of mb_q8_rows (kernels: MB_ROWS = 8, one warp per row).
const MB_ROWS_HOST: usize = 8;

/// Measurement only: sc.sh_out of the last shared-expert call for `b` tokens (host read, syncs the stream).
pub fn bench_sh_out(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, b: usize, s: &Stream) -> Result<Vec<f32>, String> {
    let n = b * l.n_embd;
    let mut h = vec![0u8; n * 4];
    gpu.d2h_async(h.as_mut_ptr(), sc.sh_out.ptr, n * 4, s)?;
    s.sync()?;
    Ok(h.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Measurement only: the first `np * d` values of sc.dn (routed expert outputs per pair of the last `bench_stage`).
pub fn bench_dn(gpu: &Gpu, sc: &MoeBScratch, n: usize, s: &Stream) -> Result<Vec<f32>, String> {
    let mut h = vec![0u8; n * 4];
    gpu.d2h_async(h.as_mut_ptr(), sc.dn.ptr, n * 4, s)?;
    s.sync()?;
    Ok(h.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}
