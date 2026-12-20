//! Batched decode step of Qwen4 for B sequences (one new token each), one pass over the 40 layers per call.
//! Follows docs/BATCH_CONTRACT.md.
//!
//! Batched (weights read once per step for all B rows):
//! - hyper-connection mixes, combines, head (hc_*), with t = B;
//! - every projection of the blocks: linear attention qkvz / ba / ssm_out, full attention wq / wk / wv / wo and the
//!   indexer q_proj / k_proj (gemm_b, B <= 64);
//! - the QSA attention core (fullattn_b::decode, 6 launches) and the gated delta core (linattn_b::decode_batch, 2);
//! - the routed MoE with device routing and grouping, plus the shared expert (moe_b);
//! - the LM head (gemm_b to logits) and the token choice (sample::argmax or sample::sample), on the device.
//!
//! Still per row inside the step (not batched):
//! - PLE: `PleGpu::apply_rows` runs per sequence at layer 1 (its key/value GEMVs and the history copies);
//! - the per-sequence page reservation (host side, PageTable::reserve) and the per-sequence state pointers.
//!
//! Host work per step: the embedding rows and the PLE rows are gathered on the CPU and copied H2D; the device tables
//! (lengths, page tables, linear state pointers) are written into pinned staging and copied H2D. The only synchronisation
//! is the final copy of the token ids (`decode_step_batched`); `decode_step_batched_logits` also copies the logits, for
//! tests only.
use engrammer_backend_cuda::runtime::{Arg, Event, Gpu, PinnedBuf, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_model::hyperconnection::HcConfig;
use engrammer_model::full_attention::FullAttnConfig;

use crate::forward::{Attn, GpuModel, Sequence};
use crate::fullattn_b::{self, BatchScratch, BatchTables};
use crate::gemm_b::{self, gemm_b, gemm_b_auto, gemm_b_path};
use crate::gemv::{gemv, WKind};
use crate::splitk;
use crate::moe;
use std::time::Instant;
use crate::hc::{self, HcScratch, HcWeights};
use crate::opts::Opts;
use crate::linattn_b::{self, LinearBatchScratch};
use crate::mem::DeviceTensor;
use crate::moe_b;
use crate::ple::PleSeq;
use crate::sample::{self, DrawCfg, Sampler};

/// Expert groups with at most this many (token, slot) pairs use moe_b's f32 path, larger ones the f16 tensor-core path.
const MOE_TH: u32 = 4;
const QKVZ_ROWS: usize = 12288;
const BA_ROWS: usize = 64;
const VALUE_DIM: usize = 4096;

/// Scratch and device tables of the batched step, allocated once by `prepare_batched`.
pub struct BatchedState {
    pub max_b: usize,
    /// `ptr_dev` holds [n_linear_layers][2][max_b] u64 (conv, then recurrent state pointers).
    /// Linear index of each layer (usize::MAX for full-attention layers).
    lin_index: Vec<usize>,
    ptr_bytes: usize,
    ptr_dev: DeviceBuf,
    ptr_host: PinnedBuf,
    tables: BatchTables,
    bsc: BatchScratch,
    lin_sc: LinearBatchScratch,
    sampler: Sampler,
    /// u64 [max_b] per-sequence RNG states of `sample::sample` (set by `seed_sampling`).
    rng: DeviceBuf,
    /// f32 [max_b, 12288] qkv | z projections and [max_b, 64] beta | alpha projections of the linear layers.
    qkvz: DeviceBuf,
    ba: DeviceBuf,
    /// hyper-connection mix scratch for up to max_b rows (xn, li, lo, gate; the layout of hc.rs `HcScratch`).
    hcs: HcRowsScratch,
    /// Split-K partials of the dense GEMMs (`gemm_b_auto`), sized for the largest table entry at `max_b`.
    sk: splitk::Scratch,
    /// Scratch of the fused hyper-connection combine + mix (`hc::hc_combine_mix`) for up to `max_b` rows.
    hcf: HcScratch,
    /// Production switches of the step (`opts.rs`); `splitk_on` mirrors `opts.splitk`.
    pub opts: Opts,
    /// i32 [max_b] token ids of the step and their pinned host copy.
    ids: DeviceBuf,
    ids_host: PinnedBuf,
    /// Projections with at most this many rows use one GEMV per row, larger batches gemm_b (env ENGRAMMER_GEMV_MAX_B).
    pub gemv_max_b: usize,
    /// Resident layers with at most this many tokens use the per-pair kernels (`moe::moe_forward`) instead of moe_b
    /// (env ENGRAMMER_RESIDENT_LEGACY_MAX_B, default 8). Mapped layers always use moe_b::forward_cached.
    pub legacy_moe_max: usize,
    /// Stage timing: see `StageRec`.
    pub rec: StageRec,
    /// False when ENGRAMMER_SPLITK=0 or `set_splitk(false)`: dense GEMMs take `gemm_b` (no split-K plan).
    pub splitk_on: bool,
    /// Tensor-core dispatch of dense GEMMs at B > 8 (default Mma through `gemm_b_auto`). With `ENGRAMMER_DENSE_TILE=1`
    /// the dense GEMMs at B > 8 take Path::Tile instead (measurement only).
    pub dense_tile: bool,
}

/// Stage timing of one step. `sync` mode (`set_profiling`): each stage boundary syncs the stream and adds the host
/// time since the previous boundary, summed per name. `ev` mode (`set_event_profiling`): each boundary records a CUDA
/// event on the compute stream, with no host sync; the intervals are read after the step (`take_event_profile`).
pub struct StageRec {
    pub sync: Option<Vec<(&'static str, f64)>>,
    pub ev: Option<Vec<(&'static str, Event)>>,
    last: Instant,
}

impl StageRec {
    fn new() -> Self {
        Self { sync: None, ev: None, last: Instant::now() }
    }
    fn active(&self) -> bool {
        self.sync.is_some() || self.ev.is_some()
    }
}

fn kind(t: &DeviceTensor, name: &str) -> Result<WKind, String> {
    t.wkind().ok_or_else(|| format!("{name}: no GEMM kernel for this type"))
}

/// Projection of `b` rows: one `gemm_b` (each weight row read once for the batch), or one GEMV per row when
/// `b <= gemv_max` (ENGRAMMER_GEMV_MAX_B, measured per shape in the bench notes). The GEMM goes through the Split-K
/// dispatcher (`gemm_b_auto`, plan from `splitk::choose`); the plan 1 is exactly `gemm_b`.
#[allow(clippy::too_many_arguments)]
fn proj(g: &Gpu, gemv_max: usize, dn: Dense, kind: WKind, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr,
        rows: usize, k: usize, b: usize, s: &Stream) -> Result<(), String> {
    if b <= gemv_max {
        for i in 0..b {
            gemv(g, kind, w, x + (i * k * 4) as u64, y + (i * rows * 4) as u64, rows, k, s)?;
        }
        Ok(())
    } else {
        match dn {
            Dense::Auto(sc) => gemm_b_auto(g, sc, kind, w, x, y, rows, k, b, s),
            Dense::Plain => gemm_b(g, kind, w, x, y, rows, k, b, s),
            Dense::Tile if b > gemm_b::SMALL_MAX_B => {
                gemm_b_path(g, gemm_b::Path::Tile, kind, w, x, y, rows, k, b, s)
            }
            Dense::Tile => gemm_b(g, kind, w, x, y, rows, k, b, s),
        }
    }
}

/// Stage boundary: in sync mode syncs the stream and adds the time since the previous boundary to `name`; in event mode
/// records an event on the stream (no sync). Does nothing when neither is on.
pub(crate) fn mark(rec: &mut StageRec, s: &Stream, name: &'static str) -> Result<(), String> {
    if let Some(p) = rec.sync.as_mut() {
        s.sync()?;
        let now = Instant::now();
        let ms = (now - rec.last).as_secs_f64() * 1e3;
        rec.last = now;
        match p.iter_mut().find(|e| e.0 == name) {
            Some(e) => e.1 += ms,
            None => p.push((name, ms)),
        }
    }
    if let Some(v) = rec.ev.as_mut() {
        let e = Event::new()?;
        e.record(s)?;
        v.push((name, e));
    }
    Ok(())
}

/// Sync-mode stage boundary for the reference path (`forward.rs` decode_batch profiling): see `mark`.
pub(crate) fn mark_sync(prof: &mut Option<Vec<(&'static str, f64)>>, last: &mut Instant, s: &Stream, name: &'static str)
    -> Result<(), String> {
    if let Some(p) = prof.as_mut() {
        s.sync()?;
        let now = Instant::now();
        let ms = (now - *last).as_secs_f64() * 1e3;
        *last = now;
        match p.iter_mut().find(|e| e.0 == name) {
            Some(e) => e.1 += ms,
            None => p.push((name, ms)),
        }
    }
    Ok(())
}

/// Scratch of the batched hyper-connection mix (same buffers as `hc::HcScratch`, for up to `max_b` rows).
struct HcRowsScratch {
    xn: DeviceBuf,
    li: DeviceBuf,
    lo: DeviceBuf,
    gate: DeviceBuf,
}

impl HcRowsScratch {
    fn new(gpu: &Gpu, cfg: &HcConfig, max_b: usize) -> Result<Self, String> {
        let (dim, lr, hc) = (cfg.dim(), cfg.low_rank, cfg.hc);
        Ok(Self {
            xn: gpu.alloc(max_b * dim * 4)?,
            li: gpu.alloc(max_b * (lr + hc) * 4)?,
            lo: gpu.alloc(max_b * lr * 4)?,
            gate: gpu.alloc(max_b * dim * 4)?,
        })
    }
}

/// Hyper-connection mix of `t` rows: `hc::hc_mix` (inject = Some) or `hc::hc_head` (inject = None), with the two
/// projections as one `gemm_b` each instead of one GEMV per row. The kernels and their arguments are those of
/// `hc.rs::mix_core`; `hc.rs` itself still loops over the rows.
#[allow(clippy::too_many_arguments)]
fn hc_mix_rows(gpu: &Gpu, gm: usize, dn: Dense, cfg: &HcConfig, w: &HcWeights, sc: &HcRowsScratch, t: usize, x: CUdeviceptr,
               mixed: CUdeviceptr, inject: Option<CUdeviceptr>, s: &Stream) -> Result<(), String> {
    let (dim, lr, hc, n) = (cfg.dim(), cfg.low_rank, cfg.hc, cfg.n_embd);
    let rows_down = w.down_rows;
    let with_inject = inject.is_some();
    if (with_inject && rows_down != lr + hc) || (!with_inject && rows_down != lr) {
        return Err("hc mix: down weights do not match the mix kind".into());
    }
    let grid = |total: usize| [(total as u32).div_ceil(256).max(1), 1, 1];
    gpu.launch("hc", "hc_rms_norm", [hc as u32, t as u32, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(x), Arg::Ptr(w.norm.ptr()), Arg::Ptr(sc.xn.ptr), Arg::I32(n as i32), Arg::I32(hc as i32),
                 Arg::F32(cfg.eps)])?;
    proj(gpu, gm, dn, w.down_kind, w.down.ptr(), sc.xn.ptr, sc.li.ptr, rows_down, dim, t, s)?;
    let width = lr + if with_inject { hc } else { 0 };
    gpu.launch("hc", "hc_down_split", grid(t * width), [256, 1, 1], 0, s,
               &[Arg::Ptr(sc.li.ptr), Arg::Ptr(sc.lo.ptr), Arg::Ptr(inject.unwrap_or(0)), Arg::I32(t as i32),
                 Arg::I32(lr as i32), Arg::I32(hc as i32), Arg::I32(rows_down as i32), Arg::I32(with_inject as i32)])?;
    proj(gpu, gm, dn, w.up_kind, w.up.ptr(), sc.lo.ptr, sc.gate.ptr, dim, lr, t, s)?;
    gpu.launch("hc", "hc_gated_mean", [(n as u32).div_ceil(128), t as u32, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(sc.xn.ptr), Arg::Ptr(sc.gate.ptr), Arg::Ptr(mixed), Arg::I32(n as i32), Arg::I32(hc as i32)])
}

/// Dispatch of the dense GEMMs of a step: Split-K plan (production), plain `gemm_b` (ENGRAMMER_SPLITK=0), or Path::Tile
/// for B > 8 (ENGRAMMER_DENSE_TILE=1, measurement only).
#[derive(Clone, Copy)]
pub(crate) enum Dense<'a> {
    Auto(&'a splitk::Scratch),
    Plain,
    Tile,
}

impl BatchedState {
    fn dense(&self) -> Dense<'_> {
        if self.dense_tile {
            Dense::Tile
        } else if self.splitk_on {
            Dense::Auto(&self.sk)
        } else {
            Dense::Plain
        }
    }
}

impl GpuModel {
    /// One-time allocation of the batched-step scratch for up to `max_b` sequences. Call once after `open`.
    /// The KV page tables cover the whole pool (`kv_pages` pages per sequence at most).
    pub fn prepare_batched(&mut self, max_b: usize) -> Result<(), String> {
        let cap = self.sizing.max_batch.min(self.act_rows);
        if max_b == 0 || max_b > cap {
            return Err(format!("prepare_batched: max_b {max_b} outside 1..={cap}"));
        }
        let gpu = &self.gpu;
        let mut fc: Option<FullAttnConfig> = None;
        let mut lin_index = vec![usize::MAX; self.layers.len()];
        let mut n_lin = 0usize;
        for (il, l) in self.layers.iter().enumerate() {
            match &l.attn {
                Attn::Linear(_) => {
                    lin_index[il] = n_lin;
                    n_lin += 1;
                }
                Attn::Full(f) => {
                    if f.cfg.kpool == 0 {
                        return Err("batched step: dense full-attention layers (kpool 0) are not supported".into());
                    }
                    // scratch strides are sized for the smallest block size (largest block count) of the layers
                    if fc.as_ref().map_or(true, |c| f.cfg.kpool < c.kpool) {
                        fc = Some(f.cfg.clone());
                    }
                }
            }
        }
        let fcfg = fc.ok_or("no full-attention layer")?;
        let max_len = self.limits.page_size * self.limits.kv_pages;
        let opts = Opts::from_env();
        let ptr_bytes = (n_lin * 2 * max_b * 8).max(8);
        let st = BatchedState {
            max_b,
            lin_index,
            ptr_bytes,
            ptr_dev: gpu.alloc(ptr_bytes)?,
            ptr_host: gpu.pinned(ptr_bytes)?,
            tables: BatchTables::new(gpu, max_b, self.limits.kv_pages, self.limits.page_size)?,
            bsc: BatchScratch::new(gpu, &fcfg, max_b, max_len)?,
            lin_sc: LinearBatchScratch::new(gpu, max_b)?,
            sampler: Sampler::new(gpu, max_b)?,
            rng: gpu.alloc(max_b * 8)?,
            qkvz: gpu.alloc(max_b * QKVZ_ROWS * 4)?,
            ba: gpu.alloc(max_b * BA_ROWS * 4)?,
            ids: gpu.alloc(max_b * 4)?,
            ids_host: gpu.pinned(max_b * 4)?,
            hcs: HcRowsScratch::new(gpu, &self.hc_cfg, max_b)?,
            sk: splitk::Scratch::new(gpu, &self.s, splitk::TABLE.iter().map(|e| e.rows).max().unwrap_or(1), max_b,
                                     splitk::TABLE.iter().map(|e| e.ks).max().unwrap_or(1))?,
            gemv_max_b: std::env::var("ENGRAMMER_GEMV_MAX_B").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            legacy_moe_max: std::env::var("ENGRAMMER_RESIDENT_LEGACY_MAX_B").ok().and_then(|v| v.parse().ok()).unwrap_or(8),
            rec: StageRec::new(),
            hcf: HcScratch::new(gpu, &self.hc_cfg, max_b)?,
            opts,
            splitk_on: opts.splitk,
            dense_tile: std::env::var("ENGRAMMER_DENSE_TILE").map(|v| v == "1").unwrap_or(false),
        };
        self.bat = Some(st);
        Ok(())
    }

    /// Turns sync-mode stage timing on or off (off by default). With timing on, each stage boundary synchronises the stream.
    pub fn set_profiling(&mut self, on: bool) -> Result<(), String> {
        let st = self.bat.as_mut().ok_or("prepare_batched not called")?;
        st.rec.sync = if on { Some(Vec::new()) } else { None };
        Ok(())
    }

    /// Accumulated sync-mode stage times (name, ms) since the last call; resets them.
    pub fn take_profile(&mut self) -> Result<Vec<(&'static str, f64)>, String> {
        let st = self.bat.as_mut().ok_or("prepare_batched not called")?;
        Ok(match st.rec.sync.as_mut() {
            Some(p) => std::mem::take(p),
            None => Vec::new(),
        })
    }

    /// Turns event-mode stage timing on or off. Each stage boundary records a CUDA event on the compute stream and does
    /// not synchronise; the events are turned into intervals by `take_event_profile`.
    pub fn set_event_profiling(&mut self, on: bool) -> Result<(), String> {
        let st = self.bat.as_mut().ok_or("prepare_batched not called")?;
        st.rec.ev = if on { Some(Vec::new()) } else { None };
        Ok(())
    }

    /// Event-mode stage intervals (name, ms) of the steps since the last call, in step order: each entry is the time
    /// between the previous boundary event and this one. Synchronises once (after the steps), to read the events.
    pub fn take_event_profile(&mut self) -> Result<Vec<(&'static str, f64)>, String> {
        let st = self.bat.as_mut().ok_or("prepare_batched not called")?;
        let evs = match st.rec.ev.as_mut() {
            Some(v) => std::mem::take(v),
            None => return Ok(Vec::new()),
        };
        let mut out = Vec::with_capacity(evs.len());
        // intervals that end at a step start are the host gap between two steps: not a stage, skipped
        for w in evs.windows(2) {
            if w[1].0 != "step_start" {
                out.push((w[1].0, w[1].1.elapsed_ms(&w[0].1)? as f64));
            }
        }
        Ok(out)
    }

    /// Switches the dense GEMMs at B > 8 to Path::Tile (measurement only; `ENGRAMMER_DENSE_TILE=1` sets it at prepare).
    pub fn set_dense_tile(&mut self, on: bool) -> Result<(), String> {
        let st = self.bat.as_mut().ok_or("prepare_batched not called")?;
        st.dense_tile = on;
        Ok(())
    }

    /// Sets the production switches of the step (measurement only; `prepare_batched` reads them from the environment).
    pub fn set_opts(&mut self, o: Opts) -> Result<(), String> {
        let st = self.bat.as_mut().ok_or("prepare_batched not called")?;
        st.opts = o;
        st.splitk_on = o.splitk;
        Ok(())
    }

    /// Switches the split-K plans of the dense GEMMs on or off (off = `gemm_b` everywhere, the pre-integration path).
    pub fn set_splitk(&mut self, on: bool) -> Result<(), String> {
        let st = self.bat.as_mut().ok_or("prepare_batched not called")?;
        st.splitk_on = on;
        Ok(())
    }

    /// Sets the per-sequence RNG states used by `DrawCfg` sampling (blocking; setup only).
    pub fn seed_sampling(&mut self, seeds: &[u64]) -> Result<(), String> {
        let st = self.bat.as_ref().ok_or("prepare_batched not called")?;
        if seeds.len() > st.max_b {
            return Err(format!("seed_sampling: {} seeds, capacity {}", seeds.len(), st.max_b));
        }
        sample::upload_u64(&self.gpu, st.rng.ptr, seeds)
    }

    /// One decode step for `seqs` (B = tokens.len(), one new token each). Returns the B next token ids: greedy argmax when
    /// `sampling` is None, otherwise `sample::sample` with the RNG states of `seed_sampling`. Logits stay on the device.
    /// Each sequence's `pos` advances by one.
    pub fn decode_step_batched(&mut self, seqs: &mut [&mut Sequence], tokens: &[u32], sampling: Option<DrawCfg>)
        -> Result<Vec<u32>, String> {
        let mut st = self.bat.take().ok_or("prepare_batched not called")?;
        let r = self.step(&mut st, seqs, tokens, sampling, false);
        self.bat = Some(st);
        r
    }

    /// Test / verification entry point: greedy step that also copies the B logit rows to the host (a second transfer
    /// and synchronisation, so never used in serving).
    pub fn decode_step_batched_logits(&mut self, seqs: &mut [&mut Sequence], tokens: &[u32])
        -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        let mut st = self.bat.take().ok_or("prepare_batched not called")?;
        let r = self.step(&mut st, seqs, tokens, None, true);
        self.bat = Some(st);
        let ids = r?;
        let vocab = self.hp.vocab;
        let all = self.logits_host.as_slice();
        let rows = (0..tokens.len())
            .map(|i| all[i * vocab * 4..(i + 1) * vocab * 4]
                .chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
            .collect();
        Ok((ids, rows))
    }

    fn step(&mut self, st: &mut BatchedState, seqs: &mut [&mut Sequence], tokens: &[u32], sampling: Option<DrawCfg>,
            logits: bool) -> Result<Vec<u32>, String> {
        let b = tokens.len();
        if b == 0 || b > st.max_b || b != seqs.len() {
            return Err(format!("decode_step_batched: batch {b} with {} sequences, capacity {}", seqs.len(), st.max_b));
        }
        let ne = self.hp.n_embd;
        let hcd = self.hc_cfg.dim();
        let vocab = self.hp.vocab;
        let row_hc = (hcd * 4) as u64;
        let gm = st.gemv_max_b;
        if st.rec.active() {
            st.rec.last = Instant::now();
        }
        mark(&mut st.rec, &self.s, "step_start")?;

        // 1. page reservation for the new positions, then the device tables (one H2D copy each)
        let mut lens = Vec::with_capacity(b);
        for sq in seqs.iter_mut() {
            let new_len = sq.pos + 1;
            sq.table.reserve(&self.gpu, &mut self.pool, &self.s, new_len)?;
            lens.push(new_len);
        }
        let max_len = lens.iter().copied().max().unwrap_or(1);
        {
            let pages: Vec<&[u32]> = seqs.iter().map(|sq| sq.table.pages()).collect();
            st.tables.upload(&self.gpu, &self.s, &lens, &pages)?;
        }
        mark(&mut st.rec, &self.s, "reserve+tables")?;
        {
            let host = st.ptr_host.as_mut_slice();
            for (i, sq) in seqs.iter().enumerate() {
                for (il, &li) in st.lin_index.iter().enumerate() {
                    if li == usize::MAX {
                        continue;
                    }
                    let state = sq.lin[il].as_ref().ok_or("missing linear state")?;
                    let oc = (li * 2 * st.max_b + i) * 8;
                    let or = ((li * 2 + 1) * st.max_b + i) * 8;
                    host[oc..oc + 8].copy_from_slice(&state.conv.ptr.to_le_bytes());
                    host[or..or + 8].copy_from_slice(&state.recurrent.ptr.to_le_bytes());
                }
            }
            self.gpu.h2d_async(st.ptr_dev.ptr, st.ptr_host.as_slice().as_ptr(), st.ptr_bytes, &self.s)?;
        }
        mark(&mut st.rec, &self.s, "ptr_tables")?;

        // 2. embedding rows (CPU lookup, one H2D copy) and PLE rows of every sequence (one gather, one copy)
        {
            let host = self.emb_host.as_mut_slice();
            for (i, &tok) in tokens.iter().enumerate() {
                let row = self.cpu.row("token_embd.weight", tok as usize)?;
                for (c, v) in row.iter().enumerate() {
                    host[(i * ne + c) * 4..(i * ne + c) * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            self.gpu.h2d_async(self.emb.ptr, self.emb_host.as_slice().as_ptr(), b * ne * 4, &self.s)?;
        }
        mark(&mut st.rec, &self.s, "embed_cpu")?;
        {
            let mut ples: Vec<&mut PleSeq> = seqs.iter_mut().map(|s| &mut s.ple).collect();
            self.ple.stage_many(&self.gpu, &mut ples, tokens)?;
        }
        mark(&mut st.rec, &self.s, "ple_stage")?;
        hc::hc_init(&self.gpu, &self.hc_cfg, b, self.emb.ptr, self.res_a.ptr, &self.s)?;
        let mut cur = self.res_a.ptr;
        let mut nxt = self.res_b.ptr;
        mark(&mut st.rec, &self.s, "prologue")?;

        // 3. layers. With `opts.hc_fused`, the combine that ends a sub-block also computes the next mix (`hc_combine_mix`);
        // `ready` marks that `mixed` already holds the attention mix of the layer (computed by the previous combine).
        let fused = st.opts.hc_fused;
        let lin_fused = st.opts.lin_fused;
        let n_layer = self.hp.n_layer;
        let mut ready = false;
        let mut head_ready = false;
        for il in 0..n_layer {
            if il == 1 {
                // per sequence: the PLE block for its one staged row (per-row, see module doc)
                for i in 0..b {
                    self.ple.apply_rows(&self.gpu, &mut seqs[i].ple, 0, i, 1, cur + i as u64 * row_hc, &self.s)?;
                }
                mark(&mut st.rec, &self.s, "ple_apply")?;
            }
            let layer = &self.layers[il];
            if !ready {
                hc_mix_rows(&self.gpu, gm, st.dense(), &self.hc_cfg, &layer.hc_attn, &st.hcs, b, cur, self.mixed.ptr,
                            Some(self.inject.ptr), &self.s)?;
                mark(&mut st.rec, &self.s, "hc_mix")?;
            }
            ready = false;
            let g = &self.gpu;
            let s = &self.s;
            let x = self.mixed.ptr;
            match &layer.attn {
                Attn::Linear(w) => {
                    let li = st.lin_index[il];
                    let conv_tbl = st.ptr_dev.ptr + ((li * 2 * st.max_b) * 8) as u64;
                    let rec_tbl = st.ptr_dev.ptr + (((li * 2 + 1) * st.max_b) * 8) as u64;
                    proj(g, gm, st.dense(), kind(&w.qkvz, "ssm qkvz")?, w.qkvz.ptr(), x, st.qkvz.ptr, QKVZ_ROWS, ne, b, s)?;
                    proj(g, gm, st.dense(), kind(&w.ba, "ssm ba")?, w.ba.ptr(), x, st.ba.ptr, BA_ROWS, ne, b, s)?;
                    if lin_fused {
                        linattn_b::decode_batch(g, s, &self.lin_dims, w, &mut st.lin_sc, b, st.qkvz.ptr, st.ba.ptr,
                                                conv_tbl, rec_tbl)?;
                    } else {
                        linattn_b::decode_batch_reference(g, s, &self.lin_dims, w, &mut st.lin_sc, b, st.qkvz.ptr,
                                                          st.ba.ptr, conv_tbl, rec_tbl)?;
                    }
                    proj(g, gm, st.dense(), kind(&w.out, "ssm_out")?, w.out.ptr(), st.lin_sc.gated_ptr(), self.attn_out.ptr, ne,
                         VALUE_DIM, b, s)?;
                    mark(&mut st.rec, s, "lin_attn")?;
                }
                Attn::Full(fa) => {
                    let c = &fa.cfg;
                    let hd = c.head_dim;
                    let qw = c.n_head * hd;
                    let kvw = c.n_head_kv * hd;
                    let iqw = c.idx_n_head * c.idx_dim;
                    let ix = fa.w.indexer.as_ref().ok_or("QSA layer without indexer weights")?;
                    proj(g, gm, st.dense(), kind(&fa.w.wq, "attn_q")?, fa.w.wq.ptr(), x, st.bsc.qf.ptr, 2 * qw, ne, b, s)?;
                    proj(g, gm, st.dense(), kind(&fa.w.wk, "attn_k")?, fa.w.wk.ptr(), x, st.bsc.kraw.ptr, kvw, ne, b, s)?;
                    proj(g, gm, st.dense(), kind(&fa.w.wv, "attn_v")?, fa.w.wv.ptr(), x, st.bsc.vraw.ptr, kvw, ne, b, s)?;
                    proj(g, gm, st.dense(), kind(&ix.q_proj, "indexer.q_proj")?, ix.q_proj.ptr(), x, st.bsc.iqraw.ptr, iqw, ne, b, s)?;
                    proj(g, gm, st.dense(), kind(&ix.k_proj, "indexer.k_proj")?, ix.k_proj.ptr(), x, st.bsc.ikraw.ptr, c.idx_dim, ne, b, s)?;
                    fullattn_b::decode(fa, g, s, &self.pool, &st.tables, &st.bsc, b, max_len)?;
                    proj(g, gm, st.dense(), kind(&fa.w.wo, "attn_output")?, fa.w.wo.ptr(), st.bsc.attn.ptr, self.attn_out.ptr, ne, qw,
                         b, s)?;
                    mark(&mut st.rec, s, "full_attn")?;
                }
            }
            if fused {
                hc::hc_combine_mix(&self.gpu, &self.hc_cfg, &layer.hc_ffn, &st.hcf, b, cur, self.attn_out.ptr,
                                   self.inject.ptr, nxt, self.mixed.ptr, &self.s)?;
                std::mem::swap(&mut cur, &mut nxt);
                mark(&mut st.rec, &self.s, "attn_combine_mix")?;
            } else {
                hc::hc_combine(&self.gpu, &self.hc_cfg, b, cur, self.attn_out.ptr, self.inject.ptr, nxt, &self.s)?;
                std::mem::swap(&mut cur, &mut nxt);
                mark(&mut st.rec, &self.s, "attn_combine")?;
                hc_mix_rows(&self.gpu, gm, st.dense(), &self.hc_cfg, &layer.hc_ffn, &st.hcs, b, cur, self.mixed.ptr,
                            Some(self.inject.ptr), &self.s)?;
                mark(&mut st.rec, &self.s, "hc_mix")?;
            }
            // MoE. Mapped layers always go through the device expert cache (moe_b::forward_cached, waves for any B).
            // Resident layers at small B use the per-pair kernels (see `legacy_moe_max`).
            let mapped = !layer.moe.backing.is_empty();
            if !mapped && b <= st.legacy_moe_max {
                moe::moe_forward(&self.gpu, &layer.moe, &self.moe_scratch, self.mixed.ptr, self.moe_out.ptr, b, &self.s)?;
                mark(&mut st.rec, &self.s, "moe")?;
            } else {
                let cache = match self.expert_cache.as_mut() {
                    Some(c) if mapped => Some((c, il + self.limits.mapped_expert_layers - self.hp.n_layer)),
                    _ if mapped => return Err("mapped layer without an expert cache".into()),
                    _ => None,
                };
                let sprof = &self.s;
                let rec_ref = &mut st.rec;
                let mut rec = |n: &'static str| {
                    let _ = mark(rec_ref, sprof, n);
                };
                moe_b::forward_marked(&self.gpu, &layer.moe, &self.moe_bs, cache, self.mixed.ptr, self.moe_out.ptr, b,
                                      MOE_TH, &self.s, &mut rec)?;
            }
            // the next sub-block's mix (the next layer's attention mix, or the output head after the last layer) in the same
            // call, except across the PLE stage at layer 1 (its rows are written between the combine and that mix)
            if fused && (il + 1 == n_layer || il + 1 != 1) {
                let (mw, mo, is_head) = if il + 1 < n_layer {
                    (&self.layers[il + 1].hc_attn, self.mixed.ptr, false)
                } else {
                    (&self.head, self.head_out.ptr, true)
                };
                hc::hc_combine_mix(&self.gpu, &self.hc_cfg, mw, &st.hcf, b, cur, self.moe_out.ptr, self.inject.ptr, nxt, mo,
                                   &self.s)?;
                std::mem::swap(&mut cur, &mut nxt);
                if is_head {
                    head_ready = true;
                } else {
                    ready = true;
                }
                mark(&mut st.rec, &self.s, "moe_combine_mix")?;
            } else {
                hc::hc_combine(&self.gpu, &self.hc_cfg, b, cur, self.moe_out.ptr, self.inject.ptr, nxt, &self.s)?;
                std::mem::swap(&mut cur, &mut nxt);
                mark(&mut st.rec, &self.s, "moe_combine")?;
            }
        }

        // 4. head: hc head over the B rows (already done by the last combine when fused), LM head GEMM to logits, token
        // choice on the device
        if !head_ready {
            hc_mix_rows(&self.gpu, gm, st.dense(), &self.hc_cfg, &self.head, &st.hcs, b, cur, self.head_out.ptr, None, &self.s)?;
        }
        let kind_o = kind(&self.output, "output.weight")?;
        proj(&self.gpu, gm, st.dense(), kind_o, self.output.ptr(), self.head_out.ptr, self.logits.ptr, vocab, ne, b, &self.s)?;
        mark(&mut st.rec, &self.s, "head")?;
        match sampling {
            None => sample::argmax(&self.gpu, self.logits.ptr, b, vocab, st.ids.ptr, &self.s)?,
            Some(cfg) => sample::sample(&self.gpu, &st.sampler, self.logits.ptr, b, vocab, cfg, st.rng.ptr, st.ids.ptr,
                                        &self.s)?,
        }
        mark(&mut st.rec, &self.s, "sample")?;
        // 5. the only synchronisation of the step: the token ids (and, for tests, the logits)
        self.gpu.d2h_async(st.ids_host.as_mut_slice().as_mut_ptr(), st.ids.ptr, b * 4, &self.s)?;
        if logits {
            self.gpu.d2h_async(self.logits_host.as_mut_slice().as_mut_ptr(), self.logits.ptr, b * vocab * 4, &self.s)?;
        }
        mark(&mut st.rec, &self.s, "d2h")?;
        self.s.sync()?;
        for sq in seqs.iter_mut() {
            sq.pos += 1;
        }
        Ok(st.ids_host.as_slice()[..b * 4]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect())
    }
}
