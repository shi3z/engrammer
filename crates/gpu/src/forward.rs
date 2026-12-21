//! Integrated GPU forward pass of Qwen4-35B-A3B. Activations stay on the device for the whole forward call; the only
//! device-to-host transfer per call is the final logits row. Routing never leaves the device. PLE rows are gathered
//! on the CPU ahead of time and copied through pinned memory on a dedicated stream.
//!
//! Buffers are allocated in `GpuModel::open` (weights, KV pool, scratch, activations); nothing is allocated per token.
//! The forward call issues kernels only; synchronisation happens once, at the end, to read the logits.
use engrammer_backend_cuda::runtime::{Arg, Event, Gpu, PinnedBuf, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_model::full_attention::compress_ratios;
use engrammer_model::hparams::Hparams;
use engrammer_model::hyperconnection::HcConfig;
use engrammer_model::linear_attention::LinearDims;
use engrammer_model::weights::Weights;
use std::path::PathBuf;

use crate::fullattn::{FullAttnLayer, FullAttnScratch, KvPool, PageTable};
use crate::gemv::{gemv, WKind};
use crate::hc::{self, HcScratch, HcWeights};
use crate::linattn::{self, LinearScratch, LinearStateGpu, LinearWeightsGpu};
use crate::mem::{upload_tensor, DeviceTensor};
use crate::expert_cache::{ExpertCache, LayerSpec};
use crate::moe::{moe_forward, moe_forward_cached, MoeLayer, MoeScratch};
use crate::moe_b::{self, MoeBScratch};
use crate::prefill::{self, MOE_CHUNK, MOE_CHUNK_CACHED, MOE_CHUNK_CACHED_MAX, MOE_PREFILL_TH};

/// Slot count of the expert cache before dynamic sizing (kept for reporting; `open` now sizes from free memory).
pub const EXPERT_CACHE_SLOTS: usize = 128;
pub(crate) const EXPERT_CACHE_MAX_T: usize = 8;
use crate::ple::{PleGpu, PleSeq};

/// Limits fixed at open time. The KV pool holds `kv_pages` pages of `page_size` positions (all full layers together).
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_tokens: usize,
    pub page_size: usize,
    pub kv_pages: usize,
    /// Number of trailing layers whose routed experts live in mapped host memory (VRAM budget, see docs/VRAM_BUDGET.md).
    pub mapped_expert_layers: usize,
}

/// Sizing options beyond `Limits`, given to `GpuModel::open_sized` (`open` uses `Sizing::default()`). Kept separate from
/// `Limits` so that existing `Limits { .. }` literals stay valid.
#[derive(Clone, Copy, Debug)]
pub struct Sizing {
    /// Largest decode batch B: logits rows and the batched-step limit. At most MAX_BATCH.
    pub max_batch: usize,
    /// Largest prefill chunk (rows of the prefill scratch and the per-token scratch). None = `Limits::max_tokens`.
    pub prefill_chunk: Option<usize>,
    /// Expert slots per mapped layer. None = as many as fit in the free device memory after every other allocation,
    /// minus `expert_margin_mib` (at most one slot per expert, n_expert).
    pub expert_slots: Option<usize>,
    /// Device memory kept free after the expert cache is sized, MiB (used only when `expert_slots` is None).
    pub expert_margin_mib: usize,
}

impl Default for Sizing {
    fn default() -> Self {
        Self { max_batch: MAX_BATCH, prefill_chunk: None, expert_slots: None, expert_margin_mib: 512 }
    }
}

pub(crate) enum Attn {
    Linear(LinearWeightsGpu),
    Full(FullAttnLayer),
}

pub(crate) struct Layer {
    pub(crate) hc_attn: HcWeights,
    pub(crate) hc_ffn: HcWeights,
    pub(crate) attn: Attn,
    pub(crate) moe: MoeLayer,
}

/// Per-sequence state. Recurrent and conv states are owned by the sequence and never shared implicitly.
pub struct Sequence {
    pub table: PageTable,
    pub lin: Vec<Option<LinearStateGpu>>,
    pub ple: PleSeq,
    pub pos: usize,
}

pub struct GpuModel {
    /// LRU cache of routed experts for the mapped (host-resident) layers; None when no layer is mapped.
    pub expert_cache: Option<ExpertCache>,
    /// Routing trace (debug): when Some, every single-sequence forward appends, per layer, the top-8 expert ids of each
    /// token ([T * n_used] i32). The copy synchronises, so this is for measurement only; keep it None in serving.
    pub routing_trace: Option<Vec<Vec<Vec<i32>>>>,
    pub gpu: Gpu,
    pub hp: Hparams,
    pub limits: Limits,
    pub(crate) hc_cfg: HcConfig,
    pub(crate) lin_dims: LinearDims,
    pub(crate) layers: Vec<Layer>,
    pub(crate) head: HcWeights,
    pub(crate) output: DeviceTensor,
    pub(crate) pool: KvPool,
    pub(crate) fa_scratch: FullAttnScratch,
    pub(crate) lin_scratch: LinearScratch,
    pub(crate) hc_scratch: HcScratch,
    pub(crate) moe_scratch: MoeScratch,
    pub(crate) ple: PleGpu,
    pub(crate) s: Stream,
    pub(crate) res_a: DeviceBuf,
    pub(crate) res_b: DeviceBuf,
    pub(crate) mixed: DeviceBuf,
    pub(crate) inject: DeviceBuf,
    pub(crate) attn_out: DeviceBuf,
    pub(crate) moe_out: DeviceBuf,
    pub(crate) head_out: DeviceBuf,
    pub(crate) emb: DeviceBuf,
    pub(crate) logits: DeviceBuf,
    pub(crate) logits_host: PinnedBuf,
    pub(crate) emb_host: PinnedBuf,
    pub(crate) cpu: Weights,
    /// Scratch and tables of the batched step (`prepare_batched`); None until it is called.
    pub(crate) bat: Option<crate::forward_b::BatchedState>,
    /// Stage timing of `decode_batch` (reference path), see `set_ref_profiling`.
    pub(crate) ref_prof: Option<Vec<(&'static str, f64)>>,
    pub(crate) ref_last: std::time::Instant,
    /// Event stage marks of `run` (name, event recorded at the end of the stage). Measurement only; see
    /// `set_prefill_profiling`.
    pub(crate) pf_prof: Option<Vec<(&'static str, Event)>>,
    /// Scratch of the batched prefill path (t > 1): MoE in chunks of MOE_CHUNK tokens. The linear-attention, hc and
    /// full-attention buffers of the prefill path are the decode-path ones (`lin_scratch`, `hc_scratch`, `fa_scratch`).
    pub(crate) moe_bs: MoeBScratch,
    /// Sizing given to `open_sized`.
    pub sizing: Sizing,
    /// Rows of the per-token scratch (max of the prefill chunk and max_batch).
    pub(crate) act_rows: usize,
    /// Expert slots per mapped layer in use (0 when no layer is mapped).
    pub expert_slots: usize,
    /// Measurement only: when Some, each prefill call (t > 1) appends the MoE input of every layer (device `mixed`,
    /// [t, n_embd] f32 on the host). Used by examples/moe_prefill_bench.rs to replay real activations per layer.
    pub moe_capture: Option<Vec<Vec<f32>>>,
}

/// Records a stage event on `s` when profiling is on (no synchronisation).
fn pf_mark(prof: &mut Option<Vec<(&'static str, Event)>>, s: &Stream, name: &'static str) -> Result<(), String> {
    if let Some(v) = prof.as_mut() {
        let e = Event::new()?;
        e.record(s)?;
        v.push((name, e));
    }
    Ok(())
}

/// Rows per resident-layer MoE call of the prefill: MOE_CHUNK, or the environment override MOE_PREFILL_CHUNK (measurement).
fn prefill_chunk() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("MOE_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(MOE_CHUNK).min(MOE_CHUNK))
}

/// Rows per host-mapped-layer MoE call of the prefill: MOE_CHUNK_CACHED, or MOE_CACHED_CHUNK (measurement; at most
/// MOE_CHUNK_CACHED_MAX).
fn cached_chunk() -> usize {
    static C: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("MOE_CACHED_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(MOE_CHUNK_CACHED)
        .clamp(1, MOE_CHUNK_CACHED_MAX))
}

/// `moe_b` threshold of the prefill MoE: MOE_PREFILL_TH, or the environment override (measurement only: 0 =
/// every expert on the f16 tensor-core path). Read once per process.
fn prefill_th() -> u32 {
    let o = PF_TH_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if o != u32::MAX {
        return o;
    }
    static TH: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *TH.get_or_init(|| std::env::var("MOE_PREFILL_TH").ok().and_then(|v| v.parse().ok()).unwrap_or(MOE_PREFILL_TH))
}

/// Measurement only: overrides the prefill threshold for later calls (None = the environment default).
static PF_TH_OVERRIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
pub fn set_prefill_th(th: Option<u32>) {
    PF_TH_OVERRIDE.store(th.unwrap_or(u32::MAX), std::sync::atomic::Ordering::Relaxed);
}

/// Prefill MoE of `t` rows (device x -> out) in chunks: MOE_CHUNK_CACHED rows through the expert cache when `cache` is
/// Some (host-mapped layer, index ci), MOE_CHUNK rows otherwise. Each chunk is one `moe_b` call (each expert's weights are
/// read once per chunk). Shared by `run` and the bench helpers.
#[allow(clippy::too_many_arguments)]
fn prefill_moe_chunks(gpu: &Gpu, s: &Stream, moe: &MoeLayer, sc: &MoeBScratch, mut cache: Option<(&mut ExpertCache, usize)>,
                      x: CUdeviceptr, out: CUdeviceptr, t: usize, mark: &mut dyn FnMut(&'static str)) -> Result<(), String> {
    let ne = moe.n_embd;
    let mut c0 = 0usize;
    while c0 < t {
        let off = (c0 * ne * 4) as u64;
        let c = (t - c0).min(if cache.is_some() { cached_chunk() } else { prefill_chunk() });
        let cc = cache.as_mut().map(|(ec, ci)| (&mut **ec, *ci));
        moe_b::forward_marked(gpu, moe, sc, cc, x + off, out + off, c, prefill_th(), s, mark)?;
        c0 += c;
    }
    Ok(())
}

/// Largest number of sequences decoded in one call.
pub const MAX_BATCH: usize = 32;

fn f32_buf(gpu: &Gpu, n: usize) -> Result<DeviceBuf, String> {
    gpu.alloc(n.max(1) * 4)
}

impl GpuModel {
    /// Loads the model onto the device. `shards` are the two GGUF files; a third handle is opened for CPU lookups.
    pub fn open(shards: &[PathBuf], gpu_ordinal: i32, limits: Limits) -> Result<Self, String> {
        Self::open_sized(shards, gpu_ordinal, limits, Sizing::default())
    }

    /// `open` with explicit sizing (batch capacity, prefill chunk, expert slots). See `Sizing`.
    pub fn open_sized(shards: &[PathBuf], gpu_ordinal: i32, limits: Limits, sizing: Sizing) -> Result<Self, String> {
        if sizing.max_batch == 0 || sizing.max_batch > MAX_BATCH {
            return Err(format!("open: max_batch {} outside 1..={MAX_BATCH}", sizing.max_batch));
        }
        let max_t = sizing.prefill_chunk.unwrap_or(limits.max_tokens);
        if max_t == 0 || max_t > limits.max_tokens {
            return Err(format!("open: prefill_chunk {max_t} outside 1..={}", limits.max_tokens));
        }
        // per-token scratch rows: the prefill chunk, or the batch when that is larger (decode uses the same buffers)
        let act_rows = max_t.max(sizing.max_batch);
        let gpu = Gpu::open(gpu_ordinal)?;
        let mut g = GgufFile::open(shards).map_err(|e| e.to_string())?;
        let hp = Hparams::from_gguf(&g)?;
        let hc_cfg = HcConfig::from_hparams(&hp);
        let lin_dims = LinearDims::from_hparams(&hp);
        let ratios = compress_ratios(&g)?;
        let s = gpu.stream()?;
        let ne = hp.n_embd;
        let hcd = hc_cfg.dim();

        let mut layers = Vec::with_capacity(hp.n_layer);
        let mut kv_layer = 0usize;
        let mut kv_cfg: Option<engrammer_model::full_attention::FullAttnConfig> = None;
        for il in 0..hp.n_layer {
            let hc_attn = hc::load_mix(&gpu, &mut g, &hc_cfg, &format!("blk.{il}.hc_attn"))?;
            let hc_ffn = hc::load_mix(&gpu, &mut g, &hc_cfg, &format!("blk.{il}.hc_ffn"))?;
            let attn = if hp.recurrent[il] {
                Attn::Linear(LinearWeightsGpu::upload(&gpu, &mut g, il)?)
            } else {
                let cfg = engrammer_model::full_attention::FullAttnConfig::from_hparams(&hp, ratios[il]);
                let layer = FullAttnLayer::load(&gpu, &mut g, il, cfg.clone(), kv_layer)?;
                if kv_cfg.is_none() {
                    kv_cfg = Some(cfg.clone());
                }
                kv_layer += 1;
                Attn::Full(layer)
            };
            let mapped = il + limits.mapped_expert_layers >= hp.n_layer;
            let moe = MoeLayer::load_with(&gpu, &mut g, il, &hp, mapped)?;
            layers.push(Layer { hc_attn, hc_ffn, attn, moe });
            if il % 8 == 7 || il == hp.n_layer - 1 {
                eprintln!("load: layer {il} done, device free {} MiB", gpu.mem_info().0 >> 20);
            }
        }
        let n_full = kv_layer;
        let base = kv_cfg.ok_or("no full-attention layer")?;
        let kvcfg = crate::fullattn::kv_config(&base, limits.page_size, n_full)?;
        let pool = KvPool::new(&gpu, kvcfg, limits.kv_pages)?;
        eprintln!("load: KV pool, device free {} MiB", gpu.mem_info().0 >> 20);

        let head = hc::load_head(&gpu, &mut g, &hc_cfg)?;
        let output = upload_tensor(&gpu, &mut g, "output.weight")?;
        let ple = PleGpu::new(&gpu, &mut g, &hp, act_rows)?;
        let fa_cfg = engrammer_model::full_attention::FullAttnConfig::from_hparams(&hp, 4);
        let fa_scratch = FullAttnScratch::new(&gpu, &fa_cfg, limits.page_size, act_rows, limits.page_size * limits.kv_pages)?;
        let lin_scratch = LinearScratch::new(&gpu, act_rows)?;
        let hc_scratch = HcScratch::new(&gpu, &hc_cfg, act_rows)?;
        let moe_scratch = MoeScratch::new(&gpu, &layers[0].moe, act_rows)?;
        // one MoE batch scratch for the prefill chunks (MOE_CHUNK rows) and the batched decode step (max_batch rows)
        let moe_bs = MoeBScratch::new(&gpu, &layers[0].moe, MOE_CHUNK.max(sizing.max_batch))?;
        eprintln!("load: scratch, device free {} MiB", gpu.mem_info().0 >> 20);

        let cpu = Weights::new(GgufFile::open(shards).map_err(|e| e.to_string())?);
        let vocab = hp.vocab;
        let logits_host = gpu.pinned(sizing.max_batch * vocab * 4)?;
        let emb_host = gpu.pinned(act_rows * ne * 4)?;
        // per-token activations and logits: allocated before the expert cache so that the cache is sized from the
        // memory that is really left
        let res_a = f32_buf(&gpu, act_rows * hcd)?;
        let res_b = f32_buf(&gpu, act_rows * hcd)?;
        let mixed = f32_buf(&gpu, act_rows * ne)?;
        let inject = f32_buf(&gpu, act_rows * hc_cfg.hc)?;
        let attn_out = f32_buf(&gpu, act_rows * ne)?;
        let moe_out = f32_buf(&gpu, act_rows * ne)?;
        let head_out = f32_buf(&gpu, act_rows * ne)?;
        let emb = f32_buf(&gpu, act_rows * ne)?;
        let logits = f32_buf(&gpu, sizing.max_batch * vocab)?;
        let expert_cache = if limits.mapped_expert_layers > 0 {
            let first = hp.n_layer - limits.mapped_expert_layers;
            let specs: Vec<LayerSpec> = layers[first..].iter().map(|l| LayerSpec::from_moe(&l.moe)).collect();
            // slots per mapped layer: from the free memory left now (every other allocation of open is done). The cache
            // constructor takes a fixed amount beyond its slot pools (streams, events, tables), measured at 87-103 MiB,
            // so the fit is checked after the allocation and retried with fewer slots when the margin is not left.
            let per_slot: usize = specs.iter().map(|sp| sp.bytes.iter().sum::<usize>()).sum();
            let margin = sizing.expert_margin_mib * crate::memplan::MIB;
            let mut slots = match sizing.expert_slots {
                Some(n) => n,
                None => crate::memplan::expert_slots_fit(gpu.mem_info().0, margin, per_slot, hp.n_expert),
            };
            // pair capacity of the cache calls: the largest prefill chunk through the cache (MOE_CHUNK_CACHED_MAX tokens)
            let max_pairs = sizing.max_batch.max(MOE_CHUNK_CACHED_MAX) * hp.n_expert_used;
            let mut attempt = 0;
            let cache = loop {
                let c = ExpertCache::new(&gpu, &specs, hp.n_expert, slots, max_pairs)?;
                let free = gpu.mem_info().0;
                if sizing.expert_slots.is_some() || free >= margin || slots == 1 || attempt == 3 {
                    break c;
                }
                c.free(&gpu)?;
                slots = slots.saturating_sub((margin - free).div_ceil(per_slot)).max(1);
                attempt += 1;
            };
            if slots == 0 {
                return Err("open: no device memory left for the expert cache".into());
            }
            eprintln!("load: expert cache {slots} slots per mapped layer ({} MiB), device free {} MiB", slots * per_slot >> 20,
                      gpu.mem_info().0 >> 20);
            (Some((cache, slots)))
        } else {
            None
        };
        let (expert_cache, expert_slots) = match expert_cache {
            Some((c, n)) => (Some(c), n),
            None => (None, 0),
        };
        Ok(Self {
            expert_cache,
            expert_slots,
            sizing,
            act_rows,
            routing_trace: None,
            res_a,
            res_b,
            mixed,
            inject,
            attn_out,
            moe_out,
            head_out,
            emb,
            logits,
            logits_host,
            emb_host,
            gpu,
            hp,
            limits,
            hc_cfg,
            lin_dims,
            layers,
            head,
            output,
            pool,
            fa_scratch,
            lin_scratch,
            hc_scratch,
            moe_scratch,
            ple,
            s,
            cpu,
            bat: None,
            ref_prof: None,
            ref_last: std::time::Instant::now(),
            pf_prof: None,
            moe_bs,
            moe_capture: None,
        })
    }

    /// Returns a sequence's KV pages to the pool and frees its linear-attention state (its device memory).
    /// The sequence must not be used afterwards.
    pub fn release_sequence(&mut self, mut seq: Sequence) -> Result<(), String> {
        seq.table.release_all(&mut self.pool);
        for st in seq.lin.drain(..).flatten() {
            st.free(&self.gpu)?;
        }
        Ok(())
    }

    pub fn new_sequence(&mut self) -> Result<Sequence, String> {
        let table = PageTable::new(self.limits.page_size)?;
        let mut lin = Vec::with_capacity(self.hp.n_layer);
        for il in 0..self.hp.n_layer {
            lin.push(if self.hp.recurrent[il] { Some(LinearStateGpu::zeros(&self.gpu, &self.s)?) } else { None });
        }
        let ple = self.ple.new_seq(&self.gpu)?;
        Ok(Sequence { table, lin, ple, pos: 0 })
    }

    /// Runs `tokens` (prefill when more than one, decode when one) and returns the logits of the last token.
    /// Kernels are queued on one stream; the only synchronisation is the final logits read.
    pub fn forward(&mut self, seq: &mut Sequence, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.run(seq, tokens, None)
    }

    /// Debug mode: also returns the residual [T, hc, n_embd] after every layer. Synchronises after each layer, so it is
    /// for verification only; the normal path never synchronises inside the forward call.
    pub fn forward_traced(&mut self, seq: &mut Sequence, tokens: &[u32]) -> Result<(Vec<f32>, Vec<Vec<f32>>), String> {
        let mut tr = Vec::new();
        let logits = self.run(seq, tokens, Some(&mut tr))?;
        Ok((logits, tr))
    }

    /// Measurement only: device rows [t, n_embd] at `out` as host f32 (syncs the prefill stream).
    pub fn bench_download(&self, out: CUdeviceptr, t: usize) -> Result<Vec<f32>, String> {
        let n = t * self.hp.n_embd;
        let mut host = vec![0u8; n * 4];
        self.gpu.d2h_async(host.as_mut_ptr(), out, n * 4, &self.s)?;
        self.s.sync()?;
        Ok(host.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Measurement only: copies `host` (f32) to device `dst` on the prefill stream and waits for it.
    pub fn bench_upload(&self, dst: CUdeviceptr, host: &[f32]) -> Result<(), String> {
        let bytes: Vec<u8> = host.iter().flat_map(|f| f.to_le_bytes()).collect();
        let mut pin = self.gpu.pinned(bytes.len())?;
        pin.as_mut_slice().copy_from_slice(&bytes);
        self.gpu.h2d_async(dst, pin.as_slice().as_ptr(), bytes.len(), &self.s)?;
        self.s.sync()
    }

    /// Measurement only: the prefill MoE of layer `il` over `t` rows (device x -> out, same chunking as `run`). Returns
    /// whether the layer is host-mapped, and the stage events (`start`, the stage names of `moe_b` per chunk, `end`).
    pub fn bench_moe_timed(&mut self, il: usize, t: usize, x: CUdeviceptr, out: CUdeviceptr)
                           -> Result<(bool, Vec<(&'static str, Event)>), String> {
        let layer = &self.layers[il];
        let mapped = !layer.moe.backing.is_empty();
        let cache = match self.expert_cache.as_mut() {
            Some(c) if mapped => Some((c, il + self.limits.mapped_expert_layers - self.hp.n_layer)),
            _ => None,
        };
        let mut marks: Vec<(&'static str, Event)> = Vec::new();
        let s = &self.s;
        let mut rec = |name: &'static str| {
            let e = Event::new().expect("event");
            e.record(s).expect("record");
            marks.push((name, e));
        };
        rec("start");
        prefill_moe_chunks(&self.gpu, &self.s, &layer.moe, &self.moe_bs, cache, x, out, t, &mut rec)?;
        rec("end");
        drop(rec);
        Ok((mapped, marks))
    }

    /// Measurement only: per chunk of `bench_moe_timed`'s pass, the per-expert pair counts [256] (host read at the end of
    /// each chunk, which syncs the stream). Same chunking and kernels as the timed pass.
    pub fn bench_moe_counts(&mut self, il: usize, t: usize, x: CUdeviceptr, out: CUdeviceptr)
                            -> Result<Vec<Vec<i32>>, String> {
        let layer = &self.layers[il];
        let mapped = !layer.moe.backing.is_empty();
        let cache = match self.expert_cache.as_mut() {
            Some(c) if mapped => Some((c, il + self.limits.mapped_expert_layers - self.hp.n_layer)),
            _ => None,
        };
        let mut all: Vec<Vec<i32>> = Vec::new();
        let (gpu, s, sc) = (&self.gpu, &self.s, &self.moe_bs);
        let mut rd = |name: &'static str| {
            if name == "combine" {
                all.push(moe_b::read_counts(gpu, sc, s).expect("counts"));
            }
        };
        prefill_moe_chunks(gpu, s, &layer.moe, sc, cache, x, out, t, &mut rd)?;
        drop(rd);
        Ok(all)
    }

    /// Stage timing of `run` with CUDA events (no host sync inside the call; the events are read after the final
    /// logits sync). Measurement only.
    pub fn set_prefill_profiling(&mut self, on: bool) {
        self.pf_prof = if on { Some(Vec::new()) } else { None };
    }

    /// Accumulated stage times of `run` (name, ms) since the last call, summed over layers; resets them.
    pub fn take_prefill_profile(&mut self) -> Vec<(&'static str, f32)> {
        let Some(marks) = self.pf_prof.as_mut().map(std::mem::take) else { return Vec::new() };
        let mut out: Vec<(&'static str, f32)> = Vec::new();
        for w in marks.windows(2) {
            let ms = w[1].1.elapsed_ms(&w[0].1).unwrap_or(0.0);
            match out.iter_mut().find(|(n, _)| *n == w[1].0) {
                Some(e) => e.1 += ms,
                None => out.push((w[1].0, ms)),
            }
        }
        out
    }

    fn run(&mut self, seq: &mut Sequence, tokens: &[u32], mut trace: Option<&mut Vec<Vec<f32>>>) -> Result<Vec<f32>, String> {
        let t = tokens.len();
        assert!(t >= 1 && t <= self.prefill_max(), "token count {t} out of range");
        let ne = self.hp.n_embd;
        let hcd = self.hc_cfg.dim();
        let hc_n = self.hc_cfg.hc;
        pf_mark(&mut self.pf_prof, &self.s, "start")?;

        // embedding rows (CPU lookup of quantized rows, the only host-side tensor data per call)
        {
            let host = self.emb_host.as_mut_slice();
            for (i, &tok) in tokens.iter().enumerate() {
                let row = self.cpu.row("token_embd.weight", tok as usize)?;
                for (c, v) in row.iter().enumerate() {
                    host[(i * ne + c) * 4..(i * ne + c) * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            self.gpu.h2d_async(self.emb.ptr, self.emb_host.as_slice().as_ptr(), t * ne * 4, &self.s)?;
        }
        pf_mark(&mut self.pf_prof, &self.s, "embed")?;
        // PLE rows: gathered on the CPU and copied on the PLE copy stream; the block runs at layer 1
        self.ple.stage(&self.gpu, &mut seq.ple, 0, tokens)?;

        hc::hc_init(&self.gpu, &self.hc_cfg, t, self.emb.ptr, self.res_a.ptr, &self.s)?;
        let mut cur = self.res_a.ptr;
        let mut nxt = self.res_b.ptr;

        // batched path for multi-token calls (projections as GEMMs, MoE through moe_b); single tokens and the routing
        // trace keep the per-token kernels
        let pf = t > 1 && self.routing_trace.is_none();
        // prefill: the attention mix of layer il+1 is fused into the MoE combine of layer il (hc_combine_mix), except
        // across the PLE insertion point at layer 1 (the PLE block changes `cur` before the mix)
        let mut mix_ready = false;
        for il in 0..self.hp.n_layer {
            if il == 1 {
                self.ple.wait_staged(0)?;
                self.ple.apply(&self.gpu, &mut seq.ple, 0, cur, &self.s)?;
                pf_mark(&mut self.pf_prof, &self.s, "ple")?;
            }
            let layer = &self.layers[il];
            // attention / linear attention
            if !mix_ready {
                hc::hc_mix(&self.gpu, &self.hc_cfg, &layer.hc_attn, &self.hc_scratch, t, cur,
                           self.mixed.ptr, self.inject.ptr, &self.s)?;
            }
            mix_ready = false;
            pf_mark(&mut self.pf_prof, &self.s, "hc_mix")?;
            match &layer.attn {
                Attn::Linear(w) => {
                    let st = seq.lin[il].as_mut().ok_or("missing linear state")?;
                    if pf {
                        prefill::linattn_block(&self.gpu, &self.s, &self.lin_dims, w, st, &self.lin_scratch,
                                               self.mixed.ptr, self.attn_out.ptr, t)?;
                    } else {
                        linattn::prefill(&self.gpu, &self.s, &self.lin_dims, w, st, &mut self.lin_scratch,
                                         self.mixed.ptr, self.attn_out.ptr, t)?;
                    }
                    pf_mark(&mut self.pf_prof, &self.s, "lin_attn")?;
                }
                Attn::Full(fa) => {
                    if pf {
                        prefill::fullattn_pf(&self.gpu, &self.s, fa, &mut self.pool, &mut seq.table, &mut self.fa_scratch,
                                             seq.pos, t, self.mixed.ptr, self.attn_out.ptr)?;
                    } else {
                        fa.forward(&self.gpu, &self.s, &mut self.pool, &mut seq.table, &mut self.fa_scratch,
                                   seq.pos, t, self.mixed.ptr, self.attn_out.ptr)?;
                    }
                    pf_mark(&mut self.pf_prof, &self.s, "full_attn")?;
                }
            }
            // attention combine, then the MoE input mix (one fused launch sequence on the prefill path)
            if pf {
                hc::hc_combine_mix(&self.gpu, &self.hc_cfg, &layer.hc_ffn, &self.hc_scratch, t, cur, self.attn_out.ptr,
                                   self.inject.ptr, nxt, self.mixed.ptr, &self.s)?;
            } else {
                hc::hc_combine(&self.gpu, &self.hc_cfg, t, cur, self.attn_out.ptr, self.inject.ptr, nxt, &self.s)?;
                hc::hc_mix(&self.gpu, &self.hc_cfg, &layer.hc_ffn, &self.hc_scratch, t, nxt,
                           self.mixed.ptr, self.inject.ptr, &self.s)?;
            }
            std::mem::swap(&mut cur, &mut nxt);
            pf_mark(&mut self.pf_prof, &self.s, "attn_combine")?;
            if pf {
                if self.moe_capture.is_some() {
                    self.s.sync()?;
                    let mut host = vec![0u8; t * ne * 4];
                    self.gpu.d2h_async(host.as_mut_ptr(), self.mixed.ptr, host.len(), &self.s)?;
                    self.s.sync()?;
                    let v: Vec<f32> = host.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    self.moe_capture.as_mut().unwrap().push(v);
                }
                // mapped layers: the expert cache, index ci (its layers are the trailing `mapped_expert_layers`)
                let cache = match self.expert_cache.as_mut() {
                    Some(c) if !layer.moe.backing.is_empty() => {
                        Some((c, il + self.limits.mapped_expert_layers - self.hp.n_layer))
                    }
                    _ => None,
                };
                prefill_moe_chunks(&self.gpu, &self.s, &layer.moe, &self.moe_bs, cache, self.mixed.ptr, self.moe_out.ptr,
                                   t, &mut |_| {})?;
            } else {
                match self.expert_cache.as_mut() {
                    Some(c) if t <= EXPERT_CACHE_MAX_T && !layer.moe.backing.is_empty() => {
                        let ci = il + self.limits.mapped_expert_layers - self.hp.n_layer;
                        moe_forward_cached(&self.gpu, &layer.moe, &self.moe_scratch, c, ci,
                                           self.mixed.ptr, self.moe_out.ptr, t, &self.s)?
                    }
                    _ => moe_forward(&self.gpu, &layer.moe, &self.moe_scratch, self.mixed.ptr, self.moe_out.ptr, t, &self.s)?,
                }
            }
            pf_mark(&mut self.pf_prof, &self.s, "moe")?;
            if self.routing_trace.is_some() {
                let nu = self.hp.n_expert_used;
                let mut host = vec![0u8; t * nu * 4];
                self.gpu.d2h_async(host.as_mut_ptr(), self.moe_scratch.ids.ptr, host.len(), &self.s)?;
                self.s.sync()?;
                let ids: Vec<i32> = host.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                if let Some(tr) = self.routing_trace.as_mut() {
                    if tr.len() <= il {
                        tr.resize(il + 1, Vec::new());
                    }
                    tr[il].push(ids);
                }
            }
            if pf && il + 1 < self.hp.n_layer && il + 1 != 1 {
                let next = &self.layers[il + 1];
                hc::hc_combine_mix(&self.gpu, &self.hc_cfg, &next.hc_attn, &self.hc_scratch, t, cur, self.moe_out.ptr,
                                   self.inject.ptr, nxt, self.mixed.ptr, &self.s)?;
                mix_ready = true;
            } else {
                hc::hc_combine(&self.gpu, &self.hc_cfg, t, cur, self.moe_out.ptr, self.inject.ptr, nxt, &self.s)?;
            }
            std::mem::swap(&mut cur, &mut nxt);
            pf_mark(&mut self.pf_prof, &self.s, "moe_combine")?;
            if let Some(tr) = trace.as_deref_mut() {
                self.s.sync()?;
                let mut host = vec![0u8; t * hcd * 4];
                self.gpu.d2h_async(host.as_mut_ptr(), cur, host.len(), &self.s)?;
                self.s.sync()?;
                tr.push(host.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
            }
        }

        // head: hc head for the last token, then output.weight (Q6_K) over the vocabulary
        let last = cur + ((t - 1) * hcd * 4) as u64;
        hc::hc_head(&self.gpu, &self.hc_cfg, &self.head, &self.hc_scratch, 1, last, self.head_out.ptr, &self.s)?;
        let kind = self.output.wkind().ok_or("output.weight has no GEMV kernel")?;
        gemv(&self.gpu, kind, self.output.ptr(), self.head_out.ptr, self.logits.ptr, self.hp.vocab, ne, &self.s)?;
        pf_mark(&mut self.pf_prof, &self.s, "head")?;
        self.gpu.d2h_async(self.logits_host.as_mut_slice().as_mut_ptr(), self.logits.ptr, self.hp.vocab * 4, &self.s)?;
        self.s.sync()?;
        let _ = hc_n;
        seq.pos += t;
        // one row only: the pinned buffer holds MAX_BATCH rows
        Ok(self.logits_host.as_slice()[..self.hp.vocab * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Batched decode: one new token for each of `seqs` (B = tokens.len() <= MAX_BATCH), in one pass over the layers.
    /// Stateless work (hyper-connection mixes, MoE with routing on the device, combines, head) runs once over the B rows,
    /// so the weights are read once per step; per-sequence state (KV pages, linear recurrent/conv state, PLE history)
    /// is used through each sequence's own tables. Returns the logits of every sequence.
    pub fn decode_batch(&mut self, seqs: &mut [&mut Sequence], tokens: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        let b = tokens.len();
        assert!(b >= 1 && b <= MAX_BATCH && b == seqs.len() && b <= self.sizing.max_batch && b <= self.act_rows, "batch {b} out of range");
        let ne = self.hp.n_embd;
        let hcd = self.hc_cfg.dim();
        let vocab = self.hp.vocab;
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
        hc::hc_init(&self.gpu, &self.hc_cfg, b, self.emb.ptr, self.res_a.ptr, &self.s)?;
        if self.ref_prof.is_some() {
            self.ref_last = std::time::Instant::now();
        }
        crate::forward_b::mark_sync(&mut self.ref_prof, &mut self.ref_last, &self.s, "prologue")?;
        let mut cur = self.res_a.ptr;
        let mut nxt = self.res_b.ptr;
        let row_hc = (hcd * 4) as u64;
        let row_e = (ne * 4) as u64;
        // PLE rows for every sequence: one gather and one H2D copy before the layers; applied at layer 1
        {
            let mut ples: Vec<&mut crate::ple::PleSeq> = seqs.iter_mut().map(|s| &mut s.ple).collect();
            self.ple.stage_many(&self.gpu, &mut ples, tokens)?;
        }
        for il in 0..self.hp.n_layer {
            if il == 1 {
                for i in 0..b {
                    self.ple.apply_rows(&self.gpu, &mut seqs[i].ple, 0, i, 1, cur + i as u64 * row_hc, &self.s)?;
                }
            }
            let layer = &self.layers[il];
            hc::hc_mix(&self.gpu, &self.hc_cfg, &layer.hc_attn, &self.hc_scratch, b, cur,
                       self.mixed.ptr, self.inject.ptr, &self.s)?;
            crate::forward_b::mark_sync(&mut self.ref_prof, &mut self.ref_last, &self.s, "hc_mix")?;
            for i in 0..b {
                let x = self.mixed.ptr + i as u64 * row_e;
                let y = self.attn_out.ptr + i as u64 * row_e;
                match &layer.attn {
                    Attn::Linear(w) => {
                        let st = seqs[i].lin[il].as_mut().ok_or("missing linear state")?;
                        linattn::decode(&self.gpu, &self.s, &self.lin_dims, w, st, &mut self.lin_scratch, x, y)?;
                    }
                    Attn::Full(fa) => {
                        let pos = seqs[i].pos;
                        fa.forward(&self.gpu, &self.s, &mut self.pool, &mut seqs[i].table, &mut self.fa_scratch,
                                   pos, 1, x, y)?;
                    }
                }
            }
            crate::forward_b::mark_sync(&mut self.ref_prof, &mut self.ref_last, &self.s, if matches!(layer.attn, Attn::Linear(_)) { "lin_attn" } else { "full_attn" })?;
            hc::hc_combine(&self.gpu, &self.hc_cfg, b, cur, self.attn_out.ptr, self.inject.ptr, nxt, &self.s)?;
            crate::forward_b::mark_sync(&mut self.ref_prof, &mut self.ref_last, &self.s, "attn_combine")?;
            std::mem::swap(&mut cur, &mut nxt);

            hc::hc_mix(&self.gpu, &self.hc_cfg, &layer.hc_ffn, &self.hc_scratch, b, cur,
                       self.mixed.ptr, self.inject.ptr, &self.s)?;
            crate::forward_b::mark_sync(&mut self.ref_prof, &mut self.ref_last, &self.s, "hc_mix")?;
            match self.expert_cache.as_mut() {
                Some(c) if b <= EXPERT_CACHE_MAX_T && !layer.moe.backing.is_empty() => {
                    let ci = il + self.limits.mapped_expert_layers - self.hp.n_layer;
                    moe_forward_cached(&self.gpu, &layer.moe, &self.moe_scratch, c, ci,
                                       self.mixed.ptr, self.moe_out.ptr, b, &self.s)?
                }
                _ => moe_forward(&self.gpu, &layer.moe, &self.moe_scratch, self.mixed.ptr, self.moe_out.ptr, b, &self.s)?,
            }
            crate::forward_b::mark_sync(&mut self.ref_prof, &mut self.ref_last, &self.s, "moe")?;
            hc::hc_combine(&self.gpu, &self.hc_cfg, b, cur, self.moe_out.ptr, self.inject.ptr, nxt, &self.s)?;
            crate::forward_b::mark_sync(&mut self.ref_prof, &mut self.ref_last, &self.s, "moe_combine")?;
            std::mem::swap(&mut cur, &mut nxt);
        }
        // head for every row, then one logits GEMV per row (the LM head reads its weights once per row here;
        // a batched head GEMM is a later step)
        hc::hc_head(&self.gpu, &self.hc_cfg, &self.head, &self.hc_scratch, b, cur, self.head_out.ptr, &self.s)?;
        let kind = self.output.wkind().ok_or("output.weight has no GEMV kernel")?;
        for i in 0..b {
            gemv(&self.gpu, kind, self.output.ptr(), self.head_out.ptr + i as u64 * row_e,
                 self.logits.ptr + (i * vocab * 4) as u64, vocab, ne, &self.s)?;
        }
        crate::forward_b::mark_sync(&mut self.ref_prof, &mut self.ref_last, &self.s, "head")?;
        self.gpu.d2h_async(self.logits_host.as_mut_slice().as_mut_ptr(), self.logits.ptr, b * vocab * 4, &self.s)?;
        self.s.sync()?;
        for sq in seqs.iter_mut() {
            sq.pos += 1;
        }
        let all = self.logits_host.as_slice();
        Ok((0..b)
            .map(|i| all[i * vocab * 4..(i + 1) * vocab * 4]
                .chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
            .collect())
    }

    /// Stage timing of `decode_batch` (every stage boundary syncs the stream). Measurement only.
    pub fn set_ref_profiling(&mut self, on: bool) {
        self.ref_prof = if on { Some(Vec::new()) } else { None };
        self.ref_last = std::time::Instant::now();
    }

    /// Accumulated stage times of `decode_batch` (name, ms) since the last call; resets them.
    pub fn take_ref_profile(&mut self) -> Vec<(&'static str, f64)> {
        self.ref_prof.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Largest prefill chunk (token rows per `forward` call).
    pub fn prefill_max(&self) -> usize {
        self.sizing.prefill_chunk.unwrap_or(self.limits.max_tokens)
    }

    pub fn vram_free_total(&self) -> (usize, usize) {
        self.gpu.mem_info()
    }
}
