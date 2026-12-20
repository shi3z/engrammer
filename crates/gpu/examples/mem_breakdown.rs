//! Device-memory breakdown of the batched engine on one RTX 3090 (cuMemGetInfo before and after each allocation class).
//!
//! Modes (run one GPU process at a time, under `flock $CLAUDE_JOB_DIR/tmp/gpu.lock`):
//! - `mirror`: loads the model with the same calls, in the same order, as `GpuModel::open`, and measures every
//!   allocation class in situ. Also measures prepare_batched's constructors for `--max-b`, one sequence's state and
//!   the expert cache for `--slots`.
//! - `open`: the real `GpuModel::open` + `prepare_batched(max_b)` + `--num-seq` sequences + `--steps` batched decode
//!   steps. Prints the device total and the greedy token ids (numerics check), and the B ladder point it reaches.
//! - `standalone`: expert cache (64/128/192 slots) and KV pool (16/64 pages) alone, no weights; each allocated, measured
//!   and freed.
//!
//! Sizes: `exact` = bytes requested by the allocation (from the tensor directory or the constructor arguments);
//! `measured` = device bytes taken from cuMemGetInfo around the call. CUDA rounds allocations, so measured can exceed
//! exact by a little. Pinned / mapped host memory is not device memory and reads ~0 here.
use std::path::PathBuf;
use std::process::Command;

use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_gguf::GgufFile;
use engrammer_gpu::expert_cache::{ExpertCache, LayerSpec};
use engrammer_gpu::forward::{GpuModel, Limits, MAX_BATCH};
use engrammer_gpu::fullattn::{self, FullAttnLayer, FullAttnScratch, KvPool};
use engrammer_gpu::fullattn_b::{BatchScratch, BatchTables};
use engrammer_gpu::hc::{self, HcScratch, HcWeights};
use engrammer_gpu::linattn::{LinearScratch, LinearStateGpu, LinearWeightsGpu};
use engrammer_gpu::linattn_b::LinearBatchScratch;
use engrammer_gpu::mem::upload_tensor;
use engrammer_gpu::memplan as mp;
use engrammer_gpu::moe::{MoeLayer, MoeScratch};
use engrammer_gpu::moe_b::MoeBScratch;
use engrammer_gpu::ple::PleGpu;
use engrammer_gpu::sample::Sampler;
use engrammer_model::full_attention::{compress_ratios, FullAttnConfig};
use engrammer_model::hparams::Hparams;
use engrammer_model::hyperconnection::HcConfig;

const GGUF_DIR_DEFAULT: &str = "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL";

struct Args {
    mode: String,
    mapped: usize,
    slots: usize,
    kv_pages: usize,
    max_b: usize,
    num_seq: usize,
    steps: usize,
    max_tokens: usize,
    page_size: usize,
    json: Option<PathBuf>,
}

fn parse_args() -> Args {
    let v: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: usize| -> usize {
        v.iter().position(|a| a == k).and_then(|i| v.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(d)
    };
    let mode = v.get(1).cloned().unwrap_or_else(|| "mirror".into());
    let json = v.iter().position(|a| a == "--json").and_then(|i| v.get(i + 1)).map(PathBuf::from);
    Args {
        mode,
        mapped: get("--mapped", 3),
        slots: get("--slots", 128),
        kv_pages: get("--kv-pages", 64),
        max_b: get("--max-b", 32),
        num_seq: get("--num-seq", 0),
        steps: get("--steps", 0),
        max_tokens: get("--max-tokens", 512),
        page_size: get("--page-size", 128),
        json,
    }
}

fn shards() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR").unwrap_or_else(|_| GGUF_DIR_DEFAULT.into());
    vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ]
}

/// Device memory in use on GPU 0 by all processes (nvidia-smi), MiB. Used only for the context row (before cuMemGetInfo
/// exists in this process).
fn smi_used_mib() -> Option<u64> {
    let out = Command::new("nvidia-smi").args(["--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

fn free(gpu: &Gpu) -> usize {
    gpu.mem_info().0
}

/// One measured row: class, what, device bytes from cuMemGetInfo (positive = allocated), exact bytes requested.
#[derive(Clone)]
struct Row {
    class: &'static str,
    what: String,
    measured: i64,
    exact: Option<usize>,
}

#[derive(Default)]
struct Report {
    rows: Vec<Row>,
}

impl Report {
    fn rec(&mut self, gpu: &Gpu, before: usize, class: &'static str, what: impl Into<String>, exact: Option<usize>) {
        let now = free(gpu);
        self.rows.push(Row { class, what: what.into(), measured: before as i64 - now as i64, exact });
    }
    /// Adds a row whose exact size is known but whose device delta is not separable (the caller gives the split).
    fn push(&mut self, class: &'static str, what: impl Into<String>, measured: i64, exact: Option<usize>) {
        self.rows.push(Row { class, what: what.into(), measured, exact });
    }
    fn class_sums(&self) -> Vec<(&'static str, i64, usize, usize)> {
        let mut out: Vec<(&'static str, i64, usize, usize)> = Vec::new();
        for r in &self.rows {
            let e = match out.iter_mut().find(|e| e.0 == r.class) {
                Some(e) => e,
                None => {
                    out.push((r.class, 0, 0, 0));
                    out.last_mut().unwrap()
                }
            };
            e.1 += r.measured;
            e.2 += r.exact.unwrap_or(0);
            e.3 += 1;
        }
        out
    }
    fn print(&self, title: &str) {
        println!("\n== {title}: per allocation (measured = cuMemGetInfo delta; exact = requested bytes) ==");
        for r in &self.rows {
            let ex = r.exact.map(|e| format!("{:>12} B", e)).unwrap_or_else(|| "           -  ".into());
            println!("  {:<22} {:<38} measured {:>12} B ({:>9.2} MiB)  exact {}", r.class, r.what, r.measured,
                     r.measured as f64 / mp::MIB as f64, ex);
        }
    }
    fn print_sums(&self) -> Vec<(&'static str, i64, usize)> {
        println!("\n== per class ==");
        let mut out = Vec::new();
        let mut tot = 0i64;
        for (c, m, e, n) in self.class_sums() {
            println!("  {:<26} rows {:>3}  measured {:>14} B = {:>9.2} MiB = {:>7.3} GiB   exact {:>14} B",
                     c, n, m, m as f64 / mp::MIB as f64, m as f64 / (1u64 << 30) as f64, e);
            tot += m;
            out.push((c, m, e));
        }
        println!("  {:<26} {:>14} B = {:>9.2} MiB = {:>7.3} GiB", "TOTAL (all rows)", tot,
                 tot as f64 / mp::MIB as f64, tot as f64 / (1u64 << 30) as f64);
        out
    }
}

fn expert_tensor_bytes(g: &GgufFile, layer: usize) -> (usize, usize, usize) {
    let n = |s: &str| g.tensors.get(&format!("blk.{layer}.{s}.weight")).map(|t| t.n_bytes as usize).unwrap_or(0);
    (n("ffn_gate_exps"), n("ffn_up_exps"), n("ffn_down_exps"))
}

fn standalone(a: &Args) {
    let sh = mp::Shape::qwen4_35b_a3b();
    let gpu = Gpu::open(0).expect("gpu");
    let g = GgufFile::open(&shards()).expect("gguf");
    let n = a.mapped;
    let first = sh.n_layer - n;
    // per-expert bytes of the mapped layers (from the tensor directory: exact)
    let mut specs = Vec::new();
    let mut per_expert_exact = Vec::new();
    for il in first..sh.n_layer {
        let (gt, ut, dt) = expert_tensor_bytes(&g, il);
        let (gb, ub, db) = (gt / mp::N_EXPERT, ut / mp::N_EXPERT, dt / mp::N_EXPERT);
        per_expert_exact.push(mp::expert_bytes(gb, ub, db));
        specs.push(LayerSpec { host: [0, 0, 0], bytes: [gb, ub, db] });
    }
    let mut rep = Report::default();
    let m0 = smi_used_mib();
    println!("context: nvidia-smi used before/after Gpu::open is measured in mirror/open; here free = {} MiB", free(&gpu) >> 20);
    println!("per-expert bytes (mapped layers {first}..{}): {:?}", sh.n_layer, per_expert_exact);
    for &slots in &[64usize, 128, 192] {
        let b = free(&gpu);
        let c = ExpertCache::new(&gpu, &specs, mp::N_EXPERT, slots, MAX_BATCH * mp::N_USED).expect("cache");
        rep.rec(&gpu, b, "expert_cache", format!("slots={slots} layers={n}"),
                Some(mp::expert_cache_bytes(n, slots, per_expert_exact.iter().sum::<usize>() / n)));
        println!("  cache slots {slots}: vram_bytes() = {} B", c.vram_bytes());
        c.free(&gpu).expect("free cache");
    }
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let ratios = compress_ratios(&g).expect("ratios");
    let base = FullAttnConfig::from_hparams(&hp, ratios[3]);
    for &pages in &[16usize, 64] {
        let kvcfg = fullattn::kv_config(&base, a.page_size, sh.n_full).expect("kv cfg");
        let b = free(&gpu);
        let p = KvPool::new(&gpu, kvcfg, pages).expect("pool");
        rep.rec(&gpu, b, "kv_pool", format!("pages={pages} page={}", a.page_size), Some(mp::kv_pool_bytes(&sh, a.page_size, pages)));
        println!("  KV pool {pages} pages: page_bytes {} (formula {})", kvcfg.page_bytes(), mp::kv_page_bytes(&sh, a.page_size));
        p.free(&gpu).expect("free pool");
    }
    for &b_seq in &[1usize, 2] {
        let b = free(&gpu);
        let mut v: Vec<LinearStateGpu> = Vec::new();
        let s: Stream = gpu.stream().expect("stream");
        for _ in 0..sh.n_linear {
            v.push(LinearStateGpu::zeros(&gpu, &s).expect("zeros"));
        }
        s.sync().unwrap();
        rep.rec(&gpu, b, "linear_state_per_seq", format!("sequences={b_seq} (x{} layers)", sh.n_linear), Some(b_seq * mp::linear_state_per_seq(&sh)));
        for st in v {
            st.free(&gpu).expect("free state");
        }
        let _ = b_seq;
        break; // one sequence; the second is the same allocation (checked in mirror)
    }
    rep.print("standalone");
    let _ = rep.print_sums();
    let _ = m0;
}

fn mirror(a: &Args) {
    let sh = mp::Shape::qwen4_35b_a3b();
    let s_ctx = smi_used_mib();
    let gpu = Gpu::open(0).expect("gpu");
    let s_ctx2 = smi_used_mib();
    let mut rep = Report::default();
    let ctx_mib = match (s_ctx, s_ctx2) {
        (Some(x), Some(y)) => Some(y as i64 - x as i64),
        _ => None,
    };
    rep.push("cuda_context+modules", "Gpu::open (context, kernel modules) [nvidia-smi]", ctx_mib.unwrap_or(0) * mp::MIB as i64, None);
    println!("context row from nvidia-smi: before {:?} MiB, after {:?} MiB", s_ctx, s_ctx2);

    let mut g = GgufFile::open(&shards()).expect("gguf");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let hc_cfg = HcConfig::from_hparams(&hp);
    let ratios = compress_ratios(&g).expect("ratios");
    let s = gpu.stream().expect("stream");
    let max_t = a.max_tokens;
    let ne = hp.n_embd;
    let hcd = hc_cfg.dim();
    let vocab = hp.vocab;
    let n_layer = hp.n_layer;
    let first_mapped = n_layer - a.mapped;

    struct Ly {
        hc_attn: HcWeights,
        hc_ffn: HcWeights,
        lin: Option<LinearWeightsGpu>,
        full: Option<FullAttnLayer>,
        moe: MoeLayer,
    }
    let mut layers: Vec<Ly> = Vec::with_capacity(n_layer);
    let mut kv_layer = 0usize;
    let mut kv_cfg: Option<FullAttnConfig> = None;
    let mut host_keep = Vec::new(); // pinned / mapped buffers that must outlive their users
    let mut expert_exact = 0usize;
    let mut expert_host_exact = 0usize;
    for il in 0..n_layer {
        let b = free(&gpu);
        let hc_attn = hc::load_mix(&gpu, &mut g, &hc_cfg, &format!("blk.{il}.hc_attn")).expect("hc");
        rep.rec(&gpu, b, "resident_nonexpert", format!("blk.{il}.hc_attn"), None);
        let b = free(&gpu);
        let hc_ffn = hc::load_mix(&gpu, &mut g, &hc_cfg, &format!("blk.{il}.hc_ffn")).expect("hc");
        rep.rec(&gpu, b, "resident_nonexpert", format!("blk.{il}.hc_ffn"), None);
        let (mut lin, mut full) = (None, None);
        let b = free(&gpu);
        if hp.recurrent[il] {
            lin = Some(LinearWeightsGpu::upload(&gpu, &mut g, il).expect("lin"));
            rep.rec(&gpu, b, "resident_nonexpert", format!("blk.{il}.linattn"), None);
        } else {
            let cfg = FullAttnConfig::from_hparams(&hp, ratios[il]);
            if kv_cfg.is_none() {
                kv_cfg = Some(cfg.clone());
            }
            full = Some(FullAttnLayer::load(&gpu, &mut g, il, cfg, kv_layer).expect("full"));
            kv_layer += 1;
            rep.rec(&gpu, b, "resident_nonexpert", format!("blk.{il}.fullattn"), None);
        }
        let mapped = il >= first_mapped;
        let (gb, ub, db) = expert_tensor_bytes(&g, il);
        let b = free(&gpu);
        let moe = MoeLayer::load_with(&gpu, &mut g, il, &hp, mapped).expect("moe");
        let call_exact = gb + ub + db;
        let total = b as i64 - free(&gpu) as i64;
        if mapped {
            expert_host_exact += call_exact;
            // mapped: expert bytes are host memory; the device delta is the non-expert part only
            rep.push("resident_nonexpert", format!("blk.{il}.moe (router, shared; experts host)"), total, None);
            rep.push("host_mapped_experts", format!("blk.{il}.ffn_*_exps (pinned host, not device)"), 0, Some(call_exact));
        } else {
            expert_exact += call_exact;
            // resident: the three expert tensors and the router/shared tensors in one call; the split is exact bytes
            rep.push("routed_experts_resident", format!("blk.{il}.ffn_*_exps (derived split)"), call_exact as i64, Some(call_exact));
            rep.push("resident_nonexpert", format!("blk.{il}.moe router+shared (derived)"), total - call_exact as i64, None);
        }
        layers.push(Ly { hc_attn, hc_ffn, lin, full, moe });
        if il % 8 == 7 {
            eprintln!("layer {il} done, free {} MiB", free(&gpu) >> 20);
        }
    }
    let nonexp_hint = layers.len();
    let _ = nonexp_hint;

    // head, output
    let b = free(&gpu);
    let head = hc::load_head(&gpu, &mut g, &hc_cfg).expect("head");
    rep.rec(&gpu, b, "resident_nonexpert", "hc head", None);
    let b = free(&gpu);
    let output = upload_tensor(&gpu, &mut g, "output.weight").expect("output");
    rep.rec(&gpu, b, "resident_nonexpert", "output.weight (LM head)", Some(output.bytes()));
    let _ = (&head, &output);

    // KV pool (serve config: pages x page_size)
    let base = kv_cfg.clone().expect("full layer");
    let kvcfg = fullattn::kv_config(&base, a.page_size, sh.n_full).expect("kvcfg");
    let b = free(&gpu);
    let pool = KvPool::new(&gpu, kvcfg, a.kv_pages).expect("pool");
    rep.rec(&gpu, b, "kv_pool", format!("{} pages x {} positions", a.kv_pages, a.page_size), Some(mp::kv_pool_bytes(&sh, a.page_size, a.kv_pages)));

    // PLE (device weights and staging), prefill-sized scratch, activations, logits
    let b = free(&gpu);
    let ple = PleGpu::new(&gpu, &mut g, &hp, max_t).expect("ple");
    rep.rec(&gpu, b, "ple_device", "PleGpu::new (key, value, norms, staging, scratch)", None);
    let fa_cfg = FullAttnConfig::from_hparams(&hp, 4);
    let b = free(&gpu);
    let fa_scratch = FullAttnScratch::new(&gpu, &fa_cfg, a.page_size, max_t, a.page_size * a.kv_pages).expect("fa scratch");
    rep.rec(&gpu, b, "prefill_scratch", "FullAttnScratch (max_t rows)", None);
    let b = free(&gpu);
    let lin_scratch = LinearScratch::new(&gpu, max_t).expect("lin scratch");
    rep.rec(&gpu, b, "prefill_scratch", "LinearScratch (max_t rows)", None);
    let b = free(&gpu);
    let hc_scratch = HcScratch::new(&gpu, &hc_cfg, max_t).expect("hc scratch");
    rep.rec(&gpu, b, "prefill_scratch", "HcScratch (max_t rows)", None);
    let b = free(&gpu);
    let moe_scratch = MoeScratch::new(&gpu, &layers[0].moe, max_t).expect("moe scratch");
    rep.rec(&gpu, b, "prefill_scratch", "MoeScratch (max_t rows)", None);
    let pre = mp::prefill_scratch(&sh, max_t, a.page_size * a.kv_pages, fa_cfg.kpool.max(1));
    println!("prefill scratch formula: activations {} B, hc {} B, linear {} B, full {} B, moe {} B (total {} B)",
             pre.activations, pre.hc, pre.linear, pre.full_attn, pre.moe, pre.total());
    let b = free(&gpu);
    let mut act = Vec::new();
    for sz in [hcd, hcd, ne, sh.hc, ne, ne, ne, ne] {
        act.push(gpu.alloc(max_t.max(1) * sz * 4).expect("act"));
    }
    rep.rec(&gpu, b, "activations", "res_a, res_b, mixed, inject, attn_out, moe_out, head_out, emb (max_t)",
            Some(max_t * (2 * hcd + sh.hc + 5 * ne) * 4));
    let b = free(&gpu);
    let logits = gpu.alloc(MAX_BATCH * vocab * 4).expect("logits");
    rep.rec(&gpu, b, "activations", "logits (MAX_BATCH x vocab f32)", Some(MAX_BATCH * vocab * 4));
    let _ = (&act, &logits);
    let b = free(&gpu);
    host_keep.push(gpu.pinned(MAX_BATCH * vocab * 4).expect("pinned logits"));
    rep.rec(&gpu, b, "host_pinned", "logits_host (pinned)", None);

    // expert cache for the mapped layers
    let specs: Vec<LayerSpec> = layers[first_mapped..].iter().map(|l| LayerSpec::from_moe(&l.moe)).collect();
    let b = free(&gpu);
    let cache = ExpertCache::new(&gpu, &specs, mp::N_EXPERT, a.slots, MAX_BATCH * mp::N_USED).expect("cache");
    rep.rec(&gpu, b, "expert_cache", format!("{} layers x {} slots (pools + tables)", a.mapped, a.slots), Some(cache.vram_bytes()));
    let bytes_per_slot: usize = specs.iter().map(|sp| sp.expert_bytes()).sum::<usize>() / specs.len();
    println!("expert cache: bytes per slot (one expert, one layer) avg {} B; per-layer {:?}", bytes_per_slot,
             specs.iter().map(|sp| sp.expert_bytes()).collect::<Vec<_>>());

    // per-sequence state (one sequence): recurrent + conv per linear layer, PLE history
    let b = free(&gpu);
    let mut lin_states = Vec::new();
    for il in 0..n_layer {
        if hp.recurrent[il] {
            lin_states.push(LinearStateGpu::zeros(&gpu, &s).expect("zeros"));
        }
    }
    s.sync().unwrap();
    rep.rec(&gpu, b, "linear_state_per_seq", format!("1 sequence: {} linear layers (2 MiB + 96 KiB each)", lin_states.len()),
            Some(mp::linear_state_per_seq(&sh)));
    let b = free(&gpu);
    let ple_seq = ple.new_seq(&gpu).expect("ple seq");
    rep.rec(&gpu, b, "linear_state_per_seq", "PLE history of 1 sequence", Some(mp::ple_hist_per_seq(ple.kernel, ple.dilation, ple.hd)));
    let _ = ple_seq;

    // batched step scratch for max_b
    let max_b = a.max_b;
    let max_len = a.page_size * a.kv_pages;
    let b = free(&gpu);
    let tables = BatchTables::new(&gpu, max_b, a.kv_pages, a.page_size).expect("tables");
    rep.rec(&gpu, b, "batched_scratch", format!("BatchTables (B={max_b})"), Some(max_b * 4 + max_b * a.kv_pages * 4));
    let b = free(&gpu);
    let bsc = BatchScratch::new(&gpu, &fa_cfg, max_b, max_len).expect("bsc");
    rep.rec(&gpu, b, "batched_scratch", format!("BatchScratch (B={max_b}, max_len={max_len})"), None);
    let b = free(&gpu);
    let lbs = LinearBatchScratch::new(&gpu, max_b).expect("lbs");
    rep.rec(&gpu, b, "batched_scratch", format!("LinearBatchScratch (B={max_b})"), None);
    let b = free(&gpu);
    let mbs = MoeBScratch::new(&gpu, &layers[0].moe, max_b).expect("mbs");
    rep.rec(&gpu, b, "batched_scratch", format!("MoeBScratch (B={max_b})"), None);
    // buffers allocated inside GpuModel::prepare_batched (private): same sizes replicated
    let b = free(&gpu);
    let priv_bufs = [
        gpu.alloc(max_b * 12288 * 4).expect("qkvz"),
        gpu.alloc(max_b * 64 * 4).expect("ba"),
        gpu.alloc(max_b * hc_cfg.dim() * 4).expect("hcs xn"),
        gpu.alloc(max_b * (hc_cfg.low_rank + hc_cfg.hc) * 4).expect("hcs li"),
        gpu.alloc(max_b * hc_cfg.low_rank * 4).expect("hcs lo"),
        gpu.alloc(max_b * hc_cfg.dim() * 4).expect("hcs gate"),
        gpu.alloc(sh.n_linear * 2 * max_b * 8).expect("ptr tables"),
    ];
    rep.rec(&gpu, b, "batched_scratch", "qkvz, ba, HcRowsScratch, ptr tables (private in forward_b.rs)", None);
    let b = free(&gpu);
    let samp = Sampler::new(&gpu, max_b).expect("sampler");
    rep.rec(&gpu, b, "sampling", format!("Sampler cv/ci/flag (B={max_b}, TOPK 64)"), Some(max_b * (2 * mp::TOPK + 1) * 4));
    let b = free(&gpu);
    let rng_ids = [gpu.alloc(max_b * 8).expect("rng"), gpu.alloc(max_b * 4).expect("ids")];
    rep.rec(&gpu, b, "sampling", "rng states + token ids", Some(max_b * 12));
    host_keep.push(gpu.pinned(max_b * 4).expect("ids host"));
    let _ = (&priv_bufs, &rng_ids, &tables, &bsc, &lbs, &mbs, &samp, &pool, &cache, &hc_scratch, &lin_scratch, &fa_scratch, &moe_scratch, &lin_states);

    let _ = (expert_exact, expert_host_exact, &host_keep);
    rep.print("mirror of GpuModel::open + prepare_batched");
    let sums = rep.print_sums();
    let total: i64 = sums.iter().map(|x| x.1).sum();
    let p = mp::Shape::qwen4_35b_a3b();
    let pre_hint = mp::prefill_scratch(&p, max_t, max_len, fa_cfg.kpool.max(1));
    println!("\nanalytic: prefill scratch {:.2} MiB, batched per row {} B (x{max_b} = {:.2} MiB), kv page {} B, linear/seq {} B",
             pre_hint.total() as f64 / mp::MIB as f64, mp::batched_per_row(&p, a.kv_pages),
             (mp::batched_per_row(&p, a.kv_pages) * max_b) as f64 / mp::MIB as f64, mp::kv_page_bytes(&p, a.page_size),
             mp::linear_state_per_seq(&p));
    println!("TOTAL device bytes of the mirror (all rows): {total} B = {:.3} GiB", total as f64 / (1u64 << 30) as f64);
    println!("free after mirror: {:.3} GiB of {:.3} GiB", free(&gpu) as f64 / (1u64 << 30) as f64,
             gpu.mem_info().1 as f64 / (1u64 << 30) as f64);
    if let Some(p) = &a.json {
        let rows: Vec<String> = rep.rows.iter().map(|r| format!("{{\"class\":\"{}\",\"what\":\"{}\",\"measured_bytes\":{},\"exact_bytes\":{}}}",
            r.class, r.what.replace('"', "'"), r.measured, r.exact.map(|e| e.to_string()).unwrap_or("null".into()))).collect();
        let cls: Vec<String> = sums.iter().map(|(c, m, e)| format!("\"{c}\":{{\"measured_bytes\":{m},\"exact_bytes\":{e}}}")).collect();
        std::fs::write(p, format!("{{\"mode\":\"mirror\",\"mapped\":{},\"slots\":{},\"kv_pages\":{},\"max_b\":{},\"max_tokens\":{},\"page_size\":{},\"classes\":{{{}}},\"rows\":[{}],\"total_measured_bytes\":{total}}}\n",
            a.mapped, a.slots, a.kv_pages, a.max_b, a.max_tokens, a.page_size, cls.join(","), rows.join(","))).expect("json");
    }
    let _ = (layers.len(), vocab);
}

impl Report {
}

fn open_mode(a: &Args) {
    let limits = Limits { max_tokens: a.max_tokens, page_size: a.page_size, kv_pages: a.kv_pages, mapped_expert_layers: a.mapped };
    let u0 = smi_used_mib();
    let mut m = GpuModel::open(&shards(), 0, limits).expect("open");
    let u1 = smi_used_mib();
    let (f1, tot) = m.vram_free_total();
    println!("GpuModel::open: nvidia-smi used {:?} -> {:?} MiB (delta {:?}); cuMemGetInfo free {:.3} GiB of {:.3} GiB",
             u0, u1, u1.zip(u0).map(|(x, y)| x as i64 - y as i64), f1 as f64 / (1u64 << 30) as f64, tot as f64 / (1u64 << 30) as f64);
    let gpu_free = |m: &GpuModel| m.vram_free_total().0;
    let f_a = gpu_free(&m);
    m.prepare_batched(a.max_b).expect("prepare_batched");
    let f_b = gpu_free(&m);
    println!("prepare_batched({}): {} B ({:.2} MiB) of device memory", a.max_b, f_a as i64 - f_b as i64, (f_a as f64 - f_b as f64) / mp::MIB as f64);
    let n = a.num_seq.max(1);
    let mut seqs = Vec::new();
    let mut toks: Vec<u32> = Vec::new();
    for i in 0..n {
        let f = gpu_free(&m);
        let mut sq = m.new_sequence().expect("new_sequence");
        let prompt: Vec<u32> = vec![760 + i as u32, 6511, 314];
        let logits = m.forward(&mut sq, &prompt).expect("prefill");
        let am = logits.iter().enumerate().max_by(|p, q| p.1.partial_cmp(q.1).unwrap()).unwrap().0 as u32;
        toks.push(am);
        let fa = gpu_free(&m);
        if i < 2 || i + 1 == n {
            println!("sequence {i}: new_sequence + prefill of 3 tokens (KV page 1 + linear state): {} B ({:.2} MiB)", f as i64 - fa as i64, (f as f64 - fa as f64) / mp::MIB as f64);
        }
        seqs.push(sq);
    }
    let mut ids_log: Vec<Vec<u32>> = Vec::new();
    let mut last = toks.clone();
    let before_steps = gpu_free(&m);
    for step in 0..a.steps {
        let mut refs: Vec<&mut _> = seqs.iter_mut().collect();
        let ids = match m.decode_step_batched(&mut refs, &last, None) {
            Ok(v) => v,
            Err(e) => {
                println!("decode step {step} with B={n} FAILED: {e}");
                break;
            }
        };
        if step == 0 {
            println!("first batched step (B={n}): device delta {} B (lazy kernel-module loads and step buffers)", gpu_free(&m) as i64 - before_steps as i64);
        }
        ids_log.push(ids.clone());
        last = ids;
    }
    let (f_end, _) = m.vram_free_total();
    println!("\nB={n} sequences, prepare_batched({}), {} decode steps: free {:.3} GiB, device used by engine+context {:.3} GiB",
             a.max_b, a.steps, f_end as f64 / (1u64 << 30) as f64, (tot - f_end) as f64 / (1u64 << 30) as f64);
    println!("first prompt tokens (greedy after prefill): {:?}", toks);
    for (i, ids) in ids_log.iter().enumerate() {
        println!("step {i} ids: {:?}", ids);
    }
    for sq in seqs {
        m.release_sequence(sq).expect("release");
    }
}

fn main() {
    let a = parse_args();
    match a.mode.as_str() {
        "mirror" => mirror(&a),
        "open" => open_mode(&a),
        "standalone" => standalone(&a),
        other => panic!("unknown mode {other}"),
    }
}
