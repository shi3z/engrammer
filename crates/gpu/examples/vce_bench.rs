//! Virtual Context Engine benchmark: (1) capacity per token and per 128K sequence from the page layout, (2) restore
//! latency for 1, 8 and 64 pages of 128 tokens and the compute stall of a forward that is not preceded by a prefetch,
//! (3) restore traffic of 8 sequences whose GPU pool holds half of their pages, round-robin and 80/20 schedules, with
//! page-level LRU and sequence-level LRU demotion (`SeqLruPolicy`). The N-gram prefetch experiment is on hold.
//!
//! Layers 3 and 7 (both QSA, kpool 4) run for real on every decode and prefill step. All timings are CUDA events on the
//! GPU. Run alone on the GPU: flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example vce_bench
use std::path::PathBuf;
use std::time::Instant;

use engrammer_backend_cuda::runtime::{Event, Gpu, PinnedBuf, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::fullattn::{kv_config, FullAttnLayer};
use engrammer_gpu::vce::{EvictPolicy, Loc, LruPolicy, SeqId, SeqLruPolicy, Vce, VceConfig, VceStats};
use engrammer_model::full_attention::paged_kv::PagedKvConfig;
use engrammer_model::full_attention::FullAttnConfig;
use engrammer_model::hparams::Hparams;

const KPOOL: usize = 4;
const MAX_TOKENS: usize = 64;
const REPEAT: usize = 5;
const MIB: f64 = 1048576.0;
const GIB: f64 = 1073741824.0;

// linattn::LinearStateGpu sizes (per sequence, per linear layer): recurrent [32][128][128] f32, conv [8192][3] f32
const LIN_STATE_BYTES: usize = 32 * 128 * 128 * 4 + 8192 * 3 * 4;

fn model_parts() -> [PathBuf; 2] {
    let d = std::env::var_os("ENGRAMMER_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
    });
    [d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")]
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn f32s(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0).collect()
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct Env {
    gpu: Gpu,
    s: Stream,
    parts: [PathBuf; 2],
    hp: Hparams,
}

impl Env {
    fn new() -> Self {
        let parts = model_parts();
        let g = GgufFile::open(&parts[..]).expect("open GGUF");
        let hp = Hparams::from_gguf(&g).expect("hparams");
        let gpu = Gpu::open(0).expect("open GPU");
        let s = gpu.stream().unwrap();
        Self { gpu, s, parts, hp }
    }
    fn open(&self) -> GgufFile {
        GgufFile::open(&self.parts[..]).expect("open GGUF")
    }
    fn cfg(&self) -> FullAttnConfig {
        FullAttnConfig::from_hparams(&self.hp, KPOOL)
    }
    fn n_full(&self) -> usize {
        self.hp.recurrent.iter().take(self.hp.n_layer).filter(|r| !**r).count()
    }
    fn n_linear(&self) -> usize {
        self.hp.recurrent.iter().take(self.hp.n_layer).filter(|r| **r).count()
    }
    fn kv(&self, ps: usize) -> PagedKvConfig {
        kv_config(&self.cfg(), ps, self.n_full()).unwrap()
    }
    fn layers(&self) -> (FullAttnLayer, FullAttnLayer) {
        let l3 = FullAttnLayer::load(&self.gpu, &mut self.open(), 3, self.cfg(), 0).expect("layer 3");
        let l7 = FullAttnLayer::load(&self.gpu, &mut self.open(), 7, self.cfg(), 1).expect("layer 7");
        (l3, l7)
    }
    /// Device buffer of `n` random floats (pinned staging, synchronised once).
    fn rand_dev(&self, n: usize, seed: u64) -> DeviceBuf {
        let vals = Rng(seed).f32s(n);
        let dev = self.gpu.alloc(n * 4).unwrap();
        let mut h: PinnedBuf = self.gpu.pinned(n * 4).unwrap();
        for (d, v) in h.as_mut_slice().chunks_exact_mut(4).zip(&vals) {
            d.copy_from_slice(&v.to_le_bytes());
        }
        self.gpu.h2d_async(dev.ptr, h.as_slice().as_ptr(), n * 4, &self.s).unwrap();
        self.s.sync().unwrap();
        dev
    }
}

/// One decode (or prefill chunk) of `t` tokens at `start` through layers 3 and 7.
#[allow(clippy::too_many_arguments)]
fn step(env: &Env, v: &mut Vce, id: SeqId, l3: &FullAttnLayer, l7: &FullAttnLayer, start: usize, t: usize,
        x: &DeviceBuf, y3: &DeviceBuf, y7: &DeviceBuf, pol: &mut dyn EvictPolicy) {
    v.forward(&env.s, id, l3, start, t, x.ptr, y3.ptr, pol).unwrap();
    v.forward(&env.s, id, l7, start, t, y3.ptr, y7.ptr, pol).unwrap();
}

fn capacity(env: &Env) {
    let kv = env.kv(16);
    let n_layers = kv.n_layers;
    let per_layer_tok = kv.slot_floats() * 4;
    let per_tok = per_layer_tok * n_layers;
    let kv_tok = 2 * kv.kv_dim() * 4 * n_layers;
    let idx_tok = 2 * kv.idx_dim * 4 * n_layers;
    let ctx = 128 * 1024;
    let seq_kv = per_tok * ctx;
    let seq_lin = env.n_linear() * LIN_STATE_BYTES;
    let seq_total = seq_kv + seq_lin;
    println!("1. capacity (f32 pages as in fullattn::KvPool; {} full-attention layers, {} linear layers)", n_layers, env.n_linear());
    println!("   per token per full layer: slot {} B = K {} + V {} + indexer raw {} + indexer pooled {}",
             per_layer_tok, kv.kv_dim() * 4, kv.kv_dim() * 4, kv.idx_dim * 4, kv.idx_dim * 4);
    println!("   per token, all full layers: {} B (KV {} B + indexer {} B; the pooled key is stored in every slot)", per_tok, kv_tok, idx_tok);
    println!("   page bytes: PS 16 = {} B, PS 128 = {} B", env.kv(16).page_bytes(), env.kv(128).page_bytes());
    println!("   128K context per sequence: {} tokens, KV {:.3} GiB = {} B, {} pages of 16 or {} pages of 128", ctx, seq_kv as f64 / GIB, seq_kv,
             ctx / 16, ctx / 128);
    println!("   linear-attention state per sequence (not in pages): {} B = {:.1} MiB", seq_lin, seq_lin as f64 / MIB);
    println!("   sequences at 128K that fit a pool of: ");
    for g in [4.0f64, 8.0, 12.0, 16.0] {
        let pool = g * GIB;
        println!("     {g:>4.0} GiB -> {} sequences (KV pages only: {})", (pool / seq_total as f64) as usize, (pool / seq_kv as f64) as usize);
    }
}

fn latency(env: &Env, l3: &FullAttnLayer, l7: &FullAttnLayer) {
    let ps = 128;
    let s = &env.s;
    let ne = env.hp.n_embd;
    let x = env.rand_dev(MAX_TOKENS * ne, 7);
    let y3 = env.gpu.alloc(MAX_TOKENS * ne * 4).unwrap();
    let y7 = env.gpu.alloc(MAX_TOKENS * ne * 4).unwrap();
    let mut pol = LruPolicy;
    println!("2. restore latency, pages of {} tokens ({} bytes each, all full-attention layers)", ps, env.kv(ps).page_bytes());
    for &n in &[1usize, 8, 64] {
        let kv = env.kv(ps);
        let max_ctx = (n + 1) * ps;
        let mut v = Vce::new(&env.gpu, VceConfig {
            kv,
            gpu_pages: n + 1,
            host_budget_bytes: n * kv.page_bytes(),
            attn: env.cfg(),
            max_tokens: MAX_TOKENS,
            max_ctx,
        })
        .unwrap();
        let id = v.new_seq();
        v.reserve(s, id, max_ctx, &mut pol).unwrap();
        v.checkpoint(s).unwrap();
        v.enable_timeline();
        let len = v.len(id);

        // resident forward (baseline of the compute time)
        let mut base = Vec::new();
        for _ in 0..REPEAT {
            let (t0, t1) = (Event::new().unwrap(), Event::new().unwrap());
            t0.record(s).unwrap();
            step(env, &mut v, id, l3, l7, len - 1, 1, &x, &y3, &y7, &mut pol);
            t1.record(s).unwrap();
            v.checkpoint(s).unwrap();
            base.push(t1.elapsed_ms(&t0).unwrap() as f64);
        }
        let base_ms = median(&mut base);

        let (mut lat, mut issue, mut stall) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..REPEAT {
            // pages 0..n to host; the tail page stays resident
            for lp in 0..n {
                v.evict_page(s, id, lp).unwrap();
            }
            v.checkpoint(s).unwrap();
            let targets: Vec<u32> = v.free_gpu_pages().into_iter().take(n).collect();
            let k0 = v.timeline().len();
            let t_issue = Instant::now();
            v.restore_seq_to(id, &targets).unwrap();
            issue.push(t_issue.elapsed().as_secs_f64() * 1e6);
            // no prefetch: the forward is queued right behind the restore and waits on the ready events
            let (t0, t1) = (Event::new().unwrap(), Event::new().unwrap());
            t0.record(s).unwrap();
            step(env, &mut v, id, l3, l7, len - 1, 1, &x, &y3, &y7, &mut pol);
            t1.record(s).unwrap();
            v.checkpoint(s).unwrap();
            stall.push(t1.elapsed_ms(&t0).unwrap() as f64 - base_ms);
            // copy time: first copy start to last copy end (both events are complete after the checkpoint)
            let tl = &v.timeline()[k0..];
            lat.push(tl.last().unwrap().1.elapsed_ms(&tl.first().unwrap().0).unwrap() as f64);
        }
        let bytes = (n * kv.page_bytes()) as f64;
        let lat_med = median(&mut lat.clone());
        let lat_max = lat.iter().cloned().fold(0f64, f64::max);
        let stall_max = stall.iter().cloned().fold(f64::MIN, f64::max);
        let stall_med = median(&mut stall.clone());
        let issue_med = median(&mut issue.clone());
        println!("   {n:>2} pages ({:>6.1} MiB): restore copy time median {:.3} ms (max {:.3}), {:.1} GB/s; host issue {:.0} us; \
                  compute stall without prefetch median {:.3} ms (max {:.3}); resident forward {:.3} ms",
                 bytes / MIB, lat_med, lat_max, bytes / (lat_med * 1e-3) / 1e9, issue_med, stall_med, stall_max, base_ms);
        v.free().unwrap();
    }
    env.gpu.free(x).unwrap();
    env.gpu.free(y3).unwrap();
    env.gpu.free(y7).unwrap();
}

struct TrafficRow {
    schedule: &'static str,
    policy: &'static str,
    restored_pages_per_token: f64,
    h2d_mib_per_token: f64,
    d2h_mib_per_token: f64,
    turns_with_restore: f64,
    ring_waits: u64,
    wall_ms_per_token: f64,
}

fn traffic_run(env: &Env, l3: &FullAttnLayer, l7: &FullAttnLayer, skewed: bool, seq_lru: bool) -> TrafficRow {
    const PS: usize = 16;
    const NSEQ: usize = 8;
    const PROMPT: usize = 256;
    const TURNS: usize = 200;
    let s = &env.s;
    let ne = env.hp.n_embd;
    let kv = env.kv(PS);
    let total_pages = NSEQ * PROMPT / PS; // 128
    let gpu_pages = total_pages / 2;
    let mut v = Vce::new(&env.gpu, VceConfig {
        kv,
        gpu_pages,
        host_budget_bytes: 2 * total_pages * kv.page_bytes(),
        attn: env.cfg(),
        max_tokens: MAX_TOKENS,
        max_ctx: 512,
    })
    .unwrap();
    let ids: Vec<SeqId> = (0..NSEQ).map(|_| v.new_seq()).collect();
    let x = env.rand_dev(MAX_TOKENS * ne, 11);
    let y3 = env.gpu.alloc(MAX_TOKENS * ne * 4).unwrap();
    let y7 = env.gpu.alloc(MAX_TOKENS * ne * 4).unwrap();
    let mut pol: Box<dyn EvictPolicy> = if seq_lru { Box::new(SeqLruPolicy) } else { Box::new(LruPolicy) };

    // prefill: each sequence in turn, PROMPT tokens in chunks of MAX_TOKENS
    for &id in &ids {
        v.schedule(id);
        for c in 0..PROMPT / MAX_TOKENS {
            step(env, &mut v, id, l3, l7, c * MAX_TOKENS, MAX_TOKENS, &x, &y3, &y7, pol.as_mut());
        }
    }
    v.checkpoint(s).unwrap();
    v.stats = VceStats::default();

    let mut rng = Rng(0x5EED_1234);
    let mut turns_with_restore = 0usize;
    let t_wall = Instant::now();
    for turn in 0..TURNS {
        let id = if skewed {
            // 80% of the turns go to the two hot sequences (20% of the 8), 20% to the other six
            if rng.below(10) < 8 { ids[rng.below(2) as usize] } else { ids[2 + rng.below(6) as usize] }
        } else {
            ids[turn % NSEQ]
        };
        v.schedule(id);
        if v.locs(id).iter().any(|l| matches!(l, Loc::Host(_))) {
            turns_with_restore += 1;
        }
        v.restore_seq(s, id, pol.as_mut()).unwrap();
        let pos = v.len(id);
        step(env, &mut v, id, l3, l7, pos, 1, &x, &y3, &y7, pol.as_mut());
        // the step's sync point (the batched contract has one per step): slots and pages released by copies are
        // reclaimed only after their events complete. Without this the host runs ahead and the host pool runs out.
        v.checkpoint(s).unwrap();
    }
    v.checkpoint(s).unwrap();
    let wall = t_wall.elapsed().as_secs_f64() * 1e3;
    let st = v.stats;
    let row = TrafficRow {
        schedule: if skewed { "80/20" } else { "round-robin" },
        policy: if seq_lru { "seq-LRU" } else { "LRU (page)" },
        restored_pages_per_token: st.restores as f64 / TURNS as f64,
        h2d_mib_per_token: st.h2d_bytes as f64 / TURNS as f64 / MIB,
        d2h_mib_per_token: st.d2h_bytes as f64 / TURNS as f64 / MIB,
        turns_with_restore: 100.0 * turns_with_restore as f64 / TURNS as f64,
        ring_waits: st.ring_waits,
        wall_ms_per_token: wall / TURNS as f64,
    };
    v.free().unwrap();
    env.gpu.free(x).unwrap();
    env.gpu.free(y3).unwrap();
    env.gpu.free(y7).unwrap();
    row
}

fn traffic(env: &Env, l3: &FullAttnLayer, l7: &FullAttnLayer) {
    println!("3. restore traffic: 8 sequences x 256 tokens (16 pages of 16 tokens each, 128 pages), GPU pool 64 pages (half),");
    println!("   200 decode turns after prefill, one token per turn, layers 3 and 7 run for real");
    println!("   {:<12} {:<10} {:>12} {:>12} {:>12} {:>12} {:>10} {:>12}", "schedule", "policy", "pages/token", "H2D MiB/tok",
             "D2H MiB/tok", "turns w/ restore", "ring waits", "wall ms/tok");
    for &skew in &[false, true] {
        for &seq_lru in &[false, true] {
            let r = traffic_run(env, l3, l7, skew, seq_lru);
            println!("   {:<12} {:<10} {:>12.2} {:>12.2} {:>12.2} {:>11.1}% {:>10} {:>12.3}", r.schedule, r.policy,
                     r.restored_pages_per_token, r.h2d_mib_per_token, r.d2h_mib_per_token, r.turns_with_restore,
                     r.ring_waits, r.wall_ms_per_token);
        }
    }
}

fn main() {
    let env = Env::new();
    capacity(&env);
    let (l3, l7) = env.layers();
    latency(&env, &l3, &l7);
    traffic(&env, &l3, &l7);
}
