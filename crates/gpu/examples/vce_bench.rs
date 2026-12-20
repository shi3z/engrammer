//! Virtual Context Engine: capacity arithmetic, and an N-gram prefetch experiment with copy/compute overlap.
//!
//! Setup per variant. Sequence A (512 synthetic tokens, period-37 motif with 30% noise) is prefilled through layers 3
//! and 7 with real GEMVs and attention, then all but CAP_A = 12 of its 32 pages are demoted to pinned host slots.
//! Sequence B is pinned on the GPU and decodes STEPS tokens on the compute stream (layers 3 and 7 per step). While B
//! computes, A's pages move on the copy stream: the predictor restores pages it expects for the next query of A, and
//! LRU (or recency) demotes pages to keep A at CAP_A resident pages.
//!
//! Metrics (A's queries q = 32 .. 32 + STEPS):
//! - ground truth of a query: the continuation page of the most recent earlier occurrence of its last two tokens
//!   (induction target). Synthetic; not the QSA indexer's selection.
//! - hit: the truth page was resident when the query needed it (a copy still in flight counts as resident; a real
//!   forward would wait for it on the compute stream).
//! - pred recall: truth page was in the set the predictor issued for that query.
//! - stall: a miss, which costs a checkpoint (host waits) and a synchronous restore.
//! - overlap: copy time (from eviction/restore events) that falls inside B's compute intervals.
//! Run ALONE on the GPU: cargo run --release -p engrammer-gpu --example vce_bench
use std::path::PathBuf;
use std::time::Instant;

use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::CUdeviceptr;
use engrammer_gguf::GgufFile;
use engrammer_gpu::fullattn::{kv_config, FullAttnLayer};
use engrammer_gpu::vce::{EvictPolicy, Loc, LruPolicy, NgramPrefetch, RecencyPolicy, SeqId, Vce, VceConfig};
use engrammer_model::full_attention::paged_kv::PagedKvConfig;
use engrammer_model::full_attention::FullAttnConfig;
use engrammer_model::hparams::Hparams;

const PS: usize = 16;
const KPOOL: usize = 4;
const LA: usize = 512;
const STEPS: usize = 224;
const CAP_A: usize = 12;
const GPU_PAGES: usize = 48;
const HOST_PAGES: usize = 40;
const BUDGET: usize = 4;
const CHUNK: usize = 64;
const MAX_TOKENS: usize = 64;
const MAX_CTX: usize = 512;
const GIB: f64 = 1073741824.0;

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
    fn f32s(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0).collect()
    }
}

/// Motif with noise: each token repeats the token `period` positions back with probability 0.7.
fn synth_tokens(n: usize, seed: u64, period: usize) -> Vec<u32> {
    let mut r = Rng(seed);
    let mut t: Vec<u32> = Vec::with_capacity(n);
    for i in 0..n {
        let v = if i >= period && r.next() % 10 < 7 { t[i - period] } else { (r.next() % 1000) as u32 };
        t.push(v);
    }
    t
}

/// Continuation page of the most recent earlier occurrence of the last two tokens of tok[..q].
fn truth(tok: &[u32], q: usize) -> Option<usize> {
    let n = 2;
    if q < n + 1 {
        return None;
    }
    let key = &tok[q - n..q];
    (n..q).rev().find(|&j| &tok[j - n..j] == key).map(|j| j / PS)
}

fn to_dev(gpu: &Gpu, s: &Stream, host: &[f32]) -> CUdeviceptr {
    let bytes = host.len() * 4;
    let dev = gpu.alloc(bytes).unwrap();
    let mut h = gpu.pinned(bytes).unwrap();
    for (d, v) in h.as_mut_slice().chunks_exact_mut(4).zip(host) {
        d.copy_from_slice(&v.to_le_bytes());
    }
    gpu.h2d_async(dev.ptr, h.as_slice().as_ptr(), bytes, s).unwrap();
    s.sync().unwrap();
    dev.ptr
}

fn union(mut iv: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    iv.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut out: Vec<(f32, f32)> = Vec::new();
    for (a, b) in iv {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

fn overlap(c: (f32, f32), u: &[(f32, f32)]) -> f32 {
    u.iter().map(|&(a, b)| (c.1.min(b) - c.0.max(a)).max(0.0)).sum()
}

fn print_capacity(kv: &PagedKvConfig) {
    let slot = kv.slot_floats() * 4;
    let page = kv.page_bytes();
    let per_tok = page as f64 / kv.page_size as f64;
    println!("capacity arithmetic (fp32 page layout, {} full-attention layers, page {} tokens)", kv.n_layers, kv.page_size);
    println!("  per slot (one token, one layer): K {} B, V {} B, IdxRaw {} B, IdxPool {} B = {} B",
             kv.kv_dim() * 4, kv.kv_dim() * 4, kv.idx_dim * 4, kv.idx_dim * 4, slot);
    println!("  bytes per token, all {} layers (KV + indexer): {} B", kv.n_layers, slot * kv.n_layers);
    println!("  bytes per page: {} B ({} KiB)", page, page / 1024);
    println!("  pages per GiB: {:.2}", GIB / page as f64);
    println!("  tokens per GiB: {:.0} (= {:.1} KiB per token)", GIB / per_tok, per_tok / 1024.0);
    println!("  indexer share of each slot: {:.1}%", 100.0 * 2.0 * kv.idx_dim as f64 / kv.slot_floats() as f64);
}

struct Row {
    name: &'static str,
    truth_steps: usize,
    hits: usize,
    pred_hits: usize,
    stalls: usize,
    dropped: usize,
    copy_ms: f32,
    hidden_ms: f32,
    compute_ms: f32,
    wall_ms: f64,
    evictions: u64,
    restores: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum Pref {
    None,
    Ngram,
    Recency,
}

fn pick_evict(v: &mut Vce, s: &Stream, seq: SeqId, protect: &[usize], lru: bool) -> bool {
    let cands: Vec<_> = v.candidates(None).into_iter().filter(|c| c.seq == seq && !protect.contains(&c.lp)).collect();
    let idx = if lru { LruPolicy.choose(&cands) } else { RecencyPolicy.choose(&cands) };
    match idx {
        Some(i) => {
            let c = cands[i];
            v.evict_page(s, c.seq, c.lp).unwrap();
            true
        }
        None => false,
    }
}

fn run(env: &Env, tok: &[u32], q0: usize, pref: Pref, lru: bool, name: &'static str, buf: &Bufs) -> Row {
    let gpu = &env.gpu;
    let s = &env.s;
    let ne = env.hp.n_embd;
    let kv = env.kv();
    let mut v = Vce::new(gpu, VceConfig {
        kv,
        gpu_pages: GPU_PAGES,
        host_budget_bytes: HOST_PAGES * kv.page_bytes(),
        attn: env.attn_cfg(),
        max_tokens: MAX_TOKENS,
        max_ctx: MAX_CTX,
    })
    .unwrap();
    let mut pol: Box<dyn EvictPolicy> = if lru { Box::new(LruPolicy) } else { Box::new(RecencyPolicy) };
    let a = v.new_seq();
    let b = v.new_seq();
    v.pin(b, true);

    // prefill A through both layers, chunked
    for c in 0..LA / CHUNK {
        let st = c * CHUNK;
        let off = (st * ne * 4) as u64;
        v.forward(s, a, &env.l3, st, CHUNK, buf.xa + off, buf.ya3 + off, &mut *pol).unwrap();
        v.forward(s, a, &env.l7, st, CHUNK, buf.ya3 + off, buf.ya7 + off, &mut *pol).unwrap();
    }
    v.checkpoint(s).unwrap();
    for lp in 0..LA / PS - CAP_A {
        v.evict_page(s, a, lp).unwrap();
    }
    v.checkpoint(s).unwrap();
    v.reserve(s, b, STEPS, &mut *pol).unwrap();
    v.checkpoint(s).unwrap();
    v.enable_timeline();

    let mut npf = NgramPrefetch::new(2);
    let mut indexed = 0usize; // logical pages registered in the n-gram index
    let mut predicted: Vec<usize> = Vec::new(); // predicted for the current query
    let mut row = Row { name, truth_steps: 0, hits: 0, pred_hits: 0, stalls: 0, dropped: 0, copy_ms: 0.0, hidden_ms: 0.0,
                        compute_ms: 0.0, wall_ms: 0.0, evictions: 0, restores: 0 };
    let base = Event::new().unwrap();
    base.record(s).unwrap();
    let mut comp: Vec<(Event, Event)> = Vec::new();
    let t0 = Instant::now();
    for st in 0..STEPS {
        let q = q0 + st;
        // (a) the query's truth page
        let need = truth(tok, q);
        if let Some(lp) = need {
            row.truth_steps += 1;
            if predicted.contains(&lp) {
                row.pred_hits += 1;
            }
            match v.locs(a)[lp] {
                Loc::Gpu(_) => row.hits += 1,
                Loc::Host(_) => {
                    // stall: wait for everything, make room, restore synchronously
                    row.stalls += 1;
                    v.checkpoint(s).unwrap();
                    if v.n_free_gpu() == 0 {
                        assert!(pick_evict(&mut v, s, a, &[lp], lru), "no victim");
                        v.checkpoint(s).unwrap();
                    }
                    let t = *v.free_gpu_pages().last().unwrap();
                    v.restore_page_to(a, lp, t).unwrap();
                    v.checkpoint(s).unwrap();
                }
            }
            v.touch(a, lp);
        }
        // (b) prefetch for the next query, from the history known now
        let hist = &tok[..q + 1];
        while (indexed + 1) * PS <= hist.len() {
            npf.on_page_full(hist, indexed, PS);
            indexed += 1;
        }
        predicted = match pref {
            Pref::None => Vec::new(),
            Pref::Ngram => npf.predict(hist, PS, BUDGET),
            Pref::Recency => NgramPrefetch::new(2).predict(hist, PS, BUDGET),
        };
        v.reap();
        for &lp in &predicted {
            if let Loc::Host(_) = v.locs(a)[lp] {
                match v.free_gpu_pages().last() {
                    Some(&t) => v.restore_page_to(a, lp, t).unwrap(),
                    None => row.dropped += 1,
                }
            }
        }
        // keep A at CAP_A resident pages: demote LRU/recency victims that are not protected
        let mut protect = predicted.clone();
        if let Some(lp) = need {
            protect.push(lp);
        }
        loop {
            let resident = v.locs(a).iter().filter(|l| matches!(l, Loc::Gpu(_))).count();
            if resident <= CAP_A || !pick_evict(&mut v, s, a, &protect, lru) {
                break;
            }
        }
        // (c) compute: one decode step of B (layers 3 and 7) on the compute stream
        let cs = Event::new().unwrap();
        let ce = Event::new().unwrap();
        cs.record(s).unwrap();
        let off = (st * ne * 4) as u64;
        v.forward(s, b, &env.l3, st, 1, buf.xb + off, buf.yb3, &mut *pol).unwrap();
        v.forward(s, b, &env.l7, st, 1, buf.yb3, buf.yb7, &mut *pol).unwrap();
        ce.record(s).unwrap();
        comp.push((cs, ce));
    }
    v.checkpoint(s).unwrap();
    row.wall_ms = t0.elapsed().as_secs_f64() * 1e3;

    let cu: Vec<(f32, f32)> = comp.iter().map(|(a, b)| (a.elapsed_ms(&base).unwrap(), b.elapsed_ms(&base).unwrap())).collect();
    let cu = union(cu);
    row.compute_ms = cu.iter().map(|(a, b)| b - a).sum();
    for (cb, ce) in v.timeline() {
        let c = (cb.elapsed_ms(&base).unwrap(), ce.elapsed_ms(&base).unwrap());
        row.copy_ms += c.1 - c.0;
        row.hidden_ms += overlap(c, &cu);
    }
    row.evictions = v.stats.evictions;
    row.restores = v.stats.restores;
    v.free().unwrap();
    row
}

struct Bufs {
    xa: CUdeviceptr,
    ya3: CUdeviceptr,
    ya7: CUdeviceptr,
    xb: CUdeviceptr,
    yb3: CUdeviceptr,
    yb7: CUdeviceptr,
}

struct Env {
    gpu: Gpu,
    s: Stream,
    hp: Hparams,
    parts: [PathBuf; 2],
    l3: FullAttnLayer,
    l7: FullAttnLayer,
}

impl Env {
    fn attn_cfg(&self) -> FullAttnConfig {
        FullAttnConfig::from_hparams(&self.hp, KPOOL)
    }
    fn n_full(&self) -> usize {
        self.hp.recurrent.iter().take(self.hp.n_layer).filter(|r| !**r).count()
    }
    fn kv(&self) -> PagedKvConfig {
        kv_config(&self.attn_cfg(), PS, self.n_full()).unwrap()
    }
}

fn main() {
    let parts = model_parts();
    let g = GgufFile::open(&parts[..]).expect("open GGUF");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    drop(g);
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let cfg = FullAttnConfig::from_hparams(&hp, KPOOL);
    let mut open = || GgufFile::open(&parts[..]).expect("open GGUF");
    let l3 = FullAttnLayer::load(&gpu, &mut open(), 3, cfg, 0).expect("layer 3");
    let l7 = FullAttnLayer::load(&gpu, &mut open(), 7, cfg, 1).expect("layer 7");
    let env = Env { gpu, s, hp, parts, l3, l7 };
    let _ = &env.parts;

    let kv = env.kv();
    print_capacity(&kv);
    println!();

    let ne = env.hp.n_embd;
    let mut rng = Rng(77);
    let buf = Bufs {
        xa: to_dev(&env.gpu, &env.s, &rng.f32s(LA * ne)),
        ya3: env.gpu.alloc(LA * ne * 4).unwrap().ptr,
        ya7: env.gpu.alloc(LA * ne * 4).unwrap().ptr,
        xb: to_dev(&env.gpu, &env.s, &rng.f32s(STEPS * ne)),
        yb3: env.gpu.alloc(ne * 4).unwrap().ptr,
        yb7: env.gpu.alloc(ne * 4).unwrap().ptr,
    };
    let period: usize = std::env::var("VCE_PERIOD").ok().and_then(|v| v.parse().ok()).unwrap_or(37);
    let q0: usize = std::env::var("VCE_Q0").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let tok = synth_tokens(LA, 2024, period);
    let truth_pages = (q0..q0 + STEPS).filter(|&q| truth(&tok, q).is_some()).count();
    println!("synthetic A: {LA} tokens, period {period}, queries {q0}..{}; {} of {STEPS} queries have an induction target; A has {} pages, {CAP_A} resident",
             q0 + STEPS, truth_pages, LA / PS);
    println!("pool: {GPU_PAGES} pages (A + B), host: {HOST_PAGES} slots, prefetch budget {BUDGET} pages/step");
    println!();

    let variants: [(&'static str, Pref, bool); 5] = [
        ("no prefetch, LRU", Pref::None, true),
        ("no prefetch, recency", Pref::None, false),
        ("n-gram prefetch, LRU", Pref::Ngram, true),
        ("n-gram prefetch, recency", Pref::Ngram, false),
        ("recency prefetch, LRU", Pref::Recency, true),
    ];
    let mut rows = Vec::new();
    for (name, p, lru) in variants {
        rows.push(run(&env, &tok, q0, p, lru, name, &buf));
    }
    println!("{:<26} {:>8} {:>8} {:>9} {:>7} {:>8} {:>10} {:>10} {:>9} {:>10} {:>7} {:>7}",
             "variant", "truth", "hit %", "recall %", "stalls", "dropped", "copy ms", "hidden ms", "hidden %", "compute ms", "evict", "restore");
    for r in &rows {
        let hit = 100.0 * r.hits as f64 / r.truth_steps.max(1) as f64;
        let rec = 100.0 * r.pred_hits as f64 / r.truth_steps.max(1) as f64;
        let hid = 100.0 * r.hidden_ms as f64 / r.copy_ms.max(1e-6) as f64;
        println!("{:<26} {:>8} {:>8.1} {:>9.1} {:>7} {:>8} {:>10.2} {:>10.2} {:>9.1} {:>10.2} {:>7} {:>7}",
                 r.name, r.truth_steps, hit, rec, r.stalls, r.dropped, r.copy_ms, r.hidden_ms, hid, r.compute_ms,
                 r.evictions, r.restores);
    }
    println!();
    for r in &rows {
        println!("{:<26} wall {:.1} ms for {STEPS} steps ({:.3} ms/step)", r.name, r.wall_ms, r.wall_ms / STEPS as f64);
    }
}
