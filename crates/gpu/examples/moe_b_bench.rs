//! Per-layer batched MoE time for B = 1..64 (CUDA events, median of 20 after one warm-up call) on the resident layer 0
//! and the host-mapped layer 38 through the 128-slot LRU cache. Each call uses fresh random inputs, so the routing
//! differs between calls (random inputs do not route like text; the cache numbers are for that traffic).
//! Columns: moe_b with the default split (th = 4), with f32 only (th = 64), with f16 only (th = 0), the existing
//! per-pair path on the same B tokens (moe_forward / moe_forward_cached), per-stage medians of the default split,
//! unique experts per call, and cache hits / misses / bytes per call. Run: flock $CLAUDE_JOB_DIR/tmp/gpu.lock
//! cargo run --release -p engrammer-gpu --example moe_b_bench
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::expert_cache::{ExpertCache, LayerSpec};
use engrammer_gpu::moe::{moe_forward, moe_forward_cached, MoeLayer, MoeScratch};
use engrammer_gpu::moe_b::{self, waves_for, MoeBScratch};
use engrammer_model::hparams::Hparams;

const D: usize = 2048;
const MAXB: usize = 64;
const BS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
const ITERS: usize = 21; // first call is the warm-up
const SLOTS: usize = 128;

fn gguf_paths() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"]
        .iter()
        .map(|f| PathBuf::from(&dir).join(f))
        .collect()
}

fn lcg_vec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn upload_into(gpu: &Gpu, dst: &DeviceBuf, host: &[f32]) {
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&bytes);
    let s = gpu.stream().unwrap();
    gpu.h2d_async(dst.ptr, pin.as_slice().as_ptr(), bytes.len(), &s).unwrap();
    s.sync().unwrap();
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Median total time and per-stage medians of the batched path (`cache` = Some for the mapped layer).
struct Timing {
    total: f32,
    stages: Vec<(&'static str, f32)>,
    uniq_mean: f32,
    /// non-empty waves per call (ceil(unique / slots)), mean over the measured calls; 0 for resident layers
    nonempty_waves: f32,
    misses: u64,
}

#[allow(clippy::too_many_arguments)]
fn time_moe_b(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, mut cache: Option<(&mut ExpertCache, usize)>, dx: &DeviceBuf,
              dout: &DeviceBuf, b: usize, th: u32, s: &Stream, seed: u32, slots: usize) -> Timing {
    let nev = 16;
    let evs: Vec<Event> = (0..nev).map(|_| Event::new().unwrap()).collect();
    let mut totals = Vec::new();
    let mut stage_t: Vec<Vec<f32>> = Vec::new();
    let mut names: Vec<&'static str> = Vec::new();
    let mut uniq_sum = 0u64;
    let mut waves_sum = 0u64;
    let mut misses = 0u64;
    if let Some((c, _)) = cache.as_mut() {
        c.reset_counters(gpu).unwrap();
    }
    for it in 0..ITERS {
        let host = lcg_vec(b * D, seed.wrapping_add(it as u32 * 7919));
        upload_into(gpu, dx, &host);
        names.clear();
        let mut k = 0usize;
        evs[0].record(s).unwrap();
        {
            let mut mark = |name: &'static str| {
                names.push(name);
                k += 1;
                evs[k].record(s).unwrap();
            };
            let c = cache.as_mut().map(|(c, li)| (&mut **c, *li));
            moe_b::forward_marked(gpu, l, sc, c, dx.ptr, dout.ptr, b, th, s, &mut mark).unwrap();
        }
        evs[k + 1].record(s).unwrap();
        evs[k + 1].synchronize().unwrap();
        if it == 0 {
            if let Some((c, _)) = cache.as_mut() {
                c.reset_counters(gpu).unwrap();
            }
            continue;
        }
        totals.push(evs[k + 1].elapsed_ms(&evs[0]).unwrap());
        if stage_t.is_empty() {
            stage_t = names.iter().map(|_| Vec::new()).collect();
        }
        for i in 0..names.len() {
            stage_t[i].push(evs[i + 1].elapsed_ms(&evs[i]).unwrap());
        }
        let u = moe_b::unique_experts(gpu, sc, s).unwrap() as usize;
        uniq_sum += u as u64;
        if slots > 0 {
            waves_sum += u.div_ceil(slots) as u64;
        }
    }
    if let Some((c, _)) = cache.as_mut() {
        let (_, m) = c.counters(gpu).unwrap();
        misses = m;
    }
    let n = (ITERS - 1) as f32;
    let stages: Vec<(&'static str, f32)> = names.iter().zip(stage_t).map(|(&nm, v)| (nm, median(v))).collect();
    Timing {
        total: median(totals),
        stages,
        uniq_mean: uniq_sum as f32 / n,
        nonempty_waves: waves_sum as f32 / n,
        misses: misses / (ITERS as u64 - 1),
    }
}

/// Median time of the existing per-pair path (moe_forward or moe_forward_cached) on the same B tokens.
fn time_pairs(gpu: &Gpu, l: &MoeLayer, sc: &MoeScratch, mut cache: Option<(&mut ExpertCache, usize)>, dx: &DeviceBuf,
              dout: &DeviceBuf, b: usize, s: &Stream, seed: u32) -> f32 {
    let e0 = Event::new().unwrap();
    let e1 = Event::new().unwrap();
    let mut t = Vec::new();
    for it in 0..ITERS {
        let host = lcg_vec(b * D, seed.wrapping_add(it as u32 * 7919));
        upload_into(gpu, dx, &host);
        e0.record(s).unwrap();
        match cache.as_mut() {
            None => moe_forward(gpu, l, sc, dx.ptr, dout.ptr, b, s).unwrap(),
            Some((c, li)) => moe_forward_cached(gpu, l, sc, c, *li, dx.ptr, dout.ptr, b, s).unwrap(),
        }
        e1.record(s).unwrap();
        e1.synchronize().unwrap();
        if it > 0 {
            t.push(e1.elapsed_ms(&e0).unwrap());
        }
    }
    median(t)
}

fn main() {
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let dx = gpu.alloc(MAXB * D * 4).unwrap();
    let dout = gpu.alloc(MAXB * D * 4).unwrap();

    // ---- resident layer 0
    let l0 = MoeLayer::load(&gpu, &mut g, 0, &hp).expect("layer 0");
    let sc0 = MoeBScratch::new(&gpu, &l0, MAXB).unwrap();
    let sp0 = MoeScratch::new(&gpu, &l0, MAXB).unwrap();
    println!("## layer 0 (resident experts), median of {} after warm-up, ms per layer call", ITERS - 1);
    println!("B  | moe_b th=4 | f32 th=64 | f16 th=0 | per-pair (existing) | unique experts | stages th=4 (ms)");
    for &b in &BS {
        let t4 = time_moe_b(&gpu, &l0, &sc0, None, &dx, &dout, b, 4, &s, 1000 + b as u32, 0);
        let t64 = time_moe_b(&gpu, &l0, &sc0, None, &dx, &dout, b, 64, &s, 1000 + b as u32, 0);
        let t0 = time_moe_b(&gpu, &l0, &sc0, None, &dx, &dout, b, 0, &s, 1000 + b as u32, 0);
        let tp = time_pairs(&gpu, &l0, &sp0, None, &dx, &dout, b, &s, 1000 + b as u32);
        let stages: Vec<String> = t4.stages.iter().map(|(n, v)| format!("{n} {v:.3}")).collect();
        println!("{b:2} | {:10.3} | {:9.3} | {:8.3} | {:19.3} | {:14.1} | {}", t4.total, t64.total, t0.total, tp,
                 t4.uniq_mean, stages.join(", "));
    }
    l0.free(&gpu).unwrap();
    sc0.free(&gpu).unwrap();
    sp0.free(&gpu).unwrap();

    // ---- host-mapped layer 38 through the device LRU cache (128 slots)
    let l38 = MoeLayer::load_with(&gpu, &mut g, 38, &hp, true).expect("layer 38 mapped");
    let spec = LayerSpec::from_moe(&l38);
    let slot_bytes = spec.expert_bytes();
    let sc38 = MoeBScratch::new(&gpu, &l38, MAXB).unwrap();
    let sp38 = MoeScratch::new(&gpu, &l38, MAXB).unwrap();
    println!();
    println!("## layer 38 (mapped experts, {SLOTS}-slot LRU cache, {} bytes per expert transfer), median of {} after warm-up",
             slot_bytes, ITERS - 1);
    println!("each variant starts from an empty cache (same input sequence for every variant)");
    println!("B  | moe_b ms (th=4) | waves launched | non-empty waves | unique | misses/call (= fills) | MB/call | f32 th=64 ms | f16 th=0 ms | per-pair cached ms | stages th=4 (ms)");
    for &b in &BS {
        let mut run = |th: u32, per_pair: bool| -> (Timing, f32) {
            let mut c = ExpertCache::new(&gpu, &[spec], 256, SLOTS, MAXB * 8).expect("cache");
            let seed = 2000 + b as u32;
            let r = if per_pair {
                let t = time_pairs(&gpu, &l38, &sp38, Some((&mut c, 0)), &dx, &dout, b, &s, seed);
                (Timing { total: t, stages: vec![], uniq_mean: 0.0, nonempty_waves: 0.0, misses: 0 }, t)
            } else {
                let t = time_moe_b(&gpu, &l38, &sc38, Some((&mut c, 0)), &dx, &dout, b, th, &s, seed, SLOTS);
                let tt = t.total;
                (t, tt)
            };
            c.free(&gpu).unwrap();
            r
        };
        let (t4, _) = run(4, false);
        let (t64, _) = run(64, false);
        let (t0, _) = run(0, false);
        let (_, tp) = run(0, true);
        let stages: Vec<String> = t4.stages.iter().map(|(n, v)| format!("{n} {v:.3}")).collect();
        println!("{b:2} | {:10.3} | {:14} | {:15.1} | {:6.1} | {:9} | {:7.2} | {:12.3} | {:11.3} | {:18.3} | {}",
                 t4.total, waves_for(b, SLOTS), t4.nonempty_waves, t4.uniq_mean, t4.misses,
                 t4.misses as f64 * slot_bytes as f64 / 1e6, t64.total, t0.total, tp, stages.join(", "));
    }
    l38.free(&gpu).unwrap();
    sc38.free(&gpu).unwrap();
    sp38.free(&gpu).unwrap();
}
