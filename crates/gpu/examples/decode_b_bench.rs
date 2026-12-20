//! Whole-model decode step, batched (`GpuModel::decode_step_batched`, token ids only) against `decode_batch` (logits to
//! the host, CPU argmax), for B sequences with ~64-token contexts. Per B: tokens/s, ms per step, kernel launches per
//! step, host syncs per step, H2D bytes per step, and the device memory in use.
//! Usage: decode_b_bench [mapped_expert_layers] [steps] [B,B,...]   (defaults 3, 20, 1,2,4,8,16,32)
//! Env ENGRAMMER_GGUF_DIR overrides the model directory. Run through the GPU lock.
use std::path::PathBuf;
use std::time::Instant;

use engrammer_backend_cuda::runtime::stats;
use engrammer_gpu::forward::{GpuModel, Limits, Sequence};

const CTX: usize = 64;
const WARMUP: usize = 16;

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Sequence j with a CTX-token synthetic prompt; returns it with its first decode token (argmax of the prefill logits).
fn prefill(m: &mut GpuModel, j: usize) -> Result<(Sequence, u32), String> {
    let p: Vec<u32> = (0..CTX).map(|k| ((j * 7919 + k * 104729) % 200_000 + 100) as u32).collect();
    let mut s = m.new_sequence()?;
    let l = m.forward(&mut s, &p)?;
    Ok((s, argmax(&l)))
}

struct Row {
    b: usize,
    misses: f64,
    hits: f64,
    stages: Vec<(&'static str, f64)>,
    path: &'static str,
    tok_s: f64,
    ms: f64,
    launches: f64,
    syncs: f64,
    h2d_kb: f64,
    used_mib: usize,
}

fn run(m: &mut GpuModel, b: usize, steps: usize, batched: bool) -> Result<Row, String> {
    let mut seqs: Vec<Sequence> = Vec::new();
    let mut toks: Vec<u32> = Vec::new();
    for j in 0..b {
        let (s, t) = prefill(m, j)?;
        seqs.push(s);
        toks.push(t);
    }
    let one = |m: &mut GpuModel, seqs: &mut Vec<Sequence>, toks: &mut Vec<u32>| -> Result<(), String> {
        let mut refs: Vec<&mut Sequence> = seqs.iter_mut().collect();
        if batched {
            *toks = m.decode_step_batched(&mut refs, toks, None)?;
        } else {
            let logits = m.decode_batch(&mut refs, toks)?;
            *toks = logits.iter().map(|l| argmax(l)).collect();
        }
        Ok(())
    };
    // warm-up also fills the expert cache for the experts these tokens use (first touches are fills, not steady state)
    let warm: usize = std::env::var("BENCH_WARMUP").ok().and_then(|v| v.parse().ok()).unwrap_or(WARMUP);
    for _ in 0..warm {
        one(m, &mut seqs, &mut toks)?;
    }
    let profile = std::env::var("BENCH_PROFILE").is_ok();
    if profile && batched {
        m.set_profiling(true)?;
    }
    if profile && !batched {
        m.set_ref_profiling(true);
    }
    if let Some(c) = m.expert_cache.as_ref() {
        c.reset_counters(&m.gpu)?;
    }
    let s0 = stats::snapshot();
    let t0 = Instant::now();
    for _ in 0..steps {
        one(m, &mut seqs, &mut toks)?;
    }
    let dt = t0.elapsed().as_secs_f64();
    let s1 = stats::snapshot();
    let (hits, misses) = match m.expert_cache.as_ref() {
        Some(c) => {
            let (h, mi) = c.counters(&m.gpu)?;
            (h as f64 / steps as f64, mi as f64 / steps as f64)
        }
        None => (0.0, 0.0),
    };
    let stages = if profile && batched {
        m.take_profile()?.into_iter().map(|(n, ms)| (n, ms / steps as f64)).collect()
    } else if profile {
        m.take_ref_profile().into_iter().map(|(n, ms)| (n, ms / steps as f64)).collect()
    } else {
        Vec::new()
    };
    if profile && batched {
        m.set_profiling(false)?;
    }
    if profile && !batched {
        m.set_ref_profiling(false);
    }
    let (free, total) = m.vram_free_total();
    let row = Row {
        b,
        misses,
        hits,
        stages,
        path: if batched { "decode_step_batched" } else { "decode_batch" },
        tok_s: (b * steps) as f64 / dt,
        ms: dt * 1000.0 / steps as f64,
        launches: (s1.launches - s0.launches) as f64 / steps as f64,
        syncs: (s1.syncs - s0.syncs) as f64 / steps as f64,
        h2d_kb: (s1.h2d_bytes - s0.h2d_bytes) as f64 / steps as f64 / 1024.0,
        used_mib: (total - free) >> 20,
    };
    for s in seqs.drain(..) {
        m.release_sequence(s)?;
    }
    Ok(row)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mapped: usize = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(3);
    let steps: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(20);
    let bs: Vec<usize> = args
        .get(3)
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![1, 2, 4, 8, 16, 32]);
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 80, mapped_expert_layers: mapped };
    let mut m = GpuModel::open(&shards, 0, limits).expect("open model");
    m.prepare_batched(32).expect("prepare_batched");
    let (free, total) = m.vram_free_total();
    println!("config: mapped_expert_layers {mapped}, context {CTX}, steps {steps}; device used after open+prepare {} MiB of {} MiB",
             (total - free) >> 20, total >> 20);
    println!("| B | path | tok/s | ms/step | launches/step | syncs/step | H2D KB/step | cache hits/step | cache misses(fills)/step | device used MiB |");
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for &b in &bs {
        // BENCH_BATCHED_ONLY=1 skips the decode_batch rows (its zero-copy MoE at B > 8 is slow on mapped layers)
        let only_new = std::env::var("BENCH_BATCHED_ONLY").is_ok();
        // decode_batch is the reference only up to B = 8 (above that its zero-copy MoE on mapped layers takes minutes per step)
        for batched in if only_new || b > 8 { vec![true] } else { vec![true, false] } {
            match run(&mut m, b, steps, batched) {
                Ok(r) => {
                    println!("| {} | {} | {:.1} | {:.2} | {:.0} | {:.1} | {:.1} | {:.0} | {:.0} | {} |", r.b, r.path, r.tok_s, r.ms,
                             r.launches, r.syncs, r.h2d_kb, r.hits, r.misses, r.used_mib);
                    if !r.stages.is_empty() {
                        let line: Vec<String> = r.stages.iter().map(|(n, ms)| format!("{n} {ms:.2}")).collect();
                        println!("  stages ms/step (B={}): {}", r.b, line.join(", "));
                    }
                }
                Err(e) => println!("| {b} | {} | error: {e} | | | | | | | |", if batched { "decode_step_batched" } else { "decode_batch" }),
            }
        }
    }
}
