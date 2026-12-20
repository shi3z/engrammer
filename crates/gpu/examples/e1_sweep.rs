//! E1 decode sweep of the batched step (copy of decode_sweep with PCIe bytes, min/max expert pair bytes, 512 MiB flag) (`GpuModel::decode_step_batched`, greedy, token ids only) for one configuration:
//! the model is opened once with `mapped_expert_layers` = <arg>, then for each batch size B the loop prefills B
//! sequences (CTX tokens each), runs WARMUP untimed steps, then STEPS timed steps (host wall clock per step; each step
//! ends with a host sync), then PROFILE_STEPS steps with stage timing (separate pass, not in the timed numbers).
//! Output: `CONFIG {json}` once, then per B either `RESULT {json}` or `OOM at B=x ...` / `ERROR at B=x ...` (the sweep
//! stops at the first failing B). Run under the GPU lock; the wrapper that records lock wait is in docs/measurements/decode_sweep.md.
//! Usage: decode_sweep <mapped_expert_layers> [B,B,...]        (default B list 1,2,4,8,16,24,32)
//! Env: ENGRAMMER_GGUF_DIR (model dir), SWEEP_STEPS (16), SWEEP_WARMUP (16), SWEEP_PROFILE_STEPS (8, 0 = off).

use std::path::PathBuf;
use std::time::Instant;

use engrammer_backend_cuda::runtime::stats;
use engrammer_gpu::forward::{GpuModel, Limits, Sequence};

const CTX: usize = 64;
/// Resident non-expert (dense) weight bytes for the mirror layout, `resident_nonexpert.measured_bytes` in
/// docs/measurements/memory_breakdown.json (mapped=3 run). Used as the dense term of the bandwidth byte model.
const DENSE_WEIGHT_BYTES: f64 = 2_923_429_888.0;
const MIB: usize = 1 << 20;

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Sequence j with a CTX-token synthetic prompt (same prompts as decode_b_bench); returns it with its first decode token.
fn prefill(m: &mut GpuModel, j: usize) -> Result<(Sequence, u32), String> {
    let p: Vec<u32> = (0..CTX).map(|k| ((j * 7919 + k * 104729) % 200_000 + 100) as u32).collect();
    let mut s = m.new_sequence()?;
    let l = m.forward(&mut s, &p)?;
    Ok((s, argmax(&l)))
}

/// One batched decode step. Returns (host wall seconds, sum of sequence positions before the step).
fn decode_once(m: &mut GpuModel, seqs: &mut [Sequence], toks: &mut Vec<u32>) -> Result<(f64, usize), String> {
    let kv_tokens: usize = seqs.iter().map(|s| s.pos).sum();
    let t = Instant::now();
    let mut refs: Vec<&mut Sequence> = seqs.iter_mut().collect();
    let next = m.decode_step_batched(&mut refs, &toks[..], None)?;
    *toks = next;
    Ok((t.elapsed().as_secs_f64(), kv_tokens))
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    let idx = ((p * n as f64).ceil() as usize).clamp(1, n) - 1;
    sorted[idx]
}

struct Row {
    b: usize,
    prefill_s: f64,
    ms: Vec<f64>,
    hits: f64,
    misses: f64,
    launches: f64,
    syncs: f64,
    h2d_bytes: f64,
    kv_bytes: f64,
    free_before: usize,
    free_after: usize,
    total: usize,
    stages: Vec<(String, f64)>,
}

fn run_b(m: &mut GpuModel, b: usize, steps: usize, warm: usize, prof_steps: usize) -> Result<Row, String> {
    let tp = Instant::now();
    let mut seqs: Vec<Sequence> = Vec::new();
    let mut toks: Vec<u32> = Vec::new();
    for j in 0..b {
        let (s, t) = prefill(m, j)?;
        seqs.push(s);
        toks.push(t);
    }
    let prefill_s = tp.elapsed().as_secs_f64();
    for _ in 0..warm {
        decode_once(m, &mut seqs, &mut toks)?;
    }
    if let Some(c) = m.expert_cache.as_ref() {
        c.reset_counters(&m.gpu)?;
    }
    let free_before = m.vram_free_total().0;
    let s0 = stats::snapshot();
    let mut ms = Vec::with_capacity(steps);
    let mut kv_sum = 0usize;
    for _ in 0..steps {
        let (dt, kv) = decode_once(m, &mut seqs, &mut toks)?;
        ms.push(dt * 1000.0);
        kv_sum += kv;
    }
    let s1 = stats::snapshot();
    let (hits, misses) = match m.expert_cache.as_ref() {
        Some(c) => {
            let (h, mi) = c.counters(&m.gpu)?;
            (h as f64 / steps as f64, mi as f64 / steps as f64)
        }
        None => (0.0, 0.0),
    };
    let (free_after, total) = m.vram_free_total();
    let mut stages = Vec::new();
    if prof_steps > 0 {
        m.set_profiling(true)?;
        for _ in 0..prof_steps {
            decode_once(m, &mut seqs, &mut toks)?;
        }
        stages = m
            .take_profile()?
            .into_iter()
            .map(|(n, v)| (n.to_string(), v / prof_steps as f64))
            .collect();
        m.set_profiling(false)?;
    }
    let row = Row {
        b,
        prefill_s,
        ms,
        hits,
        misses,
        launches: (s1.launches - s0.launches) as f64 / steps as f64,
        syncs: (s1.syncs - s0.syncs) as f64 / steps as f64,
        h2d_bytes: (s1.h2d_bytes - s0.h2d_bytes) as f64 / steps as f64,
        kv_bytes: kv_sum as f64 / steps as f64,
        free_before,
        free_after,
        total,
        stages,
    };
    for s in seqs.drain(..) {
        m.release_sequence(s)?;
    }
    Ok(row)
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn is_oom(e: &str) -> bool {
    e.to_ascii_lowercase().contains("out of memory")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mapped: usize = args.get(1).expect("usage: decode_sweep <mapped_expert_layers> [B,B,...]").parse().unwrap();
    let bs: Vec<usize> = args
        .get(2)
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![1, 2, 4, 8, 16, 24, 32]);
    let steps = env_usize("SWEEP_STEPS", 16);
    let warm = env_usize("SWEEP_WARMUP", 16);
    let prof_steps = env_usize("SWEEP_PROFILE_STEPS", 8);
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 80, mapped_expert_layers: mapped };

    let t_open = Instant::now();
    let mut m = match GpuModel::open(&shards, 0, limits) {
        Ok(m) => m,
        Err(e) => {
            println!("OOM at open (mapped {mapped}): {e}");
            return;
        }
    };
    let open_s = t_open.elapsed().as_secs_f64();
    let t_prep = Instant::now();
    if let Err(e) = m.prepare_batched(32) {
        println!("OOM at prepare_batched (mapped {mapped}): {e}");
        return;
    }
    let prep_s = t_prep.elapsed().as_secs_f64();
    let (free, total) = m.vram_free_total();

    // byte model constants (see docs/measurements/decode_sweep.md)
    let n_layer = m.hp.n_layer;
    let n_used = m.hp.n_expert_used;
    let n_full = m.hp.recurrent.iter().filter(|r| !**r).count();
    let kv_per_token = (n_full * m.hp.n_head_kv * m.hp.head_dim * 2 * 2) as f64; // K and V, fp16, per token
    let (expert_pair_bytes, cache_layers, pair_min, pair_max) = match m.expert_cache.as_ref() {
        Some(c) => {
            let n = c.n_layers();
            let sizes: Vec<f64> = (0..n).map(|l| c.spec(l).expert_bytes() as f64).collect();
            let avg = sizes.iter().sum::<f64>() / n as f64;
            let mn = sizes.iter().cloned().fold(f64::INFINITY, f64::min);
            let mx = sizes.iter().cloned().fold(0.0, f64::max);
            (avg, n, mn, mx)
        }
        None => (0.0, 0, 0.0, 0.0),
    };
    println!(
        "CONFIG {{\"mapped\":{mapped},\"ctx\":{CTX},\"steps\":{steps},\"warmup\":{warm},\"open_s\":{open_s:.2},\"prepare_s\":{prep_s:.2},\"total_mib\":{},\"free_after_prepare_mib\":{},\"used_after_prepare_mib\":{},\"n_layer\":{n_layer},\"n_expert_used\":{n_used},\"full_attn_layers\":{n_full},\"cache_layers\":{cache_layers},\"expert_pair_bytes_avg\":{expert_pair_bytes:.0},\"expert_pair_bytes_min\":{pair_min:.0},\"expert_pair_bytes_max\":{pair_max:.0},\"kv_bytes_per_token\":{kv_per_token:.0},\"dense_weight_bytes\":{DENSE_WEIGHT_BYTES:.0}}}",
        total / MIB,
        free / MIB,
        (total - free) / MIB
    );

    for &b in &bs {
        let free_before_b = m.vram_free_total().0;
        match run_b(&mut m, b, steps, warm, prof_steps) {
            Ok(r) => {
                let mut sorted = r.ms.clone();
                sorted.sort_by(|a, c| a.partial_cmp(c).unwrap());
                let loop_s: f64 = r.ms.iter().sum::<f64>() / 1000.0;
                let mean_s = loop_s / steps as f64;
                let tok_s = (b * steps) as f64 / loop_s;
                let pairs_mapped = (b * n_used) as f64 * mapped as f64;
                let pcie = r.misses * expert_pair_bytes;
                // byte model: dense weights once per step + KV read + every routed pair of all layers at its expert size
                // (upper bound: no de-duplication of experts shared across the B tokens)
                let expert_upper = (b * n_used * n_layer) as f64 * expert_pair_bytes;
                let model_bytes = DENSE_WEIGHT_BYTES + r.kv_bytes * kv_per_token + expert_upper;
                let bw = model_bytes / mean_s / 1e9;
                let stages: Vec<String> = r.stages.iter().map(|(n, v)| format!("{{\"stage\":\"{n}\",\"ms\":{v:.3}}}")).collect();
                println!(
                    "RESULT {{\"mapped\":{mapped},\"B\":{},\"tok_s_total\":{:.2},\"tok_s_per_seq\":{:.2},\"step_ms_mean\":{:.3},\"itl_p50_ms\":{:.3},\"itl_p95_ms\":{:.3},\"itl_min_ms\":{:.3},\"itl_max_ms\":{:.3},\"loop_s\":{loop_s:.3},\"prefill_s\":{:.3},\"free_before_mib\":{},\"free_after_mib\":{},\"used_after_mib\":{},\"total_mib\":{},\"cache_hits_per_step\":{:.1},\"cache_misses_per_step\":{:.1},\"cache_hit_rate\":{:.4},\"mapped_pairs_per_step\":{pairs_mapped:.0},\"pcie_bytes_per_step\":{pcie:.0},\"free_after_ge_512\":{},\"launches_per_step\":{:.1},\"syncs_per_step\":{:.2},\"h2d_bytes_per_step\":{:.0},\"kv_bytes_per_step\":{:.0},\"model_bytes_per_step\":{model_bytes:.0},\"eff_bw_gbs\":{bw:.2},\"stages\":[{}]}}",
                    r.b,
                    tok_s,
                    tok_s / b as f64,
                    mean_s * 1000.0,
                    pct(&sorted, 0.50),
                    pct(&sorted, 0.95),
                    sorted[0],
                    sorted[sorted.len() - 1],
                    r.prefill_s,
                    r.free_before / MIB,
                    r.free_after / MIB,
                    (r.total - r.free_after) / MIB,
                    r.total / MIB,
                    r.hits,
                    r.misses,
                    if r.hits + r.misses > 0.0 { r.hits / (r.hits + r.misses) } else { 0.0 },
                    r.free_after >= 512 * MIB,
                    r.launches,
                    r.syncs,
                    r.h2d_bytes,
                    r.kv_bytes * kv_per_token,
                    stages.join(",")
                );
            }
            Err(e) => {
                let free_now = m.vram_free_total().0;
                let tag = if is_oom(&e) { "OOM" } else { "ERROR" };
                println!("{tag} at B={b} (mapped {mapped}): free before B={b} {} MiB, free at failure {} MiB; {e}",
                         free_before_b / MIB, free_now / MIB);
                println!("SKIPPED B>={b} after {tag}");
                break;
            }
        }
    }
}
