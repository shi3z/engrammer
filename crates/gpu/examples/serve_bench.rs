//! Serving benchmark of the continuous-batching scheduler (`engrammer_gpu::sched`).
//!
//! Modes (first argument):
//! - `mixed` (default): closed loop of 8 outstanding requests, 12 in total, alternating 128-token and 2048-token
//!   prompts, 64 new tokens each, EOG disabled. Reports aggregate tokens/s, TTFT p50/p95, inter-token latency p50/p95,
//!   decode tokens/s in steps that ran a prefill chunk vs steps that did not, and the scheduler counters.
//! - `interfere`: decode step time (a) 8 sequences of 128 tokens, no prefill; (b) 7 of 128 tokens plus one 2048-token
//!   prompt admitted at once: the decode time of the steps that ran a prefill chunk vs those that did not.
//! - `prefix`: a 512-token system prompt stored as a checkpoint; requests = system prompt + a different 24-token
//!   question, 16 new tokens. Cold (checkpoint cleared) vs warm (checkpoint restored): TTFT and token-id equality.
//!
//! Every step prints one progress line on stderr. A step limit and a no-progress guard abort the run (exit 2).
//! Run one at a time under the lock: `flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example serve_bench -- <mode>`
//! Model directory: env `ENGRAMMER_GGUF_DIR`.
use std::path::PathBuf;
use std::time::Instant;

use engrammer_gpu::forward::{GpuModel, Limits};
use engrammer_gpu::sched::{self, Finished, Request, SchedConfig, Scheduler, StepReport, MIB};

const CONCURRENCY: usize = 8;
const MAX_NEW: usize = 64;
const MAX_STEPS: u64 = 20000;
const STALL_STEPS: u64 = 50;

fn shards() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ]
}

fn prompt(j: usize, len: usize) -> Vec<u32> {
    (0..len).map(|k| ((j * 7919 + k * 104729) % 200_000 + 100) as u32).collect()
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// One scheduler step with a progress line on stderr and the no-progress guard.
fn run_step(sched: &mut Scheduler, m: &mut GpuModel, tag: &str, stall: &mut u64, log: &mut Vec<(StepReport, f64)>) {
    let t = Instant::now();
    let rep = sched.step(m).expect("scheduler step");
    let wall = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("[{tag}] step {} active {} queued {} admitted {} restored {} chunk_tok {} chunk_ms {:.0} decode_b {} decode_ms {:.1} finished {} refusal {:?} free {:.0} MiB",
              rep.step, rep.active_after, rep.queued_after, rep.admitted, rep.restored_tokens, rep.prefill_tokens,
              rep.prefill_ms, rep.decode_b, rep.decode_ms, rep.finished, rep.refusal, rep.free_vram as f64 / MIB as f64);
    let progress = rep.admitted > 0 || rep.prefill_tokens > 0 || rep.decode_b > 0 || rep.finished > 0;
    *stall = if progress { 0 } else { *stall + 1 };
    if *stall >= STALL_STEPS || sched.stats.steps > MAX_STEPS {
        eprintln!("ABORT: stall {} steps {} active {} queued {} refusal {:?} free {:.0} MiB",
                  *stall, sched.stats.steps, rep.active_after, rep.queued_after, rep.refusal, rep.free_vram as f64 / MIB as f64);
        std::process::exit(2);
    }
    log.push((rep, wall));
}

fn drain(sched: &mut Scheduler, m: &mut GpuModel, tag: &str, log: &mut Vec<(StepReport, f64)>) -> Vec<Finished> {
    let mut fin = Vec::new();
    let mut stall = 0;
    while !sched.is_idle() {
        run_step(sched, m, tag, &mut stall, log);
        fin.extend(sched.take_finished());
    }
    fin
}

fn open_model() -> (GpuModel, SchedConfig) {
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 64, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards(), 0, limits).expect("open model");
    m.prepare_batched(CONCURRENCY).expect("prepare_batched");
    let (free, total) = m.vram_free_total();
    println!("model open: VRAM free {:.0} MiB of {:.0} MiB, mapped expert layers {}, chunk/budget 64/128",
             free as f64 / MIB as f64, total as f64 / MIB as f64, limits.mapped_expert_layers);
    // bench admission: 8 concurrent sequences of ~63 MiB state need a lower VRAM floor than the default 256 MiB
    // (the model leaves ~555 MiB free after open). The floor is a margin for transient allocations; OOM would error.
    (m, SchedConfig { b_max: CONCURRENCY, stop_ids: Vec::new(), vram_floor: 24 * MIB, seq_vram_bytes: 64 * MIB,
                      ..Default::default() })
}

fn mixed(m: &mut GpuModel, cfg: SchedConfig) {
    let total = 12usize;
    let mut sched = Scheduler::new(cfg);
    // warm-up (not timed): one short request
    sched.submit(m, Request { id: u64::MAX, prompt: prompt(999, 16), max_new: 4 }).unwrap();
    let mut junk = Vec::new();
    drain(&mut sched, m, "warm", &mut junk);
    sched.stats = Default::default();
    sched.stats.min_free_vram = usize::MAX;

    let plen = |j: usize| if j % 2 == 0 { 128 } else { 2048 };
    let t0 = Instant::now();
    let mut submitted = 0usize;
    let mut fin = Vec::new();
    let mut log = Vec::new();
    let mut stall = 0;
    while submitted < total || !sched.is_idle() {
        while submitted < total && sched.queued() + sched.active_len() < CONCURRENCY {
            sched.submit(m, Request { id: submitted as u64, prompt: prompt(submitted, plen(submitted)), max_new: MAX_NEW }).unwrap();
            submitted += 1;
        }
        run_step(&mut sched, m, "mixed", &mut stall, &mut log);
        fin.extend(sched.take_finished());
    }
    let wall = t0.elapsed().as_secs_f64();
    let tokens: usize = fin.iter().map(|f| f.tokens.len()).sum();
    let mut ttft: Vec<f64> = fin.iter().map(|f| (f.first_token - f.arrived).as_secs_f64() * 1e3).collect();
    let mut itl: Vec<f64> = fin.iter()
        .flat_map(|f| f.times.windows(2).map(|w| (w[1] - w[0]).as_secs_f64() * 1e3).collect::<Vec<_>>())
        .collect();
    // decode tokens per second of the steps with and without a prefill chunk (wall time of the whole step)
    let (mut ct, mut cw, mut nt, mut nw) = (0usize, 0f64, 0usize, 0f64);
    for (r, w) in &log {
        if r.prefill_tokens > 0 { ct += r.decode_b; cw += w; } else { nt += r.decode_b; nw += w; }
    }
    let chunk_steps = log.iter().filter(|(r, _)| r.prefill_tokens > 0).count();
    let mut long_ttft: Vec<f64> = fin.iter().filter(|f| f.id % 2 == 1)
        .map(|f| (f.first_token - f.arrived).as_secs_f64() * 1e3).collect();
    let st = &sched.stats;
    println!("mixed: requests {} (128- and 2048-token prompts alternating), tokens {}, wall {:.1} s, concurrency {}",
             fin.len(), tokens, wall, CONCURRENCY);
    println!("aggregate tokens/s {:.2}", tokens as f64 / wall);
    println!("TTFT ms: p50 {:.0}, p95 {:.0}  (2048-token prompts: p50 {:.0}, p95 {:.0})",
             pct(&mut ttft.clone(), 0.5), pct(&mut ttft.clone(), 0.95), pct(&mut long_ttft.clone(), 0.5), pct(&mut long_ttft, 0.95));
    let n_itl = itl.len();
    println!("inter-token latency ms: p50 {:.1}, p95 {:.1}, n {}", pct(&mut itl.clone(), 0.5), pct(&mut itl, 0.95), n_itl);
    println!("steps {}, chunk steps {}, prefill chunks {}, prompts completed {}, average decode batch {:.2}",
             st.steps, chunk_steps, st.chunks, st.prefills, st.decode_seq_sum as f64 / st.decode_steps.max(1) as f64);
    println!("decode tokens/s in steps with a prefill chunk {:.2} ({} tokens / {:.1} s of steps), without {:.2} ({} tokens / {:.1} s)",
             ct as f64 / (cw / 1e3), ct, cw / 1e3, nt as f64 / (nw / 1e3).max(1e-9), nt, nw / 1e3);
    println!("prefill chunk time: {:.0} ms total over {} chunks", st.prefill_ms, st.chunks);
    println!("VRAM min at step boundaries {:.0} MiB", st.min_free_vram as f64 / MIB as f64);
}

fn interfere(m: &mut GpuModel, cfg: SchedConfig) {
    // (a) 8 short sequences, no prefill
    let mut s = Scheduler::new(cfg.clone());
    for j in 0..8 {
        s.submit(m, Request { id: j, prompt: prompt(j as usize, 128), max_new: MAX_NEW }).unwrap();
    }
    let mut log = Vec::new();
    drain(&mut s, m, "A", &mut log);
    let mut a: Vec<f64> = log.iter().filter(|(r, _)| r.decode_b == 8).map(|(r, _)| r.decode_ms).collect();
    println!("(a) 8x128 no prefill: decode step ms mean {:.1}, p50 {:.1}, n {}",
             a.iter().sum::<f64>() / a.len() as f64, pct(&mut a.clone(), 0.5), a.len());
    // (b) 7 short + 1 long (2048) admitted together
    let mut s = Scheduler::new(cfg);
    s.submit(m, Request { id: 100, prompt: prompt(100, 2048), max_new: MAX_NEW }).unwrap();
    for j in 0..7 {
        s.submit(m, Request { id: j, prompt: prompt(j as usize, 128), max_new: MAX_NEW }).unwrap();
    }
    let mut log = Vec::new();
    drain(&mut s, m, "B", &mut log);
    let mut with: Vec<f64> = log.iter().filter(|(r, _)| r.prefill_tokens > 0 && r.decode_b > 0).map(|(r, _)| r.decode_ms).collect();
    let mut without: Vec<f64> = log.iter().filter(|(r, _)| r.prefill_tokens == 0 && r.decode_b > 0).map(|(r, _)| r.decode_ms).collect();
    let mean = |v: &Vec<f64>| if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 };
    println!("(b) 7x128 + 1x2048: decode step ms with a prefill chunk mean {:.1} p50 {:.1} (n {}); without chunk mean {:.1} p50 {:.1} (n {})",
             mean(&with), pct(&mut with.clone(), 0.5), with.len(), mean(&without), pct(&mut without.clone(), 0.5), without.len());
    let chunk_ms: Vec<f64> = log.iter().filter(|(r, _)| r.prefill_tokens > 0).map(|(r, _)| r.prefill_ms).collect();
    println!("(b) prefill chunk ms mean {:.1} over {} chunks of {} tokens", mean(&chunk_ms), chunk_ms.len(), 64);
}

fn prefix(m: &mut GpuModel, cfg: SchedConfig) {
    let system = prompt(777, 512);
    let mut s = Scheduler::new(cfg);
    let t = Instant::now();
    s.store_checkpoint(m, &system).expect("store checkpoint");
    let (n, bytes) = s.checkpoint_info();
    println!("checkpoint of 512-token prefix stored in {:.0} ms: {} checkpoint(s), {:.1} MiB device",
             t.elapsed().as_secs_f64() * 1e3, n, bytes as f64 / MIB as f64);
    let mut junk = Vec::new();
    let mut cold_ttft = Vec::new();
    let mut warm_ttft = Vec::new();
    let mut equal = true;
    for q in 0..3usize {
        let mut req = system.clone();
        req.extend(prompt(500 + q, 24));
        // cold: checkpoint cleared
        s.clear_checkpoints(m).unwrap();
        s.submit(m, Request { id: 10 * q as u64, prompt: req.clone(), max_new: 16 }).unwrap();
        let cold = drain(&mut s, m, "cold", &mut junk);
        cold_ttft.push((cold[0].first_token - cold[0].arrived).as_secs_f64() * 1e3);
        // warm: checkpoint stored again, same request
        s.store_checkpoint(m, &system).unwrap();
        s.submit(m, Request { id: 10 * q as u64 + 1, prompt: req.clone(), max_new: 16 }).unwrap();
        let warm = drain(&mut s, m, "warm", &mut junk);
        warm_ttft.push((warm[0].first_token - warm[0].arrived).as_secs_f64() * 1e3);
        let same = cold[0].tokens == warm[0].tokens;
        equal &= same;
        println!("question {q}: cold TTFT {:.0} ms, warm TTFT {:.0} ms, ids equal {same} ({} tokens)",
                 cold_ttft[q], warm_ttft[q], cold[0].tokens.len());
    }
    println!("prefix: cold TTFT median {:.0} ms, warm TTFT median {:.0} ms, all ids equal: {equal}",
             pct(&mut cold_ttft.clone(), 0.5), pct(&mut warm_ttft.clone(), 0.5));
    println!("checkpoint hits {} (tokens skipped {}), sched steps {}", s.stats.checkpoint_hits, s.stats.checkpoint_tokens, s.stats.steps);
    s.clear_checkpoints(m).unwrap();
    let _ = sched::prefix_key(&system);
}

/// Chunk timing of one 2048-token prompt fed directly (no scheduler), 64 tokens per forward, with the stage profile
/// (CUDA events, `set_prefill_profiling`) for selected chunks.
fn chunk_profile(m: &mut GpuModel, label: &str, chunk: usize, n_chunks: usize) {
    let p = prompt(4242, 2048);
    let mut seq = m.new_sequence().unwrap();
    let mut ms_all = Vec::new();
    m.set_prefill_profiling(true);
    for c in 0..n_chunks {
        let l0 = engrammer_backend_cuda::runtime::stats::snapshot().launches;
        let t = Instant::now();
        m.forward(&mut seq, &p[c * chunk..(c + 1) * chunk]).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let launches = engrammer_backend_cuda::runtime::stats::snapshot().launches - l0;
        if c == 0 { println!("  [{label}] kernel launches per {chunk}-token chunk: {launches}"); }
        ms_all.push(ms);
        let prof = m.take_prefill_profile();
        if c == 0 || c == n_chunks / 2 || c == n_chunks - 1 {
            let stages: Vec<String> = prof.iter().map(|(n, v)| format!("{n} {v:.0}")).collect();
            println!("  [{label}] chunk {c} wall {ms:.0} ms | stages(ms): {}", stages.join(", "));
        }
    }
    m.set_prefill_profiling(false);
    m.release_sequence(seq).unwrap();
    let mut v = ms_all.clone();
    println!("  [{label}] {n_chunks} chunks: first {:.0} ms, median {:.0} ms, last {:.0} ms, total {:.1} s; free VRAM {:.0} MiB",
             ms_all[0], pct(&mut v, 0.5), ms_all[ms_all.len() - 1], ms_all.iter().sum::<f64>() / 1e3,
             m.vram_free_total().0 as f64 / MIB as f64);
}

fn profile(m: &mut GpuModel) {
    println!("VRAM free before anything {:.0} MiB", m.vram_free_total().0 as f64 / MIB as f64);
    chunk_profile(m, "full", 64, 32);
}

/// Mixed workload with instrumentation (`sweep` mode): mapped expert layers and a device ballast set the headroom.
/// Prints one `RUN` line of key=value pairs.
fn sweep(mapped: usize, ballast_target_mib: usize, reqs: usize) {
    use engrammer_backend_cuda::runtime::stats;
    use std::collections::BTreeMap;
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 64, mapped_expert_layers: mapped };
    let t_open = Instant::now();
    let mut m = GpuModel::open(&shards(), 0, limits).expect("open model");
    m.prepare_batched(CONCURRENCY).expect("prepare_batched");
    let open_s = t_open.elapsed().as_secs_f64();
    let free_open = m.vram_free_total().0;
    // ballast: reduce the free memory to the target (keeps the expert cache and KV pool unchanged)
    let mut ballast = Vec::new();
    if ballast_target_mib > 0 {
        let target = ballast_target_mib * MIB;
        if free_open > target {
            ballast.push(m.gpu.alloc(free_open - target).expect("ballast"));
        }
    }
    let free_after = m.vram_free_total().0;
    let cfg = SchedConfig { b_max: CONCURRENCY, stop_ids: Vec::new(), vram_floor: 24 * MIB, seq_vram_bytes: 64 * MIB,
                            ..Default::default() };
    let slots = engrammer_gpu::forward::EXPERT_CACHE_SLOTS;
    let mut sched = Scheduler::new(cfg);
    sched.submit(&m, Request { id: u64::MAX, prompt: prompt(999, 16), max_new: 4 }).unwrap();
    let mut junk = Vec::new();
    drain(&mut sched, &mut m, "warm", &mut junk);
    sched.stats = Default::default();
    sched.stats.min_free_vram = usize::MAX;
    m.set_prefill_profiling(true);
    if let Some(c) = m.expert_cache.as_ref() { c.reset_counters(&m.gpu).unwrap(); }
    let _ = m.take_prefill_profile();

    let plen = |j: usize| if j % 2 == 0 { 128 } else { 2048 };
    let snap0 = stats::snapshot();
    let t_lock0 = Instant::now();
    let mut submitted = 0usize;
    let mut fin = Vec::new();
    let mut log: Vec<(StepReport, f64)> = Vec::new();
    let mut stage: BTreeMap<&'static str, f64> = BTreeMap::new();
    let mut chunk_launches: Vec<u64> = Vec::new();
    let mut sched_cpu_ms = 0f64;
    let mut stall = 0;
    let t0 = Instant::now();
    while submitted < reqs || !sched.is_idle() {
        while submitted < reqs && sched.queued() + sched.active_len() < CONCURRENCY {
            sched.submit(&m, Request { id: submitted as u64, prompt: prompt(submitted, plen(submitted)), max_new: MAX_NEW }).unwrap();
            submitted += 1;
        }
        let l0 = stats::snapshot().launches;
        run_step(&mut sched, &mut m, "sweep", &mut stall, &mut log);
        let (rep, wall) = log.last().unwrap().clone();
        sched_cpu_ms += wall - rep.decode_ms - rep.prefill_ms;
        if rep.prefill_tokens > 0 {
            chunk_launches.push(stats::snapshot().launches - l0 - rep.decode_launches);
            for (n, v) in m.take_prefill_profile() {
                *stage.entry(n).or_insert(0.0) += v as f64;
            }
        } else {
            let _ = m.take_prefill_profile();
        }
        fin.extend(sched.take_finished());
    }
    let wall = t0.elapsed().as_secs_f64();
    let lock_wall = t_lock0.elapsed().as_secs_f64();
    let snap1 = stats::snapshot();
    let tokens: usize = fin.iter().map(|f| f.tokens.len()).sum();
    let chunks: Vec<f64> = log.iter().filter(|(r, _)| r.prefill_tokens > 0).map(|(r, _)| r.prefill_ms).collect();
    let mut cv = chunks.clone();
    let (ct, cw, nt, nw) = log.iter().fold((0usize, 0f64, 0usize, 0f64), |a, (r, w)| {
        if r.prefill_tokens > 0 { (a.0 + r.decode_b, a.1 + w, a.2, a.3) } else { (a.0, a.1, a.2 + r.decode_b, a.3 + w) }
    });
    let (hits, misses) = match m.expert_cache.as_ref() { Some(c) => c.counters(&m.gpu).unwrap(), None => (0, 0) };
    let mut ttft: Vec<f64> = fin.iter().map(|f| (f.first_token - f.arrived).as_secs_f64() * 1e3).collect();
    let st = &sched.stats;
    let nchunk = chunks.len().max(1) as f64;
    let stage_s: Vec<String> = stage.iter().map(|(n, v)| format!("{n}={:.1}", v / nchunk)).collect();
    println!("RUN mapped={mapped} slots={slots} ballast_target_mib={ballast_target_mib} free_open_mib={:.0} free_after_ballast_mib={:.0} \
open_s={open_s:.1} reqs={} tokens={tokens} wall_s={wall:.1} lock_held_s={lock_wall:.1} tok_s={:.2} \
max_active={} avg_decode_b={:.2} steps={} chunk_steps={} chunk_p50_ms={:.0} chunk_p90_ms={:.0} chunk_mean_ms={:.0} \
decode_tok_s_with_chunk={:.2} decode_tok_s_without_chunk={:.2} ttft_p50_ms={:.0} ttft_p90_ms={:.0} \
launches_per_chunk={} launches_per_step={:.1} syncs_per_step={:.2} h2d_mib={:.1} d2h_kib={:.1} \
expert_hits={hits} expert_misses={misses} sched_cpu_ms_per_step={:.2} deferred_vram={} deferred_pages={} \
stage_ms_per_chunk=[{}]",
             free_open as f64 / MIB as f64, free_after as f64 / MIB as f64, fin.len(), tokens as f64 / wall,
             st.max_active, st.decode_seq_sum as f64 / st.decode_steps.max(1) as f64, st.steps,
             log.iter().filter(|(r, _)| r.prefill_tokens > 0).count(),
             pct(&mut cv.clone(), 0.5), pct(&mut cv, 0.9), chunks.iter().sum::<f64>() / nchunk,
             ct as f64 / (cw / 1e3).max(1e-9), nt as f64 / (nw / 1e3).max(1e-9),
             pct(&mut ttft.clone(), 0.5), pct(&mut ttft, 0.9),
             chunk_launches.first().copied().unwrap_or(0), (snap1.launches - snap0.launches) as f64 / st.steps.max(1) as f64,
             (snap1.syncs - snap0.syncs) as f64 / st.steps.max(1) as f64,
             (snap1.h2d_bytes - snap0.h2d_bytes) as f64 / MIB as f64, (snap1.d2h_bytes - snap0.d2h_bytes) as f64 / 1024.0,
             sched_cpu_ms / st.steps.max(1) as f64, st.deferred_vram, st.deferred_pages, stage_s.join(" "));
    drop(ballast);
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "mixed".into());
    if mode == "sweep" {
        let a: Vec<usize> = std::env::args().skip(2).map(|x| x.parse().unwrap()).collect();
        sweep(a[0], a[1], a[2]);
        return;
    }
    let (mut m, cfg) = open_model();
    match mode.as_str() {
        "mixed" => mixed(&mut m, cfg),
        "interfere" => interfere(&mut m, cfg),
        "prefix" => prefix(&mut m, cfg),
        "profile" => profile(&mut m),
        other => panic!("unknown mode {other}"),
    }
}
