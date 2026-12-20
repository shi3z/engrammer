//! Serving benchmark of the continuous-batching scheduler (`engrammer_gpu::sched`).
//!
//! Closed-loop steady load: the driver keeps 8 requests outstanding (queued or active); each finished request is
//! replaced at once. Every request has a 128-token prompt (synthetic ids) and 64 new tokens; EOG is disabled so each
//! request produces exactly 64 tokens. A 16-token warm-up request runs first and is not timed.
//! Reports: aggregate and per-sequence tokens/s, TTFT per request, steps, average decode batch, launches and host
//! syncs per step (runtime counters), prefill cost, VRAM free.
//!
//! Run: `flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example serve_bench -- [total_requests]`
//! Default total_requests = 24 (three waves of 8). Model directory: env `ENGRAMMER_GGUF_DIR`.
use std::path::PathBuf;
use std::time::Instant;

use engrammer_gpu::forward::{GpuModel, Limits};
use engrammer_gpu::sched::{self, Request, SchedConfig, Scheduler, MIB};

const CONCURRENCY: usize = 8;
const PROMPT: usize = 128;
const MAX_NEW: usize = 64;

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

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

/// One scheduler step with a progress line on stderr. Counts consecutive steps without progress (no admission, prefill,
/// decode or finish); aborts with the admission refusal reason after STALL_STEPS of them.
fn run_step(sched: &mut Scheduler, m: &mut GpuModel, tag: &str, stall: &mut u64) -> sched::StepReport {
    let rep = sched.step(m).expect("scheduler step");
    eprintln!("[{tag}] step {} active {} queued {} admitted {} prefill_tok {} decode_b {} finished {} refusal {:?} free {:.0} MiB decode_ms {:.1}",
              rep.step, rep.active_after, rep.queued_after, rep.admitted, rep.prefill_tokens, rep.decode_b, rep.finished,
              rep.refusal, rep.free_vram as f64 / MIB as f64, rep.decode_ms);
    let progress = rep.admitted > 0 || rep.prefill_tokens > 0 || rep.decode_b > 0 || rep.finished > 0;
    *stall = if progress { 0 } else { *stall + 1 };
    if *stall >= 50 {
        eprintln!("ABORT: no progress for 50 steps; active {} queued {} refusal {:?} free {:.0} MiB",
                  rep.active_after, rep.queued_after, rep.refusal, rep.free_vram as f64 / MIB as f64);
        std::process::exit(2);
    }
    rep
}

fn main() {
    let total: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(24);
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 64, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards(), 0, limits).expect("open model");
    m.prepare_batched(CONCURRENCY).expect("prepare_batched");
    let (free0, total_mem) = m.vram_free_total();
    println!("model open: VRAM free {:.0} MiB of {:.0} MiB, mapped expert layers {}",
             free0 as f64 / MIB as f64, total_mem as f64 / MIB as f64, limits.mapped_expert_layers);

    let cfg = SchedConfig { b_max: CONCURRENCY, stop_ids: Vec::new(), ..Default::default() };
    let mut sched = Scheduler::new(cfg);

    // hard limits: the loop can never run forever
    const MAX_STEPS: u64 = 5000;
    const STALL_STEPS: u64 = 50;

    // warm-up (not timed)
    sched.submit(&m, Request { id: u64::MAX, prompt: prompt(999, 16), max_new: 4 }).unwrap();
    let mut stall = 0u64;
    while !sched.is_idle() {
        let rep = run_step(&mut sched, &mut m, "warm-up", &mut stall);
        if sched.stats.steps > MAX_STEPS { panic!("warm-up exceeded {MAX_STEPS} steps"); }
        let _ = rep;
    }
    sched.take_finished();
    sched.stats = Default::default();
    sched.stats.min_free_vram = usize::MAX;

    // closed loop: keep CONCURRENCY requests outstanding until `total` have been submitted
    let t0 = Instant::now();
    let mut submitted = 0usize;
    let mut fin = Vec::new();
    stall = 0;
    while submitted < total || !sched.is_idle() {
        while submitted < total && sched.queued() + sched.active_len() < CONCURRENCY {
            sched.submit(&m, Request { id: submitted as u64, prompt: prompt(submitted, PROMPT), max_new: MAX_NEW }).unwrap();
            submitted += 1;
        }
        run_step(&mut sched, &mut m, "bench", &mut stall);
        fin.extend(sched.take_finished());
        if sched.stats.steps > MAX_STEPS {
            eprintln!("ABORT: exceeded {MAX_STEPS} steps; finished {} of {total}", fin.len());
            std::process::exit(2);
        }
    }
    let wall = t0.elapsed().as_secs_f64();
    let (free1, _) = m.vram_free_total();

    let tokens: usize = fin.iter().map(|f| f.tokens.len()).sum();
    let mut ttft: Vec<f64> = fin.iter().map(|f| (f.first_token - f.arrived).as_secs_f64() * 1e3).collect();
    // per-sequence rate after the first token: (tokens - 1) / (done - first token)
    let per_seq: Vec<f64> = fin.iter()
        .map(|f| (f.tokens.len() - 1) as f64 / (f.done - f.first_token).as_secs_f64())
        .collect();
    let st = &sched.stats;
    let steps = st.steps as f64;
    let dsteps = st.decode_steps.max(1) as f64;
    let prefill_per_req = st.prefill_ms / st.prefills.max(1) as f64;
    let ttft_max = ttft.iter().cloned().fold(0.0, f64::max);
    println!("requests {} (tokens {}), wall {:.2} s, concurrency {}", fin.len(), tokens, wall, CONCURRENCY);
    println!("aggregate tokens/s {:.2}", tokens as f64 / wall);
    println!("per-sequence tokens/s (median) {:.2}, mean {:.2}", median(&mut per_seq.clone()),
             per_seq.iter().sum::<f64>() / per_seq.len() as f64);
    println!("TTFT ms: median {:.1}, max {:.1}", median(&mut ttft), ttft_max);
    println!("prefill: {} prompts, {:.1} ms each (128 tokens)", st.prefills, prefill_per_req);
    println!("steps {}, decode steps {}, average decode batch {:.2}, max batch {}, max active {}",
             st.steps, st.decode_steps, st.decode_seq_sum as f64 / dsteps, st.max_batch, st.max_active);
    println!("per scheduler step: launches {:.1}, host syncs {:.2}", st.launches as f64 / steps, st.syncs as f64 / steps);
    println!("per decode step (decode call only): launches {:.1}, host syncs {:.2}",
             st.decode_launches as f64 / dsteps, st.decode_syncs as f64 / dsteps);
    println!("decode time per step {:.2} ms, prefill time total {:.1} ms",
             st.decode_ms / dsteps, st.prefill_ms);
    println!("VRAM free: after open {:.0} MiB, end {:.0} MiB, min at step boundaries {:.0} MiB",
             free0 as f64 / MIB as f64, free1 as f64 / MIB as f64, st.min_free_vram as f64 / MIB as f64);
    println!("prefix hits (detected, not shared) {}, shareable tokens {}", st.prefix_hits, st.prefix_shareable_tokens);
}
