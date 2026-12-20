//! Serving benchmark of the production continuous-batching scheduler (`engrammer_gpu::sched`) with mixed input lengths:
//! request j has a prompt of 128, 2048 or 8192 tokens (j % 3), 64 new tokens, EOS disabled (every request generates 64).
//! Closed loop: at most `cap` requests queued + active at a time; N requests in total. Warm-up request not timed.
//!
//! Usage: serve_mix <M> <S|0> <cap> <N> <kv_pages> <chunk>
//!   M = mapped expert layers, S = expert slots per mapped layer (0 = dynamic sizing), cap = scheduler b_max (also the
//!   batched-step preparation), kv_pages = KV pool pages of 128 positions (a request reserves ceil((prompt+64)/128) pages),
//!   chunk = prompt tokens per prefill chunk (also the per-step prefill budget).
//! Output: one CONFIG line, then one SERVE {json} line (metrics), or OPEN_FAIL / PREPARE_FAIL / ABORT {json}.
//! Env: ENGRAMMER_GGUF_DIR (model dir). Run under the GPU lock.
use std::path::PathBuf;
use std::time::Instant;

use engrammer_gpu::forward::{GpuModel, Limits, Sizing};
use engrammer_gpu::sched::{Finished, Request, SchedConfig, Scheduler, StepReport, MIB};

const MAX_NEW: usize = 64;
const LENS: [usize; 3] = [128, 2048, 8192];
const MAX_STEPS: u64 = 200_000;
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

/// Percentile (nearest rank) of a list; NaN when empty.
fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// JSON number, or null for NaN / infinity.
fn jf(x: f64, prec: usize) -> String {
    if x.is_finite() { format!("{x:.prec$}") } else { "null".into() }
}

/// One scheduler step with a progress line on stderr and the stall guard.
fn step(sched: &mut Scheduler, m: &mut GpuModel, tag: &str, stall: &mut u64, log: &mut Vec<(StepReport, f64)>) -> Result<(), String> {
    let t = Instant::now();
    let rep = sched.step(m)?;
    let wall = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("[{tag}] step {} active {} queued {} admitted {} chunk_tok {} chunk_ms {:.0} decode_b {} decode_ms {:.1} finished {} refusal {:?} free {:.0} MiB",
              rep.step, rep.active_after, rep.queued_after, rep.admitted, rep.prefill_tokens, rep.prefill_ms, rep.decode_b,
              rep.decode_ms, rep.finished, rep.refusal, rep.free_vram as f64 / MIB as f64);
    let progress = rep.admitted > 0 || rep.prefill_tokens > 0 || rep.decode_b > 0 || rep.finished > 0;
    *stall = if progress { 0 } else { *stall + 1 };
    if *stall >= STALL_STEPS || sched.stats.steps > MAX_STEPS {
        return Err(format!("stall {} steps {} active {} queued {}", *stall, sched.stats.steps, rep.active_after, rep.queued_after));
    }
    log.push((rep, wall));
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        println!("usage: serve_mix <M> <S|0> <cap> <N> <kv_pages> <chunk>");
        return;
    }
    let mapped: usize = a[1].parse().expect("M");
    let slots: usize = a[2].parse().expect("S");
    let cap: usize = a[3].parse().expect("cap");
    let n: usize = a[4].parse().expect("N");
    let kv: usize = a[5].parse().expect("kv_pages");
    let chunk: usize = a[6].parse().expect("chunk");

    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: kv, mapped_expert_layers: mapped };
    let sizing = Sizing { expert_slots: if slots == 0 { None } else { Some(slots) }, ..Default::default() };
    let t_open = Instant::now();
    let mut m = match GpuModel::open_sized(&shards(), 0, limits, sizing) {
        Ok(m) => m,
        Err(e) => {
            println!("OPEN_FAIL {{\"M\":{mapped},\"S_requested\":{slots},\"cap\":{cap},\"kv_pages\":{kv},\"error\":{:?}}}", e);
            return;
        }
    };
    if let Err(e) = m.prepare_batched(cap) {
        println!("PREPARE_FAIL {{\"M\":{mapped},\"S_used\":{},\"cap\":{cap},\"error\":{:?}}}", m.expert_slots, e);
        return;
    }
    let (free0, total) = m.vram_free_total();
    let slots_used = m.expert_slots;
    println!(
        "CONFIG {{\"M\":{mapped},\"S_used\":{slots_used},\"cap\":{cap},\"N\":{n},\"kv_pages\":{kv},\"chunk\":{chunk},\"prefill_budget\":{chunk},\"max_new\":{MAX_NEW},\"lengths\":[128,2048,8192],\"open_s\":{:.2},\"total_mib\":{},\"free_after_open_mib\":{}}}",
        t_open.elapsed().as_secs_f64(),
        total / MIB,
        free0 / MIB
    );

    // admission floor as in serve_bench (the model leaves a few hundred MiB free); stop ids disabled
    let cfg = SchedConfig {
        b_max: cap,
        stop_ids: Vec::new(),
        vram_floor: 24 * MIB,
        seq_vram_bytes: 64 * MIB,
        chunk,
        prefill_budget: chunk,
        ..Default::default()
    };
    let mut sched = Scheduler::new(cfg);
    let mut junk = Vec::new();
    let mut stall = 0;
    let warm = (|| -> Result<(), String> {
        sched.submit(&m, Request { id: u64::MAX, prompt: prompt(999, 16), max_new: 4 })?;
        while !sched.is_idle() {
            step(&mut sched, &mut m, "warm", &mut stall, &mut junk)?;
            sched.take_finished();
        }
        Ok(())
    })();
    if let Err(e) = warm {
        println!("ABORT {{\"phase\":\"warmup\",\"M\":{mapped},\"S_used\":{slots_used},\"cap\":{cap},\"kv_pages\":{kv},\"error\":{:?}}}", e);
        return;
    }
    sched.stats = Default::default();
    sched.stats.min_free_vram = usize::MAX;

    let t0 = Instant::now();
    let mut submitted = 0usize;
    let mut prompt_tokens = 0usize;
    let mut fin: Vec<Finished> = Vec::new();
    let mut log = Vec::new();
    stall = 0;
    let mut err: Option<String> = None;
    while submitted < n || !sched.is_idle() {
        while submitted < n && sched.queued() + sched.active_len() < cap {
            let len = LENS[submitted % 3];
            if let Err(e) = sched.submit(&m, Request { id: submitted as u64, prompt: prompt(submitted, len), max_new: MAX_NEW }) {
                err = Some(e);
                break;
            }
            prompt_tokens += len;
            submitted += 1;
        }
        if err.is_some() {
            break;
        }
        if let Err(e) = step(&mut sched, &mut m, "mix", &mut stall, &mut log) {
            err = Some(e);
            break;
        }
        fin.extend(sched.take_finished());
    }
    let wall = t0.elapsed().as_secs_f64();
    let st = sched.stats.clone();
    if let Some(e) = err {
        println!("ABORT {{\"phase\":\"serve\",\"M\":{mapped},\"S_used\":{slots_used},\"cap\":{cap},\"N\":{n},\"kv_pages\":{kv},\"completed\":{},\"wall_s\":{wall:.2},\"error\":{:?}}}", fin.len(), e);
        return;
    }

    let tokens: usize = fin.iter().map(|f| f.tokens.len()).sum();
    let mut ttft: Vec<f64> = fin.iter().map(|f| (f.first_token - f.arrived).as_secs_f64() * 1e3).collect();
    let mut ttft_len: Vec<Vec<f64>> = vec![Vec::new(); 3];
    for f in &fin {
        ttft_len[(f.id % 3) as usize].push((f.first_token - f.arrived).as_secs_f64() * 1e3);
    }
    let mut itl: Vec<f64> = fin
        .iter()
        .flat_map(|f| f.times.windows(2).map(|w| (w[1] - w[0]).as_secs_f64() * 1e3).collect::<Vec<_>>())
        .collect();
    // per-sequence decode rate: tokens after the first over the time from first to last token
    let mut per_seq: Vec<f64> = fin
        .iter()
        .filter(|f| f.tokens.len() > 1)
        .map(|f| (f.tokens.len() - 1) as f64 / (f.done - f.first_token).as_secs_f64())
        .collect();
    let per_seq_mean = if per_seq.is_empty() { f64::NAN } else { per_seq.iter().sum::<f64>() / per_seq.len() as f64 };
    let per_seq_p50 = pct(&mut per_seq, 0.5);
    let prompt_done: usize = fin.iter().map(|f| LENS[(f.id % 3) as usize]).sum();
    let prefill_s = st.prefill_ms / 1e3;
    let prefill_rate = if prefill_s > 0.0 { prompt_done as f64 / prefill_s } else { f64::NAN };
    let min_free = if st.min_free_vram == usize::MAX { 0 } else { st.min_free_vram };
    let total_mib = total / MIB;
    let used_peak = total_mib.saturating_sub(min_free / MIB);
    let itl_n = itl.len();
    let (ttft50, ttft95) = (pct(&mut ttft.clone(), 0.5), pct(&mut ttft, 0.95));
    let by_len: Vec<String> = (0..3).map(|k| jf(pct(&mut ttft_len[k].clone(), 0.5), 1)).collect();
    println!(
        "SERVE {{\"M\":{mapped},\"S_used\":{slots_used},\"cap\":{cap},\"N\":{n},\"completed\":{},\"kv_pages\":{kv},\"chunk\":{chunk},\"tokens\":{tokens},\"prompt_tokens\":{prompt_tokens},\"wall_s\":{wall:.2},\"agg_tok_s\":{},\"per_seq_tok_s_p50\":{},\"per_seq_tok_s_mean\":{},\"ttft_ms_p50\":{},\"ttft_ms_p95\":{},\"ttft_ms_p50_by_len_128_2048_8192\":[{}],\"itl_ms_p50\":{},\"itl_ms_p95\":{},\"itl_n\":{itl_n},\"prefill_tok_s\":{},\"prefill_ms_total\":{:.0},\"prefill_chunks\":{},\"prefills_completed\":{},\"avg_decode_batch\":{},\"max_active\":{},\"steps\":{},\"deferred_pages\":{},\"deferred_vram\":{},\"vram_total_mib\":{total_mib},\"vram_free_after_open_mib\":{},\"vram_min_free_mib\":{},\"vram_used_peak_mib\":{used_peak}}}",
        fin.len(),
        jf(tokens as f64 / wall, 2),
        jf(per_seq_p50, 2),
        jf(per_seq_mean, 2),
        jf(ttft50, 1),
        jf(ttft95, 1),
        by_len.join(","),
        jf(pct(&mut itl.clone(), 0.5), 2),
        jf(pct(&mut itl, 0.95), 2),
        jf(prefill_rate, 1),
        st.prefill_ms,
        st.chunks,
        st.prefills,
        jf(st.decode_seq_sum as f64 / st.decode_steps.max(1) as f64, 2),
        st.max_active,
        st.steps,
        st.deferred_pages,
        st.deferred_vram,
        (free0 / MIB),
        min_free / MIB
    );
}
