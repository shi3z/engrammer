//! Mapped-layer sweep of the production batched decode step (`GpuModel::decode_step_batched`, the path G4 measures).
//! One process = one configuration (mapped expert layers M, expert slots per mapped layer S): one open, then for each
//! batch B in the list: REPS reps of STEPS timed steps (each rep prefills B fresh sequences, WARMUP untimed steps),
//! then one event-mode pass (STEPS steps) for the fill_wait stage. Greedy, token ids only, CTX-token synthetic prompts.
//!
//! Usage: mapped_sweep <M> <S> <B,B,..>
//!   S = 0 selects dynamic sizing (`Sizing::expert_slots` None). Prints CONFIG, then per B one line: RESULT (fit),
//!   NOFIT (the step or its prefill failed: OOM or error; the remaining larger B are not run), or OPEN_FAIL (open failed).
//! Env: ENGRAMMER_GGUF_DIR (model dir), G4_STEPS (20), G4_WARMUP (16), G4_REPS (3).
//! Run under the GPU lock: flock $CLAUDE_JOB_DIR/tmp/gpu.lock target/release/examples/mapped_sweep M S B,..

use std::path::PathBuf;
use std::time::Instant;

use engrammer_backend_cuda::runtime::stats;
use engrammer_gpu::forward::{GpuModel, Limits, Sequence, Sizing};
use engrammer_gpu::moe_b;
use engrammer_gpu::opts::Opts;

const CTX: usize = 64;
const MIB: usize = 1 << 20;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn prefill(m: &mut GpuModel, j: usize) -> Result<(Sequence, u32), String> {
    let p: Vec<u32> = (0..CTX).map(|k| ((j * 7919 + k * 104729) % 200_000 + 100) as u32).collect();
    let mut s = m.new_sequence()?;
    let l = m.forward(&mut s, &p)?;
    Ok((s, argmax(&l)))
}

fn decode_once(m: &mut GpuModel, seqs: &mut [Sequence], toks: &mut Vec<u32>) -> Result<f64, String> {
    let t = Instant::now();
    let mut refs: Vec<&mut Sequence> = seqs.iter_mut().collect();
    let next = m.decode_step_batched(&mut refs, &toks[..], None)?;
    *toks = next;
    Ok(t.elapsed().as_secs_f64() * 1e3)
}

/// Fresh B sequences, `warm` untimed steps. Returns the live sequences and their next tokens.
fn start(m: &mut GpuModel, b: usize, warm: usize) -> Result<(Vec<Sequence>, Vec<u32>), String> {
    let mut seqs: Vec<Sequence> = Vec::new();
    let mut toks: Vec<u32> = Vec::new();
    for j in 0..b {
        let (s, t) = prefill(m, j)?;
        seqs.push(s);
        toks.push(t);
    }
    for _ in 0..warm {
        decode_once(m, &mut seqs, &mut toks)?;
    }
    Ok((seqs, toks))
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// Counters of one rep: mean step time (ms), expert misses and H2D bytes per step, device memory after the timed steps.
struct Rep {
    step_ms: f64,
    misses: f64,
    h2d_bytes: f64,
    free_after_mib: usize,
    used_after_mib: usize,
}

fn rep(m: &mut GpuModel, b: usize, steps: usize, warm: usize) -> Result<Rep, String> {
    let (mut seqs, mut toks) = start(m, b, warm)?;
    if let Some(c) = m.expert_cache.as_ref() {
        c.reset_counters(&m.gpu)?;
    }
    let s0 = stats::snapshot();
    let mut ms = Vec::with_capacity(steps);
    for _ in 0..steps {
        ms.push(decode_once(m, &mut seqs, &mut toks)?);
    }
    let s1 = stats::snapshot();
    let misses = match m.expert_cache.as_ref() {
        Some(c) => c.counters(&m.gpu)?.1 as f64 / steps as f64,
        None => 0.0,
    };
    let (free, total) = m.vram_free_total();
    for s in seqs.drain(..) {
        m.release_sequence(s)?;
    }
    Ok(Rep {
        step_ms: ms.iter().sum::<f64>() / steps as f64,
        misses,
        h2d_bytes: (s1.h2d_bytes - s0.h2d_bytes) as f64 / steps as f64,
        free_after_mib: free / MIB,
        used_after_mib: (total - free) / MIB,
    })
}

/// Stage names of the MoE block (moe_b marks, event mode): their sum is the MoE stage time of a step.
const MOE_NAMES: [&str; 11] = ["router", "top8", "group", "ptab", "issue", "shared", "fill_wait", "gate_up", "down", "combine", "moe"];

struct Profile {
    fill: f64,
    span: f64,
    moe: f64,
    moe_stages: Vec<(String, f64)>,
}

/// Event-mode pass: per step, the `fill_wait` stage (residual wait for the expert fill, after the shared-expert and the
/// resident-group overlap), the MoE stage (sum of the MoE stage intervals) and the GPU span (sum of all stage intervals).
/// Runs after the timed reps; not part of their timings.
fn fill_profile(m: &mut GpuModel, b: usize, steps: usize, warm: usize) -> Result<Profile, String> {
    let (mut seqs, mut toks) = start(m, b, warm)?;
    m.set_event_profiling(true)?;
    let (mut fill, mut span, mut moe) = (0.0, 0.0, 0.0);
    let mut per: Vec<(String, f64)> = Vec::new();
    for _ in 0..steps {
        decode_once(m, &mut seqs, &mut toks)?;
        for (n, v) in m.take_event_profile()? {
            span += v;
            if n == "fill_wait" {
                fill += v;
            }
            if MOE_NAMES.contains(&n) {
                moe += v;
                match per.iter_mut().find(|(k, _)| k == n) {
                    Some((_, acc)) => *acc += v,
                    None => per.push((n.to_string(), v)),
                }
            }
        }
    }
    m.set_event_profiling(false)?;
    for s in seqs.drain(..) {
        m.release_sequence(s)?;
    }
    let k = steps as f64;
    Ok(Profile {
        fill: fill / k,
        span: span / k,
        moe: moe / k,
        moe_stages: per.into_iter().map(|(n, v)| (n, v / k)).collect(),
    })
}

fn open(mapped: usize, slots: usize) -> Result<GpuModel, String> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 80, mapped_expert_layers: mapped };
    let sizing = Sizing { expert_slots: if slots == 0 { None } else { Some(slots) }, ..Default::default() };
    let mut m = GpuModel::open_sized(&shards, 0, limits, sizing)?;
    m.prepare_batched(32)?;
    Ok(m)
}

/// Average bytes of one expert (gate + up + down, over the mapped layers): one miss transfers about this much.
fn pair_bytes(m: &GpuModel) -> f64 {
    match m.expert_cache.as_ref() {
        Some(c) => {
            let n = c.n_layers();
            (0..n).map(|l| c.spec(l).expert_bytes() as f64).sum::<f64>() / n as f64
        }
        None => 0.0,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        println!("usage: h1_resident_sweep <M> <S|0> <B,B,..>");
        return;
    }
    // expert kernel set of moe_b: the only path left (0 = the baseline kernels; the experimental toggle was removed)
    let mode: u8 = 0;
    let mapped: usize = args[1].parse().expect("M");
    let slots: usize = args[2].parse().expect("S");
    let bs: Vec<usize> = args[3].split(',').map(|x| x.parse().expect("B")).collect();
    let steps = env_usize("G4_STEPS", 20);
    let warm = env_usize("G4_WARMUP", 16);
    let reps = env_usize("G4_REPS", 3);

    let t_open = Instant::now();
    let mut m = match open(mapped, slots) {
        Ok(m) => m,
        Err(e) => {
            println!("OPEN_FAIL {{\"M\":{mapped},\"S_requested\":{slots},\"error\":{:?}}}", e);
            return;
        }
    };
    let (free0, total) = m.vram_free_total();
    let slots_used = m.expert_slots;
    println!(
        "CONFIG {{\"M\":{mapped},\"S_requested\":{slots},\"S_used\":{slots_used},\"ctx\":{CTX},\"steps\":{steps},\"warmup\":{warm},\"reps\":{reps},\"expert_mode\":{mode},\"resident_first\":\"{}\",\"open_s\":{:.2},\"total_mib\":{},\"free_after_open_mib\":{},\"opts\":\"{:?}\"}}",
        std::env::var("ENGRAMMER_RESIDENT_FIRST").unwrap_or_else(|_| "default".into()),
        t_open.elapsed().as_secs_f64(),
        total / MIB,
        free0 / MIB,
        Opts::from_env()
    );

    for b in bs {
        let mut ms = Vec::new();
        let mut rs = Vec::new();
        let mut err = None;
        for _ in 0..reps {
            match rep(&mut m, b, steps, warm) {
                Ok(r) => {
                    ms.push(r.step_ms);
                    rs.push(r);
                }
                Err(e) => {
                    err = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = err {
            let (f, _) = m.vram_free_total();
            println!("NOFIT {{\"M\":{mapped},\"S_used\":{slots_used},\"B\":{b},\"free_now_mib\":{},\"error\":{:?}}}", f / MIB, e);
            break;
        }
        let med = median(&mut ms);
        let tps = b as f64 * 1e3 / med;
        let misses = rs.iter().map(|r| r.misses).sum::<f64>() / rs.len() as f64;
        let h2d = rs.iter().map(|r| r.h2d_bytes).sum::<f64>() / rs.len() as f64;
        let last = rs.last().unwrap();
        // event-mode passes (one per rep): the median over the passes of each per-step value
        let mut profs: Vec<Profile> = Vec::new();
        for _ in 0..reps {
            match fill_profile(&mut m, b, steps, warm) {
                Ok(p) => profs.push(p),
                Err(e) => println!("PROFILE_FAIL {{\"M\":{mapped},\"S_used\":{slots_used},\"B\":{b},\"error\":{:?}}}", e),
            }
        }
        let med_of = |f: &dyn Fn(&Profile) -> f64| -> f64 {
            let mut v: Vec<f64> = profs.iter().map(|p| f(p)).collect();
            if v.is_empty() { f64::NAN } else { median(&mut v) }
        };
        let fill_ms = med_of(&|p| p.fill);
        let span_ms = med_of(&|p| p.span);
        let moe_ms = med_of(&|p| p.moe);
        let fill_reps: Vec<String> = profs.iter().map(|p| format!("{:.3}", p.fill)).collect();
        let moe_reps: Vec<String> = profs.iter().map(|p| format!("{:.3}", p.moe)).collect();
        let stages: Vec<String> = profs
            .first()
            .map(|p| p.moe_stages.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>())
            .unwrap_or_default()
            .iter()
            .map(|n| {
                let mut v: Vec<f64> = profs
                    .iter()
                    .map(|p| p.moe_stages.iter().find(|(k, _)| k == n).map(|(_, x)| *x).unwrap_or(0.0))
                    .collect();
                format!("\"{}\":{:.3}", n, median(&mut v))
            })
            .collect();
        let per_rep: Vec<String> = rs.iter().map(|r| format!("{:.3}", r.step_ms)).collect();
        println!(
            "RESULT {{\"M\":{mapped},\"S_used\":{slots_used},\"B\":{b},\"expert_mode\":{mode},\"step_ms_median\":{med:.3},\"step_ms_reps\":[{}],\"tok_s\":{tps:.2},\"misses_per_step\":{misses:.1},\"h2d_bytes_per_step\":{h2d:.0},\"expert_pair_bytes_est_per_step\":{:.0},\"fill_wait_ms_per_step\":{fill_ms:.3},\"fill_wait_reps\":[{}],\"moe_stage_ms_per_step\":{moe_ms:.3},\"moe_stage_reps\":[{}],\"moe_stages_ms\":{{{}}},\"gpu_span_ms_per_step\":{span_ms:.3},\"free_after_mib\":{},\"used_after_mib\":{}}}",
            per_rep.join(","),
            misses * pair_bytes(&m),
            fill_reps.join(","),
            moe_reps.join(","),
            stages.join(","),
            last.free_after_mib,
            last.used_after_mib
        );
    }
}
