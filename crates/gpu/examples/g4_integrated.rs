//! G4 integrated measurement of the production batched decode step (`GpuModel::decode_step_batched`), with the switches
//! of `opts.rs`. Greedy, token ids only, one new token per sequence per step, CTX-token synthetic prompts.
//!
//! Usage:
//!   g4_integrated base <B,B,..>        all switches on, one open; per B: REPS reps of STEPS timed steps (each rep prefills
//!                                      B fresh sequences, runs WARMUP untimed steps). Prints RESULT lines (median over reps).
//!   g4_integrated ablate <B,B,..>      one open; for each B: all on, then hc_fused off, lin_fused off, splitk off (each
//!                                      alone), with the same reps. Prints ABLATE lines.
//!   g4_integrated breakdown <B>        one open; STEPS steps wall time with no events, then STEPS steps with event-mode
//!                                      stage timing (`set_event_profiling`). Prints BREAKDOWN lines (mean per step).
//! Env: ENGRAMMER_GGUF_DIR (model dir), G4_MAPPED (mapped expert layers, 10), G4_SLOTS (expert slots per mapped layer,
//! 220; 0 = dynamic sizing, the fallback), G4_STEPS (20), G4_WARMUP (16), G4_REPS (3).
//! Run under the GPU lock: flock $CLAUDE_JOB_DIR/tmp/gpu.lock target/release/examples/g4_integrated ...

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use engrammer_backend_cuda::runtime::stats;
use engrammer_gpu::forward::{GpuModel, Limits, Sequence, Sizing};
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

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// Counters of one rep: step times (ms), expert misses and transfer per step, device memory after the run.
struct Rep {
    step_ms: f64,
    misses: f64,
    h2d_bytes: f64,
    free_after_mib: usize,
    used_after_mib: usize,
}

/// One rep at batch `b`: fresh sequences, warm-up, timed steps (host wall clock, each step ends with its sync).
fn rep(m: &mut GpuModel, b: usize, steps: usize, warm: usize) -> Result<Rep, String> {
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
    let mean = ms.iter().sum::<f64>() / steps as f64;
    Ok(Rep {
        step_ms: mean,
        misses,
        h2d_bytes: (s1.h2d_bytes - s0.h2d_bytes) as f64 / steps as f64,
        free_after_mib: free / MIB,
        used_after_mib: (total - free) / MIB,
    })
}

/// REPS reps; returns (median step ms, median tok/s, the reps).
fn measure(m: &mut GpuModel, b: usize, reps: usize, steps: usize, warm: usize) -> Result<(f64, f64, Vec<Rep>), String> {
    let mut rs = Vec::new();
    for _ in 0..reps {
        rs.push(rep(m, b, steps, warm)?);
    }
    let mut ms: Vec<f64> = rs.iter().map(|r| r.step_ms).collect();
    let med = median(&mut ms);
    Ok((med, b as f64 * 1e3 / med, rs))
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

/// Average bytes of one expert (gate + up + down, all mapped layers): one miss transfers this much.
fn pair_bytes(m: &GpuModel) -> f64 {
    match m.expert_cache.as_ref() {
        Some(c) => {
            let n = c.n_layers();
            (0..n).map(|l| c.spec(l).expert_bytes() as f64).sum::<f64>() / n as f64
        }
        None => 0.0,
    }
}

fn bs_arg(args: &[String]) -> Vec<usize> {
    args.get(2)
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![1, 4, 8, 16, 24, 32])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("");
    let mapped = env_usize("G4_MAPPED", 10);
    let slots = env_usize("G4_SLOTS", 220);
    let steps = env_usize("G4_STEPS", 20);
    let warm = env_usize("G4_WARMUP", 16);
    let reps = env_usize("G4_REPS", 3);
    let t_open = Instant::now();
    let mut m = match open(mapped, slots) {
        Ok(m) => m,
        Err(e) => {
            println!("OOM_OR_ERROR at open (mapped {mapped}, slots {slots}): {e}");
            return;
        }
    };
    let (free0, total) = m.vram_free_total();
    let slots_used = m.expert_slots;
    println!(
        "CONFIG {{\"mode\":\"{mode}\",\"mapped\":{mapped},\"slots_requested\":{slots},\"slots_used\":{slots_used},\"ctx\":{CTX},\"steps\":{steps},\"warmup\":{warm},\"reps\":{reps},\"open_s\":{:.2},\"total_mib\":{},\"free_after_open_mib\":{},\"opts_default\":\"{:?}\"}}",
        t_open.elapsed().as_secs_f64(),
        total / MIB,
        free0 / MIB,
        Opts::from_env()
    );
    match mode {
        "base" => {
            for b in bs_arg(&args) {
                match measure(&mut m, b, reps, steps, warm) {
                    Ok((med, tps, rs)) => {
                        let misses = rs.iter().map(|r| r.misses).sum::<f64>() / rs.len() as f64;
                        let h2d = rs.iter().map(|r| r.h2d_bytes).sum::<f64>() / rs.len() as f64;
                        let per_rep: Vec<String> = rs.iter().map(|r| format!("{:.3}", r.step_ms)).collect();
                        let last = rs.last().unwrap();
                        println!(
                            "RESULT {{\"B\":{b},\"step_ms_median\":{med:.3},\"step_ms_reps\":[{}],\"tok_s\":{tps:.2},\"misses_per_step\":{misses:.1},\"transfer_bytes_per_step\":{:.0},\"h2d_bytes_per_step\":{h2d:.0},\"free_after_mib\":{},\"used_after_mib\":{}}}",
                            per_rep.join(","),
                            misses * pair_bytes(&m),
                            last.free_after_mib,
                            last.used_after_mib
                        );
                    }
                    Err(e) => {
                        let (f, _) = m.vram_free_total();
                        println!("OOM_OR_ERROR at B={b}: free now {} MiB; {e}", f / MIB);
                        break;
                    }
                }
            }
        }
        "ablate" => {
            let all = Opts::default();
            let configs: [(&str, Opts); 4] = [
                ("all_on", all),
                ("hc_fused_off", Opts { hc_fused: false, ..all }),
                ("lin_fused_off", Opts { lin_fused: false, ..all }),
                ("splitk_off", Opts { splitk: false, ..all }),
            ];
            for b in bs_arg(&args) {
                for (name, o) in configs.iter() {
                    m.set_opts(*o).expect("set_opts");
                    match measure(&mut m, b, reps, steps, warm) {
                        Ok((med, tps, rs)) => {
                            let per_rep: Vec<String> = rs.iter().map(|r| format!("{:.3}", r.step_ms)).collect();
                            println!("ABLATE {{\"B\":{b},\"config\":\"{name}\",\"step_ms_median\":{med:.3},\"step_ms_reps\":[{}],\"tok_s\":{tps:.2}}}",
                                     per_rep.join(","));
                        }
                        Err(e) => {
                            println!("OOM_OR_ERROR at B={b} config {name}: {e}");
                            return;
                        }
                    }
                }
            }
            m.set_opts(all).expect("set_opts");
        }
        "breakdown" => {
            let b = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(24);
            let mut seqs: Vec<Sequence> = Vec::new();
            let mut toks: Vec<u32> = Vec::new();
            for j in 0..b {
                let (s, t) = prefill(&mut m, j).expect("prefill");
                seqs.push(s);
                toks.push(t);
            }
            for _ in 0..warm {
                decode_once(&mut m, &mut seqs, &mut toks).expect("warm");
            }
            // (1) wall time, no events
            let mut wall = Vec::new();
            for _ in 0..steps {
                wall.push(decode_once(&mut m, &mut seqs, &mut toks).expect("step"));
            }
            let wall_mean = wall.iter().sum::<f64>() / steps as f64;
            // (2) event-mode stage chain
            m.set_event_profiling(true).expect("ev on");
            let mut acc: BTreeMap<&'static str, f64> = BTreeMap::new();
            let mut span = 0.0;
            let mut ev_wall = 0.0;
            for _ in 0..steps {
                ev_wall += decode_once(&mut m, &mut seqs, &mut toks).expect("ev step");
                for (n, v) in m.take_event_profile().expect("take") {
                    *acc.entry(n).or_insert(0.0) += v;
                    span += v;
                }
            }
            m.set_event_profiling(false).expect("ev off");
            let per: Vec<String> = acc
                .iter()
                .map(|(n, v)| format!("{{\"stage\":\"{n}\",\"ms\":{:.3}}}", v / steps as f64))
                .collect();
            println!(
                "BREAKDOWN {{\"B\":{b},\"wall_ms_no_events\":{wall_mean:.3},\"wall_ms_with_events\":{:.3},\"gpu_span_ms\":{:.3},\"host_minus_span_ms\":{:.3},\"stages\":[{}]}}",
                ev_wall / steps as f64,
                span / steps as f64,
                wall_mean - span / steps as f64,
                per.join(",")
            );
            for s in seqs.drain(..) {
                m.release_sequence(s).expect("release");
            }
        }
        _ => println!("usage: g4_integrated base|ablate|breakdown <B,..>"),
    }
}
