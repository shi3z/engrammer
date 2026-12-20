//! Stage breakdown and logit checks of the batched decode step (`GpuModel::decode_step_batched`).
//!
//! Usage: step_breakdown stages <mapped_expert_layers> <B> [steps]
//!     Event-mode stage timing on the compute stream (no host sync inside the step; `set_event_profiling`). Prints the
//!     stage chain per step (ms, mean over `steps` after warm-up), the category sums, and the host wall time per step
//!     measured in a separate pass without events.
//!   step_breakdown logits <mapped_expert_layers> <B> [steps]
//!     Split-K on against off on the same teacher-forced tokens: two groups of B sequences with the same prompt, one
//!     stepped with `set_splitk(true)`, one with `set_splitk(false)`. Prints per step the relative L2 and the max abs
//!     difference of the logits (all rows), and the top-20 KL of both groups against the saved CPU reference
//!     (docs/quality/ref/multi_planets_t0.json, teacher-forced through its gen_ids; KL over its 32 recorded positions,
//!     restricted to the reference top-20 and renormalised on both sides).
//!   step_breakdown time <mapped_expert_layers> <B,B,..> [steps=20] [reps=3]
//!     Wall time per step (host, `decode_step_batched`, each step ends with its sync) for three dense GEMM dispatches in
//!     one process, interleaved per rep: `plain` (gemm_b, ks = 1: the pre-integration path), `splitk` (the dispatcher,
//!     production), `tile` (Path::Tile at B > 8). Prints the median over reps of the per-step mean, and tok/s.
//! Env: ENGRAMMER_GGUF_DIR (model directory). SB_SLOTS=n fixes the expert slots per mapped layer (Sizing::expert_slots;
//! unset = automatic default sizing, which leaves a 512 MiB margin for the sequences). Run under the GPU lock.
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use engrammer_gpu::forward::{GpuModel, Limits, Sequence, Sizing};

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

fn synthetic_prompt(j: usize) -> Vec<u32> {
    (0..CTX).map(|k| ((j * 7919 + k * 104729) % 200_000 + 100) as u32).collect()
}

/// Stage name -> category of the breakdown (intervals are disjoint, so the categories add up to the step).
fn category(name: &str) -> &'static str {
    match name {
        "router" | "top8" | "group" | "ptab" | "issue" | "fill_wait" | "gate_up" | "down" | "combine" => "MoE experts",
        "shared" => "shared expert",
        "lin_attn" => "linear attention",
        "full_attn" => "full attention",
        "hc_mix" => "hc mixes",
        "attn_combine" | "moe_combine" => "residual combine",
        "head" => "LM head",
        "ple_stage" | "ple_apply" => "PLE",
        "sample" => "sampling",
        "moe" => "MoE (legacy per-pair)",
        _ => "dispatch (host prologue, H2D, d2h)",
    }
}

fn open(mapped: usize, slots: Option<usize>) -> Result<GpuModel, String> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 80, mapped_expert_layers: mapped };
    let sizing = Sizing { expert_slots: slots, ..Sizing::default() };
    let mut m = GpuModel::open_sized(&shards, 0, limits, sizing)?;
    m.prepare_batched(32)?;
    Ok(m)
}

fn stages(m: &mut GpuModel, b: usize, steps: usize) -> Result<(), String> {
    let mut seqs: Vec<Sequence> = Vec::new();
    let mut toks: Vec<u32> = Vec::new();
    for j in 0..b {
        let mut s = m.new_sequence()?;
        let l = m.forward(&mut s, &synthetic_prompt(j))?;
        toks.push(argmax(&l));
        seqs.push(s);
    }
    let one = |m: &mut GpuModel, seqs: &mut Vec<Sequence>, toks: &mut Vec<u32>| -> Result<(), String> {
        let mut refs: Vec<&mut Sequence> = seqs.iter_mut().collect();
        *toks = m.decode_step_batched(&mut refs, toks, None)?;
        Ok(())
    };
    for _ in 0..WARMUP {
        one(m, &mut seqs, &mut toks)?;
    }
    // wall time per step, no stage recording
    let t0 = Instant::now();
    for _ in 0..steps {
        one(m, &mut seqs, &mut toks)?;
    }
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
    // event-mode stage intervals
    m.set_event_profiling(true)?;
    for _ in 0..steps {
        one(m, &mut seqs, &mut toks)?;
    }
    let ivs = m.take_event_profile()?;
    m.set_event_profiling(false)?;
    // chain order = first appearance; sums per name over the steps
    let mut order: Vec<&'static str> = Vec::new();
    let mut sum: BTreeMap<&'static str, f64> = BTreeMap::new();
    for (n, ms) in &ivs {
        if !order.contains(n) {
            order.push(n);
        }
        *sum.entry(n).or_insert(0.0) += ms;
    }
    let total: f64 = sum.values().sum::<f64>() / steps as f64;
    println!("STAGES B={b} steps={steps} wall_ms_per_step={wall_ms:.3} gpu_chain_ms_per_step={total:.3}");
    println!("| stage (chain order) | category | ms/step | share of chain |");
    println!("|---|---|---|---|");
    let mut cat: BTreeMap<&'static str, f64> = BTreeMap::new();
    for n in &order {
        let ms = sum[n] / steps as f64;
        *cat.entry(category(n)).or_insert(0.0) += ms;
        println!("| {n} | {} | {ms:.3} | {:.1}% |", category(n), 100.0 * ms / total);
    }
    println!("| category | ms/step | share |");
    println!("|---|---|---|");
    let mut cv: Vec<_> = cat.into_iter().collect();
    cv.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    for (c, ms) in cv {
        println!("| {c} | {ms:.3} | {:.1}% |", 100.0 * ms / total);
    }
    for s in seqs.drain(..) {
        m.release_sequence(s)?;
    }
    Ok(())
}

/// Reference export of docs/quality/ref/multi_planets_t0.json as text (lines `P ids`, `G ids`, `R i id:logprob x20`),
/// made with python from the JSON (the workspace has no JSON crate). Path: env REF_TXT.
fn names_of(v: usize) -> &'static str {
    ["plain", "splitk", "tile"][v]
}

fn time_mode(m: &mut GpuModel, bs: &[usize], steps: usize, reps: usize) -> Result<(), String> {
    println!("| B | plain ms/step | splitk ms/step | tile ms/step | plain tok/s | splitk tok/s | tile tok/s | splitk vs plain | tile vs splitk |");
    println!("|---|---|---|---|---|---|---|---|---|");
    for &b in bs {
        let mut seqs: Vec<Sequence> = Vec::new();
        let mut toks: Vec<u32> = Vec::new();
        for j in 0..b {
            let mut s = m.new_sequence()?;
            let l = m.forward(&mut s, &synthetic_prompt(j))?;
            toks.push(argmax(&l));
            seqs.push(s);
        }
        let mut step = |m: &mut GpuModel, seqs: &mut Vec<Sequence>, toks: &mut Vec<u32>| -> Result<(), String> {
            let mut refs: Vec<&mut Sequence> = seqs.iter_mut().collect();
            *toks = m.decode_step_batched(&mut refs, toks, None)?;
            Ok(())
        };
        for _ in 0..WARMUP {
            step(m, &mut seqs, &mut toks)?;
        }
        // variant 0 = plain, 1 = splitk, 2 = tile; SB_VARIANTS=plain,splitk,tile selects some of them (one process each)
        let names = std::env::var("SB_VARIANTS").unwrap_or_else(|_| "plain,splitk,tile".into());
        let vs: Vec<usize> = names.split(',').map(|n| match n { "plain" => 0, "splitk" => 1, _ => 2 }).collect();
        let mut per: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for _ in 0..reps {
            for &v in &vs {
                m.set_splitk(v == 1)?;
                m.set_dense_tile(v == 2)?;
                for _ in 0..2 {
                    step(m, &mut seqs, &mut toks)?;
                }
                if let Some(c) = m.expert_cache.as_ref() {
                    c.reset_counters(&m.gpu)?;
                }
                let t0 = Instant::now();
                for _ in 0..steps {
                    step(m, &mut seqs, &mut toks)?;
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / steps as f64;
                let misses = match m.expert_cache.as_ref() {
                    Some(c) => c.counters(&m.gpu)?.1 as f64 / steps as f64,
                    None => 0.0,
                };
                println!("REP B={b} variant={} ms_per_step={ms:.2} expert_misses_per_step={misses:.1}", names_of(v));
                per[v].push(ms);
            }
        }
        m.set_splitk(true)?;
        m.set_dense_tile(false)?;
        let med = |v: &Vec<f64>| {
            if v.is_empty() {
                return f64::NAN;
            }
            let mut x = v.clone();
            x.sort_by(|a, b| a.partial_cmp(b).unwrap());
            x[x.len() / 2]
        };
        let (p, q, t) = (med(&per[0]), med(&per[1]), med(&per[2]));
        let (p, q, t) = (if per[0].is_empty() { f64::NAN } else { p }, if per[1].is_empty() { f64::NAN } else { q },
                         if per[2].is_empty() { f64::NAN } else { t });
        let tps = |ms: f64| b as f64 * 1000.0 / ms;
        println!("| {b} | {p:.2} | {q:.2} | {t:.2} | {:.1} | {:.1} | {:.1} | {:.3}x | {:.3}x |", tps(p), tps(q), tps(t),
                 p / q, q / t);
        println!("TIME_RAW B={b} plain={:?} splitk={:?} tile={:?}", per[0], per[1], per[2]);
        for s in seqs.drain(..) {
            m.release_sequence(s)?;
        }
    }
    Ok(())
}

fn ref_positions() -> Result<(Vec<u32>, Vec<Vec<(u32, f64)>>, Vec<u32>), String> {
    let path = std::env::var("REF_TXT").map_err(|_| "set REF_TXT to the text export of multi_planets_t0.json")?;
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
    let (mut prompt, mut gen, mut pos) = (Vec::new(), Vec::new(), Vec::new());
    let mut rows: Vec<(usize, Vec<(u32, f64)>)> = Vec::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("P") => prompt = it.map(|x| x.parse().unwrap()).collect(),
            Some("G") => gen = it.map(|x| x.parse().unwrap()).collect(),
            Some("R") => {
                let i: usize = it.next().unwrap().parse().unwrap();
                let top = it.map(|kv| {
                    let (a, b) = kv.split_once(':').unwrap();
                    (a.parse().unwrap(), b.parse().unwrap())
                }).collect();
                rows.push((i, top));
            }
            _ => {}
        }
    }
    pos.resize(rows.iter().map(|r| r.0 + 1).max().unwrap_or(0), 0);
    let mut by_pos = vec![Vec::new(); pos.len()];
    for (i, top) in rows {
        by_pos[i] = top;
    }
    Ok((prompt, by_pos, gen))
}

/// Top-20 KL(P_ref || Q_gpu) at one position, both restricted to the reference top-20 and renormalised.
fn kl_top20(refs: &[(u32, f64)], logits: &[f32]) -> f64 {
    let lse = {
        let m = logits.iter().cloned().fold(f32::MIN, f32::max) as f64;
        m + logits.iter().map(|&x| ((x as f64) - m).exp()).sum::<f64>().ln()
    };
    let p: Vec<f64> = refs.iter().map(|&(_, lp)| lp.exp()).collect();
    let ps: f64 = p.iter().sum();
    let q: Vec<f64> = refs.iter().map(|&(id, _)| logits[id as usize] as f64 - lse).collect();
    let qmax = q.iter().cloned().fold(f64::MIN, f64::max);
    let qe: Vec<f64> = q.iter().map(|x| (x - qmax).exp()).collect();
    let qs: f64 = qe.iter().sum();
    p.iter().zip(qe.iter()).map(|(&pi, &qi)| {
        let pn = pi / ps;
        let qn = qi / qs;
        pn * (pn / qn).ln()
    }).sum()
}

fn logits_check(m: &mut GpuModel, b: usize, steps: usize) -> Result<(), String> {
    let (prompt, refpos, gen) = ref_positions()?;
    // group A (split-K on) and group B (split-K off): B identical sequences each, same prompt and forced tokens
    let mut ga: Vec<Sequence> = Vec::new();
    let mut gb: Vec<Sequence> = Vec::new();
    let mut first: Option<Vec<f32>> = None;
    for _ in 0..b {
        let mut s = m.new_sequence()?;
        let l = m.forward(&mut s, &prompt)?;
        first.get_or_insert(l);
        ga.push(s);
        let mut s = m.new_sequence()?;
        m.forward(&mut s, &prompt)?;
        gb.push(s);
    }
    let n = steps.min(gen.len() - 1);
    let mut max_rel = 0f64;
    let mut max_abs = 0f32;
    let mut kl_a = Vec::new();
    let mut kl_b = Vec::new();
    let mut top1_agree = 0usize; // over positions 1.. (position 0 is the prefill, identical in both groups)
    // position 0 = the prefill logits (identical in both groups; not affected by split-K)
    let first = first.ok_or("no prefill logits")?;
    if let Some(p) = refpos.first().filter(|p| !p.is_empty()) {
        kl_a.push(kl_top20(p, &first));
        kl_b.push(kl_top20(p, &first));
    }
    let mut ta = vec![gen[0]; b];
    let mut tb = vec![gen[0]; b];
    for i in 0..n {
        // teacher forcing: the step at index i feeds gen[i]; its logits predict position i + 1
        m.set_splitk(true)?;
        let mut ra: Vec<&mut Sequence> = ga.iter_mut().collect();
        let (_ia, la) = m.decode_step_batched_logits(&mut ra, &ta)?;
        m.set_splitk(false)?;
        let mut rb: Vec<&mut Sequence> = gb.iter_mut().collect();
        let (_ib, lb) = m.decode_step_batched_logits(&mut rb, &tb)?;
        let (a, bb) = (&la[0], &lb[0]);
        let mut num = 0f64;
        let mut den = 0f64;
        for r in 0..b {
            for (x, y) in la[r].iter().zip(lb[r].iter()) {
                let d = (*x as f64) - (*y as f64);
                num += d * d;
                den += (*y as f64) * (*y as f64);
                max_abs = max_abs.max((*x - *y).abs());
            }
        }
        max_rel = max_rel.max((num / den).sqrt());
        println!("STEP {i} rel_l2={:.3e} max_abs={:.3e}", (num / den).sqrt(),
                 la[0].iter().zip(lb[0].iter()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max));
        if let Some(p) = refpos.get(i + 1).filter(|p| !p.is_empty()) {
            kl_a.push(kl_top20(p, a));
            kl_b.push(kl_top20(p, bb));
            if argmax(a) == argmax(bb) {
                top1_agree += 1;
            }
        }
        for r in 0..b {
            ta[r] = gen[i + 1];
            tb[r] = gen[i + 1];
        }
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    println!("LOGITS B={b} steps={n} rel_l2_max_over_steps={max_rel:.3e} max_abs_over_steps={max_abs:.3e}");
    println!("KL_TOP20 positions={} split_on_mean={:.4e} split_on_max={:.4e} split_off_mean={:.4e} split_off_max={:.4e} top1_split_vs_unsplit_agree={}/{}",
             kl_a.len(), mean(&kl_a), kl_a.iter().cloned().fold(0.0, f64::max), mean(&kl_b),
             kl_b.iter().cloned().fold(0.0, f64::max), top1_agree, kl_a.len() - 1);
    for s in ga.drain(..).chain(gb.drain(..)) {
        m.release_sequence(s)?;
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("stages");
    let mapped: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    let b: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(24);
    let steps: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(8);
    // time mode: positional arguments are mapped, B list, steps, reps (B list at args[3])
    let slots: Option<usize> = std::env::var("SB_SLOTS").ok().and_then(|v| v.parse().ok());
    let mut m = open(mapped, slots).expect("open");
    let (free, total) = m.vram_free_total();
    println!("config: mapped {mapped}, device used {} MiB of {} MiB, splitk env {:?}", (total - free) >> 20, total >> 20,
             std::env::var("ENGRAMMER_SPLITK").ok());
    match mode {
        "logits" => logits_check(&mut m, b, steps).expect("logits"),
        "time" => {
            let bs: Vec<usize> = args[3].split(',').map(|x| x.parse().unwrap()).collect();
            let steps: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(20);
            let reps: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(3);
            time_mode(&mut m, &bs, steps, reps).expect("time")
        }
        _ => stages(&mut m, b, steps).expect("stages"),
    }
}
