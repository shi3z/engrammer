//! C5 on the real model: page residency with the indexer-selection hook, 8K needle retrieval, one decode sequence.
//! Usage: page_residency_eval [--prompts N] [--budget-frac F] [--out PATH]
//! For each needle prompt (8 depths, early/middle/late) and each configuration:
//!   full        hook off (the reference; every page resident)
//!   hook-all    hook on, every page resident (must equal full bit for bit)
//!   lru, recency, importance, engram: hook on, budget = F * pages (default 0.5), greedy 32 tokens, needle success
//! Identity checks on prompt 0: hook-all and evict+restore-every-step, all logits bit-identical to full.
//! Logit drift: LRU teacher-forced on the reference tokens, logits compared with full, per prompt.
//! Env `ENGRAMMER_GGUF_DIR` overrides the model directory. Writes JSON to --out (default docs/measurements/...).
use std::path::PathBuf;
use std::time::Instant;

use engrammer_gpu::forward::{GpuModel, Limits};
use engrammer_gpu::vce::{BoundaryReport, ResidentPolicy};
use engrammer_tokenizer::{chat, Tokenizer};

const CTX: usize = 8192;
const GEN: usize = 32;
const PAGE: usize = 128;
const KV_PAGES: usize = 80;
const DEPTHS: [(f64, &str); 8] = [(0.05, "early"), (0.15, "early"), (0.3, "early"), (0.42, "middle"),
                                  (0.55, "middle"), (0.68, "late"), (0.8, "late"), (0.93, "late")];
const VAULTS: [&str; 8] = ["amber", "birch", "cobalt", "dune", "ember", "fjord", "garnet", "harbor"];

#[derive(Clone, Copy)]
enum Mode {
    Off,
    Hook { policy: ResidentPolicy, budget: usize, cycle: bool },
}

struct RunOut {
    ids: Vec<u32>,
    logits: Vec<Vec<f32>>,
    reps: Vec<BoundaryReport>,
    prefill_s: f64,
    decode_s: f64,
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn run(m: &mut GpuModel, toks: &[u32], mode: Mode, forced: Option<&[u32]>) -> Result<RunOut, String> {
    let mut seq = m.new_sequence()?;
    let t0 = Instant::now();
    let mut logits = Vec::new();
    for chunk in toks.chunks(256) {
        logits = m.forward(&mut seq, chunk)?;
    }
    let prefill_s = t0.elapsed().as_secs_f64();
    let mut drv = match mode {
        Mode::Off => None,
        Mode::Hook { policy, budget, .. } => Some(m.residency_enable(&mut seq, policy, budget, 8)?),
    };
    let cycle = matches!(mode, Mode::Hook { cycle: true, .. });
    let (mut ids, mut all, mut reps) = (Vec::new(), Vec::new(), Vec::new());
    let t1 = Instant::now();
    for s in 0..GEN {
        let id = match forced {
            Some(f) => f[s],
            None => argmax(&logits),
        };
        ids.push(argmax(&logits));
        logits = m.forward(&mut seq, &[id])?;
        all.push(logits.clone());
        if let Some(d) = drv.as_mut() {
            reps.push(m.residency_boundary(&mut seq, d, cycle)?);
        }
    }
    let decode_s = t1.elapsed().as_secs_f64();
    if drv.is_some() {
        m.residency_end(seq)?;
    } else {
        m.release_sequence(seq)?;
    }
    Ok(RunOut { ids, logits: all, reps, prefill_s, decode_s })
}

/// Filler lines with one needle line at `depth`; the chat-wrapped prompt is at most CTX - GEN tokens.
fn needle_prompt(tok: &Tokenizer, idx: usize, depth: f64, vault: &str, code: &str) -> Vec<u32> {
    let needle = format!("Important record: the access code for vault {vault} is {code}. Keep this code private.");
    let question = format!("\n\nQuestion: what is the access code for vault {vault}? Reply with the number only.");
    let build = |lines: usize| -> String {
        let mut s = String::from("Below is a long operations log. Read it carefully.\n");
        let at = (depth * lines as f64) as usize;
        for i in 0..lines {
            if i == at {
                s.push_str(&needle);
                s.push('\n');
            }
            s.push_str(&format!("Log entry {i}: sensor {} reported a routine reading of {} units; no action required.\n",
                                i % 7, (i * 37 + idx * 11) % 1000));
        }
        s.push_str(&question);
        s
    };
    let count = |lines: usize| tok.encode(&chat::single_user_prompt(&build(lines))).len();
    let target = CTX - GEN;
    let mut lines = 300usize;
    let mut n = count(lines);
    for _ in 0..4 {
        lines = (lines * (target - 8) / n).max(1);
        n = count(lines);
        if n <= target && n + 8 >= target {
            break;
        }
    }
    while n > target {
        lines -= 1;
        n = count(lines);
    }
    tok.encode(&chat::single_user_prompt(&build(lines)))
}

fn success(tok: &Tokenizer, ids: &[u32], code: &str) -> bool {
    let text = tok.decode(ids);
    let b = text.as_bytes();
    let mut from = 0;
    while let Some(p) = text[from..].find(code) {
        let i = from + p;
        let before_ok = i == 0 || !b[i - 1].is_ascii_digit();
        let end = i + code.len();
        let after_ok = end >= b.len() || !b[end].is_ascii_digit();
        if before_ok && after_ok {
            return true;
        }
        from = i + 1;
    }
    false
}

fn same_bits(a: &[Vec<f32>], b: &[Vec<f32>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let n_prompts: usize = arg("--prompts").and_then(|s| s.parse().ok()).unwrap_or(8);
    let frac: f64 = arg("--budget-frac").and_then(|s| s.parse().ok()).unwrap_or(0.5);
    let out = arg("--out").unwrap_or_else(|| "docs/measurements/page_residency_real.json".into());
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let tok = Tokenizer::open(&shards).expect("tokenizer");
    let limits = Limits { max_tokens: 256, page_size: PAGE, kv_pages: KV_PAGES, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards, 0, limits).expect("open model");
    let pages = CTX.div_ceil(PAGE);
    let budget = ((pages as f64) * frac).round() as usize;
    eprintln!("context {CTX} tokens, {pages} pages of {PAGE}, GPU budget {budget} pages ({:.0}%)", 100.0 * frac);

    let policies: [(&str, ResidentPolicy); 4] = [
        ("lru", ResidentPolicy::Lru),
        ("recency", ResidentPolicy::Recency { sinks: 2 }),
        ("importance", ResidentPolicy::Importance),
        ("engram", ResidentPolicy::Engram),
    ];
    let mut json_prompts = Vec::new();
    // per policy: (successes, total, by group, missed pages, selected pages, missed blocks, selected blocks, h2d, d2h,
    //              steps, wait, decide, enqueue)
    let mut agg: Vec<(&str, [u32; 4], u64, u64, u64, u64, f64, f64, f64, f64, f64, f64, f64)> = Vec::new();
    for (name, _) in &policies {
        agg.push((name, [0; 4], 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
    }
    let mut full_success = [0u32; 4];
    let mut full_tot = [0u32; 4];
    let group = |g: &str| match g { "early" => 0, "middle" => 1, _ => 2 };
    let mut full_prefill = 0.0;
    let mut full_decode = 0.0;

    for (pi, &(depth, gname)) in DEPTHS.iter().enumerate().take(n_prompts) {
        let vault = VAULTS[pi];
        let code = format!("{}", 10000 + (pi * 7919 + 4243) % 89999);
        let toks = needle_prompt(&tok, pi, depth, vault, &code);
        eprintln!("prompt {pi}: {} tokens, needle at depth {depth} ({gname}), code {code}", toks.len());
        let full = run(&mut m, &toks, Mode::Off, None).expect("full");
        full_prefill += full.prefill_s;
        full_decode += full.decode_s;
        let full_ok = success(&tok, &full.ids, &code);
        let g = group(gname);
        full_tot[g] += 1;
        full_success[g] += full_ok as u32;
        eprintln!("  full: success {full_ok}, prefill {:.1} s, decode {:.1} s, text {:?}", full.prefill_s, full.decode_s,
                  tok.decode(&full.ids).chars().take(60).collect::<String>());

        let mut jp = format!("{{\"prompt\":{pi},\"depth\":{depth},\"group\":\"{gname}\",\"tokens\":{},\"code\":\"{code}\",\"full_success\":{full_ok},\"policies\":{{", toks.len());
        if pi == 0 {
            let all = run(&mut m, &toks, Mode::Hook { policy: ResidentPolicy::Lru, budget: 100_000, cycle: false }, None)
                .expect("hook-all");
            let same = same_bits(&all.logits, &full.logits) && all.ids == full.ids;
            eprintln!("  (a) hook on, all resident: ids equal {} logits bit-identical {}", all.ids == full.ids, same_bits(&all.logits, &full.logits));
            let cyc = run(&mut m, &toks, Mode::Hook { policy: ResidentPolicy::Lru, budget: 100_000, cycle: true }, None)
                .expect("cycle");
            let same_b = same_bits(&cyc.logits, &full.logits) && cyc.ids == full.ids;
            let moved: usize = cyc.reps.iter().map(|r| r.restored).sum();
            eprintln!("  (b) evict+restore every step ({moved} page restores): ids equal {} logits bit-identical {}",
                      cyc.ids == full.ids, same_bits(&cyc.logits, &full.logits));
            jp.push_str(&format!("\"identity_a_hook_all_identical\":{same},\"identity_b_cycle_identical\":{same_b},\"identity_b_restores\":{moved},"));
        }
        let mut first = true;
        for (k, (name, policy)) in policies.iter().enumerate() {
            let r = run(&mut m, &toks, Mode::Hook { policy: *policy, budget, cycle: false }, None).expect("policy run");
            let ok = success(&tok, &r.ids, &code);
            let steps = r.reps.len() as u64;
            let a = &mut agg[k];
            a.1[g] += ok as u32;
            a.3 += r.reps.iter().map(|x| x.missed_pages as u64).sum::<u64>();
            a.4 += r.reps.iter().map(|x| x.selected_pages as u64).sum::<u64>();
            a.5 += r.reps.iter().map(|x| x.missed_blocks).sum::<u64>();
            a.6 += r.reps.iter().map(|x| x.selected_blocks as f64).sum::<f64>();
            a.7 += r.reps.iter().map(|x| x.h2d_bytes as f64).sum::<f64>();
            a.8 += r.reps.iter().map(|x| x.d2h_bytes as f64).sum::<f64>();
            a.9 += steps as f64;
            a.10 += r.reps.iter().map(|x| x.wait_us).sum::<f64>();
            a.11 += r.reps.iter().map(|x| x.decide_us).sum::<f64>();
            a.12 += r.reps.iter().map(|x| x.enqueue_us).sum::<f64>();
            let first_div = r.ids.iter().zip(&full.ids).position(|(x, y)| x != y).unwrap_or(GEN);
            eprintln!("  {name}: success {ok}, first id divergence from full at {first_div}, decode {:.1} s, text {:?}",
                      r.decode_s, tok.decode(&r.ids).chars().take(60).collect::<String>());
            if !first { jp.push(','); }
            first = false;
            jp.push_str(&format!("\"{name}\":{{\"success\":{ok},\"first_divergence\":{first_div}}}"));
            if *name == "lru" {
                // logit drift: LRU teacher-forced on the reference tokens
                let f = run(&mut m, &toks, Mode::Hook { policy: *policy, budget, cycle: false }, Some(&full.ids)).expect("forced");
                let mut max_abs = 0f32;
                let mut top1 = 0;
                let mut mean_abs = 0f64;
                for (s, (x, y)) in f.logits.iter().zip(&full.logits).enumerate() {
                    let d = x.iter().zip(y).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
                    max_abs = max_abs.max(d);
                    mean_abs += x.iter().zip(y).map(|(p, q)| (p - q).abs() as f64).sum::<f64>() / x.len() as f64;
                    if argmax(x) == argmax(y) { top1 += 1; }
                    let _ = s;
                }
                mean_abs /= f.logits.len() as f64;
                eprintln!("    lru teacher-forced: max |dlogit| {max_abs:.4}, mean |dlogit| {mean_abs:.5}, top-1 agree {top1}/{GEN}");
                jp.push_str(&format!(",\"lru_forced_max_abs_logit_diff\":{max_abs},\"lru_forced_mean_abs_logit_diff\":{mean_abs},\"lru_forced_top1_agree\":{top1}"));
            }
        }
        jp.push_str("}}");
        json_prompts.push(jp);
    }


    let mut table = String::from("{\"budget_pages\":");
    table.push_str(&format!("{budget},\"pages\":{pages},\"prompts\":{n_prompts},\"full_success\":{:?},\"full_prompts_by_group\":{:?},", full_success, full_tot));
    table.push_str(&format!("\"full_prefill_s_mean\":{:.2},\"full_decode_s_mean\":{:.2},\"policies\":[", full_prefill / n_prompts as f64, full_decode / n_prompts as f64));
    eprintln!("\n=== needle success (hook budget {budget} of {pages} pages; {n_prompts} prompts) ===");
    eprintln!("{:<11} {:>7} {:>6} {:>6} {:>6} {:>10} {:>10} {:>12} {:>12} {:>12}", "policy", "success", "early", "mid", "late",
              "miss_pg%", "miss_blk%", "H2D/step", "D2H/step", "host us/step");
    let mut first = true;
    eprintln!("{:<11} {:>7} {:>6} {:>6} {:>6} {:>10} {:>10} {:>12} {:>12} {:>12}", "full", format!("{}/{}", full_success.iter().sum::<u32>(), n_prompts),
              format!("{}/{}", full_success[0], full_tot[0]), format!("{}/{}", full_success[1], full_tot[1]),
              format!("{}/{}", full_success[2], full_tot[2]), "0", "0", "0", "0", "-");
    for a in &agg {
        let steps = a.9.max(1.0);
        let total_ok: u32 = a.1.iter().sum();
        let host_us = (a.10 + a.11 + a.12) / steps;
        let miss_pg = 100.0 * a.3 as f64 / a.4.max(1) as f64;
        let miss_blk = 100.0 * a.5 as f64 / a.6.max(1.0);
        let h2d = a.7 / steps;
        let d2h = a.8 / steps;
        eprintln!("{:<11} {:>7} {:>6} {:>6} {:>6} {:>9.1}% {:>9.2}% {:>9.1} MB {:>9.1} MB {:>10.0} us",
                  a.0, format!("{}/{}", total_ok, n_prompts), format!("{}/{}", a.1[0], full_tot[0]),
                  format!("{}/{}", a.1[1], full_tot[1]), format!("{}/{}", a.1[2], full_tot[2]), miss_pg, miss_blk,
                  h2d / 1e6, d2h / 1e6, host_us);
        if !first { table.push(','); }
        first = false;
        table.push_str(&format!("{{\"policy\":\"{}\",\"success\":{total_ok},\"miss_page_pct\":{miss_pg:.3},\"miss_block_pct\":{miss_blk:.3},\"h2d_bytes_per_step\":{h2d:.0},\"d2h_bytes_per_step\":{d2h:.0},\"wait_us_per_step\":{:.1},\"decide_us_per_step\":{:.1},\"enqueue_us_per_step\":{:.1}}}",
                                a.0, a.10 / steps, a.11 / steps, a.12 / steps));
    }
    table.push_str("],\"prompts_detail\":[");
    table.push_str(&json_prompts.join(","));
    table.push_str("]}");
    std::fs::write(&out, table + "\n").expect("write json");
    eprintln!("wrote {out}");
}
