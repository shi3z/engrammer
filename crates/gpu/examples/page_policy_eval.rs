//! Host cost of the step-boundary residency policies of `vce::ResidentPolicy` at 8K and 32K contexts (16-token pages,
//! GPU budget = 50% of the pages). Writes docs/measurements/page_policy.json.
//!
//! What this measures: the wall time of choosing the resident set at each decode step (plus recording the step's
//! selection), on a SYNTHETIC selection trace (tail page + 128 pages per step drawn from a skewed distribution, seeded).
//! What it does NOT measure: hit rates or needle success. Those need the real model's indexer selections, which
//! `page_policy_eval` cannot produce yet (see docs/VCE.md section 9). No GPU is used; the run needs no lock.
//!
//! Run: ~/.cargo/bin/cargo run --release -p engrammer-gpu --example page_policy_eval
use std::fmt::Write as _;

use engrammer_gpu::vce::{simulate, ResidentPolicy, SimStats};

const PAGE_TOKENS: usize = 16;
const WINDOW: usize = 8;
const SELECT_PER_STEP: usize = 128;
const STEPS: usize = 400;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Skewed page choice: a quadratic bias towards the low and high ends of the context (sinks and recent pages).
fn pick(rng: &mut Rng, n: usize) -> usize {
    let u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
    let v = if rng.next() & 1 == 0 { u * u } else { 1.0 - u * u };
    ((v * n as f64) as usize).min(n - 1)
}

fn synthetic_trace(n_pages: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut rng = Rng(seed);
    (0..STEPS)
        .map(|_| {
            let mut v: Vec<usize> = (0..SELECT_PER_STEP).map(|_| pick(&mut rng, n_pages)).collect();
            v.push(n_pages - 1);
            v
        })
        .collect()
}

fn main() {
    let policies = [
        ResidentPolicy::Lru,
        ResidentPolicy::Recency { sinks: 4 },
        ResidentPolicy::Importance,
        ResidentPolicy::Engram,
    ];
    let mut json = String::from("{\n");
    json.push_str("  \"status\": \"host decision cost only; hit rate and needle success NOT measured (needs real indexer selections)\",\n");
    let _ = writeln!(json, "  \"page_tokens\": {PAGE_TOKENS}, \"window_steps\": {WINDOW}, \"selected_pages_per_step\": {SELECT_PER_STEP}, \"steps\": {STEPS},");
    json.push_str("  \"runs\": [\n");
    let mut first = true;
    for ctx in [8192usize, 32768] {
        let n_pages = ctx / PAGE_TOKENS;
        let budget = n_pages / 2;
        let trace = synthetic_trace(n_pages, 0x9E37_79B9 ^ ctx as u64);
        for p in policies {
            // one warm-up replay, then the measured one
            let _ = simulate(p, &trace, n_pages, budget, WINDOW);
            let s: SimStats = simulate(p, &trace, n_pages, budget, WINDOW);
            let mean_us = s.decide_ns as f64 / s.steps as f64 / 1e3;
            let max_us = s.max_decide_ns as f64 / 1e3;
            eprintln!("ctx {ctx:>6} pages {n_pages:>5} budget {budget:>5} {:<10} mean {mean_us:8.2} us  max {max_us:8.2} us  h2d/step {:.1} d2h/step {:.1}",
                      p.name(), s.h2d_pages as f64 / s.steps as f64, s.d2h_pages as f64 / s.steps as f64);
            if !first {
                json.push_str(",\n");
            }
            first = false;
            let _ = write!(json, "    {{\"ctx\": {ctx}, \"pages\": {n_pages}, \"budget\": {budget}, \"policy\": \"{}\", \"decide_mean_us\": {mean_us:.3}, \"decide_max_us\": {max_us:.3}, \"moved_h2d_pages_per_step\": {:.2}, \"moved_d2h_pages_per_step\": {:.2}}}",
                           p.name(), s.h2d_pages as f64 / s.steps as f64, s.d2h_pages as f64 / s.steps as f64);
        }
    }
    json.push_str("\n  ]\n}\n");
    let out = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/measurements/page_policy.json");
    std::fs::write(out, json).expect("write page_policy.json");
    eprintln!("wrote {out}");
}
