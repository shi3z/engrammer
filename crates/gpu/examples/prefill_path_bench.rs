//! Whole-model prefill throughput of `GpuModel::forward` (all 40 layers, MoE included, 3 mapped expert layers) for
//! T = 37, 128, 512, with a per-stage split from CUDA events (stage events are recorded inside `run`; no host sync).
//! Each length: one warm-up call, then `RUNS` timed calls on fresh sequences; the stage split is the mean over them.
//! TTFT of a 128-token prompt is the wall time of the prefill call (its logits read is the only sync).
//! Run: flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example prefill_path_bench
//! ENGRAMMER_GGUF_DIR overrides the directory holding the two GGUF shards.
use std::path::PathBuf;
use std::time::Instant;

use engrammer_gpu::forward::{GpuModel, Limits};

const RUNS: usize = 3;
const LENGTHS: [usize; 3] = [37, 128, 512];

fn shards() -> Vec<PathBuf> {
    let dir = std::env::var_os("ENGRAMMER_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
    });
    vec![dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")]
}

/// Deterministic prompt of `t` token ids (not special tokens).
fn prompt(t: usize, vocab: usize) -> Vec<u32> {
    (0..t).map(|i| (1000 + (37 * i + 11 * (i * i) % 997) % (vocab - 2000)) as u32).collect()
}

fn main() {
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 16, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards(), 0, limits).expect("open model");
    let vocab = m.hp.vocab;
    let (free, total) = m.vram_free_total();
    println!("device used after open {} MiB of {} MiB", (total - free) >> 20, total >> 20);

    // warm-up at the largest length (kernel and page first-touch costs)
    {
        let mut seq = m.new_sequence().unwrap();
        m.forward(&mut seq, &prompt(512, vocab)).unwrap();
        m.release_sequence(seq).unwrap();
    }

    m.set_prefill_profiling(true);
    let mut ttft_128 = 0f64;
    println!("| T | wall ms (mean) | tok/s | stage split, ms per prefill (mean over {RUNS} runs) |");
    println!("|---|---|---|---|");
    for &t in &LENGTHS {
        let toks = prompt(t, vocab);
        let mut wall = Vec::new();
        let mut acc: Vec<(&'static str, f32)> = Vec::new();
        for _ in 0..RUNS {
            let mut seq = m.new_sequence().unwrap();
            let t0 = Instant::now();
            m.forward(&mut seq, &toks).unwrap();
            wall.push(t0.elapsed().as_secs_f64() * 1e3);
            for (n, ms) in m.take_prefill_profile() {
                match acc.iter_mut().find(|(k, _)| *k == n) {
                    Some(e) => e.1 += ms,
                    None => acc.push((n, ms)),
                }
            }
            m.release_sequence(seq).unwrap();
        }
        let mean = wall.iter().sum::<f64>() / RUNS as f64;
        if t == 128 {
            ttft_128 = mean;
        }
        let split: Vec<String> = acc.iter().map(|(n, ms)| format!("{n} {:.1}", ms / RUNS as f32)).collect();
        println!("| {t} | {mean:.1} | {:.0} | {} |", t as f64 / (mean / 1e3), split.join(", "));
    }
    println!("TTFT, 128-token prompt (prefill call wall time, mean of {RUNS}): {ttft_128:.1} ms");
}
