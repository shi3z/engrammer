//! CPU (engrammer_model::forward::Qwen4) vs GPU (engrammer_gpu::forward::GpuModel) last-token logits on the same tokens.
//! Reports per prompt: max abs error, relative error (max abs / max |cpu|), cosine, argmax equality, top-5 overlap.
//! Usage: check_logits [--raw] ["<prompt>" ...]   (default: five short built-in prompts; --raw skips the chat template)
//! Run the GPU part through the lock: flock $CLAUDE_JOB_DIR/tmp/gpu.lock target/release/examples/check_logits
use engrammer_gpu::forward::{GpuModel, Limits};
use engrammer_model::forward::Qwen4;
use engrammer_tokenizer::{chat, Tokenizer};
use std::path::PathBuf;

const DEFAULT_PROMPTS: [&str; 5] = [
    "The capital of France is",
    "2 + 2 equals",
    "Rust is a systems programming language that",
    "Once upon a time, there was a",
    "The opposite of hot is",
];

fn top_k(v: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(k);
    idx
}

/// Returns (max abs diff, max abs diff / max |a|, cosine(a, b)).
fn stats(cpu: &[f32], gpu: &[f32]) -> (f64, f64, f64) {
    let (mut maxd, mut maxs) = (0f64, 0f64);
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in cpu.iter().zip(gpu) {
        let (x, y) = (*x as f64, *y as f64);
        maxd = maxd.max((x - y).abs());
        maxs = maxs.max(x.abs());
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    (maxd, maxd / maxs.max(1e-30), dot / (na.sqrt() * nb.sqrt()))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let raw = args.iter().any(|a| a == "--raw");
    let mut prompts: Vec<String> = args.iter().filter(|a| *a != "--raw").cloned().collect();
    if prompts.is_empty() {
        prompts = DEFAULT_PROMPTS.iter().map(|s| s.to_string()).collect();
    }
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let tok = Tokenizer::open(&shards).expect("tokenizer");
    let encoded: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| tok.encode(&if raw { p.clone() } else { chat::single_user_prompt(p) }))
        .collect();

    let mut cpu = Qwen4::open(&shards, 64, 4096).expect("cpu model");
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 16, mapped_expert_layers: 3 };
    let mut gpu = GpuModel::open(&shards, 0, limits).expect("gpu model");

    let mut argmax_ok = 0usize;
    for (i, (p, toks)) in prompts.iter().zip(&encoded).enumerate() {
        let mut sess = cpu.new_session().expect("cpu session");
        let lc = cpu.forward(&mut sess, toks, None).expect("cpu forward");
        let mut seq = gpu.new_sequence().expect("gpu sequence");
        let lg = gpu.forward(&mut seq, toks).expect("gpu forward");
        let (d, r, c) = stats(&lc, &lg);
        let (tc, tg) = (top_k(&lc, 5), top_k(&lg, 5));
        let overlap = tc.iter().filter(|t| tg.contains(t)).count();
        let same = tc[0] == tg[0];
        if same {
            argmax_ok += 1;
        }
        println!("prompt {i} ({} tok) {p:?}", toks.len());
        println!("  max_abs {d:.3e}  rel {r:.3e}  cos {c:.7}");
        println!("  argmax cpu {} gpu {}  equal {}", tc[0], tg[0], same);
        println!("  top5 cpu {tc:?}  gpu {tg:?}  overlap {overlap}/5");
    }
    println!("argmax equal on {argmax_ok}/{} prompts", prompts.len());
}
