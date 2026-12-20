//! Quality gate for optimisations: GPU greedy generation must stay token-identical to the CPU reference ids
//! recorded in a log (the line starting with "ids: " in gen128.log).
//! Usage: quality_gate --prompt "<message>" [--raw] [--n N] [--ref <log>]
//! The reference in $CLAUDE_JOB_DIR/tmp/gen128.log was produced by the prompt
//!   "Explain in three sentences what a KV cache is in a transformer." (37 prompt tokens, chat template).
//!   --prompt  user message (wrapped in the chat template unless --raw)
//!   --n       tokens to generate (default: the number of reference ids)
//!   --tokens-only  print the prompt token count and exit (no GPU)
//!   --ref     reference log (default: $CLAUDE_JOB_DIR/tmp/gen128.log)
//! Prints PASS when all generated ids equal the reference ids, otherwise FAIL with the first divergence index.
//! Run through the lock: flock $CLAUDE_JOB_DIR/tmp/gpu.lock target/release/examples/quality_gate ...
use engrammer_gpu::forward::{GpuModel, Limits};
use engrammer_tokenizer::{chat, sampling, Tokenizer};
use std::path::PathBuf;

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn reference_ids(log: &str) -> Vec<u32> {
    let line = log.lines().find(|l| l.starts_with("ids: ")).expect("no 'ids: ' line in reference log");
    let inner = line.trim_start_matches("ids: ").trim().trim_start_matches('[').trim_end_matches(']');
    inner.split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().expect("reference id")).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let prompt_msg = arg_value(&args, "--prompt").expect("--prompt <message> is required");
    let raw = args.iter().any(|a| a == "--raw");
    let ref_path = arg_value(&args, "--ref").unwrap_or_else(|| {
        format!("{}/tmp/gen128.log", std::env::var("CLAUDE_JOB_DIR").expect("CLAUDE_JOB_DIR not set"))
    });
    let reference = reference_ids(&std::fs::read_to_string(&ref_path).expect("read reference log"));
    let n: usize = arg_value(&args, "--n").map(|s| s.parse().unwrap()).unwrap_or(reference.len());

    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let tok = Tokenizer::open(&shards).expect("tokenizer");
    let text = if raw { prompt_msg.clone() } else { chat::single_user_prompt(&prompt_msg) };
    let prompt = tok.encode(&text);
    eprintln!("prompt tokens: {}  reference ids: {}  generating {n}", prompt.len(), reference.len());
    if args.iter().any(|a| a == "--tokens-only") {
        return;
    }

    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 16, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards, 0, limits).expect("gpu model");
    let mut seq = m.new_sequence().expect("sequence");
    let mut logits = m.forward(&mut seq, &prompt).expect("prefill");
    let mut ids = Vec::new();
    // top-1 minus top-2 logit of the GPU at every generated step (near-ties explain token flips)
    let mut gaps = Vec::new();
    for _ in 0..n {
        let id = sampling::argmax(&logits);
        if sampling::is_end_of_generation(id) {
            break;
        }
        let mut top2 = [f32::MIN, f32::MIN];
        for &v in &logits {
            if v > top2[0] {
                top2 = [v, top2[0]];
            } else if v > top2[1] {
                top2[1] = v;
            }
        }
        gaps.push(top2[0] - top2[1]);
        ids.push(id);
        logits = m.forward(&mut seq, &[id]).expect("decode");
    }
    eprintln!("generated {} ids", ids.len());
    println!("ids: {ids:?}");

    let span = n.max(ids.len()).max(reference.len());
    let divergence = (0..span).find(|&i| ids.get(i) != reference.get(i));
    match divergence {
        None if ids.len() == reference.len().min(n) => println!("PASS: {} ids token-identical to the reference", ids.len()),
        None => println!("FAIL: length differs (generated {}, reference {})", ids.len(), reference.len()),
        Some(i) => println!(
            "FAIL: first divergence at index {i} (gpu {:?}, reference {:?}); gpu top1-top2 logit gap at that step {:?}",
            ids.get(i),
            reference.get(i),
            gaps.get(i)
        ),
    }
    if divergence.is_some() {
        std::process::exit(1);
    }
}
