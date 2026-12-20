//! Greedy autoregressive generation with the Rust engine (CPU reference path).
//! Usage: generate "<user message>" [max_new] [--raw]
//!   --raw: feed the text as-is (no chat template).
//! Model shards from ENGRAMMER_GGUF_DIR (default: the engram_exp model directory).
use engrammer_model::forward::Qwen4;
use engrammer_tokenizer::{chat, sampling, Tokenizer};
use std::io::Write;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let msg = args.get(1).cloned().unwrap_or_else(|| "What is the capital of France? Answer in one word.".into());
    let max_new: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);
    let raw = args.iter().any(|a| a == "--raw");
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let tok = Tokenizer::open(&shards).expect("tokenizer");
    let text = if raw { msg.clone() } else { chat::single_user_prompt(&msg) };
    let prompt: Vec<u32> = tok.encode(&text);
    eprintln!("prompt tokens: {}", prompt.len());

    let mut m = Qwen4::open(&shards, 64, 512).expect("open model");
    let mut sess = m.new_session().expect("session");
    let t0 = std::time::Instant::now();
    let mut logits = m.forward(&mut sess, &prompt, None).expect("prefill");
    let prefill_s = t0.elapsed().as_secs_f64();
    eprintln!("prefill {:.2}s ({:.3} s/token)", prefill_s, prefill_s / prompt.len() as f64);

    let mut out_ids: Vec<u32> = Vec::new();
    let mut stop = "max_new";
    let t1 = std::time::Instant::now();
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    for _ in 0..max_new {
        let id = sampling::argmax(&logits);
        if sampling::is_end_of_generation(id) {
            stop = "eog";
            break;
        }
        out_ids.push(id);
        write!(lock, "{}", tok.decode(&[id])).unwrap();
        lock.flush().unwrap();
        logits = m.forward(&mut sess, &[id], None).expect("decode");
    }
    writeln!(lock).unwrap();
    let dec_s = t1.elapsed().as_secs_f64();
    eprintln!(
        "generated {} tokens, stop: {stop}, decode {:.2}s ({:.3} s/token, {:.3} tok/s)",
        out_ids.len(),
        dec_s,
        dec_s / out_ids.len().max(1) as f64,
        out_ids.len() as f64 / dec_s.max(1e-9)
    );
    eprintln!("ids: {:?}", out_ids);
}
