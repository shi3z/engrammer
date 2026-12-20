//! Greedy generation on the GPU (integrated forward). Usage: gpu_generate "<message>" [max_new] [--raw]
//! Prints the text, then timing: TTFT, prefill tok/s, decode tok/s, and the generated token ids.
use engrammer_backend_cuda::runtime::stats;
use engrammer_gpu::forward::{GpuModel, Limits};
use engrammer_tokenizer::{chat, sampling, Tokenizer};
use std::path::PathBuf;
use std::time::Instant;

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
    let prompt = tok.encode(&text);

    let t_open = Instant::now();
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 16, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards, 0, limits).expect("open gpu model");
    let (free, total) = m.vram_free_total();
    eprintln!("open {:.1}s; device free {:.3} GiB of {:.3} GiB after weights", t_open.elapsed().as_secs_f64(),
              free as f64 / (1u64 << 30) as f64, total as f64 / (1u64 << 30) as f64);
    let mut seq = m.new_sequence().expect("sequence");

    // TTFT = time to the first logits (prefill of the whole prompt)
    let t0 = Instant::now();
    let mut logits = m.forward(&mut seq, &prompt).expect("prefill");
    let ttft = t0.elapsed().as_secs_f64();
    eprintln!("prompt tokens {}, TTFT {:.3}s, prefill {:.1} tok/s", prompt.len(), ttft, prompt.len() as f64 / ttft);

    let mut ids = Vec::new();
    let mut stop = "max_new";
    let t1 = Instant::now();
    let mut decode_stats = stats::Snapshot::default();
    let mut decode_steps = 0u64;
    let before_decode = stats::snapshot();
    for _ in 0..max_new {
        let id = sampling::argmax(&logits);
        if sampling::is_end_of_generation(id) {
            stop = "eog";
            break;
        }
        ids.push(id);
        print!("{}", tok.decode(&[id]));
        use std::io::Write;
        std::io::stdout().flush().unwrap();
        let s0 = stats::snapshot();
        logits = m.forward(&mut seq, &[id]).expect("decode");
        let s1 = stats::snapshot();
        decode_stats.launches += s1.launches - s0.launches;
        decode_stats.h2d_bytes += s1.h2d_bytes - s0.h2d_bytes;
        decode_stats.d2h_bytes += s1.d2h_bytes - s0.d2h_bytes;
        decode_stats.syncs += s1.syncs - s0.syncs;
        decode_steps += 1;
    }
    let _ = before_decode;
    println!();
    let dt = t1.elapsed().as_secs_f64();
    eprintln!("generated {} tokens, stop {stop}, decode {:.3} tok/s ({:.1} ms/token)", ids.len(),
              ids.len() as f64 / dt.max(1e-9), 1000.0 * dt / ids.len().max(1) as f64);
    if decode_steps > 0 {
        let n = decode_steps as f64;
        eprintln!("per decode token: {:.1} kernel launches, {:.0} B host->device, {:.0} B device->host, {:.2} stream syncs",
                  decode_stats.launches as f64 / n, decode_stats.h2d_bytes as f64 / n,
                  decode_stats.d2h_bytes as f64 / n, decode_stats.syncs as f64 / n);
    }
    let (free, total) = m.vram_free_total();
    eprintln!("device memory after the run: {:.3} GiB used of {:.3} GiB (free {:.3} GiB)",
              (total - free) as f64 / (1u64 << 30) as f64, total as f64 / (1u64 << 30) as f64, free as f64 / (1u64 << 30) as f64);
    eprintln!("ids: {:?}", ids);
}
