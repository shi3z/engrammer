//! Prefill chunk-size sweep in one process (one model load): for each chunk size C, a fresh sequence is fed `total`
//! synthetic tokens in chunks of C; prints one JSON line per C with the steady prefill rate (first chunk excluded).
//! Usage: chunk_sweep <mapped> <slots> <total> <kv_pages> <C1,C2,...>
use engrammer_gpu::forward::{GpuModel, Limits, Sizing};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mapped: usize = a[1].parse().unwrap();
    let slots: usize = a[2].parse().unwrap();
    let total: usize = a[3].parse().unwrap();
    let kv_pages: usize = a[4].parse().unwrap();
    let chunks: Vec<usize> = a[5].split(',').map(|s| s.parse().unwrap()).collect();
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: 1024, page_size: 128, kv_pages, mapped_expert_layers: mapped };
    let sizing = Sizing { expert_slots: Some(slots), ..Sizing::default() };
    let mut m = GpuModel::open_sized(&shards, 0, limits, sizing).expect("open");
    let prompt: Vec<u32> = (0..total as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    for &c in &chunks {
        // warm-up: one chunk on a throwaway sequence
        let mut w = m.new_sequence().expect("seq");
        m.forward(&mut w, &prompt[..c.min(total)]).expect("warm");
        m.release_sequence(w).expect("release");
        let mut seq = m.new_sequence().expect("seq");
        let t_all = Instant::now();
        let mut pos = 0usize;
        let mut steady_ms = 0.0f64;
        let mut steady_tok = 0usize;
        let mut n = 0usize;
        while pos < total {
            let end = (pos + c).min(total);
            let t = Instant::now();
            m.forward(&mut seq, &prompt[pos..end]).expect("chunk");
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if n > 0 {
                steady_ms += ms;
                steady_tok += end - pos;
            }
            n += 1;
            pos = end;
        }
        let total_s = t_all.elapsed().as_secs_f64();
        println!("{{\"mapped\":{mapped},\"slots\":{slots},\"total\":{total},\"chunk\":{c},\"chunks\":{n},\"wall_s\":{total_s:.2},\"prefill_tok_s_all\":{:.1},\"steady_tok_s\":{:.1}}}",
                 total as f64 / total_s, steady_tok as f64 / (steady_ms / 1e3));
        m.release_sequence(seq).expect("release");
    }
}
