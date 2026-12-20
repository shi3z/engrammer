//! Chunked prefill probe: feeds `total` synthetic tokens into one sequence in chunks of `chunk`, timing each chunk, so the
//! cost of later chunks (longer context, start position > 0) is visible.
//! Usage: chunk_probe <mapped> <slots> <total> <chunk> <kv_pages>   (prints one JSON line)
use engrammer_gpu::forward::{GpuModel, Limits, Sizing};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mapped: usize = a[1].parse().unwrap();
    let slots: usize = a[2].parse().unwrap();
    let total: usize = a[3].parse().unwrap();
    let chunk: usize = a[4].parse().unwrap();
    let kv_pages: usize = a[5].parse().unwrap();
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: total + 512, page_size: 128, kv_pages, mapped_expert_layers: mapped };
    let sizing = Sizing { expert_slots: Some(slots), ..Sizing::default() };
    let mut m = GpuModel::open_sized(&shards, 0, limits, sizing).expect("open");
    let prompt: Vec<u32> = (0..total as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let mut seq = m.new_sequence().expect("seq");
    let mut rows = Vec::new();
    let t_all = Instant::now();
    let mut pos = 0usize;
    while pos < total {
        let end = (pos + chunk).min(total);
        let t = Instant::now();
        m.forward(&mut seq, &prompt[pos..end]).expect("chunk");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        rows.push(format!("{{\"start\":{pos},\"tokens\":{},\"ms\":{ms:.1}}}", end - pos));
        eprintln!("chunk start {pos} tokens {} ms {ms:.1}", end - pos);
        pos = end;
    }
    let total_s = t_all.elapsed().as_secs_f64();
    println!("{{\"mapped\":{mapped},\"slots\":{slots},\"total\":{total},\"chunk\":{chunk},\"kv_pages\":{kv_pages},\"total_s\":{total_s:.2},\"prefill_tok_s\":{:.1},\"chunks\":[{}]}}",
             total as f64 / total_s, rows.join(","));
    m.release_sequence(seq).expect("release");
}
