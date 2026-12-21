//! Prefill stage breakdown (CUDA events, summed over layers) for one chunk of `chunk` tokens at a fresh position 0 and at a
//! later position (context already filled), at mapped M and slots S. Usage: prefill_stages <mapped> <slots> <chunk> <kv_pages>
use engrammer_gpu::forward::{GpuModel, Limits, Sizing};
use std::path::PathBuf;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mapped: usize = a[1].parse().unwrap();
    let slots: usize = a[2].parse().unwrap();
    let chunk: usize = a[3].parse().unwrap();
    let kv_pages: usize = a[4].parse().unwrap();
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: chunk.max(1024), page_size: 128, kv_pages, mapped_expert_layers: mapped };
    let sizing = Sizing { expert_slots: Some(slots), ..Sizing::default() };
    let mut m = GpuModel::open_sized(&shards, 0, limits, sizing).expect("open");
    let prompt: Vec<u32> = (0..(2 * chunk) as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    for (label, filled) in [("pos0", 0usize), ("pos_chunk", chunk)] {
        let mut seq = m.new_sequence().expect("seq");
        if filled > 0 {
            m.forward(&mut seq, &prompt[..filled]).expect("fill");
        }
        let c0 = m.expert_cache.as_ref().map(|c| c.fill_counters(&m.gpu).expect("counters")).unwrap_or([0; 4]);
        m.set_prefill_profiling(true);
        m.forward(&mut seq, &prompt[filled..filled + chunk]).expect("chunk");
        let prof = m.take_prefill_profile();
        let c1 = m.expert_cache.as_ref().map(|c| c.fill_counters(&m.gpu).expect("counters")).unwrap_or([0; 4]);
        eprintln!("{label}: cache counters [pair hits, pair misses, unique fills, host served] = {:?}",
                  [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2], c1[3] - c0[3]]);
        if let Some(c) = m.expert_cache.as_ref() {
            let per = c.bytes_per_slot(0) as f64;
            let gb = (c1[1] - c0[1]) as f64 * per / 1e9;
            eprintln!("{label}: {} miss bytes per expert of one projection set: {per:.0}, total {gb:.2} GB of fills", (c1[1] - c0[1]));
        }
        let total: f32 = prof.iter().map(|(_, v)| *v).sum();
        let parts: Vec<String> = prof.iter().map(|(n, v)| format!("\"{n}\":{v:.2}")).collect();
        println!("{{\"label\":\"{label}\",\"mapped\":{mapped},\"slots\":{slots},\"chunk\":{chunk},\"filled\":{filled},\"gpu_ms_sum\":{total:.2},\"stages\":{{{}}}}}", parts.join(","));
        m.set_prefill_profiling(false);
        m.release_sequence(seq).expect("release");
    }
}
