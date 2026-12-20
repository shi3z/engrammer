//! Prefill-only probe: time one forward of T synthetic prompt tokens at a given mapped-layer count and slot count.
//! Usage: prefill_probe <mapped> <slots> <T> [reps]   (prints one JSON line)
use engrammer_gpu::forward::{GpuModel, Limits};
use engrammer_gpu::forward::Sizing;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mapped: usize = a[1].parse().unwrap();
    let slots: usize = a[2].parse().unwrap();
    let t: usize = a[3].parse().unwrap();
    let reps: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(3);
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 16, mapped_expert_layers: mapped };
    let sizing = Sizing { expert_slots: Some(slots), ..Sizing::default() };
    let mut m = GpuModel::open_sized(&shards, 0, limits, sizing).expect("open");
    let prompt: Vec<u32> = (0..t as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let mut ms = Vec::new();
    let mut phases = Vec::new();
    for _ in 0..reps {
        let t_new = Instant::now();
        let mut seq = m.new_sequence().expect("seq");
        let new_ms = t_new.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        m.forward(&mut seq, &prompt).expect("prefill");
        let fwd_ms = t0.elapsed().as_secs_f64() * 1e3;
        ms.push(fwd_ms);
        let t_rel = Instant::now();
        m.release_sequence(seq).expect("release");
        phases.push(format!("new {new_ms:.1} fwd {fwd_ms:.1} rel {:.1}", t_rel.elapsed().as_secs_f64() * 1e3));
    }
    eprintln!("phases: {:?}", phases);
    ms.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let med = ms[ms.len() / 2];
    println!("{{\"mapped\":{mapped},\"slots\":{slots},\"T\":{t},\"prefill_ms_median\":{med:.1},\"prefill_tok_s\":{:.1},\"reps_ms\":{:?}}}",
             t as f64 / (med / 1e3), ms);
}
