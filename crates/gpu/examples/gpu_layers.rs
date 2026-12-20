//! Per-layer residual of the GPU forward vs the llama.cpp dump (l_last_<L>.bin): prints the first layer that departs.
//! Usage: gpu_layers <ref_dir> <tokens.txt>
use engrammer_gpu::forward::{GpuModel, Limits};
use std::path::PathBuf;

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let toks: Vec<u32> = std::fs::read_to_string(&a[2]).unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect();
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 16, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards, 0, limits).unwrap();
    let mut seq = m.new_sequence().unwrap();
    let (_logits, tr) = m.forward_traced(&mut seq, &toks).unwrap();
    let mut first = None;
    for (il, gpu_l) in tr.iter().enumerate() {
        let r = read(&format!("{}/l_last_{il}.bin", a[1]));
        let (mut dmax, mut smax) = (0f64, 0f64);
        for (x, y) in gpu_l.iter().zip(&r) {
            dmax = dmax.max((*x as f64 - *y as f64).abs());
            smax = smax.max((*y as f64).abs());
        }
        let rel = dmax / smax;
        if first.is_none() && rel > 0.1 {
            first = Some(il);
        }
        println!("layer {il:2}  max_abs {dmax:.3e}  rel {rel:.3e}");
    }
    println!("first layer with rel > 0.1: {:?}", first);
}
