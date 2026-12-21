//! J3 full-attention check (measurement only, scratch use). Feeds the same synthetic prompt as j1_scaling in chunks of
//! `chunk` up to the largest checkpoint. At each checkpoint start s (a chunk boundary) it runs that chunk through
//! `forward_traced` and writes, into <prefix>_<s>_logits.bin and <prefix>_<s>_resid.bin, the last-token logits and the
//! residual after every layer for the first 64 tokens of the chunk (f32 little endian); the top-1 token is printed.
//! Usage: j3_fa_check <mapped> <slots> <kv_pages> <chunk> <checkpoints e.g. 8192,32768> <out_prefix>
use engrammer_gpu::forward::{GpuModel, Limits, Sizing};
use std::path::PathBuf;

fn bytes_of(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mapped: usize = a[1].parse().unwrap();
    let slots: usize = a[2].parse().unwrap();
    let kv_pages: usize = a[3].parse().unwrap();
    let chunk: usize = a[4].parse().unwrap();
    let points: Vec<usize> = a[5].split(',').map(|x| x.parse().unwrap()).collect();
    let prefix = a[6].clone();
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: chunk.max(1024), page_size: 128, kv_pages, mapped_expert_layers: mapped };
    let sizing = Sizing { expert_slots: Some(slots), prefill_chunk: Some(chunk), ..Sizing::default() };
    let mut m = GpuModel::open_sized(&shards, 0, limits, sizing).expect("open");
    let last = *points.iter().max().unwrap();
    let total = last + chunk;
    let prompt: Vec<u32> = (0..total as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let mut seq = m.new_sequence().expect("seq");
    let mut pos = 0usize;
    while pos < total {
        let end = (pos + chunk).min(total);
        if points.contains(&pos) {
            let (logits, tr) = m.forward_traced(&mut seq, &prompt[pos..end]).expect("traced chunk");
            let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            top.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap().then(x.0.cmp(&y.0)));
            std::fs::write(format!("{prefix}_{pos}_logits.bin"), bytes_of(&logits)).unwrap();
            let mut resid = Vec::new();
            let per_tok = tr[0].len() / chunk;
            for l in &tr {
                resid.extend_from_slice(&l[..64 * per_tok]);
            }
            std::fs::write(format!("{prefix}_{pos}_resid.bin"), bytes_of(&resid)).unwrap();
            println!("{{\"start\":{pos},\"layers\":{},\"per_token_floats\":{per_tok},\"top1\":{},\"top1_logit\":{:.6},\"top2\":{},\"top2_logit\":{:.6}}}",
                     tr.len(), top[0].0, top[0].1, top[1].0, top[1].1);
        } else {
            m.forward(&mut seq, &prompt[pos..end]).expect("chunk");
        }
        pos = end;
    }
    m.release_sequence(seq).expect("release");
    println!("done");
}
