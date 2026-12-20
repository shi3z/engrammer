//! Batched decode vs one-by-one decode on the GPU: two prompts, two decode steps.
//! The logits of the batched call must equal the logits of the single-sequence calls.
use engrammer_gpu::forward::{GpuModel, Limits};
use std::path::PathBuf;

fn main() {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 16, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards, 0, limits).unwrap();
    let p_a: Vec<u32> = vec![760, 6511, 314, 9338, 369];   // "The capital of France is"
    let p_b: Vec<u32> = vec![3838, 3365, 2847, 9731];      // a different short prompt
    // two identical sets of sequences: set 1 decodes one by one, set 2 decodes as one batch
    let mut s1a = m.new_sequence().unwrap();
    let mut s1b = m.new_sequence().unwrap();
    let mut s2a = m.new_sequence().unwrap();
    let mut s2b = m.new_sequence().unwrap();
    m.forward(&mut s1a, &p_a).unwrap();
    m.forward(&mut s1b, &p_b).unwrap();
    m.forward(&mut s2a, &p_a).unwrap();
    m.forward(&mut s2b, &p_b).unwrap();
    let mut worst = 0f32;
    let mut toks = [1000u32, 2000u32];
    for step in 0..2 {
        let la = m.forward(&mut s1a, &[toks[0]]).unwrap();
        let lb = m.forward(&mut s1b, &[toks[1]]).unwrap();
        let out = m.decode_batch(&mut [&mut s2a, &mut s2b], &[toks[0], toks[1]]).unwrap();
        for (x, y) in la.iter().zip(&out[0]).chain(lb.iter().zip(&out[1])) {
            worst = worst.max((x - y).abs());
        }
        let am = |v: &[f32]| v.iter().enumerate().max_by(|p, q| p.1.partial_cmp(q.1).unwrap()).unwrap().0 as u32;
        toks = [am(&la), am(&lb)];
        println!("step {step}: argmax single {:?} batch {:?}", toks, [am(&out[0]), am(&out[1])]);
    }
    println!("batched vs single decode: max abs logit difference {:.3e}", worst);
}
