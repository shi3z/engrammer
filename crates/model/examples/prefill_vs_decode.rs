//! Checks that one prefill over N tokens gives the same last-token logits as N single-token decode steps.
//! Usage: prefill_vs_decode <tokens.txt>
use engrammer_model::forward::Qwen4;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let toks: Vec<u32> = std::fs::read_to_string(&args[1]).unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect();
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let mut m = Qwen4::open(&shards, 64, 512).unwrap();

    let mut s1 = m.new_session().unwrap();
    let l_prefill = m.forward(&mut s1, &toks, None).unwrap();

    let mut s2 = m.new_session().unwrap();
    let mut l_dec = Vec::new();
    for &t in &toks {
        l_dec = m.forward(&mut s2, &[t], None).unwrap();
    }

    let mut maxd = 0f32;
    let mut maxs = 0f32;
    for (a, b) in l_prefill.iter().zip(&l_dec) {
        maxd = maxd.max((a - b).abs());
        maxs = maxs.max(b.abs());
    }
    let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
    println!("tokens {} | prefill vs decode last logits: max_abs {:.3e} rel {:.3e} | argmax prefill {} decode {}",
             toks.len(), maxd, maxd / maxs, am(&l_prefill), am(&l_dec));
}
