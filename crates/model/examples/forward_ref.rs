//! Layer-by-layer comparison of the Rust forward pass with the llama.cpp reference dump (tests/reference/refdump.cpp).
//! Usage: forward_ref <ref_dir> <tokens.txt> [--page 64] [--pages 4096]
//! Model shards come from ENGRAMMER_GGUF_DIR (default: the engram_exp model directory).
use engrammer_model::forward::{Qwen4, Trace};
use std::path::PathBuf;

fn read_f32(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn stats(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    let mut maxd = 0.0f64;
    let mut maxs = 0.0f64;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (*x as f64 - *y as f64).abs();
        maxd = maxd.max(d);
        maxs = maxs.max((*y as f64).abs());
        dot += *x as f64 * *y as f64;
        na += (*x as f64).powi(2);
        nb += (*y as f64).powi(2);
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    (maxd, maxd / maxs.max(1e-30), cos)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let refdir = &args[1];
    let toks_path = &args[2];
    let page: usize = args.iter().position(|a| a == "--page").map(|i| args[i + 1].parse().unwrap()).unwrap_or(64);
    let pages: usize = args.iter().position(|a| a == "--pages").map(|i| args[i + 1].parse().unwrap()).unwrap_or(4096);
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let toks: Vec<u32> = std::fs::read_to_string(toks_path)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let t0 = std::time::Instant::now();
    let mut m = Qwen4::open(&shards, page, pages).expect("open");
    eprintln!("opened in {:.1}s", t0.elapsed().as_secs_f64());
    let mut sess = m.new_session().expect("session");
    let mut tr = Trace { layers: Vec::new(), hc_init: Vec::new() };
    let t1 = std::time::Instant::now();
    let logits = m.forward(&mut sess, &toks, Some(&mut tr)).expect("forward");
    eprintln!("forward of {} tokens in {:.1}s", toks.len(), t1.elapsed().as_secs_f64());

    let hcinit_ref = read_f32(&format!("{refdir}/hc_init.bin"));
    let (d, r, c) = stats(&tr.hc_init, &hcinit_ref);
    println!("hc_init        max_abs {:.3e} rel {:.3e} cos {:.7}", d, r, c);
    let mut first_bad: Option<usize> = None;
    for il in 0..tr.layers.len() {
        let ref_l = read_f32(&format!("{refdir}/l_last_{il}.bin"));
        let (d, r, c) = stats(&tr.layers[il], &ref_l);
        let flag = if r > 1e-2 { " <== above 1e-2" } else { "" };
        if flag != "" && first_bad.is_none() {
            first_bad = Some(il);
        }
        println!("l_last_{il:<3}      max_abs {:.3e} rel {:.3e} cos {:.7}{flag}", d, r, c);
    }
    let ref_logits = read_f32(&format!("{refdir}/logits.bin"));
    let n_vocab = ref_logits.len() / toks.len();
    let last = &ref_logits[(toks.len() - 1) * n_vocab..];
    let (d, r, c) = stats(&logits, last);
    let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
    println!("logits(last)   max_abs {:.3e} rel {:.3e} cos {:.7}  argmax rust {} ref {}", d, r, c, am(&logits), am(last));
    match first_bad {
        Some(il) => println!("first layer above 1e-2 relative: {il}"),
        None => println!("all layers within 1e-2 relative"),
    }
}
