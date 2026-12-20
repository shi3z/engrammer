//! GPU logits vs the llama.cpp reference dump (tests/reference/refdump.cpp). Usage: gpu_check <ref_dir> <tokens.txt>
use engrammer_gpu::forward::{GpuModel, Limits};
use std::path::PathBuf;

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
    let logits = m.forward(&mut seq, &toks).unwrap();
    let refl: Vec<f32> = std::fs::read(format!("{}/logits.bin", a[1])).unwrap()
        .chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let n = logits.len();
    let last = &refl[(toks.len() - 1) * n..toks.len() * n];
    let (mut dmax, mut smax, mut dot, mut na, mut nb) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (x, y) in logits.iter().zip(last) {
        dmax = dmax.max((*x as f64 - *y as f64).abs());
        smax = smax.max((*y as f64).abs());
        dot += *x as f64 * *y as f64; na += (*x as f64).powi(2); nb += (*y as f64).powi(2);
    }
    let am = |v: &[f32]| v.iter().enumerate().max_by(|p, q| p.1.partial_cmp(q.1).unwrap()).unwrap().0;
    let n_layers_resid = {
        let r = std::fs::read(format!("{}/l_last_39.bin", a[1])).unwrap();
        r.len() / 4 / (toks.len() * 8192) * (toks.len() * 8192)
    };
    let _ = n_layers_resid;
    let r39: Vec<f32> = std::fs::read(format!("{}/l_last_39.bin", a[1])).unwrap()
        .chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let hcd = 8192usize;
    let last_resid = &r39[(toks.len() - 1) * hcd..toks.len() * hcd];
    let cpu_from_ref = cpu_head_from_residual(&shards, last_resid);
    let (mut d2, mut s2) = (0f64, 0f64);
    for (x, y) in cpu_from_ref.iter().zip(last) {
        d2 = d2.max((*x as f64 - *y as f64).abs());
        s2 = s2.max((*y as f64).abs());
    }
    println!("CPU head on reference residual vs llama.cpp logits: rel {:.3e}", d2 / s2);
    println!("GPU vs llama.cpp last logits: max_abs {:.4e} rel {:.4e} cos {:.7} argmax gpu {} ref {}",
             dmax, dmax / smax, dot / (na.sqrt() * nb.sqrt()), am(&logits), am(last));
}

/// CPU head applied to a given final residual row (reference l_last_39 last token): isolates the head.
pub fn cpu_head_from_residual(shards: &[PathBuf], resid: &[f32]) -> Vec<f32> {
    use engrammer_gguf::GgufFile;
    use engrammer_model::hparams::Hparams;
    use engrammer_model::hyperconnection::{hc_head, HcConfig};
    use engrammer_model::weights::Weights;
    let g = GgufFile::open(shards).unwrap();
    let hp = Hparams::from_gguf(&g).unwrap();
    let cfg = HcConfig::from_hparams(&hp);
    let mut w = Weights::new(g);
    let head = hc_head(&cfg, &mut w, resid).unwrap();
    w.matvec("output.weight", &head).unwrap()
}
