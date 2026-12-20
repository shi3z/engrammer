//! Batched prefill path (`GpuModel::forward` with t > 1) against token-by-token decode on the same model (t = 1 calls,
//! which keep the per-token kernels). Checks the prefill logits and argmax, and one decode step after the prefill.
//! Requires the model: ENGRAMMER_GGUF_DIR overrides its directory.
use std::path::PathBuf;

use engrammer_gpu::forward::{GpuModel, Limits};

fn shards() -> Vec<PathBuf> {
    let dir = std::env::var_os("ENGRAMMER_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
    });
    vec![dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")]
}

/// (max abs difference / max abs reference, argmax of a, argmax of b)
fn cmp(a: &[f32], b: &[f32]) -> (f32, usize, usize) {
    assert_eq!(a.len(), b.len());
    let mag = b.iter().fold(0f32, |m, v| m.max(v.abs()));
    let abs = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    (abs / mag, argmax(a), argmax(b))
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

fn prompt(t: usize, vocab: usize) -> Vec<u32> {
    (0..t).map(|i| (1000 + (37 * i + 11 * (i * i) % 997) % (vocab - 2000)) as u32).collect()
}

#[test]
fn prefill_matches_token_by_token_decode() {
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 16, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards(), 0, limits).expect("open model");
    let vocab = m.hp.vocab;
    for &t in &[37usize, 128] {
        let toks = prompt(t, vocab);

        // batched prefill
        let mut sp = m.new_sequence().unwrap();
        let lp = m.forward(&mut sp, &toks).unwrap();

        // reference: one token per call
        let mut sr = m.new_sequence().unwrap();
        let mut lr = Vec::new();
        for &tok in &toks {
            lr = m.forward(&mut sr, &[tok]).unwrap();
        }

        let (rel, ap, ar) = cmp(&lp, &lr);
        println!("T={t}: prefill vs token-by-token logits rel {rel:.3e}, argmax {ap} / {ar}");
        assert!(rel < 1e-4, "T={t}: prefill logits differ from token-by-token decode, rel {rel}");
        assert_eq!(ap, ar, "T={t}: argmax differs");

        // one decode step after the prefill, on the greedy token
        let next = ar as u32;
        let dp = m.forward(&mut sp, &[next]).unwrap();
        let dr = m.forward(&mut sr, &[next]).unwrap();
        let (rel_d, dap, dar) = cmp(&dp, &dr);
        println!("T={t}: decode after prefill vs token-by-token rel {rel_d:.3e}, argmax {dap} / {dar}");
        assert!(rel_d < 1e-4, "T={t}: decode after prefill differs, rel {rel_d}");
        assert_eq!(dap, dar);

        for s in [sp, sr] {
            m.release_sequence(s).unwrap();
        }
    }
}
