//! Cross-check of one real full-attention layer (layer 3, compress_ratio 4) against ggml.
//! The test is skipped unless `REFATT` (path to the built ggml reference, see ggml_ref/refatt.cpp) and `REFATT_GGUF`
//! (first shard of the model) are set. The reference reads raw GGUF tensor bytes that this test writes to a temp
//! directory, so the two sides see identical weights; ggml dequantizes them with its own `to_float`.
//! Example:
//!   REFATT=/path/refatt REFATT_GGUF=/path/Qwen4-...-00001-of-00002.gguf \
//!   LD_LIBRARY_PATH=$LLAMA/build/bin cargo test -p engrammer-model layer3_matches_ggml -- --nocapture

use super::tests::Rng;
use super::*;
use crate::hparams::Hparams;
use crate::weights::Weights;
use engrammer_gguf::{GgmlType, GgufFile};
use std::path::PathBuf;
use std::process::Command;

fn ggml_type_id(t: GgmlType) -> u32 {
    match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::Q4_0 => 2,
        GgmlType::Q4_1 => 3,
        GgmlType::Q5_0 => 6,
        GgmlType::Q5_1 => 7,
        GgmlType::Q8_0 => 8,
        GgmlType::Q8_1 => 9,
        GgmlType::Q2K => 10,
        GgmlType::Q3K => 11,
        GgmlType::Q4K => 12,
        GgmlType::Q5K => 13,
        GgmlType::Q6K => 14,
        GgmlType::Q8K => 15,
        GgmlType::IQ4NL => 20,
        GgmlType::I8 => 24,
        GgmlType::I16 => 25,
        GgmlType::I32 => 26,
        GgmlType::I64 => 27,
        GgmlType::F64 => 28,
        GgmlType::BF16 => 30,
        GgmlType::Other(v) => v,
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn max_abs(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |m, x| m.max(x.abs()))
}

#[test]
fn layer3_matches_ggml() {
    let (Some(bin), Some(model)) = (std::env::var_os("REFATT"), std::env::var_os("REFATT_GGUF")) else {
        eprintln!("skipped: set REFATT (ggml reference binary) and REFATT_GGUF (first GGUF shard) to run");
        return;
    };
    let mut g = GgufFile::open(&[PathBuf::from(model)]).expect("open GGUF");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let ratios = compress_ratios(&g).expect("compress_ratios");
    let il = 3;
    let kpool = ratios[il];
    eprintln!("compress_ratios: {ratios:?}");
    assert!(kpool > 0, "layer {il} has no indexer in this file (compress_ratio {kpool})");

    let dir = std::env::temp_dir().join(format!("refatt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut types = String::new();
    let tensors = [
        ("wq", "attn_q.weight"),
        ("wk", "attn_k.weight"),
        ("wv", "attn_v.weight"),
        ("wo", "attn_output.weight"),
        ("iq", "indexer.q_proj.weight"),
        ("ik", "indexer.k_proj.weight"),
        ("qn", "attn_q_norm.weight"),
        ("kn", "attn_k_norm.weight"),
        ("iqn", "indexer.q_norm.weight"),
        ("ikn", "indexer.k_norm.weight"),
    ];
    for (short, suffix) in tensors {
        let name = format!("blk.{il}.{suffix}");
        let info = g.tensors.get(&name).cloned().expect("tensor");
        let bytes = g.read_tensor_bytes(&name).expect("read tensor");
        std::fs::write(dir.join(format!("{short}.bin")), &bytes).unwrap();
        types += &format!("{short} {}\n", ggml_type_id(info.ty));
    }
    std::fs::write(dir.join("types.txt"), types).unwrap();

    // a short prompt: 14 positions = 3 complete pools of 4 plus an incomplete tail of 2
    let t = 14usize;
    let mut rng = Rng::new(77);
    let x: Vec<f32> = (0..t * hp.n_embd).map(|_| rng.unit()).collect();
    std::fs::write(dir.join("x.f32"), f32_bytes(&x)).unwrap();

    let mut w = Weights::new(g);
    let mut layer = FullAttention::load(&mut w, &hp, il, kpool, 0).expect("load layer");

    let mut outs = Vec::new();
    for top_k in [8usize, 2048] {
        let status = Command::new(&bin)
            .arg(&dir)
            .args([
                t.to_string(),
                kpool.to_string(),
                top_k.to_string(),
                hp.rms_eps.to_string(),
                hp.freq_base.to_string(),
                "4".to_string(),
            ])
            .status()
            .expect("run ggml reference");
        assert!(status.success(), "ggml reference failed for top_k {top_k}");
        let raw = std::fs::read(dir.join("y.f32")).unwrap();
        let y_ref: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        layer.cfg.top_k = top_k;
        let kc = FullAttention::kv_config(&layer.cfg, 16, 1).unwrap();
        let mut pool = PagePool::new(kc, 4);
        let mut table = PageTable::new(16).unwrap();
        let y = layer.forward(&mut pool, &mut table, 0, &x).expect("forward");

        let err = y.iter().zip(&y_ref).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        let rel = err / max_abs(&y_ref).max(1e-30);
        eprintln!("layer {il} top_k {top_k}: max|rust-ggml| = {err:.3e}, relative to max|ggml| = {rel:.3e}");
        assert!(rel < 1e-3, "top_k {top_k}: relative error {rel:.3e} exceeds 1e-3");
        outs.push(y);
    }
    // the selection must matter for this input, otherwise the check does not cover it
    let diff = outs[0].iter().zip(&outs[1]).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("top_k 8 vs 2048 (Rust): max difference {diff:.3e}");
    assert!(diff > 1e-5, "indexer selection did not change the output");
    let _ = std::fs::remove_dir_all(&dir);
}
