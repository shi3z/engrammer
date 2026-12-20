//! Batched decode step (`GpuModel::decode_step_batched`, engrammer_gpu::forward_b) against `GpuModel::decode_batch` on
//! the real model, for B = 1, 3, 6 sequences with different prompts over 8 decode steps.
//!
//! Reference: `decode_batch` logits, CPU argmax (lowest index on ties). Candidate: the device step, which returns the
//! ids from its own argmax and (test entry point) the logits. The same reference tokens are fed back to both, so a
//! mismatch at one step does not propagate into later steps.
//! Checks per step: identical token ids; max abs logit difference / max abs reference logit < 1e-3.
//! Runs on the GPU and needs the model: `flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo test -p engrammer-gpu --test forward_b_gpu -- --ignored --nocapture`.
//! Env `ENGRAMMER_GGUF_DIR` overrides the model directory.
use std::path::PathBuf;

use engrammer_gpu::forward::{GpuModel, Limits, Sequence};

fn shards() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ]
}

/// Greedy choice with the lowest index on ties (as sample::argmax).
fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Distinct synthetic prompt for sequence `j` (4 + j tokens).
fn prompt(j: usize) -> Vec<u32> {
    (0..4 + j).map(|k| ((j * 7919 + k * 104729) % 200_000 + 100) as u32).collect()
}

#[test]
#[ignore = "needs the GPU and the model"]
fn batched_step_matches_decode_batch() {
    // Each device state is ~63 MiB per sequence (30 linear layers), so the two passes of a case run one after the other:
    // reference (decode_batch), then the batched step on fresh sequences. kv_pages covers one case at a time.
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 16, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards(), 0, limits).expect("open model");
    m.prepare_batched(8).expect("prepare_batched");
    for &b in &[1usize, 3, 6] {
        // reference pass: prefill, then 8 steps of decode_batch with CPU argmax; the ids are fed back
        let mut refs: Vec<Sequence> = Vec::new();
        let mut toks0: Vec<u32> = Vec::new();
        for j in 0..b {
            let mut r = m.new_sequence().unwrap();
            let lr = m.forward(&mut r, &prompt(j)).unwrap();
            toks0.push(argmax(&lr));
            refs.push(r);
        }
        let mut ref_steps: Vec<(Vec<u32>, Vec<Vec<f32>>)> = Vec::new();
        let mut toks = toks0.clone();
        for _ in 0..8 {
            let logits = {
                let mut rs: Vec<&mut Sequence> = refs.iter_mut().collect();
                m.decode_batch(&mut rs, &toks).unwrap()
            };
            let ids: Vec<u32> = logits.iter().map(|l| argmax(l)).collect();
            toks = ids.clone();
            ref_steps.push((ids, logits));
        }
        for sq in refs.drain(..) {
            m.release_sequence(sq).unwrap();
        }

        // candidate pass: same prompts, same fed-back tokens, the batched step
        let mut news: Vec<Sequence> = Vec::new();
        for j in 0..b {
            let mut n = m.new_sequence().unwrap();
            m.forward(&mut n, &prompt(j)).unwrap();
            news.push(n);
        }
        let mut first_diff: Option<usize> = None;
        let mut worst_rel = 0f32;
        let mut toks = toks0;
        for (step, (ref_ids, ref_logits)) in ref_steps.iter().enumerate() {
            let (ids, logits) = {
                let mut ns: Vec<&mut Sequence> = news.iter_mut().collect();
                m.decode_step_batched_logits(&mut ns, &toks).unwrap()
            };
            let scale = ref_logits.iter().flatten().fold(0f32, |a, &x| a.max(x.abs()));
            let mut d = 0f32;
            for (a, c) in ref_logits.iter().zip(&logits) {
                for (x, y) in a.iter().zip(c) {
                    d = d.max((x - y).abs());
                }
            }
            let rel = d / scale;
            worst_rel = worst_rel.max(rel);
            println!("B={b} step {step}: ids {:?} ref {:?} max|dlogit| {d:.3e} rel {rel:.3e}", ids, ref_ids);
            if (ids != *ref_ids || rel >= 1e-3) && first_diff.is_none() {
                first_diff = Some(step);
            }
            assert_eq!(&ids, ref_ids, "B={b} step {step}: token ids differ from decode_batch");
            assert!(rel < 1e-3, "B={b} step {step}: relative logit difference {rel:.3e}");
            toks = ref_ids.clone();
        }
        println!("B={b}: worst relative logit difference {worst_rel:.3e}, first differing step {first_diff:?}");
        for sq in news.drain(..) {
            m.release_sequence(sq).unwrap();
        }
    }
}
