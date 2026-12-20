//! Device-memory sizing (`GpuModel::open_sized`, memplan) and the numerics it must keep: greedy token ids of a B = 8
//! batched decode over 8 steps at mapped = 3, with the expert cache sized from the free memory.
//!
//! The expected ids are those of the pre-change build (HEAD, EXPERT_CACHE_SLOTS = 128) for the same prompts:
//! prompt i = [760 + i, 6511, 314], greedy after prefill, then 8 batched steps.
//! GPU test: `flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo test -p engrammer-gpu --test memplan2_gpu -- --ignored --nocapture`.
//! Env `ENGRAMMER_GGUF_DIR` overrides the model directory.
use std::path::PathBuf;

use engrammer_gpu::forward::{GpuModel, Limits, Sizing};
use engrammer_gpu::memplan as mp;

fn shards() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ]
}

/// Pre-change greedy ids, steps x B (from the HEAD build, mapped 3 and mapped 10 agree).
const EXPECTED: [[u32; 8]; 8] = [
    [3516, 1528, 1814, 1528, 1814, 1814, 1814, 24284],
    [4042, 314, 13, 314, 13, 271, 13, 314],
    [369, 14209, 198, 14209, 198, 72, 198, 45983],
    [6312, 13, 760, 11, 760, 599, 760, 13],
    [11, 561, 2724, 383, 3177, 264, 3177, 561],
    [414, 3177, 682, 279, 369, 3296, 369, 3177],
    [707, 557, 264, 9998, 1048, 11, 1048, 557],
    [13, 6725, 1248, 10629, 2046, 3069, 2046, 29099],
];
const EXPECTED_FIRST: [u32; 8] = [279; 8];

#[test]
fn slot_sizing_is_bounded() {
    let per = 3 * 2_301_952;
    assert_eq!(mp::expert_slots_fit(0, 512 * mp::MIB, per, 256), 1);
    assert_eq!(mp::expert_slots_fit(usize::MAX / 2, 0, per, 256), 256);
    let sh = mp::Shape::qwen4_35b_a3b();
    // shared prefill/decode scratch at max_t = 512, 64 pages of 128 positions, kpool 4 for the smallest block layout
    let shared = mp::prefill_shared_bytes(&sh, 512, 128 * 64, 4);
    assert!(shared > 100 * mp::MIB && shared < 400 * mp::MIB, "shared scratch {shared} B");
}

#[test]
#[ignore]
fn b8_decode_ids_match_pre_change_build() {
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 64, mapped_expert_layers: 3 };
    // margin 1024 MiB: eight sequences need about 8 x 63 MiB of linear state plus KV, which the default 512 MiB does not leave
    let sizing = Sizing { expert_margin_mib: 1024, ..Sizing::default() };
    let mut m = GpuModel::open_sized(&shards(), 0, limits, sizing).expect("open_sized");
    assert!(m.expert_slots >= 1, "expert cache sized");
    m.prepare_batched(8).expect("prepare_batched");
    let mut seqs = Vec::new();
    let mut last = Vec::new();
    for i in 0..8u32 {
        let mut sq = m.new_sequence().expect("new_sequence");
        let logits = m.forward(&mut sq, &[760 + i, 6511, 314]).expect("prefill");
        let am = logits.iter().enumerate().max_by(|p, q| p.1.partial_cmp(q.1).unwrap()).unwrap().0 as u32;
        last.push(am);
        seqs.push(sq);
    }
    assert_eq!(last, EXPECTED_FIRST.to_vec(), "first tokens after prefill");
    for (step, want) in EXPECTED.iter().enumerate() {
        let mut refs: Vec<&mut _> = seqs.iter_mut().collect();
        let ids = m.decode_step_batched(&mut refs, &last, None).expect("decode_step_batched");
        assert_eq!(ids, want.to_vec(), "step {step}");
        last = ids;
    }
}
