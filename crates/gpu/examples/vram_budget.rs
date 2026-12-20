//! VRAM budget of the engine with explicit sizing (`GpuModel::open_sized`), measured with cuMemGetInfo, and the
//! batched decode identity run (greedy ids for B sequences over N steps).
//!
//! Usage (one GPU process at a time, under `flock $CLAUDE_JOB_DIR/tmp/gpu.lock`):
//!   vram_budget [--mapped 3] [--kv-pages 64] [--max-tokens 512] [--max-batch 32] [--chunk N] [--slots N]
//!               [--margin-mib 512] [--b 8] [--steps 8] [--json <path>]
//! Prints free device memory after open, the expert slots per mapped layer, free memory after prepare_batched and
//! after the sequences, and the greedy token ids. `--json` writes the same numbers as a JSON object.
//!
//! The per-class figures are analytic (`memplan`): every formula mirrors one allocation of `open_sized`, and the
//! measured free-memory deltas printed here are the check on them.
use std::path::PathBuf;

use engrammer_gpu::forward::{GpuModel, Limits, Sizing, MAX_BATCH};
use engrammer_gpu::memplan as mp;

const GGUF_DIR_DEFAULT: &str = "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL";

fn arg(v: &[String], k: &str) -> Option<String> {
    v.iter().position(|a| a == k).and_then(|i| v.get(i + 1)).cloned()
}

fn num(v: &[String], k: &str, d: usize) -> usize {
    arg(v, k).and_then(|s| s.parse().ok()).unwrap_or(d)
}

fn shards() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR").unwrap_or_else(|_| GGUF_DIR_DEFAULT.into());
    vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ]
}

/// FNV-1a over the bit patterns of the logits (identity check of the numerics).
fn fnv(v: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in v {
        for byte in x.to_bits().to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn mib(b: usize) -> f64 {
    b as f64 / mp::MIB as f64
}

fn main() {
    let v: Vec<String> = std::env::args().collect();
    let mapped = num(&v, "--mapped", 3);
    let kv_pages = num(&v, "--kv-pages", 64);
    let max_tokens = num(&v, "--max-tokens", 512);
    let page_size = 128;
    let max_batch = num(&v, "--max-batch", MAX_BATCH);
    let chunk = arg(&v, "--chunk").and_then(|s| s.parse().ok());
    let slots = arg(&v, "--slots").and_then(|s| s.parse().ok());
    let margin = num(&v, "--margin-mib", 512);
    let b = num(&v, "--b", 8);
    let steps = num(&v, "--steps", 8);
    let json = arg(&v, "--json").map(PathBuf::from);
    let logits = v.iter().any(|a| a == "--logits");

    let limits = Limits { max_tokens, page_size, kv_pages, mapped_expert_layers: mapped };
    let sizing = Sizing { max_batch, prefill_chunk: chunk, expert_slots: slots, expert_margin_mib: margin };

    // free memory before the model (context and modules are allocated by Gpu::open inside open_sized)
    let mut m = GpuModel::open_sized(&shards(), 0, limits, sizing).expect("open_sized");
    let (free_open, total) = m.vram_free_total();
    let slots_used = m.expert_slots;
    println!("total device {:.0} MiB; free after open_sized {:.1} MiB; expert slots per mapped layer {}",
             mib(total), mib(free_open), slots_used);

    m.prepare_batched(b.max(1)).expect("prepare_batched");
    let (free_prep, _) = m.vram_free_total();
    println!("free after prepare_batched(B={b}) {:.1} MiB", mib(free_prep));

    let n = b;
    let mut seqs = Vec::new();
    let mut last: Vec<u32> = Vec::new();
    for i in 0..n {
        let mut sq = m.new_sequence().expect("new_sequence");
        let prompt: Vec<u32> = vec![760 + i as u32, 6511, 314];
        let lg = m.forward(&mut sq, &prompt).expect("prefill");
        println!("prefill seq {i} logits fnv {:016x}", fnv(&lg));
        let am = lg.iter().enumerate().max_by(|p, q| p.1.partial_cmp(q.1).unwrap()).unwrap().0 as u32;
        last.push(am);
        seqs.push(sq);
    }
    let first_tokens = last.clone();
    let mut ids_log: Vec<Vec<u32>> = Vec::new();
    for _ in 0..steps {
        let mut refs: Vec<&mut _> = seqs.iter_mut().collect();
        let ids = if logits {
            let (ids, rows) = m.decode_step_batched_logits(&mut refs, &last).expect("decode_step_batched_logits");
            let hs: Vec<String> = rows.iter().map(|r| format!("{:016x}", fnv(r))).collect();
            println!("step {} logits fnv {}", ids_log.len(), hs.join(" "));
            ids
        } else {
            m.decode_step_batched(&mut refs, &last, None).expect("decode_step_batched")
        };
        ids_log.push(ids.clone());
        last = ids;
    }
    let (free_end, _) = m.vram_free_total();
    println!("free after {n} sequences and {steps} steps {:.1} MiB", mib(free_end));
    println!("first tokens: {first_tokens:?}");
    for (i, ids) in ids_log.iter().enumerate() {
        println!("step {i} ids: {ids:?}");
    }

    // one expert slot over the mapped layers (2.30 MB per expert and layer, expert_cache.rs LayerSpec)
    let per_slot_all = mapped * 2301952;
    println!("one expert slot over {mapped} mapped layers: {:.3} MiB", mib(per_slot_all));

    if let Some(path) = json {
        let body = format!(
            "{{\n  \"mapped\": {mapped}, \"kv_pages\": {kv_pages}, \"max_tokens\": {max_tokens}, \"max_batch\": {max_batch}, \
\"prefill_chunk\": {}, \"expert_margin_mib\": {margin},\n  \"expert_slots\": {slots_used}, \"expert_slot_mib_all_mapped\": {:.4},\n  \
\"total_mib\": {:.1}, \"free_after_open_mib\": {:.1}, \"free_after_prepare_mib\": {:.1}, \"free_after_seqs_mib\": {:.1}\n}}\n",
            chunk.map_or("null".to_string(), |c| c.to_string()), mib(per_slot_all), mib(total), mib(free_open),
            mib(free_prep), mib(free_end));
        std::fs::write(&path, body).expect("write json");
        println!("wrote {}", path.display());
    }
}
