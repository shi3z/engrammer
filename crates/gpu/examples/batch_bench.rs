//! Aggregate decode throughput for batch sizes 1..16 (batched decode_batch). Each sequence prefills the same 16-token
//! prompt (not timed), then N decode steps run with the whole batch. Reports tok/s (sum over sequences), ms per step,
//! kernel launches per step, host<->device bytes per step, and device memory in use.
use engrammer_backend_cuda::runtime::stats;
use engrammer_gpu::forward::{GpuModel, Limits};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let steps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(16);
    let batches: Vec<usize> = args.get(2).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![1, 2, 4, 8, 16]);
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 64, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards, 0, limits).unwrap();
    let prompt: Vec<u32> = (0..16).map(|i| 1000 + 37 * i as u32).collect();
    let (f0, _) = m.vram_free_total();
    for &b in &batches {
        let mut seqs: Vec<_> = (0..b).map(|_| m.new_sequence().unwrap()).collect();
        for s in seqs.iter_mut() {
            m.forward(s, &prompt).unwrap();
        }
        let mut toks: Vec<u32> = vec![2000; b];
        // one warm-up step (module loads, first touches), not timed
        {
            let mut refs: Vec<&mut _> = seqs.iter_mut().collect();
            m.decode_batch(&mut refs, &toks).unwrap();
        }
        let before = stats::snapshot();
        let t0 = Instant::now();
        for _ in 0..steps {
            let mut refs: Vec<&mut _> = seqs.iter_mut().collect();
            let out = m.decode_batch(&mut refs, &toks).unwrap();
            for (i, l) in out.iter().enumerate() {
                toks[i] = l.iter().enumerate().max_by(|p, q| p.1.partial_cmp(q.1).unwrap()).unwrap().0 as u32;
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let after = stats::snapshot();
        let (free, _) = m.vram_free_total();
        println!("batch {:2}: aggregate {:8.1} tok/s | {:7.2} ms/step | {:6.0} launches/step | {:9.0} B H2D/step | {:9.0} B D2H/step | syncs/step {:.1} | device used {:.2} GiB (+{:.2} GiB since load)",
                 b, (b * steps) as f64 / dt, 1000.0 * dt / steps as f64,
                 (after.launches - before.launches) as f64 / steps as f64,
                 (after.h2d_bytes - before.h2d_bytes) as f64 / steps as f64,
                 (after.d2h_bytes - before.d2h_bytes) as f64 / steps as f64,
                 (after.syncs - before.syncs) as f64 / steps as f64,
                 ((limits_total() - free as f64)) / (1u64 << 30) as f64,
                 (f0 as f64 - free as f64) / (1u64 << 30) as f64);
        for s in seqs {
            drop(s);
        }
    }
}

fn limits_total() -> f64 {
    23.581 * (1u64 << 30) as f64
}
