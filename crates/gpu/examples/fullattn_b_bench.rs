//! Benchmark of one batched decode step of one QSA full-attention layer (engrammer_gpu::fullattn_b) against B single-
//! sequence calls (engrammer_gpu::fullattn::FullAttnLayer::forward with t = 1). Layer blk.3 (compress ratio 4) of the
//! GGUF model; the pool holds one layer (n_layers = 1, kv_layer = 0) so that 2048 pages fit in device memory.
//! All sequences share one context length C (seq_len = C after the step's token). KV pages are zero-filled (memset at
//! allocation); the kernels do the same work for any values, and the indexer selection is rank counting (data-independent
//! in cost), so the timings do not depend on the values.
//!
//! Run through the GPU lock: flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example fullattn_b_bench
//! Timing: CUDA events around the queued work, median of 20 calls after 3 warm-up calls, one sync per call.
//!
//! Reported per (C, B):
//! - core: `fullattn_b::decode` only (6 launches, independent of B);
//! - batched: `project_rows` + `decode` + `out_rows` (the projections and output GEMVs are per row, 6B launches);
//! - single: B calls of `FullAttnLayer::forward` (t = 1), each with its own projections and output GEMV.
//! KV bytes (unique): per sequence, the K and V of the selected positions (all KV heads, f32) plus the pooled indexer
//! keys read by the score kernel (all completed blocks). Effective bandwidth = B * that / core time.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{stats, Event, Gpu, Stream};
use engrammer_backend_cuda::CUdeviceptr;
use engrammer_gguf::GgufFile;
use engrammer_gpu::fullattn::{kv_config, FullAttnLayer, FullAttnScratch, KvPool, PageTable};
use engrammer_gpu::fullattn_b::{decode, out_rows, project_rows, BatchScratch, BatchTables};
use engrammer_model::full_attention::FullAttnConfig;
use engrammer_model::hparams::Hparams;

const PS: usize = 128;
const IL: usize = 3;
const KV_LAYER: usize = 0;
const CTXS: [usize; 3] = [512, 2048, 8192];
const BS: [usize; 6] = [1, 2, 4, 8, 16, 32];
const MAX_B: usize = 32;
const MAX_CTX: usize = 8192;
const ITERS: usize = 20;

fn model_dir() -> PathBuf {
    std::env::var_os("ENGRAMMER_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
    })
}

fn h2d_f32(gpu: &Gpu, s: &Stream, dst: CUdeviceptr, host: &[f32]) -> Result<(), String> {
    let bytes = host.len() * 4;
    let mut h = gpu.pinned(bytes)?;
    for (d, v) in h.as_mut_slice().chunks_exact_mut(4).zip(host) {
        d.copy_from_slice(&v.to_le_bytes());
    }
    gpu.h2d_async(dst, h.as_slice().as_ptr(), bytes, s)?;
    s.sync()
}

/// Median over ITERS timed calls (average of the two middle values), after warm-up.
fn median_ms(s: &Stream, mut f: impl FnMut() -> Result<(), String>) -> Result<f64, String> {
    for _ in 0..3 {
        f()?;
    }
    s.sync()?;
    let (a, b) = (Event::new()?, Event::new()?);
    let mut v = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        a.record(s)?;
        f()?;
        b.record(s)?;
        b.synchronize()?;
        v.push(b.elapsed_ms(&a)? as f64);
    }
    v.sort_by(|x, y| x.partial_cmp(y).unwrap());
    Ok((v[ITERS / 2 - 1] + v[ITERS / 2]) / 2.0)
}

fn main() -> Result<(), String> {
    let parts = [model_dir().join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
                 model_dir().join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")];
    let mut g = GgufFile::open(&parts[..]).map_err(|e| e.to_string())?;
    let hp = Hparams::from_gguf(&g)?;
    let gpu = Gpu::open(0)?;
    let s = gpu.stream()?;
    let layer = FullAttnLayer::load(&gpu, &mut g, IL, FullAttnConfig::from_hparams(&hp, 4), KV_LAYER)?;
    let c = &layer.cfg;
    let (kp, hd, ne) = (c.kpool, c.head_dim, c.n_embd);
    let qw = c.n_head * hd;
    let kvw = c.n_head_kv * hd;
    let budget = c.top_k / kp;
    let pcfg = kv_config(c, PS, 1)?;
    let slot = pcfg.slot_floats();
    println!("layer blk.{IL}: n_embd {ne}, n_head {}, n_head_kv {}, head_dim {hd}, idx_heads {}, idx_dim {}, kpool {kp}, \
              top_k {} (budget {budget} blocks), page {PS}, slot {slot} floats",
             c.n_head, c.n_head_kv, c.idx_n_head, c.idx_dim, c.top_k);

    let cap = MAX_B * MAX_CTX.div_ceil(PS);
    let mut pool = KvPool::new(&gpu, pcfg, cap)?;
    let mut bt = BatchTables::new(&gpu, MAX_B, MAX_CTX / PS, PS)?;
    let bs = BatchScratch::new(&gpu, c, MAX_B, MAX_CTX)?;
    let mut sc1 = FullAttnScratch::new(&gpu, c, PS, 1, MAX_CTX)?;

    // random inputs (values do not affect the timing)
    let mut seed = 0x1234_5678u32;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        }).collect()
    };
    let x = gpu.alloc(MAX_B * ne * 4)?;
    let y_b = gpu.alloc(MAX_B * ne * 4)?;
    let y_s = gpu.alloc(MAX_B * ne * 4)?;
    h2d_f32(&gpu, &s, x.ptr, &rnd(MAX_B * ne))?;
    h2d_f32(&gpu, &s, bs.qf.ptr, &rnd(MAX_B * 2 * qw))?;
    h2d_f32(&gpu, &s, bs.kraw.ptr, &rnd(MAX_B * kvw))?;
    h2d_f32(&gpu, &s, bs.vraw.ptr, &rnd(MAX_B * kvw))?;
    h2d_f32(&gpu, &s, bs.iqraw.ptr, &rnd(MAX_B * c.idx_n_head * c.idx_dim))?;
    h2d_f32(&gpu, &s, bs.ikraw.ptr, &rnd(MAX_B * c.idx_dim))?;

    println!("ctx     B  core_ms  core_launches  batched_ms  batched_launches  single_B_ms  kv_MB_per_call  core_GB/s");
    for &ctx in &CTXS {
        for &b in &BS {
            // B sequences of length ctx, pages reserved on the pool
            let mut tabs: Vec<PageTable> = Vec::with_capacity(b);
            for _ in 0..b {
                let mut t = PageTable::new(PS)?;
                t.reserve(&gpu, &mut pool, &s, ctx)?;
                tabs.push(t);
            }
            let lens = vec![ctx; b];
            let pages: Vec<&[u32]> = tabs.iter().map(|t| t.pages()).collect();
            bt.upload(&gpu, &s, &lens, &pages)?;
            s.sync()?;

            let nd = ctx / kp;
            let n_sel = nd.min(budget) * kp + ctx % kp;
            let kv_bytes = b * (n_sel * 2 * kvw * 4 + nd * c.idx_dim * 4);

            // launches of one core call and of one batched full call
            let l0 = stats::snapshot().launches;
            decode(&layer, &gpu, &s, &pool, &bt, &bs, b, ctx)?;
            s.sync()?;
            let core_launches = stats::snapshot().launches - l0;
            let l1 = stats::snapshot().launches;
            project_rows(&layer, &gpu, &s, x.ptr, b, &bs)?;
            decode(&layer, &gpu, &s, &pool, &bt, &bs, b, ctx)?;
            out_rows(&layer, &gpu, &s, &bs, b, y_b.ptr)?;
            s.sync()?;
            let batched_launches = stats::snapshot().launches - l1;

            let core_ms = median_ms(&s, || decode(&layer, &gpu, &s, &pool, &bt, &bs, b, ctx))?;
            let batched_ms = median_ms(&s, || {
                project_rows(&layer, &gpu, &s, x.ptr, b, &bs)?;
                decode(&layer, &gpu, &s, &pool, &bt, &bs, b, ctx)?;
                out_rows(&layer, &gpu, &s, &bs, b, y_b.ptr)
            })?;
            let single_ms = median_ms(&s, || {
                for (i, t) in tabs.iter_mut().enumerate() {
                    let xi = x.ptr + (i * ne * 4) as u64;
                    let yi = y_s.ptr + (i * ne * 4) as u64;
                    layer.forward(&gpu, &s, &mut pool, t, &mut sc1, ctx - 1, 1, xi, yi)?;
                }
                Ok(())
            })?;
            let gbs = kv_bytes as f64 / (core_ms * 1e-3) / 1e9;
            println!("{ctx:<6} {b:>3} {core_ms:9.4} {core_launches:14} {batched_ms:11.4} {batched_launches:17} {single_ms:12.4} {:15.2} {gbs:10.1}",
                     kv_bytes as f64 / 1e6);

            for t in tabs.iter_mut() {
                t.release_all(&mut pool);
            }
        }
    }
    Ok(())
}
