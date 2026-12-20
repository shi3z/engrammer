//! Prefill throughput of one linear-attention layer (layer 0) and one full-attention layer (layer 3) with the real
//! weight shapes and random input, for T = 128, 512, 2048, 8192. CUDA events around each call; the first call of
//! each variant is a warm-up. MoE is not part of these layers and is not measured.
//! Run: flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example prefill_bench
//! ENGRAMMER_GGUF_DIR overrides the directory holding the two GGUF shards.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{stats, Event, Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::fullattn::{kv_config, FullAttnLayer, FullAttnScratch, KvPool, PageTable};
use engrammer_gpu::gemv::WKind;
use engrammer_gpu::linattn::{self, LinearScratch, LinearStateGpu, LinearWeightsGpu};
use engrammer_gpu::prefill::{gemm, linattn_block, delta_rule_sequential, LinearPrefillScratch};
use engrammer_model::full_attention::{compress_ratios, FullAttnConfig};
use engrammer_model::hparams::Hparams;
use engrammer_model::linear_attention::LinearDims;

const DM: usize = 2048;
const LIN_LAYER: usize = 0;
const FULL_LAYER: usize = 3;
const PAGE: usize = 128;
const MAX_T: usize = 8192;

fn open_model() -> GgufFile {
    let dir = std::env::var_os("ENGRAMMER_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
    });
    let a = dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
    let b = dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf");
    GgufFile::open(&[a.to_str().unwrap(), b.to_str().unwrap()]).expect("open GGUF shards")
}

fn rand_f32_dev(gpu: &Gpu, s: &Stream, n: usize) -> DeviceBuf {
    let mut v = Vec::with_capacity(n * 4);
    let mut seed = 0x9e3779b9u32;
    for _ in 0..n {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
        v.extend_from_slice(&x.to_le_bytes());
    }
    let dev = gpu.alloc(v.len()).unwrap();
    let mut pin = gpu.pinned(v.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&v);
    gpu.h2d_async(dev.ptr, pin.as_slice().as_ptr(), v.len(), s).unwrap();
    s.sync().unwrap();
    dev
}

/// Mean and min ms over `runs` timed calls after one warm-up.
fn time_ms(s: &Stream, runs: usize, mut f: impl FnMut()) -> (f32, f32) {
    let (a, b) = (Event::new().unwrap(), Event::new().unwrap());
    f();
    s.sync().unwrap();
    let mut ms = Vec::new();
    for _ in 0..runs {
        a.record(s).unwrap();
        f();
        b.record(s).unwrap();
        b.synchronize().unwrap();
        ms.push(b.elapsed_ms(&a).unwrap());
    }
    let mean = ms.iter().sum::<f32>() / runs as f32;
    (mean, ms.iter().cloned().fold(f32::MAX, f32::min))
}

fn main() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let mut g = open_model();
    let hp = Hparams::from_gguf(&g).unwrap();
    assert!(hp.recurrent[LIN_LAYER] && !hp.recurrent[FULL_LAYER]);
    let d = LinearDims::from_hparams(&hp);
    let n_linear = hp.recurrent.iter().filter(|&&r| r).count();
    let n_layers = hp.n_layer;
    println!("model: {n_layers} layers, {n_linear} linear-attention, {} full-attention (MoE not measured)", n_layers - n_linear);

    // linear-attention layer 0
    let lw = LinearWeightsGpu::upload(&gpu, &mut g, LIN_LAYER).unwrap();
    // full-attention layer 3
    let ratios = compress_ratios(&g).unwrap();
    let fcfg = FullAttnConfig::from_hparams(&hp, ratios[FULL_LAYER]);
    let fl = FullAttnLayer::load(&gpu, &mut g, FULL_LAYER, fcfg.clone(), 0).unwrap();
    let pc = kv_config(&fcfg, PAGE, 1).unwrap();
    let mut pool = KvPool::new(&gpu, pc, MAX_T / PAGE + 1).unwrap();
    let mut fsc = FullAttnScratch::new(&gpu, &fcfg, PAGE, MAX_T, MAX_T).unwrap();

    drop(g);

    let mut lsc_old = LinearScratch::new(&gpu, MAX_T).unwrap();
    let mut lsc = LinearPrefillScratch::new(&gpu, MAX_T).unwrap();
    let x = rand_f32_dev(&gpu, &s, MAX_T * DM);
    let y = gpu.alloc(MAX_T * DM * 4).unwrap();
    // scratch for the full-attention projection GEMM timing (largest output is 2 * n_head * head_dim per token)
    let dummy = gpu.alloc(MAX_T * 2 * fcfg.n_head * fcfg.head_dim * 4).unwrap();
    let mut st_old = LinearStateGpu::zeros(&gpu, &s).unwrap();
    let mut st_new = LinearStateGpu::zeros(&gpu, &s).unwrap();

    println!();
    println!("per-layer times in ms (mean of runs; T tokens from a fresh state, random input)");
    println!("{:>5} | {:>10} {:>10} | {:>9} {:>9} {:>9} | {:>10} {:>10} | {:>9} {:>9}",
             "T", "lin-old", "lin-gemm", "rec", "gemm-3", "other", "full-old", "full-gemmP", "lin tok/s", "full tok/s");
    let mut rows = Vec::new();
    for &t in &[128usize, 512, 2048, 8192] {
        let runs = if t >= 2048 { 3 } else { 5 };
        let xin = x.ptr;
        // linear attention, existing per-token GEMV path
        let (lin_old, _) = time_ms(&s, runs, || {
            linattn::prefill(&gpu, &s, &d, &lw, &mut st_old, &mut lsc_old, xin, y.ptr, t).unwrap();
        });
        // linear attention, GEMM projections
        let (lin_new, _) = time_ms(&s, runs, || {
            linattn_block(&gpu, &s, &d, &lw, &mut st_new, &lsc, xin, y.ptr, t).unwrap();
        });
        // recurrence alone (buffers hold valid values from the block above)
        let (rec, _) = time_ms(&s, runs, || {
            delta_rule_sequential(&gpu, &s, &d, &lw, &mut st_new, &lsc, t).unwrap();
        });
        // the three projection GEMMs alone
        let (gemm3, _) = time_ms(&s, runs, || {
            gemm(&gpu, WKind::Q8_0, lw.qkvz.ptr(), xin, lsc.qkvz.ptr, 12288, DM, t, &s).unwrap();
            gemm(&gpu, WKind::Q8_0, lw.ba.ptr(), xin, lsc.ba.ptr, 64, DM, t, &s).unwrap();
            gemm(&gpu, WKind::Q8_0, lw.out.ptr(), lsc.gated.ptr, y.ptr, DM, 4096, t, &s).unwrap();
        });
        // full attention layer 3 as it is (per-token GEMV projections), fresh page table per call
        let (full_old, _) = time_ms(&s, runs, || {
            let mut table = PageTable::new(PAGE).unwrap();
            fl.forward(&gpu, &s, &mut pool, &mut table, &mut fsc, 0, t, xin, y.ptr).unwrap();
            table.release_all(&mut pool);
        });
        // the four full-attention projections as GEMMs (what a GEMM version of fullattn would issue)
        let (full_gemm_proj, _) = time_ms(&s, runs, || {
            let (wq, wk, wv, wo) = (&fl.w.wq, &fl.w.wk, &fl.w.wv, &fl.w.wo);
            let qw = fcfg.n_head * fcfg.head_dim;
            let kvw = fcfg.n_head_kv * fcfg.head_dim;
            // outputs go to a scratch buffer (timing only); wo reads an attention-sized buffer
            gemm(&gpu, wq.wkind().unwrap(), wq.ptr(), xin, dummy.ptr, 2 * qw, DM, t, &s).unwrap();
            gemm(&gpu, wk.wkind().unwrap(), wk.ptr(), xin, dummy.ptr, kvw, DM, t, &s).unwrap();
            gemm(&gpu, wv.wkind().unwrap(), wv.ptr(), xin, dummy.ptr, kvw, DM, t, &s).unwrap();
            gemm(&gpu, wo.wkind().unwrap(), wo.ptr(), dummy.ptr, y.ptr, DM, qw, t, &s).unwrap();
        });
        let other = lin_new - gemm3 - rec;
        let lin_tps = t as f32 / (lin_new / 1000.0);
        let full_tps = t as f32 / (full_old / 1000.0);
        println!("{t:>5} | {lin_old:>10.3} {lin_new:>10.3} | {rec:>9.3} {gemm3:>9.3} {other:>9.3} | {full_old:>10.3} {full_gemm_proj:>10.3} | {lin_tps:>9.0} {full_tps:>9.0}");
        rows.push((t, lin_old, lin_new, rec, gemm3, full_old, full_gemm_proj));
    }

    println!();
    println!("extrapolated full-model prefill (MoE excluded), ms = {n_linear} x linear + {} x full, using lin-gemm and full-old:",
             n_layers - n_linear);
    println!("{:>5} | {:>14} {:>14} | {:>12} {:>12}", "T", "model ms (lin-old)", "model ms (lin-gemm)", "tok/s (old)", "tok/s (gemm)");
    for &(t, lo, ln, _, _, fo, _) in &rows {
        let old = n_linear as f32 * lo + (n_layers - n_linear) as f32 * fo;
        let new = n_linear as f32 * ln + (n_layers - n_linear) as f32 * fo;
        println!("{t:>5} | {old:>14.1} {new:>14.1} | {:>12.0} {:>12.0}", t as f32 / (old / 1000.0), t as f32 / (new / 1000.0));
    }
    let _ = (lsc_old.max_t, lsc.max_t);
}
