//! Batched linear attention decode (linattn_b) vs B calls of the single-sequence path, layer 0 with real weights.
//! Run: flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example linattn_b_bench
//! Timings: CUDA events, median of 20 runs. Batched = one decode_batch call (2 launches). Single core = B times the
//! five kernels of linattn::decode's core (gates, conv, conv_state, l2, delta; no projections, no ssm_out).
//! Single full = B calls of linattn::decode (projections, core, ssm_out). The ssm_out GEMV is excluded from the batched
//! timing (it belongs to the batched GEMM); the full single path includes it.
use engrammer_backend_cuda::runtime::{stats, Arg, Event, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::linattn::{decode, LinearScratch, LinearStateGpu, LinearWeightsGpu};
use engrammer_gpu::linattn_b::{decode_batch, LinearBatchScratch};
use engrammer_model::hparams::Hparams;
use engrammer_model::linear_attention::LinearDims;

const DM: usize = 2048;
const QKVZ: usize = 12288;
const VD: usize = 4096;
const LAYER: usize = 0;
const RUNS: usize = 20;
const BS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];

fn open_model() -> GgufFile {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR").unwrap_or_else(|_| {
        "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into()
    });
    let a = format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
    let b = format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf");
    GgufFile::open(&[a.as_str(), b.as_str()]).expect("open GGUF shards")
}

fn lcg_vec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn dev_f32(gpu: &Gpu, s: &Stream, host: &[f32]) -> DeviceBuf {
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dev = gpu.alloc(bytes.len()).unwrap();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&bytes);
    gpu.h2d_async(dev.ptr, pin.as_slice().as_ptr(), bytes.len(), s).unwrap();
    s.sync().unwrap();
    dev
}

fn dev_u64(gpu: &Gpu, s: &Stream, host: &[u64]) -> DeviceBuf {
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dev = gpu.alloc(bytes.len()).unwrap();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&bytes);
    gpu.h2d_async(dev.ptr, pin.as_slice().as_ptr(), bytes.len(), s).unwrap();
    s.sync().unwrap();
    dev
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// The five launches of the single-token core of linattn::prefill (T = 1), on caller buffers.
#[allow(clippy::too_many_arguments)]
fn single_core(gpu: &Gpu, s: &Stream, d: &LinearDims, w: &LinearWeightsGpu, st: &LinearStateGpu, qkvz: CUdeviceptr,
               ba: CUdeviceptr, beta: CUdeviceptr, decay: CUdeviceptr, cv: CUdeviceptr, gated: CUdeviceptr) {
    gpu.launch("linattn", "linattn_gates", [1, 1, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(ba), Arg::Ptr(w.dt_bias.ptr()), Arg::Ptr(w.a.ptr()), Arg::Ptr(beta), Arg::Ptr(decay),
                 Arg::I32(1)]).unwrap();
    gpu.launch("linattn", "linattn_conv", [(8192u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(qkvz), Arg::Ptr(st.conv.ptr), Arg::Ptr(w.conv_w.ptr()), Arg::Ptr(cv), Arg::I32(1)]).unwrap();
    gpu.launch("linattn", "linattn_conv_state", [64, 1, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(qkvz), Arg::Ptr(st.conv.ptr), Arg::I32(1)]).unwrap();
    gpu.launch("linattn", "linattn_l2", [1, 32, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(cv), Arg::F32(d.eps), Arg::I32(1)]).unwrap();
    gpu.launch("linattn", "linattn_delta", [32, 1, 1], [128, 1, 1], 0, s,
               &[Arg::Ptr(cv), Arg::Ptr(decay), Arg::Ptr(beta), Arg::Ptr(st.recurrent.ptr), Arg::Ptr(qkvz),
                 Arg::Ptr(w.norm.ptr()), Arg::Ptr(gated), Arg::F32(d.eps), Arg::I32(1)]).unwrap();
}

fn main() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let mut g = open_model();
    let hp = Hparams::from_gguf(&g).unwrap();
    let d = LinearDims::from_hparams(&hp);
    let w = LinearWeightsGpu::upload(&gpu, &mut g, LAYER).unwrap();
    drop(g);

    let maxb = *BS.last().unwrap();
    // inputs for up to maxb sequences: x (normalised hidden), projections (qkvz, ba) and their per-sequence buffers
    let x = dev_f32(&gpu, &s, &lcg_vec(maxb * DM, 4242));
    let qkvz = dev_f32(&gpu, &s, &lcg_vec(maxb * QKVZ, 4343));
    let ba = dev_f32(&gpu, &s, &lcg_vec(maxb * 64, 4444));
    let mut scb = LinearBatchScratch::new(&gpu, maxb).unwrap();
    // single-path buffers (one token)
    let beta = gpu.alloc(32 * 4).unwrap();
    let decay = gpu.alloc(32 * 4).unwrap();
    let cv = gpu.alloc(8192 * 4).unwrap();
    let gated = gpu.alloc(VD * 4).unwrap();
    let mut sc1 = LinearScratch::new(&gpu, 1).unwrap();
    let y = gpu.alloc(DM * 4).unwrap();

    let mut states: Vec<LinearStateGpu> = (0..maxb).map(|_| LinearStateGpu::zeros(&gpu, &s).unwrap()).collect();
    let conv_ptrs: Vec<u64> = states.iter().map(|st| st.conv.ptr).collect();
    let rec_ptrs: Vec<u64> = states.iter().map(|st| st.recurrent.ptr).collect();
    let conv_tbl = dev_u64(&gpu, &s, &conv_ptrs);
    let rec_tbl = dev_u64(&gpu, &s, &rec_ptrs);

    let ev = (Event::new().unwrap(), Event::new().unwrap());
    let time_ms = |f: &mut dyn FnMut()| -> f32 {
        f();
        s.sync().unwrap();
        let mut ms = Vec::new();
        for _ in 0..RUNS {
            ev.0.record(&s).unwrap();
            f();
            ev.1.record(&s).unwrap();
            ev.1.synchronize().unwrap();
            ms.push(ev.1.elapsed_ms(&ev.0).unwrap());
        }
        median(ms)
    };

    println!("linattn_b bench, layer {LAYER}, median of {RUNS} (CUDA events)");
    println!("{:>4} | {:>12} {:>9} | {:>14} {:>9} | {:>14} {:>9} | {:>10}",
             "B", "batch ms", "launches", "single core ms", "launches", "single full ms", "launches", "batch us/seq");
    for &b in &BS {
        // batched: one call
        let before = stats::snapshot().launches;
        decode_batch(&gpu, &s, &d, &w, &mut scb, b, qkvz.ptr, ba.ptr, conv_tbl.ptr, rec_tbl.ptr).unwrap();
        s.sync().unwrap();
        let l_batch = stats::snapshot().launches - before;
        let t_batch = time_ms(&mut || {
            decode_batch(&gpu, &s, &d, &w, &mut scb, b, qkvz.ptr, ba.ptr, conv_tbl.ptr, rec_tbl.ptr).unwrap();
        });

        // single core: b sequential calls of the five kernels
        let before = stats::snapshot().launches;
        for i in 0..b {
            single_core(&gpu, &s, &d, &w, &states[i], qkvz.ptr + (i * QKVZ * 4) as u64,
                        ba.ptr + (i * 64 * 4) as u64, beta.ptr, decay.ptr, cv.ptr, gated.ptr);
        }
        s.sync().unwrap();
        let l_core = stats::snapshot().launches - before;
        let t_core = time_ms(&mut || {
            for i in 0..b {
                single_core(&gpu, &s, &d, &w, &states[i], qkvz.ptr + (i * QKVZ * 4) as u64,
                            ba.ptr + (i * 64 * 4) as u64, beta.ptr, decay.ptr, cv.ptr, gated.ptr);
            }
        });

        // single full: b calls of linattn::decode (in place on each sequence's state)
        let before = stats::snapshot().launches;
        let mut run_full = || {
            for i in 0..b {
                let xi = x.ptr + (i * DM * 4) as u64;
                decode(&gpu, &s, &d, &w, &mut states[i], &mut sc1, xi, y.ptr).unwrap();
            }
        };
        run_full();
        s.sync().unwrap();
        let l_full = stats::snapshot().launches - before;
        let t_full = time_ms(&mut run_full);

        println!("{b:>4} | {t_batch:>12.4} {l_batch:>9} | {t_core:>14.4} {l_core:>9} | {t_full:>14.4} {l_full:>9} | {:>10.2}",
                 t_batch * 1000.0 / b as f32);
    }

    // state memory per sequence for the 30 linear layers
    let rec = 32 * 128 * 128 * 4;
    let conv = 8192 * 3 * 4;
    println!("state per sequence per linear layer: recurrent {rec} B + conv {conv} B = {} B", rec + conv);
    println!("state per sequence, 30 linear layers: {} B ({:.2} MiB)", 30 * (rec + conv), (30 * (rec + conv)) as f64 / (1 << 20) as f64);

    for st in states {
        st.free(&gpu).unwrap();
    }
    gpu.free(conv_tbl).unwrap();
    gpu.free(rec_tbl).unwrap();
    for b in [x, qkvz, ba, beta, decay, cv, gated, y] {
        gpu.free(b).unwrap();
    }
    sc1.free(&gpu).unwrap();
    scb.free(&gpu).unwrap();
    w.free(&gpu).unwrap();
}
