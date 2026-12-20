//! Linear attention stage of the batched decode step, one layer (layer 0, real weights), for B = 8, 16, 24, 32.
//! Stage = qkvz GEMM + ba GEMM (gemm_b_auto, as forward_b) + linear attention core + ssm_out GEMM, the same launches
//! as the `lin_attn` mark of forward_b. Core = `decode_batch` (fused kernel) and `decode_batch_reference` (the
//! two-kernel baseline: conv, then gates/L2/delta). The reference core is also timed kernel by kernel.
//! Timings: CUDA events on one stream, median of RUNS runs after one warm-up. Lock:
//!   flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example linattn_g1_bench
use engrammer_backend_cuda::runtime::{stats, Arg, Event, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::gemm_b::gemm_b_auto;
use engrammer_gpu::linattn::{LinearStateGpu, LinearWeightsGpu};
use engrammer_gpu::linattn_b::{decode_batch, decode_batch_reference, LinearBatchScratch};
use engrammer_gpu::splitk;
use engrammer_model::hparams::Hparams;
use engrammer_model::linear_attention::LinearDims;

const DM: usize = 2048;
const QKVZ: usize = 12288;
const VD: usize = 4096;
const LAYER: usize = 0;
const RUNS: usize = 20;
const BS: [usize; 4] = [8, 16, 24, 32];
const MAXB: usize = 32;
const STATE_BYTES: usize = 32 * 128 * 128 * 4 + 8192 * 3 * 4;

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

#[derive(Clone, Copy, PartialEq)]
enum Core {
    Reference,
    Fused,
}

/// The stage: projections, core, output projection, for `b` sequences.
#[allow(clippy::too_many_arguments)]
fn stage(gpu: &Gpu, s: &Stream, d: &LinearDims, w: &LinearWeightsGpu, sc: &mut LinearBatchScratch, sk: &splitk::Scratch,
         x: CUdeviceptr, qkvz: CUdeviceptr, ba: CUdeviceptr, yb: CUdeviceptr, conv_tbl: CUdeviceptr,
         rec_tbl: CUdeviceptr, b: usize, core: Core) {
    gemm_b_auto(gpu, sk, w.qkvz.wkind().unwrap(), w.qkvz.ptr(), x, qkvz, QKVZ, DM, b, s).unwrap();
    gemm_b_auto(gpu, sk, w.ba.wkind().unwrap(), w.ba.ptr(), x, ba, 64, DM, b, s).unwrap();
    match core {
        Core::Reference => decode_batch_reference(gpu, s, d, w, sc, b, qkvz, ba, conv_tbl, rec_tbl).unwrap(),
        Core::Fused => decode_batch(gpu, s, d, w, sc, b, qkvz, ba, conv_tbl, rec_tbl).unwrap(),
    }
    gemm_b_auto(gpu, sk, w.out.wkind().unwrap(), w.out.ptr(), sc.gated_ptr(), yb, DM, VD, b, s).unwrap();
}

fn main() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let mut g = open_model();
    let hp = Hparams::from_gguf(&g).unwrap();
    let d = LinearDims::from_hparams(&hp);
    let w = LinearWeightsGpu::upload(&gpu, &mut g, LAYER).unwrap();
    drop(g);
    let sk = splitk::Scratch::new(&gpu, &s, splitk::TABLE.iter().map(|e| e.rows).max().unwrap_or(1), MAXB,
                                  splitk::TABLE_MAX_KS).unwrap();

    let x = dev_f32(&gpu, &s, &lcg_vec(MAXB * DM, 4242));
    let qkvz = gpu.alloc(MAXB * QKVZ * 4).unwrap();
    let ba = gpu.alloc(MAXB * 64 * 4).unwrap();
    let yb = gpu.alloc(MAXB * DM * 4).unwrap();
    let qkvz_in = dev_f32(&gpu, &s, &lcg_vec(MAXB * QKVZ, 4343));
    let mut scb = LinearBatchScratch::new(&gpu, MAXB).unwrap();

    let states: Vec<LinearStateGpu> = (0..MAXB).map(|_| LinearStateGpu::zeros(&gpu, &s).unwrap()).collect();
    let conv_ptrs: Vec<u64> = states.iter().map(|st| st.conv.ptr).collect();
    let rec_ptrs: Vec<u64> = states.iter().map(|st| st.recurrent.ptr).collect();
    let conv_tbl = dev_u64(&gpu, &s, &conv_ptrs);
    let rec_tbl = dev_u64(&gpu, &s, &rec_ptrs);
    s.sync().unwrap();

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

    println!("linattn stage bench, layer {LAYER}, median of {RUNS} (CUDA events), state {STATE_BYTES} B per seq per layer");
    println!("{:>4} | {:>10} {:>8} | {:>10} {:>8} | {:>10} {:>8} | {:>10} {:>8} | {:>10} {:>10}",
             "B", "stage ref", "launches", "stage new", "launches", "core ref", "launches", "core new", "launches",
             "conv ref", "delta ref");
    for &b in &BS {
        let mut row = Vec::new();
        for core in [Core::Reference, Core::Fused] {
            let before = stats::snapshot().launches;
            stage(&gpu, &s, &d, &w, &mut scb, &sk, x.ptr, qkvz.ptr, ba.ptr, yb.ptr, conv_tbl.ptr, rec_tbl.ptr, b, core);
            s.sync().unwrap();
            let l_stage = stats::snapshot().launches - before;
            let t_stage = time_ms(&mut || {
                stage(&gpu, &s, &d, &w, &mut scb, &sk, x.ptr, qkvz.ptr, ba.ptr, yb.ptr, conv_tbl.ptr, rec_tbl.ptr, b, core);
            });
            let before = stats::snapshot().launches;
            match core {
                Core::Reference => decode_batch_reference(&gpu, &s, &d, &w, &mut scb, b, qkvz_in.ptr, ba.ptr, conv_tbl.ptr,
                                                          rec_tbl.ptr).unwrap(),
                Core::Fused => decode_batch(&gpu, &s, &d, &w, &mut scb, b, qkvz_in.ptr, ba.ptr, conv_tbl.ptr,
                                            rec_tbl.ptr).unwrap(),
            }
            s.sync().unwrap();
            let l_core = stats::snapshot().launches - before;
            let t_core = time_ms(&mut || match core {
                Core::Reference => decode_batch_reference(&gpu, &s, &d, &w, &mut scb, b, qkvz_in.ptr, ba.ptr, conv_tbl.ptr,
                                                          rec_tbl.ptr).unwrap(),
                Core::Fused => decode_batch(&gpu, &s, &d, &w, &mut scb, b, qkvz_in.ptr, ba.ptr, conv_tbl.ptr,
                                            rec_tbl.ptr).unwrap(),
            });
            row.push((t_stage, l_stage, t_core, l_core));
        }

        // reference core, kernel by kernel: conv, then delta (events between the two launches)
        let mut t_conv = Vec::new();
        let mut t_delta = Vec::new();
        let ev3 = Event::new().unwrap();
        for it in 0..=RUNS {
            ev.0.record(&s).unwrap();
            gpu.launch("linattn_b", "linattn_b_conv", [((b * 8192) as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, &s,
                       &[Arg::Ptr(qkvz_in.ptr), Arg::Ptr(conv_tbl.ptr), Arg::Ptr(w.conv_w.ptr()), Arg::Ptr(scb.cv_ptr()),
                         Arg::I32(b as i32)]).unwrap();
            ev3.record(&s).unwrap();
            gpu.launch("linattn_b", "linattn_b_delta", [32, b as u32, 1], [128, 1, 1], 0, &s,
                       &[Arg::Ptr(scb.cv_ptr()), Arg::Ptr(qkvz_in.ptr), Arg::Ptr(ba.ptr), Arg::Ptr(w.dt_bias.ptr()),
                         Arg::Ptr(w.a.ptr()), Arg::Ptr(w.norm.ptr()), Arg::Ptr(rec_tbl.ptr), Arg::Ptr(scb.gated_ptr()),
                         Arg::F32(d.eps)]).unwrap();
            ev.1.record(&s).unwrap();
            ev.1.synchronize().unwrap();
            if it > 0 {
                t_conv.push(ev3.elapsed_ms(&ev.0).unwrap());
                t_delta.push(ev.1.elapsed_ms(&ev3).unwrap());
            }
        }
        let (c, dl) = (median(t_conv), median(t_delta));
        let (sr, lr, cr, lcr) = row[0];
        let (sn, ln, cn, lcn) = row[1];
        println!("{b:>4} | {sr:>10.4} {lr:>8} | {sn:>10.4} {ln:>8} | {cr:>10.4} {lcr:>8} | {cn:>10.4} {lcn:>8} | {c:>10.4} {dl:>10.4}");
    }

    for st in states {
        st.free(&gpu).unwrap();
    }
    gpu.free(conv_tbl).unwrap();
    gpu.free(rec_tbl).unwrap();
    for b in [x, qkvz, ba, yb, qkvz_in] {
        gpu.free(b).unwrap();
    }
    scb.free(&gpu).unwrap();
    w.free(&gpu).unwrap();
    sk.free(&gpu).unwrap();
}
