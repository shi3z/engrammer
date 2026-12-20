//! Batched linear attention decode (linattn_b) against the single-sequence GPU path (linattn::decode) on layer 0 with
//! real weights. For B = 1, 2, 5, 8 random sequences with different random states, two decode steps; the batched
//! output (ssm_out applied per row) and the updated states are compared with the single-sequence path.
//! ENGRAMMER_GGUF_DIR overrides the directory holding the two GGUF shards.
use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::gemv::gemv;
use engrammer_gpu::linattn::{decode, LinearScratch, LinearStateGpu, LinearWeightsGpu};
use engrammer_gpu::linattn_b::{decode_batch, LinearBatchScratch};
use engrammer_model::hparams::Hparams;
use engrammer_model::linear_attention::LinearDims;

const DM: usize = 2048;
const LAYER: usize = 0;
const QKVZ: usize = 12288;
const VD: usize = 4096;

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

fn write_f32(gpu: &Gpu, s: &Stream, dev: &DeviceBuf, host: &[f32]) {
    assert_eq!(dev.bytes, host.len() * 4);
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&bytes);
    gpu.h2d_async(dev.ptr, pin.as_slice().as_ptr(), bytes.len(), s).unwrap();
    s.sync().unwrap();
}

fn dev_f32(gpu: &Gpu, s: &Stream, host: &[f32]) -> DeviceBuf {
    let dev = gpu.alloc(host.len() * 4).unwrap();
    write_f32(gpu, s, &dev, host);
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

fn download(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, bytes: usize) -> Vec<f32> {
    let mut pin = gpu.pinned(bytes).unwrap();
    gpu.d2h_async(pin.as_mut_slice().as_mut_ptr(), ptr, bytes, s).unwrap();
    s.sync().unwrap();
    pin.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// (max abs error, max abs error / max |reference|, number of elements not bitwise equal)
fn errs(got: &[f32], want: &[f32]) -> (f32, f32, usize) {
    assert_eq!(got.len(), want.len());
    let abs = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let mag = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let diff = got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    (abs, abs / mag, diff)
}

#[test]
fn batched_decode_matches_single_sequence_decode() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();

    let mut g = open_model();
    let hp = Hparams::from_gguf(&g).unwrap();
    assert!(hp.recurrent[LAYER], "layer 0 must be a linear attention layer");
    let d = LinearDims::from_hparams(&hp);
    let w = LinearWeightsGpu::upload(&gpu, &mut g, LAYER).unwrap();
    drop(g);
    let (kind_qkvz, kind_ba, kind_out) = (w.qkvz.wkind().unwrap(), w.ba.wkind().unwrap(), w.out.wkind().unwrap());

    let mut sc1 = LinearScratch::new(&gpu, 1).unwrap();
    let mut scb = LinearBatchScratch::new(&gpu, 8).unwrap();
    let steps = 2;
    let mut worst = 0f32;

    for &bsz in &[1usize, 2, 5, 8] {
        // random states, different per sequence; the single-sequence copies and the batched buffers hold the same data
        let mut single: Vec<LinearStateGpu> = Vec::new();
        let mut rec_b: Vec<DeviceBuf> = Vec::new();
        let mut conv_b: Vec<DeviceBuf> = Vec::new();
        for i in 0..bsz {
            let rec_h = lcg_vec(32 * 128 * 128, 100 + i as u32 * 7 + bsz as u32 * 1000).iter().map(|v| v * 0.1).collect::<Vec<_>>();
            let conv_h = lcg_vec(8192 * 3, 500 + i as u32 * 11 + bsz as u32 * 1000);
            let st = LinearStateGpu::zeros(&gpu, &s).unwrap();
            write_f32(&gpu, &s, &st.recurrent, &rec_h);
            write_f32(&gpu, &s, &st.conv, &conv_h);
            single.push(st);
            rec_b.push(dev_f32(&gpu, &s, &rec_h));
            conv_b.push(dev_f32(&gpu, &s, &conv_h));
        }
        let conv_tbl_h: Vec<u64> = conv_b.iter().map(|b| b.ptr).collect();
        let rec_tbl_h: Vec<u64> = rec_b.iter().map(|b| b.ptr).collect();
        let conv_tbl = dev_u64(&gpu, &s, &conv_tbl_h);
        let rec_tbl = dev_u64(&gpu, &s, &rec_tbl_h);

        for step in 0..steps {
            let x_h = lcg_vec(bsz * DM, 9000 + step as u32 * 97 + bsz as u32 * 13);
            let x = dev_f32(&gpu, &s, &x_h);
            // projections for the batch (per row with the same GEMV the single path uses)
            let qkvz = gpu.alloc(bsz * QKVZ * 4).unwrap();
            let ba = gpu.alloc(bsz * 64 * 4).unwrap();
            for i in 0..bsz {
                let xi = x.ptr + (i * DM * 4) as u64;
                gemv(&gpu, kind_qkvz, w.qkvz.ptr(), xi, qkvz.ptr + (i * QKVZ * 4) as u64, QKVZ, DM, &s).unwrap();
                gemv(&gpu, kind_ba, w.ba.ptr(), xi, ba.ptr + (i * 64 * 4) as u64, 64, DM, &s).unwrap();
            }
            decode_batch(&gpu, &s, &d, &w, &mut scb, bsz, qkvz.ptr, ba.ptr, conv_tbl.ptr, rec_tbl.ptr).unwrap();
            // output projection per row (ssm_out)
            let yb = gpu.alloc(bsz * DM * 4).unwrap();
            for i in 0..bsz {
                let gi = scb.gated_ptr() + (i * VD * 4) as u64;
                gemv(&gpu, kind_out, w.out.ptr(), gi, yb.ptr + (i * DM * 4) as u64, DM, VD, &s).unwrap();
            }
            // single-sequence path on the same inputs and its own state
            let ys = gpu.alloc(bsz * DM * 4).unwrap();
            for i in 0..bsz {
                let xi = x.ptr + (i * DM * 4) as u64;
                let yi = ys.ptr + (i * DM * 4) as u64;
                decode(&gpu, &s, &d, &w, &mut single[i], &mut sc1, xi, yi).unwrap();
            }
            s.sync().unwrap();

            let y_b = download(&gpu, &s, yb.ptr, bsz * DM * 4);
            let y_s = download(&gpu, &s, ys.ptr, bsz * DM * 4);
            let (ey, ry, dy) = errs(&y_b, &y_s);
            let mut rec_err = (0f32, 0f32, 0usize);
            let mut conv_err = (0f32, 0f32, 0usize);
            for i in 0..bsz {
                let rb = download(&gpu, &s, rec_b[i].ptr, rec_b[i].bytes);
                let rs = download(&gpu, &s, single[i].recurrent.ptr, single[i].recurrent.bytes);
                let cb = download(&gpu, &s, conv_b[i].ptr, conv_b[i].bytes);
                let cs = download(&gpu, &s, single[i].conv.ptr, single[i].conv.bytes);
                let (a1, r1, d1) = errs(&rb, &rs);
                let (a2, r2, d2) = errs(&cb, &cs);
                rec_err = (rec_err.0.max(a1), rec_err.1.max(r1), rec_err.2 + d1);
                conv_err = (conv_err.0.max(a2), conv_err.1.max(r2), conv_err.2 + d2);
            }
            println!("B={bsz} step={step}: output max abs {ey:.3e} rel {ry:.3e} non-bitwise {dy}/{}; \
                      recurrent max abs {:.3e} rel {:.3e} non-bitwise {}; conv max abs {:.3e} rel {:.3e} non-bitwise {}",
                     bsz * DM, rec_err.0, rec_err.1, rec_err.2, conv_err.0, conv_err.1, conv_err.2);
            worst = worst.max(ry).max(rec_err.1).max(conv_err.1);
            assert!(ry <= 1e-6 && rec_err.1 <= 1e-6 && conv_err.1 <= 1e-6,
                    "B={bsz} step={step}: rel errors out {ry} rec {} conv {}", rec_err.1, conv_err.1);

            for b in [x, qkvz, ba, yb, ys] {
                gpu.free(b).unwrap();
            }
        }
        for b in rec_b.into_iter().chain(conv_b) {
            gpu.free(b).unwrap();
        }
        gpu.free(conv_tbl).unwrap();
        gpu.free(rec_tbl).unwrap();
        for st in single {
            st.free(&gpu).unwrap();
        }
    }
    println!("worst relative error over all cases: {worst:.3e}");
    sc1.free(&gpu).unwrap();
    scb.free(&gpu).unwrap();
    w.free(&gpu).unwrap();
}
