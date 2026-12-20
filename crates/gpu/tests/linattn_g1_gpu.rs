//! Fused batched linear attention decode (linattn_b::decode_batch, one launch) on layer 0 with real weights, against
//! (a) the single-sequence GPU path (linattn::decode, the reference) and (b) the two-launch batched reference
//! (linattn_b::decode_batch_reference). For B = 1, 8, 24, 32 and two decode steps from random states: the output
//! (ssm_out applied per row) and the recurrent and conv states are compared. Expected differences: the conv output
//! and the q/k normalisation are bitwise equal; the state dot products (sum over the 128 key columns) are reduced
//! per lane and then by xor-shuffle in the fused kernel instead of one sequential sum, and the rmsnorm sum runs over
//! 16 warp partials instead of 4, so the state and output differ at the level of FP32 rounding.
//! ENGRAMMER_GGUF_DIR overrides the directory holding the two GGUF shards.
use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::gemv::gemv;
use engrammer_gpu::linattn::{decode, LinearScratch, LinearStateGpu, LinearWeightsGpu};
use engrammer_gpu::linattn_b::{decode_batch, decode_batch_reference, LinearBatchScratch};
use engrammer_model::hparams::Hparams;
use engrammer_model::linear_attention::LinearDims;

const DM: usize = 2048;
const LAYER: usize = 0;
const QKVZ: usize = 12288;
const VD: usize = 4096;
const REC: usize = 32 * 128 * 128;
const CONV: usize = 8192 * 3;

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

/// Worst case over sequences: (max abs, max rel, non-bitwise count).
fn worst(acc: &mut (f32, f32, usize), e: (f32, f32, usize)) {
    acc.0 = acc.0.max(e.0);
    acc.1 = acc.1.max(e.1);
    acc.2 += e.2;
}

#[test]
fn fused_batched_decode_matches_single_and_reference() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();

    let mut g = open_model();
    let hp = Hparams::from_gguf(&g).unwrap();
    assert!(hp.recurrent[LAYER], "layer 0 must be a linear attention layer");
    let d = LinearDims::from_hparams(&hp);
    let w = LinearWeightsGpu::upload(&gpu, &mut g, LAYER).unwrap();
    drop(g);
    let (kind_qkvz, kind_ba, kind_out) = (w.qkvz.wkind().unwrap(), w.ba.wkind().unwrap(), w.out.wkind().unwrap());

    let maxb = 32;
    let mut sc1 = LinearScratch::new(&gpu, 1).unwrap();
    let mut scf = LinearBatchScratch::new(&gpu, maxb).unwrap();
    let mut scr = LinearBatchScratch::new(&gpu, maxb).unwrap();
    let mut worst_rel = 0f32;

    for &bsz in &[1usize, 8, 24, 32] {
        // three copies of the same random states: single path, fused batch, reference batch
        let mut single: Vec<LinearStateGpu> = Vec::new();
        let mut rec_f: Vec<DeviceBuf> = Vec::new();
        let mut conv_f: Vec<DeviceBuf> = Vec::new();
        let mut rec_r: Vec<DeviceBuf> = Vec::new();
        let mut conv_r: Vec<DeviceBuf> = Vec::new();
        for i in 0..bsz {
            let rec_h: Vec<f32> = lcg_vec(REC, 100 + i as u32 * 7 + bsz as u32 * 1000).iter().map(|v| v * 0.1).collect();
            let conv_h = lcg_vec(CONV, 500 + i as u32 * 11 + bsz as u32 * 1000);
            let st = LinearStateGpu::zeros(&gpu, &s).unwrap();
            write_f32(&gpu, &s, &st.recurrent, &rec_h);
            write_f32(&gpu, &s, &st.conv, &conv_h);
            single.push(st);
            rec_f.push(dev_f32(&gpu, &s, &rec_h));
            conv_f.push(dev_f32(&gpu, &s, &conv_h));
            rec_r.push(dev_f32(&gpu, &s, &rec_h));
            conv_r.push(dev_f32(&gpu, &s, &conv_h));
        }
        let t_of = |v: &Vec<DeviceBuf>| -> DeviceBuf {
            let h: Vec<u64> = v.iter().map(|b| b.ptr).collect();
            dev_u64(&gpu, &s, &h)
        };
        let (conv_tbl_f, rec_tbl_f, conv_tbl_r, rec_tbl_r) = (t_of(&conv_f), t_of(&rec_f), t_of(&conv_r), t_of(&rec_r));

        for step in 0..2 {
            let x_h = lcg_vec(bsz * DM, 9000 + step as u32 * 97 + bsz as u32 * 13);
            let x = dev_f32(&gpu, &s, &x_h);
            // projections, one GEMV per row (same as the single path); shared by the batched paths
            let qkvz = gpu.alloc(bsz * QKVZ * 4).unwrap();
            let ba = gpu.alloc(bsz * 64 * 4).unwrap();
            for i in 0..bsz {
                let xi = x.ptr + (i * DM * 4) as u64;
                gemv(&gpu, kind_qkvz, w.qkvz.ptr(), xi, qkvz.ptr + (i * QKVZ * 4) as u64, QKVZ, DM, &s).unwrap();
                gemv(&gpu, kind_ba, w.ba.ptr(), xi, ba.ptr + (i * 64 * 4) as u64, 64, DM, &s).unwrap();
            }
            // fused batch
            decode_batch(&gpu, &s, &d, &w, &mut scf, bsz, qkvz.ptr, ba.ptr, conv_tbl_f.ptr, rec_tbl_f.ptr).unwrap();
            let yf = gpu.alloc(bsz * DM * 4).unwrap();
            for i in 0..bsz {
                let gi = scf.gated_ptr() + (i * VD * 4) as u64;
                gemv(&gpu, kind_out, w.out.ptr(), gi, yf.ptr + (i * DM * 4) as u64, DM, VD, &s).unwrap();
            }
            // reference batch
            decode_batch_reference(&gpu, &s, &d, &w, &mut scr, bsz, qkvz.ptr, ba.ptr, conv_tbl_r.ptr, rec_tbl_r.ptr)
                .unwrap();
            let yr = gpu.alloc(bsz * DM * 4).unwrap();
            for i in 0..bsz {
                let gi = scr.gated_ptr() + (i * VD * 4) as u64;
                gemv(&gpu, kind_out, w.out.ptr(), gi, yr.ptr + (i * DM * 4) as u64, DM, VD, &s).unwrap();
            }
            // single-sequence path on the same inputs and its own state
            let ys = gpu.alloc(bsz * DM * 4).unwrap();
            for i in 0..bsz {
                let xi = x.ptr + (i * DM * 4) as u64;
                let yi = ys.ptr + (i * DM * 4) as u64;
                decode(&gpu, &s, &d, &w, &mut single[i], &mut sc1, xi, yi).unwrap();
            }
            s.sync().unwrap();

            let y_f = download(&gpu, &s, yf.ptr, bsz * DM * 4);
            let y_r = download(&gpu, &s, yr.ptr, bsz * DM * 4);
            let y_s = download(&gpu, &s, ys.ptr, bsz * DM * 4);
            let mut out_fs = (0f32, 0f32, 0usize);
            let mut out_fr = (0f32, 0f32, 0usize);
            let mut rec_fs = (0f32, 0f32, 0usize);
            let mut conv_fs = (0f32, 0f32, 0usize);
            let mut rec_fr = (0f32, 0f32, 0usize);
            let mut conv_fr = (0f32, 0f32, 0usize);
            for i in 0..bsz {
                let sl = |v: &[f32]| v[i * DM..(i + 1) * DM].to_vec();
                worst(&mut out_fs, errs(&sl(&y_f), &sl(&y_s)));
                worst(&mut out_fr, errs(&sl(&y_f), &sl(&y_r)));
                let rf = download(&gpu, &s, rec_f[i].ptr, rec_f[i].bytes);
                let rr = download(&gpu, &s, rec_r[i].ptr, rec_r[i].bytes);
                let rs = download(&gpu, &s, single[i].recurrent.ptr, single[i].recurrent.bytes);
                let cf = download(&gpu, &s, conv_f[i].ptr, conv_f[i].bytes);
                let cr = download(&gpu, &s, conv_r[i].ptr, conv_r[i].bytes);
                let cs = download(&gpu, &s, single[i].conv.ptr, single[i].conv.bytes);
                worst(&mut rec_fs, errs(&rf, &rs));
                worst(&mut conv_fs, errs(&cf, &cs));
                worst(&mut rec_fr, errs(&rf, &rr));
                worst(&mut conv_fr, errs(&cf, &cr));
            }
            println!("B={bsz} step={step}: fused vs single: output rel {:.3e} ({}/{} non-bitwise), state rel {:.3e} \
                      ({} non-bitwise), conv rel {:.3e} ({} non-bitwise); fused vs reference batch: output rel {:.3e} \
                      ({} non-bitwise), state rel {:.3e} ({} non-bitwise), conv rel {:.3e} ({} non-bitwise)",
                     out_fs.1, out_fs.2, bsz * DM, rec_fs.1, rec_fs.2, conv_fs.1, conv_fs.2,
                     out_fr.1, out_fr.2, rec_fr.1, rec_fr.2, conv_fr.1, conv_fr.2);
            let r = out_fs.1.max(rec_fs.1).max(conv_fs.1).max(out_fr.1).max(rec_fr.1).max(conv_fr.1);
            worst_rel = worst_rel.max(r);
            assert!(out_fs.1 <= 1e-6 && rec_fs.1 <= 1e-6 && conv_fs.1 <= 1e-6,
                    "B={bsz} step={step}: fused vs single rel errors out {} rec {} conv {}", out_fs.1, rec_fs.1, conv_fs.1);
            assert!(out_fr.1 <= 1e-6 && rec_fr.1 <= 1e-6 && conv_fr.1 <= 1e-6,
                    "B={bsz} step={step}: fused vs reference rel errors out {} rec {} conv {}", out_fr.1, rec_fr.1, conv_fr.1);

            for b in [x, qkvz, ba, yf, yr, ys] {
                gpu.free(b).unwrap();
            }
        }
        for b in rec_f.into_iter().chain(conv_f).chain(rec_r).chain(conv_r) {
            gpu.free(b).unwrap();
        }
        gpu.free(conv_tbl_f).unwrap();
        gpu.free(rec_tbl_f).unwrap();
        gpu.free(conv_tbl_r).unwrap();
        gpu.free(rec_tbl_r).unwrap();
        for st in single {
            st.free(&gpu).unwrap();
        }
    }
    println!("worst relative error over all cases: {worst_rel:.3e}");
    sc1.free(&gpu).unwrap();
    scf.free(&gpu).unwrap();
    scr.free(&gpu).unwrap();
    w.free(&gpu).unwrap();
}
