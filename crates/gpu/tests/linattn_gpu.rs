//! GPU linear attention block (layer 0, real weights) against the CPU reference, GPU prefill against GPU decode,
//! and CUDA-event timing of prefill for T = 1 and T = 512.
//! ENGRAMMER_GGUF_DIR overrides the directory holding the two GGUF shards.
use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::linattn::{decode, prefill, LinearScratch, LinearStateGpu, LinearWeightsGpu};
use engrammer_model::hparams::Hparams;
use engrammer_model::linear_attention::{self as cpu, LinearDims, LinearParams, LinearState};
use engrammer_model::weights::Weights;

const DM: usize = 2048;
const LAYER: usize = 0;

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

fn upload(gpu: &Gpu, s: &Stream, host: &[f32]) -> DeviceBuf {
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dev = gpu.alloc(bytes.len()).unwrap();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&bytes);
    gpu.h2d_async(dev.ptr, pin.as_slice().as_ptr(), bytes.len(), s).unwrap();
    s.sync().unwrap();
    dev
}

fn download(gpu: &Gpu, s: &Stream, dev: &DeviceBuf) -> Vec<f32> {
    let mut pin = gpu.pinned(dev.bytes).unwrap();
    gpu.d2h_async(pin.as_mut_slice().as_mut_ptr(), dev.ptr, dev.bytes, s).unwrap();
    s.sync().unwrap();
    pin.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// (max abs error, max abs error / max |reference|)
fn errs(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len());
    let abs = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let mag = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    (abs, abs / mag)
}

#[test]
fn layer0_gpu_matches_cpu_prefill_and_decode_and_times() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();

    let mut g_gpu = open_model();
    let hp = Hparams::from_gguf(&g_gpu).unwrap();
    assert!(hp.recurrent[LAYER], "layer 0 must be a linear attention layer");
    let d = LinearDims::from_hparams(&hp);
    let w = LinearWeightsGpu::upload(&gpu, &mut g_gpu, LAYER).unwrap();
    drop(g_gpu);

    // CPU reference (re-reads the Q8_0 tensors from disk per matvec; slow, acceptable for T = 4)
    let mut cw = Weights::new(open_model());
    let p = LinearParams::load(&mut cw, LAYER).unwrap();

    let t = 4usize;
    let x = lcg_vec(t * DM, 12345);
    let mut st_cpu = LinearState::zeros(&d);
    let y_cpu = cpu::prefill(&mut cw, LAYER, &d, &p, &mut st_cpu, &x).unwrap();

    // GPU prefill over T tokens
    let mut sc = LinearScratch::new(&gpu, 512).unwrap();
    let x_dev = upload(&gpu, &s, &x);
    let y_dev = gpu.alloc(t * DM * 4).unwrap();
    let mut st_a = LinearStateGpu::zeros(&gpu, &s).unwrap();
    prefill(&gpu, &s, &d, &w, &mut st_a, &mut sc, x_dev.ptr, y_dev.ptr, t).unwrap();
    let y_a = download(&gpu, &s, &y_dev);
    let (conv_a, rec_a) = st_a.to_host(&gpu, &s).unwrap();

    // GPU decode, one token at a time, same input
    let mut st_b = LinearStateGpu::zeros(&gpu, &s).unwrap();
    let y_b_dev = gpu.alloc(t * DM * 4).unwrap();
    for i in 0..t {
        let xi = x_dev.ptr + (i * DM * 4) as u64;
        let yi = y_b_dev.ptr + (i * DM * 4) as u64;
        decode(&gpu, &s, &d, &w, &mut st_b, &mut sc, xi, yi).unwrap();
    }
    let y_b = download(&gpu, &s, &y_b_dev);
    let (conv_b, rec_b) = st_b.to_host(&gpu, &s).unwrap();

    let (ey, ry) = errs(&y_a, &y_cpu);
    let (er, rr) = errs(&rec_a, &st_cpu.recurrent);
    let (ec, rc) = errs(&conv_a, &st_cpu.conv);
    let (eyd, ryd) = errs(&y_b, &y_a);
    let (erd, rrd) = errs(&rec_b, &rec_a);
    let (ecd, rcd) = errs(&conv_b, &conv_a);
    println!("layer {LAYER}, T={t}, GPU prefill vs CPU reference:");
    println!("  output    max abs {ey:.3e}  rel {ry:.3e}");
    println!("  recurrent max abs {er:.3e}  rel {rr:.3e}");
    println!("  conv      max abs {ec:.3e}  rel {rc:.3e}");
    println!("GPU decode x{t} vs GPU prefill:");
    println!("  output    max abs {eyd:.3e}  rel {ryd:.3e}");
    println!("  recurrent max abs {erd:.3e}  rel {rrd:.3e}");
    println!("  conv      max abs {ecd:.3e}  rel {rcd:.3e}");

    // timing: CUDA events around the full prefill call (projections, kernels, output projection)
    let start = Event::new().unwrap();
    let end = Event::new().unwrap();
    let mut timings = Vec::new();
    for &tt in &[1usize, 512] {
        let xt = lcg_vec(tt * DM, 777);
        let xt_dev = upload(&gpu, &s, &xt);
        let yt_dev = gpu.alloc(tt * DM * 4).unwrap();
        let mut st = LinearStateGpu::zeros(&gpu, &s).unwrap();
        // warm-up, then timed runs (each run continues the same state)
        prefill(&gpu, &s, &d, &w, &mut st, &mut sc, xt_dev.ptr, yt_dev.ptr, tt).unwrap();
        s.sync().unwrap();
        let runs = 5;
        let mut ms = Vec::new();
        for _ in 0..runs {
            start.record(&s).unwrap();
            prefill(&gpu, &s, &d, &w, &mut st, &mut sc, xt_dev.ptr, yt_dev.ptr, tt).unwrap();
            end.record(&s).unwrap();
            end.synchronize().unwrap();
            ms.push(end.elapsed_ms(&start).unwrap());
        }
        let mean = ms.iter().sum::<f32>() / runs as f32;
        let min = ms.iter().cloned().fold(f32::MAX, f32::min);
        println!("prefill T={tt}: mean {mean:.3} ms, min {min:.3} ms over {runs} runs ({:.1} us/token)", mean * 1000.0 / tt as f32);
        timings.push((tt, mean));
        st.free(&gpu).unwrap();
        gpu.free(xt_dev).unwrap();
        gpu.free(yt_dev).unwrap();
    }

    // tidy up
    st_a.free(&gpu).unwrap();
    st_b.free(&gpu).unwrap();
    sc.free(&gpu).unwrap();
    gpu.free(x_dev).unwrap();
    gpu.free(y_dev).unwrap();
    gpu.free(y_b_dev).unwrap();
    w.free(&gpu).unwrap();

    assert_eq!(timings.len(), 2);
    let tol = 1e-4;
    assert!(ry < tol, "output rel err {ry}");
    assert!(rr < tol, "recurrent rel err {rr}");
    assert!(rc < tol, "conv rel err {rc}");
    assert!(ryd < tol && rrd < tol && rcd < tol, "decode vs prefill differ: {ryd} {rrd} {rcd}");
}
