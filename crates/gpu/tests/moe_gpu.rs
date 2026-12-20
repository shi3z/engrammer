//! Layer-0 MoE block on the GPU against the CPU reference (`moe_forward_batch`), plus CUDA-event timing.
//! Uploads only layer 0's MoE tensors (about 0.5 GB of experts). Env: ENGRAMMER_GGUF_DIR.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Event, Gpu};
use engrammer_gguf::GgufFile;
use engrammer_gpu::moe::{moe_forward, MoeLayer, MoeScratch};
use engrammer_model::hparams::Hparams;
use engrammer_model::moe::moe_forward_batch;
use engrammer_model::weights::Weights;

const D: usize = 2048;
const NU: usize = 8;

fn lcg_vec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn upload(gpu: &Gpu, host: &[f32]) -> engrammer_backend_cuda::DeviceBuf {
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dev = gpu.alloc(bytes.len()).unwrap();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&bytes);
    let s = gpu.stream().unwrap();
    gpu.h2d_async(dev.ptr, pin.as_slice().as_ptr(), bytes.len(), &s).unwrap();
    s.sync().unwrap();
    dev
}

fn download_bytes(gpu: &Gpu, dev: &engrammer_backend_cuda::DeviceBuf, s: &engrammer_backend_cuda::runtime::Stream) -> Vec<u8> {
    let mut host = vec![0u8; dev.bytes];
    gpu.d2h_async(host.as_mut_ptr(), dev.ptr, dev.bytes, s).unwrap();
    s.sync().unwrap();
    host
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn gguf_paths() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"]
        .iter()
        .map(|f| PathBuf::from(&dir).join(f))
        .collect()
}

#[test]
fn moe_layer0_matches_cpu_and_timing() {
    let paths = gguf_paths();
    let mut g = GgufFile::open(&paths).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let layer = MoeLayer::load(&gpu, &mut g, 0, &hp).expect("upload layer 0 MoE");
    let sc = MoeScratch::new(&gpu, &layer, 8).expect("scratch");
    let s = gpu.stream().unwrap();
    let mut w = Weights::new(g);
    let (ev0, ev1) = (Event::new().unwrap(), Event::new().unwrap());

    // Correctness: T = 1 and T = 5, CPU reference vs GPU.
    for &t in &[1usize, 5] {
        let xs = lcg_vec(t * D, 12345 + t as u32);
        let cpu = moe_forward_batch(&mut w, &hp, 0, &xs).expect("cpu moe");

        let dx = upload(&gpu, &xs);
        let dout = gpu.alloc(t * D * 4).unwrap();
        moe_forward(&gpu, &layer, &sc, dx.ptr, dout.ptr, t, &s).unwrap();
        let out = f32s(&download_bytes(&gpu, &dout, &s));
        let ids = i32s(&download_bytes(&gpu, &sc.ids, &s));

        let mut max_abs = 0f32;
        let (mut num, mut den) = (0f64, 0f64);
        for (a, b) in out.iter().zip(&cpu.out) {
            max_abs = max_abs.max((a - b).abs());
            num += ((a - b) as f64).powi(2);
            den += (*b as f64).powi(2);
        }
        let rel = (num / den).sqrt();

        let mut mismatched = 0usize;
        for tok in 0..t {
            let gpu_set: Vec<usize> = { let mut v: Vec<usize> = ids[tok * NU..(tok + 1) * NU].iter().map(|&e| e as usize).collect(); v.sort(); v };
            let cpu_r = &cpu.routing[tok];
            let mut cpu_set = cpu_r.ids.clone();
            cpu_set.sort();
            if gpu_set != cpu_set {
                mismatched += 1;
                // logit gap at the top-8 boundary (CPU): how close the 8th and 9th expert were
                let mut sorted = cpu_r.logits.clone();
                sorted.sort_by(|a, b| b.total_cmp(a));
                println!("token {tok}: GPU ids {gpu_set:?} CPU ids {cpu_set:?}; 8th-9th logit gap {:.3e}",
                         sorted[NU - 1] - sorted[NU]);
            }
        }
        println!("T={t}: max abs err {max_abs:.3e}, relative L2 err {rel:.3e} (max |out| {:.3e}), \
                  router rows with different expert set: {mismatched}/{t}", cpu.out.iter().fold(0f32, |m, v| m.max(v.abs())));
        assert_eq!(mismatched, 0, "routing differs from the CPU router");
        assert!(rel < 1e-4, "T={t}: relative error {rel:e} >= 1e-4");
    }

    // Timing: T = 1 and T = 8 with CUDA events. Bytes read = expert weights of every (token, slot) pair.
    let per_pair = layer.expert_bytes_per_pair();
    println!("expert bytes per (token, expert) pair: {per_pair} ({:.2} MB)", per_pair as f64 / 1e6);
    for &t in &[1usize, 8] {
        let xs = lcg_vec(t * D, 999 + t as u32);
        let dx = upload(&gpu, &xs);
        let dout = gpu.alloc(t * D * 4).unwrap();
        for _ in 0..5 {
            moe_forward(&gpu, &layer, &sc, dx.ptr, dout.ptr, t, &s).unwrap();
        }
        s.sync().unwrap();
        let iters = 50;
        ev0.record(&s).unwrap();
        for _ in 0..iters {
            moe_forward(&gpu, &layer, &sc, dx.ptr, dout.ptr, t, &s).unwrap();
        }
        ev1.record(&s).unwrap();
        ev1.synchronize().unwrap();
        let ms = ev1.elapsed_ms(&ev0).unwrap() / iters as f32;
        let ids = i32s(&download_bytes(&gpu, &sc.ids, &s));
        let mut uniq: Vec<i32> = ids[..t * NU].to_vec();
        uniq.sort();
        uniq.dedup();
        let bytes = (t * NU * per_pair) as f64;
        println!("T={t}: {ms:.3} ms per call (CUDA events, mean of {iters}); expert bytes read {:.1} MB, \
                  effective {:.1} GB/s; distinct experts in last call {}",
                 bytes / 1e6, bytes / (ms as f64 * 1e-3) / 1e9, uniq.len());
    }

    layer.free(&gpu).unwrap();
    sc.free(&gpu).unwrap();
}
