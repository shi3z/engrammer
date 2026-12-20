//! Grouped (per-expert, tensor-core) MoE forward on layer 0 against the per-pair GPU kernel and the CPU reference
//! `engrammer_model::moe::moe_forward_batch`, for T = 1, 2, 8, 32, 64. Env: ENGRAMMER_GGUF_DIR (as moe_gpu.rs).
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::Gpu;
use engrammer_gguf::GgufFile;
use engrammer_gpu::moe::{moe_forward, moe_forward_grouped, MoeLayer, MoeScratch};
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

fn download(gpu: &Gpu, dev: &engrammer_backend_cuda::DeviceBuf, s: &engrammer_backend_cuda::runtime::Stream) -> Vec<u8> {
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

/// Relative L2 error ||a - b|| / ||b||.
fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += ((x - y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den).sqrt()
}

fn max_abs_rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
    a.iter().zip(b).fold(0f64, |m, (x, y)| m.max(((x - y) as f64).abs())) / scale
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
fn moe_grouped_matches_pairs_and_cpu() {
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let layer = MoeLayer::load(&gpu, &mut g, 0, &hp).expect("upload layer 0 MoE");
    println!("layer 0: gate {:?} up {:?} down {:?}", layer.gate_kind, layer.up_kind, layer.down_kind);
    let sc = MoeScratch::new(&gpu, &layer, 64).expect("scratch");
    let s = gpu.stream().unwrap();
    let mut w = Weights::new(g);

    let mut worst_grouped = 0f64;
    for &t in &[1usize, 2, 8, 32, 64] {
        let xs = lcg_vec(t * D, 12345 + t as u32);
        let cpu = moe_forward_batch(&mut w, &hp, 0, &xs).expect("cpu moe");

        let dx = upload(&gpu, &xs);
        let out_pair = gpu.alloc(t * D * 4).unwrap();
        let out_grp = gpu.alloc(t * D * 4).unwrap();

        moe_forward(&gpu, &layer, &sc, dx.ptr, out_pair.ptr, t, &s).unwrap();
        let ids_pair = i32s(&download(&gpu, &sc.ids, &s));
        let pair = f32s(&download(&gpu, &out_pair, &s));

        moe_forward_grouped(&gpu, &layer, &sc, dx.ptr, out_grp.ptr, t, &s).unwrap();
        let ids_grp = i32s(&download(&gpu, &sc.ids, &s));
        let grp = f32s(&download(&gpu, &out_grp, &s));

        // expert selection: per token, the set of 8 ids vs the CPU router, and vs the pair path (same router)
        let mut mismatch_cpu = 0usize;
        let mut mismatch_pair = 0usize;
        for tok in 0..t {
            let mut gs: Vec<usize> = ids_grp[tok * NU..(tok + 1) * NU].iter().map(|&e| e as usize).collect();
            gs.sort();
            let mut ps: Vec<usize> = ids_pair[tok * NU..(tok + 1) * NU].iter().map(|&e| e as usize).collect();
            ps.sort();
            let mut cs = cpu.routing[tok].ids.clone();
            cs.sort();
            if gs != cs {
                mismatch_cpu += 1;
            }
            if gs != ps {
                mismatch_pair += 1;
            }
        }
        assert_eq!(mismatch_pair, 0, "grouped routing differs from the per-pair path");

        let e_grp_cpu = rel_l2(&grp, &cpu.out);
        let e_pair_cpu = rel_l2(&pair, &cpu.out);
        let e_grp_pair = rel_l2(&grp, &pair);
        println!(
            "T={t:2}: rel L2 grouped-vs-CPU {e_grp_cpu:.3e} (max abs/max|out| {:.3e}), per-pair-vs-CPU {e_pair_cpu:.3e}, \
             grouped-vs-per-pair {e_grp_pair:.3e} (max abs/max|out| {:.3e}); expert set differs from CPU router: {mismatch_cpu}/{t}",
            max_abs_rel(&grp, &cpu.out),
            max_abs_rel(&grp, &pair)
        );
        assert!(grp.iter().all(|v| v.is_finite()), "T={t}: non-finite grouped output");
        assert_eq!(mismatch_cpu, 0, "T={t}: routing differs from the CPU router");
        assert!(e_grp_cpu < 1e-2, "T={t}: grouped relative error {e_grp_cpu:e} >= 1e-2");
        worst_grouped = worst_grouped.max(e_grp_cpu);
    }
    println!("worst grouped-vs-CPU relative L2 error over T in {{1,2,8,32,64}}: {worst_grouped:.3e}");

    layer.free(&gpu).unwrap();
    sc.free(&gpu).unwrap();
}
