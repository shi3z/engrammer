//! moe_g3 checks on resident layer 0 (real weights) with routing from the recorded traces (ENGRAMMER_GGUF_DIR, MOE_G3_DIR
//! as in examples/moe_g3_bench.rs; skipped with a message when the ids files are missing).
//! 1. Shared expert: gemm_b_auto (current) against the previous per-token kernels (mb_q8_rows), B = 1, 8, 16, 24, 32:
//!    max|diff| / max|ref| below 1e-5 (the dense Q8_0 mma path is f16 hi/lo split: about 3e-7 measured).
//! 2. Expert outputs: the f32 GEMV path (th = 64) against the f16 path (th = 0) on the same routing: max|diff| / max|ref|
//!    below 1e-2 (the two paths quantise differently: f16 weight and activation rounding; measured in the bench).
//! 3. Determinism: two runs of the default split (th = 4) on the same routing give bitwise equal expert outputs.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::moe::MoeLayer;
use engrammer_gpu::moe_b::{self, MoeBScratch};
use engrammer_model::hparams::Hparams;

const D: usize = 2048;
const MAXB: usize = 64;

fn gguf_paths() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"]
        .iter()
        .map(|f| PathBuf::from(&dir).join(f))
        .collect()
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

fn upload(gpu: &Gpu, dst: &DeviceBuf, host: &[f32]) {
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&bytes);
    let s = gpu.stream().unwrap();
    gpu.h2d_async(dst.ptr, pin.as_slice().as_ptr(), bytes.len(), &s).unwrap();
    s.sync().unwrap();
}

fn read_ids(dir: &str, b: usize) -> Option<Vec<i32>> {
    let bytes = std::fs::read(format!("{dir}/ids_B{b}_L0.bin")).ok()?;
    Some(bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn max_rel(a: &[f32], r: &[f32]) -> f32 {
    let num = a.iter().zip(r).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let den = r.iter().fold(0f32, |m, v| m.max(v.abs()));
    num / den
}

fn setup() -> Option<(Gpu, Stream, MoeLayer, MoeBScratch, DeviceBuf, String)> {
    let dir = std::env::var("MOE_G3_DIR").unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/moe_g3".into());
    if !std::path::Path::new(&format!("{dir}/ids_B8_L0.bin")).exists() {
        eprintln!("moe_g3_gpu: skipped, no ids files in {dir} (analysis/moe_g3/export_ids.py)");
        return None;
    }
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let l = MoeLayer::load(&gpu, &mut g, 0, &hp).expect("layer 0");
    let sc = MoeBScratch::new(&gpu, &l, MAXB).unwrap();
    let x = gpu.alloc(MAXB * D * 4).unwrap();
    upload(&gpu, &x, &lcg_vec(MAXB * D, 4242));
    Some((gpu, s, l, sc, x, dir))
}

#[test]
fn shared_expert_gemm_b_auto_matches_per_token() {
    let Some((gpu, s, l, sc, _x, _dir)) = setup() else { return };
    for &b in &[1usize, 8, 16, 24, 32] {
        let x = gpu.alloc(MAXB * D * 4).unwrap();
        upload(&gpu, &x, &lcg_vec(b * D, 77 + b as u32));
        moe_b::bench_shared(&gpu, &l, &sc, x.ptr, b, true, &s).unwrap();
        let old = moe_b::bench_sh_out(&gpu, &l, &sc, b, &s).unwrap();
        moe_b::bench_shared(&gpu, &l, &sc, x.ptr, b, false, &s).unwrap();
        let new = moe_b::bench_sh_out(&gpu, &l, &sc, b, &s).unwrap();
        let e = max_rel(&new, &old);
        assert!(e < 1e-5, "shared expert B={b}: max rel {e:e}");
        gpu.free(x).unwrap();
    }
}

#[test]
fn expert_paths_agree_and_default_is_deterministic() {
    let Some((gpu, s, l, sc, x, dir)) = setup() else { return };
    for &b in &[8usize, 24] {
        let ids = read_ids(&dir, b).expect("ids");
        let ids0 = &ids[..b * 8];
        let grid = moe_b::bench_route(&gpu, &l, &sc, ids0, &s).unwrap();
        let n = b * 8 * D;
        moe_b::bench_stage(&gpu, &l, &sc, x.ptr, b, 64, grid, &s).unwrap();
        let f32_out = moe_b::bench_dn(&gpu, &sc, n, &s).unwrap();
        moe_b::bench_stage(&gpu, &l, &sc, x.ptr, b, 0, grid, &s).unwrap();
        let f16_out = moe_b::bench_dn(&gpu, &sc, n, &s).unwrap();
        let e = max_rel(&f16_out, &f32_out);
        assert!(e < 1e-2, "B={b}: f16 vs f32 expert outputs max rel {e:e}");
        moe_b::bench_stage(&gpu, &l, &sc, x.ptr, b, 4, grid, &s).unwrap();
        let a = moe_b::bench_dn(&gpu, &sc, n, &s).unwrap();
        moe_b::bench_stage(&gpu, &l, &sc, x.ptr, b, 4, grid, &s).unwrap();
        let c = moe_b::bench_dn(&gpu, &sc, n, &s).unwrap();
        assert!(a.iter().zip(&c).all(|(p, q)| p.to_bits() == q.to_bits()), "B={b}: default split not bitwise repeatable");
    }
}
