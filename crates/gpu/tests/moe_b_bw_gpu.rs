//! Batched MoE (`moe_b`, shared-memory f32 expert path) against the single-token `moe_forward` run per token, on resident
//! layer 0 for B = 1, 8, 64. Checks the f32 path (th = 64), the default split (th = 4) and the mma path (th = 0) against
//! the per-pair reference, and that the top-8 expert selection of every token is identical to the per-pair routing.
//! Errors are max|batch - ref| / max|ref| over the B x n_embd outputs. Env: ENGRAMMER_GGUF_DIR.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::moe::{moe_forward, MoeLayer, MoeScratch};
use engrammer_gpu::moe_b::{self, MoeBScratch};
use engrammer_model::hparams::Hparams;

const D: usize = 2048;
const NU: usize = 8;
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

fn upload(gpu: &Gpu, host: &[f32]) -> DeviceBuf {
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dev = gpu.alloc(bytes.len()).unwrap();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&bytes);
    let s = gpu.stream().unwrap();
    gpu.h2d_async(dev.ptr, pin.as_slice().as_ptr(), bytes.len(), &s).unwrap();
    s.sync().unwrap();
    dev
}

fn download(gpu: &Gpu, src: CUdeviceptr, n: usize, s: &Stream) -> Vec<u8> {
    let mut host = vec![0u8; n];
    gpu.d2h_async(host.as_mut_ptr(), src, n, s).unwrap();
    s.sync().unwrap();
    host
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// max |a - b| / max |b|
fn max_rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
    a.iter().zip(b).fold(0f64, |m, (x, y)| m.max(((x - y) as f64).abs())) / scale
}

/// Per-pair reference for the MAXB tokens of `xs`: outputs [MAXB * D] and the routed ids per token.
fn reference(gpu: &Gpu, l: &MoeLayer, xs: &[f32], s: &Stream) -> (Vec<f32>, Vec<Vec<i32>>) {
    let sc1 = MoeScratch::new(gpu, l, 1).unwrap();
    let dx = upload(gpu, xs);
    let dx1 = gpu.alloc(D * 4).unwrap();
    let dout = gpu.alloc(D * 4).unwrap();
    let mut out = Vec::with_capacity(MAXB * D);
    let mut ids = Vec::with_capacity(MAXB);
    for t in 0..MAXB {
        gpu.d2d_async(dx1.ptr, dx.ptr + (t * D * 4) as u64, D * 4, s).unwrap();
        moe_forward(gpu, l, &sc1, dx1.ptr, dout.ptr, 1, s).unwrap();
        out.extend(f32s(&download(gpu, dout.ptr, D * 4, s)));
        ids.push(i32s(&download(gpu, sc1.ids.ptr, NU * 4, s)));
    }
    sc1.free(gpu).unwrap();
    gpu.free(dx).unwrap();
    gpu.free(dx1).unwrap();
    gpu.free(dout).unwrap();
    (out, ids)
}

#[test]
fn moe_b_small_path_matches_per_pair() {
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let l = MoeLayer::load(&gpu, &mut g, 0, &hp).expect("layer 0");
    let xs = lcg_vec(MAXB * D, 4242);
    let (refs, ref_ids) = reference(&gpu, &l, &xs, &s);
    let dx = upload(&gpu, &xs);
    let dout = gpu.alloc(MAXB * D * 4).unwrap();
    let sc = MoeBScratch::new(&gpu, &l, MAXB).unwrap();
    for &b in &[1usize, 8, 64] {
        for &th in &[64u32, 4, 0] {
            moe_b::forward(&gpu, &l, &sc, dx.ptr, dout.ptr, b, th, &s).unwrap();
            let out = f32s(&download(&gpu, dout.ptr, b * D * 4, &s));
            let ids = i32s(&download(&gpu, sc.ids.ptr, b * NU * 4, &s));
            for t in 0..b {
                let mut a = ids[t * NU..(t + 1) * NU].to_vec();
                let mut r = ref_ids[t].clone();
                a.sort();
                r.sort();
                assert_eq!(a, r, "B={b} th={th}: expert selection of token {t} differs from the per-pair routing");
            }
            let err = max_rel(&out, &refs[..b * D]);
            println!("B = {b:2}, th = {th:2}: max rel err vs per-pair moe_forward {err:.3e}");
            let tol = if th == 64 { 1e-5 } else { 1e-2 };
            assert!(err < tol, "B={b} th={th}: rel err {err:e} >= {tol:e}");
        }
    }
    gpu.free(dx).unwrap();
    gpu.free(dout).unwrap();
    sc.free(&gpu).unwrap();
    l.free(&gpu).unwrap();
}
