//! Batched MoE (`moe_b`) against the single-token `moe_forward` run per token, for B = 1, 2, 8, 32, 64 on real layer 0
//! (resident experts) and layer 38 (host-mapped experts through the device LRU cache). Env: ENGRAMMER_GGUF_DIR.
//! Errors are max|batch - ref| / max|ref| over the B x n_embd outputs. The f32 path (th = 64: every expert on the
//! GEMV path) must be below 1e-5; the f16 tensor-core path (th = 0) and the default split (th = 4) are reported.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::expert_cache::{ExpertCache, LayerSpec};
use engrammer_gpu::moe::{moe_forward, MoeLayer, MoeScratch};
use engrammer_gpu::moe_b::{self, MoeBScratch};
use engrammer_model::hparams::Hparams;

const D: usize = 2048;
const NU: usize = 8;
const MAXB: usize = 64;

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

/// max |a - b| / max |b| over the slices.
fn max_rel(a: &[f32], b: &[f32]) -> f64 {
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

/// Single-token reference for each of `MAXB` random tokens: outputs and routed ids from `moe_forward` with t = 1.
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
        let i = i32s(&download(gpu, sc1.ids.ptr, NU * 4, s));
        ids.push(i);
    }
    sc1.free(gpu).unwrap();
    gpu.free(dx).unwrap();
    gpu.free(dx1).unwrap();
    gpu.free(dout).unwrap();
    (out, ids)
}

/// Runs the batched path for B in {1, 2, 8, 32, 64} with the given split and returns the worst error per B.
fn check_layer(gpu: &Gpu, l: &MoeLayer, mut cache: Option<(&mut ExpertCache, usize)>, label: &str, th: u32,
               refs: &(Vec<f32>, Vec<Vec<i32>>), xs: &[f32], s: &Stream) -> f64 {
    let scb = MoeBScratch::new(gpu, l, MAXB).unwrap();
    let dx = upload(gpu, xs);
    let dout = gpu.alloc(MAXB * D * 4).unwrap();
    let mut worst = 0f64;
    for &b in &[1usize, 2, 8, 32, 64] {
        let mut misses_before = 0u64;
        if let Some((c, _)) = cache.as_mut() {
            c.reset_counters(gpu).unwrap();
        }
        match cache.as_mut() {
            None => moe_b::forward(gpu, l, &scb, dx.ptr, dout.ptr, b, th, s).unwrap(),
            Some((c, li)) => moe_b::forward_cached(gpu, l, &scb, &mut **c, *li, dx.ptr, dout.ptr, b, th, s).unwrap(),
        }
        if let Some((c, _)) = cache.as_mut() {
            let (_, m) = c.counters(gpu).unwrap();
            misses_before = m;
        }
        let out = f32s(&download(gpu, dout.ptr, b * D * 4, s));
        let ids = i32s(&download(gpu, scb.ids.ptr, b * NU * 4, s));
        // routing: same expert set per token as the single-token path
        let mut routing_mismatch = 0;
        for t in 0..b {
            let mut a: Vec<i32> = ids[t * NU..(t + 1) * NU].to_vec();
            let mut r: Vec<i32> = refs.1[t].clone();
            a.sort();
            r.sort();
            if a != r {
                routing_mismatch += 1;
            }
        }
        // distinct experts of the batch (host count of the device ids) against the device count
        let mut uniq: Vec<i32> = ids.clone();
        uniq.sort();
        uniq.dedup();
        let dev_uniq = moe_b::unique_experts(gpu, &scb, s).unwrap() as usize;
        assert_eq!(dev_uniq, uniq.len(), "{label} B={b}: device unique-expert count");
        if cache.is_some() {
            // waves: every miss is one fill of one unique expert (no zero-copy fallback), so misses <= unique experts
            assert!(misses_before as usize <= uniq.len(), "{label} B={b}: {misses_before} misses > {} unique", uniq.len());
            println!("{label} th={th:2} B={b:2}: fills (misses) {misses_before}, unique {}, waves {}", uniq.len(),
                     moe_b::waves_for(b, 128));
        }
        let e = max_rel(&out, &refs.0[..b * D]);
        println!("{label} th={th:2} B={b:2}: max|diff|/max|ref| = {e:.3e}, routing sets differing: {routing_mismatch}/{b}, unique experts {dev_uniq}");
        assert!(out.iter().all(|v| v.is_finite()), "{label} B={b}: non-finite output");
        assert_eq!(routing_mismatch, 0, "{label} B={b}: routing differs from the single-token path");
        worst = worst.max(e);
    }
    gpu.free(dx).unwrap();
    gpu.free(dout).unwrap();
    scb.free(gpu).unwrap();
    worst
}

#[test]
fn moe_b_resident_layer0_matches_single_token() {
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let layer = MoeLayer::load(&gpu, &mut g, 0, &hp).expect("upload layer 0 MoE");
    let s = gpu.stream().unwrap();
    let xs = lcg_vec(MAXB * D, 4242);
    let refs = reference(&gpu, &layer, &xs, &s);
    let f32_err = check_layer(&gpu, &layer, None, "layer0", 64, &refs, &xs, &s);
    let split_err = check_layer(&gpu, &layer, None, "layer0", 4, &refs, &xs, &s);
    let f16_err = check_layer(&gpu, &layer, None, "layer0", 0, &refs, &xs, &s);
    println!("layer 0: worst f32 path {f32_err:.3e}, default split {split_err:.3e}, f16 tensor-core path {f16_err:.3e}");
    assert!(f32_err < 1e-5, "f32 path error {f32_err:e} >= 1e-5");
    assert!(f16_err < 1e-2, "f16 path error {f16_err:e} >= 1e-2");
    layer.free(&gpu).unwrap();
}

#[test]
fn moe_b_cached_layer38_matches_single_token() {
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let layer = MoeLayer::load_with(&gpu, &mut g, 38, &hp, true).expect("upload mapped layer 38 MoE");
    let s = gpu.stream().unwrap();
    let xs = lcg_vec(MAXB * D, 4243);
    let refs = reference(&gpu, &layer, &xs, &s);
    // one cache layer (slot count as in the decode path: 128 per mapped layer)
    let mut cache = ExpertCache::new(&gpu, &[LayerSpec::from_moe(&layer)], 256, 128, MAXB * NU).expect("cache");
    let f32_err = check_layer(&gpu, &layer, Some((&mut cache, 0)), "layer38-cached", 64, &refs, &xs, &s);
    let split_err = check_layer(&gpu, &layer, Some((&mut cache, 0)), "layer38-cached", 4, &refs, &xs, &s);
    let f16_err = check_layer(&gpu, &layer, Some((&mut cache, 0)), "layer38-cached", 0, &refs, &xs, &s);
    println!("layer 38 cached: worst f32 path {f32_err:.3e}, default split {split_err:.3e}, f16 path {f16_err:.3e}");
    assert!(f32_err < 1e-5, "cached f32 path error {f32_err:e} >= 1e-5");
    assert!(f16_err < 1e-2, "cached f16 path error {f16_err:e} >= 1e-2");
    cache.free(&gpu).unwrap();
    layer.free(&gpu).unwrap();
}
