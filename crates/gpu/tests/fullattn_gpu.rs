//! GPU full attention (engrammer_gpu::fullattn) vs the CPU reference (engrammer_model::full_attention) on real GGUF weights.
//!
//! Layers: blk.3 (QSA indexer, compress ratio 4), blk.40 (Q5_K projections, also compress ratio 4; it is the nextn/MTP
//! block, index 40 >= n_layer). Every full-attention layer of the model has compress ratio 4, so the plain (dense) case
//! uses blk.3's weights with the indexer dropped, the same construction the CPU tests use.
//! Only the attention tensors of those two blocks are uploaded. The KV pool never exceeds 64 pages.
//! Env `ENGRAMMER_GGUF_DIR` overrides the model directory.
//!
//! All checks run inside one #[test] so the process opens a single CUDA context (each context costs device memory).
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::fullattn::{kv_config, FullAttnLayer, FullAttnScratch, KvPool, PageTable as GpuTable};
use engrammer_model::full_attention::paged_kv::{PagePool, PageTable as CpuTable};
use engrammer_model::full_attention::{compress_ratios, FullAttention, FullAttnConfig};
use engrammer_model::hparams::Hparams;
use engrammer_model::weights::Weights;

const MAX_TOKENS: usize = 128;
const MAX_CTX: usize = 2048;
const POOL_PAGES: usize = 64;

fn model_dir() -> PathBuf {
    std::env::var_os("ENGRAMMER_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
    })
}

fn model_parts() -> [PathBuf; 2] {
    let d = model_dir();
    [d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")]
}

struct Lcg(u32);
impl Lcg {
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
                (self.0 >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0 // [-1, 1)
            })
            .collect()
    }
}

fn max_abs(a: &[f32]) -> f32 {
    a.iter().fold(0f32, |m, v| m.max(v.abs()))
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
}

fn to_dev(gpu: &Gpu, s: &Stream, host: &[f32]) -> DeviceBuf {
    let bytes = host.len() * 4;
    let dev = gpu.alloc(bytes).unwrap();
    let mut h = gpu.pinned(bytes).unwrap();
    for (d, v) in h.as_mut_slice().chunks_exact_mut(4).zip(host) {
        d.copy_from_slice(&v.to_le_bytes());
    }
    gpu.h2d_async(dev.ptr, h.as_slice().as_ptr(), bytes, s).unwrap();
    s.sync().unwrap();
    dev
}

fn from_dev(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, n: usize) -> Vec<f32> {
    let bytes = n * 4;
    let mut h = gpu.pinned(bytes).unwrap();
    gpu.d2h_async(h.as_mut_slice().as_mut_ptr(), ptr, bytes, s).unwrap();
    s.sync().unwrap();
    h.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

struct Env {
    gpu: Gpu,
    s: Stream,
    parts: [PathBuf; 2],
    hp: Hparams,
}

impl Env {
    fn new() -> Self {
        let parts = model_parts();
        let g = GgufFile::open(&parts[..]).expect("open GGUF");
        let hp = Hparams::from_gguf(&g).expect("hparams");
        let gpu = Gpu::open(0).expect("open GPU");
        let s = gpu.stream().unwrap();
        Self { gpu, s, parts, hp }
    }

    fn open(&self) -> GgufFile {
        GgufFile::open(&self.parts[..]).expect("open GGUF")
    }

    /// GPU layer only. `top_k` overrides the indexer budget (None = the model value, 2048).
    fn gpu_layer(&self, il: usize, kpool: usize, top_k: Option<usize>) -> FullAttnLayer {
        let mut cfg = FullAttnConfig::from_hparams(&self.hp, kpool);
        if let Some(k) = top_k {
            cfg.top_k = k;
        }
        FullAttnLayer::load(&self.gpu, &mut self.open(), il, cfg, 0).expect("GPU layer")
    }

    /// CPU and GPU layer with the same weights (CPU reads them from its own GGUF handle).
    fn layers(&self, il: usize, kpool: usize, top_k: Option<usize>) -> (FullAttention, FullAttnLayer) {
        let mut cw = Weights::new(self.open());
        let mut cpu = FullAttention::load(&mut cw, &self.hp, il, kpool, 0).expect("CPU layer");
        if let Some(k) = top_k {
            cpu.cfg.top_k = k;
        }
        (cpu, self.gpu_layer(il, kpool, top_k))
    }
}

fn cpu_forward(cpu: &FullAttention, x: &[f32], ps: usize) -> Vec<f32> {
    let pc = kv_config(&cpu.cfg, ps, 1).unwrap();
    let mut pool = PagePool::new(pc, POOL_PAGES);
    let mut table = CpuTable::new(ps).unwrap();
    cpu.forward(&mut pool, &mut table, 0, x).unwrap()
}

struct Cmp {
    max_abs: f32,
    /// max abs error / max abs of the CPU output
    rel: f32,
    /// max abs difference over every float of every pool page used (K, V, IdxRaw, IdxPool), in the CPU page order
    layout: f32,
    cpu_out: Vec<f32>,
}

/// Prefill of `x` (T tokens from position 0) on both sides; compares outputs and the pool pages.
fn compare_prefill(env: &Env, cpu: &FullAttention, gl: &FullAttnLayer, ps: usize, x: &[f32]) -> Cmp {
    let (gpu, s) = (&env.gpu, &env.s);
    let c = cpu.cfg;
    let ne = c.n_embd;
    let t = x.len() / ne;
    let pc = kv_config(&c, ps, 1).unwrap();

    let mut cp = PagePool::new(pc, POOL_PAGES);
    let mut ct = CpuTable::new(ps).unwrap();
    let y_cpu = cpu.forward(&mut cp, &mut ct, 0, x).unwrap();

    let mut gp = KvPool::new(gpu, pc, POOL_PAGES).unwrap();
    let mut gt = GpuTable::new(ps).unwrap();
    let mut sc = FullAttnScratch::new(gpu, &c, ps, MAX_TOKENS, MAX_CTX).unwrap();
    let dx = to_dev(gpu, s, x);
    let dy = gpu.alloc(t * ne * 4).unwrap();
    gl.forward(gpu, s, &mut gp, &mut gt, &mut sc, 0, t, dx.ptr, dy.ptr).unwrap();
    let y_gpu = from_dev(gpu, s, dy.ptr, t * ne);

    let mut layout = 0f32;
    for (lp, &pg) in gt.pages().iter().enumerate() {
        let cf = bytes_to_f32(&cp.export_page(ct.physical(lp).unwrap()).unwrap());
        let gf = from_dev(gpu, s, gp.page_ptr(pg), pc.page_floats());
        layout = layout.max(max_abs_diff(&cf, &gf));
    }
    let m = max_abs_diff(&y_cpu, &y_gpu);
    let cm = max_abs(&y_cpu);
    for b in [dx, dy] {
        gpu.free(b).unwrap();
    }
    sc.free(gpu).unwrap();
    gp.free(gpu).unwrap();
    Cmp { max_abs: m, rel: m / cm, layout, cpu_out: y_cpu }
}

fn report(name: &str, c: &Cmp, t: usize) {
    println!("{name}: T={t} output max abs err {:.3e}, rel err {:.3e} (max |cpu| {:.3e}); pool pages max abs diff {:.3e}",
             c.max_abs, c.rel, max_abs(&c.cpu_out), c.layout);
}

#[test]
fn fullattn_gpu_suite() {
    let env = Env::new();
    let ne = env.hp.n_embd;
    let kv_layers = &env.hp.recurrent;
    let g = env.open();
    let ratios = compress_ratios(&g).expect("compress_ratios");
    let full: Vec<usize> = (0..kv_layers.len()).filter(|&i| !kv_layers[i]).collect();
    println!("full-attention layers (index, compress ratio): {:?}",
             full.iter().map(|&i| (i, ratios[i])).collect::<Vec<_>>());
    drop(g);

    // 1. QSA layer 3, real top-k (2048 keys = 512 blocks: no selection pressure at T = 14, so this checks the masks)
    let mut lcg = Lcg(12345);
    let (cpu3, gl3) = env.layers(3, 4, None);
    let x14 = lcg.vec(14 * ne);
    let c = compare_prefill(&env, &cpu3, &gl3, 16, &x14);
    report("layer 3 (QSA, kpool 4, top_k 2048)", &c, 14);
    assert!(c.rel < 1e-4, "layer 3 relative error {:e}", c.rel);
    assert!(c.layout < 1e-4, "layer 3 pool layout diff {:e}", c.layout);

    // 2. QSA layer 3 with a small budget (top_k 8 = 2 blocks) so the top-k selection really changes the output.
    //    The selection itself is not exposed; the check is that the output matches the CPU output, which differs from
    //    the full-budget CPU output by much more than the tolerance.
    let x30 = lcg.vec(30 * ne);
    let (cpu3k8, gl3k8) = env.layers(3, 4, Some(8));
    let c8 = compare_prefill(&env, &cpu3k8, &gl3k8, 16, &x30);
    report("layer 3 (QSA, kpool 4, top_k 8)", &c8, 30);
    let mut cpu_full = cpu3k8;
    cpu_full.cfg.top_k = 2048;
    let full_out = cpu_forward(&cpu_full, &x30, 16);
    let effect = max_abs_diff(&full_out, &c8.cpu_out) / max_abs(&full_out);
    println!("top_k 8 vs top_k 2048 on the CPU: rel difference {effect:.3e} (selection is active)");
    assert!(effect > 1e-3, "top-k budget does not change the CPU output; the test would not check selection");
    assert!(c8.rel < 1e-4, "layer 3 top_k 8 relative error {:e}", c8.rel);
    assert!(c8.layout < 1e-4, "layer 3 top_k 8 pool layout diff {:e}", c8.layout);

    // 3. plain causal attention (no indexer) with blk.3's weights, T = 20
    let (cpu3d, gl3d) = env.layers(3, 0, None);
    let x20 = lcg.vec(20 * ne);
    let cd = compare_prefill(&env, &cpu3d, &gl3d, 16, &x20);
    report("dense causal (blk.3 weights, indexer dropped)", &cd, 20);
    assert!(cd.rel < 1e-4, "dense relative error {:e}", cd.rel);
    assert!(cd.layout < 1e-4, "dense pool layout diff {:e}", cd.layout);

    // 3b. blk.40: the Q5_K attention projections (other GEMV kind), QSA, T = 14
    let (cpu40, gl40) = env.layers(40, 4, None);
    let c40 = compare_prefill(&env, &cpu40, &gl40, 16, &x14);
    report("layer 40 (QSA, Q5_K projections)", &c40, 14);
    assert!(c40.rel < 1e-4, "layer 40 relative error {:e}", c40.rel);
    assert!(c40.layout < 1e-4, "layer 40 pool layout diff {:e}", c40.layout);

    // 4. GPU prefill == T single-token decodes, and chunked prefill (chunks cut inside a block): bit-identical
    let (gpu, s) = (&env.gpu, &env.s);
    let c3 = gl3.cfg;
    let pc = kv_config(&c3, 16, 1).unwrap();
    let dx = to_dev(gpu, s, &x14);
    let dy_p = gpu.alloc(14 * ne * 4).unwrap();
    let dy_d = gpu.alloc(14 * ne * 4).unwrap();
    let mut sc = FullAttnScratch::new(gpu, &c3, 16, MAX_TOKENS, MAX_CTX).unwrap();
    let mut pa = KvPool::new(gpu, pc, POOL_PAGES).unwrap();
    let mut ta = GpuTable::new(16).unwrap();
    for (a, b) in [(0usize, 9usize), (9, 14)] {
        gl3.forward(gpu, s, &mut pa, &mut ta, &mut sc, a, b - a, dx.ptr + (a * ne * 4) as u64, dy_p.ptr + (a * ne * 4) as u64).unwrap();
    }
    let mut pb = KvPool::new(gpu, pc, POOL_PAGES).unwrap();
    let mut tb = GpuTable::new(16).unwrap();
    for p in 0..14 {
        let o = (p * ne * 4) as u64;
        gl3.forward(gpu, s, &mut pb, &mut tb, &mut sc, p, 1, dx.ptr + o, dy_d.ptr + o).unwrap();
    }
    let yp = from_dev(gpu, s, dy_p.ptr, 14 * ne);
    let yd = from_dev(gpu, s, dy_d.ptr, 14 * ne);
    let identical = yp.iter().zip(&yd).all(|(a, b)| a.to_bits() == b.to_bits());
    println!("layer 3 GPU chunked prefill (9 + 5) vs 14 single-token decodes: bit-identical = {identical}, max abs diff {:.3e}",
             max_abs_diff(&yp, &yd));
    assert!(identical, "prefill and decode differ");
    assert!(max_abs_diff(&yp, &c.cpu_out) / max_abs(&c.cpu_out) < 1e-4, "chunked GPU prefill differs from CPU");
    for b in [dx, dy_p, dy_d] {
        gpu.free(b).unwrap();
    }
    sc.free(gpu).unwrap();
    pa.free(gpu).unwrap();
    pb.free(gpu).unwrap();

    // 5. decode step time at context 1024 (layer 3, page 128: 1024 positions = 8 pages of the 64-page pool)
    let gl = env.gpu_layer(3, 4, None);
    let pc128 = kv_config(&gl.cfg, 128, 1).unwrap();
    let mut pool = KvPool::new(gpu, pc128, POOL_PAGES).unwrap();
    let mut table = GpuTable::new(128).unwrap();
    let mut sc = FullAttnScratch::new(gpu, &gl.cfg, 128, MAX_TOKENS, MAX_CTX).unwrap();
    let ctx = 1024usize;
    let xc = to_dev(gpu, s, &lcg.vec(ctx * ne));
    let yc = gpu.alloc(ctx * ne * 4).unwrap();
    let (e0, e1) = (Event::new().unwrap(), Event::new().unwrap());
    e0.record(s).unwrap();
    for start in (0..ctx).step_by(MAX_TOKENS) {
        let t = MAX_TOKENS.min(ctx - start);
        let o = (start * ne * 4) as u64;
        gl.forward(gpu, s, &mut pool, &mut table, &mut sc, start, t, xc.ptr + o, yc.ptr + o).unwrap();
    }
    e1.record(s).unwrap();
    e1.synchronize().unwrap();
    println!("prefill of {ctx} tokens in chunks of {MAX_TOKENS}: {:.2} ms", e1.elapsed_ms(&e0).unwrap());
    // decode steps at positions 1024, 1025, ... ; the first two are warm-up
    let xd = to_dev(gpu, s, &lcg.vec(ne));
    let yd1 = gpu.alloc(ne * 4).unwrap();
    let mut times = Vec::new();
    for step in 0..12 {
        let (a, b) = (Event::new().unwrap(), Event::new().unwrap());
        a.record(s).unwrap();
        gl.forward(gpu, s, &mut pool, &mut table, &mut sc, ctx + step, 1, xd.ptr, yd1.ptr).unwrap();
        b.record(s).unwrap();
        b.synchronize().unwrap();
        if step >= 2 {
            times.push(b.elapsed_ms(&a).unwrap());
        }
    }
    let y_last = from_dev(gpu, s, yd1.ptr, ne);
    assert!(y_last.iter().all(|v| v.is_finite()), "non-finite decode output");
    let mean = times.iter().sum::<f32>() / times.len() as f32;
    let (lo, hi) = times.iter().fold((f32::MAX, 0f32), |(l, h), &v| (l.min(v), h.max(v)));
    let (free, total) = gpu.mem_info();
    println!("decode step (layer 3, QSA, context ~1024, page 128): mean {mean:.3} ms, min {lo:.3} ms, max {hi:.3} ms over {} steps", times.len());
    println!("device memory in use after the test's pools: {:.0} MiB of {:.0} MiB", (total - free) as f64 / 1048576.0, total as f64 / 1048576.0);
}
