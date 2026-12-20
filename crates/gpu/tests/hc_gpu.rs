//! GPU hyper-connection vs the CPU reference (`engrammer_model::hyperconnection`) on real blk.0 weights.
//! Loads only blk.0's hc tensors (attn, ffn, output head). Device use is far below 1 GB.
//! Env `ENGRAMMER_GGUF_DIR` overrides the model directory.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::hc::{hc_combine, hc_head, hc_init, hc_mix, load_head, load_mix, HcScratch, HcWeights};
use engrammer_model::hparams::Hparams;
use engrammer_model::hyperconnection::{self as cpu, HcConfig};
use engrammer_model::weights::Weights;

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0 // [-1, 1)
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}

fn upload(gpu: &Gpu, s: &Stream, host: &[f32]) -> DeviceBuf {
    let bytes = host.len() * 4;
    let dev = gpu.alloc(bytes).unwrap();
    let mut h = gpu.pinned(bytes).unwrap();
    for (dst, v) in h.as_mut_slice().chunks_exact_mut(4).zip(host) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
    gpu.h2d_async(dev.ptr, h.as_slice().as_ptr(), bytes, s).unwrap();
    s.sync().unwrap();
    dev
}

fn download(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, n: usize) -> Vec<f32> {
    let mut h = gpu.pinned(n * 4).unwrap();
    gpu.d2h_async(h.as_mut_slice().as_mut_ptr(), ptr, n * 4, s).unwrap();
    s.sync().unwrap();
    h.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Returns (max abs error, max abs error / max |reference|).
fn compare(name: &str, got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let abs = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
    println!("  {name:28} max_abs={abs:.3e}  rel(max|ref|)={:.3e}", abs / scale);
    (abs, abs / scale)
}

fn model_dir() -> PathBuf {
    std::env::var_os("ENGRAMMER_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
    })
}

fn model_parts() -> [PathBuf; 2] {
    let d = model_dir();
    [d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")]
}

/// Mean GPU time per call (ms) of `f`, measured with CUDA events on `s`.
fn time_ms(s: &Stream, iters: usize, mut f: impl FnMut()) -> f32 {
    let (a, b) = (Event::new().unwrap(), Event::new().unwrap());
    for _ in 0..3 {
        f();
    }
    s.sync().unwrap();
    a.record(s).unwrap();
    for _ in 0..iters {
        f();
    }
    b.record(s).unwrap();
    b.synchronize().unwrap();
    b.elapsed_ms(&a).unwrap() / iters as f32
}

#[test]
fn hc_gpu_matches_cpu_blk0() {
    let parts = model_parts();
    let mut g = GgufFile::open(&parts).expect("open GGUF");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let cfg = HcConfig::from_hparams(&hp);
    let (n, hc, dim) = (cfg.n_embd, cfg.hc, cfg.dim());
    let t = 5usize;

    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let attn: HcWeights = load_mix(&gpu, &mut g, &cfg, "blk.0.hc_attn").expect("attn weights");
    let ffn: HcWeights = load_mix(&gpu, &mut g, &cfg, "blk.0.hc_ffn").expect("ffn weights");
    let head: HcWeights = load_head(&gpu, &mut g, &cfg).expect("head weights");
    let mut cpu_w = Weights::new(GgufFile::open(&parts).expect("open GGUF (cpu)"));

    let scratch_t = 512usize;
    let scratch = HcScratch::new(&gpu, &cfg, scratch_t).unwrap();
    let weight_bytes = attn.norm.bytes() + attn.down.bytes() + attn.up.bytes() + ffn.norm.bytes()
        + ffn.down.bytes() + ffn.up.bytes() + head.norm.bytes() + head.down.bytes() + head.up.bytes();
    println!("config: n_embd={n} hc={hc} low_rank={} eps={:e}; T={t}", cfg.low_rank, cfg.eps);
    println!("device bytes: weights {:.2} MB, scratch+io (T<=512) {:.2} MB",
             weight_bytes as f64 / 1e6, (scratch_t * (dim * 4 * 2 + (cfg.low_rank + hc) * 4 + cfg.low_rank * 4)) as f64 / 1e6);

    let mut rng = Lcg(12345);
    let emb = rng.vec(t * n);
    let x = rng.vec(t * dim);
    let block = rng.vec(t * n);

    let d_emb = upload(&gpu, &s, &emb);
    let d_x = upload(&gpu, &s, &x);
    let d_block = upload(&gpu, &s, &block);
    let d_init = gpu.alloc(t * dim * 4).unwrap();
    let d_mixed = gpu.alloc(t * n * 4).unwrap();
    let d_inject = gpu.alloc(t * hc * 4).unwrap();
    let d_comb = gpu.alloc(t * dim * 4).unwrap();
    let d_head = gpu.alloc(t * n * 4).unwrap();

    // CPU reference, per token
    let tok_x = |tok: usize| &x[tok * dim..(tok + 1) * dim];
    let mut want_init = Vec::new();
    for tok in 0..t {
        want_init.extend(cpu::hc_init(&cfg, &emb[tok * n..(tok + 1) * n]).unwrap());
    }
    let mut want_attn_m = Vec::new();
    let mut want_attn_i = Vec::new();
    let mut want_ffn_m = Vec::new();
    let mut want_ffn_i = Vec::new();
    let mut want_head = Vec::new();
    for tok in 0..t {
        let a = cpu::hc_mix(&cfg, &mut cpu_w, "blk.0.hc_attn", tok_x(tok)).unwrap();
        want_attn_m.extend(a.mixed);
        want_attn_i.extend(a.inject);
        let f = cpu::hc_mix(&cfg, &mut cpu_w, "blk.0.hc_ffn", tok_x(tok)).unwrap();
        want_ffn_m.extend(f.mixed);
        want_ffn_i.extend(f.inject);
        want_head.extend(cpu::hc_head(&cfg, &mut cpu_w, tok_x(tok)).unwrap());
    }
    let mut want_comb = Vec::new();
    for tok in 0..t {
        let i = &want_attn_i[tok * hc..(tok + 1) * hc];
        want_comb.extend(
            cpu::hc_combine(&cfg, tok_x(tok), &block[tok * n..(tok + 1) * n], i).unwrap(),
        );
    }

    // GPU
    let mut worst = 0f32;
    let check = |name: &str, got: &[f32], want: &[f32], worst: &mut f32| {
        let (_, rel) = compare(name, got, want);
        *worst = worst.max(rel);
    };

    println!("relative errors (T={t}):");
    hc_init(&gpu, &cfg, t, d_emb.ptr, d_init.ptr, &s).unwrap();
    check("hc_init", &download(&gpu, &s, d_init.ptr, t * dim), &want_init, &mut worst);

    hc_mix(&gpu, &cfg, &attn, &scratch, t, d_x.ptr, d_mixed.ptr, d_inject.ptr, &s).unwrap();
    check("hc_mix attn mixed", &download(&gpu, &s, d_mixed.ptr, t * n), &want_attn_m, &mut worst);
    check("hc_mix attn inject", &download(&gpu, &s, d_inject.ptr, t * hc), &want_attn_i, &mut worst);

    hc_mix(&gpu, &cfg, &ffn, &scratch, t, d_x.ptr, d_mixed.ptr, d_inject.ptr, &s).unwrap();
    check("hc_mix ffn mixed", &download(&gpu, &s, d_mixed.ptr, t * n), &want_ffn_m, &mut worst);
    check("hc_mix ffn inject", &download(&gpu, &s, d_inject.ptr, t * hc), &want_ffn_i, &mut worst);

    // combine with the CPU inject fed to both sides (isolates the combine kernel)
    let d_inj_cpu = upload(&gpu, &s, &want_attn_i);
    hc_combine(&gpu, &cfg, t, d_x.ptr, d_block.ptr, d_inj_cpu.ptr, d_comb.ptr, &s).unwrap();
    check("hc_combine", &download(&gpu, &s, d_comb.ptr, t * dim), &want_comb, &mut worst);

    hc_head(&gpu, &cfg, &head, &scratch, t, d_x.ptr, d_head.ptr, &s).unwrap();
    check("hc_head", &download(&gpu, &s, d_head.ptr, t * n), &want_head, &mut worst);

    println!("worst relative error: {worst:.3e} (target < 1e-4)");
    assert!(worst < 1e-4, "GPU hc mismatch vs CPU: {worst:.3e}");

    // timing: hc_mix (attn) with CUDA events, random data
    for &tt in &[5usize, 512] {
        let xr = upload(&gpu, &s, &rng.vec(tt * dim));
        let om = gpu.alloc(tt * n * 4).unwrap();
        let oi = gpu.alloc(tt * hc * 4).unwrap();
        let ms = time_ms(&s, 20, || {
            hc_mix(&gpu, &cfg, &attn, &scratch, tt, xr.ptr, om.ptr, oi.ptr, &s).unwrap();
        });
        println!("timing hc_mix (attn) T={tt}: {ms:.4} ms per call (mean of 20, CUDA events)");
        for b in [xr, om, oi] {
            gpu.free(b).unwrap();
        }
    }

    for b in [d_emb, d_x, d_block, d_init, d_mixed, d_inject, d_comb, d_head, d_inj_cpu] {
        gpu.free(b).unwrap();
    }
    scratch.free(&gpu).unwrap();
    attn.free(&gpu).unwrap();
    ffn.free(&gpu).unwrap();
    head.free(&gpu).unwrap();
}
