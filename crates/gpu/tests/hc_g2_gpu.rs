//! Fused hyper-connection paths (hc_mix, hc_head, hc_combine_mix) against the unfused per-row GEMV paths on the same GPU
//! and against the CPU reference, on real blk.0 weights, for several token counts. Run through the GPU lock.
//! Env `ENGRAMMER_GGUF_DIR` overrides the model directory.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::hc::{hc_combine_mix_fused, hc_combine_mix_unfused, hc_head, hc_head_unfused, hc_mix_fused, hc_mix_unfused,
                         load_head, load_mix, HcScratch, HcWeights};
use engrammer_model::hparams::Hparams;
use engrammer_model::hyperconnection::{self as cpu, HcConfig};
use engrammer_model::weights::Weights;

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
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

/// (max abs error, max abs error / max |want|, number of entries that differ in bits).
fn compare(got: &[f32], want: &[f32]) -> (f32, f32, usize) {
    assert_eq!(got.len(), want.len());
    let abs = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
    let diff = got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    (abs, abs / scale, diff)
}

fn model_parts() -> [PathBuf; 2] {
    let d = std::env::var_os("ENGRAMMER_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
    });
    [d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")]
}

struct Fixture {
    gpu: Gpu,
    s: Stream,
    cfg: HcConfig,
    attn: HcWeights,
    ffn: HcWeights,
    head: HcWeights,
    scratch: HcScratch,
}

fn fixture(max_t: usize) -> (Fixture, GgufFile) {
    let parts = model_parts();
    let mut g = GgufFile::open(&parts).expect("open GGUF");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let cfg = HcConfig::from_hparams(&hp);
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let attn = load_mix(&gpu, &mut g, &cfg, "blk.0.hc_attn").expect("attn weights");
    let ffn = load_mix(&gpu, &mut g, &cfg, "blk.0.hc_ffn").expect("ffn weights");
    let head = load_head(&gpu, &mut g, &cfg).expect("head weights");
    let scratch = HcScratch::new(&gpu, &cfg, max_t).unwrap();
    (Fixture { gpu, s, cfg, attn, ffn, head, scratch }, GgufFile::open(&parts).expect("open GGUF (cpu)"))
}

/// Fused vs unfused on the GPU for T in {1, 5, 24, 32}. The residual of the combine must be bit-identical to the unfused
/// combine; the mixes and the inject differ by the summation order of the dot products (up gate) and the down GEMM
/// (mma path, split-K), at rounding level.
#[test]
fn hc_g2_fused_matches_unfused() {
    let (f, _) = fixture(32);
    let (gpu, s, cfg, scratch) = (&f.gpu, &f.s, &f.cfg, &f.scratch);
    let (n, hc, dim) = (cfg.n_embd, cfg.hc, cfg.dim());
    let mut rng = Lcg(777);
    let mut worst_mix = 0f32;
    for &t in &[1usize, 5, 24, 32] {
        let x = rng.vec(t * dim);
        let block = rng.vec(t * n);
        let inj = rng.vec(t * hc);
        let d_x = upload(gpu, s, &x);
        let d_block = upload(gpu, s, &block);
        let d_inj = upload(gpu, s, &inj);
        let alloc = |len: usize| gpu.alloc(len * 4).unwrap();
        let (m_f, i_f, m_u, i_u) = (alloc(t * n), alloc(t * hc), alloc(t * n), alloc(t * hc));
        let (o_f, o_u) = (alloc(t * dim), alloc(t * dim));
        let (h_f, h_u) = (alloc(t * n), alloc(t * n));

        for (name, w) in [("attn", &f.attn), ("ffn", &f.ffn)] {
            hc_mix_fused(gpu, cfg, w, scratch, t, d_x.ptr, m_f.ptr, i_f.ptr, s).unwrap();
            hc_mix_unfused(gpu, cfg, w, scratch, t, d_x.ptr, m_u.ptr, i_u.ptr, s).unwrap();
            s.sync().unwrap();
            let (a, b, c) = compare(&download(gpu, s, m_f.ptr, t * n), &download(gpu, s, m_u.ptr, t * n));
            let (a2, b2, c2) = compare(&download(gpu, s, i_f.ptr, t * hc), &download(gpu, s, i_u.ptr, t * hc));
            println!("T={t:<3} hc_mix {name:<5} mixed: max_abs {a:.3e} rel {b:.3e} bits_differ {c}/{}; inject: max_abs {a2:.3e} rel {b2:.3e} bits_differ {c2}", t * n);
            worst_mix = worst_mix.max(b).max(b2);
        }

        hc_head(gpu, cfg, &f.head, scratch, t, d_x.ptr, h_f.ptr, s).unwrap();
        hc_head_unfused(gpu, cfg, &f.head, scratch, t, d_x.ptr, h_u.ptr, s).unwrap();
        s.sync().unwrap();
        let (a, b, c) = compare(&download(gpu, s, h_f.ptr, t * n), &download(gpu, s, h_u.ptr, t * n));
        println!("T={t:<3} hc_head        : max_abs {a:.3e} rel {b:.3e} bits_differ {c}/{}", t * n);
        worst_mix = worst_mix.max(b);

        // combine + mix, both as one call (the same inject buffer is read and then written)
        let inj_f = upload(gpu, s, &inj);
        let inj_u = upload(gpu, s, &inj);
        hc_combine_mix_fused(gpu, cfg, &f.ffn, scratch, t, d_x.ptr, d_block.ptr, inj_f.ptr, o_f.ptr, m_f.ptr, s).unwrap();
        hc_combine_mix_unfused(gpu, cfg, &f.ffn, scratch, t, d_x.ptr, d_block.ptr, inj_u.ptr, o_u.ptr, m_u.ptr, s).unwrap();
        s.sync().unwrap();
        let (a, b, c) = compare(&download(gpu, s, o_f.ptr, t * dim), &download(gpu, s, o_u.ptr, t * dim));
        println!("T={t:<3} combine_mix residual: max_abs {a:.3e} rel {b:.3e} bits_differ {c}/{}", t * dim);
        assert_eq!(c, 0, "residual of the fused combine differs from the unfused combine");
        let (a, b, c) = compare(&download(gpu, s, m_f.ptr, t * n), &download(gpu, s, m_u.ptr, t * n));
        println!("T={t:<3} combine_mix ffn mixed: max_abs {a:.3e} rel {b:.3e} bits_differ {c}/{}", t * n);
        worst_mix = worst_mix.max(b);
        let (a, b, c) = compare(&download(gpu, s, inj_f.ptr, t * hc), &download(gpu, s, inj_u.ptr, t * hc));
        println!("T={t:<3} combine_mix inject: max_abs {a:.3e} rel {b:.3e} bits_differ {c}");
        assert!(b < 1e-5, "inject written by the fused mix differs from the unfused one beyond rounding: {b:.3e}");
        worst_mix = worst_mix.max(b);

        // head after the combine (the final layer): residual of the combine, then the head mixer
        hc_combine_mix_fused(gpu, cfg, &f.head, scratch, t, d_x.ptr, d_block.ptr, inj_f.ptr, o_f.ptr, h_f.ptr, s).unwrap();
        hc_combine_mix_unfused(gpu, cfg, &f.head, scratch, t, d_x.ptr, d_block.ptr, inj_u.ptr, o_u.ptr, h_u.ptr, s).unwrap();
        s.sync().unwrap();
        let (a, b, c) = compare(&download(gpu, s, h_f.ptr, t * n), &download(gpu, s, h_u.ptr, t * n));
        println!("T={t:<3} combine_head mixed: max_abs {a:.3e} rel {b:.3e} bits_differ {c}/{}", t * n);
        worst_mix = worst_mix.max(b);
        assert!(worst_mix < 1e-5, "fused mix differs from unfused beyond rounding: {worst_mix:.3e}");

        for b in [d_x, d_block, d_inj, m_f, i_f, m_u, i_u, o_f, o_u, h_f, h_u, inj_f, inj_u] {
            gpu.free(b).unwrap();
        }
    }
    println!("worst relative error of the fused mixes vs unfused GPU path: {worst_mix:.3e} (target < 1e-5)");
    scratch_free(f);
}

fn scratch_free(f: Fixture) {
    f.scratch.free(&f.gpu).unwrap();
    f.attn.free(&f.gpu).unwrap();
    f.ffn.free(&f.gpu).unwrap();
    f.head.free(&f.gpu).unwrap();
}

/// Fused GPU mixes against the CPU reference, per token, for T = 24 (the batched decode size).
#[test]
fn hc_g2_fused_matches_cpu() {
    let (f, cpu_file) = fixture(24);
    let (gpu, s, cfg, scratch) = (&f.gpu, &f.s, &f.cfg, &f.scratch);
    let (n, hc, dim) = (cfg.n_embd, cfg.hc, cfg.dim());
    let t = 24usize;
    let mut cpu_w = Weights::new(cpu_file);
    let mut rng = Lcg(4242);
    let x = rng.vec(t * dim);
    let d_x = upload(gpu, s, &x);
    let alloc = |len: usize| gpu.alloc(len * 4).unwrap();
    let (m, i, h) = (alloc(t * n), alloc(t * hc), alloc(t * n));
    let tok_x = |tok: usize| &x[tok * dim..(tok + 1) * dim];

    let (mut want_am, mut want_ai, mut want_fm, mut want_fi, mut want_h) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for tok in 0..t {
        let a = cpu::hc_mix(cfg, &mut cpu_w, "blk.0.hc_attn", tok_x(tok)).unwrap();
        want_am.extend(a.mixed);
        want_ai.extend(a.inject);
        let fr = cpu::hc_mix(cfg, &mut cpu_w, "blk.0.hc_ffn", tok_x(tok)).unwrap();
        want_fm.extend(fr.mixed);
        want_fi.extend(fr.inject);
        want_h.extend(cpu::hc_head(cfg, &mut cpu_w, tok_x(tok)).unwrap());
    }
    let mut worst = 0f32;
    hc_mix_fused(gpu, cfg, &f.attn, scratch, t, d_x.ptr, m.ptr, i.ptr, s).unwrap();
    s.sync().unwrap();
    let (a, b, _) = compare(&download(gpu, s, m.ptr, t * n), &want_am);
    println!("CPU attn mixed: max_abs {a:.3e} rel {b:.3e}");
    worst = worst.max(b);
    let (a, b, _) = compare(&download(gpu, s, i.ptr, t * hc), &want_ai);
    println!("CPU attn inject: max_abs {a:.3e} rel {b:.3e}");
    worst = worst.max(b);
    hc_mix_fused(gpu, cfg, &f.ffn, scratch, t, d_x.ptr, m.ptr, i.ptr, s).unwrap();
    s.sync().unwrap();
    let (a, b, _) = compare(&download(gpu, s, m.ptr, t * n), &want_fm);
    println!("CPU ffn mixed: max_abs {a:.3e} rel {b:.3e}");
    worst = worst.max(b);
    let (a, b, _) = compare(&download(gpu, s, i.ptr, t * hc), &want_fi);
    println!("CPU ffn inject: max_abs {a:.3e} rel {b:.3e}");
    worst = worst.max(b);
    hc_head(gpu, cfg, &f.head, scratch, t, d_x.ptr, h.ptr, s).unwrap();
    s.sync().unwrap();
    let (a, b, _) = compare(&download(gpu, s, h.ptr, t * n), &want_h);
    println!("CPU head: max_abs {a:.3e} rel {b:.3e}");
    worst = worst.max(b);
    println!("worst relative error vs CPU (T=24): {worst:.3e} (target < 1e-4)");
    assert!(worst < 1e-4, "fused hc vs CPU: {worst:.3e}");
    for b in [d_x, m, i, h] {
        gpu.free(b).unwrap();
    }
    scratch_free(f);
}
