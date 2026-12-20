//! GPU PLE layer-1 block vs the CPU reference (engrammer_model::ple::Ple::forward), on the real GGUF weights.
//! Needs the model files (ENGRAMMER_GGUF_DIR or the default directory) and a CUDA device.
//! Run: cargo test --release -p engrammer-gpu --test ple_gpu -- --nocapture
use std::time::Instant;

use engrammer_backend_cuda::runtime::{Event, Gpu};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::ple::PleGpu;
use engrammer_model::hparams::Hparams;
use engrammer_model::ple::{segment_rows, Ple};

const GGUF_DIR_DEFAULT: &str = "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL";
const TOKENS_FILE: &str = "/home/shi3z/.claude/jobs/f3672067/tmp/ref_tokens.txt";

fn open_model() -> GgufFile {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR").unwrap_or_else(|_| GGUF_DIR_DEFAULT.to_string());
    GgufFile::open(&[
        format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
        format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
    ])
    .expect("open GGUF")
}

fn ref_tokens() -> Vec<u32> {
    std::fs::read_to_string(TOKENS_FILE)
        .expect("read ref_tokens.txt")
        .split_whitespace()
        .map(|t| t.parse().expect("token id"))
        .collect()
}

/// Device buffer holding `v` (pinned staging, synchronous; test setup only).
fn dev_upload(gpu: &Gpu, v: &[f32]) -> DeviceBuf {
    let bytes = v.len() * 4;
    let buf = gpu.alloc(bytes).unwrap();
    let h = gpu.pinned(bytes).unwrap();
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, h.ptr as *mut u8, bytes) };
    let s = gpu.stream().unwrap();
    gpu.h2d_async(buf.ptr, h.ptr as *const u8, bytes, &s).unwrap();
    s.sync().unwrap();
    buf
}

fn dev_download(gpu: &Gpu, src: CUdeviceptr, n: usize) -> Vec<f32> {
    let bytes = n * 4;
    let mut h = gpu.pinned(bytes).unwrap();
    let s = gpu.stream().unwrap();
    gpu.d2h_async(h.as_mut_slice().as_mut_ptr(), src, bytes, &s).unwrap();
    s.sync().unwrap();
    h.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Deterministic hidden state, T x hc_dim, values in about [-1, 1].
fn hidden_input(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect()
}

fn errors(gpu_v: &[f32], cpu_v: &[f32]) -> (f32, f32) {
    assert_eq!(gpu_v.len(), cpu_v.len());
    let max_abs = gpu_v.iter().zip(cpu_v).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let scale = cpu_v.iter().fold(0f32, |m, v| m.max(v.abs()));
    (max_abs, max_abs / scale)
}

struct Setup {
    gpu: Gpu,
    ple: PleGpu,
    cpu: Ple,
}

fn setup(max_tokens: usize) -> Setup {
    let gpu = Gpu::open(0).expect("gpu");
    let mut g = open_model();
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let ple = PleGpu::new(&gpu, &mut g, &hp, max_tokens).expect("PleGpu::new");
    let mut g2 = open_model();
    let cpu = Ple::open(&mut g2, &hp).expect("cpu Ple::open");
    Setup { gpu, ple, cpu }
}

#[test]
fn gpu_ple_matches_cpu_five_tokens() {
    let toks = ref_tokens();
    assert_eq!(toks.len(), 5, "ref_tokens.txt must hold 5 token ids");
    let mut s = setup(512);
    let hd = s.ple.hd;
    let ne = s.ple.n_embd;
    let t_n = toks.len();

    // gather: device rows (after the H2D copy) must be bit-identical to the CPU gather
    let rows = segment_rows(&s.cpu.cfg, &[], &toks);
    let cpu_emb = s.cpu.table.gather(&rows).unwrap();
    let mut seq = s.ple.new_seq(&s.gpu).unwrap();
    s.ple.stage(&s.gpu, &mut seq, 0, &toks).unwrap();
    s.ple.wait_staged(0).unwrap();
    let gpu_emb = dev_download(&s.gpu, s.ple.emb_ptr(0), t_n * ne);
    let gather_bit_identical = gpu_emb.iter().zip(&cpu_emb).all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(gather_bit_identical, "GPU rows differ from the CPU gather");
    println!("gather: {} values, bit-identical to CPU: {gather_bit_identical}", gpu_emb.len());

    // layer block
    let h0 = hidden_input(t_n * hd);
    let hidden = dev_upload(&s.gpu, &h0);
    s.ple.apply_on_own_stream(&s.gpu, &mut seq, 0, hidden.ptr).unwrap();
    s.ple.sync().unwrap();
    let gpu_out = dev_download(&s.gpu, hidden.ptr, t_n * hd);
    let gpu_hist = dev_download(&s.gpu, seq.hist.ptr, seq.hist.bytes / 4);

    let mut cst = s.cpu.new_state();
    let mut cpu_out = h0.clone();
    s.cpu.forward(&mut cst, &toks, &mut cpu_out).unwrap();
    let (max_abs, rel) = errors(&gpu_out, &cpu_out);
    let (hmax, hrel) = errors(&gpu_hist, &cst.conv_hist);
    println!("PLE block, {t_n} tokens: max abs err {max_abs:.3e}, relative err {rel:.3e} (hidden {} values)", gpu_out.len());
    println!("conv history after the segment: max abs err {hmax:.3e}, relative err {hrel:.3e}");
    assert!(max_abs < 1e-4, "max abs err {max_abs}");
    assert!(rel < 1e-4, "relative err {rel}");
    assert!(hmax < 1e-4, "history err {hmax}");
}

#[test]
fn gpu_ple_double_buffered_split_matches_cpu() {
    // 2 segments through the two slots (the second gather runs while the first copy is in flight),
    // then compare with the CPU run of the whole sequence.
    let toks = ref_tokens();
    let mut s = setup(512);
    let hd = s.ple.hd;
    let split = 3;
    let mut seq = s.ple.new_seq(&s.gpu).unwrap();
    let h0 = hidden_input(toks.len() * hd);
    let hidden = dev_upload(&s.gpu, &h0);
    s.ple.stage(&s.gpu, &mut seq, 0, &toks[..split]).unwrap();
    s.ple.stage(&s.gpu, &mut seq, 1, &toks[split..]).unwrap();
    s.ple.apply_on_own_stream(&s.gpu, &mut seq, 0, hidden.ptr).unwrap();
    s.ple.apply_on_own_stream(&s.gpu, &mut seq, 1, hidden.ptr + (split * hd * 4) as CUdeviceptr).unwrap();
    s.ple.sync().unwrap();
    let gpu_out = dev_download(&s.gpu, hidden.ptr, toks.len() * hd);

    let mut cst = s.cpu.new_state();
    let mut cpu_out = h0.clone();
    s.cpu.forward(&mut cst, &toks, &mut cpu_out).unwrap();
    let (max_abs, rel) = errors(&gpu_out, &cpu_out);
    println!("double-buffered 3+2 split: max abs err {max_abs:.3e}, relative err {rel:.3e}");
    assert!(max_abs < 1e-4 && rel < 1e-4, "split err {max_abs} / {rel}");
}

#[test]
fn ple_transfer_timing() {
    let mut s = setup(512);
    let ne = s.ple.n_embd;
    let bytes_per_token_file = 16 * 72;
    let bytes_per_token_dev = ne * 4;
    println!("bytes per token: {bytes_per_token_file} read from the GGUF file (16 rows x 72), {bytes_per_token_dev} to the device (16 x 128 f32)");
    let mut seed = 99u64;
    let mut rnd_tok = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) % 248320) as u32
    };
    let mut seq = s.ple.new_seq(&s.gpu).unwrap();

    // CPU gather (table read + IQ4_NL dequant), 1 token and 512 tokens
    let n1 = 200;
    let toks1: Vec<Vec<u32>> = (0..n1).map(|_| vec![rnd_tok()]).collect();
    let _ = s.cpu.table.gather(&segment_rows(&s.cpu.cfg, &[], &toks1[0])).unwrap();
    let t0 = Instant::now();
    for t in &toks1 {
        let _ = s.cpu.table.gather(&segment_rows(&s.cpu.cfg, &[], t)).unwrap();
    }
    let gather1_cold_us = t0.elapsed().as_secs_f64() * 1e6 / n1 as f64;
    let t0 = Instant::now();
    for t in &toks1 {
        let _ = s.cpu.table.gather(&segment_rows(&s.cpu.cfg, &[], t)).unwrap();
    }
    let gather1_us = t0.elapsed().as_secs_f64() * 1e6 / n1 as f64;
    let big: Vec<u32> = (0..512).map(|_| rnd_tok()).collect();
    let t0 = Instant::now();
    let _ = s.cpu.table.gather(&segment_rows(&s.cpu.cfg, &[], &big)).unwrap();
    let gather512_cold_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t0 = Instant::now();
    let _ = s.cpu.table.gather(&segment_rows(&s.cpu.cfg, &[], &big)).unwrap();
    let gather512_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("CPU gather, first pass (page cache cold): 1 token {gather1_cold_us:.1} us avg of {n1}, 512 tokens {gather512_cold_ms:.2} ms");
    println!("CPU gather, second pass (warm): 1 token {gather1_us:.1} us avg of {n1}, 512 tokens {gather512_ms:.2} ms ({:.1} us/token)", gather512_ms * 1e3 / 512.0);

    // full host stage (gather + copy into pinned + enqueue H2D), 1 and 512 tokens
    let t0 = Instant::now();
    for t in &toks1 {
        s.ple.stage(&s.gpu, &mut seq, 0, t).unwrap();
        s.ple.wait_staged(0).unwrap();
    }
    let stage1_us = t0.elapsed().as_secs_f64() * 1e6 / n1 as f64;
    let t0 = Instant::now();
    s.ple.stage(&s.gpu, &mut seq, 1, &big).unwrap();
    s.ple.wait_staged(1).unwrap();
    let stage512_ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("stage (gather + pinned copy + H2D, waited): 1 token {stage1_us:.1} us, 512 tokens {stage512_ms:.2} ms");

    // H2D only, pinned, CUDA events
    let copy_stream = s.gpu.stream().unwrap();
    let dst = s.gpu.alloc(512 * bytes_per_token_dev).unwrap();
    let mut h = s.gpu.pinned(512 * bytes_per_token_dev).unwrap();
    h.as_mut_slice().fill(1);
    let (e0, e1) = (Event::new().unwrap(), Event::new().unwrap());
    let h2d = |n_tok: usize, reps: usize| -> f64 {
        let bytes = n_tok * bytes_per_token_dev;
        let mut total = 0f64;
        for _ in 0..reps {
            e0.record(&copy_stream).unwrap();
            s.gpu.h2d_async(dst.ptr, h.as_slice().as_ptr(), bytes, &copy_stream).unwrap();
            e1.record(&copy_stream).unwrap();
            e1.synchronize().unwrap();
            total += e1.elapsed_ms(&e0).unwrap() as f64;
        }
        total / reps as f64 * 1e-3
    };
    h2d(1, 20);
    let s1 = h2d(1, 500);
    let s512 = h2d(512, 50);
    let bw1 = bytes_per_token_dev as f64 / s1 / 1e9;
    let bw512 = (512 * bytes_per_token_dev) as f64 / s512 / 1e9;
    println!("H2D pinned, 1 token ({} B): {:.2} us, {:.3} GB/s", bytes_per_token_dev, s1 * 1e6, bw1);
    println!("H2D pinned, 512 tokens ({} B): {:.1} us, {:.2} GB/s", 512 * bytes_per_token_dev, s512 * 1e6, bw512);
}
