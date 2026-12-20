//! moe_g3 measurements on resident layer 0 (real Q4_K / Q5_K / Q6_K expert weights, real Q8_0 shared expert).
//! A. crossover: one expert projection kernel over n_e experts with c pairs each, all on the f32 GEMV path or all on the
//!    f16 tensor-core path (groups are synthetic: pair p -> expert (7 * (p / c) + 3) mod 256).
//! B. shared expert: previous per-token kernels (mb_q8_rows) against the current gemm_b path, same weights and input.
//! C. expert stage with the routing of real traces (routing ids of B consecutive streams, decode steps of the trace
//!    layout), for th = 4 (production), 64 (all f32), 0 (all f16); the shared expert is timed separately.
//! Times: CUDA events around N back-to-back launches, divided by N; median of 5 repeats.
//! Run: flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example moe_g3_bench
//! Env: ENGRAMMER_GGUF_DIR (model), MOE_G3_DIR (dir with ids_B<B>_L0.bin from analysis/moe_g3/export_ids.py).
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::moe::MoeLayer;
use engrammer_gpu::moe_b::{self, MoeBScratch};
use engrammer_model::hparams::Hparams;

const D: usize = 2048;
const MAXB: usize = 64;
const N_CALLS: usize = 10;
const REPS: usize = 5;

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

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Median over REPS of (time of N_CALLS back-to-back calls) / N_CALLS, ms. One warm-up call first.
fn time_calls(gpu: &Gpu, s: &Stream, mut f: impl FnMut()) -> f32 {
    let _ = gpu;
    f();
    s.sync().unwrap();
    let e0 = Event::new().unwrap();
    let e1 = Event::new().unwrap();
    let mut t = Vec::new();
    for _ in 0..REPS {
        e0.record(s).unwrap();
        for _ in 0..N_CALLS {
            f();
        }
        e1.record(s).unwrap();
        e1.synchronize().unwrap();
        t.push(e1.elapsed_ms(&e0).unwrap() / N_CALLS as f32);
    }
    median(t)
}

fn read_ids(dir: &str, b: usize, layer: usize) -> Vec<i32> {
    let bytes = std::fs::read(format!("{dir}/ids_B{b}_L{layer}.bin")).expect("ids file (analysis/moe_g3/export_ids.py)");
    bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn part_a(gpu: &Gpu, s: &Stream, l: &MoeLayer, sc: &MoeBScratch, x: &DeviceBuf) {
    let (d, ff) = (l.n_embd, l.n_ff);
    let gu_bytes_expert = (2 * ff * l.gate_kind.row_bytes(d)) as f64;
    let dn_bytes_expert = (d * l.down_kind.row_bytes(ff)) as f64;
    println!("## A. crossover, resident layer 0: gate {:?} up {:?} down {:?}; gate/up bytes per expert {:.0}, down {:.0}",
             l.gate_kind, l.up_kind, l.down_kind, gu_bytes_expert, dn_bytes_expert);
    println!("c = pairs per expert; n_e experts (np = n_e * c <= 512); ms per call of the whole group; GB/s of weight bytes");
    println!("c   n_e | gu f32 ms | gu f16 ms | gu f32 GB/s | gu f16 GB/s | dn f32 ms | dn f16 ms | dn f32 GB/s | dn f16 GB/s | gu f16/f32 | dn f16/f32");
    for &c in &[1usize, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64] {
        let n_e = (512 / c).min(256);
        let mut ids = Vec::with_capacity(n_e * c);
        for k in 0..n_e {
            for _ in 0..c {
                ids.push(((7 * k + 3) % 256) as i32);
            }
        }
        let grid = moe_b::bench_route(gpu, l, sc, &ids, s).unwrap();
        assert_eq!(grid as usize, n_e);
        let gu32 = time_calls(gpu, s, || moe_b::bench_expert(gpu, l, sc, x.ptr, true, false, grid, s).unwrap());
        let gu16 = time_calls(gpu, s, || moe_b::bench_expert(gpu, l, sc, x.ptr, true, true, grid, s).unwrap());
        let dn32 = time_calls(gpu, s, || moe_b::bench_expert(gpu, l, sc, x.ptr, false, false, grid, s).unwrap());
        let dn16 = time_calls(gpu, s, || moe_b::bench_expert(gpu, l, sc, x.ptr, false, true, grid, s).unwrap());
        let gbs = |bytes: f64, ms: f32| bytes * n_e as f64 / (ms as f64 * 1e-3) / 1e9;
        println!("{c:<3} {n_e:4} | {gu32:9.4} | {gu16:9.4} | {:11.1} | {:11.1} | {dn32:9.4} | {dn16:9.4} | {:11.1} | {:11.1} | {:10.2} | {:10.2}",
                 gbs(gu_bytes_expert, gu32), gbs(gu_bytes_expert, gu16), gbs(dn_bytes_expert, dn32), gbs(dn_bytes_expert, dn16),
                 gu16 / gu32, dn16 / dn32);
    }
}

fn part_b(gpu: &Gpu, s: &Stream, l: &MoeLayer, sc: &MoeBScratch) {
    println!();
    println!("## B. shared expert (Q8_0, n_ff_shexp = {}, n_embd = {}): ms per call; max|diff| of the output vs the per-token path",
             l.n_ff_shexp, l.n_embd);
    println!("B  | per-token (mb_q8_rows) ms | gemm_b (current) ms | max rel diff");
    for &b in &[8usize, 16, 24, 32] {
        let x = gpu.alloc(MAXB * D * 4).unwrap();
        upload(gpu, &x, &lcg_vec(b * D, 77 + b as u32));
        let t_old = time_calls(gpu, s, || moe_b::bench_shared(gpu, l, sc, x.ptr, b, true, s).unwrap());
        let o_old = moe_b::bench_sh_out(gpu, l, sc, b, s).unwrap();
        let t_new = time_calls(gpu, s, || moe_b::bench_shared(gpu, l, sc, x.ptr, b, false, s).unwrap());
        let o_new = moe_b::bench_sh_out(gpu, l, sc, b, s).unwrap();
        let num = o_old.iter().zip(&o_new).map(|(a, c)| (a - c).abs()).fold(0f32, f32::max);
        let den = o_old.iter().fold(0f32, |m, v| m.max(v.abs()));
        println!("{b:2} | {t_old:25.4} | {t_new:19.4} | {:.2e}", num / den);
        gpu.free(x).unwrap();
    }
}

fn part_c(gpu: &Gpu, s: &Stream, l: &MoeLayer, sc: &MoeBScratch, x: &DeviceBuf, dir: &str) {
    println!();
    println!("## C. expert stage (gate/up + down, ks as production) with trace routing, layer 0 resident; {} steps per B",
             STEPS);
    println!("B  | unique/step | th=0 (f16) ms | th=2 ms | th=4 (production) ms | th=8 ms | th=64 (f32) ms | shared ms (gemm_b) | th=4 + shared ms");
    for &b in &[8usize, 16, 24, 32] {
        let ids = read_ids(dir, b, 0);
        let mut t: [Vec<f32>; 5] = Default::default();
        let mut uniq = Vec::new();
        for step in 0..STEPS {
            let ids_t = &ids[step * b * 8..(step + 1) * b * 8];
            let grid = moe_b::bench_route(gpu, l, sc, ids_t, s).unwrap();
            uniq.push(grid as f32);
            for (i, th) in [0u32, 2, 4, 8, 64].into_iter().enumerate() {
                t[i].push(time_calls(gpu, s, || moe_b::bench_stage(gpu, l, sc, x.ptr, b, th, grid, s).unwrap()));
            }
        }
        let sh = time_calls(gpu, s, || moe_b::bench_shared(gpu, l, sc, x.ptr, b, false, s).unwrap());
        let m: Vec<f32> = t.into_iter().map(median).collect();
        let mu = median(uniq);
        println!("{b:2} | {mu:11.1} | {:13.4} | {:7.4} | {:20.4} | {:8.4} | {:14.4} | {sh:18.4} | {:.4}",
                 m[0], m[1], m[2], m[3], m[4], m[2] + sh);
    }
}

const STEPS: usize = 32;

/// FNV-1a over the bit patterns of the routed expert outputs (pairs x n_embd) for fixed routing: equal hashes mean
/// bitwise equal outputs across builds.
fn part_d(gpu: &Gpu, s: &Stream, l: &MoeLayer, sc: &MoeBScratch, x: &DeviceBuf, dir: &str) {
    println!("## D. bitwise hash of routed expert outputs (sc.dn, pairs x n_embd), trace routing step 0 and 1, layer 0");
    for &b in &[8usize, 16, 24, 32] {
        let ids = read_ids(dir, b, 0);
        for step in 0..2 {
            let ids_t = &ids[step * b * 8..(step + 1) * b * 8];
            let grid = moe_b::bench_route(gpu, l, sc, ids_t, s).unwrap();
            for th in [0u32, 4, 64] {
                moe_b::bench_stage(gpu, l, sc, x.ptr, b, th, grid, s).unwrap();
                let v = moe_b::bench_dn(gpu, sc, b * 8 * D, s).unwrap();
                let mut h: u64 = 0xcbf29ce484222325;
                for f in &v {
                    for byte in f.to_bits().to_le_bytes() {
                        h ^= byte as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                }
                println!("B={b:2} step={step} th={th:2} fnv1a={h:016x}");
            }
        }
    }
}

fn main() {
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let dir = std::env::var("MOE_G3_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/moe_g3".into());
    let l = MoeLayer::load(&gpu, &mut g, 0, &hp).expect("layer 0");
    let sc = MoeBScratch::new(&gpu, &l, MAXB).unwrap();
    let x = gpu.alloc(MAXB * D * 4).unwrap();
    upload(&gpu, &x, &lcg_vec(MAXB * D, 4242));
    if std::env::var("MOE_G3_ONLY").as_deref() == Ok("hash") {
        part_d(&gpu, &s, &l, &sc, &x, &dir);
        return;
    }
    part_a(&gpu, &s, &l, &sc, &x);
    part_b(&gpu, &s, &l, &sc);
    part_c(&gpu, &s, &l, &sc, &x, &dir);
    part_d(&gpu, &s, &l, &sc, &x, &dir);
}
