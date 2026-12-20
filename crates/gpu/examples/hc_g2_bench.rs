//! Benchmark of the batched hyper-connection stage (hc_mix attn, hc_combine, hc_mix ffn, hc_head) on real blk.0 weights.
//! Run through the GPU lock: flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example hc_g2_bench
//! Timing: CUDA events around each call on one stream, median of 20 samples (after 3 warm-up calls). Per sample one call
//! (or one layer chain) is enqueued between the two events and the stream is synchronised. Launch counts are the
//! host-side launches of one call (stats::snapshot). Bytes are the analytic ideal traffic: every weight read once per
//! call, and the residual / intermediates read or written once; `cur` bytes add the weight re-reads of the per-row GEMV
//! path (one full weight pass per token), which is what the current code does. Values in the residual are random.
//! Env ENGRAMMER_GGUF_DIR overrides the model directory. Prints one line per (B, stage).
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{stats, Arg, Event, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::gemv::WKind;
use engrammer_gpu::hc::{hc_combine, hc_combine_mix, hc_combine_mix_unfused, hc_head, hc_head_unfused, hc_mix, hc_mix_unfused, load_head,
                        load_mix, HcScratch, HcWeights};
use engrammer_model::hparams::Hparams;
use engrammer_model::hyperconnection::HcConfig;

const RUNS: usize = 20;
const WARM: usize = 3;
const BATCHES: [usize; 4] = [1, 8, 24, 32];

struct Lcg(u32);
impl Lcg {
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
                (self.0 >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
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

/// Median over RUNS samples of the event time of one call of `f` (ms).
fn median_ms(s: &Stream, mut f: impl FnMut()) -> f32 {
    let (a, b) = (Event::new().unwrap(), Event::new().unwrap());
    for _ in 0..WARM {
        f();
    }
    s.sync().unwrap();
    let mut v: Vec<f32> = (0..RUNS)
        .map(|_| {
            a.record(s).unwrap();
            f();
            b.record(s).unwrap();
            b.synchronize().unwrap();
            b.elapsed_ms(&a).unwrap()
        })
        .collect();
    v.sort_by(|x, y| x.partial_cmp(y).unwrap());
    v[RUNS / 2]
}

/// Host time to enqueue one call of `f` (ms, mean of RUNS calls, stream drained before and after). When this is close to
/// the event time, the stage is bound by host-side launch overhead, not by the GPU.
fn enqueue_ms(s: &Stream, mut f: impl FnMut()) -> f32 {
    s.sync().unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..RUNS {
        f();
    }
    let ms = t0.elapsed().as_secs_f32() * 1e3 / RUNS as f32;
    s.sync().unwrap();
    ms
}

/// Host-side launches of one call of `f`.
fn launches(mut f: impl FnMut()) -> u64 {
    let before = stats::snapshot().launches;
    f();
    stats::snapshot().launches - before
}

fn wbytes(kind: WKind, rows: usize, k: usize) -> f64 {
    (rows * kind.row_bytes(k)) as f64
}

fn model_dir() -> PathBuf {
    std::env::var_os("ENGRAMMER_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
    })
}

fn main() {
    let d = model_dir();
    let parts = [d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")];
    let mut g = GgufFile::open(&parts).expect("open GGUF");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let cfg = HcConfig::from_hparams(&hp);
    let (n, hc, dim, lr) = (cfg.n_embd, cfg.hc, cfg.dim(), cfg.low_rank);

    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let attn: HcWeights = load_mix(&gpu, &mut g, &cfg, "blk.0.hc_attn").expect("attn weights");
    let ffn: HcWeights = load_mix(&gpu, &mut g, &cfg, "blk.0.hc_ffn").expect("ffn weights");
    let head: HcWeights = load_head(&gpu, &mut g, &cfg).expect("head weights");
    println!("config: n_embd={n} hc={hc} dim={dim} low_rank={lr}");
    println!("kinds: hc_attn down {:?} ({} rows) up {:?}; hc_ffn down {:?} up {:?}; head down {:?} up {:?}",
             attn.down_kind, attn.down_rows, attn.up_kind, ffn.down_kind, ffn.up_kind, head.down_kind, head.up_kind);

    let max_t = *BATCHES.iter().max().unwrap();
    let scratch = HcScratch::new(&gpu, &cfg, max_t).unwrap();
    let mut rng = Lcg(12345);
    let dev = |v: Vec<f32>| upload(&gpu, &s, &v);
    let x = dev(rng.vec(max_t * dim));
    let x2 = dev(rng.vec(max_t * dim));
    let blk = dev(rng.vec(max_t * n));
    let inj = dev(rng.vec(max_t * hc));
    let mixed = gpu.alloc(max_t * n * 4).unwrap();
    let inject = gpu.alloc(max_t * hc * 4).unwrap();
    let out = gpu.alloc(max_t * dim * 4).unwrap();
    let head_out = gpu.alloc(max_t * n * 4).unwrap();

    let mix_bytes = |w: &HcWeights, b: usize, per_row: bool| -> f64 {
        let (dn, up) = (wbytes(w.down_kind, w.down_rows, dim), wbytes(w.up_kind, dim, lr));
        let reps = if per_row { b as f64 } else { 1.0 };
        // x read, xn write + read, li write, lo write + read, gate write + read, mixed write, inject write
        let act = (b * dim * 4) as f64 * 5.0 + (b * (lr + hc) * 4) as f64 * 2.0 + (b * lr * 4) as f64 * 2.0
            + (b * n * 4) as f64 + (b * hc * 4) as f64;
        dn * reps + up * reps + act + (dim * 4) as f64
    };
    let combine_bytes = |b: usize| -> f64 { ((b * dim * 4) * 3 + b * n * 4 + b * hc * 4) as f64 };
    let head_bytes = |b: usize| -> f64 { wbytes(head.down_kind, head.down_rows, dim) + wbytes(head.up_kind, dim, lr) + (b * dim * 4 * 3 + b * n * 4) as f64 };
    let head_bytes_perrow = |b: usize| -> f64 { (wbytes(head.down_kind, head.down_rows, dim) + wbytes(head.up_kind, dim, lr)) * b as f64 };

    println!("# B path stage launches ms_median host_enqueue_ms GB/s(ideal) bytes_ideal_MB bytes_perrow_MB");
    for &b in &BATCHES {
        let gbs = |bytes: f64, ms: f32| bytes / (ms as f64 * 1e-3) / 1e9;
        // mix (norm + down + up), unfused (before) and fused (after)
        for (path, fused) in [("unfused", true), ("fused", false)] {
            let mix = |w: &HcWeights, xin: CUdeviceptr| {
                if fused {
                    hc_mix_unfused(&gpu, &cfg, w, &scratch, b, xin, mixed.ptr, inject.ptr, &s).unwrap()
                } else {
                    hc_mix(&gpu, &cfg, w, &scratch, b, xin, mixed.ptr, inject.ptr, &s).unwrap()
                }
            };
            for (name, w) in [("mix_attn", &attn), ("mix_ffn", &ffn)] {
                let l = launches(|| mix(w, x.ptr));
                let t = median_ms(&s, || mix(w, x.ptr));
                let h = enqueue_ms(&s, || mix(w, x.ptr));
                let (ib, pb) = (mix_bytes(w, b, false), mix_bytes(w, b, true));
                println!("B={b:<3} {path:<8} {name:<9} {l:>4} {t:.4} {h:.4} {:.1} {:.2} {:.2}", gbs(ib, t), ib / 1e6, pb / 1e6);
            }
        }
        // combine (unchanged) and head, before and after
        let l = launches(|| hc_combine(&gpu, &cfg, b, x.ptr, blk.ptr, inj.ptr, out.ptr, &s).unwrap());
        let t = median_ms(&s, || hc_combine(&gpu, &cfg, b, x.ptr, blk.ptr, inj.ptr, out.ptr, &s).unwrap());
        let h = enqueue_ms(&s, || hc_combine(&gpu, &cfg, b, x.ptr, blk.ptr, inj.ptr, out.ptr, &s).unwrap());
        let cb = combine_bytes(b);
        println!("B={b:<3} both     combine   {l:>4} {t:.4} {h:.4} {:.1} {:.2} {:.2}", gbs(cb, t), cb / 1e6, cb / 1e6);
        let mut head_t = [0f32; 2];
        let mut head_l = [0u64; 2];
        for (pi, (path, fused)) in [("unfused", true), ("fused", false)].into_iter().enumerate() {
            let head = |xin: CUdeviceptr| {
                if fused {
                    hc_head_unfused(&gpu, &cfg, &head, &scratch, b, xin, head_out.ptr, &s).unwrap()
                } else {
                    hc_head(&gpu, &cfg, &head, &scratch, b, xin, head_out.ptr, &s).unwrap()
                }
            };
            let l = launches(|| head(x2.ptr));
            let t = median_ms(&s, || head(x2.ptr));
            let h = enqueue_ms(&s, || head(x2.ptr));
            let hb = head_bytes(b);
            let hp = head_bytes_perrow(b);
            head_t[pi] = t;
            head_l[pi] = l;
            println!("B={b:<3} {path:<8} head      {l:>4} {t:.4} {h:.4} {:.1} {:.2} {:.2}", gbs(hb, t), hb / 1e6, hp / 1e6);
        }
        // one layer of the stage chain: (combine, mix ffn) and (combine, mix attn of the next layer) with the MoE and
        // attention outputs as the random `blk` buffer. Before: combine + mix separately. After: hc_combine_mix.
        for (pi, (path, fused)) in [("unfused", true), ("fused", false)].into_iter().enumerate() {
            let chain = || {
                if fused {
                    hc_combine_mix_unfused(&gpu, &cfg, &ffn, &scratch, b, x.ptr, blk.ptr, inj.ptr, out.ptr, mixed.ptr, &s).unwrap();
                    hc_combine_mix_unfused(&gpu, &cfg, &attn, &scratch, b, out.ptr, blk.ptr, inj.ptr, x.ptr, mixed.ptr, &s).unwrap();
                } else {
                    hc_combine_mix(&gpu, &cfg, &ffn, &scratch, b, x.ptr, blk.ptr, inj.ptr, out.ptr, mixed.ptr, &s).unwrap();
                    hc_combine_mix(&gpu, &cfg, &attn, &scratch, b, out.ptr, blk.ptr, inj.ptr, x.ptr, mixed.ptr, &s).unwrap();
                }
            };
            let l = launches(chain);
            let t = median_ms(&s, chain);
            let h = enqueue_ms(&s, chain);
            println!("B={b:<3} {path:<8} layer     {l:>4} {t:.4} {h:.4}  (2 x combine+mix)");
            let step = 40.0 * t as f64 + head_t[pi] as f64;
            println!("B={b:<3} {path:<8} step40    {:>4} {step:.3}  (40 x layer + head, ms)", 40 * l + head_l[pi]);
        }
    }

    // down projection alone (weights of hc_attn): gemm_b path and split-K variants, to see what the fused mix spends
    println!("# down GEMM alone, rows={} k={dim} Q8_0: path ks ms_median", attn.down_rows);
    let xs = dev(rng.vec(max_t * dim));
    let ys = gpu.alloc(max_t * attn.down_rows * 4).unwrap();
    for &b in &BATCHES {
        let mut cfgs: Vec<(String, engrammer_gpu::gemm_b::Path, usize)> = Vec::new();
        for path in [engrammer_gpu::gemm_b::Path::Mma] {
            for ks in [1usize, 8, 16, 32] {
                cfgs.push((format!("{path:?}"), path, ks));
            }
        }
        for (name, path, ks) in cfgs {
            let sb = engrammer_gpu::gemm_b::split_scratch_bytes(attn.down_rows, b, ks);
            let sc = gpu.alloc(sb.max(4)).unwrap();
            let run = || {
                engrammer_gpu::gemm_b::gemm_b_split(&gpu, path, WKind::Q8_0, attn.down.ptr(), xs.ptr, ys.ptr, sc.ptr,
                    attn.down_rows, dim, b, ks, &s)
            };
            if run().is_err() {
                println!("B={b:<3} {name:<6} {ks:>2}  unsupported");
                gpu.free(sc).unwrap();
                continue;
            }
            let t = median_ms(&s, || { run().unwrap(); });
            println!("B={b:<3} {name:<6} {ks:>2}  {t:.4}");
            gpu.free(sc).unwrap();
        }
    }
    gpu.free(xs).unwrap();
    gpu.free(ys).unwrap();

    // the fused kernels alone (same launch shapes as hc_mix / hc_combine_mix)
    println!("# kernels alone (attn weights): name B ms_median");
    let li = dev(rng.vec(max_t * attn.down_rows));
    let xn_buf = gpu.alloc(max_t * dim * 4).unwrap();
    for &b in &BATCHES {
        let t_norm = median_ms(&s, || gpu.launch("hc", "hc_rms_norm", [hc as u32, b as u32, 1], [256, 1, 1], 0, &s,
            &[Arg::Ptr(x.ptr), Arg::Ptr(attn.norm.ptr()), Arg::Ptr(xn_buf.ptr), Arg::I32(n as i32), Arg::I32(hc as i32),
              Arg::F32(cfg.eps)]).unwrap());
        let t_cn = median_ms(&s, || gpu.launch("hc", "hc_combine_norm", [hc as u32, b as u32, 1], [256, 1, 1], 0, &s,
            &[Arg::Ptr(x.ptr), Arg::Ptr(blk.ptr), Arg::Ptr(inj.ptr), Arg::Ptr(out.ptr), Arg::Ptr(attn.norm.ptr()),
              Arg::Ptr(xn_buf.ptr), Arg::I32(n as i32), Arg::I32(hc as i32), Arg::F32(cfg.eps)]).unwrap());
        let shared = 0usize;
        let t_up = median_ms(&s, || gpu.launch("hc", "hc_up_gate_q8", [(n / 8) as u32, 1, 1], [256, 1, 1], shared as u32, &s,
            &[Arg::Ptr(li.ptr), Arg::I32(attn.down_rows as i32), Arg::Ptr(xn_buf.ptr), Arg::Ptr(attn.up.ptr()),
              Arg::Ptr(mixed.ptr), Arg::Ptr(inject.ptr), Arg::I32(b as i32), Arg::I32(n as i32), Arg::I32(hc as i32),
              Arg::I32(lr as i32), Arg::I32(1)]).unwrap());
        let t_up_nd = median_ms(&s, || gpu.launch("hc", "hc_up_gate_q8", [(n / 8) as u32, 1, 1], [256, 1, 1], shared as u32, &s,
            &[Arg::Ptr(li.ptr), Arg::I32(attn.down_rows as i32), Arg::Ptr(xn_buf.ptr), Arg::Ptr(attn.up.ptr()),
              Arg::Ptr(mixed.ptr), Arg::Ptr(0), Arg::I32(b as i32), Arg::I32(n as i32), Arg::I32(hc as i32),
              Arg::I32(lr as i32), Arg::I32(0)]).unwrap());
        println!("kernel hc_rms_norm       B={b:<3} {t_norm:.4}");
        println!("kernel hc_combine_norm   B={b:<3} {t_cn:.4}");
        println!("kernel hc_up_gate_q8     B={b:<3} {t_up:.4} (with inject)  {t_up_nd:.4} (no inject)");
    }
    gpu.free(li).unwrap();
    gpu.free(xn_buf).unwrap();

    for b in [x, x2, blk, inj, mixed, inject, out, head_out] {
        gpu.free(b).unwrap();
    }
    scratch.free(&gpu).unwrap();
    attn.free(&gpu).unwrap();
    ffn.free(&gpu).unwrap();
    head.free(&gpu).unwrap();
}
