//! Decode-step measurements for the CUDA-graph and fusion work.
//!   1. micro: each fused kernel sequence against the unfused one, GPU time from CUDA events and CPU enqueue time.
//!   2. model: per-token host work of `GpuModel::forward` (embedding row lookup on the CPU, wall time per token,
//!      launches per token). For the GPU-side split (kernel busy, gaps, launch API time) run this example under nsys:
//!        flock $CLAUDE_JOB_DIR/tmp/gpu.lock nsys profile --trace=cuda -o <out>/graph_bench target/release/examples/graph_bench model
//!      and read the cuda_api / kernel tables of the report.
//! Usage: graph_bench [micro|model|all] [decode_steps]. Env `ENGRAMMER_GGUF_DIR` overrides the model directory.
use std::path::PathBuf;
use std::time::Instant;

use engrammer_backend_cuda::runtime::{stats, Arg, Event, Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::forward::{GpuModel, Limits};
use engrammer_gpu::gemv::{gemv, WKind};
use engrammer_gpu::graph::{hc_combine_rms_norm, moe_combine_gate, moe_route};
use engrammer_model::hparams::Hparams;
use engrammer_model::weights::Weights;

const ITERS: usize = 300;

fn buf(gpu: &Gpu, s: &Stream, bytes: usize) -> DeviceBuf {
    let b = gpu.alloc(bytes).unwrap();
    gpu.memset_async(b.ptr, 0, bytes, s).unwrap();
    b
}

/// Times `ITERS` runs of `f` (each enqueues a sequence on `s`): GPU time per run from events, CPU enqueue time per run.
fn time_seq(s: &Stream, mut f: impl FnMut(&Stream)) -> (f64, f64) {
    for _ in 0..10 {
        f(s);
    }
    s.sync().unwrap();
    let (e0, e1) = (Event::new().unwrap(), Event::new().unwrap());
    e0.record(s).unwrap();
    let cpu0 = Instant::now();
    for _ in 0..ITERS {
        f(s);
    }
    let cpu_us = cpu0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
    e1.record(s).unwrap();
    e1.synchronize().unwrap();
    let gpu_us = e1.elapsed_ms(&e0).unwrap() as f64 * 1000.0 / ITERS as f64;
    (gpu_us, cpu_us)
}

fn micro(gpu: &Gpu) {
    let s = gpu.stream().unwrap();
    let buf = |gpu: &Gpu, bytes: usize| self::buf(gpu, &s, bytes);
    let (n, hc, experts, topk, t) = (2048usize, 4usize, 256usize, 8usize, 1usize);
    let f = 4usize;
    let x = buf(gpu, t * hc * n * f);
    let block = buf(gpu, t * n * f);
    let inject = buf(gpu, t * hc * f);
    let gamma = buf(gpu, hc * n * f);
    let out = buf(gpu, t * hc * n * f);
    let xn = buf(gpu, t * hc * n * f);
    let w_router = buf(gpu, experts * n * f);
    let logits = buf(gpu, t * experts * f);
    let logits2 = buf(gpu, t * experts * f);
    let counter = buf(gpu, 4);
    let ids = buf(gpu, t * topk * 4);
    let wts = buf(gpu, t * topk * f);
    let down = buf(gpu, t * topk * n * f);
    let sh = buf(gpu, t * n * f);
    let gate_w = buf(gpu, n * f);
    let sh_logit = buf(gpu, t * f);
    let fin = buf(gpu, t * n * f);

    // 1. hc_combine + hc_rms_norm (2 launches) vs fused (1)
    let unf = time_seq(&s, |s| {
        gpu.launch("hc", "hc_combine", [((t * hc * n) as u32).div_ceil(256), 1, 1], [256, 1, 1], 0, s,
                   &[Arg::Ptr(x.ptr), Arg::Ptr(block.ptr), Arg::Ptr(inject.ptr), Arg::Ptr(out.ptr),
                     Arg::I32(t as i32), Arg::I32(n as i32), Arg::I32(hc as i32)]).unwrap();
        gpu.launch("hc", "hc_rms_norm", [hc as u32, t as u32, 1], [256, 1, 1], 0, s,
                   &[Arg::Ptr(out.ptr), Arg::Ptr(gamma.ptr), Arg::Ptr(xn.ptr), Arg::I32(n as i32), Arg::I32(hc as i32),
                     Arg::F32(1e-6)]).unwrap();
    });
    let fus = time_seq(&s, |s| {
        hc_combine_rms_norm(gpu, n, hc, t, x.ptr, block.ptr, inject.ptr, out.ptr, gamma.ptr, xn.ptr, 1e-6, s).unwrap();
    });
    println!("combine+rms     unfused 2 launches: gpu {:7.2} us, cpu enqueue {:6.2} us | fused 1 launch: gpu {:7.2} us, cpu {:6.2} us",
             unf.0, unf.1, fus.0, fus.1);

    // 2. router gemv_f32 + moe_route_top8 (2 launches) vs fused (1)
    let unf = time_seq(&s, |s| {
        gemv(gpu, WKind::F32, w_router.ptr, xn.ptr, logits.ptr, experts, n, s).unwrap();
        gpu.launch("moe", "moe_route_top8", [t as u32, 1, 1], [experts as u32, 1, 1], 0, s,
                   &[Arg::Ptr(logits.ptr), Arg::Ptr(ids.ptr), Arg::Ptr(wts.ptr)]).unwrap();
    });
    let fus = time_seq(&s, |s| {
        moe_route(gpu, n, t, w_router.ptr, xn.ptr, logits2.ptr, counter.ptr, ids.ptr, wts.ptr, s).unwrap();
    });
    println!("router+top8     unfused 2 launches: gpu {:7.2} us, cpu enqueue {:6.2} us | fused 1 launch: gpu {:7.2} us, cpu {:6.2} us",
             unf.0, unf.1, fus.0, fus.1);

    // 3. shared gate gemv (F32, 1 row) + moe_combine (2 launches) vs moe_combine with the gate in-block (1)
    let unf = time_seq(&s, |s| {
        gemv(gpu, WKind::F32, gate_w.ptr, xn.ptr, sh_logit.ptr, 1, n, s).unwrap();
        gpu.launch("moe", "moe_combine", [t as u32, 1, 1], [256, 1, 1], 0, s,
                   &[Arg::Ptr(down.ptr), Arg::Ptr(wts.ptr), Arg::Ptr(sh.ptr), Arg::Ptr(sh_logit.ptr), Arg::Ptr(fin.ptr),
                     Arg::I32(n as i32), Arg::I32(topk as i32)]).unwrap();
    });
    let fus = time_seq(&s, |s| {
        moe_combine_gate(gpu, n, topk, t, down.ptr, wts.ptr, sh.ptr, gate_w.ptr, xn.ptr, fin.ptr, s).unwrap();
    });
    println!("shgate+combine  unfused 2 launches: gpu {:7.2} us, cpu enqueue {:6.2} us | fused 1 launch: gpu {:7.2} us, cpu {:6.2} us",
             unf.0, unf.1, fus.0, fus.1);
    println!("(micro timings: one token, 1 stream, {ITERS} iterations; gpu = events over the batch, includes launch gaps)");
}

fn model(shards: &[PathBuf], steps: usize) {
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 16, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(shards, 0, limits).expect("open gpu model");
    let hp = Hparams::from_gguf(&GgufFile::open(shards).unwrap()).unwrap();
    let mut seq = m.new_sequence().expect("sequence");
    let prompt: Vec<u32> = (0..16u32).map(|i| 1000 + i).collect();
    m.forward(&mut seq, &prompt).expect("prefill");
    let tok = 1000u32;
    // warm-up decode steps
    for _ in 0..5 {
        m.forward(&mut seq, &[tok]).unwrap();
    }

    // CPU work of the embedding lookup, timed on its own (same call as in GpuModel::run)
    let mut w = Weights::new(GgufFile::open(shards).unwrap());
    let t0 = Instant::now();
    for i in 0..steps {
        let row = w.row("token_embd.weight", (tok as usize + i) % hp.vocab).unwrap();
        std::hint::black_box(row);
    }
    let emb_us = t0.elapsed().as_secs_f64() * 1e6 / steps as f64;

    let before = stats::snapshot();
    let t1 = Instant::now();
    for _ in 0..steps {
        m.forward(&mut seq, &[tok]).unwrap();
    }
    let wall_ms = t1.elapsed().as_secs_f64() * 1e3 / steps as f64;
    let after = stats::snapshot();
    let n = steps as f64;
    println!("model decode: {:.2} ms/token wall over {steps} tokens", wall_ms);
    println!("per token: {:.1} kernel launches, {:.0} B H2D, {:.0} B D2H, {:.2} stream syncs",
             (after.launches - before.launches) as f64 / n, (after.h2d_bytes - before.h2d_bytes) as f64 / n,
             (after.d2h_bytes - before.d2h_bytes) as f64 / n, (after.syncs - before.syncs) as f64 / n);
    println!("CPU embedding row lookup (token_embd.weight, one row): {:.1} us per token", emb_us);
    let (free, total) = m.vram_free_total();
    println!("device free {:.2} GiB of {:.2} GiB", free as f64 / (1u64 << 30) as f64, total as f64 / (1u64 << 30) as f64);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).cloned().unwrap_or_else(|| "all".into());
    let steps: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    if mode == "micro" || mode == "all" {
        let gpu = Gpu::open(0).unwrap();
        micro(&gpu);
    }
    if mode == "model" || mode == "all" {
        let dir = std::env::var("ENGRAMMER_GGUF_DIR")
            .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
        let shards = vec![
            PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
            PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
        ];
        model(&shards, steps);
    }
}
