//! Per-stage bandwidth of the batched MoE (`moe_b`) for B = 1, 4, 8, 16, 32, 64 on layer 0 and layer 38 (both resident
//! copies). CUDA events, median of 20 calls after one warm-up; each call uses fresh random inputs (so routing differs
//! per call). Reports per-stage ms, unique experts, bytes per touched expert and the expert GB/s (bytes of the experts
//! actually touched / stage time), for the default split (th = 4: f32 GEMV for <= 4 pairs per expert, mma above) and
//! for th = 0 (mma for every expert, to see the large-token path alone).
//!
//! Env: ENGRAMMER_GGUF_DIR. Optional: MB_DUMP=<file> writes the layer-0 outputs for B = 8 (seed fixed) as f32 LE;
//! MB_CMP=<file> compares the same outputs against such a dump (max |a - b| / max |b|).
//! Run: flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example moe_b_bw
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::moe::MoeLayer;
use engrammer_gpu::moe_b::{self, MoeBScratch};
use engrammer_model::hparams::Hparams;

const D: usize = 2048;
const MAXB: usize = 64;
const BS: [usize; 6] = [1, 4, 8, 16, 32, 64];
const ITERS: usize = 21; // first call is the warm-up
const NU: usize = 8;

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

fn upload_into(gpu: &Gpu, dst: &DeviceBuf, host: &[f32]) {
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&bytes);
    let s = gpu.stream().unwrap();
    gpu.h2d_async(dst.ptr, pin.as_slice().as_ptr(), bytes.len(), &s).unwrap();
    s.sync().unwrap();
}

fn download_f32(gpu: &Gpu, src: u64, n: usize, s: &Stream) -> Vec<f32> {
    let mut host = vec![0u8; n * 4];
    gpu.d2h_async(host.as_mut_ptr(), src, n * 4, s).unwrap();
    s.sync().unwrap();
    host.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

struct Timing {
    total: f32,
    /// (stage name, median ms) in call order
    stages: Vec<(&'static str, f32)>,
    uniq_mean: f32,
}

#[allow(clippy::too_many_arguments)]
fn time_moe_b(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, dx: &DeviceBuf, dout: &DeviceBuf, b: usize, th: u32, s: &Stream,
              seed: u32) -> Timing {
    let evs: Vec<Event> = (0..16).map(|_| Event::new().unwrap()).collect();
    let mut totals = Vec::new();
    let mut stage_t: Vec<Vec<f32>> = Vec::new();
    let mut names: Vec<&'static str> = Vec::new();
    let mut uniq_sum = 0u64;
    for it in 0..ITERS {
        let host = lcg_vec(b * D, seed.wrapping_add(it as u32 * 7919));
        upload_into(gpu, dx, &host);
        names.clear();
        let mut k = 0usize;
        evs[0].record(s).unwrap();
        {
            let mut mark = |name: &'static str| {
                names.push(name);
                k += 1;
                evs[k].record(s).unwrap();
            };
            moe_b::forward_marked(gpu, l, sc, None, dx.ptr, dout.ptr, b, th, s, &mut mark).unwrap();
        }
        evs[k + 1].record(s).unwrap();
        evs[k + 1].synchronize().unwrap();
        if it == 0 {
            continue;
        }
        totals.push(evs[k + 1].elapsed_ms(&evs[0]).unwrap());
        if stage_t.is_empty() {
            stage_t = names.iter().map(|_| Vec::new()).collect();
        }
        for i in 0..names.len() {
            stage_t[i].push(evs[i + 1].elapsed_ms(&evs[i]).unwrap());
        }
        uniq_sum += moe_b::unique_experts(gpu, sc, s).unwrap() as u64;
    }
    Timing {
        total: median(totals),
        stages: names.iter().zip(stage_t).map(|(&n, v)| (n, median(v))).collect(),
        uniq_mean: uniq_sum as f32 / (ITERS - 1) as f32,
    }
}

/// Bytes of one expert (gate + up + down) and of its gate+up and down parts.
fn expert_bytes(l: &MoeLayer) -> (f64, f64, f64) {
    let (d, ff) = (l.n_embd, l.n_ff);
    let gu = (ff * l.gate_kind.row_bytes(d) + ff * l.up_kind.row_bytes(d)) as f64;
    let dn = (d * l.down_kind.row_bytes(ff)) as f64;
    (gu, dn, gu + dn)
}

fn report(gpu: &Gpu, l: &MoeLayer, name: &str, sc: &MoeBScratch, dx: &DeviceBuf, dout: &DeviceBuf, s: &Stream) {
    let (gu_b, dn_b, _) = expert_bytes(l);
    println!("## {name}: gate {:?} up {:?} down {:?}, d={D} ff={}, bytes per expert: gate+up {:.0}, down {:.0}, total {:.0}",
             l.gate_kind, l.up_kind, l.down_kind, l.n_ff, gu_b, dn_b, gu_b + dn_b);
    for &th in &[64u32, 4u32, 0u32] {
        println!("th = {th} ({}), median of {} calls, times in ms; GB/s = unique experts x bytes / stage time",
                 match th { 64 => "f32 GEMV for every expert", 4 => "f32 GEMV for <= 4 pairs per expert, mma above", _ => "mma for every expert" }, ITERS - 1);
        println!("   B | total | router | top8 | group | ptab | shared | gate_up | down | combine | uniq | gu GB/s | dn GB/s | expert GB/s | gu TFLOP/s");
        for &b in &BS {
            let t = time_moe_b(gpu, l, sc, dx, dout, b, th, s, 5000 + b as u32);
            let get = |n: &str| t.stages.iter().find(|(x, _)| *x == n).map(|(_, v)| *v).unwrap_or(0.0);
            let (gu, dn) = (get("gate_up"), get("down"));
            let u = t.uniq_mean as f64;
            let gb = |bytes: f64, ms: f32| bytes / (ms as f64 * 1e-3) / 1e9;
            let gu_gbs = gb(u * gu_b, gu);
            let dn_gbs = gb(u * dn_b, dn);
            let exp_gbs = gb(u * (gu_b + dn_b), gu + dn);
            // gate+up: 2 matrices, 2 flops per MAC, pairs = b * 8 each with a full row dot over d
            let flops = 2.0 * (b * NU) as f64 * 2.0 * l.n_ff as f64 * D as f64;
            let tf = flops / (gu as f64 * 1e-3) / 1e12;
            println!("{b:4} | {:5.3} | {:6.3} | {:4.3} | {:5.3} | {:4.3} | {:6.3} | {:7.3} | {:4.3} | {:7.3} | {:4.1} | {:7.1} | {:7.1} | {:11.1} | {:10.2}",
                     t.total, get("router"), get("top8"), get("group"), get("ptab"), get("shared"), gu, dn,
                     get("combine"), t.uniq_mean, gu_gbs, dn_gbs, exp_gbs, tf);
        }
    }
}

fn main() {
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let dx = gpu.alloc(MAXB * D * 4).unwrap();
    let dout = gpu.alloc(MAXB * D * 4).unwrap();
    if std::env::var("MB_PROF").is_ok() {
        // profiling only: layer 0, B = 8, default split, one timed series (for ncu --launch-skip / --launch-count)
        let l = MoeLayer::load(&gpu, &mut g, 0, &hp).expect("load layer");
        let sc = MoeBScratch::new(&gpu, &l, MAXB).unwrap();
        let t = time_moe_b(&gpu, &l, &sc, &dx, &dout, 8, 4, &s, 9000);
        println!("profile run: total {:.3} ms", t.total);
        return;
    }
    for (layer, name) in [(0usize, "layer 0 (resident)"), (38usize, "layer 38 (resident copy)")] {
        let l = MoeLayer::load(&gpu, &mut g, layer, &hp).expect("load layer");
        let sc = MoeBScratch::new(&gpu, &l, MAXB).unwrap();
        report(&gpu, &l, name, &sc, &dx, &dout, &s);
        if layer == 0 {
            if let Ok(path) = std::env::var("MB_DUMP") {
                let b = 8;
                let host = lcg_vec(b * D, 777);
                upload_into(&gpu, &dx, &host);
                moe_b::forward(&gpu, &l, &sc, dx.ptr, dout.ptr, b, 4, &s).unwrap();
                let v = download_f32(&gpu, dout.ptr, b * D, &s);
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(&path, bytes).unwrap();
                println!("dumped {} outputs to {path}", v.len());
            }
            if let Ok(path) = std::env::var("MB_CMP") {
                let b = 8;
                let host = lcg_vec(b * D, 777);
                upload_into(&gpu, &dx, &host);
                let refb = std::fs::read(&path).unwrap();
                let r: Vec<f32> = refb.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                for th in [4u32, 64, 0] {
                    moe_b::forward(&gpu, &l, &sc, dx.ptr, dout.ptr, b, th, &s).unwrap();
                    let v = download_f32(&gpu, dout.ptr, b * D, &s);
                    let scale = r.iter().fold(0f32, |m, x| m.max(x.abs())) as f64;
                    let err = v.iter().zip(&r).fold(0f64, |m, (x, y)| m.max(((x - y) as f64).abs())) / scale;
                    println!("compare vs dump (B = 8, layer 0, th = {th}): max rel err {err:.3e}");
                }
            }
        }
        l.free(&gpu).unwrap();
        sc.free(&gpu).unwrap();
    }
}
