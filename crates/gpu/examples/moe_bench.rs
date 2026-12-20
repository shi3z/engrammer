//! Timing of the routed MoE block: per-pair kernel (`moe_forward`) vs grouped tensor-core kernel
//! (`moe_forward_grouped`), CUDA events, for T = 1, 2, 4, 8, 16, 32 on layer 0 and on the first layer whose
//! ffn_down_exps is Q6_K. Run under the GPU lock. Env: ENGRAMMER_GGUF_DIR, MOE_BENCH_ITERS (default 50).
//! Bytes: per-pair reads every (token, slot) pair's expert; grouped reads each distinct expert once.
use std::collections::BTreeSet;
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Event, Gpu};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::{GgmlType, GgufFile};
use engrammer_gpu::moe::{moe_forward, moe_forward_grouped, MoeLayer, MoeScratch};
use engrammer_model::hparams::Hparams;

const D: usize = 2048;
const NU: usize = 8;
const TS: [usize; 6] = [1, 2, 4, 8, 16, 32];

fn gguf_paths() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"]
        .iter()
        .map(|f| PathBuf::from(&dir).join(f))
        .collect()
}

fn lcg_bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .flat_map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (((s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0)).to_le_bytes()
        })
        .collect()
}

fn scratch_bytes(sc: &MoeScratch) -> usize {
    [&sc.logits, &sc.ids, &sc.wts, &sc.gate, &sc.up, &sc.hid, &sc.down, &sc.sh_gate, &sc.sh_up, &sc.sh_hid, &sc.sh_out,
     &sc.sh_logit, &sc.xh, &sc.xs, &sc.hq, &sc.hs, &sc.counts, &sc.offs, &sc.list]
        .iter()
        .map(|b: &&DeviceBuf| b.bytes)
        .sum()
}

fn bench_layer(gpu: &Gpu, g: &mut GgufFile, hp: &Hparams, layer_idx: usize, sc_max: usize, iters: usize) {
    let layer = MoeLayer::load(gpu, g, layer_idx, hp).expect("load MoE layer");
    let sc = MoeScratch::new(gpu, &layer, sc_max).expect("scratch");
    let s = gpu.stream().unwrap();
    let (ev0, ev1) = (Event::new().unwrap(), Event::new().unwrap());
    let per_expert = layer.expert_bytes_per_pair();
    println!(
        "\nlayer {layer_idx}: gate {:?} up {:?} down {:?}; expert bytes per expert {:.2} MB; scratch {:.2} MB",
        layer.gate_kind, layer.up_kind, layer.down_kind, per_expert as f64 / 1e6, scratch_bytes(&sc) as f64 / 1e6
    );
    println!("{:>3} {:>8} {:>12} {:>12} {:>9} {:>12} {:>12} {:>9}", "T", "experts", "pair ms", "pair GB/s",
             "pair MB", "grp ms", "grp GB/s", "grp MB");
    for &t in &TS {
        let bytes: Vec<u8> = lcg_bytes(t * D, 4242 + t as u32);
        let dx = gpu.alloc(bytes.len()).unwrap();
        let mut pin = gpu.pinned(bytes.len()).unwrap();
        pin.as_mut_slice().copy_from_slice(&bytes);
        gpu.h2d_async(dx.ptr, pin.as_slice().as_ptr(), bytes.len(), &s).unwrap();
        s.sync().unwrap();
        let dout = gpu.alloc(t * D * 4).unwrap();

        let mut time = |f: &dyn Fn() -> Result<(), String>| -> f32 {
            for _ in 0..5 {
                f().unwrap();
            }
            s.sync().unwrap();
            ev0.record(&s).unwrap();
            for _ in 0..iters {
                f().unwrap();
            }
            ev1.record(&s).unwrap();
            ev1.synchronize().unwrap();
            ev1.elapsed_ms(&ev0).unwrap() / iters as f32
        };
        let pair_ms = time(&|| moe_forward(gpu, &layer, &sc, dx.ptr, dout.ptr, t, &s));
        // ids are the same for both kernels (same router); read them after the pair run
        let mut host = vec![0u8; sc.ids.bytes];
        gpu.d2h_async(host.as_mut_ptr(), sc.ids.ptr, t * NU * 4, &s).unwrap();
        s.sync().unwrap();
        let ids: Vec<i32> = host[..t * NU * 4].chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        let distinct: BTreeSet<i32> = ids.iter().copied().collect();
        let grp_ms = time(&|| moe_forward_grouped(gpu, &layer, &sc, dx.ptr, dout.ptr, t, &s));

        let pair_mb = (t * NU * per_expert) as f64 / 1e6;
        let grp_mb = (distinct.len() * per_expert) as f64 / 1e6;
        println!(
            "{t:>3} {:>8} {pair_ms:>12.4} {:>12.1} {pair_mb:>9.1} {grp_ms:>12.4} {:>12.1} {grp_mb:>9.1}",
            distinct.len(),
            pair_mb / 1e3 / (pair_ms as f64 * 1e-3),
            grp_mb / 1e3 / (grp_ms as f64 * 1e-3),
        );
        gpu.free(dx).unwrap();
        gpu.free(dout).unwrap();
    }
    layer.free(gpu).unwrap();
    sc.free(gpu).unwrap();
}

fn main() {
    let iters: usize = std::env::var("MOE_BENCH_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(50);
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let q6_layer = (0..hp.n_layer)
        .find(|i| g.tensors.get(&format!("blk.{i}.ffn_down_exps.weight")).map_or(false, |t| t.ty == GgmlType::Q6K))
        .expect("no layer with Q6_K ffn_down_exps");
    let gpu = Gpu::open(0).expect("open GPU");
    println!("ideal memory bandwidth reference: RTX 3090 936 GB/s; iterations per timing: {iters}");
    bench_layer(&gpu, &mut g, &hp, 0, 64, iters);
    bench_layer(&gpu, &mut g, &hp, q6_layer, 64, iters);
}
