//! MoE decode cost of the mapped layers 37, 38, 39 (T = 1): zero-copy (`moe_forward`) against the device expert cache
//! (`moe_forward_cached`) with 64, 128 and 256 slots per layer. Per (sequence, layer): 256 consecutive decode steps.
//! ms per call = CUDA events over the whole run (no per-call sync); PCIe bytes per token = experts read from host
//! memory (zero-copy: 8 per call; cache: misses per call, each a full gate+up+down expert); hit rate = device counters;
//! fill time = fill kernel duration (events), measured in a separate pass with a sync per call; VRAM = cache pools.
//! The cached path is run both overlapped (shared expert queued during the fill) and serial (after the fill wait).
//! Inputs are SYNTHETIC (Gaussian hidden states scaled by a model norm weight, as in expert_pcie.rs): the routing and
//! hit rates describe these synthetic sequences, not real text. Env: ENGRAMMER_GGUF_DIR. Run under the GPU lock.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::expert_cache::{ExpertCache, LayerSpec};
use engrammer_gpu::moe::{moe_forward, moe_forward_cached, moe_forward_cached_serial, MoeLayer, MoeScratch};
use engrammer_model::hparams::Hparams;

const LAYERS: [usize; 3] = [37, 38, 39];
const SLOTS: [usize; 3] = [64, 128, 256];
const SEQ: usize = 256;
const NU: usize = 8;
const NE: usize = 256;

struct Lcg(u32);
impl Lcg {
    fn next_u(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 >> 8
    }
    fn unif(&mut self) -> f32 {
        (self.next_u() as f32 + 0.5) / (1u32 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        let (u1, u2) = (self.unif(), self.unif());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// `rho = 0`: iid unit-RMS Gaussians; `rho > 0`: AR(1) with that correlation; both scaled by `gamma`.
fn synth_sequence(d: usize, gamma: &[f32], rho: f32, seed: u32) -> Vec<f32> {
    let mut rng = Lcg(seed);
    let mut prev: Vec<f32> = (0..d).map(|_| rng.normal()).collect();
    let mut out = Vec::with_capacity(SEQ * d);
    for _ in 0..SEQ {
        let z: Vec<f32> = (0..d).map(|_| rng.normal()).collect();
        prev = prev.iter().zip(&z).map(|(p, n)| rho * p + (1.0 - rho * rho).sqrt() * n).collect();
        out.extend(prev.iter().zip(gamma).map(|(v, g)| v * g));
    }
    out
}

fn upload_f32(gpu: &Gpu, host: &[f32]) -> DeviceBuf {
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dev = gpu.alloc(bytes.len()).unwrap();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&bytes);
    let s = gpu.stream().unwrap();
    gpu.h2d_async(dev.ptr, pin.as_slice().as_ptr(), bytes.len(), &s).unwrap();
    s.sync().unwrap();
    dev
}

/// Runs `n` calls of `f(i)` queued back to back; returns the mean ms per call (events around the whole run).
fn time_loop<F: FnMut(usize) -> Result<(), String>>(s: &Stream, t0: &Event, t1: &Event, n: usize, mut f: F) -> f64 {
    s.sync().unwrap();
    t0.record(s).unwrap();
    for i in 0..n {
        f(i).unwrap();
    }
    t1.record(s).unwrap();
    t1.synchronize().unwrap();
    t1.elapsed_ms(t0).unwrap() as f64 / n as f64
}

struct Row {
    slots: usize,
    seq: &'static str,
    layer: usize,
    ms_overlap: f64,
    ms_serial: f64,
    hit: f64,
    misses_per_tok: f64,
    fill_ms: f64,
}

fn main() {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let paths = [format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")];
    let paths: Vec<PathBuf> = paths.iter().map(PathBuf::from).collect();
    let mut g = GgufFile::open(&paths).expect("open GGUF");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("GPU");
    let d = hp.n_embd;
    assert_eq!((hp.n_expert, hp.n_expert_used), (NE, NU));

    let layers: Vec<MoeLayer> = LAYERS.iter().map(|&l| MoeLayer::load_with(&gpu, &mut g, l, &hp, true).expect("mapped layer")).collect();
    let specs: Vec<LayerSpec> = layers.iter().map(LayerSpec::from_moe).collect();
    let eb: Vec<usize> = layers.iter().map(|l| l.expert_bytes_per_pair()).collect();
    for (li, l) in layers.iter().enumerate() {
        println!("layer {} kinds {:?}/{:?}/{:?}, bytes per expert {} ({:.3} MB)", LAYERS[li], l.gate_kind, l.up_kind,
                 l.down_kind, eb[li], eb[li] as f64 / 1e6);
    }
    let gamma = g.read_tensor_bytes("blk.38.post_attention_norm.weight").ok()
        .map(|b| b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>())
        .filter(|v| v.len() == d)
        .unwrap_or_else(|| vec![1.0; d]);

    let sc = MoeScratch::new(&gpu, &layers[0], 1).expect("scratch");
    let s = gpu.stream().unwrap();
    let (t0, t1) = (Event::new().unwrap(), Event::new().unwrap());
    let out = gpu.alloc(d * 4).unwrap();
    let seqs: [(&'static str, DeviceBuf); 2] = [
        ("iid", upload_f32(&gpu, &synth_sequence(d, &gamma, 0.0, 11))),
        ("ar0.9", upload_f32(&gpu, &synth_sequence(d, &gamma, 0.9, 12))),
    ];
    let step = (d * 4) as u64;

    // (i) zero-copy: warm-up, then SEQ steps per layer
    println!("\n(i) zero-copy (moe_forward), T = 1, {SEQ} steps per sequence and layer");
    let mut zc_ms = vec![[0f64; 2]; LAYERS.len()];
    for (si, (_, dx)) in seqs.iter().enumerate() {
        for (li, ml) in layers.iter().enumerate() {
            for i in 0..5 {
                moe_forward(&gpu, ml, &sc, dx.ptr + i as u64 * step, out.ptr, 1, &s).unwrap();
            }
            zc_ms[li][si] = time_loop(&s, &t0, &t1, SEQ, |i| moe_forward(&gpu, ml, &sc, dx.ptr + i as u64 * step, out.ptr, 1, &s));
        }
    }

    // (ii)-(iii) cache: fresh cache per (slots, sequence); layers run one after another (each layer starts cold)
    let mut rows: Vec<Row> = Vec::new();
    let mut vram: Vec<(usize, usize)> = Vec::new(); // (slots, bytes), one per slot count
    for &n in &SLOTS {
        for (name, dx) in seqs.iter() {
            // pass A: overlapped and serial timing, device counters
            for serial in [false, true] {
                let mut cache = ExpertCache::new(&gpu, &specs, NE, n, NU).expect("cache");
                if vram.last().map_or(true, |v| v.0 != n) {
                    vram.push((n, cache.vram_bytes()));
                }
                for (li, ml) in layers.iter().enumerate() {
                    cache.reset_counters(&gpu).unwrap();
                    let ms = time_loop(&s, &t0, &t1, SEQ, |i| {
                        let xi = dx.ptr + i as u64 * step;
                        if serial {
                            moe_forward_cached_serial(&gpu, ml, &sc, &mut cache, li, xi, out.ptr, 1, &s)
                        } else {
                            moe_forward_cached(&gpu, ml, &sc, &mut cache, li, xi, out.ptr, 1, &s)
                        }
                    });
                    let (h, m) = cache.counters(&gpu).unwrap();
                    if serial {
                        rows.iter_mut().find(|r| r.slots == n && r.seq == *name && r.layer == LAYERS[li]).unwrap().ms_serial = ms;
                    } else {
                        rows.push(Row { slots: n, seq: name, layer: LAYERS[li], ms_overlap: ms, ms_serial: 0.0,
                                        hit: h as f64 / (h + m) as f64, misses_per_tok: m as f64 / SEQ as f64, fill_ms: 0.0 });
                    }
                }
                cache.free(&gpu).unwrap();
            }
            // pass B: fill kernel duration, one sync per call (a fresh cache, the same steps)
            let mut cache = ExpertCache::new(&gpu, &specs, NE, n, NU).expect("cache");
            for (li, ml) in layers.iter().enumerate() {
                let mut fill_sum = 0f64;
                for i in 0..SEQ {
                    moe_forward_cached(&gpu, ml, &sc, &mut cache, li, dx.ptr + i as u64 * step, out.ptr, 1, &s).unwrap();
                    s.sync().unwrap();
                    fill_sum += cache.last_fill_ms().unwrap() as f64;
                }
                let r = rows.iter_mut().find(|r| r.slots == n && r.seq == *name && r.layer == LAYERS[li]).unwrap();
                r.fill_ms = fill_sum / SEQ as f64;
            }
            cache.free(&gpu).unwrap();
        }
    }

    // report
    println!("\n(i) zero-copy: ms per call and PCIe bytes per token (8 experts x {} layers read from host)", LAYERS.len());
    println!("{:>6} {:>7} {:>10} {:>10} {:>14}", "layer", "seq", "ms/call", "MB/tok", "GB/s");
    for (li, l) in LAYERS.iter().enumerate() {
        for (si, (name, _)) in seqs.iter().enumerate() {
            let mb = (NU * eb[li]) as f64 / 1e6;
            let gbs = (NU * eb[li]) as f64 / (zc_ms[li][si] * 1e-3) / 1e9;
            println!("{:>6} {:>7} {:>10.4} {:>10.2} {:>14.2}", l, name, zc_ms[li][si], mb, gbs);
        }
    }
    println!("\n(ii)/(iii) cache: ms per call (overlapped / serial), hit rate, misses per token, PCIe MB per token, fill ms per call");
    println!("{:>6} {:>7} {:>6} {:>10} {:>10} {:>8} {:>10} {:>10} {:>10}", "slots", "seq", "layer", "ms ovl", "ms serial", "hit", "miss/tok", "MB/tok", "fill ms");
    for r in &rows {
        println!("{:>6} {:>7} {:>6} {:>10.4} {:>10.4} {:>8.4} {:>10.2} {:>10.2} {:>10.4}", r.slots, r.seq, r.layer, r.ms_overlap,
                 r.ms_serial, r.hit, r.misses_per_tok, r.misses_per_tok * eb[LAYERS.iter().position(|&l| l == r.layer).unwrap()] as f64 / 1e6, r.fill_ms);
    }
    println!("\nVRAM of the cache (3 layers, gate+up+down pools, tables, prm): ");
    for (n, b) in vram.iter() {
        println!("  {n:>3} slots per layer: {b} B ({:.1} MB)", *b as f64 / 1e6);
    }
    let (free, total) = gpu.mem_info();
    println!("device memory now: free {:.0} MB of {:.0} MB", free as f64 / 1e6, total as f64 / 1e6);

    for (_, b) in seqs {
        gpu.free(b).unwrap();
    }
    gpu.free(out).unwrap();
    sc.free(&gpu).unwrap();
    for l in layers {
        l.free(&gpu).unwrap();
    }
}
