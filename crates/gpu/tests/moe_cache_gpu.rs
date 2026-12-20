//! Cached MoE (`moe_forward_cached`) against the zero-copy path (`moe_forward`) on the real mapped layers 37, 38, 39
//! (Qwen4-35B-A3B, Q4_K_XL). For T = 1 and T = 8, per call: the routed expert ids are equal, the outputs are bitwise
//! equal, and the device hit/miss counters equal a CPU model of the same LRU policy (exact LRU over slots not used in
//! the current call, pairs in order). Env: ENGRAMMER_GGUF_DIR. Run under the GPU lock.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::expert_cache::{ExpertCache, LayerSpec};
use engrammer_gpu::moe::{moe_forward, moe_forward_cached, moe_forward_cached_serial, MoeLayer, MoeScratch};
use engrammer_model::hparams::Hparams;

const NU: usize = 8;
const NE: usize = 256;
const NS: usize = 128;
const MAX_T: usize = 8;
const LAYERS: [usize; 3] = [37, 38, 39];

fn lcg_vec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn upload(gpu: &Gpu, host: &[f32]) -> DeviceBuf {
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dev = gpu.alloc(bytes.len()).unwrap();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&bytes);
    let s = gpu.stream().unwrap();
    gpu.h2d_async(dev.ptr, pin.as_slice().as_ptr(), bytes.len(), &s).unwrap();
    s.sync().unwrap();
    dev
}

fn download(gpu: &Gpu, src: CUdeviceptr, n: usize, s: &Stream) -> Vec<u8> {
    let mut host = vec![0u8; n];
    gpu.d2h_async(host.as_mut_ptr(), src, n, s).unwrap();
    s.sync().unwrap();
    host
}

fn i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn gguf_paths() -> Vec<std::path::PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"]
        .iter()
        .map(|f| PathBuf::from(&dir).join(f))
        .collect()
}

#[derive(Debug, PartialEq, Clone, Copy)]
enum Pick {
    Slot(usize, bool),
    Host,
}

/// CPU model of the device policy (kernels/cuda/cache.cu, cache_lookup).
struct Sim {
    table: Vec<i32>,
    owner: Vec<i32>,
    stamp: Vec<u32>,
}

impl Sim {
    fn new() -> Self {
        Self { table: vec![-1; NE], owner: vec![-1; NS], stamp: vec![0; NS] }
    }
    fn call(&mut self, cur: u32, ids: &[usize]) -> Vec<Pick> {
        ids.iter()
            .map(|&e| {
                let s = self.table[e];
                if s >= 0 {
                    self.stamp[s as usize] = cur;
                    return Pick::Slot(s as usize, true);
                }
                match (0..NS).filter(|&s| self.stamp[s] != cur).min_by_key(|&s| (self.stamp[s], s)) {
                    None => Pick::Host,
                    Some(v) => {
                        let old = self.owner[v];
                        if old >= 0 {
                            self.table[old as usize] = -1;
                        }
                        self.owner[v] = e as i32;
                        self.table[e] = v as i32;
                        self.stamp[v] = cur;
                        Pick::Slot(v, false)
                    }
                }
            })
            .collect()
    }
}

#[test]
fn cached_moe_matches_zero_copy_and_cpu_lru_model() {
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let d = hp.n_embd;
    let layers: Vec<MoeLayer> = LAYERS
        .iter()
        .map(|&l| MoeLayer::load_with(&gpu, &mut g, l, &hp, true).expect("mapped layer"))
        .collect();
    let specs: Vec<LayerSpec> = layers.iter().map(LayerSpec::from_moe).collect();
    let mut cache = ExpertCache::new(&gpu, &specs, NE, NS, MAX_T * NU).expect("cache");
    let sc = MoeScratch::new(&gpu, &layers[0], MAX_T).expect("scratch");
    let s = gpu.stream().unwrap();
    let mut sims: Vec<Sim> = (0..LAYERS.len()).map(|_| Sim::new()).collect();
    let mut step: u32 = 0;
    let (mut tot_hits, mut tot_miss) = (0u64, 0u64);

    for &t in &[1usize, 8] {
        for rep in 0..4u32 {
            for (li, ml) in layers.iter().enumerate() {
                let xs = lcg_vec(t * d, 4000 + 100 * t as u32 + 10 * rep + li as u32);
                let dx = upload(&gpu, &xs);
                let zc_out = gpu.alloc(t * d * 4).unwrap();
                let c_out = gpu.alloc(t * d * 4).unwrap();
                let c2_out = gpu.alloc(t * d * 4).unwrap();

                moe_forward(&gpu, ml, &sc, dx.ptr, zc_out.ptr, t, &s).unwrap();
                s.sync().unwrap();
                let ids_zc = i32s(&download(&gpu, sc.ids.ptr, t * NU * 4, &s));

                let (h0, m0) = cache.counters(&gpu).unwrap();
                moe_forward_cached(&gpu, ml, &sc, &mut cache, li, dx.ptr, c_out.ptr, t, &s).unwrap();
                s.sync().unwrap();
                let ids_c = i32s(&download(&gpu, sc.ids.ptr, t * NU * 4, &s));
                let (h1, m1) = cache.counters(&gpu).unwrap();

                step += 1;
                let ids: Vec<usize> = ids_c.iter().map(|&e| e as usize).collect();
                assert_eq!(ids_zc, ids_c, "layer {}: routed ids differ between paths", LAYERS[li]);
                let picks = sims[li].call(step, &ids);
                let hits = picks.iter().filter(|p| matches!(p, Pick::Slot(_, true))).count() as u64;
                let misses = (picks.len() as u64) - hits;
                assert_eq!((h1 - h0, m1 - m0), (hits, misses),
                           "layer {} T={t} call {step}: device counters vs CPU model", LAYERS[li]);
                tot_hits += hits;
                tot_miss += misses;

                // serial variant (no overlap) must also agree
                moe_forward_cached_serial(&gpu, ml, &sc, &mut cache, li, dx.ptr, c2_out.ptr, t, &s).unwrap();
                s.sync().unwrap();
                step += 1;
                // the serial call sees the same slots, so every pair hits
                let (h2, m2) = cache.counters(&gpu).unwrap();
                assert_eq!(h2 - h1, (t * NU) as u64, "second call with the same ids must hit every pair");
                assert_eq!(m2 - m1, 0);
                sims[li].call(step, &ids);

                let a = download(&gpu, zc_out.ptr, t * d * 4, &s);
                let b = download(&gpu, c_out.ptr, t * d * 4, &s);
                let c = download(&gpu, c2_out.ptr, t * d * 4, &s);
                let fa: Vec<f32> = a.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let fb: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let fc: Vec<f32> = c.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                let max_abs = fa.iter().zip(&fb).chain(fa.iter().zip(&fc)).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let norm = fa.iter().map(|v| v * v).sum::<f32>().sqrt();
                let rel = max_abs / norm.max(1e-30);
                println!("layer {} T={t} rep {rep}: hits {hits} misses {misses}; max abs diff {max_abs:e}, rel {rel:e}; bitwise {}",
                         LAYERS[li], a == b && a == c);
                assert!(a == b && a == c, "layer {} T={t}: cached output differs from zero-copy", LAYERS[li]);
                for buf in [dx, zc_out, c_out, c2_out] {
                    gpu.free(buf).unwrap();
                }
            }
        }
    }
    println!("total over the test: hits {tot_hits} misses {tot_miss} (misses x {} B = {:.1} MB copied)",
             cache.bytes_per_slot(0), tot_miss as f64 * cache.bytes_per_slot(0) as f64 / 1e6);
    assert!(tot_hits > 0 && tot_miss > 0);
    cache.free(&gpu).unwrap();
    sc.free(&gpu).unwrap();
    for l in layers {
        l.free(&gpu).unwrap();
    }
}
