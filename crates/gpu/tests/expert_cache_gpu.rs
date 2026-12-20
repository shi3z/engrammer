//! Device LRU expert cache against a CPU model of the same policy, on synthetic host-mapped experts (no model files).
//! Checks, per call: the address written for each (pair, projection) (slot or zero-copy host address), the bytes
//! read back from that address (must equal the expert's pattern, i.e. the fill copied the right bytes), and the
//! device hit/miss counters.
use engrammer_backend_cuda::runtime::{Gpu, MappedBuf};
use engrammer_gpu::expert_cache::{ExpertCache, LayerSpec};

const NE: usize = 16;
const NS: usize = 4;
const MP: usize = 8;

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 >> 8
    }
}

fn pat(layer: usize, e: usize, p: usize, i: usize) -> u8 {
    ((layer * 53 + e * 131 + p * 17 + i * 7) & 0xff) as u8
}

#[derive(Debug, PartialEq)]
enum Pick {
    /// slot index, and whether the call hit
    Slot(usize, bool),
    /// no free slot: zero-copy host address
    Host,
}

/// CPU model of the device policy: exact LRU over slots not used in the current call, pairs processed in order.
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
fn lru_matches_cpu_model_and_copies_correct_bytes() {
    let gpu = Gpu::open(0).expect("open GPU");
    let bytes = [[4096usize, 2048, 8192], [2048usize, 4096, 4096]];
    let mut maps: Vec<Vec<MappedBuf>> = Vec::new();
    let mut specs = Vec::new();
    for (layer, b) in bytes.iter().enumerate() {
        let mut ms = Vec::new();
        for p in 0..3 {
            let mut m = gpu.mapped(NE * b[p]).expect("mapped");
            for e in 0..NE {
                for i in 0..b[p] {
                    m.as_mut_slice()[e * b[p] + i] = pat(layer, e, p, i);
                }
            }
            ms.push(m);
        }
        specs.push(LayerSpec { host: [ms[0].dev, ms[1].dev, ms[2].dev], bytes: *b });
        maps.push(ms);
    }
    assert_eq!(specs[0].expert_bytes(), 4096 + 2048 + 8192);

    let mut cache = ExpertCache::new(&gpu, &specs, NE, NS, MP).expect("cache");
    assert_eq!(cache.bytes_per_slot(0), 14336);
    let s = gpu.stream().unwrap();
    let ids_dev = gpu.alloc(MP * 4).unwrap();
    let out_dev = gpu.alloc(MP * 3 * 8).unwrap();
    let mut ids_pin = gpu.pinned(MP * 4).unwrap();
    let mut rd = vec![0u8; 8192];
    let mut rng = Lcg(2024);
    let mut sims = [Sim::new(), Sim::new()];
    let (mut hits, mut misses, mut host_picks) = (0u64, 0u64, 0u64);

    for step in 0..400u32 {
        let layer = (rng.next() % 2) as usize;
        let np = if rng.next() % 2 == 0 { 1 } else { MP };
        // duplicates inside one call are allowed (as in prefill): the second occurrence must hit
        let ids: Vec<usize> = (0..np).map(|_| (rng.next() as usize) % NE).collect();
        let raw: Vec<u8> = ids.iter().flat_map(|&e| (e as i32).to_le_bytes()).collect();
        ids_pin.as_mut_slice()[..raw.len()].copy_from_slice(&raw);
        gpu.h2d_async(ids_dev.ptr, ids_pin.as_slice().as_ptr(), raw.len(), &s).unwrap();
        cache.resolve(&gpu, &s, layer, ids_dev.ptr, np, out_dev.ptr).unwrap();
        s.sync().unwrap();

        let picks = sims[layer].call(step + 1, &ids);
        let mut addrs = vec![0u8; np * 24];
        gpu.d2h_async(addrs.as_mut_ptr(), out_dev.ptr, np * 24, &s).unwrap();
        s.sync().unwrap();
        let addrs: Vec<u64> = addrs.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();

        for (pi, (&e, pick)) in ids.iter().zip(&picks).enumerate() {
            match pick {
                Pick::Slot(_, hit) => {
                    if *hit { hits += 1 } else { misses += 1 }
                }
                Pick::Host => host_picks += 1,
            }
            for q in 0..3 {
                let b = bytes[layer][q];
                let addr = addrs[pi * 3 + q];
                if *pick == Pick::Host {
                    assert_eq!(addr, specs[layer].host[q] + (e * b) as u64, "step {step}: host fallback address");
                }
                gpu.d2h_async(rd.as_mut_ptr(), addr, b, &s).unwrap();
                s.sync().unwrap();
                for i in 0..b {
                    assert_eq!(rd[i], pat(layer, e, q, i), "step {step} pair {pi} proj {q} byte {i}: wrong expert data");
                }
            }
        }
    }
    let (h, m) = cache.counters(&gpu).unwrap();
    // a host fallback is also a miss for the device counter (it is served from host memory and not filled)
    assert_eq!((h, m), (hits, misses + host_picks), "device hit/miss counters vs CPU model");
    assert!(hits > 0 && misses > 0, "test sequence should exercise both hits and misses");
    assert!(host_picks > 0, "test sequence should exercise the no-free-slot fallback");
    println!("hits {hits} misses {misses} host fallbacks {host_picks} vram {} B", cache.vram_bytes());
    cache.free(&gpu).unwrap();
    gpu.free(ids_dev).unwrap();
    gpu.free(out_dev).unwrap();
}
