//! Batch-level expert cache (`ExpertCache::issue_batch`) on synthetic host-mapped experts (no model files).
//! - per step, the device plan equals a CPU model of the set-level policy: the address of every pair (slot or host),
//!   the table and owner arrays after the step, the counters, and the assigned miss list;
//! - fills are bitwise identical to the source bytes (every slot holding an expert, pinned slots included);
//! - every expert needed in a step is resident after the step whenever the step fits (unique non-pinned <= LRU slots);
//! - no expert is in the miss list twice and no miss takes a slot that is needed in the step.
//! `plan_and_fill_cost_50_misses` (ignored) times the plan and the fill for a step with 50 misses: one batched fill
//! versus 50 single-miss fills. Run it with `-- --ignored --nocapture` under the GPU lock.
use engrammer_backend_cuda::runtime::{Gpu, MappedBuf};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gpu::expert_cache::{pinned_top, ExpertCache, LayerCfg, LayerSpec};

const NE: usize = 32;
const MAXP: usize = 64; // max pairs per step (8 tokens x 8 experts)

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0 >> 8
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn pat(layer: usize, e: usize, p: usize, i: usize) -> u8 {
    ((layer * 53 + e * 131 + p * 17 + i * 7 + 11) & 0xff) as u8
}

/// CPU model of the set-level plan (cache.cu `cache_plan`), one layer.
struct Model {
    n_slots: usize,
    pin: usize,
    table: Vec<i32>,
    owner: Vec<i32>,
    stamp: Vec<u32>,
}

#[derive(Debug, PartialEq)]
enum Pick {
    Slot(usize),
    Host(usize),
}

struct StepOut {
    picks: Vec<Pick>,
    assigned: Vec<(usize, usize)>,
    pair_hits: u64,
    pair_misses: u64,
    fills: u64,
    host: u64,
}

impl Model {
    fn new(n_slots: usize, pinned: &[usize]) -> Self {
        let mut table = vec![-1i32; NE];
        let mut owner = vec![-1i32; n_slots];
        for (i, &e) in pinned.iter().enumerate() {
            table[e] = i as i32;
            owner[i] = e as i32;
        }
        Self { n_slots, pin: pinned.len(), table, owner, stamp: vec![0; n_slots] }
    }

    fn step(&mut self, cur: u32, ids: &[usize]) -> StepOut {
        let pre = self.table.clone();
        let mut need = vec![false; NE];
        for &e in ids {
            need[e] = true;
        }
        let pair_hits = ids.iter().filter(|&&e| pre[e] >= 0).count() as u64;
        for e in 0..NE {
            if need[e] && pre[e] >= 0 {
                self.stamp[pre[e] as usize] = cur;
            }
        }
        let missing: Vec<usize> = (0..NE).filter(|&e| need[e] && pre[e] < 0).collect();
        let mut elig: Vec<usize> = (self.pin..self.n_slots)
            .filter(|&s| self.owner[s] < 0 || !need[self.owner[s] as usize])
            .collect();
        elig.sort_by_key(|&s| (self.stamp[s], s));
        let k = missing.len().min(elig.len());
        let mut assigned = Vec::new();
        for r in 0..k {
            let (e, v) = (missing[r], elig[r]);
            if self.owner[v] >= 0 {
                self.table[self.owner[v] as usize] = -1;
            }
            self.owner[v] = e as i32;
            self.table[e] = v as i32;
            self.stamp[v] = cur;
            assigned.push((e, v));
        }
        let picks = ids
            .iter()
            .map(|&e| if self.table[e] >= 0 { Pick::Slot(self.table[e] as usize) } else { Pick::Host(e) })
            .collect();
        StepOut {
            picks,
            assigned,
            pair_hits,
            pair_misses: ids.len() as u64 - pair_hits,
            fills: k as u64,
            host: (missing.len() - k) as u64,
        }
    }
}

/// Synthetic host-mapped experts of one layer: returns the mapped buffers (kept alive) and the spec.
fn make_layer(gpu: &Gpu, layer: usize, bytes: [usize; 3]) -> (Vec<MappedBuf>, LayerSpec) {
    let mut ms = Vec::new();
    for p in 0..3 {
        let mut m = gpu.mapped(NE * bytes[p]).expect("mapped");
        let s = m.as_mut_slice();
        for e in 0..NE {
            for i in 0..bytes[p] {
                s[e * bytes[p] + i] = pat(layer, e, p, i);
            }
        }
        ms.push(m);
    }
    let spec = LayerSpec { host: [ms[0].dev, ms[1].dev, ms[2].dev], bytes };
    (ms, spec)
}

/// Every occupied slot of `layer` holds the bytes of the expert it is owned by (all three projections).
fn check_fills(gpu: &Gpu, cache: &ExpertCache, layer: usize, spec: &LayerSpec, owner: &[i32]) {
    for p in 0..3 {
        let pool = cache.pool_host(gpu, layer, p).expect("pool");
        let b = spec.bytes[p];
        for (s, &e) in owner.iter().enumerate() {
            if e < 0 {
                continue;
            }
            for i in 0..b {
                assert_eq!(pool[s * b + i], pat(layer, e as usize, p, i),
                           "layer {layer} slot {s} (expert {e}) proj {p} byte {i} differs from the source");
            }
        }
    }
}

struct Harness {
    gpu: Gpu,
    compute: engrammer_backend_cuda::runtime::Stream,
    ids: DeviceBuf,
    out: DeviceBuf,
}

fn run_step(h: &Harness, cache: &mut ExpertCache, layer: usize, ids: &[usize]) -> Vec<[u64; 3]> {
    let raw: Vec<i32> = ids.iter().map(|&e| e as i32).collect();
    let bytes: Vec<u8> = raw.iter().flat_map(|v| v.to_le_bytes()).collect();
    h.gpu.h2d_async(h.ids.ptr, bytes.as_ptr(), bytes.len(), &h.compute).expect("h2d");
    cache.issue_batch(&h.gpu, &h.compute, layer, h.ids.ptr, ids.len(), h.out.ptr).expect("issue_batch");
    let mut raw_out = vec![0u8; ids.len() * 24];
    h.gpu.d2h_async(raw_out.as_mut_ptr(), h.out.ptr, raw_out.len(), &h.compute).expect("d2h");
    h.compute.sync().expect("sync");
    raw_out
        .chunks_exact(24)
        .map(|c| {
            let mut t = [0u64; 3];
            for (q, v) in t.iter_mut().enumerate() {
                *v = u64::from_le_bytes(c[8 * q..8 * q + 8].try_into().unwrap());
            }
            t
        })
        .collect()
}

fn addr(spec: &LayerSpec, pool: &[u64; 3], pick: &Pick) -> [u64; 3] {
    let mut a = [0u64; 3];
    for p in 0..3 {
        a[p] = match *pick {
            Pick::Slot(s) => pool[p] + (s * spec.bytes[p]) as u64,
            Pick::Host(e) => spec.host[p] + (e * spec.bytes[p]) as u64,
        };
    }
    a
}

#[test]
fn batch_plan_matches_cpu_model_and_fills_are_exact() {
    let gpu = Gpu::open(0).expect("open GPU");
    let bytes = [[4096usize, 2048, 8192], [2048usize, 4096, 4096]];
    let mut keep = Vec::new();
    let mut specs = Vec::new();
    for (layer, b) in bytes.iter().enumerate() {
        let (m, s) = make_layer(&gpu, layer, *b);
        keep.push(m);
        specs.push(s);
    }
    // layer 0: 12 slots, 3 pinned (the pinned set is the TRAIN-style top-3 of a fake count table); layer 1: 8 LRU slots
    let mut counts = vec![0u64; NE];
    for e in [5usize, 9, 1] {
        counts[e] = 100 - e as u64;
    }
    let pinned0 = pinned_top(&counts, 3);
    assert_eq!(pinned0, vec![1, 5, 9]); // highest count first
    let cfgs = [LayerCfg { slots: 12, pinned: pinned0.clone() }, LayerCfg { slots: 8, pinned: vec![] }];
    let mut cache = ExpertCache::with_layers(&gpu, &specs, &cfgs, NE, MAXP).expect("cache");
    assert_eq!(cache.slots(0), 12);
    assert_eq!(cache.slots(1), 8);
    let mut models = [Model::new(12, &[1, 5, 9]), Model::new(8, &[])];
    let pools0 = [cache.pool_ptr(0, 0), cache.pool_ptr(0, 1), cache.pool_ptr(0, 2)];
    let pools1 = [cache.pool_ptr(1, 0), cache.pool_ptr(1, 1), cache.pool_ptr(1, 2)];
    let h = Harness {
        compute: gpu.stream().expect("stream"),
        ids: gpu.alloc(MAXP * 4).expect("ids"),
        out: gpu.alloc(MAXP * 24).expect("out"),
        gpu,
    };
    // pinned slots are loaded at construction and owned by the pinned experts
    check_fills(&h.gpu, &cache, 0, &specs[0], &[1, 5, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1]);
    let mut rng = Lcg(12345);
    let mut feasible_steps = 0;
    let mut total_fills = 0u64;
    let mut prev = (0u64, 0u64, 0u64, 0u64); // counters are shared by all layers
    for step in 0..120 {
        let layer = step % 2;
        let b = [1usize, 2, 4, 8][rng.below(4)];
        // routing: 8 distinct experts per token, skewed towards a hot set
        let mut ids = Vec::with_capacity(b * 8);
        for _ in 0..b {
            let mut tok: Vec<usize> = Vec::new();
            while tok.len() < 8 {
                let e = if rng.below(10) < 6 { rng.below(8) } else { rng.below(NE) };
                if !tok.contains(&e) {
                    tok.push(e);
                }
            }
            ids.extend(tok);
        }
        let cur = (step + 1) as u32;
        let n_pin = models[layer].pin;
        let mut need = vec![false; NE];
        for &e in &ids {
            need[e] = true;
        }
        let unique_lru = (0..NE).filter(|&e| need[e] && !(layer == 0 && pinned0.contains(&(e as u32)))).count();
        let fits = unique_lru <= models[layer].n_slots - n_pin;
        let want = models[layer].step(cur, &ids);
        let pool = if layer == 0 { pools0 } else { pools1 };
        let got = run_step(&h, &mut cache, layer, &ids);
        for (p, pick) in want.picks.iter().enumerate() {
            let exp = addr(&specs[layer], &pool, pick);
            assert_eq!(got[p], exp, "step {step} layer {layer} pair {p} expert {} picked {:?}", ids[p], pick);
        }
        let table = cache.table_host(&h.gpu, layer).expect("table");
        let owner = cache.owner_host(&h.gpu, layer).expect("owner");
        for e in 0..NE {
            assert_eq!(table[e], models[layer].table[e], "step {step} table[{e}]");
        }
        assert_eq!(owner, models[layer].owner, "step {step} owner");
        let c = cache.fill_counters(&h.gpu).expect("counters");
        let d = (c[0] - prev.0, c[1] - prev.1, c[2] - prev.2, c[3] - prev.3);
        assert_eq!(d, (want.pair_hits, want.pair_misses, want.fills, want.host), "step {step} counters");
        prev = c_as(c);
        // the miss list: exactly the assigned misses, unique experts and unique slots
        let mut ml = cache.last_misses(&h.gpu, layer).expect("misses");
        let mut exp_ml: Vec<(i32, i32)> = want.assigned.iter().map(|&(e, v)| (e as i32, v as i32)).collect();
        ml.sort();
        exp_ml.sort();
        assert_eq!(ml, exp_ml, "step {step} miss list");
        let mut seen_e = std::collections::HashSet::new();
        for &(e, _) in &ml {
            assert!(seen_e.insert(e), "step {step}: expert {e} filled twice");
        }
        // fits: every needed expert is resident after the step
        if fits {
            feasible_steps += 1;
            for e in 0..NE {
                if need[e] {
                    assert!(table[e] >= 0, "step {step}: needed expert {e} not resident although the step fits");
                }
            }
        }
        total_fills += want.fills;
        check_fills(&h.gpu, &cache, layer, &specs[layer], &owner);
    }
    assert!(feasible_steps > 20, "too few steps fit the cache ({feasible_steps})");
    assert!(total_fills > 100, "test did not exercise fills");
    for m in keep {
        drop(m);
    }
    cache.free(&h.gpu).expect("free");
    println!("batch plan: 120 steps, {feasible_steps} fit, {total_fills} fills, all equal to the CPU model");
}

fn c_as(c: [u64; 4]) -> (u64, u64, u64, u64) {
    (c[0], c[1], c[2], c[3])
}

#[test]
fn batch_plan_rejects_bad_configs() {
    let gpu = Gpu::open(0).expect("open GPU");
    let (_m, spec) = make_layer(&gpu, 0, [4096, 2048, 8192]);
    let bad = [
        LayerCfg { slots: 4, pinned: vec![0, 1, 2, 3, 4] },
        LayerCfg { slots: 4, pinned: vec![1, 1] },
        LayerCfg { slots: 4, pinned: vec![NE as u32] },
    ];
    for cfg in bad {
        assert!(ExpertCache::with_layers(&gpu, &[spec], &[cfg], NE, MAXP).is_err());
    }
}

/// Cost of the plan and of the fill for one step with 50 misses on a cold 128-slot layer (real expert size 2.3 MB,
/// 256 experts). Batched: one plan, one fill launch. Individual: the same plan, then 50 single-miss fill launches.
/// Each variant is measured on a fresh cache (cold) five times; the medians are printed.
#[test]
#[ignore]
fn plan_and_fill_cost_50_misses() {
    const NX: usize = 256;
    let gpu = Gpu::open(0).expect("open GPU");
    let bytes = [800_000usize, 800_000, 700_000]; // 2.3 MB per expert, multiples of 16
    let mut ms = Vec::new();
    for p in 0..3 {
        let mut m = gpu.mapped(NX * bytes[p]).expect("mapped");
        for (i, v) in m.as_mut_slice().iter_mut().enumerate() {
            *v = (i * 31 + p) as u8;
        }
        ms.push(m);
    }
    let spec = LayerSpec { host: [ms[0].dev, ms[1].dev, ms[2].dev], bytes };
    let compute = gpu.stream().expect("stream");
    let ids = gpu.alloc(64 * 4).expect("ids");
    let out = gpu.alloc(64 * 24).expect("out");
    // 50 distinct experts, one pair each: 50 misses on a cold cache
    let host_ids: Vec<u8> = (0..50i32).flat_map(|e| (e * 5 % 256).to_le_bytes()).collect();
    gpu.h2d_async(ids.ptr, host_ids.as_ptr(), host_ids.len(), &compute).expect("h2d");
    compute.sync().expect("sync");
    let mut batched = Vec::new();
    let mut individual = Vec::new();
    for trial in 0..5 {
        for (variant, count) in [(0, None), (1, Some(50usize))] {
            let mut cache = ExpertCache::new(&gpu, &[spec], NX, 128, 64).expect("cache");
            match count {
                None => cache.issue_batch(&gpu, &compute, 0, ids.ptr, 50, out.ptr).expect("issue"),
                Some(n) => cache.issue_batch_individual(&gpu, &compute, 0, ids.ptr, 50, out.ptr, n).expect("issue"),
            }
            compute.sync().expect("sync");
            let plan = cache.last_plan_ms().expect("plan ms");
            let fill = cache.last_fill_ms().expect("fill ms");
            let fc = cache.fill_counters(&gpu).expect("counters");
            assert_eq!(fc[2], 50, "50 unique fills expected");
            println!("  trial {trial} variant {variant}: plan {plan:.4} ms fill {fill:.3} ms");
            if variant == 0 {
                batched.push((plan, fill));
            } else {
                individual.push((plan, fill));
            }
            cache.free(&gpu).expect("free");
        }
    }
    let med = |v: &mut Vec<(f32, f32)>| {
        let mut p: Vec<f32> = v.iter().map(|x| x.0).collect();
        let mut f: Vec<f32> = v.iter().map(|x| x.1).collect();
        p.sort_by(|a, b| a.partial_cmp(b).unwrap());
        f.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (p[p.len() / 2], f[f.len() / 2])
    };
    let (bp, bf) = med(&mut batched);
    let (ip, i_f) = med(&mut individual);
    println!("50 misses, cold, 2.3 MB/expert (median of 5):");
    println!("  batched:    plan {:.4} ms  fill (1 launch)  {:.3} ms", bp, bf);
    println!("  individual: plan {:.4} ms  fill (50 launches) {:.3} ms", ip, i_f);
}
