//! Resident-first ordering of the cached MoE (`ExpertCache::lookup_wave` / `order_wave` / `fill_wave`, `moe_b` with
//! `set_resident_first`). Two parts:
//! 1. synthetic host-mapped experts (no model files): per wave, the device lookup equals a CPU model of the per-pair LRU
//!    (table, owner, miss list, every pair address); the device split equals the CPU split of the wave into resident
//!    and missed experts (both in wave order); slot lifetime: a fill only writes a victim that no expert of the wave
//!    occupies before the call and no two misses share a slot; after the fill wait every owned slot holds the bytes of
//!    its expert; the host event counts grow by exactly one lookup, one order, one fill and two fill waits per wave.
//! 2. real layer 38 (host-mapped, through the cache): the new ordering and the previous contract (`set_resident_first(Some(false))`)
//!    give bitwise equal outputs for th = 64 (f32 path), th = 4 (default split) and th = 0 (f16 path), B = 1, 8, 24, 32.
//!    Needs ENGRAMMER_GGUF_DIR (as moe_b_gpu).
use std::collections::BTreeSet;
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Gpu, MappedBuf, Stream};
use engrammer_backend_cuda::CUdeviceptr;
use engrammer_gguf::GgufFile;
use engrammer_gpu::expert_cache::{ExpertCache, LayerCfg, LayerSpec};
use engrammer_gpu::moe::MoeLayer;
use engrammer_gpu::moe_b::{self, MoeBScratch};
use engrammer_model::hparams::Hparams;

const NE: usize = 32;
const NS: usize = 8; // slots per layer (LRU region: NS - PIN)
const PIN: usize = 2;
const MAXP: usize = 64;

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

fn pat(e: usize, p: usize, i: usize) -> u8 {
    ((e * 131 + p * 17 + i * 7 + 11) & 0xff) as u8
}

fn make_layer(gpu: &Gpu, bytes: [usize; 3]) -> (Vec<MappedBuf>, LayerSpec) {
    let mut ms = Vec::new();
    for p in 0..3 {
        let mut m = gpu.mapped(NE * bytes[p]).expect("mapped");
        let s = m.as_mut_slice();
        for e in 0..NE {
            for i in 0..bytes[p] {
                s[e * bytes[p] + i] = pat(e, p, i);
            }
        }
        ms.push(m);
    }
    let spec = LayerSpec { host: [ms[0].dev, ms[1].dev, ms[2].dev], bytes };
    (ms, spec)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Pick {
    Slot(usize),
    Host(usize),
}

/// CPU model of the per-pair LRU (see `plan`).
/// slots not touched in this call; no victim -> host.
struct Cpu {
    n_slots: usize,
    table: Vec<i32>,
    owner: Vec<i32>,
    stamp: Vec<u32>,
}

impl Cpu {
    fn new(n_slots: usize, pinned: &[usize]) -> Self {
        let mut table = vec![-1i32; NE];
        let mut owner = vec![-1i32; n_slots];
        for (i, &e) in pinned.iter().enumerate() {
            table[e] = i as i32;
            owner[i] = e as i32;
        }
        Self { n_slots, table, owner, stamp: vec![0; n_slots] }
    }

    /// CPU model of `cache_lookup` with the protect pre-pass (one wave): experts resident at the start of the call are
    /// touched first; then each pair in order: hit -> refresh; miss -> victim = min (stamp, slot) over the LRU slots not
    /// touched in this call (no victim -> host).
    fn plan(&mut self, cur: u32, ids: &[usize]) -> (Vec<Pick>, Vec<(usize, usize)>) {
        for &e in ids {
            if self.table[e] >= 0 {
                self.stamp[self.table[e] as usize] = cur;
            }
        }
        let mut picks = Vec::new();
        let mut misses = Vec::new();
        for &e in ids {
            if self.table[e] >= 0 {
                let s = self.table[e] as usize;
                self.stamp[s] = cur;
                picks.push(Pick::Slot(s));
                continue;
            }
            let best = (PIN..self.n_slots)
                .filter(|&s| self.stamp[s] != cur)
                .map(|s| ((self.stamp[s] as u64) << 32 | s as u64, s))
                .min();
            match best {
                None => picks.push(Pick::Host(e)),
                Some((_, v)) => {
                    if self.owner[v] >= 0 {
                        self.table[self.owner[v] as usize] = -1;
                    }
                    self.owner[v] = e as i32;
                    self.table[e] = v as i32;
                    self.stamp[v] = cur;
                    misses.push((e, v));
                    picks.push(Pick::Slot(v));
                }
            }
        }
        (picks, misses)
    }
}

fn upload_i32(gpu: &Gpu, s: &Stream, dst: CUdeviceptr, vals: &[i32]) {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    gpu.h2d_async(dst, bytes.as_ptr(), bytes.len(), s).expect("h2d");
    s.sync().expect("sync");
}

fn read_i32(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, n: usize) -> Vec<i32> {
    let mut raw = vec![0u8; 4 * n];
    gpu.d2h_async(raw.as_mut_ptr(), ptr, 4 * n, s).expect("d2h");
    s.sync().expect("sync");
    raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn read_u64(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, n: usize) -> Vec<u64> {
    let mut raw = vec![0u8; 8 * n];
    gpu.d2h_async(raw.as_mut_ptr(), ptr, 8 * n, s).expect("d2h");
    s.sync().expect("sync");
    raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn resident_first_split_matches_cpu_lru_and_event_budget() {
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().expect("stream");
    let bytes = [4096usize, 2048, 8192];
    let (_keep, spec) = make_layer(&gpu, bytes);
    let pinned = vec![3usize, 17];
    let pinned_u32: Vec<u32> = pinned.iter().map(|&e| e as u32).collect();
    let cfgs = [LayerCfg { slots: NS, pinned: pinned_u32 }];
    let mut cache = ExpertCache::with_layers(&gpu, &[spec], &cfgs, NE, MAXP).expect("cache");
    let mut cpu = Cpu::new(NS, &pinned);

    let ids_dev = gpu.alloc(MAXP * 4).expect("ids");
    let out_dev = gpu.alloc(MAXP * 3 * 8).expect("out");
    let uniq_dev = gpu.alloc(NE * 4).expect("uniq");
    let nuniq_dev = gpu.alloc(4).expect("nuniq");
    let res_dev = gpu.alloc(NE * 4).expect("uniq_res");
    let miss_dev = gpu.alloc(NE * 4).expect("uniq_miss");
    let nres_dev = gpu.alloc(4).expect("n_res");
    let nmiss_dev = gpu.alloc(4).expect("n_miss");

    let mut rng = Lcg(77);
    let mut cur: u32 = 0;
    let mut waves_total = 0usize;
    let mut misses_total = 0usize;
    let mut resident_total = 0usize;
    for step in 0..40 {
        // skewed routing: low ids are more frequent (as in the measured distribution)
        let n_pairs = 8 + rng.below(MAXP - 8 + 1);
        let ids: Vec<usize> = (0..n_pairs).map(|_| rng.below(NE) * rng.below(NE) / NE).collect();
        let uniq: Vec<usize> = ids.iter().copied().collect::<BTreeSet<_>>().into_iter().collect();
        let nuniq = uniq.len();
        let uniq_i: Vec<i32> = uniq.iter().map(|&e| e as i32).collect();
        let mut uniq_pad = vec![0i32; NE];
        uniq_pad[..nuniq].copy_from_slice(&uniq_i);
        upload_i32(&gpu, &s, uniq_dev.ptr, &uniq_pad);
        upload_i32(&gpu, &s, nuniq_dev.ptr, &[nuniq as i32]);

        let wsz = NS - PIN;
        let n_waves = nuniq.div_ceil(wsz);
        for w in 0..n_waves {
            cur += 1;
            waves_total += 1;
            let u_base = w * wsz;
            let wave: Vec<usize> = uniq[u_base..(u_base + wsz).min(nuniq)].to_vec();
            // pair ids of this wave: other pairs take the wave's first expert (pad, as mb_wave_ids)
            let ids_w: Vec<usize> = ids.iter().map(|&e| if wave.contains(&e) { e } else { wave[0] }).collect();
            let ids_w_i: Vec<i32> = ids_w.iter().map(|&e| e as i32).collect();
            upload_i32(&gpu, &s, ids_dev.ptr, &ids_w_i);
            let pre_table = cpu.table.clone();
            let (picks, cpu_misses) = cpu.plan(cur, &ids_w);

            let before = cache.event_counts();
            cache.lookup_wave(&gpu, &s, 0, ids_dev.ptr, n_pairs, out_dev.ptr).expect("lookup_wave");
            cache.order_wave(&gpu, &s, 0, uniq_dev.ptr, nuniq_dev.ptr, u_base, wsz, res_dev.ptr, miss_dev.ptr, nres_dev.ptr,
                             nmiss_dev.ptr).expect("order_wave");
            cache.fill_wave(&gpu, 0).expect("fill_wave");
            // (the resident group would be queued here, without a wait)
            cache.wait_fill(&s, 0).expect("wait_fill");
            let after = cache.event_counts();
            assert_eq!(after.lookups - before.lookups, 1, "step {step} wave {w}: lookup events");
            assert_eq!(after.orders - before.orders, 1, "step {step} wave {w}: order events");
            assert_eq!(after.fills - before.fills, 1, "step {step} wave {w}: fill events");
            assert_eq!(after.fill_waits - before.fill_waits, 2, "step {step} wave {w}: fill waits (lookup + group)");

            assert!(picks.iter().all(|p| matches!(p, Pick::Slot(_))), "step {step} wave {w}: a wave within the LRU region is never host-served");
            // addresses of every pair of the wave
            let raw = read_u64(&gpu, &s, out_dev.ptr, n_pairs * 3);
            let pool: Vec<u64> = (0..3).map(|p| cache.pool_ptr(0, p)).collect();
            for (p, pick) in picks.iter().enumerate() {
                for q in 0..3 {
                    let want = match *pick {
                        Pick::Slot(sl) => pool[q] + (sl * bytes[q]) as u64,
                        Pick::Host(e) => spec.host[q] + (e * bytes[q]) as u64,
                    };
                    assert_eq!(raw[p * 3 + q], want, "step {step} wave {w} pair {p} proj {q}: address");
                }
            }
            // device LRU state and miss list equal the CPU model
            assert_eq!(cache.table_host(&gpu, 0).expect("table"), cpu.table, "step {step} wave {w}: table");
            assert_eq!(cache.owner_host(&gpu, 0).expect("owner"), cpu.owner, "step {step} wave {w}: owner");
            let dev_misses: Vec<(usize, usize)> =
                cache.last_misses(&gpu, 0).expect("misses").iter().map(|&(e, v)| (e as usize, v as usize)).collect();
            assert_eq!(dev_misses, cpu_misses, "step {step} wave {w}: miss list");

            // resident / missed split of the wave (wave order)
            let missed_set: BTreeSet<usize> = cpu_misses.iter().map(|&(e, _)| e).collect();
            let want_res: Vec<i32> = wave.iter().filter(|e| !missed_set.contains(e)).map(|&e| e as i32).collect();
            let want_miss: Vec<i32> = wave.iter().filter(|e| missed_set.contains(e)).map(|&e| e as i32).collect();
            let n_res = read_i32(&gpu, &s, nres_dev.ptr, 1)[0] as usize;
            let n_miss = read_i32(&gpu, &s, nmiss_dev.ptr, 1)[0] as usize;
            assert_eq!(n_res + n_miss, wave.len(), "step {step} wave {w}: split covers the wave");
            assert_eq!(read_i32(&gpu, &s, res_dev.ptr, n_res), want_res, "step {step} wave {w}: resident list");
            assert_eq!(read_i32(&gpu, &s, miss_dev.ptr, n_miss), want_miss, "step {step} wave {w}: missed list");
            resident_total += n_res;
            misses_total += n_miss;
            assert_eq!(n_miss, cpu_misses.len(), "step {step} wave {w}: every miss of the wave is in the missed group");

            // slot lifetime: a victim is not occupied by any expert of the wave before the call, and no slot is taken twice
            let mut seen_slots = BTreeSet::new();
            for &(_, v) in &cpu_misses {
                assert!(seen_slots.insert(v), "step {step} wave {w}: slot {v} assigned twice");
                for &e in &wave {
                    assert_ne!(pre_table[e], v as i32, "step {step} wave {w}: victim slot {v} is used by expert {e}");
                }
            }
            // fill correctness: every owned slot holds the bytes of its expert (pinned slots from construction)
            for p in 0..3 {
                let pool_bytes = cache.pool_host(&gpu, 0, p).expect("pool");
                for (sl, &e) in cpu.owner.iter().enumerate() {
                    if e < 0 {
                        continue;
                    }
                    for i in 0..bytes[p] {
                        assert_eq!(pool_bytes[sl * bytes[p] + i], pat(e as usize, p, i),
                                   "step {step} wave {w}: slot {sl} proj {p} byte {i}");
                    }
                }
            }
        }
    }
    assert!(misses_total > 0 && resident_total > 0, "the run must exercise both groups");
    let c = cache.event_counts();
    assert_eq!(c.lookups as usize, waves_total);
    assert_eq!(c.orders as usize, waves_total);
    assert_eq!(c.fills as usize, waves_total);
    println!("waves {waves_total}, resident experts {resident_total}, missed {misses_total}, events {c:?}");
    cache.free(&gpu).expect("free");
    for b in [ids_dev, out_dev, uniq_dev, nuniq_dev, res_dev, miss_dev, nres_dev, nmiss_dev] {
        gpu.free(b).expect("free");
    }
}

fn gguf_paths() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ]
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

#[test]
fn resident_first_outputs_bitwise_equal_previous_contract() {
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let layer = MoeLayer::load_with(&gpu, &mut g, 38, &hp, true).expect("upload mapped layer 38 MoE");
    let s = gpu.stream().expect("stream");
    let (d, maxb, nu) = (layer.n_embd, 32usize, 8usize);
    let spec = LayerSpec::from_moe(&layer);
    // two caches, same configuration: each call of the reference runs on `old`, the candidate on `new`
    let mut old = ExpertCache::new(&gpu, &[spec], 256, 128, maxb * nu).expect("cache old");
    let mut new = ExpertCache::new(&gpu, &[spec], 256, 128, maxb * nu).expect("cache new");
    let sc = MoeBScratch::new(&gpu, &layer, maxb).expect("scratch");
    let xs = lcg_vec(maxb * d, 4711);
    let xdev = gpu.alloc(maxb * d * 4).expect("x");
    let odev_a = gpu.alloc(maxb * d * 4).expect("out a");
    let odev_b = gpu.alloc(maxb * d * 4).expect("out b");
    let xb: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
    gpu.h2d_async(xdev.ptr, xb.as_ptr(), xb.len(), &s).expect("h2d x");
    s.sync().expect("sync");
    let read = |p: CUdeviceptr, n: usize| -> Vec<u32> {
        let mut raw = vec![0u8; 4 * n];
        gpu.d2h_async(raw.as_mut_ptr(), p, 4 * n, &s).expect("d2h");
        s.sync().expect("sync");
        raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let mut checked = 0;
    for &b in &[1usize, 8, 24, 32] {
        for &th in &[64u32, 4, 0] {
            moe_b::set_resident_first(Some(false));
            moe_b::forward_cached(&gpu, &layer, &sc, &mut old, 0, xdev.ptr, odev_a.ptr, b, th, &s).expect("previous contract");
            moe_b::set_resident_first(Some(true));
            moe_b::forward_cached(&gpu, &layer, &sc, &mut new, 0, xdev.ptr, odev_b.ptr, b, th, &s).expect("resident first");
            let a = read(odev_a.ptr, b * d);
            let c = read(odev_b.ptr, b * d);
            let diff = a.iter().zip(&c).filter(|(x, y)| x != y).count();
            assert_eq!(diff, 0, "B={b} th={th}: {diff} of {} outputs differ bitwise", b * d);
            checked += 1;
        }
    }
    moe_b::set_resident_first(None);
    println!("bitwise equal in {checked} (B, th) cases");
    old.free(&gpu).expect("free");
    new.free(&gpu).expect("free");
    sc.free(&gpu).expect("free");
    for b in [xdev, odev_a, odev_b] {
        gpu.free(b).expect("free");
    }
    layer.free(&gpu).expect("free layer");
}
