//! Device sampling (kernels/cuda/sample.cu) against CPU models: argmax against `engrammer_tokenizer::sampling::argmax`,
//! top-k / top-p draws against `sample::cpu_draw` (same RNG) for 1000 draws, the stop flags, a concentrated row that
//! forces the exact fallback, and a timing table for B = 1..64 on [B x 248320] logits (`--nocapture`).
use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gpu::sample::{self, DrawCfg, Sampler, STOP_IDS, TOPK};
use engrammer_tokenizer::sampling::argmax as cpu_argmax;

const V: usize = 248_320;

fn lcg_vec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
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

/// CPU top-TOPK candidates in key order (value descending, index ascending); NaN excluded.
fn cpu_cands(row: &[f32]) -> Vec<(f32, i32)> {
    let mut v: Vec<(f32, i32)> = row.iter().enumerate().filter(|(_, x)| !x.is_nan()).map(|(i, &x)| (x, i as i32)).collect();
    v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    v.truncate(TOPK);
    v
}

fn read_cands(gpu: &Gpu, sc: &Sampler, b: usize, s: &Stream) -> (Vec<f32>, Vec<i32>) {
    let mut hv = vec![0u8; b * TOPK * 4];
    gpu.d2h_async(hv.as_mut_ptr(), sc.cv.ptr, hv.len(), s).unwrap();
    let mut hi = vec![0u8; b * TOPK * 4];
    gpu.d2h_async(hi.as_mut_ptr(), sc.ci.ptr, hi.len(), s).unwrap();
    s.sync().unwrap();
    (
        hv.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        hi.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect(),
    )
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn argmax_matches_cpu() {
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let b = 8;
    let mut host = lcg_vec(b * V, 77);
    // ties: a repeated maximum must resolve to the lowest index; row 3 has its maximum at two positions
    host[3 * V + 1000] = 5.0;
    host[3 * V + 200_000] = 5.0;
    // row 5 is all -inf except one NaN: CPU returns 0
    for i in 0..V {
        host[5 * V + i] = f32::NEG_INFINITY;
    }
    host[5 * V + 7] = f32::NAN;
    let dl = upload_f32(&gpu, &host);
    let ids = gpu.alloc(b * 4).unwrap();
    sample::argmax(&gpu, dl.ptr, b, V, ids.ptr, &s).unwrap();
    let got = sample::download_i32(&gpu, ids.ptr, b, &s).unwrap();
    for r in 0..b {
        let want = cpu_argmax(&host[r * V..(r + 1) * V]) as i32;
        assert_eq!(got[r], want, "row {r}");
    }
    println!("argmax: {b} rows of {V} (random, a tie, an all -inf row with NaN) equal the CPU argmax");
    gpu.free(dl).unwrap();
    gpu.free(ids).unwrap();
}

#[test]
fn topk_topp_match_cpu_model_1000_draws() {
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let b = 4usize;
    let host = lcg_vec(b * V, 991);
    let dl = upload_f32(&gpu, &host);
    let sc = Sampler::new(&gpu, b).unwrap();
    let ids = gpu.alloc(b * 4).unwrap();
    let rng = gpu.alloc(b * 8).unwrap();
    let seeds: Vec<u64> = (0..b as u64).map(|r| 0x1234_5678_9abc_def0u64.wrapping_mul(r + 1) ^ 0xdead_beef).collect();
    let cands: Vec<Vec<(f32, i32)>> = (0..b).map(|r| cpu_cands(&host[r * V..(r + 1) * V])).collect();

    // candidate stage: exact top-64 for every row (random rows: no fallback expected)
    sample::sample(&gpu, &sc, dl.ptr, b, V, DrawCfg { temperature: 1.0, top_k: 40, top_p: 1.0 }, rng.ptr, ids.ptr, &s)
        .unwrap();
    let (cv, ci) = read_cands(&gpu, &sc, b, &s);
    let flags = sample::download_i32(&gpu, sc.flag.ptr, b, &s).unwrap();
    for r in 0..b {
        for j in 0..TOPK {
            assert_eq!(ci[r * TOPK + j], cands[r][j].1, "row {r} candidate {j} index");
            assert_eq!(cv[r * TOPK + j], cands[r][j].0, "row {r} candidate {j} value");
        }
    }
    println!("candidates: top-64 of {b} random rows equal the CPU sort; fallback flags {:?}", flags);

    let configs = [
        DrawCfg { temperature: 1.0, top_k: 40, top_p: 1.0 },
        DrawCfg { temperature: 0.8, top_k: 0, top_p: 0.9 },
        DrawCfg { temperature: 0.7, top_k: 10, top_p: 0.5 },
        DrawCfg { temperature: 0.0, top_k: 0, top_p: 1.0 },
    ];
    for cfg in configs {
        sample::upload_u64(&gpu, rng.ptr, &seeds).unwrap();
        let mut cpu_state = seeds.clone();
        let mut mismatches = 0usize;
        let mut draws = 0usize;
        for _ in 0..250 {
            sample::sample(&gpu, &sc, dl.ptr, b, V, cfg, rng.ptr, ids.ptr, &s).unwrap();
            let got = sample::download_i32(&gpu, ids.ptr, b, &s).unwrap();
            for r in 0..b {
                let want = sample::cpu_draw(&cands[r], cfg, &mut cpu_state[r]);
                draws += 1;
                if got[r] != want {
                    mismatches += 1;
                }
            }
        }
        println!("draws T={} k={} p={}: {draws} draws, {mismatches} differ from the CPU model", cfg.temperature, cfg.top_k, cfg.top_p);
        assert_eq!(mismatches, 0, "{cfg:?}: device draws differ from the CPU model");
    }

    // stop flags
    let stop: Vec<i32> = vec![248044, 248046, 248063, 248064, 248065, 5, 248043, 0];
    let ids2 = gpu.alloc(stop.len() * 4).unwrap();
    let done = gpu.alloc(stop.len() * 4).unwrap();
    let h: Vec<u8> = stop.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut pin = gpu.pinned(h.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&h);
    gpu.h2d_async(ids2.ptr, pin.as_slice().as_ptr(), h.len(), &s).unwrap();
    s.sync().unwrap();
    sample::stop_check(&gpu, ids2.ptr, stop.len(), done.ptr, &s).unwrap();
    let d = sample::download_i32(&gpu, done.ptr, stop.len(), &s).unwrap();
    assert_eq!(d, vec![1, 1, 1, 1, 1, 0, 0, 0], "stop flags");
    println!("stop flags: {:?} (ids {:?}, stop set {:?})", d, stop, STOP_IDS);
    gpu.free(ids2).unwrap();
    gpu.free(done).unwrap();
    gpu.free(dl).unwrap();
    gpu.free(ids).unwrap();
    gpu.free(rng).unwrap();
    sc.free(&gpu).unwrap();
}

#[test]
fn concentrated_row_uses_exact_fallback() {
    // the 40 largest values all sit in one thread's stride class (index = 5 + 256 j): the per-thread top-8 cannot
    // hold them, so the row must be flagged and the exact path must return the true top-64
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let b = 2usize;
    let mut host = lcg_vec(b * V, 5);
    for j in 0..40 {
        host[5 + 256 * j] = 10.0 + j as f32;
    }
    host[V + 3] = 100.0;
    let dl = upload_f32(&gpu, &host);
    let sc = Sampler::new(&gpu, b).unwrap();
    let ids = gpu.alloc(b * 4).unwrap();
    let rng = gpu.alloc(b * 8).unwrap();
    sample::upload_u64(&gpu, rng.ptr, &[1, 2]).unwrap();
    sample::sample(&gpu, &sc, dl.ptr, b, V, DrawCfg { temperature: 0.0, top_k: 0, top_p: 1.0 }, rng.ptr, ids.ptr, &s)
        .unwrap();
    let (cv, ci) = read_cands(&gpu, &sc, b, &s);
    let flags = sample::download_i32(&gpu, sc.flag.ptr, b, &s).unwrap();
    for r in 0..b {
        let want = cpu_cands(&host[r * V..(r + 1) * V]);
        for j in 0..TOPK {
            assert_eq!(ci[r * TOPK + j], want[j].1, "row {r} candidate {j} index");
            assert_eq!(cv[r * TOPK + j], want[j].0, "row {r} candidate {j} value");
        }
    }
    assert_eq!(flags[0], 1, "concentrated row must be flagged");
    println!("concentrated row: flagged {} (flags {:?}), exact top-64 equal the CPU sort", flags[0], flags);
    gpu.free(dl).unwrap();
    gpu.free(ids).unwrap();
    gpu.free(rng).unwrap();
    sc.free(&gpu).unwrap();
}

#[test]
fn sampling_timing_b1_to_b64() {
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let bmax = 64usize;
    let host = lcg_vec(bmax * V, 3);
    let dl = upload_f32(&gpu, &host);
    let sc = Sampler::new(&gpu, bmax).unwrap();
    let ids = gpu.alloc(bmax * 4).unwrap();
    let rng = gpu.alloc(bmax * 8).unwrap();
    sample::upload_u64(&gpu, rng.ptr, &(0..bmax as u64).map(|i| i + 1).collect::<Vec<_>>()).unwrap();
    let (e0, e1) = (Event::new().unwrap(), Event::new().unwrap());
    let cfg = DrawCfg { temperature: 0.8, top_k: 40, top_p: 0.9 };
    println!("B   argmax_ms  sample_ms (T=0.8 k=40 p=0.9), median of 20, logits [B x {V}] f32");
    for &b in &[1usize, 2, 4, 8, 16, 32, 64] {
        let mut ta = Vec::new();
        let mut tsm = Vec::new();
        for it in 0..21 {
            e0.record(&s).unwrap();
            sample::argmax(&gpu, dl.ptr, b, V, ids.ptr, &s).unwrap();
            e1.record(&s).unwrap();
            e1.synchronize().unwrap();
            let a = e1.elapsed_ms(&e0).unwrap();
            e0.record(&s).unwrap();
            sample::sample(&gpu, &sc, dl.ptr, b, V, cfg, rng.ptr, ids.ptr, &s).unwrap();
            e1.record(&s).unwrap();
            e1.synchronize().unwrap();
            let t = e1.elapsed_ms(&e0).unwrap();
            if it > 0 {
                ta.push(a);
                tsm.push(t);
            }
        }
        println!("{b:2}  {:9.4}  {:9.4}", median(ta), median(tsm));
    }
    gpu.free(dl).unwrap();
    gpu.free(ids).unwrap();
    gpu.free(rng).unwrap();
    sc.free(&gpu).unwrap();
}
