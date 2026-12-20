//! Expert PCIe measurements and expert-cache comparison for the mapped MoE layers (blk.37-39).
//! Env: ENGRAMMER_GGUF_DIR (model shards). Run under the GPU lock.
//!
//! Inputs to the router are SYNTHETIC (LCG + Box-Muller, scaled by the model's post-attention norm weight when the
//! tensor is present); the routing statistics therefore describe synthetic token sequences, not real text.

use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::CUdeviceptr;
use engrammer_gguf::GgufFile;
use engrammer_gpu::expert_cache::{ExpertCache, LayerSpec};
use engrammer_gpu::moe::{gemv_sel, moe_forward, MoeLayer, MoeScratch};
use engrammer_model::hparams::Hparams;

const NU: usize = 8;
const NE: usize = 256;
const ITERS: usize = 20;
const SEQ: usize = 256;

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
    /// NU distinct expert ids in 0..NE (rejection)
    fn distinct(&mut self) -> Vec<i32> {
        let mut v: Vec<i32> = Vec::with_capacity(NU);
        while v.len() < NU {
            let e = (self.next_u() % NE as u32) as i32;
            if !v.contains(&e) {
                v.push(e);
            }
        }
        v
    }
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn to_dev_i32(gpu: &Gpu, host: &[i32], s: &Stream) -> engrammer_backend_cuda::DeviceBuf {
    let raw: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    let d = gpu.alloc(raw.len()).unwrap();
    let mut pin = gpu.pinned(raw.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&raw);
    gpu.h2d_async(d.ptr, pin.as_slice().as_ptr(), raw.len(), s).unwrap();
    s.sync().unwrap();
    d
}

fn rand_f32_dev(gpu: &Gpu, n: usize, rng: &mut Lcg, s: &Stream) -> engrammer_backend_cuda::DeviceBuf {
    let host: Vec<u8> = (0..n).flat_map(|_| (rng.normal() * 0.5).to_le_bytes()).collect();
    let d = gpu.alloc(host.len()).unwrap();
    let mut pin = gpu.pinned(host.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(&host);
    gpu.h2d_async(d.ptr, pin.as_slice().as_ptr(), host.len(), s).unwrap();
    s.sync().unwrap();
    d
}

/// Router over one synthetic hidden state: softmax over 256 experts, top-8 indices.
fn route(router: &[f32], d: usize, x: &[f32]) -> Vec<usize> {
    let logits: Vec<f32> = (0..NE).map(|e| router[e * d..(e + 1) * d].iter().zip(x).map(|(a, b)| a * b).sum()).collect();
    let mx = logits.iter().cloned().fold(f32::MIN, f32::max);
    let p: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
    let mut idx: Vec<usize> = (0..NE).collect();
    idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap());
    idx.truncate(NU);
    idx
}

/// Synthetic hidden-state sequence: `rho = 0` iid unit-RMS Gaussians; `rho > 0` AR(1) with that correlation.
fn synth_sequence(d: usize, gamma: &[f32], rho: f32, seed: u32) -> Vec<Vec<f32>> {
    let mut rng = Lcg(seed);
    let mut prev: Vec<f32> = (0..d).map(|_| rng.normal()).collect();
    let mut seq = Vec::with_capacity(SEQ);
    for _ in 0..SEQ {
        let z: Vec<f32> = (0..d).map(|_| rng.normal()).collect();
        prev = prev.iter().zip(&z).map(|(p, n)| rho * p + (1.0 - rho * rho).sqrt() * n).collect();
        seq.push(prev.iter().zip(gamma).map(|(v, g)| v * g).collect());
    }
    seq
}

struct Stats {
    distinct: usize,
    max_count: usize,
    min_count: usize,
    top8_share: f64,
    prev_reuse: f64,
    window8_reuse: f64,
}

fn selection_stats(sel: &[Vec<usize>]) -> Stats {
    let mut cnt = vec![0usize; NE];
    for s in sel {
        for &e in s {
            cnt[e] += 1;
        }
    }
    let total: usize = cnt.iter().sum();
    let mut sorted = cnt.clone();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let (mut prev, mut win) = (0f64, 0f64);
    for t in 1..sel.len() {
        prev += sel[t].iter().filter(|e| sel[t - 1].contains(e)).count() as f64 / NU as f64;
        let lo = t.saturating_sub(8);
        let w: Vec<usize> = (lo..t).flat_map(|u| sel[u].iter().copied()).collect();
        win += sel[t].iter().filter(|e| w.contains(e)).count() as f64 / NU as f64;
    }
    Stats {
        distinct: cnt.iter().filter(|&&c| c > 0).count(),
        max_count: sorted[0],
        min_count: *cnt.iter().min().unwrap(),
        top8_share: sorted[..8].iter().sum::<usize>() as f64 / total as f64,
        prev_reuse: prev / (sel.len() - 1) as f64,
        window8_reuse: win / (sel.len() - 1) as f64,
    }
}

fn gbps(bytes: f64, ms: f64) -> f64 {
    bytes / (ms * 1e-3) / 1e9
}

fn main() {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let paths = [format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")];
    let mut g = GgufFile::open(&paths).expect("open GGUF");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("GPU");
    let (d, ff) = (hp.n_embd, hp.n_ff_exp);
    println!("d={d} n_ff_exp={ff} experts={} used={}", hp.n_expert, hp.n_expert_used);
    assert_eq!(hp.n_expert, NE);
    assert_eq!(hp.n_expert_used, NU);

    let mut all: Vec<(usize, MoeLayer)> = [37usize, 38, 39]
        .iter()
        .map(|&l| (l, MoeLayer::load_with(&gpu, &mut g, l, &hp, true).expect("mapped layer")))
        .collect();
    all.push((0, MoeLayer::load(&gpu, &mut g, 0, &hp).expect("resident layer 0")));
    let s = gpu.stream().unwrap();
    let t0 = Event::new().unwrap();
    let t1 = Event::new().unwrap();

    for (l, ml) in all.iter() {
        let kinds = format!("{:?}/{:?}/{:?}", ml.gate_kind, ml.up_kind, ml.down_kind);
        let pair = ml.expert_bytes_per_pair();
        println!("layer {l:2} {} kinds {kinds} bytes/pair {pair} ({:.3} MB)", if ml.backing.is_empty() { "resident" } else { "mapped  " }, pair as f64 / 1e6);
    }

    // (a) zero-copy / resident expert reads: real gemv_sel kernels, 8 random experts per token, fresh ids per iteration
    let mut rng = Lcg(7);
    let all_ids: Vec<i32> = (0..ITERS * 3 + 3).flat_map(|_| rng.distinct()).collect();
    let ids_dev = to_dev_i32(&gpu, &all_ids, &s);
    let x = rand_f32_dev(&gpu, d, &mut rng, &s);
    let hid = rand_f32_dev(&gpu, NU * ff, &mut rng, &s);
    let gate_o = gpu.alloc(NU * ff * 4).unwrap();
    let up_o = gpu.alloc(NU * ff * 4).unwrap();
    let down_o = gpu.alloc(NU * d * 4).unwrap();
    let xs_all = rand_f32_dev(&gpu, d * ITERS, &mut rng, &s);
    let out_full = gpu.alloc(d * 4).unwrap();

    println!("\n(a) expert reads, T=1, 8 experts, mean over {ITERS} iterations (fresh random ids each iteration)");
    println!("{:>6} {:>8} {:>14} {:>12} {:>14} {:>12}", "layer", "path", "3 proj ms", "GB/s", "moe_fwd ms", "fwd GB/s");
    for (l, ml) in all.iter() {
        let expert_bytes = (NU * ml.expert_bytes_per_pair()) as f64;
        let (gate_eb, up_eb, down_eb) = (
            (ff * ml.gate_kind.row_bytes(d)) as u64,
            (ff * ml.up_kind.row_bytes(d)) as u64,
            (d * ml.down_kind.row_bytes(ff)) as u64,
        );
        let run = |it: usize| {
            let ids = ids_dev.ptr + (it * NU * 4) as u64;
            gemv_sel(&gpu, ml.gate_kind, ml.gate_exps.ptr(), x.ptr, gate_o.ptr, ids, ff, d, NU, NU, false, gate_eb, &s).unwrap();
            gemv_sel(&gpu, ml.up_kind, ml.up_exps.ptr(), x.ptr, up_o.ptr, ids, ff, d, NU, NU, false, up_eb, &s).unwrap();
            gemv_sel(&gpu, ml.down_kind, ml.down_exps.ptr(), hid.ptr, down_o.ptr, ids, d, ff, NU, NU, true, down_eb, &s).unwrap();
        };
        for it in 0..3 {
            run(it);
        }
        s.sync().unwrap();
        t0.record(&s).unwrap();
        for it in 0..ITERS {
            run(it + 3);
        }
        t1.record(&s).unwrap();
        t1.synchronize().unwrap();
        let ms = t1.elapsed_ms(&t0).unwrap() as f64 / ITERS as f64;
        let path = if ml.backing.is_empty() { "resident" } else { "zero-copy" };

        let sc = MoeScratch::new(&gpu, ml, 1).unwrap();
        let xs_dev = xs_all.ptr;
        let mut fwd_total = 0f32;
        for it in 0..(ITERS + 2) {
            let xi = xs_dev + (it % ITERS * d * 4) as u64;
            if it == 2 {
                s.sync().unwrap();
                t0.record(&s).unwrap();
            }
            moe_forward(&gpu, ml, &sc, xi, out_full.ptr, 1, &s).unwrap();
            if it == ITERS + 1 {
                t1.record(&s).unwrap();
            }
        }
        t1.synchronize().unwrap();
        fwd_total += t1.elapsed_ms(&t0).unwrap();
        let fwd_ms = fwd_total as f64 / ITERS as f64;
        println!("{:>6} {:>8} {:>14.4} {:>12.2} {:>14.4} {:>12.2}", l, path, ms, gbps(expert_bytes, ms),
                 fwd_ms, gbps(expert_bytes, fwd_ms));
        sc.free(&gpu).unwrap();
    }

    // (b) same 8 experts copied from pinned (mapped) host memory with async cudaMemcpy H2D, into device buffers
    println!("\n(b) pinned host -> device, cuMemcpyHtoDAsync of the 8 experts (24 copies per token), mean over {ITERS} iterations");
    for (l, ml) in all.iter().filter(|(l, _)| *l != 0) {
        let host = [ml.backing[0].host as *const u8, ml.backing[1].host as *const u8, ml.backing[2].host as *const u8];
        let eb = [
            ml.n_ff * ml.gate_kind.row_bytes(d),
            ml.n_ff * ml.up_kind.row_bytes(d),
            d * ml.down_kind.row_bytes(ff),
        ];
        let dst: Vec<engrammer_backend_cuda::DeviceBuf> = (0..3).map(|p| gpu.alloc(NU * eb[p]).unwrap()).collect();
        let cp = |it: usize| {
            for k in 0..NU {
                let e = all_ids[it * NU + k] as usize;
                for p in 0..3 {
                    gpu.h2d_async(dst[p].ptr + (k * eb[p]) as CUdeviceptr, unsafe { host[p].add(e * eb[p]) }, eb[p], &s).unwrap();
                }
            }
        };
        for it in 0..3 {
            cp(it);
        }
        s.sync().unwrap();
        t0.record(&s).unwrap();
        for it in 0..ITERS {
            cp(it + 3);
        }
        t1.record(&s).unwrap();
        t1.synchronize().unwrap();
        let ms = t1.elapsed_ms(&t0).unwrap() as f64 / ITERS as f64;
        let bytes = (NU * ml.expert_bytes_per_pair()) as f64;
        println!("layer {l:2}: {ms:.4} ms per 8 experts, {:.2} GB/s", gbps(bytes, ms));
        for b in dst {
            gpu.free(b).unwrap();
        }
    }

    // (c) selection statistics with the real router of layer 38 on synthetic hidden states
    println!("\n(c) routing statistics, layer 38 router (blk.38.ffn_gate_inp, F32), {SEQ} synthetic tokens, SYNTHETIC inputs");
    let router = f32s(&g.read_tensor_bytes("blk.38.ffn_gate_inp.weight").expect("router"));
    assert_eq!(router.len(), NE * d);
    let gamma = ["blk.38.post_attention_norm.weight", "blk.38.ffn_norm.weight"]
        .iter()
        .find_map(|n| g.read_tensor_bytes(n).ok().map(|b| f32s(&b)))
        .filter(|v| v.len() == d);
    let gamma_src = if gamma.is_some() { "model norm weight" } else { "unit" };
    let gamma = gamma.unwrap_or_else(|| vec![1.0; d]);
    println!("input scale: unit-RMS Gaussian times {gamma_src}");
    let mut seqs: Vec<(&str, Vec<Vec<usize>>)> = Vec::new();
    for (name, rho, seed) in [("iid", 0.0f32, 11u32), ("ar0.9", 0.9f32, 12u32)] {
        let xs = synth_sequence(d, &gamma, rho, seed);
        let sel: Vec<Vec<usize>> = xs.iter().map(|x| route(&router, d, x)).collect();
        let st = selection_stats(&sel);
        println!("{name:>6}: distinct experts {}/256, count max {} min {}, top-8 share {:.3}, consecutive reuse {:.4}, reuse within last 8 tokens {:.4}  (random baseline {:.4})",
                 st.distinct, st.max_count, st.min_count, st.top8_share, st.prev_reuse, st.window8_reuse, NU as f64 / NE as f64);
        seqs.push((name, sel));
    }

    // (d) cache comparison on layer 38: zero-copy vs expert-level LRU caches, cold start, 256 tokens
    println!("\n(d) layer 38, {SEQ} tokens per sequence, cold start; time = GPU time per token (events over the whole run)");
    let (_, l38) = all.iter().find(|(l, _)| *l == 38).unwrap();
    let eb_pair = l38.expert_bytes_per_pair();
    let (gate_eb, up_eb, down_eb) = (
        (ff * l38.gate_kind.row_bytes(d)) as u64,
        (ff * l38.up_kind.row_bytes(d)) as u64,
        (d * l38.down_kind.row_bytes(ff)) as u64,
    );
    let mut rows = Vec::new();
    for (name, sel) in &seqs {
        let flat: Vec<i32> = sel.iter().flat_map(|s| s.iter().map(|&e| e as i32)).collect();
        let ids_seq = to_dev_i32(&gpu, &flat, &s);
        // (i) zero-copy: every token reads its 8 experts over PCIe
        s.sync().unwrap();
        t0.record(&s).unwrap();
        for t in 0..SEQ {
            let ids = ids_seq.ptr + (t * NU * 4) as u64;
            gemv_sel(&gpu, l38.gate_kind, l38.gate_exps.ptr(), x.ptr, gate_o.ptr, ids, ff, d, NU, NU, false, gate_eb, &s).unwrap();
            gemv_sel(&gpu, l38.up_kind, l38.up_exps.ptr(), x.ptr, up_o.ptr, ids, ff, d, NU, NU, false, up_eb, &s).unwrap();
            gemv_sel(&gpu, l38.down_kind, l38.down_exps.ptr(), hid.ptr, down_o.ptr, ids, d, ff, NU, NU, true, down_eb, &s).unwrap();
        }
        t1.record(&s).unwrap();
        t1.synchronize().unwrap();
        let zc = t1.elapsed_ms(&t0).unwrap() as f64 / SEQ as f64;
        rows.push((name.to_string(), "zero-copy".to_string(), 0usize, 1.0f64, (NU * eb_pair) as f64, zc, 0f64));

        for &n in &[64usize, 128, 256] {
            let spec = LayerSpec::from_moe(l38);
            let mut cache = ExpertCache::new(&gpu, &[spec], NE, n, NU).unwrap();
            let out = gpu.alloc(NU * 3 * 8).unwrap();
            s.sync().unwrap();
            t0.record(&s).unwrap();
            for t in 0..SEQ {
                cache.resolve(&gpu, &s, 0, ids_seq.ptr + (t * NU * 4) as u64, NU, out.ptr).unwrap();
            }
            t1.record(&s).unwrap();
            t1.synchronize().unwrap();
            let ms = t1.elapsed_ms(&t0).unwrap() as f64 / SEQ as f64;
            let (h, m) = cache.counters(&gpu).unwrap();
            let hit = h as f64 / (h + m) as f64;
            let bytes_tok = m as f64 * cache.bytes_per_slot(0) as f64 / SEQ as f64;
            rows.push((name.to_string(), format!("LRU {n}"), n, hit, bytes_tok, ms, cache.vram_bytes() as f64));
            cache.free(&gpu).unwrap();
            gpu.free(out).unwrap();
        }
        gpu.free(ids_seq).unwrap();
    }
    println!("{:>7} {:>11} {:>9} {:>10} {:>16} {:>14} {:>12}", "seq", "path", "slots", "hit rate", "bytes/token MB", "ms/token", "cache VRAM");
    for (name, path, n, hit, bytes_tok, ms, vram) in &rows {
        let hit_s = if path == "zero-copy" { "n/a".to_string() } else { format!("{hit:.4}") };
        let vram_s = if *vram > 0.0 { format!("{:.1} MB", vram / 1e6) } else { "-".to_string() };
        let slots = if *n == 0 { "-".to_string() } else { n.to_string() };
        println!("{:>7} {:>11} {:>9} {:>10} {:>16.2} {:>14.4} {:>12}", name, path, slots, hit_s, bytes_tok / 1e6, ms, vram_s);
    }

    // (e) VRAM per slot (layer 38 kinds), and free VRAM now
    let slot = l38.expert_bytes_per_pair();
    println!("\n(e) VRAM: one slot = one expert of gate+up+down = {slot} B ({:.3} MB) for layer 38", slot as f64 / 1e6);
    for n in [64usize, 128, 256] {
        println!("  N={n:3}: layer 38 pool {} B ({:.1} MB); 3 cached layers {} B ({:.1} MB)", n * slot, (n * slot) as f64 / 1e6, 3 * n * slot, (3 * n * slot) as f64 / 1e6);
    }
    let (free, total) = gpu.mem_info();
    println!("  device memory now: free {:.0} MB of {:.0} MB (other processes may hold memory)", free as f64 / 1e6, total as f64 / 1e6);
}
