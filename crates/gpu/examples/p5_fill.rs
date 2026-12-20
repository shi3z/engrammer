//! P5 expert fill granularity for one cold 512-token prefill chunk on the mapped MoE layers (the last `mapped` layers,
//! 18 in the P1 configuration, 180 slots per layer).
//!
//! Usage: p5_fill <routing_ids.txt> [batch|individual|runs|span|grid_sweep]   (no mode argument: all in one process)
//!   routing_ids.txt: one line per layer, "L <layer> <4096 expert ids>" = prefill positions 0..511 x 8 routed experts
//!   (made from a routing_record trace by mk_ids.py in the job's tmp/p5 directory).
//! Methods (same expert sets, cold per rep, median of REPS after one warm-up rep; time = host wall from the first fill
//! enqueue to the device-wide sync, plan/upload excluded):
//!   batch:        the engine's path. ExpertCache::fill_batch per layer (one cache_fill_p kernel launch, 4 blocks by default;
//!                 run with ENGRAMMER_FILL_GRID=0 for the per-slot cache_fill grid).
//!   individual:   ExpertCache::fill_batch(.., Some(n)): one cache_fill_one launch per missed expert.
//!   runs:         cudaMemcpyAsync (H2D) from the mapped host tensors, one copy per run of consecutive missed expert ids per
//!                 projection (exact bytes), into device staging laid out like the host tensor.
//!   span:         one copy per layer per projection covering min..max missed id (over-fetches the gaps).
//!   grid_sweep:   cache_fill_p (kernel reads mapped memory) with G blocks, G in 1..328, one launch per layer.
//! Env: ENGRAMMER_GGUF_DIR. Output lines `P5 {json}`.
use std::ffi::c_void;
use std::time::Instant;

use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::{check, CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::expert_cache::{ExpertCache, LayerSpec};
use engrammer_gpu::moe::MoeLayer;
use engrammer_model::hparams::Hparams;

const MAPPED: usize = 18;
const N_EXPERT: usize = 256;
/// Slots per mapped layer. Default 256 (every expert fits, no eviction inside the chunk): the synthetic-prompt trace has
/// 147..195 unique experts per layer, more than the 180 of the P1 configuration. Env P5_SLOTS overrides.
fn slots() -> usize {
    std::env::var("P5_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(N_EXPERT)
}
const N_PAIRS: usize = 512 * 8;
const REPS: usize = 5;

#[link(name = "cuda")]
extern "C" {
    fn cuCtxSynchronize() -> i32;
}

fn dev_sync() {
    check(unsafe { cuCtxSynchronize() }, "cuCtxSynchronize").expect("sync");
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Copies `bytes` of host data to a new device buffer (synchronous, setup only).
fn upload(gpu: &Gpu, s: &Stream, bytes: &[u8]) -> Result<DeviceBuf, String> {
    let b = gpu.alloc(bytes.len())?;
    let mut pin = gpu.pinned(bytes.len())?;
    pin.as_mut_slice().copy_from_slice(bytes);
    gpu.h2d_async(b.ptr, pin.as_slice().as_ptr(), bytes.len(), s)?;
    s.sync()?;
    Ok(b)
}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

struct Lay {
    /// index of the mapped layer in the model (blk.N)
    layer: usize,
    spec: LayerSpec,
    /// host pointers of the mapped gate, up, down tensors (MoeLayer::backing order)
    host: [*const u8; 3],
    /// device i32 [N_PAIRS]: routed expert ids of the chunk
    ids: DeviceBuf,
    /// sorted unique experts of the chunk
    uniq: Vec<usize>,
}

/// Runs of consecutive ids in a sorted unique list: (first, count).
fn runs(uniq: &[usize]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &e in uniq {
        match out.last_mut() {
            Some((s, c)) if *s + *c == e => *c += 1,
            _ => out.push((e, 1)),
        }
    }
    out
}

fn report(id: &str, desc: &str, copies: usize, bytes: usize, needed: usize, ms: &mut [f64], extra: &str) {
    let med = median(ms);
    let (mn, mx) = (ms.iter().cloned().fold(f64::MAX, f64::min), ms.iter().cloned().fold(f64::MIN, f64::max));
    println!(
        "P5 {{\"id\":\"{id}\",\"desc\":\"{desc}\",\"copies\":{copies},\"bytes_moved\":{bytes},\"bytes_needed\":{needed},\"reps\":{REPS},\"median_ms\":{med:.3},\"min_ms\":{mn:.3},\"max_ms\":{mx:.3},\"gbps_needed_median\":{:.2},\"gbps_moved_median\":{:.2}{extra}}}",
        needed as f64 / (med * 1e-3) / 1e9,
        bytes as f64 / (med * 1e-3) / 1e9
    );
}

fn run_batch(gpu: &Gpu, lays: &[Lay], specs: &[LayerSpec], individual: bool) -> Result<(Vec<f64>, usize), String> {
    let cs = gpu.stream()?;
    let out = gpu.alloc(N_PAIRS * 3 * 8)?;
    let mut ms = Vec::new();
    let mut copies = 0;
    for rep in 0..REPS + 1 {
        let mut cache = ExpertCache::new(gpu, specs, N_EXPERT, slots(), N_PAIRS)?;
        for (i, l) in lays.iter().enumerate() {
            cache.plan_batch(gpu, &cs, i, l.ids.ptr, N_PAIRS, out.ptr)?;
        }
        cs.sync()?;
        dev_sync();
        let t = Instant::now();
        copies = 0;
        for (i, l) in lays.iter().enumerate() {
            if individual {
                cache.fill_batch(gpu, i, Some(l.uniq.len()))?;
                copies += l.uniq.len();
            } else {
                cache.fill_batch(gpu, i, None)?;
                copies += 1;
            }
        }
        dev_sync();
        let el = t.elapsed().as_secs_f64() * 1e3;
        if rep > 0 {
            ms.push(el);
        }
        cache.free(gpu)?;
    }
    Ok((ms, copies))
}

/// Largest per-expert bytes of each projection over the mapped layers (the expert tensors are mixed-quant: sizes differ).
fn max_proj_bytes(specs: &[LayerSpec]) -> [usize; 3] {
    let mut m = [0usize; 3];
    for s in specs {
        for p in 0..3 {
            m[p] = m[p].max(s.bytes[p]);
        }
    }
    m
}

fn run_runs_or_span(gpu: &Gpu, lays: &[Lay], specs: &[LayerSpec], span: bool) -> Result<(Vec<f64>, usize, usize), String> {
    let cs = gpu.stream()?;
    // staging: one full-layer buffer per projection (N_EXPERT experts, host layout, largest layer)
    let mb = max_proj_bytes(specs);
    let stage: Vec<DeviceBuf> = (0..3).map(|p| gpu.alloc(N_EXPERT * mb[p])).collect::<Result<_, _>>()?;
    let mut ms = Vec::new();
    let mut copies = 0;
    let mut moved = 0;
    for rep in 0..REPS + 1 {
        copies = 0;
        moved = 0;
        let t = Instant::now();
        for (i, l) in lays.iter().enumerate() {
            let sp = &specs[i];
            for p in 0..3 {
                let b = sp.bytes[p];
                if span {
                    let (lo, hi) = (*l.uniq.first().unwrap(), *l.uniq.last().unwrap());
                    gpu.h2d_async(stage[p].ptr + (lo * b) as CUdeviceptr, unsafe { l.host[p].add(lo * b) }, (hi - lo + 1) * b, &cs)
                        .map_err(|e| format!("{e} (layer {} p {p} lo {lo} hi {hi} b {b} stage {:#x} host {:?})", l.layer, stage[p].ptr, l.host[p]))?;
                    copies += 1;
                    moved += (hi - lo + 1) * b;
                } else {
                    for (s0, c) in runs(&l.uniq) {
                        gpu.h2d_async(stage[p].ptr + (s0 * b) as CUdeviceptr, unsafe { l.host[p].add(s0 * b) }, c * b, &cs)
                            .map_err(|e| format!("{e} (layer {} p {p} s0 {s0} c {c} b {b} stage {:#x} host {:?})", l.layer, stage[p].ptr, l.host[p]))?;
                        copies += 1;
                        moved += c * b;
                    }
                }
            }
        }
        cs.sync()?;
        dev_sync();
        let el = t.elapsed().as_secs_f64() * 1e3;
        if rep > 0 {
            ms.push(el);
        }
    }
    Ok((ms, copies, moved))
}

fn run_grid_sweep(gpu: &Gpu, lays: &[Lay], specs: &[LayerSpec], g: u32) -> Result<(Vec<f64>, usize), String> {
    let cs = gpu.stream()?;
    let mb = max_proj_bytes(specs);
    let stage: Vec<DeviceBuf> = (0..3).map(|p| gpu.alloc(N_EXPERT * mb[p])).collect::<Result<_, _>>()?;
    // per layer: miss list (expert, slot) with slot = expert id, count, and the 9 x u64 parameter block
    let mut bufs = Vec::new();
    for (i, l) in lays.iter().enumerate() {
        let mut miss: Vec<i32> = Vec::new();
        for &e in &l.uniq {
            miss.push(e as i32);
            miss.push(e as i32);
        }
        let count = [l.uniq.len() as i32];
        let mut prm = [0u64; 9];
        for p in 0..3 {
            prm[p] = specs[i].host[p] as u64;
            prm[3 + p] = stage[p].ptr as u64;
            prm[6 + p] = specs[i].bytes[p] as u64;
        }
        let m = upload(gpu, &cs, as_bytes(&miss))?;
        let c = upload(gpu, &cs, as_bytes(&count))?;
        let pr = upload(gpu, &cs, as_bytes(&prm))?;
        bufs.push((m, c, pr));
    }
    let mut ms = Vec::new();
    for rep in 0..REPS + 1 {
        let t = Instant::now();
        for (m, c, pr) in &bufs {
            gpu.launch("cache", "cache_fill_p", [g, 1, 1], [256, 1, 1], 0, &cs,
                       &[Arg::Ptr(m.ptr), Arg::Ptr(c.ptr), Arg::Ptr(pr.ptr)])?;
        }
        cs.sync()?;
        dev_sync();
        let el = t.elapsed().as_secs_f64() * 1e3;
        if rep > 0 {
            ms.push(el);
        }
    }
    Ok((ms, lays.len()))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ids_path = args.get(1).expect("usage: p5_fill <routing_ids.txt> [mode]");
    let mode = args.get(2).cloned().unwrap_or_else(|| "all".into());

    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let paths = [format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")];
    let mut g = GgufFile::open(&paths).expect("open GGUF");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("GPU");
    let first = hp.n_layer - MAPPED;
    let s = gpu.stream().unwrap();

    // routing ids of the chunk (prefill positions 0..511)
    let text = std::fs::read_to_string(ids_path).expect("read routing ids");
    let mut routing: Vec<Option<Vec<i32>>> = vec![None; hp.n_layer];
    for line in text.lines() {
        let mut it = line.split_whitespace();
        if it.next() != Some("L") {
            continue;
        }
        let l: usize = it.next().unwrap().parse().unwrap();
        let ids: Vec<i32> = it.map(|x| x.parse().unwrap()).collect();
        assert_eq!(ids.len(), N_PAIRS, "layer {l}: expected {N_PAIRS} ids");
        routing[l] = Some(ids);
    }

    let mut lays: Vec<Lay> = Vec::new();
    let mut keep: Vec<MoeLayer> = Vec::new();
    for layer in first..hp.n_layer {
        let ml = MoeLayer::load_with(&gpu, &mut g, layer, &hp, true).expect("mapped layer");
        let spec = LayerSpec::from_moe(&ml);
        let host = [ml.backing[0].host as *const u8, ml.backing[1].host as *const u8, ml.backing[2].host as *const u8];
        let ids = routing[layer].clone().expect("routing for mapped layer");
        let mut uniq: Vec<usize> = ids.iter().map(|&e| e as usize).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let ids_dev = upload(&gpu, &s, as_bytes(&ids)).expect("ids");
        lays.push(Lay { layer, spec, host, ids: ids_dev, uniq });
        keep.push(ml);
    }
    let specs: Vec<LayerSpec> = lays.iter().map(|l| l.spec).collect();
    // expert bytes differ per layer (mixed quantization): needed bytes = sum over layers of unique experts x that layer's bytes
    let ebs: Vec<usize> = specs.iter().map(|s| s.expert_bytes()).collect();
    let per_layer: Vec<usize> = lays.iter().map(|l| l.uniq.len()).collect();
    let uniq_total: usize = per_layer.iter().sum();
    let needed: usize = per_layer.iter().zip(&ebs).map(|(u, e)| u * e).sum();
    println!(
        "P5 {{\"id\":\"chunk\",\"desc\":\"cold 512-token chunk, mapped layers {first}..{}\",\"mapped_layers\":{},\"slots_per_layer\":{},\"expert_bytes_per_layer\":{:?},\"unique_per_layer\":{:?},\"unique_total\":{uniq_total},\"needed_bytes\":{needed},\"needed_GB\":{:.3},\"layers_with_unique_gt_180\":{}}}",
        hp.n_layer - 1, lays.len(), slots(), ebs, per_layer,
        needed as f64 / 1e9, per_layer.iter().filter(|&&u| u > 180).count()
    );

    let want = |m: &str| mode == "all" || mode == m;
    if want("batch") {
        let (mut ms, copies) = run_batch(&gpu, &lays, &specs, false).expect("batch");
        let grid = std::env::var("ENGRAMMER_FILL_GRID").unwrap_or_else(|_| "4 (default)".into());
        report("i_engine_fill_batch", "ExpertCache::fill_batch: one launch per layer (cache_fill_p unless ENGRAMMER_FILL_GRID)",
               copies, needed, needed, &mut ms, &format!(",\"fill_grid\":\"{grid}\""));
    }
    if want("individual") {
        let (mut ms, copies) = run_batch(&gpu, &lays, &specs, true).expect("individual");
        report("i_individual", "ExpertCache::fill_batch(Some(n)): one cache_fill_one launch per missed expert",
               copies, needed, needed, &mut ms, "");
    }
    if want("runs") {
        let (mut ms, copies, moved) = run_runs_or_span(&gpu, &lays, &specs, false).expect("runs");
        report("ii_range_copy_runs", "cudaMemcpyAsync H2D from mapped host: one copy per run of consecutive missed ids per projection",
               copies, moved, needed, &mut ms, "");
    }
    if want("span") {
        let (mut ms, copies, moved) = run_runs_or_span(&gpu, &lays, &specs, true).expect("span");
        report("ii_range_copy_span", "cudaMemcpyAsync H2D: one copy per layer per projection over min..max missed id",
               copies, moved, needed, &mut ms, "");
    }
    if want("grid_sweep") {
        for gb in [1u32, 2, 4, 8, 16, 32, 64, 128, 328] {
            let (mut ms, copies) = run_grid_sweep(&gpu, &lays, &specs, gb).expect("grid");
            report(&format!("iii_kernel_mapped_G{gb}"), "cache_fill_p kernel reads mapped memory, G blocks, one launch per layer",
                   copies, needed, needed, &mut ms, &format!(",\"blocks\":{gb}"));
        }
    }
    drop(keep);
}
