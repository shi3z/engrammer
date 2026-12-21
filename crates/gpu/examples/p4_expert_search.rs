//! P4: per-call time of the expert search stage and of the whole batched MoE stage, and host syncs / launches per call,
//! at T = 512 (th = MOE_PREFILL_TH, the prefill setting) and B = 24 (th = 4, the decode-batch setting), for a resident layer
//! (0) and a host-mapped layer (38) through a 128-slot LRU cache. CUDA events around the stage marks of
//! `moe_b::forward_marked`; `runtime::stats` deltas around the call (the call itself enqueues only, so the deltas are the
//! hot path's own syncs and launches). Medians of 20 calls after one warm-up; fresh random inputs each call.
//! Search stage = `group` (mb_group) + `search` (the whole-call device search, after-change code) + every `issue` delta (before:
//! wave ids, lookup, order and fill launch of each wave; after: the fill launch of each wave).
//! Output: a JSON fragment for one label, written to the path given as the first argument; the label is the second.
//! Run: flock $CLAUDE_JOB_DIR/tmp/gpu.lock timeout 900 ./target/release/examples/p4_expert_search <out.json> <label>
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{stats, Event, Gpu};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::expert_cache::{ExpertCache, LayerSpec};
use engrammer_gpu::moe_b::{self, MoeBScratch};
use engrammer_gpu::moe::MoeLayer;
use engrammer_gpu::prefill::MOE_PREFILL_TH;
use engrammer_model::hparams::Hparams;

const D: usize = 2048;
const MAXB: usize = 512;
const SLOTS: usize = 128;
const ITERS: usize = 21; // first call is the warm-up
const TH_B24: u32 = 4;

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

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[derive(Default)]
struct Run {
    total: Vec<f64>,
    search: Vec<f64>,
    fill_wait: Vec<f64>,
    expert: Vec<f64>,
    syncs: Vec<u64>,
    launches: Vec<u64>,
    waves: Vec<usize>,
    by_name: Vec<(&'static str, Vec<f64>)>,
}

/// Times `ITERS` calls of the batched MoE for `b` tokens (`cache` = Some for the host-mapped layer).
#[allow(clippy::too_many_arguments)]
fn measure(gpu: &Gpu, l: &MoeLayer, sc: &MoeBScratch, mut cache: Option<&mut ExpertCache>, dx: &DeviceBuf, dout: &DeviceBuf,
           b: usize, th: u32, s: &engrammer_backend_cuda::runtime::Stream, seed: u32) -> Run {
    let mut r = Run::default();
    for it in 0..ITERS {
        let host = lcg_vec(b * D, seed.wrapping_add(it as u32 * 7919));
        upload_into(gpu, dx, &host);
        let mut evs: Vec<Event> = vec![Event::new().unwrap()];
        let mut names: Vec<&'static str> = Vec::new();
        evs[0].record(s).unwrap();
        let before = stats::snapshot();
        {
            let mut mark = |name: &'static str| {
                names.push(name);
                let e = Event::new().unwrap();
                e.record(s).unwrap();
                evs.push(e);
            };
            let c = cache.as_deref_mut().map(|c| (c, 0usize));
            moe_b::forward_marked(gpu, l, sc, c, dx.ptr, dout.ptr, b, th, s, &mut mark).unwrap();
        }
        let after = stats::snapshot();
        evs.last().unwrap().synchronize().unwrap();
        if it == 0 {
            continue;
        }
        let mut search = 0.0f64;
        let mut fill_wait = 0.0f64;
        let mut expert = 0.0f64;
        let mut waves = 0usize;
        let mut by: Vec<(&'static str, f64)> = Vec::new();
        for i in 0..names.len() {
            let dt = evs[i + 1].elapsed_ms(&evs[i]).unwrap() as f64;
            let nm = names[i];
            match nm {
                "group" | "search" | "issue" => search += dt,
                "fill_wait" => fill_wait += dt,
                "gate_up" | "down" => expert += dt,
                _ => {}
            }
            if nm == "issue" {
                waves += 1;
            }
            match by.iter_mut().find(|(n, _)| *n == nm) {
                Some(e) => e.1 += dt,
                None => by.push((nm, dt)),
            }
        }
        r.total.push(evs.last().unwrap().elapsed_ms(&evs[0]).unwrap() as f64);
        r.search.push(search);
        r.fill_wait.push(fill_wait);
        r.expert.push(expert);
        r.syncs.push(after.syncs - before.syncs);
        r.launches.push(after.launches - before.launches);
        r.waves.push(waves);
        for (nm, v) in by {
            match r.by_name.iter_mut().find(|(n, _)| *n == nm) {
                Some(e) => e.1.push(v),
                None => r.by_name.push((nm, vec![v])),
            }
        }
    }
    r
}

fn json_run(name: &str, b: usize, th: u32, r: &Run, slots: usize) -> String {
    let stages: Vec<String> = r.by_name.iter().map(|(n, v)| format!("\"{n}\": {:.4}", median(v.clone()))).collect();
    format!(
        "    {{\"layer\": \"{name}\", \"T_or_B\": {b}, \"th\": {th}, \"slots\": {slots}, \"calls\": {}, \
         \"total_ms\": {:.4}, \"search_ms\": {:.4}, \"fill_wait_ms\": {:.4}, \"expert_gemm_ms\": {:.4}, \
         \"waves_per_call\": {:.2}, \"host_syncs_per_call\": {:.2}, \"launches_per_call\": {:.1}, \
         \"stages_ms\": {{{}}}}}",
        r.total.len(), median(r.total.clone()), median(r.search.clone()), median(r.fill_wait.clone()),
        median(r.expert.clone()), r.waves.iter().sum::<usize>() as f64 / r.waves.len().max(1) as f64,
        r.syncs.iter().sum::<u64>() as f64 / r.syncs.len().max(1) as f64,
        r.launches.iter().sum::<u64>() as f64 / r.launches.len().max(1) as f64,
        stages.join(", ")
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_path = PathBuf::from(args.get(1).expect("usage: p4_expert_search <out.json> <label>"));
    let label = args.get(2).cloned().unwrap_or_else(|| "run".into());
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let dx = gpu.alloc(MAXB * D * 4).unwrap();
    let dout = gpu.alloc(MAXB * D * 4).unwrap();
    let mut rows: Vec<String> = Vec::new();

    let l0 = MoeLayer::load(&gpu, &mut g, 0, &hp).expect("layer 0");
    let sc0 = MoeBScratch::new(&gpu, &l0, MAXB).unwrap();
    for &(b, th) in &[(512usize, MOE_PREFILL_TH), (24usize, TH_B24)] {
        let r = measure(&gpu, &l0, &sc0, None, &dx, &dout, b, th, &s, 1000 + b as u32);
        eprintln!("resident b={b}: total {:.3} search {:.3} syncs {:?}", median(r.total.clone()), median(r.search.clone()), r.syncs.first());
        rows.push(json_run("resident layer 0", b, th, &r, 0));
    }
    l0.free(&gpu).unwrap();

    let l38 = MoeLayer::load_with(&gpu, &mut g, 38, &hp, true).expect("layer 38 mapped");
    let spec = LayerSpec::from_moe(&l38);
    let sc38 = MoeBScratch::new(&gpu, &l38, MAXB).unwrap();
    for &(b, th) in &[(512usize, MOE_PREFILL_TH), (24usize, TH_B24)] {
        let mut c = ExpertCache::new(&gpu, &[spec], 256, SLOTS, MAXB * 8).expect("cache");
        let r = measure(&gpu, &l38, &sc38, Some(&mut c), &dx, &dout, b, th, &s, 2000 + b as u32);
        eprintln!("mapped b={b}: total {:.3} search {:.3} fill_wait {:.3} syncs {:?} waves {:?}", median(r.total.clone()),
                  median(r.search.clone()), median(r.fill_wait.clone()), r.syncs.first(), r.waves.first());
        rows.push(json_run("mapped layer 38", b, th, &r, SLOTS));
        c.free(&gpu).unwrap();
    }
    l38.free(&gpu).unwrap();

    let json = format!("{{\n  \"label\": \"{label}\",\n  \"runs\": [\n{}\n  ]\n}}\n", rows.join(",\n"));
    std::fs::write(&out_path, json).expect("write json");
    eprintln!("wrote {}", out_path.display());
}
