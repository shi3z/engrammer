//! Prefill MoE stage alone, T tokens per layer (default 512), every layer of the model.
//! The MoE input of each layer is the real activation of a prefill of the same T tokens (captured with
//! `GpuModel::moe_capture`), so the routing is the model's own. Each layer's MoE runs through the prefill chunking
//! (`MOE_CHUNK` rows per call for resident layers, `MOE_CHUNK_CACHED` through the expert cache for host-mapped layers).
//! Per layer: median over `reps` CUDA-event timings (after one warm-up; mapped layers therefore run with their cache
//! state of the previous pass). For layers 0 (resident) and the last layer (mapped): the stage breakdown (median per
//! stage name over the reps), and the routing statistics (unique experts per chunk, pairs per expert) from one
//! counting pass. JSON on stdout.
//! Usage: moe_prefill_bench [T=512] [reps=10]. Env: ENGRAMMER_GGUF_DIR, MOE_SLOTS (expert slots per mapped layer, 180),
//! MOE_MAPPED (mapped layers, 18). Run: flock $CLAUDE_JOB_DIR/tmp/gpu.lock timeout 900 target/release/examples/moe_prefill_bench
use std::collections::BTreeMap;
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::Event;
use engrammer_gpu::forward::{GpuModel, Limits, Sizing};

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Stage times of one timed pass: (name, ms) summed over the repeated names, in order of first appearance.
fn stage_times(marks: &[(&'static str, Event)]) -> Vec<(&'static str, f32)> {
    let mut out: Vec<(&'static str, f32)> = Vec::new();
    for w in marks.windows(2) {
        let ms = w[1].1.elapsed_ms(&w[0].1).unwrap_or(0.0);
        match out.iter_mut().find(|(n, _)| *n == w[1].0) {
            Some(e) => e.1 += ms,
            None => out.push((w[1].0, ms)),
        }
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t: usize = a.get(1).map(|v| v.parse().unwrap()).unwrap_or(512);
    let reps: usize = a.get(2).map(|v| v.parse().unwrap()).unwrap_or(10);
    let mapped = env_usize("MOE_MAPPED", 18);
    let slots = env_usize("MOE_SLOTS", 180);
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: 1024, page_size: 128, kv_pages: 16, mapped_expert_layers: mapped };
    let sizing = Sizing { expert_slots: Some(slots), ..Sizing::default() };
    let mut m = GpuModel::open_sized(&shards, 0, limits, sizing).expect("open");
    let n_layer = m.hp.n_layer;
    let d = m.hp.n_embd;

    // real activations: one prefill of t tokens with the MoE inputs captured per layer. MOE_ALT=1 also captures a second,
    // different prompt; the timed reps then alternate between the two (so the expert cache sees misses, not only a
    // repeated routing).
    let alt = env_usize("MOE_ALT", 0) == 1;
    let capture = |m: &mut GpuModel, prompt: &[u32]| -> Vec<Vec<f32>> {
        let mut seq = m.new_sequence().expect("seq");
        m.moe_capture = Some(Vec::new());
        m.forward(&mut seq, prompt).expect("capture");
        let cap = m.moe_capture.take().expect("capture");
        m.release_sequence(seq).expect("release");
        cap
    };
    let prompt: Vec<u32> = (0..t as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let cap = capture(&mut m, &prompt);
    assert_eq!(cap.len(), n_layer);
    let cap_b = if alt {
        let p2: Vec<u32> = (0..t as u32).map(|i| 2000 + (i * 104729 + 13) % 50000).collect();
        capture(&mut m, &p2)
    } else {
        Vec::new()
    };

    let x = m.gpu.alloc(t * d * 4).expect("x");
    let out = m.gpu.alloc(t * d * 4).expect("out");

    let mut layer_json = Vec::new();
    let mut resident_ms = Vec::new();
    let mut mapped_ms = Vec::new();
    let mut stage_json = Vec::new();
    for il in 0..n_layer {
        m.bench_upload(x.ptr, &cap[il]).expect("upload");
        if let Some(c) = m.expert_cache.as_ref() {
            c.reset_counters(&m.gpu).expect("reset");
        }

        // warm-up, then the timed reps
        let _ = m.bench_moe_timed(il, t, x.ptr, out.ptr).expect("warm");
        let mut ms_all = Vec::new();
        let mut stage_runs: Vec<Vec<(&'static str, f32)>> = Vec::new();
        let mut is_mapped = false;
        for r in 0..reps {
            if alt && r % 2 == 1 {
                m.bench_upload(x.ptr, &cap_b[il]).expect("upload b");
            } else if alt {
                m.bench_upload(x.ptr, &cap[il]).expect("upload a");
            }
            let (mp, marks) = m.bench_moe_timed(il, t, x.ptr, out.ptr).expect("timed");
            is_mapped = mp;
            marks.last().unwrap().1.synchronize().expect("sync");
            ms_all.push(marks.last().unwrap().1.elapsed_ms(&marks[0].1).expect("elapsed"));
            stage_runs.push(stage_times(&marks));
        }
        if is_mapped {
            mapped_ms.push(median(ms_all.clone()));
        } else {
            resident_ms.push(median(ms_all.clone()));
        }
        let ms_med = median(ms_all.clone());
        layer_json.push(format!("{{\"il\":{il},\"mapped\":{is_mapped},\"ms_median\":{ms_med:.3},\"ms_min\":{:.3},\"ms_max\":{:.3}}}",
            ms_all.iter().cloned().fold(f32::MAX, f32::min), ms_all.iter().cloned().fold(0f32, f32::max)));

        if il == 0 || il == n_layer - 1 {
            // stage medians over the reps
            let mut names: BTreeMap<&'static str, Vec<f32>> = BTreeMap::new();
            let mut order: Vec<&'static str> = Vec::new();
            for run in &stage_runs {
                for (n, v) in run {
                    if !order.contains(n) {
                        order.push(n);
                    }
                    names.entry(n).or_default().push(*v);
                }
            }
            let parts: Vec<String> = order.iter().map(|n| format!("\"{n}\":{:.3}", median(names[n].clone()))).collect();
            stage_json.push(format!("{{\"il\":{il},\"mapped\":{is_mapped},\"stages_ms_median\":{{{}}}}}", parts.join(",")));

            // cache counters of the timed reps (per pass), then the routing statistics of one counting pass
            let cache_json = match m.expert_cache.as_ref() {
                Some(c) if is_mapped => {
                    let f = c.fill_counters(&m.gpu).expect("counters");
                    let n = (reps + 1) as u64;   // warm-up pass included
                    format!("{{\"passes\":{},\"per_pass_pair_hits\":{},\"per_pass_pair_misses\":{},\"per_pass_unique_fills\":{},\"per_pass_host_served\":{}}}",
                            reps + 1, f[0] / n, f[1] / n, f[2] / n, f[3] / n)
                }
                _ => "null".to_string(),
            };
            let counts = m.bench_moe_counts(il, t, x.ptr, out.ptr).expect("counts");
            let mut uniq_per_chunk = Vec::new();
            let mut per_expert = Vec::new();
            let mut pairs_total = 0usize;
            for c in &counts {
                let act: Vec<i32> = c.iter().cloned().filter(|&v| v > 0).collect();
                uniq_per_chunk.push(act.len());
                pairs_total += act.iter().map(|&v| v as usize).sum::<usize>();
                per_expert.extend(act);
            }
            let mut sorted = per_expert.clone();
            sorted.sort();
            let p = |q: f64| -> i32 { sorted[((sorted.len() - 1) as f64 * q) as usize] };
            let mean_pairs = pairs_total as f64 / per_expert.len() as f64;
            let max_count = sorted.last().cloned().unwrap_or(0);
            let chunks = counts.len();
            let mean_uniq = uniq_per_chunk.iter().sum::<usize>() as f64 / chunks as f64;
            stage_json.push(format!(
                "{{\"il\":{il},\"cache_counters_pass\":{cache_json},\"routing\":{{\"chunks\":{chunks},\"pairs\":{pairs_total},\"unique_experts_per_chunk_mean\":{mean_uniq:.1},\"unique_experts_per_chunk_min\":{},\"unique_experts_per_chunk_max\":{},\"pairs_per_active_expert_mean\":{mean_pairs:.2},\"pairs_per_active_expert_p50\":{},\"pairs_per_active_expert_p90\":{},\"pairs_per_active_expert_max\":{max_count},\"expert_gemm_items_per_chunk_mean\":{:.1}}}}}",
                uniq_per_chunk.iter().min().unwrap_or(&0),
                uniq_per_chunk.iter().max().unwrap_or(&0),
                p(0.5),
                p(0.9),
                2.0 * mean_uniq
            ));
        }
        eprintln!("layer {il} mapped={is_mapped} median {ms_med:.3} ms");
    }

    let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
    println!("{{\"bench\":\"moe_prefill\",\"t\":{t},\"reps\":{reps},\"mapped_layers\":{mapped},\"expert_slots\":{slots},\"n_layer\":{n_layer},");
    println!("\"resident_ms_mean\":{:.3},\"mapped_ms_mean\":{:.3},\"resident_layers\":{},\"mapped_layers_n\":{},", mean(&resident_ms),
             mean(&mapped_ms), resident_ms.len(), mapped_ms.len());
    println!("\"layers\":[{}],", layer_json.join(","));
    println!("\"stages\":[{}]}}", stage_json.join(","));
}
