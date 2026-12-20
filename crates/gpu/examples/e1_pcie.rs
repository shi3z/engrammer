//! E1 per-layer PCIe and mapped-expert sampling (mapped-10 configuration). For each B: 16 warm-up steps, 16 timed steps
//! (no debug reads), then SAMPLE_STEPS steps with a host read at each step boundary of every mapped layer's miss list
//! (`ExpertCache::last_misses`, the most recent call of that layer) and of the last fill's duration (`last_fill_ms`),
//! then PROFILE_STEPS steps with the host-synced stage marks (`set_profiling`), which include `fill_wait` (exposed
//! transfer wait on the compute stream) and the MoE marks (resident and mapped layers share names at B > 8).
//! Output: one `CFG {json}` line, then one `ROW {json}` per B. Waves per layer = ceil(B*8 / slots): the miss list is the
//! last wave only, so sampled misses are exact only when waves == 1 (flagged in the output).
//! Usage: e1_pcie <mapped_expert_layers> [B,B,...]   Env: SAMPLE_STEPS (8), PROFILE_STEPS (8), ENGRAMMER_GGUF_DIR.
use std::path::PathBuf;
use std::time::Instant;

use engrammer_backend_cuda::runtime::stats;
use engrammer_gpu::forward::{GpuModel, Limits, Sequence};

const CTX: usize = 64;
const WARM: usize = 16;
const STEPS: usize = 16;
const NU: usize = 8;

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn prefill(m: &mut GpuModel, j: usize) -> Result<(Sequence, u32), String> {
    let p: Vec<u32> = (0..CTX).map(|k| ((j * 7919 + k * 104729) % 200_000 + 100) as u32).collect();
    let mut s = m.new_sequence()?;
    let l = m.forward(&mut s, &p)?;
    Ok((s, argmax(&l)))
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mapped: usize = args.get(1).expect("usage: e1_pcie <mapped> [B,..]").parse().unwrap();
    let bs: Vec<usize> = args.get(2).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![1, 8, 16, 24, 32]);
    let sample_steps = env_usize("SAMPLE_STEPS", 8);
    let prof_steps = env_usize("PROFILE_STEPS", 8);
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 80, mapped_expert_layers: mapped };
    let mut m = GpuModel::open(&shards, 0, limits).expect("open");
    m.prepare_batched(32).expect("prepare_batched");
    let (pair_bytes, n_cache, slots) = {
        let c = m.expert_cache.as_ref().expect("cache");
        let n = c.n_layers();
        (c.spec(0).expert_bytes(), n, c.n_slots())
    };
    println!("CFG {{\"mapped\":{mapped},\"cache_layers\":{n_cache},\"slots\":{slots},\"pair_bytes\":{pair_bytes},\"ctx\":{CTX},\"warm\":{WARM},\"timed\":{STEPS},\"sample_steps\":{sample_steps},\"profile_steps\":{prof_steps}}}");

    for &b in &bs {
        let mut seqs: Vec<Sequence> = Vec::new();
        let mut toks: Vec<u32> = Vec::new();
        for j in 0..b {
            let (s, t) = prefill(&mut m, j).expect("prefill");
            seqs.push(s);
            toks.push(t);
        }
        let step = |m: &mut GpuModel, seqs: &mut Vec<Sequence>, toks: &mut Vec<u32>| -> Result<(), String> {
            let mut refs: Vec<&mut Sequence> = seqs.iter_mut().collect();
            *toks = m.decode_step_batched(&mut refs, toks, None)?;
            Ok(())
        };
        let res: Result<(), String> = (|| {
            for _ in 0..WARM {
                step(&mut m, &mut seqs, &mut toks)?;
            }
            // timed pass: no debug reads
            m.expert_cache.as_ref().unwrap().reset_counters(&m.gpu)?;
            let s0 = stats::snapshot();
            let t0 = Instant::now();
            for _ in 0..STEPS {
                step(&mut m, &mut seqs, &mut toks)?;
            }
            let dt = t0.elapsed().as_secs_f64();
            let s1 = stats::snapshot();
            let (hits, misses) = m.expert_cache.as_ref().unwrap().counters(&m.gpu)?;
            let waves = (b * NU).min(256).div_ceil(slots);
            // sampling pass: host reads at each step boundary
            let mut per_step: Vec<(Vec<usize>, f32)> = Vec::new();
            for _ in 0..sample_steps {
                step(&mut m, &mut seqs, &mut toks)?;
                let c = m.expert_cache.as_ref().unwrap();
                let mut v = Vec::with_capacity(n_cache);
                for ci in 0..n_cache {
                    v.push(c.last_misses(&m.gpu, ci)?.len());
                }
                let fill = c.last_fill_ms()?;
                per_step.push((v, fill));
            }
            // profile pass: stage marks with host syncs
            m.set_profiling(true)?;
            for _ in 0..prof_steps {
                step(&mut m, &mut seqs, &mut toks)?;
            }
            let stages = m.take_profile()?;
            m.set_profiling(false)?;
            let st: Vec<String> = stages.iter().map(|(n, v)| format!("\"{n}\":{:.4}", v / prof_steps as f64)).collect();
            let sampled: Vec<String> = per_step.iter().map(|(v, f)| format!("{{\"misses_per_layer\":{:?},\"last_fill_ms\":{f:.4}}}", v)).collect();
            let (free, total) = m.vram_free_total();
            println!("ROW {{\"B\":{b},\"waves\":{waves},\"step_ms_mean\":{:.4},\"tok_s_total\":{:.3},\"hits_per_step\":{:.2},\"misses_per_step_global\":{:.2},\"launches_per_step\":{:.1},\"syncs_per_step\":{:.2},\"free_mib\":{},\"total_mib\":{},\"sampled\":[{}],\"stages\":{{{}}}}}",
                dt * 1000.0 / STEPS as f64, (b * STEPS) as f64 / dt,
                hits as f64 / STEPS as f64, misses as f64 / STEPS as f64,
                (s1.launches - s0.launches) as f64 / STEPS as f64, (s1.syncs - s0.syncs) as f64 / STEPS as f64,
                free >> 20, total >> 20, sampled.join(","), st.join(","));
            Ok(())
        })();
        if let Err(e) = res {
            println!("ERR {{\"B\":{b},\"msg\":{:?}}}", e);
        }
        for s in seqs.drain(..) {
            m.release_sequence(s).expect("release");
        }
    }
}
