//! Prefix-checkpoint checks on the GPU at scheduler level (exact token ids): output identity, copy-on-write, cost.
//!
//! Usage: ckpt_check identity [sizes...]   (default 2048 8192 32768)
//!        ckpt_check cow                    (8192 context, prefix 4096, two suffixes)
//!        ckpt_check cost                   (store / restore time and VRAM per size, then LRU eviction under a budget)
//! Output: one JSON object per line on stdout. Env ENGRAMMER_GGUF_DIR. Run under the GPU lock.
//!
//! identity: uncached run of prompt F = P ++ S (budget 0), then a store of P (a request with prompt P and max_new 1
//! stores the state after P), then F again restored from the checkpoint. Greedy ids must be identical for 64 tokens.
//! The prefix length is a multiple of the chunk so that the chunk boundaries of the two runs coincide.
use std::path::PathBuf;

use engrammer_gpu::forward::{GpuModel, Limits, Sizing};
use engrammer_gpu::sched::{Finished, Request, SchedConfig, Scheduler, MIB};

const CHUNK: usize = 512;
const PS: usize = 128;
const KV_PAGES: usize = 1024;
const MAX_NEW: usize = 64;
const MAPPED: usize = 18;
const GIB_BUDGET: usize = 16384 * MIB;

fn gen(seed: usize, len: usize) -> Vec<u32> {
    (0..len).map(|k| ((seed * 7919 + k * 104729) % 200_000 + 100) as u32).collect()
}

fn shards() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ]
}

/// Runs the given requests (id, prompt, max_new) to completion, alone or together. Returns them sorted by id.
fn run(sched: &mut Scheduler, m: &mut GpuModel, reqs: Vec<(u64, Vec<u32>, usize)>) -> Result<Vec<Finished>, String> {
    for (id, prompt, max_new) in reqs {
        sched.submit(m, Request { id, prompt, max_new })?;
    }
    let mut out = Vec::new();
    while !sched.is_idle() {
        sched.step(m)?;
        out.extend(sched.take_finished());
    }
    out.sort_by_key(|f| f.id);
    Ok(out)
}

fn ttft_ms(f: &Finished) -> f64 {
    (f.first_token - f.arrived).as_secs_f64() * 1e3
}

/// Index of the first differing id, or None when identical (lengths included).
fn first_divergence(a: &[u32], b: &[u32]) -> Option<usize> {
    (0..a.len().max(b.len())).find(|&i| a.get(i) != b.get(i))
}

fn free_mib(m: &GpuModel) -> usize {
    m.vram_free_total().0 / MIB
}

fn json_str(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Tier under test: env CKPT_TIER = gpu | host (default) | ssd; ssd files go to env CKPT_SSD_DIR.
fn set_tier(sched: &mut Scheduler) {
    let tier = std::env::var("CKPT_TIER").unwrap_or_else(|_| "host".into());
    sched.cfg.ckpt_budget = 0;
    sched.cfg.ckpt_gpu_budget = 0;
    sched.cfg.ckpt_ssd_budget = 0;
    sched.cfg.ckpt_ssd_dir = None;
    match tier.as_str() {
        "gpu" => sched.cfg.ckpt_gpu_budget = GIB_BUDGET,
        "ssd" => {
            sched.cfg.ckpt_ssd_budget = GIB_BUDGET;
            sched.cfg.ckpt_ssd_dir = std::env::var("CKPT_SSD_DIR").ok().map(std::path::PathBuf::from);
        }
        _ => sched.cfg.ckpt_budget = GIB_BUDGET,
    }
}

/// Store the state after `prefix` (a request with max_new 1 consumes exactly the prompt).
fn store_prefix(sched: &mut Scheduler, m: &mut GpuModel, id: u64, prefix: &[u32]) -> Result<(), String> {
    set_tier(sched);
    run(sched, m, vec![(id, prefix.to_vec(), 1)])?;
    sched.cfg.ckpt_budget = 0;
    sched.cfg.ckpt_gpu_budget = 0;
    sched.cfg.ckpt_ssd_budget = 0;
    Ok(())
}

fn new_model() -> Result<(GpuModel, Scheduler), String> {
    let limits = Limits { max_tokens: CHUNK, page_size: PS, kv_pages: KV_PAGES, mapped_expert_layers: MAPPED };
    let mut m = GpuModel::open_sized(&shards(), 0, limits, Sizing { expert_slots: None, ..Default::default() })?;
    m.prepare_batched(8)?;
    let cfg = SchedConfig {
        b_max: 8,
        vram_floor: 24 * MIB,
        seq_vram_bytes: 64 * MIB,
        chunk: CHUNK,
        prefill_budget: CHUNK,
        stop_ids: Vec::new(),
        ckpt_budget: 0,
        ..Default::default()
    };
    eprintln!("tier under test: {}", std::env::var("CKPT_TIER").unwrap_or_else(|_| "host".into()));
    Ok((m, Scheduler::new(cfg)))
}

fn identity(sizes: &[usize]) -> Result<bool, String> {
    let (mut m, mut sched) = new_model()?;
    let mut all_ok = true;
    for &n in sizes {
        let p = n / 2;
        assert!(p % CHUNK == 0, "prefix must be a chunk multiple");
        let prefix = gen(n, p);
        let mut full = prefix.clone();
        full.extend(gen(n + 1, n - p));

        sched.cfg.ckpt_budget = 0;
        let a = run(&mut sched, &mut m, vec![(1, full.clone(), MAX_NEW)])?.remove(0);
        let hits0 = sched.stats.checkpoint_hits;
        store_prefix(&mut sched, &mut m, 2, &prefix)?;
        let (ck_n, ck_bytes) = sched.checkpoint_info();
        let b = run(&mut sched, &mut m, vec![(3, full.clone(), MAX_NEW)])?.remove(0);
        let hit = sched.stats.checkpoint_hits - hits0;
        let div = first_divergence(&a.tokens, &b.tokens);
        let ok = div.is_none() && hit == 1 && a.tokens.len() == MAX_NEW;
        all_ok &= ok;
        println!("{{\"check\":\"identity\",\"n\":{n},\"prefix\":{p},\"generated\":{},\"identical\":{},\"first_divergence\":{},\"checkpoint_hit\":{},\"checkpoints\":{ck_n},\"checkpoint_bytes\":{ck_bytes},\"ttft_uncached_ms\":{:.1},\"ttft_restored_ms\":{:.1},\"restore_ms_total\":{:.2},\"store_ms_total\":{:.2}}}",
                 b.tokens.len(), div.is_none(), div.map(|i| i.to_string()).unwrap_or("null".into()), hit == 1,
                 ttft_ms(&a), ttft_ms(&b), sched.stats.checkpoint_restore_ms, sched.stats.checkpoint_store_ms);
        sched.clear_checkpoints(&m)?;
    }
    Ok(all_ok)
}

fn cow() -> Result<bool, String> {
    let (mut m, mut sched) = new_model()?;
    let prefix = gen(77, 4096);
    let mut f1 = prefix.clone();
    f1.extend(gen(78, 256));
    let mut f2 = prefix.clone();
    f2.extend(gen(79, 256));
    sched.cfg.ckpt_budget = 0;
    let ref1 = run(&mut sched, &mut m, vec![(1, f1.clone(), MAX_NEW)])?.remove(0).tokens;
    let ref2 = run(&mut sched, &mut m, vec![(2, f2.clone(), MAX_NEW)])?.remove(0).tokens;
    store_prefix(&mut sched, &mut m, 3, &prefix)?;
    let (ck_n, _) = sched.checkpoint_info();
    // budget 0 from here: no new checkpoints, so the only candidate for every restore is `prefix`
    // two runs from the same checkpoint, sharing the batch
    let both = run(&mut sched, &mut m, vec![(10, f1.clone(), MAX_NEW), (11, f2.clone(), MAX_NEW)])?;
    // a third run from the checkpoint after the two
    let third = run(&mut sched, &mut m, vec![(12, f1.clone(), MAX_NEW)])?.remove(0);
    let c1 = &both[0].tokens;
    let c2 = &both[1].tokens;
    let ok1 = c1 == &ref1;
    let ok2 = c2 == &ref2;
    let ok3 = third.tokens == ref1;
    let hits = sched.stats.checkpoint_hits;
    let ok = ok1 && ok2 && ok3 && ck_n == 1 && hits == 3;
    println!("{{\"check\":\"cow\",\"prefix\":{},\"suffix\":256,\"generated\":{MAX_NEW},\"checkpoints\":{ck_n},\"hits\":{hits},\"concurrent_run1_matches_uncached\":{ok1},\"concurrent_run2_matches_uncached\":{ok2},\"third_run_matches_uncached\":{ok3},\"first_divergence_run1\":{},\"first_divergence_third\":{}}}",
             prefix.len(), first_divergence(&ref1, c1).map(|i| i.to_string()).unwrap_or("null".into()),
             first_divergence(&ref1, &third.tokens).map(|i| i.to_string()).unwrap_or("null".into()));
    sched.clear_checkpoints(&m)?;
    Ok(ok)
}

fn cost(sizes: &[usize]) -> Result<bool, String> {
    let (mut m, mut sched) = new_model()?;
    let mut rows = Vec::new();
    for &n in sizes {
        sched.clear_checkpoints(&m)?;
        let free0 = free_mib(&m);
        let store0 = sched.stats.checkpoint_store_ms;
        let prefix = gen(n + 3, n);
        store_prefix(&mut sched, &mut m, 1, &prefix)?;
        let (_, bytes) = sched.checkpoint_info();
        let free1 = free_mib(&m);
        let store_ms = sched.stats.checkpoint_store_ms - store0;
        // restore: prefix + 256 new tokens
        let restore0 = sched.stats.checkpoint_restore_ms;
        let mut full = prefix.clone();
        full.extend(gen(n + 4, 256));
        let r = run(&mut sched, &mut m, vec![(2, full, 8)])?.remove(0);
        let restore_ms = sched.stats.checkpoint_restore_ms - restore0;
        rows.push(format!("{{\"check\":\"cost\",\"prefix\":{n},\"checkpoint_mib\":{:.1},\"vram_free_before_mib\":{free0},\"vram_free_after_store_mib\":{free1},\"store_ms\":{store_ms:.1},\"restore_ms\":{restore_ms:.2},\"ttft_restored_ms\":{:.1}}}",
                          bytes as f64 / MIB as f64, ttft_ms(&r)));
        println!("{}", rows.last().expect("row"));
    }
    // LRU eviction: a budget of 2.5 checkpoints of the first size, five prefixes stored in turn
    let n = sizes[0];
    sched.clear_checkpoints(&m)?;
    let prefixes: Vec<Vec<u32>> = (0..5).map(|i| gen(900 + i, n)).collect();
    store_prefix(&mut sched, &mut m, 100, &prefixes[0])?;
    let one = sched.checkpoint_info().1;
    sched.clear_checkpoints(&m)?;
    let budget = one * 5 / 2;
    sched.cfg.ckpt_budget = budget;
    for (i, p) in prefixes.iter().enumerate() {
        run(&mut sched, &mut m, vec![(200 + i as u64, p.clone(), 1)])?;
    }
    let (entries, bytes) = sched.checkpoint_info();
    let evicted = sched.stats.checkpoint_evicted;
    let within = bytes <= budget;
    // the oldest prefix must now miss, the newest must hit
    let mut probe = |p: &Vec<u32>, id: u64| -> Result<bool, String> {
        let mut full = p.clone();
        full.extend(gen(id as usize, 16));
        let h0 = sched.stats.checkpoint_hits;
        sched.cfg.ckpt_budget = 0;
        run(&mut sched, &mut m, vec![(id, full, 1)])?;
        Ok(sched.stats.checkpoint_hits > h0)
    };
    let oldest_hit = probe(&prefixes[0], 300)?;
    let newest_hit = probe(&prefixes[4], 301)?;
    let ok = within && entries <= 2 && evicted >= 3 && !oldest_hit && newest_hit;
    println!("{{\"check\":\"lru\",\"prefix\":{n},\"budget_mib\":{:.1},\"stored\":5,\"entries\":{entries},\"bytes_mib\":{:.1},\"within_budget\":{within},\"evicted\":{evicted},\"oldest_hit\":{oldest_hit},\"newest_hit\":{newest_hit},\"ok\":{ok}}}",
             budget as f64 / MIB as f64, bytes as f64 / MIB as f64);
    Ok(ok)
}

/// Shared prefix: three requests with the same 4096-token prefix are submitted together. The first prefills and stores
/// the prefix; the other two wait for it (no second prefill) and restore it. Every output must equal its uncached run.
fn share() -> Result<bool, String> {
    let (mut m, mut sched) = new_model()?;
    let prefix = gen(501, 4096);
    let fulls: Vec<Vec<u32>> = (0..3).map(|i| {
        let mut f = prefix.clone();
        f.extend(gen(600 + i, 256));
        f
    }).collect();
    sched.cfg.ckpt_budget = 0;
    let refs: Vec<Vec<u32>> = fulls.iter().enumerate()
        .map(|(i, f)| run(&mut sched, &mut m, vec![(i as u64, f.clone(), MAX_NEW)]).map(|mut v| v.remove(0).tokens))
        .collect::<Result<_, _>>()?;
    set_tier(&mut sched);
    sched.stats = Default::default();
    for (i, f) in fulls.iter().enumerate() {
        sched.submit_shared(&m, Request { id: 10 + i as u64, prompt: f.clone(), max_new: MAX_NEW }, vec![prefix.len()])?;
    }
    let mut out = Vec::new();
    while !sched.is_idle() {
        sched.step(&mut m)?;
        out.extend(sched.take_finished());
    }
    out.sort_by_key(|f| f.id);
    sched.cfg.ckpt_budget = 0;
    sched.cfg.ckpt_gpu_budget = 0;
    sched.cfg.ckpt_ssd_budget = 0;
    let identical: Vec<bool> = out.iter().enumerate().map(|(i, f)| f.tokens == refs[i]).collect();
    let st = sched.stats.clone();
    let (entries, bytes) = sched.checkpoint_info();
    let (g, h, sd) = sched.checkpoint_bytes_by_tier();
    // one shared prefix stored once (plus one entry per finished turn), two hits, one prefill miss
    let ok = identical.iter().all(|&x| x) && out.len() == 3 && st.checkpoint_hits == 2 && st.checkpoint_misses == 1
        && st.checkpoint_stored == 4 && entries == 4;
    println!("{{\"check\":\"share\",\"prefix\":{},\"requests\":3,\"identical\":{identical:?},\"hits\":{},\"misses\":{},\"stored\":{},\"dedup_hits\":{},\"entries\":{entries},\"bytes_gpu\":{g},\"bytes_host\":{h},\"bytes_ssd\":{sd},\"bytes\":{bytes},\"restores_gpu\":{},\"restores_host\":{},\"restores_ssd\":{},\"restore_ms_total\":{:.2},\"store_ms_total\":{:.2}}}",
             prefix.len(), st.checkpoint_hits, st.checkpoint_misses, st.checkpoint_stored, st.dedup_hits,
             st.restores_gpu, st.restores_host, st.restores_ssd, st.checkpoint_restore_ms, st.checkpoint_store_ms);
    sched.clear_checkpoints(&m)?;
    Ok(ok)
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mode = argv.first().cloned().unwrap_or_default();
    let sizes: Vec<usize> = argv.iter().skip(1).filter_map(|s| s.parse().ok()).collect();
    let res = match mode.as_str() {
        "identity" => identity(if sizes.is_empty() { &[2048, 8192, 32768] } else { &sizes }),
        "cow" => cow(),
        "share" => share(),
        "cost" => cost(if sizes.is_empty() { &[2048, 8192, 32768] } else { &sizes }),
        _ => {
            eprintln!("usage: ckpt_check identity|cow|cost [sizes]");
            std::process::exit(64);
        }
    };
    match res {
        Ok(true) => println!("{{\"mode\":{},\"ok\":true}}", json_str(&mode)),
        Ok(false) => {
            println!("{{\"mode\":{},\"ok\":false}}", json_str(&mode));
            std::process::exit(1);
        }
        Err(e) => {
            println!("{{\"mode\":{},\"ok\":false,\"error\":{}}}", json_str(&mode), json_str(&e));
            std::process::exit(2);
        }
    }
}
