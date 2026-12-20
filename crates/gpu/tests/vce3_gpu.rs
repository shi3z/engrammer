//! Page residency hook on the real model (docs/VCE.md section 9, C5), decode of one sequence.
//! Checks (one #[test] so the process opens one CUDA context):
//!  (a) hook on, every page resident (budget >= pages): token ids and every logit vector bit-identical to the hook-off run.
//!  (b) hook on, every page evicted to host and restored to other physical ids at every step boundary: bit-identical.
//!  (c) hook on with a budget of 4 pages (of 21), LRU: the hook records misses (selected pages not resident). Not an
//!      identity: it only checks that the hook is active and its statistics are consistent.
//! The prompt is 2600 positions, so the indexer's top-k (2048 positions = 512 blocks of 4) is a real selection.
//! Env `ENGRAMMER_GGUF_DIR` overrides the model directory.
use std::path::PathBuf;

use engrammer_gpu::forward::{GpuModel, Limits};
use engrammer_gpu::vce::{BoundaryReport, ResidentPolicy};

const PROMPT: usize = 2600;
const STEPS: usize = 6;

fn shards() -> Vec<PathBuf> {
    let dir = std::env::var_os("ENGRAMMER_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
    });
    vec![dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")]
}

fn prompt(t: usize, vocab: usize) -> Vec<u32> {
    (0..t).map(|i| (1000 + (37 * i + 11 * (i * i) % 997) % (vocab - 2000)) as u32).collect()
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

#[derive(Clone, Copy)]
enum Mode {
    Off,
    Hook { policy: ResidentPolicy, budget: usize, cycle: bool },
}

struct Run {
    ids: Vec<u32>,
    logits: Vec<Vec<f32>>,
    reps: Vec<BoundaryReport>,
}

fn run(m: &mut GpuModel, toks: &[u32], mode: Mode) -> Result<Run, String> {
    let mut seq = m.new_sequence()?;
    let mut logits = Vec::new();
    for chunk in toks.chunks(256) {
        logits = m.forward(&mut seq, chunk)?;
    }
    let mut drv = match mode {
        Mode::Off => None,
        Mode::Hook { policy, budget, .. } => Some(m.residency_enable(&mut seq, policy, budget, 8)?),
    };
    let cycle = matches!(mode, Mode::Hook { cycle: true, .. });
    let (mut ids, mut all, mut reps) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..STEPS {
        let id = argmax(&logits);
        ids.push(id);
        logits = m.forward(&mut seq, &[id])?;
        all.push(logits.clone());
        if let Some(d) = drv.as_mut() {
            reps.push(m.residency_boundary(&mut seq, d, cycle)?);
        }
    }
    if drv.is_some() {
        m.residency_end(seq)?;
    } else {
        m.release_sequence(seq)?;
    }
    Ok(Run { ids, logits: all, reps })
}

fn same_bits(a: &[Vec<f32>], b: &[Vec<f32>]) -> Option<(usize, usize)> {
    for (s, (x, y)) in a.iter().zip(b).enumerate() {
        for (i, (p, q)) in x.iter().zip(y).enumerate() {
            if p.to_bits() != q.to_bits() {
                return Some((s, i));
            }
        }
    }
    None
}

#[test]
fn residency_hook_identity_and_active_on_real_model() {
    let limits = Limits { max_tokens: 256, page_size: 128, kv_pages: 32, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards(), 0, limits).expect("open model");
    let toks = prompt(PROMPT, m.hp.vocab);
    let all_resident = 1000;

    let off = run(&mut m, &toks, Mode::Off).expect("hook off");
    eprintln!("(off) ids {:?}", off.ids);

    let on = run(&mut m, &toks, Mode::Hook { policy: ResidentPolicy::Lru, budget: all_resident, cycle: false })
        .expect("hook on, all resident");
    assert_eq!(on.ids, off.ids, "(a) token ids");
    assert!(same_bits(&on.logits, &off.logits).is_none(), "(a) logits differ at {:?}", same_bits(&on.logits, &off.logits));
    let r = on.reps.last().unwrap();
    eprintln!("(a) all resident: identical. pages {}, selected pages {}, missed {}, moves {}", r.pages, r.selected_pages, r.missed_pages, r.evicted + r.restored);
    assert_eq!(r.missed_pages, 0);

    let cyc = run(&mut m, &toks, Mode::Hook { policy: ResidentPolicy::Lru, budget: all_resident, cycle: true })
        .expect("hook on, evict and restore every step");
    assert_eq!(cyc.ids, off.ids, "(b) token ids");
    assert!(same_bits(&cyc.logits, &off.logits).is_none(), "(b) logits differ at {:?}", same_bits(&cyc.logits, &off.logits));
    let moved: usize = cyc.reps.iter().map(|r| r.restored).sum();
    eprintln!("(b) evict+restore every step: identical. pages restored in total {moved}, H2D {} MiB",
              cyc.reps.iter().map(|r| r.h2d_bytes).sum::<usize>() >> 20);
    assert!(moved > 0);

    let small = run(&mut m, &toks, Mode::Hook { policy: ResidentPolicy::Lru, budget: 4, cycle: false })
        .expect("hook on, budget 4");
    let missed: u32 = small.reps.iter().map(|r| r.missed_pages as u32).sum();
    eprintln!("(c) budget 4 of {} pages, LRU: selected pages per step {:?}, missed pages per step {:?}, ids {:?}",
              small.reps[0].pages, small.reps.iter().map(|r| r.selected_pages).collect::<Vec<_>>(),
              small.reps.iter().map(|r| r.missed_pages).collect::<Vec<_>>(), small.ids);
    assert!(missed > 0, "(c) the budget cut selected pages, so some selection must miss");
    for r in &small.reps {
        assert!(r.resident_after <= 4, "resident {} > budget", r.resident_after);
        assert!(r.missed_pages <= r.selected_pages);
    }
}
