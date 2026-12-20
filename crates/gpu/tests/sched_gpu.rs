//! Continuous-batching scheduler (`engrammer_gpu::sched`) checks.
//!
//! - `admission_*` (no GPU): the admission rule of `sched::admission_check` (slots, KV pages, VRAM floor).
//! - `scheduler_matches_single_sequence` (GPU, model): six requests with different prompt and output lengths arrive
//!   at scripted steps; with b_max = 3 they queue, join and leave while others run. Each request's token ids must equal
//!   the single-sequence path (`GpuModel::forward` per token, greedy argmax) of the same request.
//! - `scheduler_limits_on_device` (GPU, model): the scheduler never exceeds b_max, and a VRAM floor above the free
//!   memory admits nothing (queue kept, no panic) until the floor is lowered.
//!
//! Run the GPU tests under the lock:
//! `flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo test -p engrammer-gpu --test sched_gpu -- --ignored --nocapture --test-threads=1`
//! Env `ENGRAMMER_GGUF_DIR` overrides the model directory.
use std::path::PathBuf;

use engrammer_gpu::forward::{GpuModel, Limits};
use engrammer_gpu::sample::STOP_IDS;
use engrammer_gpu::sched::{admission_check, argmax, Refusal, Request, Scheduler, SchedConfig, StopReason, MIB};

fn shards() -> Vec<PathBuf> {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ]
}

/// Synthetic prompt of `len` tokens for request `j` (deterministic, inside the vocabulary).
fn prompt(j: usize, len: usize) -> Vec<u32> {
    (0..len).map(|k| ((j * 7919 + k * 104729) % 200_000 + 100) as u32).collect()
}

fn stops() -> Vec<u32> {
    STOP_IDS.iter().map(|&x| x as u32).collect()
}

fn cfg(b_max: usize) -> SchedConfig {
    SchedConfig { b_max, ..Default::default() }
}

#[test]
fn admission_slots_pages_vram() {
    let c = SchedConfig { b_max: 8, vram_floor: 256 * MIB, seq_vram_bytes: 80 * MIB, stop_ids: stops(), ..Default::default() };
    let ok_free = 256 * MIB + 80 * MIB;
    // slots bind first
    assert_eq!(admission_check(&c, 8, 0, 1, 64, usize::MAX), Err(Refusal::Slots));
    // pages: 60 reserved of 64, a request needing 5 does not fit, one needing 4 does
    assert_eq!(admission_check(&c, 3, 60, 5, 64, usize::MAX), Err(Refusal::Pages));
    assert_eq!(admission_check(&c, 3, 60, 4, 64, usize::MAX), Ok(()));
    // VRAM: one byte short of floor + per-sequence state is refused, exactly enough is admitted
    assert_eq!(admission_check(&c, 0, 0, 1, 64, ok_free - 1), Err(Refusal::Vram));
    assert_eq!(admission_check(&c, 0, 0, 1, 64, ok_free), Ok(()));
    // never more than b_max active, whatever the other resources
    for active in 0..=12 {
        let r = admission_check(&c, active, 0, 1, 64, usize::MAX);
        assert_eq!(r.is_ok(), active < 8, "active {active}");
    }
}

#[test]
#[ignore = "needs the GPU and the model"]
fn scheduler_matches_single_sequence() {
    // (prompt length, max_new, arrival step); 16..512 prompt tokens, 8..256 new tokens
    let spec: [(usize, usize, u64); 6] = [(16, 8, 0), (37, 20, 0), (64, 33, 1), (129, 12, 3), (200, 40, 3), (320, 16, 6)];
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 64, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards(), 0, limits).expect("open model");
    m.prepare_batched(8).expect("prepare_batched");
    let st = stops();

    // reference: each request alone on the single-sequence path
    let mut refs: Vec<Vec<u32>> = Vec::new();
    for (j, &(plen, max_new, _)) in spec.iter().enumerate() {
        let mut seq = m.new_sequence().unwrap();
        let mut out = Vec::new();
        let mut t = argmax(&m.forward(&mut seq, &prompt(j, plen)).unwrap());
        while !st.contains(&t) {
            out.push(t);
            if out.len() == max_new {
                break;
            }
            t = argmax(&m.forward(&mut seq, &[t]).unwrap());
        }
        m.release_sequence(seq).unwrap();
        refs.push(out);
    }

    // scheduled run: arrivals at scripted steps, b_max 3 so requests queue and join while others leave
    let mut sched = Scheduler::new(cfg(3));
    let mut got: Vec<Option<Vec<u32>>> = vec![None; spec.len()];
    let mut stop_reason: Vec<Option<StopReason>> = vec![None; spec.len()];
    let mut step = 0u64;
    loop {
        for (j, &(plen, max_new, at)) in spec.iter().enumerate() {
            if at == step {
                sched.submit(&m, Request { id: j as u64, prompt: prompt(j, plen), max_new }).unwrap();
            }
        }
        let arrivals_left = spec.iter().any(|s| s.2 > step);
        if sched.is_idle() && !arrivals_left {
            break;
        }
        let rep = sched.step(&mut m).expect("scheduler step");
        assert!(rep.active_after <= 3, "step {step}: {} active > b_max 3", rep.active_after);
        for f in sched.take_finished() {
            got[f.id as usize] = Some(f.tokens);
            stop_reason[f.id as usize] = Some(f.stop);
        }
        step += 1;
        assert!(step < 10_000, "scheduler did not drain");
    }
    assert!(sched.stats.max_active <= 3);
    println!("scheduler steps {}, max_active {}, max_batch {}, decode steps {}",
             sched.stats.steps, sched.stats.max_active, sched.stats.max_batch, sched.stats.decode_steps);

    let mut all_equal = true;
    for j in 0..spec.len() {
        let g = got[j].as_ref().expect("request finished");
        let r = &refs[j];
        let first = g.iter().zip(r.iter()).position(|(a, b)| a != b).or_else(|| (g.len() != r.len()).then_some(g.len().min(r.len())));
        println!("request {j}: prompt {} max_new {} generated {} reference {} first_diff {:?} stop {:?}",
                 spec[j].0, spec[j].1, g.len(), r.len(), first, stop_reason[j]);
        if first.is_some() {
            all_equal = false;
        }
    }
    assert!(all_equal, "scheduled tokens differ from the single-sequence path (see first_diff above)");
}

#[test]
#[ignore = "needs the GPU and the model"]
fn scheduler_limits_on_device() {
    let limits = Limits { max_tokens: 512, page_size: 128, kv_pages: 64, mapped_expert_layers: 3 };
    let mut m = GpuModel::open(&shards(), 0, limits).expect("open model");
    m.prepare_batched(8).expect("prepare_batched");

    // VRAM floor above the free memory: nothing is admitted, the queue is kept
    let mut c = cfg(8);
    c.vram_floor = 1 << 40;
    c.stop_ids = Vec::new(); // no EOG: every request runs to max_new
    let mut sched = Scheduler::new(c);
    for j in 0..3 {
        sched.submit(&m, Request { id: j, prompt: prompt(j as usize, 16), max_new: 4 }).unwrap();
    }
    for _ in 0..3 {
        let rep = sched.step(&mut m).unwrap();
        assert_eq!(rep.admitted, 0);
    }
    assert_eq!((sched.queued(), sched.active_len()), (3, 0));
    assert!(sched.stats.deferred_vram >= 3);

    // lowered floor: the queue drains, never more than b_max active
    sched.cfg.vram_floor = 256 * MIB;
    sched.cfg.b_max = 2;
    let mut guard = 0;
    while !sched.is_idle() {
        let rep = sched.step(&mut m).unwrap();
        assert!(rep.active_after <= 2);
        guard += 1;
        assert!(guard < 1000);
    }
    assert_eq!(sched.stats.max_active, 2);
    let fin = sched.take_finished();
    assert_eq!(fin.len(), 3);
    assert!(fin.iter().all(|f| f.stop == StopReason::MaxNew && f.tokens.len() == 4));
    println!("min free VRAM {:.1} MiB, deferred_vram {}", sched.stats.min_free_vram as f64 / MIB as f64,
             sched.stats.deferred_vram);
}
