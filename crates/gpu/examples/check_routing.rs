//! Expert-selection agreement for layers 0, 10, 38: CPU router (engrammer_model::moe::route_batch) vs the GPU
//! moe_forward top-8 ids (MoeScratch.ids) and router logits (MoeScratch.logits).
//! Both sides get the same MoE input per token: hc_mix("blk.L.hc_ffn") of the CPU residual stream entering layer L
//! (the exact post-attention FFN input is not exposed by either forward, so this is a realistic-stream approximation).
//! Usage: check_routing "<message>" [--raw]
//! Run through the lock: flock $CLAUDE_JOB_DIR/tmp/gpu.lock target/release/examples/check_routing "<message>"
use engrammer_backend_cuda::runtime::Gpu;
use engrammer_gguf::GgufFile;
use engrammer_gpu::moe::{moe_forward, MoeLayer, MoeScratch};
use engrammer_model::forward::{Qwen4, Trace};
use engrammer_model::hyperconnection::hc_mix;
use engrammer_model::moe::route_batch;
use engrammer_tokenizer::{chat, Tokenizer};
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let raw = args.iter().any(|a| a == "--raw");
    let msg = args.iter().find(|a| a.as_str() != "--raw").cloned().expect("usage: check_routing <message> [--raw]");
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let tok = Tokenizer::open(&shards).expect("tokenizer");
    let text = if raw { msg.clone() } else { chat::single_user_prompt(&msg) };
    let toks = tok.encode(&text);
    let t = toks.len();

    let mut m = Qwen4::open(&shards, 64, 4096).expect("cpu model");
    let mut sess = m.new_session().expect("session");
    let mut tr = Trace { layers: Vec::new(), hc_init: Vec::new() };
    m.forward(&mut sess, &toks, Some(&mut tr)).expect("cpu forward");
    eprintln!("prompt tokens {t}");

    let (hcd, ne, n_exp, nu) = (m.hc.dim(), m.hp.n_embd, m.hp.n_expert, m.hp.n_expert_used);
    let gpu = Gpu::open(0).expect("gpu");
    let s = gpu.stream().expect("stream");
    let mut g = GgufFile::open(&shards).expect("gguf");

    for &l in &[0usize, 10, 38] {
        let res_in: &[f32] = if l == 0 { &tr.hc_init } else { &tr.layers[l - 1] };
        let mut xs = Vec::with_capacity(t * ne);
        for i in 0..t {
            let h = hc_mix(&m.hc, &mut m.w, &format!("blk.{l}.hc_ffn"), &res_in[i * hcd..(i + 1) * hcd]).expect("hc_mix");
            xs.extend_from_slice(&h.mixed);
        }
        let router = m.w.f32_tensor(&format!("blk.{l}.ffn_gate_inp.weight")).expect("router").to_vec();
        let cpu = route_batch(&router, n_exp, ne, &xs, nu);

        let layer = MoeLayer::load(&gpu, &mut g, l, &m.hp).expect("moe layer");
        let sc = MoeScratch::new(&gpu, &layer, t).expect("scratch");
        let xb: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let dx = gpu.alloc(xb.len()).expect("alloc x");
        let dout = gpu.alloc(t * ne * 4).expect("alloc out");
        let mut hx = gpu.pinned(xb.len()).expect("pinned x");
        hx.as_mut_slice().copy_from_slice(&xb);
        let mut hids = gpu.pinned(t * nu * 4).expect("pinned ids");
        let mut hlg = gpu.pinned(t * n_exp * 4).expect("pinned logits");
        gpu.h2d_async(dx.ptr, hx.as_slice().as_ptr(), xb.len(), &s).expect("h2d");
        moe_forward(&gpu, &layer, &sc, dx.ptr, dout.ptr, t, &s).expect("moe_forward");
        gpu.d2h_async(hids.as_mut_slice().as_mut_ptr(), sc.ids.ptr, t * nu * 4, &s).expect("d2h ids");
        gpu.d2h_async(hlg.as_mut_slice().as_mut_ptr(), sc.logits.ptr, t * n_exp * 4, &s).expect("d2h logits");
        s.sync().expect("sync");
        let gids: Vec<usize> = hids.as_slice().chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as usize).collect();
        let glg: Vec<f32> = hlg.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();

        let mut max_logit_diff = 0f32;
        let (mut ordered_ok, mut set_ok) = (0usize, 0usize);
        let mut min_gap = (f32::INFINITY, 0usize);
        let mut disagreements = Vec::new();
        for i in 0..t {
            let c = &cpu[i];
            for e in 0..n_exp {
                max_logit_diff = max_logit_diff.max((c.logits[e] - glg[i * n_exp + e]).abs());
            }
            let gi = &gids[i * nu..(i + 1) * nu];
            if c.ids == gi {
                ordered_ok += 1;
            }
            let mut cs = c.ids.clone();
            let mut gs = gi.to_vec();
            cs.sort();
            gs.sort();
            if cs == gs {
                set_ok += 1;
            } else {
                disagreements.push(i);
            }
            // boundary gap between the 8th and 9th ranked CPU logits
            let mut sorted = c.logits.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let gap = sorted[nu - 1] - sorted[nu];
            if gap < min_gap.0 {
                min_gap = (gap, i);
            }
        }
        println!("layer {l:2}: tokens {t}  ordered top-{nu} match {ordered_ok}/{t}  set match {set_ok}/{t}  max |router logit diff| {max_logit_diff:.3e}");
        println!("          smallest CPU 8th/9th logit gap {:.3e} at token {}", min_gap.0, min_gap.1);
        for &i in &disagreements {
            let c = &cpu[i];
            let mut sorted = c.logits.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let gi = &gids[i * nu..(i + 1) * nu];
            let gpu_missing: Vec<usize> = c.ids.iter().copied().filter(|e| !gi.contains(e)).collect();
            let gpu_extra: Vec<usize> = gi.iter().copied().filter(|e| !c.ids.contains(e)).collect();
            println!("          DISAGREE token {i}: cpu-only {gpu_missing:?} gpu-only {gpu_extra:?}  cpu 8th {:.5} 9th {:.5} (gap {:.3e})",
                     sorted[nu - 1], sorted[nu], sorted[nu - 1] - sorted[nu]);
        }
        layer.free(&gpu).expect("free layer");
        sc.free(&gpu).expect("free scratch");
        gpu.free(dx).expect("free x");
        gpu.free(dout).expect("free out");
    }
}
