//! Output check of the prefill MoE: for some layers, the MoE output of a T-token prefill chunk on the f32 path (th = 512: every
//! expert, the production numerics) and on the f16 tensor-core path (th = 0), with FNV-1a hashes of the raw f32 bits (to compare
//! builds bitwise) and error statistics of th = 0 against th = 64. The MoE inputs are the real activations of a prefill
//! of the same T tokens (as in moe_prefill_bench). JSON on stdout.
//! Usage: moe_prefill_check [T=512] [layers e.g. 0,10,21,22,39]. Env: ENGRAMMER_GGUF_DIR, MOE_SLOTS (180), MOE_MAPPED (18).
use std::path::PathBuf;

use engrammer_gpu::forward::{set_prefill_th, GpuModel, Limits, Sizing};

/// f32 path for every expert of a chunk (th >= the pairs per expert): the production numerics of the prefill.
const F32_TH: u32 = 512;

fn fnv(v: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for x in v {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let t: usize = a.get(1).map(|v| v.parse().unwrap()).unwrap_or(512);
    let layers: Vec<usize> = a
        .get(2)
        .map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![0, 10, 21, 22, 39]);
    let mapped: usize = std::env::var("MOE_MAPPED").ok().and_then(|v| v.parse().ok()).unwrap_or(18);
    let slots: usize = std::env::var("MOE_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(180);
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let shards = vec![
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")),
        PathBuf::from(format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")),
    ];
    let limits = Limits { max_tokens: 1024, page_size: 128, kv_pages: 16, mapped_expert_layers: mapped };
    let sizing = Sizing { expert_slots: Some(slots), ..Sizing::default() };
    let mut m = GpuModel::open_sized(&shards, 0, limits, sizing).expect("open");
    let d = m.hp.n_embd;
    let prompt: Vec<u32> = (0..t as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let mut seq = m.new_sequence().expect("seq");
    set_prefill_th(Some(F32_TH));
    m.moe_capture = Some(Vec::new());
    m.forward(&mut seq, &prompt).expect("capture");
    let cap = m.moe_capture.take().expect("capture");
    m.release_sequence(seq).expect("release");
    let x = m.gpu.alloc(t * d * 4).expect("x");
    let out = m.gpu.alloc(t * d * 4).expect("out");

    let mut rows = Vec::new();
    for &il in &layers {
        m.bench_upload(x.ptr, &cap[il]).expect("upload");
        set_prefill_th(Some(F32_TH));
        m.bench_moe_timed(il, t, x.ptr, out.ptr).expect("f32 pass");
        let f32v = m.bench_download(out.ptr, t).expect("download");
        if let Ok(path) = std::env::var("MOE_CHECK_DUMP") {
            let bytes: Vec<u8> = f32v.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(format!("{path}.{il}.f32"), bytes).expect("dump");
        }
        set_prefill_th(Some(0));
        m.bench_moe_timed(il, t, x.ptr, out.ptr).expect("f16 pass");
        let f16v = m.bench_download(out.ptr, t).expect("download");
        set_prefill_th(None);
        let (mut num, mut den, mut maxabs, mut maxref) = (0f64, 0f64, 0f32, 0f32);
        for (p, q) in f32v.iter().zip(&f16v) {
            let e = (p - q).abs();
            num += (e as f64) * (e as f64);
            den += (*p as f64) * (*p as f64);
            maxabs = maxabs.max(e);
            maxref = maxref.max(p.abs());
        }
        rows.push(format!(
            "{{\"il\":{il},\"hash_f32_all\":\"{:016x}\",\"hash_f16_th0\":\"{:016x}\",\"rel_l2_f16_vs_f32\":{:.6e},\"max_abs_err\":{maxabs:.6e},\"max_abs_ref\":{maxref:.6e}}}",
            fnv(&f32v), fnv(&f16v), (num / den).sqrt()));
        eprintln!("layer {il} done");
    }
    println!("{{\"t\":{t},\"mapped_layers\":{mapped},\"expert_slots\":{slots},\"layers\":[{}]}}", rows.join(","));
}
