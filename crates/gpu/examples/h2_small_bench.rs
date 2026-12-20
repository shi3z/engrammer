//! Expert-path timing of the batched MoE (`moe_b`) at B = 8, 16, 24, 32 on the resident layer 0 with the production split
//! (th = 4). CUDA events, median of 20 calls after one warm-up; fresh random inputs per call (routing differs per call).
//! Per B: MoE stage total, gate/up and down kernel time, expert-path launches per layer (from the launch sequence of
//! `moe_b::run`), unique experts, effective GB/s on the bytes of the unique experts actually read, and the histogram of
//! tokens per expert. Output: one JSON object per B, written to H2_JSON (label H2_LABEL).
//! Env: ENGRAMMER_GGUF_DIR, H2_JSON (required), H2_LABEL (default "run"), H2_DUMP_DIR (optional: writes the MoE output of
//! each B for a fixed seed as f32 LE to <dir>/B<b>.f32, for bitwise comparison between builds).
//! Run: flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo run --release -p engrammer-gpu --example h2_small_bench
use std::fmt::Write as _;
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Event, Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::expert_cache::{ExpertCache, LayerSpec};
use engrammer_gpu::moe::MoeLayer;
use engrammer_gpu::moe_b::{self, MoeBScratch};
use engrammer_gpu::splitk;
use engrammer_model::hparams::Hparams;

const D: usize = 2048;
const MAXB: usize = 64;
const BS: [usize; 4] = [8, 16, 24, 32];
const ITERS: usize = 21; // first call is the warm-up, 20 measured
const TH_DEFAULT: u32 = 4;
const MARKS: [&str; 8] = ["router", "top8", "group", "ptab", "shared", "gate_up", "down", "combine"];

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

fn download_f32(gpu: &Gpu, src: u64, n: usize, s: &Stream) -> Vec<f32> {
    let mut host = vec![0u8; n * 4];
    gpu.d2h_async(host.as_mut_ptr(), src, n * 4, s).unwrap();
    s.sync().unwrap();
    host.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Expert-path launches per layer call at this B, counted from the launch sequence of `moe_b::run` (resident layer):
/// group, ptab, then gate/up (f32 + mma, + sum if split), down (f32 + mma, + sum if split). Stage-specific counts are
/// the ones the code issues; `moe_b.rs` must be kept in step with this function.
fn expert_launches(l: &MoeLayer, b: usize) -> usize {
    let (d, ff) = (l.n_embd, l.n_ff);
    let ksg = splitk::choose_moe(l.gate_kind, ff, d, b).ks;
    let ksd = splitk::choose_moe(l.down_kind, d, ff, b).ks;
    2 + (2 + (ksg > 1) as usize) + (2 + (ksd > 1) as usize)
}

fn main() {
    let json_path = std::env::var("H2_JSON").expect("H2_JSON");
    let label = std::env::var("H2_LABEL").unwrap_or_else(|_| "run".into());
    // mode field of the JSON is the record of the removed experimental variants (0 = the only path left in the tree)
    let mode: u8 = 0;
    let th: u32 = std::env::var("H2_TH").ok().map(|v| v.parse().unwrap()).unwrap_or(TH_DEFAULT);
    let dump_dir = std::env::var("H2_DUMP_DIR").ok();
    let mut g = GgufFile::open(&gguf_paths()).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let dx = gpu.alloc(MAXB * D * 4).unwrap();
    let dout = gpu.alloc(MAXB * D * 4).unwrap();
    let cached = std::env::var("H2_CACHED").map(|v| v == "1").unwrap_or(false);
    let layer_idx = if cached { 38 } else { 0 };
    let l = if cached { MoeLayer::load_with(&gpu, &mut g, 38, &hp, true).expect("layer 38 mapped") }
            else { MoeLayer::load(&gpu, &mut g, 0, &hp).expect("layer 0") };
    let spec = LayerSpec::from_moe(&l);
    let sc = MoeBScratch::new(&gpu, &l, MAXB).unwrap();
    let ff = l.n_ff;
    let gu_row = l.gate_kind.row_bytes(D) + l.up_kind.row_bytes(D); // bytes per expert row pair (gate + up)
    let gu_bytes_per_expert = (ff * gu_row) as f64;
    let dn_bytes_per_expert = (D * l.down_kind.row_bytes(ff)) as f64;
    let mut rows: Vec<String> = Vec::new();

    for &b in &BS {
        let evs: Vec<Event> = (0..64).map(|_| Event::new().unwrap()).collect();
        let mut cache = ExpertCache::new(&gpu, &[spec], 256, 128, MAXB * 8).expect("cache");
        let mut tot = Vec::new();
        let mut st_gu: Vec<f32> = Vec::new();
        let mut st_dn: Vec<f32> = Vec::new();
        let mut names: Vec<&'static str> = Vec::new();
        let mut uniq_sum = 0f64;
        let mut one_tok_sum = 0f64;
        let mut tok_hist = [0f64; 8];
        for it in 0..ITERS {
            let host = lcg_vec(b * D, 1000 + b as u32 + it as u32 * 7919);
            upload_into(&gpu, &dx, &host);
            let mut k = 0usize;
            evs[0].record(&s).unwrap();
            {
                let names = &mut names;
                names.clear();
                let mut mark = |name: &'static str| {
                    names.push(name);
                    k += 1;
                    evs[k].record(&s).unwrap();
                };
                let c = if cached { Some((&mut cache, 0usize)) } else { None };
                moe_b::forward_marked(&gpu, &l, &sc, c, dx.ptr, dout.ptr, b, th, &s, &mut mark).unwrap();
            }
            evs[k + 1].record(&s).unwrap();
            evs[k + 1].synchronize().unwrap();
            if it == 0 {
                continue;
            }
            tot.push(evs[k + 1].elapsed_ms(&evs[0]).unwrap());
            // per-call sums over all waves: interval ending at a mark named gate_up / down
            let (mut gu, mut dn) = (0f32, 0f32);
            for i in 0..names.len() {
                let dur = evs[i + 1].elapsed_ms(&evs[i]).unwrap();
                match names[i] {
                    "gate_up" => gu += dur,
                    "down" => dn += dur,
                    _ => {}
                }
            }
            st_gu.push(gu);
            st_dn.push(dn);
            let u = moe_b::unique_experts(&gpu, &sc, &s).unwrap() as usize;
            uniq_sum += u as f64;
            // tokens per expert of this call (from the routing ids on the device)
            let mut ids = vec![0u8; b * 8 * 4];
            gpu.d2h_async(ids.as_mut_ptr(), sc.ids.ptr, ids.len(), &s).unwrap();
            s.sync().unwrap();
            let mut cnt = [0usize; 256];
            for c in ids.chunks_exact(4) {
                cnt[i32::from_le_bytes(c.try_into().unwrap()) as usize] += 1;
            }
            for &c in cnt.iter().filter(|&&c| c > 0) {
                one_tok_sum += (c == 1) as u32 as f64;
                tok_hist[c.min(7)] += 1.0;
            }
        }
        let n = (ITERS - 1) as f64;
        let gate_up = median(st_gu);
        let down = median(st_dn);
        let total = median(tot);
        let uniq = uniq_sum / n;
        let gu_gbs = uniq * gu_bytes_per_expert / (gate_up as f64 * 1e-3) / 1e9;
        let dn_gbs = uniq * dn_bytes_per_expert / (down as f64 * 1e-3) / 1e9;
        let hist: Vec<String> = (1..8).map(|c| format!("{:.2}", tok_hist[c] / n)).collect();
        println!("B={b:2} total {total:.3} ms  gate_up {gate_up:.3} ms ({gu_gbs:.0} GB/s)  down {down:.3} ms ({dn_gbs:.0} GB/s)  \
                  uniq {uniq:.1}  1-token share {:.3}  launches {}", one_tok_sum / (uniq_sum.max(1.0)), expert_launches(&l, b));
        rows.push(format!(
            "    {{\"B\": {b}, \"moe_stage_ms\": {total:.4}, \"gate_up_ms\": {gate_up:.4}, \"down_ms\": {down:.4}, \
             \"expert_launches_per_layer\": {}, \"unique_experts_mean\": {uniq:.2}, \"gate_up_bytes_per_call\": {:.0}, \
             \"down_bytes_per_call\": {:.0}, \"gate_up_gbs\": {gu_gbs:.1}, \"down_gbs\": {dn_gbs:.1}, \
             \"one_token_expert_share\": {:.4}, \"tokens_per_expert_hist_1_to_7\": [{}], \"th\": {th}, \"samples\": 20}}",
            expert_launches(&l, b), uniq * gu_bytes_per_expert, uniq * dn_bytes_per_expert,
            one_tok_sum / uniq_sum.max(1.0), hist.join(", ")
        ));
        // per-B JSON write (as you go)
        let mut out = String::new();
        let _ = writeln!(out, "{{\n  \"label\": \"{label}\",\n  \"mode\": {mode},\n  \"layer\": {layer_idx},\n  \"resident\": {},\n  \"results\": [", !cached);
        let _ = writeln!(out, "{}", rows.join(",\n"));
        let _ = writeln!(out, "  ]\n}}");
        std::fs::write(&json_path, out).unwrap();

        if let Some(dir) = &dump_dir {
            let host = lcg_vec(b * D, 4242);
            upload_into(&gpu, &dx, &host);
            let c = if cached { Some((&mut cache, 0usize)) } else { None };
            moe_b::forward_marked(&gpu, &l, &sc, c, dx.ptr, dout.ptr, b, th, &s, &mut |_| {}).unwrap();
            let v = download_f32(&gpu, dout.ptr, b * D, &s);
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(PathBuf::from(dir).join(format!("B{b}.f32")), bytes).unwrap();
        }
        cache.free(&gpu).unwrap();
    }
    l.free(&gpu).unwrap();
    sc.free(&gpu).unwrap();
}
