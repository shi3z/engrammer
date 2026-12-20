//! VRAM budget of the Qwen4-35B-A3B resident set on the RTX 3090 (24 GiB).
//! Uploads every routed expert (blk.0..39 ffn_{gate,up,down}_exps) and then the resident non-expert tensors
//! as raw GGUF bytes, reporting cuMemGetInfo after each step. Excluded: the PLE table and the token embedding
//! (host RAM) and the MTP block blk.40.nextn.*.
//! Run ALONE on the GPU: cargo run --release -p engrammer-gpu --example vram
use engrammer_backend_cuda::runtime::Gpu;
use engrammer_gguf::GgufFile;
use engrammer_gpu::mem::{upload_tensor, DeviceTensor};
use engrammer_model::hparams::Hparams;

const GGUF_DIR_DEFAULT: &str = "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL";
const GB: f64 = 1e9;
const GIB: f64 = 1073741824.0;
const RESERVE_BYTES: f64 = 2.0 * GIB;

fn fmt_sizes(b: f64) -> String {
    format!("{:>8.3} GB  {:>8.3} GiB", b / GB, b / GIB)
}

fn nvidia_smi_free_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

#[derive(PartialEq, Clone, Copy)]
enum Cat {
    Expert,
    PleTable,
    TokenEmbd,
    Mtp,
    Resident,
}

fn classify(name: &str, n_layer: usize) -> Cat {
    if name == "per_layer_token_embd.weight" {
        return Cat::PleTable;
    }
    if name == "token_embd.weight" {
        return Cat::TokenEmbd;
    }
    if name.starts_with(&format!("blk.{n_layer}.nextn.")) {
        return Cat::Mtp;
    }
    let expert = ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]
        .iter()
        .any(|s| name.ends_with(&format!("{s}.weight")));
    // routed experts of the 40 main layers only; blk.40 (MTP block) expert tensors stay resident
    if expert && !name.starts_with(&format!("blk.{n_layer}.")) {
        return Cat::Expert;
    }
    Cat::Resident
}

fn main() {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR").unwrap_or_else(|_| GGUF_DIR_DEFAULT.to_string());
    let mut g = GgufFile::open(&[
        format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
        format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
    ])
    .expect("open GGUF");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let n_layer = hp.n_layer;

    // --- tensor directory: categories by GGUF byte size ---
    let mut dir_bytes = [0u64; 5];
    let mut dir_count = [0usize; 5];
    let mut expert_names = Vec::new();
    let mut resident_names: Vec<(String, u64)> = Vec::new();
    for (name, info) in &g.tensors {
        let c = classify(name, n_layer);
        let i = c as usize;
        dir_bytes[i] += info.n_bytes;
        dir_count[i] += 1;
        match c {
            Cat::Expert => expert_names.push(name.clone()),
            Cat::Resident => resident_names.push((name.clone(), info.n_bytes)),
            _ => {}
        }
    }
    // expert upload order: layer by layer
    expert_names.sort_by_key(|n| {
        let l: usize = n.trim_start_matches("blk.").split('.').next().unwrap().parse().unwrap();
        (l, n.clone())
    });
    let cat_name = ["routed experts (blk.0..39)", "PLE table (host RAM)", "token embedding (host RAM)", "MTP blk.40.nextn.* (excluded)", "resident non-experts"];
    println!("n_layer = {n_layer}");
    println!("tensor directory (GGUF byte sizes):");
    for i in 0..5 {
        println!("  {:<32} {:>5} tensors  {}", cat_name[i], dir_count[i], fmt_sizes(dir_bytes[i] as f64));
    }
    let resident_dir_bytes = dir_bytes[Cat::Resident as usize];
    let expert_dir_bytes = dir_bytes[Cat::Expert as usize];
    // blk.40 tensors other than nextn would be resident; report them
    let blk_last: Vec<&(String, u64)> = resident_names.iter().filter(|(n, _)| n.starts_with(&format!("blk.{n_layer}."))).collect();
    println!("resident tensors in blk.{n_layer} (non-nextn): {}", blk_last.len());
    assert_eq!(expert_names.len(), 3 * n_layer, "expected 3 expert tensors per layer");

    if std::env::var("VRAM_DRY_RUN").is_ok() {
        println!("VRAM_DRY_RUN set: directory only, no GPU");
        return;
    }

    // --- GPU ---
    let free_before_mib = nvidia_smi_free_mib();
    let gpu = Gpu::open(0).expect("Gpu::open");
    let (free0, total) = gpu.mem_info();
    println!();
    println!("GPU memory (cuMemGetInfo), total {}", fmt_sizes(total as f64));
    match free_before_mib {
        Some(m) => println!("free before Gpu::open (nvidia-smi): {}", fmt_sizes((m * 1048576) as f64)),
        None => println!("free before Gpu::open: nvidia-smi unavailable"),
    }
    println!("free after Gpu::open (context + kernel modules): {}", fmt_sizes(free0 as f64));
    if let Some(m) = free_before_mib {
        println!("CUDA context + modules usage: {}", fmt_sizes((m * 1048576) as f64 - free0 as f64));
    }

    // --- routed experts ---
    let mut keep: Vec<DeviceTensor> = Vec::new();
    let mut expert_alloc = 0usize;
    let mut expert_fail: Option<String> = None;
    for name in &expert_names {
        match upload_tensor(&gpu, &mut g, name) {
            Ok(t) => {
                expert_alloc += t.bytes();
                keep.push(t);
            }
            Err(e) => {
                expert_fail = Some(format!("{name}: {e}"));
                break;
            }
        }
    }
    let (free1, _) = gpu.mem_info();
    println!();
    println!("after routed experts: uploaded {} of {} tensors", keep.len(), expert_names.len());
    if let Some(e) = &expert_fail {
        println!("  UPLOAD FAILED: {e}");
    }
    println!("  device bytes allocated for experts: {}", fmt_sizes(expert_alloc as f64));
    println!("  directory bytes for experts:        {}", fmt_sizes(expert_dir_bytes as f64));
    println!("  free now: {}   used by experts (free drop): {}", fmt_sizes(free1 as f64), fmt_sizes((free0 - free1) as f64));

    // --- resident non-experts ---
    let mut resident_alloc = 0usize;
    let mut resident_fail: Option<String> = None;
    let mut resident_sorted = resident_names.clone();
    resident_sorted.sort_by_key(|(_, b)| std::cmp::Reverse(*b));
    if expert_fail.is_none() {
        for (name, _) in &resident_names {
            match upload_tensor(&gpu, &mut g, name) {
                Ok(t) => {
                    resident_alloc += t.bytes();
                    keep.push(t);
                }
                Err(e) => {
                    resident_fail = Some(format!("{name}: {e}"));
                    break;
                }
            }
        }
    }
    let (free2, _) = gpu.mem_info();
    println!();
    println!("after resident non-experts ({} tensors):", resident_names.len());
    if let Some(e) = &resident_fail {
        println!("  UPLOAD FAILED: {e}");
    }
    println!("  device bytes allocated for resident tensors: {}", fmt_sizes(resident_alloc as f64));
    println!("  directory bytes for resident tensors:        {}", fmt_sizes(resident_dir_bytes as f64));
    println!("  free now: {}   used by resident (free drop): {}", fmt_sizes(free2 as f64), fmt_sizes((free1 - free2) as f64));

    // --- budget ---
    println!();
    println!("VRAM budget summary (GB = 1e9 bytes, GiB = 2^30 bytes):");
    println!("  total device memory            {}", fmt_sizes(total as f64));
    println!("  CUDA context + modules         {}", fmt_sizes(free_before_mib.map(|m| (m * 1048576) as f64 - free0 as f64).unwrap_or(0.0)));
    println!("  routed experts                 {}", fmt_sizes(expert_alloc as f64));
    println!("  resident non-experts           {}", fmt_sizes(resident_alloc as f64));
    println!("  free for KV, recurrent, scratch, graphs {}", fmt_sizes(free2 as f64));
    if (free2 as f64) >= RESERVE_BYTES && expert_fail.is_none() && resident_fail.is_none() {
        println!("  OK: at least 2 GiB remains for KV pool, recurrent/conv state, scratch and graphs");
    } else {
        println!("  NOT ENOUGH: less than 2 GiB remains ({:.3} GiB). Candidates to move to CPU:", free2 as f64 / GIB);
        println!("  largest resident tensors (candidates to move):");
        for (n, b) in resident_sorted.iter().take(12) {
            println!("    {:<40} {}", n, fmt_sizes(*b as f64));
        }
        println!("  one routed-expert layer (gate+up+down) is {}", fmt_sizes(expert_dir_bytes as f64 / n_layer as f64));
    }
    drop(keep);
}
