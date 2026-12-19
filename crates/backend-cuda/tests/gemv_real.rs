//! GPU quantized GEMV versus the CPU reference (dequantize the rows, then dot product in f64) on real Qwen4 tensors.
//! Set ENGRAMMER_MODEL_DIR to the directory holding the two GGUF parts; the test is skipped when they are missing.
use engrammer_backend_cuda::Cuda;
use engrammer_gguf::GgufFile;
use engrammer_quantization::{dequantize, type_bytes};

fn model_parts() -> Option<Vec<std::path::PathBuf>> {
    let dir = std::env::var("ENGRAMMER_MODEL_DIR").unwrap_or_else(|_| {
        "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".to_string()
    });
    let p1 = std::path::Path::new(&dir).join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
    let p2 = std::path::Path::new(&dir).join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf");
    if p1.exists() && p2.exists() { Some(vec![p1, p2]) } else { None }
}

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn run_case(cuda: &Cuda, g: &mut GgufFile, tensor: &str, kind: &str, rows: usize) {
    let info = g.tensors.get(tensor).cloned().expect("tensor");
    let k = info.dims[0] as usize;
    let rb = type_bytes(info.ty, k).unwrap();
    let all = g.read_tensor_bytes(tensor).unwrap();
    let w_bytes = &all[..rows * rb];
    // CPU reference: dequantize the rows, dot product in f64
    let wf = dequantize(info.ty, w_bytes, rows * k).unwrap();
    let mut seed = 12345u64;
    let x: Vec<f32> = (0..k).map(|_| lcg(&mut seed)).collect();
    let mut yref = vec![0f64; rows];
    for r in 0..rows {
        let mut s = 0f64;
        for j in 0..k {
            s += wf[r * k + j] as f64 * x[j] as f64;
        }
        yref[r] = s;
    }
    // GPU: quantized bytes as they are, f32 activations
    let wbuf = cuda.alloc(w_bytes.len()).unwrap();
    cuda.upload(&wbuf, w_bytes).unwrap();
    let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let xbuf = cuda.alloc(xbytes.len()).unwrap();
    cuda.upload(&xbuf, &xbytes).unwrap();
    let ybuf = cuda.alloc(rows * 4).unwrap();
    cuda.gemv(kind, &wbuf, &xbuf, &ybuf, rows, k).unwrap();
    cuda.sync().unwrap();
    let mut yb = vec![0u8; rows * 4];
    cuda.download(&ybuf, &mut yb).unwrap();
    let ygpu: Vec<f32> = yb.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut max_rel = 0f64;
    let mut scale = 0f64;
    for r in 0..rows {
        scale = scale.max(yref[r].abs());
    }
    for r in 0..rows {
        let d = (ygpu[r] as f64 - yref[r]).abs();
        max_rel = max_rel.max(d / (scale + 1e-12));
    }
    println!("{tensor:<32} {kind:<6} rows {rows} K {k}  max |gpu-ref| / max|ref| = {max_rel:.3e}");
    assert!(max_rel < 1e-5, "{tensor}: GPU result differs from the CPU reference");
    cuda.free(wbuf).unwrap();
    cuda.free(xbuf).unwrap();
    cuda.free(ybuf).unwrap();
}

#[test]
fn gemv_matches_cpu_reference_on_real_weights() {
    let Some(parts) = model_parts() else {
        eprintln!("model not found; skipping");
        return;
    };
    let mut g = GgufFile::open(&parts).unwrap();
    let cuda = Cuda::new(0).unwrap();
    println!("device {} total {:.1} GB free {:.1} GB", cuda.name(), cuda.total_mem() as f64 / 1e9, cuda.mem_info().0 as f64 / 1e9);
    run_case(&cuda, &mut g, "blk.0.attn_qkv_gate.weight", "q8_0", 256);
    run_case(&cuda, &mut g, "blk.0.ffn_gate_exps.weight", "q4_k", 256);
    run_case(&cuda, &mut g, "blk.40.attn_q.weight", "q5_k", 256);
    run_case(&cuda, &mut g, "output.weight", "q6_k", 256);
}
