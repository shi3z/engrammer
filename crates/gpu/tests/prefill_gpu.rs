//! Prefill GEMM against the per-token GEMV path (existing kernels, one call per token).
//! Synthetic weights with valid f16 headers for every kind, and the real layer-0 attn_qkv_gate (Q8_0) tensor.
//! ENGRAMMER_GGUF_DIR overrides the directory holding the two GGUF shards.
use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::DeviceBuf;
use engrammer_gguf::GgufFile;
use engrammer_gpu::gemv::{gemv, WKind};
use engrammer_gpu::mem::upload_tensor;
use engrammer_gpu::prefill::gemm;

fn lcg_vec(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

/// Random bytes with the f16 header fields set to 0.0625.
fn synth_weights(kind: WKind, rows: usize, k: usize, seed: u32) -> Vec<u8> {
    let (blk, hdr): (usize, &[usize]) = match kind {
        WKind::Q8_0 => (34, &[0]),
        WKind::Q4K => (144, &[0, 2]),
        WKind::Q5K => (176, &[0, 2]),
        WKind::Q6K => (210, &[208]),
        _ => unreachable!(),
    };
    let n = kind.row_bytes(k) * rows;
    let mut s = seed | 1;
    let mut v: Vec<u8> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 3) as u8
        })
        .collect();
    for b in (0..n).step_by(blk) {
        for &o in hdr {
            if b + o + 2 <= n {
                // small magnitudes keep the dot products well scaled
                v[b + o..b + o + 2].copy_from_slice(&[0x00, 0x30]); // f16 0.0625
            }
        }
    }
    v
}

fn upload_bytes(gpu: &Gpu, s: &Stream, bytes: &[u8]) -> DeviceBuf {
    let dev = gpu.alloc(bytes.len()).unwrap();
    let mut pin = gpu.pinned(bytes.len()).unwrap();
    pin.as_mut_slice().copy_from_slice(bytes);
    gpu.h2d_async(dev.ptr, pin.as_slice().as_ptr(), bytes.len(), s).unwrap();
    s.sync().unwrap();
    dev
}

fn upload_f32(gpu: &Gpu, s: &Stream, host: &[f32]) -> DeviceBuf {
    let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_bytes(gpu, s, &bytes)
}

fn download(gpu: &Gpu, s: &Stream, dev: &DeviceBuf) -> Vec<f32> {
    let mut pin = gpu.pinned(dev.bytes).unwrap();
    gpu.d2h_async(pin.as_mut_slice().as_mut_ptr(), dev.ptr, dev.bytes, s).unwrap();
    s.sync().unwrap();
    pin.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Reference: the existing GEMV, one launch per token. Returns t * rows values.
fn reference(gpu: &Gpu, s: &Stream, kind: WKind, w: &DeviceBuf, x: &DeviceBuf, rows: usize, k: usize, t: usize) -> Vec<f32> {
    let y = gpu.alloc(t * rows * 4).unwrap();
    for i in 0..t {
        gemv(gpu, kind, w.ptr, x.ptr + (i * k * 4) as u64, y.ptr + (i * rows * 4) as u64, rows, k, s).unwrap();
    }
    let v = download(gpu, s, &y);
    gpu.free(y).unwrap();
    v
}

/// (max abs error, max abs error / max |reference|)
fn errs(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len());
    let abs = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let mag = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    (abs, abs / mag)
}

fn check_case(gpu: &Gpu, s: &Stream, kind: WKind, rows: usize, k: usize, t: usize, seed: u32, w_host: Option<Vec<u8>>) -> f32 {
    let w_bytes = w_host.unwrap_or_else(|| synth_weights(kind, rows, k, seed));
    let w = upload_bytes(gpu, s, &w_bytes);
    let x_host = lcg_vec(t * k, seed.wrapping_add(7));
    let x = upload_f32(gpu, s, &x_host);
    let want = reference(gpu, s, kind, &w, &x, rows, k, t);

    let y = gpu.alloc(t * rows * 4).unwrap();
    gemm(gpu, kind, w.ptr, x.ptr, y.ptr, rows, k, t, s).unwrap();
    let got = download(gpu, s, &y);
    let (abs, rel) = errs(&got, &want);
    println!("{kind:?} rows={rows} K={k} T={t}: max abs {abs:.3e}  rel {rel:.3e}");
    gpu.free(w).unwrap();
    gpu.free(x).unwrap();
    gpu.free(y).unwrap();
    rel
}

#[test]
fn gemm_matches_gemv_for_all_kinds() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let mut worst = 0f32;
    let shapes = [(128usize, 256usize, 37usize), (256, 2048, 100), (192, 512, 1), (320, 1024, 65), (64, 4096, 33)];
    for kind in [WKind::Q8_0, WKind::Q4K, WKind::Q5K, WKind::Q6K] {
        for (i, &(rows, k, t)) in shapes.iter().enumerate() {
            if kind != WKind::Q8_0 && k % 256 != 0 {
                continue;
            }
            worst = worst.max(check_case(&gpu, &s, kind, rows, k, t, 1000 + i as u32, None));
        }
    }
    println!("worst relative error over synthetic cases: {worst:.3e}");
    assert!(worst < 1e-5, "relative error {worst}");
}

#[test]
fn gemm_matches_gemv_on_real_layer0_q8_tensor() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let dir = std::env::var("ENGRAMMER_GGUF_DIR").unwrap_or_else(|_| {
        "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into()
    });
    let a = format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
    let b = format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf");
    let mut g = GgufFile::open(&[a.as_str(), b.as_str()]).expect("open GGUF shards");
    let t = upload_tensor(&gpu, &mut g, "blk.0.attn_qkv_gate.weight").unwrap();
    assert_eq!(t.wkind(), Some(WKind::Q8_0));
    let (k, rows) = (t.dims[0] as usize, t.dims[1] as usize);
    let bytes = g.read_tensor_bytes("blk.0.attn_qkv_gate.weight").unwrap();
    drop(g);
    let rel = check_case(&gpu, &s, WKind::Q8_0, rows, k, 37, 4242, Some(bytes));
    assert!(rel < 1e-5, "relative error {rel}");
}
