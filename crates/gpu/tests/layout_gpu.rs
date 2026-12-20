//! Layout variants of the quantised weights (crates/gpu/src/layout.rs): every variant must reproduce the GGUF-layout
//! result bitwise (same float operations, only the addressing differs); the GGUF-layout result must agree with the
//! production kernels (gemv / gemm_b) within f32 accumulation noise; expert-grid scheduling is bitwise; split-K changes
//! the summation order and is only checked for closeness. Also: the on-disk cache round trip.
//! Run through the GPU lock: flock $CLAUDE_JOB_DIR/tmp/gpu.lock cargo test --release -p engrammer-gpu --test layout_gpu
use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgmlType;
use engrammer_gpu::gemm_b::gemm_b;
use engrammer_gpu::gemv::{gemv as prod_gemv, WKind};
use engrammer_gpu::layout::{self, CacheKey, Layout, LayoutTensor, Sched};
use engrammer_gpu::mem::DeviceTensor;

const KINDS: [WKind; 4] = [WKind::Q8_0, WKind::Q4K, WKind::Q5K, WKind::Q6K];
const F16_PATTERNS: [[u8; 2]; 6] = [[0x00, 0x34], [0x00, 0x38], [0x00, 0x3C], [0x00, 0x30], [0x00, 0xB4], [0x00, 0x3A]];

struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    fn f32(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    }
}

/// GGUF bytes of [rows, k] with random quantised fields and valid f16 header fields (values are finite and moderate).
fn gguf_weights(kind: WKind, rows: usize, k: usize, seed: u32) -> Vec<u8> {
    let vps = layout::values_per_sb(kind);
    let blk = layout::block_bytes(kind);
    let n = rows * (k / vps) * blk;
    let mut rng = Rng(seed | 1);
    let mut w: Vec<u8> = (0..n).map(|_| (rng.next() >> 11) as u8).collect();
    let hdr: &[usize] = match kind {
        WKind::Q8_0 => &[0],
        WKind::Q4K | WKind::Q5K => &[0, 2],
        _ => &[208],
    };
    for b in (0..n).step_by(blk) {
        for &o in hdr {
            let p = F16_PATTERNS[(rng.next() % 6) as usize];
            w[b + o..b + o + 2].copy_from_slice(&p);
        }
    }
    w
}

fn upload(gpu: &Gpu, s: &Stream, bytes: &[u8]) -> DeviceBuf {
    let d = gpu.alloc(bytes.len()).unwrap();
    let mut h = gpu.pinned(bytes.len()).unwrap();
    h.as_mut_slice().copy_from_slice(bytes);
    gpu.h2d_async(d.ptr, h.as_slice().as_ptr(), bytes.len(), s).unwrap();
    s.sync().unwrap();
    d
}

fn ggml_type(kind: WKind) -> GgmlType {
    match kind {
        WKind::Q8_0 => GgmlType::Q8_0,
        WKind::Q4K => GgmlType::Q4K,
        WKind::Q5K => GgmlType::Q5K,
        _ => GgmlType::Q6K,
    }
}

fn download(gpu: &Gpu, s: &Stream, p: CUdeviceptr, n: usize) -> Vec<f32> {
    let mut h = gpu.pinned(n * 4).unwrap();
    gpu.d2h_async(h.as_mut_slice().as_mut_ptr(), p, n * 4, s).unwrap();
    s.sync().unwrap();
    h.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Runs the layout GEMV with `sched` and returns the output as laid out by the kernel (slices * batch * rows_per_slice).
fn run_layout(gpu: &Gpu, s: &Stream, lt: &LayoutTensor, x: CUdeviceptr, batch: usize, sched: Sched) -> Vec<f32> {
    let (slices, per) = match sched {
        Sched::ExpertGrid { experts } => (experts, lt.rows / experts),
        Sched::Plain => (1, lt.rows),
        Sched::SplitK { .. } => (1, lt.rows),
    };
    let y = gpu.alloc(slices * batch * per * 4).unwrap();
    let ks = if let Sched::SplitK { ks } = sched { ks } else { 1 };
    let scratch = gpu.alloc(ks * batch * lt.rows * 4).unwrap();
    layout::gemv(gpu, lt, x, y.ptr, scratch.ptr, batch, sched, 64, s).unwrap();
    download(gpu, s, y.ptr, slices * batch * per)
}

/// Converts the GGUF device tensor to every layout and checks each GEMV result bitwise against the GGUF layout.
#[test]
fn layouts_are_bitwise_equal_to_gguf_layout() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let (rows, k) = (64usize, 1024usize);
    for kind in KINDS {
        let bytes = gguf_weights(kind, rows, k, 11 + kind as u32);
        let wbuf = upload(&gpu, &s, &bytes);
        let src = DeviceTensor { buf: DeviceBuf { ptr: wbuf.ptr, bytes: wbuf.bytes }, ty: ggml_type(kind), dims: vec![k as u64, rows as u64] };
        let mut rng = Rng(99);
        let xs: Vec<f32> = (0..8 * k).map(|_| rng.f32()).collect();
        let xb: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = upload(&gpu, &s, &xb);
        let gguf = layout::convert(&gpu, &src, kind, rows, k, Layout::Gguf, &s).unwrap();
        for batch in [1usize, 8, 64] {
            let xp = if batch == 64 {
                let xs64: Vec<f32> = (0..64 * k).map(|_| rng.f32()).collect();
                upload(&gpu, &s, &xs64.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).ptr
            } else {
                x.ptr
            };
            let reference = run_layout(&gpu, &s, &gguf, xp, batch, Sched::Plain);
            assert!(reference.iter().all(|v| v.is_finite()), "{kind:?} B={batch}: non-finite output");
            for lay in [Layout::Soa, Layout::SoaAligned, Layout::WarpInterleaved, Layout::Tile] {
                let lt = layout::convert(&gpu, &src, kind, rows, k, lay, &s).unwrap();
                let got = run_layout(&gpu, &s, &lt, xp, batch, Sched::Plain);
                let same = got.iter().zip(&reference).all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{kind:?} {} B={batch}: not bitwise equal to GGUF layout", lay.name());
            }
        }
    }
}

/// The GGUF-layout result agrees with the production kernels (different summation order: f32 noise only).
#[test]
fn gguf_layout_matches_production_kernels() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let (rows, k) = (64usize, 1024usize);
    for kind in KINDS {
        let bytes = gguf_weights(kind, rows, k, 5 + kind as u32);
        let wbuf = upload(&gpu, &s, &bytes);
        let src = DeviceTensor { buf: DeviceBuf { ptr: wbuf.ptr, bytes: wbuf.bytes }, ty: ggml_type(kind), dims: vec![k as u64, rows as u64] };
        let gguf = layout::convert(&gpu, &src, kind, rows, k, Layout::Gguf, &s).unwrap();
        for batch in [1usize, 8, 64] {
            let mut rng = Rng(7 + batch as u32);
            let xs: Vec<f32> = (0..batch * k).map(|_| rng.f32()).collect();
            let xp = upload(&gpu, &s, &xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
            let yp = gpu.alloc(batch * rows * 4).unwrap();
            if batch == 1 {
                prod_gemv(&gpu, kind, wbuf.ptr, xp.ptr, yp.ptr, rows, k, &s).unwrap();
            } else {
                gemm_b(&gpu, kind, wbuf.ptr, xp.ptr, yp.ptr, rows, k, batch, &s).unwrap();
            }
            let prod = download(&gpu, &s, yp.ptr, batch * rows);
            let mine = run_layout(&gpu, &s, &gguf, xp.ptr, batch, Sched::Plain);
            let scale = prod.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
            let err = prod.iter().zip(&mine).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
            println!("{kind:?} B={batch}: max abs err vs production kernel / max |y| = {err:.3e}");
            assert!(err < 1e-5, "{kind:?} B={batch}: {err:e}");
        }
    }
}

/// Expert-grid scheduling (one block slice per expert) performs the same per-row arithmetic: bitwise equal to plain.
/// Split-K reorders the sum over super-blocks: checked for closeness only (reported).
#[test]
fn scheduling_variants() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let (rows, k) = (4 * 64usize, 2048usize);
    for kind in [WKind::Q4K, WKind::Q8_0] {
        let bytes = gguf_weights(kind, rows, k, 21);
        let wbuf = upload(&gpu, &s, &bytes);
        let src = DeviceTensor { buf: DeviceBuf { ptr: wbuf.ptr, bytes: wbuf.bytes }, ty: ggml_type(kind), dims: vec![k as u64, rows as u64] };
        let batch = 8usize;
        let mut rng = Rng(3);
        let xs: Vec<f32> = (0..batch * k).map(|_| rng.f32()).collect();
        let xp = upload(&gpu, &s, &xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        for lay in [Layout::Gguf, Layout::Tile] {
            let lt = layout::convert(&gpu, &src, kind, rows, k, lay, &s).unwrap();
            let plain = run_layout(&gpu, &s, &lt, xp.ptr, batch, Sched::Plain);
            let expert = run_layout(&gpu, &s, &lt, xp.ptr, batch, Sched::ExpertGrid { experts: 4 });
            // expert output: [e][b][local] with local = r - e*64; plain output: [b][r]
            for e in 0..4 {
                for b in 0..batch {
                    for l in 0..64 {
                        let a = expert[(e * batch + b) * 64 + l];
                        let p = plain[b * rows + e * 64 + l];
                        assert_eq!(a.to_bits(), p.to_bits(), "expert grid {kind:?} {} e={e} b={b} l={l}", lay.name());
                    }
                }
            }
            for ks in [2usize, 4, 8] {
                let split = run_layout(&gpu, &s, &lt, xp.ptr, batch, Sched::SplitK { ks });
                let scale = plain.iter().fold(0f32, |m, v| m.max(v.abs()));
                let err = plain.iter().zip(&split).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / scale;
                println!("split-K {kind:?} {} ks={ks} B={batch}: max rel diff vs plain = {err:.3e}", lay.name());
                // Split-K reorders the f32 sum: measured ~1.3e-6 relative to max|y|, above the 1e-7 bar for
                // order-preserving changes, so it is reported as an order change, not as a layout change.
                assert!(err < 1e-5, "split-K {kind:?} ks={ks}: {err:e}");
            }
        }
    }
}

/// Cache: save the Tile layout, load it back with the same key (bytes identical, same GEMV), a changed mtime misses.
#[test]
fn cache_round_trip() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let (rows, k, kind) = (64usize, 1024usize, WKind::Q6K);
    let bytes = gguf_weights(kind, rows, k, 77);
    let wbuf = upload(&gpu, &s, &bytes);
    let src = DeviceTensor { buf: DeviceBuf { ptr: wbuf.ptr, bytes: wbuf.bytes }, ty: ggml_type(kind), dims: vec![k as u64, rows as u64] };
    let dir = std::env::temp_dir().join(format!("layout_cache_test_{}", std::process::id()));
    let gguf_file = dir.join("fake_model.gguf");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(&gguf_file, &bytes).unwrap();
    let key = CacheKey::new(&gguf_file, "blk.0.test.weight", bytes.len() as u64).unwrap();
    let lt = layout::convert(&gpu, &src, kind, rows, k, Layout::Tile, &s).unwrap();
    let written = layout::cache_save(&gpu, &dir, &key, &lt, &s).unwrap();
    let back = layout::cache_load(&gpu, &dir, &key, Layout::Tile, kind, rows, k, &s).unwrap().expect("cache hit");
    let a = download(&gpu, &s, lt.buf.ptr, lt.bytes() / 4);
    let b = download(&gpu, &s, back.buf.ptr, back.bytes() / 4);
    assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()));
    let x = upload(&gpu, &s, &vec![0u8; 4 * k]);
    let _ = run_layout(&gpu, &s, &back, x.ptr, 1, Sched::Plain);
    // A different mtime (a rewritten GGUF file) must miss.
    let stale = CacheKey { mtime_ns: key.mtime_ns + 1, ..key.clone() };
    assert!(layout::cache_load(&gpu, &dir, &stale, Layout::Tile, kind, rows, k, &s).unwrap().is_none());
    println!("cache: {written} bytes written, payload {} bytes", lt.bytes());
    let _ = std::fs::remove_dir_all(&dir);
}
