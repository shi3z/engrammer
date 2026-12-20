//! Split-K (docs/SPLITK.md). Dense: the small path's three summation variants (two-stage, persistent, last-block) must agree
//! bit for bit, their counters must be zero after every launch, and all splits must match an f64 reference within the
//! f32 partial-sum error. MoE: split-K expert GEMVs on real layer 0 against expert-parallel (ks = 1). Env: ENGRAMMER_GGUF_DIR.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::gemm_b::{gemm_b_auto, gemm_b_path, gemm_b_small_splitk, gemm_b_split, pick, Path, SkVariant};
use engrammer_gpu::gemv::WKind;
use engrammer_gpu::moe::MoeLayer;
use engrammer_gpu::moe_b::{self, MoeBScratch};
use engrammer_gpu::splitk::{self, reference, Scratch, Variant};
use engrammer_model::hparams::Hparams;

fn uniform(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

fn upload_bytes(gpu: &Gpu, s: &Stream, bytes: &[u8]) -> DeviceBuf {
    let d = gpu.alloc(bytes.len()).unwrap();
    gpu.h2d_async(d.ptr, bytes.as_ptr(), bytes.len(), s).unwrap();
    s.sync().unwrap();
    d
}

fn upload_f32(gpu: &Gpu, s: &Stream, v: &[f32]) -> DeviceBuf {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload_bytes(gpu, s, &b)
}

fn download_f32(gpu: &Gpu, s: &Stream, src: CUdeviceptr, n: usize) -> Vec<f32> {
    let mut h = vec![0u8; n * 4];
    gpu.d2h_async(h.as_mut_ptr(), src, n * 4, s).unwrap();
    s.sync().unwrap();
    h.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn download_u32(gpu: &Gpu, s: &Stream, src: CUdeviceptr, n: usize) -> Vec<u32> {
    let mut h = vec![0u8; n * 4];
    gpu.d2h_async(h.as_mut_ptr(), src, n * 4, s).unwrap();
    s.sync().unwrap();
    h.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Y (b x rows, token-major) of a dense call, as f32.
struct Case {
    kind: WKind,
    rows: usize,
    k: usize,
    wh: Vec<u8>,
    xh: Vec<f32>,
    w: DeviceBuf,
    x: DeviceBuf,
}

fn case(gpu: &Gpu, s: &Stream, kind: WKind, rows: usize, k: usize, seed: u32) -> Case {
    let wh = reference::synth_quant(kind, rows, k, seed);
    let xh = uniform(32 * k, seed ^ 0x9e37);
    let w = upload_bytes(gpu, s, &wh);
    let x = upload_f32(gpu, s, &xh);
    Case { kind, rows, k, wh, xh, w, x }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut n, mut d) = (0f64, 0f64);
    for (p, q) in a.iter().zip(b) {
        let e = *p as f64 - *q as f64;
        n += e * e;
        d += (*q as f64) * (*q as f64);
    }
    (n / d.max(1e-300)).sqrt()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn small_splitk_variants_agree_and_match_reference() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let sm = splitk::sm_count(&gpu).unwrap();
    // rows = 100: the last row group is partial (row guard); K = 2048 holds 8 K-quant superblocks
    let rows = 100usize;
    let k = 2048usize;
    for kind in [WKind::Q8_0, WKind::Q4K, WKind::Q5K, WKind::Q6K] {
        let c = case(&gpu, &s, kind, rows, k, 0x51 + kind as u32);
        let cnt = gpu.alloc(rows * 4).unwrap();
        gpu.memset_async(cnt.ptr, 0, rows * 4, &s).unwrap();
        s.sync().unwrap();
        for b in [1usize, 3, 8] {
            let y = gpu.alloc(b * rows * 4).unwrap();
            // the production (ks = 1) path, as the reference for the split results
            gemm_b_path(&gpu, pick(kind, b), kind, c.w.ptr, c.x.ptr, y.ptr, rows, k, b, &s).unwrap();
            s.sync().unwrap();
            let base = download_f32(&gpu, &s, y.ptr, b * rows);
            let want = reference::gemm_f64(kind, &c.wh, rows, rows, k, &c.xh[..b * k], b);
            let (base_rel, _) = reference::errors(&base, &want);
            assert!(base_rel < 1e-6, "{kind:?} B={b}: production path rel L2 {base_rel:.3e}");
            for ks in [2usize, 4, 8] {
                let part = gpu.alloc(ks * b * rows * 4).unwrap();
                let mut two_stage: Option<Vec<f32>> = None;
                for v in [SkVariant::TwoStage, SkVariant::Persistent(sm * 2), SkVariant::LastBlock, SkVariant::LastBlock] {
                    gemm_b_small_splitk(&gpu, v, kind, c.w.ptr, c.x.ptr, y.ptr, part.ptr, cnt.ptr, rows, k, b, ks, &s)
                        .unwrap_or_else(|e| panic!("{kind:?} B={b} ks={ks} {v:?}: {e}"));
                    s.sync().unwrap();
                    let got = download_f32(&gpu, &s, y.ptr, b * rows);
                    let (rel, _) = reference::errors(&got, &want);
                    assert!(rel < 1e-5, "{kind:?} B={b} ks={ks} {v:?}: rel L2 vs f64 {rel:.3e}");
                    assert!(rel_l2(&got, &base) < 1e-5, "{kind:?} B={b} ks={ks} {v:?}: rel L2 vs ks=1 too large");
                    match (&two_stage, v) {
                        (None, SkVariant::TwoStage) => two_stage = Some(got),
                        (Some(ts), _) => assert_eq!(bits(&got), bits(ts), "{kind:?} B={b} ks={ks} {v:?} not bitwise two-stage"),
                        _ => {}
                    }
                    // the last-block counters are reset by their last block: all zero after every launch
                    if v == SkVariant::LastBlock {
                        let c_now = download_u32(&gpu, &s, cnt.ptr, rows);
                        assert!(c_now.iter().all(|&z| z == 0), "{kind:?} B={b} ks={ks}: counters not reset");
                    }
                }
                gpu.free(part).unwrap();
            }
            gpu.free(y).unwrap();
        }
        gpu.free(cnt).unwrap();
    }
}

#[test]
fn mma_splitk_matches_reference() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let rows = 130usize;
    let k = 2048usize;
    for kind in [WKind::Q8_0, WKind::Q4K, WKind::Q5K, WKind::Q6K] {
        let c = case(&gpu, &s, kind, rows, k, 0x77 + kind as u32);
        for b in [16usize, 32] {
            let y = gpu.alloc(b * rows * 4).unwrap();
            let want = reference::gemm_f64(kind, &c.wh, rows, rows, k, &c.xh[..b * k], b);
            for ks in [1usize, 2, 4, 8] {
                if kind == WKind::Q8_0 && (k / ks) % 256 != 0 {
                    continue;
                }
                let part = gpu.alloc(ks.max(1) * b * rows * 4).unwrap();
                gemm_b_split(&gpu, Path::Mma, kind, c.w.ptr, c.x.ptr, y.ptr, part.ptr, rows, k, b, ks, &s).unwrap();
                s.sync().unwrap();
                let got = download_f32(&gpu, &s, y.ptr, b * rows);
                let (rel, mx) = reference::errors(&got, &want);
                assert!(rel < 2e-5, "{kind:?} B={b} mma ks={ks}: rel L2 {rel:.3e} max {mx:.3e}");
                gpu.free(part).unwrap();
            }
            gpu.free(y).unwrap();
        }
    }
}

#[test]
fn invalid_splits_are_rejected() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let (rows, k) = (64usize, 2048usize);
    let c = case(&gpu, &s, WKind::Q6K, rows, k, 1);
    let y = gpu.alloc(rows * 4).unwrap();
    let part = gpu.alloc(16 * rows * 4).unwrap();
    let cnt = gpu.alloc(rows * 4).unwrap();
    // 3 parts of 2048 values do not hold whole K-quant superblocks; 16 parts of 128 are half superblocks
    assert!(gemm_b_small_splitk(&gpu, SkVariant::TwoStage, WKind::Q6K, c.w.ptr, c.x.ptr, y.ptr, part.ptr, cnt.ptr, rows, k, 1, 3, &s).is_err());
    assert!(gemm_b_small_splitk(&gpu, SkVariant::LastBlock, WKind::Q6K, c.w.ptr, c.x.ptr, y.ptr, part.ptr, cnt.ptr, rows, k, 1, 16, &s).is_err());
    // ks = 1 is not a split: the production path must be used
    assert!(gemm_b_small_splitk(&gpu, SkVariant::TwoStage, WKind::Q6K, c.w.ptr, c.x.ptr, y.ptr, part.ptr, cnt.ptr, rows, k, 1, 1, &s).is_err());
    // no scratch
    assert!(gemm_b_small_splitk(&gpu, SkVariant::TwoStage, WKind::Q6K, c.w.ptr, c.x.ptr, y.ptr, 0, cnt.ptr, rows, k, 1, 2, &s).is_err());
    // F32 is not split
    assert!(gemm_b_small_splitk(&gpu, SkVariant::TwoStage, WKind::F32, c.w.ptr, c.x.ptr, y.ptr, part.ptr, cnt.ptr, rows, k, 1, 2, &s).is_err());
}

#[test]
fn dispatch_table_is_valid_and_defaults_to_production() {
    for e in splitk::TABLE {
        let gran = if matches!(e.kind, WKind::Q4K | WKind::Q5K | WKind::Q6K) { 256 } else { 64 };
        assert!(e.k % (gran * e.ks) == 0 || e.ks == 1, "table entry {e:?} splits K below its block granularity");
        assert!(e.bmin >= 1 && e.bmin <= e.bmax && e.bmax <= 64, "table entry {e:?}: batch range");
        assert!(e.ks <= splitk::TABLE_MAX_KS, "table entry {e:?}: ks above the scratch");
        assert!(e.variant != Variant::Single || e.ks == 1, "table entry {e:?}: single variant with ks > 1");
    }
    for e in splitk::MOE_TABLE {
        assert!(e.k % (256 * e.ks) == 0 || e.ks == 1, "MoE table entry {e:?} splits below a superblock");
        assert!(e.ks <= splitk::TABLE_MAX_KS && e.variant == Variant::TwoStage, "MoE table entry {e:?}");
    }
    let p = splitk::choose(WKind::Q8_0, 7, 13, 1, 0);
    assert_eq!((p.ks, p.scratch_bytes), (1, 0));
    assert_eq!(splitk::part_bytes(2048, 8, 4), 4 * 8 * 2048 * 4);
}

#[test]
fn moe_splitk_matches_expert_parallel_on_layer0() {
    let dir = std::env::var("ENGRAMMER_GGUF_DIR")
        .unwrap_or_else(|_| "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL".into());
    let paths: Vec<PathBuf> = ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"]
        .iter()
        .map(|f| PathBuf::from(&dir).join(f))
        .collect();
    let mut g = GgufFile::open(&paths).expect("open GGUF shards");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let layer = MoeLayer::load(&gpu, &mut g, 0, &hp).expect("upload layer 0 MoE");
    let d = layer.n_embd;
    let sc = MoeBScratch::new(&gpu, &layer, 32).unwrap();
    for b in [8usize, 16, 32] {
        let xh = uniform(b * d, 0x3003 + b as u32);
        let x = upload_f32(&gpu, &s, &xh);
        let out = gpu.alloc(b * d * 4).unwrap();
        moe_b::forward_splitk(&gpu, &layer, &sc, x.ptr, out.ptr, b, 4, 1, 1, &s).unwrap();
        s.sync().unwrap();
        let base = download_f32(&gpu, &s, out.ptr, b * d);
        for (kg, kd) in [(2usize, 1usize), (4, 1), (8, 1), (2, 2), (8, 2)] {
            moe_b::forward_splitk(&gpu, &layer, &sc, x.ptr, out.ptr, b, 4, kg, kd, &s)
                .unwrap_or_else(|e| panic!("B={b} ks=({kg},{kd}): {e}"));
            s.sync().unwrap();
            let got = download_f32(&gpu, &s, out.ptr, b * d);
            let rel = rel_l2(&got, &base);
            assert!(rel < 1e-4, "B={b} ks=({kg},{kd}): rel L2 vs expert-parallel {rel:.3e}");
        }
        // the dispatch path (splitk::choose) agrees with expert-parallel within the same bound
        moe_b::forward(&gpu, &layer, &sc, x.ptr, out.ptr, b, 4, &s).unwrap();
        s.sync().unwrap();
        let disp = download_f32(&gpu, &s, out.ptr, b * d);
        assert!(rel_l2(&disp, &base) < 1e-4, "B={b}: dispatch path rel L2 {:.3e}", rel_l2(&disp, &base));
        gpu.free(x).unwrap();
        gpu.free(out).unwrap();
    }
    sc.free(&gpu).unwrap();
}

#[test]
fn gemm_b_auto_matches_production_within_f32_order() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    // shapes of the dispatch table: attn out (K = 4096) at B = 16 (mma, ks 4) and k/v (512 rows) at B = 4 (small, ks 2)
    for (kind, rows, k, b) in [(WKind::Q8_0, 2048usize, 4096usize, 16usize), (WKind::Q8_0, 512, 2048, 4), (WKind::Q8_0, 512, 2048, 16)] {
        let c = case(&gpu, &s, kind, rows, k, 0xabc + b as u32);
        let sc = Scratch::new(&gpu, &s, rows, 32, 8).unwrap();
        let y0 = gpu.alloc(b * rows * 4).unwrap();
        let y1 = gpu.alloc(b * rows * 4).unwrap();
        gemm_b_path(&gpu, pick(kind, b), kind, c.w.ptr, c.x.ptr, y0.ptr, rows, k, b, &s).unwrap();
        gemm_b_auto(&gpu, &sc, kind, c.w.ptr, c.x.ptr, y1.ptr, rows, k, b, &s).unwrap();
        s.sync().unwrap();
        let base = download_f32(&gpu, &s, y0.ptr, b * rows);
        let auto = download_f32(&gpu, &s, y1.ptr, b * rows);
        assert!(rel_l2(&auto, &base) < 1e-5, "gemm_b_auto {kind:?} {rows}x{k} B={b}: rel L2 {:.3e}", rel_l2(&auto, &base));
        // too-small scratch is refused, not silently run
        let small = Scratch::new(&gpu, &s, rows, 1, 1).unwrap();
        assert!(gemm_b_auto(&gpu, &small, kind, c.w.ptr, c.x.ptr, y1.ptr, rows, k, b, &s).is_err());
    }
}
