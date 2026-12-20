//! Batched decode (engrammer_gpu::fullattn_b) vs the single-sequence GPU layer (engrammer_gpu::fullattn, t = 1) on real
//! GGUF weights (blk.3, QSA indexer, compress ratio 4).
//!
//! For each case (B sequences of different lengths): the histories are prefilled identically into two pools P (batched)
//! and R (single-sequence reference). One batched decode step on P, then one `FullAttnLayer::forward` per sequence on R.
//! Checks: the layer outputs agree within 1e-5 relative (max abs diff / max abs of the reference row), and every page
//! of every sequence is byte-identical in P and R after the step (K, V, raw and pooled indexer keys).
//! Lengths run past 2048 tokens (more than 512 indexer blocks), so the top-k truncation is exercised.
//! Env `ENGRAMMER_GGUF_DIR` overrides the model directory.
use std::path::PathBuf;

use engrammer_backend_cuda::runtime::{Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gguf::GgufFile;
use engrammer_gpu::fullattn::{kv_config, FullAttnLayer, FullAttnScratch, KvPool, PageTable};
use engrammer_gpu::fullattn_b::{decode, out_rows, project_rows, BatchScratch, BatchTables};
use engrammer_model::full_attention::FullAttnConfig;
use engrammer_model::hparams::Hparams;

const PS: usize = 128;
const N_LAYERS: usize = 2;
const KV_LAYER: usize = 1;
const IL: usize = 3;
const MAX_B: usize = 8;
const MAX_LEN: usize = 4096;
const CHUNK: usize = 128;

fn model_dir() -> PathBuf {
    std::env::var_os("ENGRAMMER_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
    })
}

fn model_parts() -> [PathBuf; 2] {
    let d = model_dir();
    [d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), d.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")]
}

struct Lcg(u32);
impl Lcg {
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
                (self.0 >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
    }
}

fn to_dev(gpu: &Gpu, s: &Stream, host: &[f32]) -> DeviceBuf {
    let bytes = host.len() * 4;
    let dev = gpu.alloc(bytes).unwrap();
    let mut h = gpu.pinned(bytes).unwrap();
    for (d, v) in h.as_mut_slice().chunks_exact_mut(4).zip(host) {
        d.copy_from_slice(&v.to_le_bytes());
    }
    gpu.h2d_async(dev.ptr, h.as_slice().as_ptr(), bytes, s).unwrap();
    s.sync().unwrap();
    dev
}

fn from_dev_bytes(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, bytes: usize) -> Vec<u8> {
    let mut h = gpu.pinned(bytes).unwrap();
    gpu.d2h_async(h.as_mut_slice().as_mut_ptr(), ptr, bytes, s).unwrap();
    s.sync().unwrap();
    h.as_slice().to_vec()
}

fn from_dev_f32(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, n: usize) -> Vec<f32> {
    from_dev_bytes(gpu, s, ptr, n * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn max_abs(a: &[f32]) -> f32 {
    a.iter().fold(0f32, |m, v| m.max(v.abs()))
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
}

/// Prefills positions [0, n) of sequence `tab` in chunks of CHUNK through the single-sequence layer.
fn prefill(gpu: &Gpu, s: &Stream, layer: &FullAttnLayer, pool: &mut KvPool, tab: &mut PageTable, sc: &mut FullAttnScratch,
           hist: &[f32], ne: usize) {
    let n = hist.len() / ne;
    let y = gpu.alloc(CHUNK * ne * 4).unwrap();
    let mut start = 0;
    while start < n {
        let t = (n - start).min(CHUNK);
        let x = to_dev(gpu, s, &hist[start * ne..(start + t) * ne]);
        layer.forward(gpu, s, pool, tab, sc, start, t, x.ptr, y.ptr).unwrap();
        gpu.free(x).unwrap();
        start += t;
    }
    gpu.free(y).unwrap();
}

fn run_case(gpu: &Gpu, s: &Stream, layer: &FullAttnLayer, cfg: &FullAttnConfig, lens: &[usize], seed: u32) {
    let ne = cfg.n_embd;
    let b_n = lens.len();
    let cap: usize = lens.iter().map(|l| l.div_ceil(PS)).sum::<usize>() + 4;
    let mut pool_p = KvPool::new(gpu, kv_config(cfg, PS, N_LAYERS).unwrap(), cap).unwrap();
    let mut pool_r = KvPool::new(gpu, kv_config(cfg, PS, N_LAYERS).unwrap(), cap).unwrap();
    let mut sc = FullAttnScratch::new(gpu, cfg, PS, CHUNK, MAX_LEN).unwrap();
    let mut rng = Lcg(seed);

    // identical histories (len - 1 positions) in both pools, sequence by sequence
    let mut tab_p: Vec<PageTable> = Vec::new();
    let mut tab_r: Vec<PageTable> = Vec::new();
    for &l in lens {
        let hist = rng.vec((l - 1) * ne);
        let mut tp = PageTable::new(PS).unwrap();
        prefill(gpu, s, layer, &mut pool_p, &mut tp, &mut sc, &hist, ne);
        let mut tr = PageTable::new(PS).unwrap();
        prefill(gpu, s, layer, &mut pool_r, &mut tr, &mut sc, &hist, ne);
        tab_p.push(tp);
        tab_r.push(tr);
    }

    // the step: one new token per sequence
    let x_host = rng.vec(b_n * ne);
    let x = to_dev(gpu, s, &x_host);
    let y_b = gpu.alloc(b_n * ne * 4).unwrap();
    let y_r = gpu.alloc(b_n * ne * 4).unwrap();
    for (i, &l) in lens.iter().enumerate() {
        tab_p[i].reserve(gpu, &mut pool_p, s, l).unwrap();
        tab_r[i].reserve(gpu, &mut pool_r, s, l).unwrap();
    }

    let mut bt = BatchTables::new(gpu, MAX_B, MAX_LEN / PS, PS).unwrap();
    let bs = BatchScratch::new(gpu, cfg, MAX_B, MAX_LEN).unwrap();
    let pages: Vec<&[u32]> = tab_p.iter().map(|t| t.pages()).collect();
    bt.upload(gpu, s, lens, &pages).unwrap();
    project_rows(layer, gpu, s, x.ptr, b_n, &bs).unwrap();
    let max_len = *lens.iter().max().unwrap();
    decode(layer, gpu, s, &pool_p, &bt, &bs, b_n, max_len).unwrap();
    out_rows(layer, gpu, s, &bs, b_n, y_b.ptr).unwrap();
    s.sync().unwrap();

    // reference: one single-sequence step per sequence on pool R
    for (i, &l) in lens.iter().enumerate() {
        let xi = x.ptr + (i * ne * 4) as u64;
        let yi = y_r.ptr + (i * ne * 4) as u64;
        layer.forward(gpu, s, &mut pool_r, &mut tab_r[i], &mut sc, l - 1, 1, xi, yi).unwrap();
    }
    s.sync().unwrap();

    let yb = from_dev_f32(gpu, s, y_b.ptr, b_n * ne);
    let yr = from_dev_f32(gpu, s, y_r.ptr, b_n * ne);
    for i in 0..b_n {
        let (a, r) = (&yb[i * ne..(i + 1) * ne], &yr[i * ne..(i + 1) * ne]);
        let scale = max_abs(r);
        assert!(scale > 0.0, "seq {i}: reference output is zero");
        let rel = max_abs_diff(a, r) / scale;
        println!("B={b_n} seq {i} len {:5} blocks {:4} output rel err {rel:.3e}", lens[i], lens[i] / 4);
        assert!(rel <= 1e-5, "seq {i} (len {}): relative error {rel:e}", lens[i]);
    }

    // KV pages: byte-identical for every page of every sequence
    let pb = pool_p.cfg.page_bytes();
    let mut pages_checked = 0;
    for i in 0..b_n {
        assert_eq!(tab_p[i].pages(), tab_r[i].pages(), "seq {i}: page ids differ");
        for &p in tab_p[i].pages() {
            let bp = from_dev_bytes(gpu, s, pool_p.page_ptr(p), pb);
            let br = from_dev_bytes(gpu, s, pool_r.page_ptr(p), pb);
            let ndiff = bp.iter().zip(&br).filter(|(a, b)| a != b).count();
            assert_eq!(ndiff, 0, "seq {i}, page {p}: {ndiff} bytes differ");
            pages_checked += 1;
        }
    }
    println!("B={b_n}: {pages_checked} pages byte-identical");

    bt.free(gpu).unwrap();
    bs.free(gpu).unwrap();
    gpu.free(x).unwrap();
    gpu.free(y_b).unwrap();
    gpu.free(y_r).unwrap();
    sc.free(gpu).unwrap();
    pool_p.free(gpu).unwrap();
    pool_r.free(gpu).unwrap();
}

#[test]
fn batched_decode_matches_single_sequence() {
    let parts = model_parts();
    let mut g = GgufFile::open(&parts[..]).expect("open GGUF");
    let hp = Hparams::from_gguf(&g).expect("hparams");
    let gpu = Gpu::open(0).expect("open GPU");
    let s = gpu.stream().unwrap();
    let layer = FullAttnLayer::load(&gpu, &mut g, IL, FullAttnConfig::from_hparams(&hp, 4), KV_LAYER).expect("layer");
    let cfg = &layer.cfg;
    run_case(&gpu, &s, &layer, cfg, &[40], 1);
    run_case(&gpu, &s, &layer, cfg, &[40, 300, 1100], 2);
    run_case(&gpu, &s, &layer, cfg, &[40, 300, 1100, 2301, 129, 2050], 3);
}
