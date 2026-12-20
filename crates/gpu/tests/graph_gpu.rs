//! Fused decode kernels (kernels/cuda/fuse.cu) against the unfused kernels they replace, and a CUDA graph capture of a
//! chain of those kernels: replay must give the same output as direct launch, and must read device-side inputs
//! (changed between replays) rather than values frozen at capture. Synthetic data only; no model file needed.
//! Run: flock $CLAUDE_JOB_DIR/tmp/gpu.lock ~/.cargo/bin/cargo test -p engrammer-gpu --test graph_gpu -- --nocapture
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};
use engrammer_gpu::gemv::{gemv, WKind};
use engrammer_gpu::graph::{hc_combine_rms_norm, moe_combine_gate, moe_route, DecodeGraph};

const N: usize = 2048; // n_embd
const HC: usize = 4;
const EXPERTS: usize = 256;
const TOPK: usize = 8;
const EPS: f32 = 1e-6;

struct Lcg(u32);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

fn upload(gpu: &Gpu, s: &Stream, host: &[f32]) -> DeviceBuf {
    let bytes = host.len() * 4;
    let dev = gpu.alloc(bytes).unwrap();
    let mut h = gpu.pinned(bytes).unwrap();
    for (dst, v) in h.as_mut_slice().chunks_exact_mut(4).zip(host) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
    gpu.h2d_async(dev.ptr, h.as_slice().as_ptr(), bytes, s).unwrap();
    s.sync().unwrap();
    dev
}

fn upload_at(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, host: &[f32]) {
    let bytes = host.len() * 4;
    let mut h = gpu.pinned(bytes).unwrap();
    for (dst, v) in h.as_mut_slice().chunks_exact_mut(4).zip(host) {
        dst.copy_from_slice(&v.to_le_bytes());
    }
    gpu.h2d_async(ptr, h.as_slice().as_ptr(), bytes, s).unwrap();
    s.sync().unwrap();
}

fn download(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, n: usize) -> Vec<f32> {
    let mut h = gpu.pinned(n * 4).unwrap();
    gpu.d2h_async(h.as_mut_slice().as_mut_ptr(), ptr, n * 4, s).unwrap();
    s.sync().unwrap();
    h.as_slice().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn download_i32(gpu: &Gpu, s: &Stream, ptr: CUdeviceptr, n: usize) -> Vec<i32> {
    download(gpu, s, ptr, n).into_iter().map(|v| v.to_bits() as i32).collect()
}

fn zeros(gpu: &Gpu, s: &Stream, bytes: usize) -> DeviceBuf {
    let b = gpu.alloc(bytes).unwrap();
    gpu.memset_async(b.ptr, 0, bytes, s).unwrap();
    s.sync().unwrap();
    b
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// Unfused: hc_combine then hc_rms_norm (kernels in hc.cu, launched as the model does).
fn unfused_combine_norm(gpu: &Gpu, s: &Stream, t: usize, x: CUdeviceptr, block: CUdeviceptr, inject: CUdeviceptr,
                        out: CUdeviceptr, gamma: CUdeviceptr, xn: CUdeviceptr) {
    let total = (t * HC * N) as u32;
    gpu.launch("hc", "hc_combine", [total.div_ceil(256), 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(x), Arg::Ptr(block), Arg::Ptr(inject), Arg::Ptr(out),
                 Arg::I32(t as i32), Arg::I32(N as i32), Arg::I32(HC as i32)]).unwrap();
    gpu.launch("hc", "hc_rms_norm", [HC as u32, t as u32, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(out), Arg::Ptr(gamma), Arg::Ptr(xn), Arg::I32(N as i32), Arg::I32(HC as i32), Arg::F32(EPS)])
        .unwrap();
}

#[test]
fn fused_hc_combine_rms_norm_matches_unfused() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    for t in [1usize, 3] {
        let mut r = Lcg(7 + t as u32);
        let x = upload(&gpu, &s, &r.vec(t * HC * N, 1.0));
        let block = upload(&gpu, &s, &r.vec(t * N, 1.0));
        let inject = upload(&gpu, &s, &r.vec(t * HC, 2.0));
        let gamma = upload(&gpu, &s, &r.vec(HC * N, 1.0));
        let (o1, n1) = (zeros(&gpu, &s, t * HC * N * 4), zeros(&gpu, &s, t * HC * N * 4));
        let (o2, n2) = (zeros(&gpu, &s, t * HC * N * 4), zeros(&gpu, &s, t * HC * N * 4));
        unfused_combine_norm(&gpu, &s, t, x.ptr, block.ptr, inject.ptr, o1.ptr, gamma.ptr, n1.ptr);
        hc_combine_rms_norm(&gpu, N, HC, t, x.ptr, block.ptr, inject.ptr, o2.ptr, gamma.ptr, n2.ptr, EPS, &s).unwrap();
        s.sync().unwrap();
        let (a, b) = (download(&gpu, &s, o1.ptr, t * HC * N), download(&gpu, &s, o2.ptr, t * HC * N));
        let (c, d) = (download(&gpu, &s, n1.ptr, t * HC * N), download(&gpu, &s, n2.ptr, t * HC * N));
        let (dout, dxn) = (max_abs_diff(&a, &b), max_abs_diff(&c, &d));
        println!("combine+rms t={t}: max |d out| {dout:e}, max |d xn| {dxn:e}");
        assert!(dout <= 1e-6 && dxn <= 1e-5, "fused combine+rms differs: out {dout} xn {dxn}");
    }
}

#[test]
fn fused_moe_route_matches_unfused() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    for t in [1usize, 4] {
        let mut r = Lcg(99 + t as u32);
        let w = upload(&gpu, &s, &r.vec(EXPERTS * N, 0.05));
        let x = upload(&gpu, &s, &r.vec(t * N, 1.0));
        let logits = zeros(&gpu, &s, t * EXPERTS * 4);
        let (ids1, wts1) = (zeros(&gpu, &s, t * TOPK * 4), zeros(&gpu, &s, t * TOPK * 4));
        let (ids2, wts2) = (zeros(&gpu, &s, t * TOPK * 4), zeros(&gpu, &s, t * TOPK * 4));
        let logits2 = zeros(&gpu, &s, t * EXPERTS * 4);
        // unfused: router GEMV per token (gemv_f32), then moe_route_top8
        for i in 0..t {
            gemv(&gpu, WKind::F32, w.ptr, x.ptr + (i * N * 4) as u64, logits.ptr + (i * EXPERTS * 4) as u64,
                 EXPERTS, N, &s).unwrap();
        }
        gpu.launch("moe", "moe_route_top8", [t as u32, 1, 1], [EXPERTS as u32, 1, 1], 0, &s,
                   &[Arg::Ptr(logits.ptr), Arg::Ptr(ids1.ptr), Arg::Ptr(wts1.ptr)]).unwrap();
        let counter = zeros(&gpu, &s, t * 4);
        moe_route(&gpu, N, t, w.ptr, x.ptr, logits2.ptr, counter.ptr, ids2.ptr, wts2.ptr, &s).unwrap();
        s.sync().unwrap();
        let (i1, i2) = (download_i32(&gpu, &s, ids1.ptr, t * TOPK), download_i32(&gpu, &s, ids2.ptr, t * TOPK));
        let (w1, w2) = (download(&gpu, &s, wts1.ptr, t * TOPK), download(&gpu, &s, wts2.ptr, t * TOPK));
        let dw = max_abs_diff(&w1, &w2);
        println!("route t={t}: ids equal {}, max |d wts| {dw:e}, ids[0] {:?}", i1 == i2, &i2[..TOPK]);
        assert_eq!(i1, i2, "fused router picks different experts");
        assert!(dw <= 1e-6, "fused router weights differ: {dw}");
    }
}

#[test]
fn fused_moe_combine_gate_matches_unfused() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    for t in [1usize, 3] {
        let mut r = Lcg(1234 + t as u32);
        let down = upload(&gpu, &s, &r.vec(t * TOPK * N, 1.0));
        let wts = upload(&gpu, &s, &r.vec(t * TOPK, 0.5).iter().map(|v| v.abs()).collect::<Vec<_>>());
        let sh = upload(&gpu, &s, &r.vec(t * N, 1.0));
        let gate_w = upload(&gpu, &s, &r.vec(N, 0.05));
        let xmix = upload(&gpu, &s, &r.vec(t * N, 1.0));
        let logit = zeros(&gpu, &s, t * 4);
        let (o1, o2) = (zeros(&gpu, &s, t * N * 4), zeros(&gpu, &s, t * N * 4));
        // unfused: shared gate GEMV (gemv_f32, one row per token), then moe_combine
        for i in 0..t {
            gemv(&gpu, WKind::F32, gate_w.ptr, xmix.ptr + (i * N * 4) as u64, logit.ptr + (i * 4) as u64, 1, N, &s)
                .unwrap();
        }
        gpu.launch("moe", "moe_combine", [t as u32, 1, 1], [256, 1, 1], 0, &s,
                   &[Arg::Ptr(down.ptr), Arg::Ptr(wts.ptr), Arg::Ptr(sh.ptr), Arg::Ptr(logit.ptr), Arg::Ptr(o1.ptr),
                     Arg::I32(N as i32), Arg::I32(TOPK as i32)]).unwrap();
        moe_combine_gate(&gpu, N, TOPK, t, down.ptr, wts.ptr, sh.ptr, gate_w.ptr, xmix.ptr, o2.ptr, &s).unwrap();
        s.sync().unwrap();
        let dif = max_abs_diff(&download(&gpu, &s, o1.ptr, t * N), &download(&gpu, &s, o2.ptr, t * N));
        println!("moe_combine+gate t={t}: max |d out| {dif:e}");
        assert!(dif <= 1e-5, "fused combine+gate differs: {dif}");
    }
}

/// The chain captured by the graph test: combine+rms -> router -> F32 GEMV -> combine with the shared gate.
struct Chain {
    x: DeviceBuf,
    block: DeviceBuf,
    inject: DeviceBuf,
    gamma: DeviceBuf,
    out: DeviceBuf,
    xn: DeviceBuf,
    router: DeviceBuf,
    logits: DeviceBuf,
    counter: DeviceBuf,
    ids: DeviceBuf,
    wts: DeviceBuf,
    w2: DeviceBuf,
    y: DeviceBuf,
    down: DeviceBuf,
    gate_w: DeviceBuf,
    fin: DeviceBuf,
}

fn chain(gpu: &Gpu, s: &Stream, c: &Chain) -> Result<(), String> {
    hc_combine_rms_norm(gpu, N, HC, 1, c.x.ptr, c.block.ptr, c.inject.ptr, c.out.ptr, c.gamma.ptr, c.xn.ptr, EPS, s)?;
    moe_route(gpu, N, 1, c.router.ptr, c.xn.ptr, c.logits.ptr, c.counter.ptr, c.ids.ptr, c.wts.ptr, s)?;
    gemv(gpu, WKind::F32, c.w2.ptr, c.xn.ptr, c.y.ptr, N, N, s)?;
    moe_combine_gate(gpu, N, TOPK, 1, c.down.ptr, c.wts.ptr, c.y.ptr, c.gate_w.ptr, c.xn.ptr, c.fin.ptr, s)
}

#[test]
fn graph_replay_matches_direct_launch() {
    let gpu = Gpu::open(0).unwrap();
    let s = gpu.stream().unwrap();
    let mut r = Lcg(4242);
    let c = Chain {
        x: upload(&gpu, &s, &r.vec(HC * N, 1.0)),
        block: upload(&gpu, &s, &r.vec(N, 1.0)),
        inject: upload(&gpu, &s, &r.vec(HC, 2.0)),
        gamma: upload(&gpu, &s, &r.vec(HC * N, 1.0)),
        out: zeros(&gpu, &s, HC * N * 4),
        xn: zeros(&gpu, &s, HC * N * 4),
        router: upload(&gpu, &s, &r.vec(EXPERTS * N, 0.05)),
        logits: zeros(&gpu, &s, EXPERTS * 4),
        counter: zeros(&gpu, &s, 4),
        ids: zeros(&gpu, &s, TOPK * 4),
        wts: zeros(&gpu, &s, TOPK * 4),
        w2: upload(&gpu, &s, &r.vec(N * N, 0.02)),
        y: zeros(&gpu, &s, N * 4),
        down: upload(&gpu, &s, &r.vec(TOPK * N, 1.0)),
        gate_w: upload(&gpu, &s, &r.vec(N, 0.05)),
        fin: zeros(&gpu, &s, N * 4),
    };
    let read_all = |label: &str| {
        let fin = download(&gpu, &s, c.fin.ptr, N);
        let ids = download_i32(&gpu, &s, c.ids.ptr, TOPK);
        let wts = download(&gpu, &s, c.wts.ptr, TOPK);
        let xn = download(&gpu, &s, c.xn.ptr, HC * N);
        println!("{label}: fin[0..3] {:?}, ids {:?}", &fin[..3], ids);
        (fin, ids, wts, xn)
    };
    let clear = || {
        for b in [&c.fin, &c.xn, &c.ids, &c.wts, &c.y, &c.out] {
            gpu.memset_async(b.ptr, 0, b.bytes, &s).unwrap();
        }
        s.sync().unwrap();
    };

    // direct launch
    chain(&gpu, &s, &c).unwrap();
    s.sync().unwrap();
    let direct = read_all("direct");

    // capture once, replay with cleared outputs: must reproduce the direct result exactly
    let g = DecodeGraph::capture(&s, |st| chain(&gpu, st, &c)).unwrap();
    clear();
    g.launch(&s).unwrap();
    s.sync().unwrap();
    let replay = read_all("replay");
    assert_eq!(direct.0, replay.0, "graph replay output differs from direct launch");
    assert_eq!(direct.1, replay.1);
    assert_eq!(direct.2, replay.2);
    assert_eq!(direct.3, replay.3);

    // change the device inputs (not the captured arguments) and replay again: must match a fresh direct launch
    let mut r2 = Lcg(777);
    upload_at(&gpu, &s, c.x.ptr, &r2.vec(HC * N, 1.0));
    upload_at(&gpu, &s, c.inject.ptr, &r2.vec(HC, 2.0));
    upload_at(&gpu, &s, c.block.ptr, &r2.vec(N, 1.0));
    clear();
    g.launch(&s).unwrap();
    s.sync().unwrap();
    let replay2 = read_all("replay after input change");
    clear();
    chain(&gpu, &s, &c).unwrap();
    s.sync().unwrap();
    let direct2 = read_all("direct after input change");
    assert_eq!(direct2.0, replay2.0, "replay did not read the updated device inputs");
    assert_eq!(direct2.1, replay2.1);
    assert_ne!(replay.0, replay2.0, "input change had no effect");
    println!("graph capture test: replay == direct (bitwise) before and after input change");
}
