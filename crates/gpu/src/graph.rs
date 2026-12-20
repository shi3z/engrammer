//! CUDA graphs for the decode step, and launch wrappers for the fused kernels in kernels/cuda/fuse.cu (module "fuse").
//!
//! `DecodeGraph::capture` records whatever the closure enqueues on a stream (cuStreamBeginCapture / cuStreamEndCapture),
//! instantiates it once, and `launch` replays it with one driver call. Kernel arguments are frozen at capture time, so a
//! captured closure may only use device buffers whose contents change between replays (see docs in the report:
//! step buffer for position, length, token id and page list). Nothing in the captured closure may allocate device
//! memory, read or write host memory that the GPU depends on, or synchronise.
use std::os::raw::{c_int, c_void};

use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::{check, CUdeviceptr, CUstream};

pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;

#[link(name = "cuda")]
extern "C" {
    fn cuStreamBeginCapture_v2(s: CUstream, mode: c_int) -> c_int;
    fn cuStreamEndCapture(s: CUstream, g: *mut CUgraph) -> c_int;
    fn cuGraphInstantiateWithFlags(exec: *mut CUgraphExec, g: CUgraph, flags: u64) -> c_int;
    fn cuGraphLaunch(exec: CUgraphExec, s: CUstream) -> c_int;
    fn cuGraphExecDestroy(exec: CUgraphExec) -> c_int;
    fn cuGraphDestroy(g: CUgraph) -> c_int;
}

/// CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: only this thread's unsafe CUDA calls are restricted during capture.
const CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

/// An instantiated graph of one decode step (or of any fixed launch sequence).
pub struct DecodeGraph {
    graph: CUgraph,
    exec: CUgraphExec,
}

impl DecodeGraph {
    /// Records `enqueue` on `s` and instantiates the result. The closure runs once, now, and queues work only; nothing
    /// executes until `launch`. If the closure fails, the capture is still ended and its error is returned.
    pub fn capture<F>(s: &Stream, enqueue: F) -> Result<Self, String>
    where
        F: FnOnce(&Stream) -> Result<(), String>,
    {
        check(unsafe { cuStreamBeginCapture_v2(s.0, CAPTURE_MODE_THREAD_LOCAL) }, "cuStreamBeginCapture")?;
        let r = enqueue(s);
        let mut g: CUgraph = std::ptr::null_mut();
        let end = check(unsafe { cuStreamEndCapture(s.0, &mut g) }, "cuStreamEndCapture");
        r?;
        end?;
        let mut exec: CUgraphExec = std::ptr::null_mut();
        let inst = check(unsafe { cuGraphInstantiateWithFlags(&mut exec, g, 0) }, "cuGraphInstantiate");
        if let Err(e) = inst {
            unsafe { cuGraphDestroy(g) };
            return Err(e);
        }
        Ok(Self { graph: g, exec })
    }

    /// Replays the captured sequence on `s` (asynchronous; ordered with other work on `s`).
    pub fn launch(&self, s: &Stream) -> Result<(), String> {
        check(unsafe { cuGraphLaunch(self.exec, s.0) }, "cuGraphLaunch")
    }
}

impl Drop for DecodeGraph {
    fn drop(&mut self) {
        unsafe {
            cuGraphExecDestroy(self.exec);
            cuGraphDestroy(self.graph);
        }
    }
}

// ---- launch wrappers for kernels/cuda/fuse.cu -------------------------------------------------------------------------

/// Fused `hc_combine` + the `hc_rms_norm` of the next mix. out = x + block*2*sigmoid(inject) (may alias x);
/// xn = rms_norm(out) * gamma. `x`, `out`, `xn` are [T, hc, n]; `block` is [T, n]; `inject` is [T, hc]; `gamma` [hc, n].
#[allow(clippy::too_many_arguments)]
pub fn hc_combine_rms_norm(gpu: &Gpu, n: usize, hc: usize, t: usize, x: CUdeviceptr, block: CUdeviceptr,
                           inject: CUdeviceptr, out: CUdeviceptr, gamma: CUdeviceptr, xn: CUdeviceptr, eps: f32,
                           s: &Stream) -> Result<(), String> {
    gpu.launch("fuse", "fuse_hc_combine_rms_norm", [hc as u32, t as u32, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(x), Arg::Ptr(block), Arg::Ptr(inject), Arg::Ptr(out), Arg::Ptr(gamma), Arg::Ptr(xn),
                 Arg::I32(n as i32), Arg::I32(hc as i32), Arg::F32(eps)])
}

/// Fused router GEMV (F32 [256, k]) + softmax + top-8 + renormalisation, see `fuse_moe_route` in fuse.cu.
/// `x` is [T, k]; `logits` is [T, 256] f32 scratch; `counter` is T u32 that must be zero before the first call (the
/// kernel resets it); `ids` [T, 8] i32; `wts` [T, 8] f32.
#[allow(clippy::too_many_arguments)]
pub fn moe_route(gpu: &Gpu, k: usize, t: usize, w: CUdeviceptr, x: CUdeviceptr, logits: CUdeviceptr, counter: CUdeviceptr,
                 ids: CUdeviceptr, wts: CUdeviceptr, s: &Stream) -> Result<(), String> {
    gpu.launch("fuse", "fuse_moe_route", [32, t as u32, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(w), Arg::Ptr(x), Arg::I32(k as i32), Arg::Ptr(logits), Arg::Ptr(counter), Arg::Ptr(ids),
                 Arg::Ptr(wts)])
}

/// moe_combine with the shared-expert sigmoid gate (F32 `gate_w` [d]) computed in-block from `xmix` [T, d].
/// `down` is [T*n_slots, d], `wts` [T, n_slots], `sh` [T, d], `out` [T, d].
#[allow(clippy::too_many_arguments)]
pub fn moe_combine_gate(gpu: &Gpu, d: usize, n_slots: usize, t: usize, down: CUdeviceptr, wts: CUdeviceptr,
                        sh: CUdeviceptr, gate_w: CUdeviceptr, xmix: CUdeviceptr, out: CUdeviceptr, s: &Stream)
    -> Result<(), String> {
    gpu.launch("fuse", "fuse_moe_combine_gate", [t as u32, 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(down), Arg::Ptr(wts), Arg::Ptr(sh), Arg::Ptr(gate_w), Arg::Ptr(xmix), Arg::Ptr(out),
                 Arg::I32(d as i32), Arg::I32(n_slots as i32)])
}
