//! Token selection on the device (kernels/cuda/sample.cu, module `sample`). Logits [B, V] f32 stay on the device; the
//! outputs are ids [B] i32 and done [B] i32 (end-of-generation flag).
//!
//! - `argmax`: greedy, ties to the lowest index, as `engrammer_tokenizer::sampling::argmax`.
//! - `sample`: temperature / top-k / top-p with a per-sequence RNG state (u64 per sequence, splitmix64, advanced on the
//!   device). Top-k is taken over the 64 best candidates of the row (`k <= 64`); `temperature <= 0` is greedy.
//! - `stop_check`: done[b] = ids[b] is one of 248044, 248046, 248063, 248064, 248065.
//!
//! CPU model of the sampling draw (same RNG, same candidate order): `cpu_draw` below and the sample_gpu test.
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::{CUdeviceptr, DeviceBuf};

/// Candidates kept per row (the largest k of `sample`).
pub const TOPK: usize = 64;
/// End-of-generation token ids checked by `stop_check`.
pub const STOP_IDS: [i32; 5] = [248044, 248046, 248063, 248064, 248065];

/// Draw parameters. `temperature <= 0`: greedy. `top_k = 0`: the full candidate set (64). `top_p >= 1`: no nucleus cut.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrawCfg {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

/// Scratch for the top-64 candidates: values, indices, and a per-row flag (1 = exact fallback ran).
pub struct Sampler {
    pub max_b: usize,
    /// f32 [max_b, TOPK] candidate values, descending
    pub cv: DeviceBuf,
    /// i32 [max_b, TOPK] candidate indices
    pub ci: DeviceBuf,
    /// i32 [max_b]
    pub flag: DeviceBuf,
}

impl Sampler {
    pub fn new(gpu: &Gpu, max_b: usize) -> Result<Self, String> {
        if max_b == 0 {
            return Err("sample: max_b must be > 0".into());
        }
        Ok(Self {
            max_b,
            cv: gpu.alloc(max_b * TOPK * 4)?,
            ci: gpu.alloc(max_b * TOPK * 4)?,
            flag: gpu.alloc(max_b * 4)?,
        })
    }

    pub fn free(self, gpu: &Gpu) -> Result<(), String> {
        for b in [self.cv, self.ci, self.flag] {
            gpu.free(b)?;
        }
        Ok(())
    }
}

/// Greedy: ids[b] = argmax of logits[b, 0..v].
pub fn argmax(gpu: &Gpu, logits: CUdeviceptr, b: usize, v: usize, ids: CUdeviceptr, s: &Stream) -> Result<(), String> {
    gpu.launch("sample", "sample_argmax", [b as u32, 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(logits), Arg::I32(v as i32), Arg::Ptr(ids)])
}

/// Temperature / top-k / top-p draw for `b` rows of `v` logits. `rng` is u64 [b] (advanced by one step per row).
/// Writes ids [b] i32. Queued on `s`; no host readback.
#[allow(clippy::too_many_arguments)]
pub fn sample(gpu: &Gpu, sc: &Sampler, logits: CUdeviceptr, b: usize, v: usize, cfg: DrawCfg, rng: CUdeviceptr,
              ids: CUdeviceptr, s: &Stream) -> Result<(), String> {
    if b == 0 || b > sc.max_b {
        return Err(format!("sample: b = {b} outside 1..={}", sc.max_b));
    }
    if cfg.top_k > TOPK {
        return Err(format!("sample: top_k {} > {TOPK}", cfg.top_k));
    }
    let k = if cfg.top_k == 0 { TOPK } else { cfg.top_k };
    gpu.launch("sample", "sample_topk_cand", [b as u32, 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(logits), Arg::I32(v as i32), Arg::Ptr(sc.cv.ptr), Arg::Ptr(sc.ci.ptr), Arg::Ptr(sc.flag.ptr)])?;
    gpu.launch("sample", "sample_topk_exact", [b as u32, 1, 1], [256, 1, 1], 0, s,
               &[Arg::Ptr(logits), Arg::I32(v as i32), Arg::Ptr(sc.cv.ptr), Arg::Ptr(sc.ci.ptr), Arg::Ptr(sc.flag.ptr)])?;
    gpu.launch("sample", "sample_draw", [(b as u32).div_ceil(32), 1, 1], [32, 1, 1], 0, s,
               &[Arg::Ptr(sc.cv.ptr), Arg::Ptr(sc.ci.ptr), Arg::I32(b as i32), Arg::I32(k as i32),
                 Arg::F32(cfg.temperature), Arg::F32(cfg.top_p), Arg::Ptr(rng), Arg::Ptr(ids)])
}

/// done[b] = 1 when ids[b] is an end-of-generation id.
pub fn stop_check(gpu: &Gpu, ids: CUdeviceptr, b: usize, done: CUdeviceptr, s: &Stream) -> Result<(), String> {
    gpu.launch("sample", "sample_stop", [(b as u32).div_ceil(64), 1, 1], [64, 1, 1], 0, s,
               &[Arg::Ptr(ids), Arg::I32(b as i32), Arg::Ptr(done)])
}

/// Host to device copy of u64 values (setup of the RNG states; blocking).
pub fn upload_u64(gpu: &Gpu, dst: CUdeviceptr, vals: &[u64]) -> Result<(), String> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut pin = gpu.pinned(bytes.len())?;
    pin.as_mut_slice().copy_from_slice(&bytes);
    let s = gpu.stream()?;
    gpu.h2d_async(dst, pin.as_slice().as_ptr(), bytes.len(), &s)?;
    s.sync()
}

/// Host read of i32 values (blocking; measurement and tests).
pub fn download_i32(gpu: &Gpu, src: CUdeviceptr, n: usize, s: &Stream) -> Result<Vec<i32>, String> {
    let mut h = vec![0u8; n * 4];
    gpu.d2h_async(h.as_mut_ptr(), src, n * 4, s)?;
    s.sync()?;
    Ok(h.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// splitmix64 step as in sample.cu: advances `state` and returns the uniform draw in [0, 1) with 24 bits.
pub fn rng_next(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 * (1.0 / 16_777_216.0)
}

/// CPU model of `sample_draw` for one row, given the candidates (value, index) in key order (value desc, index asc)
/// as produced by the top-64 stage. Returns the id; advances `state` exactly as the device does.
pub fn cpu_draw(cands: &[(f32, i32)], cfg: DrawCfg, state: &mut u64) -> i32 {
    let u = rng_next(state);
    if cfg.temperature <= 0.0 {
        return cands[0].1;
    }
    let kk = if cfg.top_k == 0 || cfg.top_k > TOPK { TOPK } else { cfg.top_k }.min(cands.len());
    let mx = cands[0].0;
    let w: Vec<f32> = cands[..kk].iter().map(|c| ((c.0 - mx) / cfg.temperature).exp()).collect();
    let total: f32 = w.iter().fold(0f32, |a, &x| a + x);
    let mut n = kk;
    if cfg.top_p < 1.0 {
        let cut = cfg.top_p * total;
        let mut cum = 0f32;
        for (i, &x) in w.iter().enumerate() {
            cum += x;
            if cum >= cut {
                n = i + 1;
                break;
            }
        }
    }
    let mass: f32 = w[..n].iter().fold(0f32, |a, &x| a + x);
    let r = u * mass;
    let mut acc = 0f32;
    let mut pick = cands[n - 1].1;
    for i in 0..n {
        acc += w[i];
        if r < acc {
            pick = cands[i].1;
            break;
        }
    }
    pick
}
