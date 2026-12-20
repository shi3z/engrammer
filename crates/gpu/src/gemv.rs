//! Dispatch of one matrix-vector product on quantized or float weights: y[r] = dot(W[r], x) for r in 0..rows.
use engrammer_backend_cuda::runtime::{Arg, Gpu, Stream};
use engrammer_backend_cuda::CUdeviceptr;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WKind {
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    F32,
    BF16,
}

impl WKind {
    fn kernel(self) -> &'static str {
        match self {
            WKind::Q8_0 => "gemv_q8_0",
            WKind::Q4K => "gemv_q4_k",
            WKind::Q5K => "gemv_q5_k",
            WKind::Q6K => "gemv_q6_k",
            WKind::F32 => "gemv_f32",
            WKind::BF16 => "gemv_bf16",
        }
    }
    /// Bytes of one row of `k` weights.
    pub fn row_bytes(self, k: usize) -> usize {
        match self {
            WKind::Q8_0 => k / 32 * 34,
            WKind::Q4K => k / 256 * 144,
            WKind::Q5K => k / 256 * 176,
            WKind::Q6K => k / 256 * 210,
            WKind::F32 => k * 4,
            WKind::BF16 => k * 2,
        }
    }
}

/// Launches the GEMV on `s`. `w` is a device pointer to `rows` consecutive rows; `x` has `k` floats; `y` has `rows`.
pub fn gemv(gpu: &Gpu, kind: WKind, w: CUdeviceptr, x: CUdeviceptr, y: CUdeviceptr, rows: usize, k: usize, s: &Stream) -> Result<(), String> {
    assert!(k % 256 == 0 || matches!(kind, WKind::F32 | WKind::BF16 | WKind::Q8_0), "k must be a block multiple");
    let block = 256u32;
    let grid = (rows as u32).div_ceil(block / 32);
    gpu.launch("gemv", kind.kernel(), [grid, 1, 1], [block, 1, 1], 0, s,
               &[Arg::Ptr(w), Arg::Ptr(x), Arg::Ptr(y), Arg::I32(rows as i32), Arg::I32(k as i32)])
}
