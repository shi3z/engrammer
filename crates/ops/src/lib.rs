//! CPU reference operators for Qwen4-35B-A3B. Each function is the specification that the CUDA kernels are tested against.

/// RMSNorm over the last dimension: y = x / sqrt(mean(x^2) + eps) * w.   (ggml_rms_norm + weight multiply)
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert_eq!(w.len(), n);
    assert_eq!(out.len(), n);
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let scale = 1.0 / ((ss / n as f64) + eps as f64).sqrt();
    for i in 0..n {
        out[i] = (x[i] as f64 * scale) as f32 * w[i];
    }
}

/// Interleaved multi-section RoPE as used by Qwen4 (ggml GGML_ROPE_TYPE_IMROPE) for text-only input, where the four
/// position components are all equal to the token position.
/// `x` is one head of length `head_dim`; only the first `n_rot` values rotate. Pair m (0 <= m < n_rot/2) combines
/// elements m and m + n_rot/2 and rotates by angle pos * freq_base^(-2m / n_rot).
pub fn rope_imrope_text(x: &mut [f32], pos: usize, n_rot: usize, freq_base: f32) {
    let half = n_rot / 2;
    let theta_scale = (freq_base as f64).powf(-2.0 / n_rot as f64);
    let mut theta = pos as f64;
    for m in 0..half {
        let (s, c) = theta.sin_cos();
        let x0 = x[m] as f64;
        let x1 = x[m + half] as f64;
        x[m] = (x0 * c - x1 * s) as f32;
        x[m + half] = (x0 * s + x1 * c) as f32;
        theta *= theta_scale;
    }
}

/// Numerically stable softmax in place.
pub fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0f64;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v as f64;
    }
    for v in x.iter_mut() {
        *v = (*v as f64 / s) as f32;
    }
}

/// SiLU (x * sigmoid(x)).
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_matches_definition() {
        let x = [1.0f32, -2.0, 3.0, 0.5];
        let w = [1.0f32; 4];
        let mut y = [0f32; 4];
        rms_norm(&x, &w, 1e-6, &mut y);
        let ms = (1.0 + 4.0 + 9.0 + 0.25) / 4.0f64;
        for i in 0..4 {
            assert!((y[i] as f64 - x[i] as f64 / (ms + 1e-6).sqrt()).abs() < 1e-6);
        }
    }

    #[test]
    fn rope_pos_zero_is_identity() {
        let mut x: Vec<f32> = (0..256).map(|i| i as f32 * 0.01).collect();
        let before = x.clone();
        rope_imrope_text(&mut x, 0, 64, 1e7);
        assert_eq!(x, before);
    }

    #[test]
    fn softmax_sums_to_one() {
        let mut x = [0.1f32, 2.0, -1.0, 3.5];
        softmax(&mut x);
        let s: f32 = x.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
    }
}
