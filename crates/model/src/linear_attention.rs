//! Linear attention block (gated delta net, `build_layer_attn_linear` in llama.cpp qwen4exp) for Qwen4-35B-A3B.
//! CPU reference. Input and output are the block's own tensors: the caller applies the pre-norm and the residual.
//!
//! Per token t (x = normalised hidden state, 2048):
//!   qkvz = attn_qkv_gate x                 [12288] = qkv (8192) | z (4096)
//!   ba   = ssm_beta_alpha x                [64]    = beta_raw (32) | alpha (32)
//!   beta = sigmoid(beta_raw)                        [32 value heads]
//!   gate = softplus(alpha + ssm_dt.bias) * ssm_a    [32], decay = exp(gate) <= 1
//!   conv = silu(causal depthwise conv of qkv, kernel 4, state = last 3 pre-conv qkv vectors)
//!   q = conv[0..2048]   -> 16 key heads x 128, k = conv[2048..4096] -> 16 x 128, v = conv[4096..8192] -> 32 x 128
//!   q, k <- x / sqrt(|x|^2 + eps) per head;  value head h uses q/k head h % 16 (ggml tiled broadcast)
//!   per value head:  S <- decay * S;  r = v - S^T k;  S <- S + beta * k r^T;  o = S^T q / sqrt(128)
//!   o_h <- rmsnorm(o_h) * ssm_norm * sigmoid(z_h)   (z_h = z[h*128 .. (h+1)*128])
//!   y = ssm_out (4096 -> 2048) of the concatenated o
//!
//! Prefill over T tokens and T single-token decode steps run the same per-token code and give the same state.

use crate::hparams::Hparams;
use crate::weights::Weights;

/// Shape of the block. Qwen4-35B-A3B: d_model 2048, 16 key heads, 32 value heads, head_dim 128, conv kernel 4.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearDims {
    pub d_model: usize,
    pub n_k_heads: usize,  // ssm_n_group
    pub n_v_heads: usize,  // ssm_dt_rank
    pub head_dim: usize,   // ssm_d_state (key dim == value dim)
    pub conv_kernel: usize, // ssm_conv_kernel
    pub eps: f32,          // layer_norm_rms_epsilon
}

impl LinearDims {
    pub fn from_hparams(hp: &Hparams) -> Self {
        assert_eq!(hp.ssm_d_inner, hp.ssm_dt_rank * hp.ssm_d_state, "ssm_d_inner must be dt_rank * d_state");
        Self {
            d_model: hp.n_embd,
            n_k_heads: hp.ssm_n_group,
            n_v_heads: hp.ssm_dt_rank,
            head_dim: hp.ssm_d_state,
            conv_kernel: hp.ssm_conv_kernel,
            eps: hp.rms_eps,
        }
    }
    /// q (and k) width: 2048 for the real model.
    pub fn key_dim(&self) -> usize { self.n_k_heads * self.head_dim }
    /// v width == ssm_d_inner: 4096.
    pub fn value_dim(&self) -> usize { self.n_v_heads * self.head_dim }
    /// conv channels: q | k | v = 8192.
    pub fn conv_channels(&self) -> usize { 2 * self.key_dim() + self.value_dim() }
    /// rows of attn_qkv_gate: conv channels followed by z = 12288.
    pub fn qkvz_rows(&self) -> usize { self.conv_channels() + self.value_dim() }
    /// recurrent state length: n_v_heads * head_dim * head_dim.
    pub fn state_len(&self) -> usize { self.n_v_heads * self.head_dim * self.head_dim }
}

/// Per-layer state owned by the caller. Plain data: clone it to snapshot or branch.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearState {
    /// Conv history, `conv[c * (K-1) + k]`: channel c, k = 0 is the oldest of the K-1 pre-conv inputs.
    pub conv: Vec<f32>,
    /// Recurrent state, `recurrent[h * S*S + j * S + i]` = S_h[i][j] (i = key index, fastest; j = value index).
    pub recurrent: Vec<f32>,
}

impl LinearState {
    pub fn zeros(d: &LinearDims) -> Self {
        Self {
            conv: vec![0.0; d.conv_channels() * (d.conv_kernel - 1)],
            recurrent: vec![0.0; d.state_len()],
        }
    }
}

/// Small per-layer tensors, copied out of the GGUF (F32 in the file).
#[derive(Clone, Debug)]
pub struct LinearParams {
    /// ssm_conv1d.weight, GGUF [4, 8192]: `conv_w[c * K + j]`, j = 0 multiplies the oldest input.
    pub conv_w: Vec<f32>,
    /// ssm_a [32] (negative: -exp(A_log)).
    pub a: Vec<f32>,
    /// ssm_dt.bias [32].
    pub dt_bias: Vec<f32>,
    /// ssm_norm.weight [128].
    pub norm: Vec<f32>,
}

impl LinearParams {
    pub fn load(w: &mut Weights, layer: usize) -> Result<Self, String> {
        Ok(Self {
            conv_w: w.f32_tensor(&tname(layer, "ssm_conv1d.weight"))?.to_vec(),
            a: w.f32_tensor(&tname(layer, "ssm_a"))?.to_vec(),
            dt_bias: w.f32_tensor(&tname(layer, "ssm_dt.bias"))?.to_vec(),
            norm: w.f32_tensor(&tname(layer, "ssm_norm.weight"))?.to_vec(),
        })
    }
}

/// Projections of one token, after the gate and beta computation.
#[derive(Clone, Debug, PartialEq)]
pub struct Proj {
    /// Pre-conv qkv, length conv_channels.
    pub qkv: Vec<f32>,
    /// Gate z, length value_dim.
    pub z: Vec<f32>,
    /// beta per value head (already sigmoid).
    pub beta: Vec<f32>,
    /// log-decay per value head (softplus(alpha + dt_bias) * ssm_a); the decay is exp(gate).
    pub gate: Vec<f32>,
}

fn tname(layer: usize, suffix: &str) -> String {
    format!("blk.{layer}.{suffix}")
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// Split the two projection outputs and compute beta and the gate (ggml: sigmoid, add dt_bias, softplus, mul ssm_a).
pub fn split_projection(d: &LinearDims, p: &LinearParams, qkvz: &[f32], ba: &[f32]) -> Proj {
    let nv = d.n_v_heads;
    assert_eq!(qkvz.len(), d.qkvz_rows());
    assert_eq!(ba.len(), 2 * nv);
    let ch = d.conv_channels();
    Proj {
        qkv: qkvz[..ch].to_vec(),
        z: qkvz[ch..].to_vec(),
        beta: (0..nv).map(|h| sigmoid(ba[h])).collect(),
        gate: (0..nv).map(|h| softplus(ba[nv + h] + p.dt_bias[h]) * p.a[h]).collect(),
    }
}

/// Projections of one token from the GGUF weights (the only part that touches the quantized tensors).
pub fn project(w: &mut Weights, layer: usize, d: &LinearDims, p: &LinearParams, x: &[f32]) -> Result<Proj, String> {
    let qkvz = w.matvec(&tname(layer, "attn_qkv_gate.weight"), x)?;
    let ba = w.matvec(&tname(layer, "ssm_beta_alpha.weight"), x)?;
    Ok(split_projection(d, p, &qkvz, &ba))
}

/// One token of the causal depthwise conv followed by silu. `hist` is the K-1 pre-conv inputs per channel
/// (oldest first) and is shifted in place; `x` is the pre-conv input of this token.
pub fn conv_step(hist: &mut [f32], kernel: &[f32], x: &[f32], k: usize, out: &mut [f32]) {
    let h = k - 1;
    for c in 0..x.len() {
        let hc = &mut hist[c * h..(c + 1) * h];
        let w = &kernel[c * k..(c + 1) * k];
        let mut s = w[k - 1] * x[c];
        for j in 0..h {
            s += w[j] * hc[j];
        }
        if h > 0 {
            hc.copy_within(1.., 0);
            hc[h - 1] = x[c];
        }
        out[c] = silu(s);
    }
}

/// x / sqrt(|x|^2 + eps): the ggml build_gdn_l2_norm (rms_norm with eps/n, scaled by 1/sqrt(n)).
pub fn l2_normalize(x: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let s = 1.0 / (ss + eps).sqrt();
    for v in x.iter_mut() {
        *v *= s;
    }
}

/// One token of the gated delta rule over all value heads. `q`, `k` are [n_k_heads * S], `v` is [n_v_heads * S],
/// `decay` and `beta` are per value head. Writes the unnormalised output [n_v_heads * S] (already scaled by 1/sqrt(S)).
pub fn delta_step(
    d: &LinearDims,
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: &[f32],
    beta: &[f32],
    out: &mut [f32],
) {
    let s = d.head_dim;
    let scale = 1.0 / (s as f32).sqrt();
    for h in 0..d.n_v_heads {
        let kh = h % d.n_k_heads;
        let qh = &q[kh * s..(kh + 1) * s];
        let kk = &k[kh * s..(kh + 1) * s];
        let vh = &v[h * s..(h + 1) * s];
        let st = &mut state[h * s * s..(h + 1) * s * s];
        let dec = decay[h];
        let bt = beta[h];
        for x in st.iter_mut() {
            *x *= dec;
        }
        for j in 0..s {
            let row = &mut st[j * s..(j + 1) * s];
            let sk: f32 = row.iter().zip(kk).map(|(a, b)| a * b).sum();
            let r = (vh[j] - sk) * bt;
            for (rv, kv) in row.iter_mut().zip(kk) {
                *rv += kv * r;
            }
            let o: f32 = row.iter().zip(qh).map(|(a, b)| a * b).sum();
            out[h * s + j] = o * scale;
        }
    }
}

/// Everything after the projections, for a run of tokens. Updates `state` and returns the gated, normalised
/// outputs [projs.len() * value_dim] (input of ssm_out).
pub fn core(d: &LinearDims, p: &LinearParams, state: &mut LinearState, projs: &[Proj]) -> Vec<f32> {
    let s = d.head_dim;
    let kd = d.key_dim();
    let vd = d.value_dim();
    assert_eq!(state.conv.len(), d.conv_channels() * (d.conv_kernel - 1));
    assert_eq!(state.recurrent.len(), d.state_len());
    assert_eq!(p.conv_w.len(), d.conv_channels() * d.conv_kernel);
    assert_eq!(p.a.len(), d.n_v_heads);
    assert_eq!(p.dt_bias.len(), d.n_v_heads);
    assert_eq!(p.norm.len(), s);

    let mut conv_out = vec![0f32; d.conv_channels()];
    let mut o = vec![0f32; vd];
    let mut out = vec![0f32; projs.len() * vd];
    for (t, pr) in projs.iter().enumerate() {
        conv_step(&mut state.conv, &p.conv_w, &pr.qkv, d.conv_kernel, &mut conv_out);
        let mut q = conv_out[..kd].to_vec();
        let mut k = conv_out[kd..2 * kd].to_vec();
        let v = &conv_out[2 * kd..];
        for hd in q.chunks_mut(s) {
            l2_normalize(hd, d.eps);
        }
        for hd in k.chunks_mut(s) {
            l2_normalize(hd, d.eps);
        }
        let decay: Vec<f32> = pr.gate.iter().map(|g| g.exp()).collect();
        delta_step(d, &mut state.recurrent, &q, &k, v, &decay, &pr.beta, &mut o);
        for h in 0..d.n_v_heads {
            let oh = &o[h * s..(h + 1) * s];
            let ms: f32 = oh.iter().map(|x| x * x).sum::<f32>() / s as f32;
            let r = 1.0 / (ms + d.eps).sqrt();
            for j in 0..s {
                out[t * vd + h * s + j] = oh[j] * r * p.norm[j] * sigmoid(pr.z[h * s + j]);
            }
        }
    }
    out
}

/// Linear attention block over `T = x.len() / d_model` tokens (x is row-major, one token per d_model slice).
/// Updates `state` and returns the block output [T * d_model] (before the residual).
pub fn prefill(
    w: &mut Weights,
    layer: usize,
    d: &LinearDims,
    p: &LinearParams,
    state: &mut LinearState,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    let dm = d.d_model;
    assert!(!x.is_empty() && x.len() % dm == 0, "input must be T * d_model");
    let t = x.len() / dm;
    let mut projs = Vec::with_capacity(t);
    for i in 0..t {
        projs.push(project(w, layer, d, p, &x[i * dm..(i + 1) * dm])?);
    }
    let core_out = core(d, p, state, &projs);
    let vd = d.value_dim();
    let name = tname(layer, "ssm_out.weight");
    let mut y = Vec::with_capacity(t * dm);
    for i in 0..t {
        y.extend(w.matvec(&name, &core_out[i * vd..(i + 1) * vd])?);
    }
    Ok(y)
}

/// Single-token decode step: `prefill` with one token.
pub fn decode(
    w: &mut Weights,
    layer: usize,
    d: &LinearDims,
    p: &LinearParams,
    state: &mut LinearState,
    x: &[f32],
) -> Result<Vec<f32>, String> {
    assert_eq!(x.len(), d.d_model, "decode takes one token");
    prefill(w, layer, d, p, state, x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engrammer_gguf::GgufFile;
    use std::io::Write;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
    }

    fn small_dims() -> LinearDims {
        LinearDims { d_model: 16, n_k_heads: 2, n_v_heads: 4, head_dim: 8, conv_kernel: 4, eps: 1e-6 }
    }

    fn synth_params(d: &LinearDims, rng: &mut Rng) -> LinearParams {
        LinearParams {
            conv_w: rng.vec(d.conv_channels() * d.conv_kernel, 0.5),
            a: (0..d.n_v_heads).map(|_| -(0.1 + rng.next().abs())).collect(),
            dt_bias: rng.vec(d.n_v_heads, 0.5),
            norm: (0..d.head_dim).map(|_| 1.0 + 0.2 * rng.next()).collect(),
        }
    }

    fn synth_projs(d: &LinearDims, rng: &mut Rng, t: usize) -> Vec<Proj> {
        (0..t)
            .map(|_| Proj {
                qkv: rng.vec(d.conv_channels(), 1.0),
                z: rng.vec(d.value_dim(), 1.0),
                beta: (0..d.n_v_heads).map(|_| sigmoid(rng.next() * 2.0)).collect(),
                gate: (0..d.n_v_heads).map(|_| softplus(rng.next()) * -0.7).collect(),
            })
            .collect()
    }

    /// Direct transcription of the spec: sequences first, matrices S[i][j] in f64, no in-place tricks.
    fn naive(d: &LinearDims, p: &LinearParams, projs: &[Proj]) -> Vec<f64> {
        let (s, t_len, kd, vd, ch, kk) = (d.head_dim, projs.len(), d.key_dim(), d.value_dim(), d.conv_channels(), d.conv_kernel);
        // conv inputs per channel over the whole sequence, zero history
        let mut conv = vec![vec![0f64; t_len]; ch];
        for c in 0..ch {
            for t in 0..t_len {
                let mut acc = 0f64;
                for j in 0..kk {
                    // tap j multiplies the input at time t - (K-1) + j
                    if t + j + 1 >= kk {
                        let src = t + j + 1 - kk;
                        acc += p.conv_w[c * kk + j] as f64 * projs[src].qkv[c] as f64;
                    }
                }
                conv[c][t] = acc / (1.0 + (-acc).exp());
            }
        }
        let mut out = vec![0f64; t_len * vd];
        for h in 0..d.n_v_heads {
            let kh = h % d.n_k_heads;
            let mut st = vec![vec![0f64; s]; s]; // st[i][j]
            for t in 0..t_len {
                let q: Vec<f64> = (0..s).map(|i| conv[kh * s + i][t]).collect();
                let k: Vec<f64> = (0..s).map(|i| conv[kd + kh * s + i][t]).collect();
                let v: Vec<f64> = (0..s).map(|j| conv[2 * kd + h * s + j][t]).collect();
                let nq = (q.iter().map(|x| x * x).sum::<f64>() + d.eps as f64).sqrt();
                let nk = (k.iter().map(|x| x * x).sum::<f64>() + d.eps as f64).sqrt();
                let q: Vec<f64> = q.iter().map(|x| x / nq).collect();
                let k: Vec<f64> = k.iter().map(|x| x / nk).collect();
                let dec = (projs[t].gate[h] as f64).exp();
                let beta = projs[t].beta[h] as f64;
                // decay
                for i in 0..s {
                    for j in 0..s {
                        st[i][j] *= dec;
                    }
                }
                // delta
                let r: Vec<f64> = (0..s)
                    .map(|j| v[j] - (0..s).map(|i| st[i][j] * k[i]).sum::<f64>())
                    .collect();
                for i in 0..s {
                    for j in 0..s {
                        st[i][j] += beta * k[i] * r[j];
                    }
                }
                let o: Vec<f64> = (0..s)
                    .map(|j| (0..s).map(|i| st[i][j] * q[i]).sum::<f64>() / (s as f64).sqrt())
                    .collect();
                let ms = o.iter().map(|x| x * x).sum::<f64>() / s as f64;
                let rs = 1.0 / (ms + d.eps as f64).sqrt();
                for j in 0..s {
                    let zv = projs[t].z[h * s + j] as f64;
                    out[t * vd + h * s + j] = o[j] * rs * p.norm[j] as f64 / (1.0 + (-zv).exp());
                }
            }
        }
        out
    }

    fn max_err(a: &[f32], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn recurrence_matches_naive_loop() {
        let d = small_dims();
        let mut rng = Rng(7);
        let p = synth_params(&d, &mut rng);
        let projs = synth_projs(&d, &mut rng, 9);
        let want = naive(&d, &p, &projs);
        let mut st = LinearState::zeros(&d);
        let got = core(&d, &p, &mut st, &projs);
        let e = max_err(&got, &want);
        assert!(e < 1e-5, "max abs err {e}");
    }

    #[test]
    fn prefill_equals_sequential_decode_and_snapshot_branches() {
        let d = small_dims();
        let mut rng = Rng(99);
        let p = synth_params(&d, &mut rng);
        let projs = synth_projs(&d, &mut rng, 7);

        // all tokens at once
        let mut sa = LinearState::zeros(&d);
        let ya = core(&d, &p, &mut sa, &projs);

        // one token at a time, with a clone taken after 3 tokens that is then continued separately
        let mut sb = LinearState::zeros(&d);
        let mut yb = Vec::new();
        let mut snap = None;
        for (i, pr) in projs.iter().enumerate() {
            yb.extend(core(&d, &p, &mut sb, std::slice::from_ref(pr)));
            if i == 2 {
                snap = Some(sb.clone());
            }
        }
        assert_eq!(ya, yb, "prefill output must equal sequential decode output");
        assert_eq!(sa, sb, "prefill state must equal sequential decode state");

        // branch: continue the snapshot with the last 4 tokens and compare with the full run
        let mut branch = snap.unwrap();
        let yc = core(&d, &p, &mut branch, &projs[3..]);
        assert_eq!(&yc[..], &ya[3 * d.value_dim()..], "branch from snapshot must reproduce the run");
        assert_eq!(branch, sa);
    }

    #[test]
    fn conv_step_matches_causal_window() {
        let k = 4;
        let ch = 3;
        let mut rng = Rng(3);
        let kernel = rng.vec(ch * k, 1.0);
        let xs: Vec<Vec<f32>> = (0..6).map(|_| rng.vec(ch, 1.0)).collect();
        let mut hist = vec![0f32; ch * (k - 1)];
        let mut out = vec![0f32; ch];
        for t in 0..xs.len() {
            conv_step(&mut hist, &kernel, &xs[t], k, &mut out);
            for c in 0..ch {
                let mut acc = 0f32;
                for j in 0..k {
                    if t + j + 1 >= k {
                        acc += kernel[c * k + j] * xs[t + j + 1 - k][c];
                    }
                }
                let want = acc / (1.0 + (-acc).exp());
                assert!((out[c] - want).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn gate_and_beta_definitions() {
        let d = small_dims();
        let p = LinearParams {
            conv_w: vec![],
            a: vec![-1.0, -0.5, -2.0, -0.1],
            dt_bias: vec![0.0, 1.0, -1.0, 30.0],
            norm: vec![],
        };
        let mut qkvz = vec![0f32; d.qkvz_rows()];
        qkvz[d.conv_channels()] = 7.0; // first z element
        let mut ba = vec![0f32; 2 * d.n_v_heads];
        ba[0] = 0.0; // beta 0.5
        ba[d.n_v_heads] = 0.0; // alpha 0 -> softplus(dt_bias) * a
        let pr = split_projection(&d, &p, &qkvz, &ba);
        assert!((pr.beta[0] - 0.5).abs() < 1e-6);
        assert!((pr.gate[0] - (2f32.ln() * -1.0)).abs() < 1e-6);
        assert!((pr.gate[1] - ((1f32 + 1f32.exp()).ln() * -0.5)).abs() < 1e-6);
        assert!((pr.gate[3] - (30.0 * -0.1)).abs() < 1e-4, "softplus is linear above 20");
        assert_eq!(pr.z[0], 7.0);
        assert_eq!(pr.qkv.len(), d.conv_channels());
    }

    /// Cross-check of the whole layer 0 block against ggml's CPU graph. Skipped unless REFLIN is set to the
    /// refgdn binary built from tests/reference/refgdn.cpp. Optional: REFLIN_LIBS (ggml libs dir),
    /// REFLIN_MODEL (first GGUF shard; the second is derived from its name).
    #[test]
    fn layer0_matches_ggml() {
        let Ok(refbin) = std::env::var("REFLIN") else {
            eprintln!("skipped: set REFLIN to the refgdn binary to run the ggml cross-check");
            return;
        };
        let libs = std::env::var("REFLIN_LIBS").unwrap_or_else(|_| {
            "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/llama.cpp/build/bin".into()
        });
        let shard1 = std::env::var("REFLIN_MODEL").unwrap_or_else(|_| {
            "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf".into()
        });
        let shard2 = shard1.replace("-00001-of-00002", "-00002-of-00002");
        let g = GgufFile::open(&[shard1.as_str(), shard2.as_str()]).expect("open model");
        let hp = Hparams::from_gguf(&g).expect("hparams");
        assert!(hp.recurrent[0], "layer 0 is a linear attention layer");
        let d = LinearDims::from_hparams(&hp);
        let mut w = Weights::new(g);
        let p = LinearParams::load(&mut w, 0).expect("params");

        let t = 4usize;
        let mut rng = Rng(12345);
        let x = rng.vec(t * d.d_model, 1.0);
        let mut st = LinearState::zeros(&d);
        let y = prefill(&mut w, 0, &d, &p, &mut st, &x).expect("rust forward");

        let dir = std::env::temp_dir().join(format!("refgdn_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = |n: &str| dir.join(n).to_string_lossy().into_owned();
        write_f32(&path("x.f32"), &x);
        let status = std::process::Command::new(&refbin)
            .env("LD_LIBRARY_PATH", &libs)
            .args(["0", &t.to_string(), &path("x.f32"), &path("y.f32"), &path("state.f32"), &path("conv.f32"), &shard1, &shard2])
            .status()
            .expect("run refgdn");
        assert!(status.success(), "refgdn failed");
        let y_ref = read_f32(&path("y.f32"));
        let rec_ref = read_f32(&path("state.f32"));
        let conv_ref = read_f32(&path("conv.f32"));

        let e_y = max_abs(&y, &y_ref);
        let e_rec = max_abs(&st.recurrent, &rec_ref);
        let e_conv = max_abs(&st.conv, &conv_ref);
        let m_y = max_mag(&y_ref);
        let m_rec = max_mag(&rec_ref);
        let m_conv = max_mag(&conv_ref);
        println!(
            "layer 0, T={t}: max|y| err = {e_y:.3e} (max|y| {m_y:.3e}); recurrent err = {e_rec:.3e} (max {m_rec:.3e}); conv err = {e_conv:.3e} (max {m_conv:.3e})"
        );
        let _ = std::fs::remove_dir_all(&dir);
        // default: ggml quantizes the activations of its Q8_0 matmuls, Rust does not (measured ~1% of max|y|).
        // REFGDN_F32=1 (inherited by refgdn) casts the weights to F32 on the ggml side: pure algebra, ~1e-6.
        let tol = if std::env::var("REFGDN_F32").is_ok() { 1e-5 } else { 2e-2 };
        assert!(e_y <= tol * m_y, "output mismatch {e_y} vs tol {}", tol * m_y);
        assert!(e_rec <= tol * m_rec, "recurrent state mismatch {e_rec}");
        assert!(e_conv <= tol * m_conv, "conv state mismatch {e_conv}");
    }

    fn max_mag(a: &[f32]) -> f32 {
        a.iter().fold(0f32, |m, v| m.max(v.abs()))
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
    }

    fn write_f32(p: &str, v: &[f32]) {
        let mut f = std::fs::File::create(p).unwrap();
        for x in v {
            f.write_all(&x.to_le_bytes()).unwrap();
        }
    }

    fn read_f32(p: &str) -> Vec<f32> {
        std::fs::read(p)
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
}
