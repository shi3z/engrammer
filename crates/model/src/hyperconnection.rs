//! Hyper-connection (hc-stream residual) for Qwen4-35B-A3B. CPU reference.
//!
//! Follows llama.cpp `src/models/qwen4exp.cpp`: `build_hc_mix`, `build_hc_combine`, `hc_stream_mean`,
//! the residual init in the layer loop, and the output head mixer (`output_hc_*`), non-fused paths.
//!
//! Layout. One token's residual is `hc * n_embd` f32 values, stream-major: `x[s * n_embd + c]` is channel `c`
//! of stream `s`. This is the ggml layout `[n_embd, hc, T]` (ne[0] fastest) with tokens concatenated.
//! All functions work on one token; callers loop over tokens.
//!
//! Tensors (GGUF names; `P` = `blk.N.hc_attn` or `blk.N.hc_ffn`, or `output_hc` for the head):
//! - `P_norm.weight`: F32 `[hc * n_embd]`, gamma per (stream, channel), already stored as `1 + w`.
//! - `P_down_inject.weight`: `[hc * n_embd, low_rank + hc]`; rows `0..low_rank` are the down projection and
//!   rows `low_rank..` are the inject projection (the head has no inject, it uses `P_down.weight`).
//! - `P_up.weight`: `[low_rank, hc * n_embd]`.
//!
//! Math, for one token with residual `x` (`hc` streams):
//! ```text
//! xn[s,c]  = x[s,c] / sqrt(mean_c(x[s,:]^2) + eps) * gamma[s,c]          (RMS over one stream)
//! li       = W_down_inject xn / hc        -> lo = li[..low_rank], inject = li[low_rank..]
//! gate     = W_up silu(lo)
//! mixed[c] = (1/hc) * sum_s xn[s,c] * sigmoid(gate[s,c])                   (stream mix)
//! combine: out[s,c] = x[s,c] + block[c] * 2 * sigmoid(inject[s])
//! ```
//! The attention/FFN input is `mixed`; the block output is added back with `hc_combine`.

use crate::hparams::Hparams;
use crate::weights::Weights;

/// Dimensions and epsilon of the hc block. Built from the GGUF hparams.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HcConfig {
    pub n_embd: usize,
    pub hc: usize,
    pub low_rank: usize,
    pub eps: f32,
}

impl HcConfig {
    pub fn from_hparams(h: &Hparams) -> Self {
        Self { n_embd: h.n_embd, hc: h.hc_count, low_rank: h.hc_low_rank, eps: h.rms_eps }
    }

    /// Length of one token's residual, `hc * n_embd`.
    pub fn dim(&self) -> usize {
        self.hc * self.n_embd
    }
}

/// Source of named tensors. `Weights` (GGUF, quantized matvec) implements it; tests use in-memory tensors.
pub trait TensorSource {
    /// Whole tensor as f32 values in GGUF element order.
    fn f32_vec(&mut self, name: &str) -> Result<Vec<f32>, String>;
    /// `y = W x` for a 2-D tensor stored as `[K, rows]` (row r is K contiguous values). Output length `rows`.
    fn matvec(&mut self, name: &str, x: &[f32]) -> Result<Vec<f32>, String>;
}

impl TensorSource for Weights {
    fn f32_vec(&mut self, name: &str) -> Result<Vec<f32>, String> {
        Ok(self.f32_tensor(name)?.to_vec())
    }
    fn matvec(&mut self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        Weights::matvec(self, name, x)
    }
}

/// Output of one hc mix: the `n_embd` vector fed to the sub-block, and the `hc` inject weights for the combine.
#[derive(Debug, Clone, PartialEq)]
pub struct HcMix {
    pub mixed: Vec<f32>,
    pub inject: Vec<f32>,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn check_len(what: &str, got: usize, want: usize) -> Result<(), String> {
    if got == want {
        Ok(())
    } else {
        Err(format!("{what}: length {got}, expected {want}"))
    }
}

/// Grouped RMSNorm: normalize each stream over its `n_embd` channels, then scale with the `[hc, n_embd]` gamma.
fn rms_norm_gamma(cfg: &HcConfig, x: &[f32], gamma: &[f32]) -> Vec<f32> {
    let n = cfg.n_embd;
    let mut out = vec![0f32; cfg.dim()];
    for s in 0..cfg.hc {
        let row = &x[s * n..(s + 1) * n];
        let ms = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n as f64;
        let scale = (1.0 / (ms + cfg.eps as f64).sqrt()) as f32;
        for c in 0..n {
            out[s * n + c] = row[c] * scale * gamma[s * n + c];
        }
    }
    out
}

/// `mixed[c] = (1/hc) * sum_s xn[s,c] * sigmoid(gate[s,c])`.
fn gated_stream_mean(cfg: &HcConfig, xn: &[f32], gate: &[f32]) -> Vec<f32> {
    let n = cfg.n_embd;
    let mut mixed = vec![0f32; n];
    for s in 0..cfg.hc {
        for c in 0..n {
            let i = s * n + c;
            mixed[c] += xn[i] * sigmoid(gate[i]);
        }
    }
    let inv = 1.0 / cfg.hc as f32;
    for m in &mut mixed {
        *m *= inv;
    }
    mixed
}

/// Shared tail of the mixers: `lo = silu(li[..lr] / hc)`, `gate = W_up lo`, `mixed = gated_stream_mean`.
fn mix_from_down<S: TensorSource>(
    cfg: &HcConfig,
    src: &mut S,
    up_name: &str,
    xn: &[f32],
    lo_raw: &[f32],
) -> Result<Vec<f32>, String> {
    let lo: Vec<f32> = lo_raw.iter().map(|&v| silu(v)).collect();
    let gate = src.matvec(up_name, &lo)?;
    check_len("hc up output", gate.len(), cfg.dim())?;
    Ok(gated_stream_mean(cfg, xn, &gate))
}

/// hc mix for one sub-block (attention or FFN). `prefix` is `"blk.N.hc_attn"` or `"blk.N.hc_ffn"`.
/// `x` is the residual `[hc, n_embd]` (stream-major). Returns the mixed `[n_embd]` input and `[hc]` inject.
pub fn hc_mix<S: TensorSource>(cfg: &HcConfig, src: &mut S, prefix: &str, x: &[f32]) -> Result<HcMix, String> {
    check_len("hc_mix input", x.len(), cfg.dim())?;
    let gamma = src.f32_vec(&format!("{prefix}_norm.weight"))?;
    check_len("hc norm gamma", gamma.len(), cfg.dim())?;
    let xn = rms_norm_gamma(cfg, x, &gamma);

    let li = src.matvec(&format!("{prefix}_down_inject.weight"), &xn)?;
    check_len("hc down_inject output", li.len(), cfg.low_rank + cfg.hc)?;
    let inv = 1.0 / cfg.hc as f32;
    let lo_raw: Vec<f32> = li[..cfg.low_rank].iter().map(|&v| v * inv).collect();
    let inject: Vec<f32> = li[cfg.low_rank..].iter().map(|&v| v * inv).collect();

    let mixed = mix_from_down(cfg, src, &format!("{prefix}_up.weight"), &xn, &lo_raw)?;
    Ok(HcMix { mixed, inject })
}

/// Output head mixer (`output_hc_norm`, `output_hc_down`, `output_hc_up`). Returns the final `[n_embd]` vector.
/// It has no inject: the final norm is this mixer.
pub fn hc_head<S: TensorSource>(cfg: &HcConfig, src: &mut S, x: &[f32]) -> Result<Vec<f32>, String> {
    check_len("hc_head input", x.len(), cfg.dim())?;
    let gamma = src.f32_vec("output_hc_norm.weight")?;
    check_len("output_hc_norm gamma", gamma.len(), cfg.dim())?;
    let xn = rms_norm_gamma(cfg, x, &gamma);

    let inv = 1.0 / cfg.hc as f32;
    let lo_raw: Vec<f32> = src
        .matvec("output_hc_down.weight", &xn)?
        .iter()
        .map(|&v| v * inv)
        .collect();
    check_len("output_hc_down output", lo_raw.len(), cfg.low_rank)?;
    mix_from_down(cfg, src, "output_hc_up.weight", &xn, &lo_raw)
}

/// Initial residual: the embedding repeated into all `hc` streams (`repeat` in the layer-loop init).
pub fn hc_init(cfg: &HcConfig, embedding: &[f32]) -> Result<Vec<f32>, String> {
    check_len("hc_init embedding", embedding.len(), cfg.n_embd)?;
    let mut out = Vec::with_capacity(cfg.dim());
    for _ in 0..cfg.hc {
        out.extend_from_slice(embedding);
    }
    Ok(out)
}

/// Mean over the streams, `[hc, n_embd] -> [n_embd]` (`hc_stream_mean`, used for layer-input taps).
pub fn hc_stream_mean(cfg: &HcConfig, x: &[f32]) -> Result<Vec<f32>, String> {
    check_len("hc_stream_mean input", x.len(), cfg.dim())?;
    let n = cfg.n_embd;
    let mut acc = vec![0f32; n];
    for s in 0..cfg.hc {
        for c in 0..n {
            acc[c] += x[s * n + c];
        }
    }
    let inv = 1.0 / cfg.hc as f32;
    Ok(acc.into_iter().map(|v| v * inv).collect())
}

/// Adds the sub-block output back into the residual, with per-stream weights `2 * sigmoid(inject[s])`.
/// A zero inject gives `residual + block_out` in every stream.
pub fn hc_combine(cfg: &HcConfig, residual: &[f32], block_out: &[f32], inject: &[f32]) -> Result<Vec<f32>, String> {
    check_len("hc_combine residual", residual.len(), cfg.dim())?;
    check_len("hc_combine block_out", block_out.len(), cfg.n_embd)?;
    check_len("hc_combine inject", inject.len(), cfg.hc)?;
    let n = cfg.n_embd;
    let mut out = residual.to_vec();
    for s in 0..cfg.hc {
        let w = 2.0 * sigmoid(inject[s]);
        for c in 0..n {
            out[s * n + c] += block_out[c] * w;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// In-memory tensors: `[K, rows]` row-major data for matrices, plain vectors for norms.
    #[derive(Default)]
    struct DenseSource {
        mats: HashMap<String, (usize, Vec<f32>)>, // name -> (K, data of length K*rows)
        vecs: HashMap<String, Vec<f32>>,
    }

    impl TensorSource for DenseSource {
        fn f32_vec(&mut self, name: &str) -> Result<Vec<f32>, String> {
            self.vecs.get(name).cloned().ok_or(format!("no vec {name}"))
        }
        fn matvec(&mut self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
            let (k, data) = self.mats.get(name).ok_or(format!("no mat {name}"))?;
            assert_eq!(x.len(), *k, "matvec {name}");
            Ok(data.chunks(*k).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect())
        }
    }

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 // [-1, 1)
        }
        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next_f32()).collect()
        }
    }

    fn small_cfg() -> HcConfig {
        HcConfig { n_embd: 6, hc: 4, low_rank: 3, eps: 1e-6 }
    }

    fn synthetic(cfg: &HcConfig, prefix: &str, rng: &mut Lcg, scale: f32) -> DenseSource {
        let dim = cfg.dim();
        let mut s = DenseSource::default();
        s.vecs.insert(format!("{prefix}_norm.weight"), rng.vec(dim).iter().map(|v| 1.0 + 0.2 * v).collect());
        let di: Vec<f32> = rng.vec((cfg.low_rank + cfg.hc) * dim).iter().map(|v| v * scale).collect();
        s.mats.insert(format!("{prefix}_down_inject.weight"), (dim, di));
        let up: Vec<f32> = rng.vec(dim * cfg.low_rank).iter().map(|v| v * scale).collect();
        s.mats.insert(format!("{prefix}_up.weight"), (cfg.low_rank, up));
        s
    }

    /// Naive f64 implementation written loop by loop from the formulas in the module docs, for cross-checking.
    fn naive_mix(cfg: &HcConfig, s: &DenseSource, prefix: &str, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (n, hc, lr) = (cfg.n_embd, cfg.hc, cfg.low_rank);
        let gamma = &s.vecs[&format!("{prefix}_norm.weight")];
        let mut xn = vec![0f64; n * hc];
        for st in 0..hc {
            let ms: f64 = (0..n).map(|c| (x[st * n + c] as f64).powi(2)).sum::<f64>() / n as f64;
            for c in 0..n {
                xn[st * n + c] = x[st * n + c] as f64 / (ms + cfg.eps as f64).sqrt() * gamma[st * n + c] as f64;
            }
        }
        let (kdi, di) = &s.mats[&format!("{prefix}_down_inject.weight")];
        let mut li = vec![0f64; lr + hc];
        for r in 0..lr + hc {
            li[r] = (0..*kdi).map(|k| di[r * kdi + k] as f64 * xn[k]).sum::<f64>() / hc as f64;
        }
        let lo: Vec<f64> = li[..lr].iter().map(|&v| v / (1.0 + (-v).exp())).collect();
        let (ku, up) = &s.mats[&format!("{prefix}_up.weight")];
        let mut mixed = vec![0f64; n];
        for c in 0..n {
            for st in 0..hc {
                let i = st * n + c;
                let g: f64 = (0..*ku).map(|k| up[i * ku + k] as f64 * lo[k]).sum();
                mixed[c] += xn[i] / (1.0 + (-g).exp());
            }
            mixed[c] /= hc as f64;
        }
        (mixed.iter().map(|&v| v as f32).collect(), li[lr..].iter().map(|&v| v as f32).collect())
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn stream_init_then_mean_returns_embedding() {
        let cfg = small_cfg();
        let emb: Vec<f32> = (0..cfg.n_embd).map(|i| i as f32 - 2.0).collect();
        let x = hc_init(&cfg, &emb).unwrap();
        assert_eq!(x.len(), cfg.dim());
        assert_eq!(&x[cfg.n_embd..2 * cfg.n_embd], &emb[..]);
        let m = hc_stream_mean(&cfg, &x).unwrap();
        assert!(max_abs(&m, &emb) < 1e-6);
    }

    #[test]
    fn combine_with_zero_inject_is_plain_residual_add() {
        let cfg = small_cfg();
        let mut rng = Lcg(1);
        let x = rng.vec(cfg.dim());
        let b = rng.vec(cfg.n_embd);
        let out = hc_combine(&cfg, &x, &b, &vec![0.0; cfg.hc]).unwrap();
        for s in 0..cfg.hc {
            for c in 0..cfg.n_embd {
                assert!((out[s * cfg.n_embd + c] - (x[s * cfg.n_embd + c] + b[c])).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn combine_scales_each_stream_by_its_own_weight() {
        let cfg = small_cfg();
        let x = vec![0f32; cfg.dim()];
        let b = vec![1f32; cfg.n_embd];
        let inj = vec![-1.0, 0.0, 2.0, 10.0];
        let out = hc_combine(&cfg, &x, &b, &inj).unwrap();
        for s in 0..cfg.hc {
            let want = 2.0 / (1.0 + (-inj[s]).exp());
            for c in 0..cfg.n_embd {
                assert!((out[s * cfg.n_embd + c] - want).abs() < 1e-6, "stream {s}");
            }
        }
    }

    #[test]
    fn mix_with_zero_projections_is_half_the_normalized_stream_mean() {
        // down_inject = 0 -> lo = 0, inject = 0; up = 0 -> gate = 0 -> sigmoid = 0.5
        let cfg = small_cfg();
        let mut rng = Lcg(7);
        let mut s = DenseSource::default();
        let gamma = vec![1.0f32; cfg.dim()];
        s.vecs.insert("blk.0.hc_attn_norm.weight".into(), gamma.clone());
        s.mats.insert("blk.0.hc_attn_down_inject.weight".into(), (cfg.dim(), vec![0.0; (cfg.low_rank + cfg.hc) * cfg.dim()]));
        s.mats.insert("blk.0.hc_attn_up.weight".into(), (cfg.low_rank, vec![0.0; cfg.dim() * cfg.low_rank]));
        let x = rng.vec(cfg.dim());
        let got = hc_mix(&cfg, &mut s, "blk.0.hc_attn", &x).unwrap();
        assert!(got.inject.iter().all(|&v| v == 0.0));
        // expected: 0.5 * mean_s (x_s / rms(x_s))
        let mut want = vec![0f32; cfg.n_embd];
        for st in 0..cfg.hc {
            let row = &x[st * cfg.n_embd..(st + 1) * cfg.n_embd];
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / cfg.n_embd as f32;
            for c in 0..cfg.n_embd {
                want[c] += 0.5 * row[c] / (ms + cfg.eps).sqrt() / cfg.hc as f32;
            }
        }
        assert!(max_abs(&got.mixed, &want) < 1e-5);
    }

    #[test]
    fn mix_matches_naive_formulas_on_random_synthetic_weights() {
        let cfg = small_cfg();
        let mut rng = Lcg(42);
        let mut s = synthetic(&cfg, "blk.3.hc_ffn", &mut rng, 0.5);
        let x = rng.vec(cfg.dim());
        let got = hc_mix(&cfg, &mut s, "blk.3.hc_ffn", &x).unwrap();
        let (want_m, want_i) = naive_mix(&cfg, &s, "blk.3.hc_ffn", &x);
        assert_eq!(got.mixed.len(), cfg.n_embd);
        assert_eq!(got.inject.len(), cfg.hc);
        assert!(max_abs(&got.mixed, &want_m) < 1e-5, "mixed {}", max_abs(&got.mixed, &want_m));
        assert!(max_abs(&got.inject, &want_i) < 1e-5, "inject {}", max_abs(&got.inject, &want_i));
    }

    #[test]
    fn head_has_no_inject_and_uses_output_names() {
        let cfg = small_cfg();
        let mut rng = Lcg(9);
        let mut s = DenseSource::default();
        s.vecs.insert("output_hc_norm.weight".into(), rng.vec(cfg.dim()));
        s.mats.insert("output_hc_down.weight".into(), (cfg.dim(), rng.vec(cfg.low_rank * cfg.dim())));
        s.mats.insert("output_hc_up.weight".into(), (cfg.low_rank, rng.vec(cfg.dim() * cfg.low_rank)));
        let x = rng.vec(cfg.dim());
        let y = hc_head(&cfg, &mut s, &x).unwrap();
        assert_eq!(y.len(), cfg.n_embd);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn length_errors_are_reported() {
        let cfg = small_cfg();
        assert!(hc_init(&cfg, &[0.0; 3]).is_err());
        assert!(hc_combine(&cfg, &[0.0; 5], &[0.0; 6], &[0.0; 4]).is_err());
        let mut s = DenseSource::default();
        assert!(hc_mix(&cfg, &mut s, "x", &[0.0; 3]).is_err());
    }

    /// Layer-level check against ggml on real block-0 weights. Skips unless `REFHC` names the built refhc tool.
    /// Optional `QWEN4_GGUF_DIR` overrides the model directory.
    ///
    /// Two modes: `REFHC_F32=1` makes refhc dequantize the weights and run F32 matmuls, which checks the formulas
    /// (tight tolerance). The default mode is ggml's own quantized path, which also quantizes the activations to
    /// Q8 inside mul_mat; that gap is ggml's, so it gets a looser sanity bound.
    #[test]
    fn ggml_block0_matches() {
        use engrammer_gguf::GgufFile;
        use std::path::PathBuf;
        use std::process::Command;

        let Some(refhc) = std::env::var_os("REFHC") else {
            eprintln!("skipped: set REFHC=<path to refhc> to run the ggml comparison");
            return;
        };
        let dir = std::env::var_os("QWEN4_GGUF_DIR").map(PathBuf::from).unwrap_or_else(|| {
            PathBuf::from("/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL")
        });
        let parts = [
            dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
            dir.join("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
        ];
        let g = GgufFile::open(&parts).expect("open GGUF");
        let hp = Hparams::from_gguf(&g).expect("hparams");
        let cfg = HcConfig::from_hparams(&hp);
        assert_eq!((cfg.n_embd, cfg.hc, cfg.low_rank), (2048, 4, 256));
        let mut w = Weights::new(g);

        let t = 3usize;
        let tmp = std::env::temp_dir().join(format!("refhc_test_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let write = |name: &str, v: &[f32]| -> PathBuf {
            let p = tmp.join(name);
            let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            std::fs::write(&p, bytes).unwrap();
            p
        };
        let read = |p: &PathBuf| -> Vec<f32> {
            std::fs::read(p).unwrap().chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
        };
        let s = |p: &PathBuf| p.to_string_lossy().into_owned();
        let part_args: Vec<String> = parts.iter().map(s).collect();
        // run refhc; f32 selects the dequantized F32 path, otherwise ggml's default quantized path
        let run = |args: &[String], f32: bool| {
            let mut c = Command::new(&refhc);
            c.args(args);
            if f32 { c.env("REFHC_F32", "1"); } else { c.env_remove("REFHC_F32"); }
            let st = c.status().expect("run refhc");
            assert!(st.success(), "refhc {} failed", args[0]);
        };

        // deterministic random residual for T tokens; block output for the combine check
        let mut rng = Lcg(2024);
        let x = rng.vec(t * cfg.dim());
        let block = rng.vec(t * cfg.n_embd);
        let x_path = write("x.f32", &x);
        let b_path = write("block.f32", &block);

        let report = |what: &str, got: &[f32], want: &[f32]| -> f32 {
            assert_eq!(got.len(), want.len(), "{what}: length");
            let err = max_abs(got, want);
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
            eprintln!("  {what:24} max_abs={err:.3e} max_rel(scale)={:.3e}", err / scale);
            err / scale
        };

        // Rust reference, computed once
        let mut want_mix: Vec<(&str, Vec<f32>, Vec<f32>)> = Vec::new();
        for sub in ["attn", "ffn"] {
            let prefix = format!("blk.0.hc_{sub}");
            let (mut m_all, mut i_all) = (Vec::new(), Vec::new());
            for tok in 0..t {
                let m = hc_mix(&cfg, &mut w, &prefix, &x[tok * cfg.dim()..(tok + 1) * cfg.dim()]).unwrap();
                m_all.extend(m.mixed);
                i_all.extend(m.inject);
            }
            want_mix.push((sub, m_all, i_all));
        }
        let mut head_all = Vec::new();
        for tok in 0..t {
            head_all.extend(hc_head(&cfg, &mut w, &x[tok * cfg.dim()..(tok + 1) * cfg.dim()]).unwrap());
        }
        let mut comb_want = Vec::new();
        for tok in 0..t {
            let r = &x[tok * cfg.dim()..(tok + 1) * cfg.dim()];
            let b = &block[tok * cfg.n_embd..(tok + 1) * cfg.n_embd];
            let i = &want_mix[0].2[tok * cfg.hc..(tok + 1) * cfg.hc];
            comb_want.extend(hc_combine(&cfg, r, b, i).unwrap());
        }

        let mut worst_f32 = 0f32;
        let mut worst_quant = 0f32;
        for (f32_mode, label) in [(true, "F32 dequantized weights"), (false, "ggml default (quantized)")] {
            eprintln!("mode: {label}");
            let mut worst = 0f32;
            for (sub, m_want, i_want) in &want_mix {
                let out_path = tmp.join(format!("{sub}.out"));
                let mut args: Vec<String> = vec![
                    "mix".into(), (*sub).into(), "0".into(),
                    cfg.n_embd.to_string(), cfg.hc.to_string(), t.to_string(),
                    s(&x_path), s(&out_path),
                ];
                args.extend(part_args.iter().cloned());
                run(&args, f32_mode);
                let out = read(&out_path);
                let (got_m, got_i) = out.split_at(t * cfg.n_embd);
                worst = worst.max(report(&format!("blk.0.hc_{sub} mixed"), m_want, got_m));
                worst = worst.max(report(&format!("blk.0.hc_{sub} inject"), i_want, got_i));
            }
            // output head on the same residual
            let out_path = tmp.join("head.out");
            let mut args: Vec<String> = vec![
                "mix".into(), "head".into(), "-1".into(),
                cfg.n_embd.to_string(), cfg.hc.to_string(), t.to_string(),
                s(&x_path), s(&out_path),
            ];
            args.extend(part_args.iter().cloned());
            run(&args, f32_mode);
            worst = worst.max(report("output_hc head", &head_all, &read(&out_path)));

            // combine with the attention inject (Rust inject fed to both sides)
            let i_path = write("inject.f32", &want_mix[0].2);
            let c_path = tmp.join("combine.out");
            let cargs: Vec<String> = vec![
                "combine".into(), cfg.n_embd.to_string(), cfg.hc.to_string(), t.to_string(),
                s(&x_path), s(&b_path), s(&i_path), s(&c_path),
            ];
            run(&cargs, f32_mode);
            worst = worst.max(report("hc_combine", &comb_want, &read(&c_path)));

            eprintln!("  worst scaled relative error ({label}): {worst:.3e}");
            if f32_mode { worst_f32 = worst; } else { worst_quant = worst; }
        }

        let _ = std::fs::remove_dir_all(&tmp);
        assert!(worst_f32 < 1e-4, "F32-path mismatch vs ggml: {worst_f32:.3e}");
        assert!(worst_quant < 5e-2, "quantized-path mismatch vs ggml: {worst_quant:.3e}");
    }
}
