//! Mixture-of-experts block of Qwen4-35B-A3B (CPU reference).
//!
//! Semantics follow llama.cpp `models/qwen4exp.cpp` (`build_layer_ffn`) and `build_moe_ffn`
//! (`llama-graph.cpp`) for this architecture:
//! - router: logits = W_router x, W_router is F32 [n_embd, n_expert] (`blk.N.ffn_gate_inp.weight`)
//! - gating: softmax over all n_expert logits (not over the top-k only)
//! - top-k: the n_expert_used largest probabilities (ties: lower expert id first)
//! - normalisation: weights = p_k / max(sum_k p_k, 6.103515625e-5). The GGUF has no
//!   `expert_weights_scale` key, so no extra scale is applied.
//! - expert e: y_e = W_down,e (silu(W_gate,e x) * (W_up,e x)), SwiGLU with the gate on silu
//! - routed = sum_k weights_k * y_{ids_k}
//! - shared expert: out = routed + sigmoid(w_shexp_gate . x) * W_down_shexp(silu(W_gate_shexp x) * (W_up_shexp x))
//!
//! Tensors (GGUF dims are [ne0 = K, ne1 = rows, ne2 = experts]):
//! - `blk.N.ffn_gate_exps.weight`, `blk.N.ffn_up_exps.weight`: Q4_K [n_embd, n_ff_exp, n_expert]
//! - `blk.N.ffn_down_exps.weight`: Q5_K [n_ff_exp, n_embd, n_expert]
//! - `blk.N.ffn_gate_shexp.weight`, `blk.N.ffn_up_shexp.weight`: Q8_0 [n_embd, n_ff_shexp]
//! - `blk.N.ffn_down_shexp.weight`: Q8_0 [n_ff_shexp, n_embd]
//! - `blk.N.ffn_gate_inp_shexp.weight`: F32 [n_embd]
//!
//! Only the selected experts are dequantized: a batch of tokens is grouped by expert, so each
//! expert that is used by at least one token is read and dequantized once per batch.
//! All state is explicit: the caller owns `Weights`, and every function returns new buffers.

use crate::hparams::Hparams;
use crate::weights::Weights;
use engrammer_gguf::TensorInfo;
use engrammer_quantization::{dequantize, type_bytes};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

/// Routing decision of one token.
#[derive(Debug, Clone, PartialEq)]
pub struct Routing {
    /// router logits over all experts, length n_expert
    pub logits: Vec<f32>,
    /// selected expert ids, length n_expert_used, in descending probability order
    pub ids: Vec<usize>,
    /// normalised weights of the selected experts, same order as `ids`, sum to 1
    pub weights: Vec<f32>,
}

/// Dequantized weights of one routed expert. `gate` and `up` are [n_ff, n_embd] row-major,
/// `down` is [n_embd, n_ff] row-major (row r holds the K contiguous values of output r).
#[derive(Debug, Clone, Default)]
pub struct ExpertMats {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

/// Dequantized weights of the shared expert and its sigmoid gate.
#[derive(Debug, Clone)]
pub struct SharedMats {
    pub n_embd: usize,
    pub n_ff: usize,
    /// [n_ff, n_embd] row-major
    pub gate: Vec<f32>,
    /// [n_ff, n_embd] row-major
    pub up: Vec<f32>,
    /// [n_embd, n_ff] row-major
    pub down: Vec<f32>,
    /// [n_embd]
    pub gate_inp: Vec<f32>,
}

/// Output of a batch of tokens through the MoE block.
#[derive(Debug, Clone)]
pub struct MoeOutput {
    /// full block output (routed + shared), [n_tok, n_embd] row-major
    pub out: Vec<f32>,
    /// routed experts only, [n_tok, n_embd] row-major
    pub routed: Vec<f32>,
    /// per-token routing decisions
    pub routing: Vec<Routing>,
}

const MIN_WEIGHT_SUM: f32 = 6.103515625e-5;

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Numerically stable softmax over one vector.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let sum: f32 = p.iter().sum();
    for v in p.iter_mut() {
        *v /= sum;
    }
    p
}

/// Top-k routing from one token's router logits, exactly as the reference does it.
pub fn route(logits: &[f32], n_expert_used: usize) -> Routing {
    assert!(n_expert_used <= logits.len(), "n_expert_used larger than n_expert");
    let probs = softmax(logits);
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    let ids: Vec<usize> = order[..n_expert_used].to_vec();
    let mut weights: Vec<f32> = ids.iter().map(|&e| probs[e]).collect();
    let denom = weights.iter().sum::<f32>().max(MIN_WEIGHT_SUM);
    for w in weights.iter_mut() {
        *w /= denom;
    }
    Routing { logits: logits.to_vec(), ids, weights }
}

/// y[i, r] = dot(w[r, :], x[i, :]) for a row-major matrix `w` of `rows` x `k` and `m` input rows of length `k`.
pub fn gemm_nt(w: &[f32], rows: usize, k: usize, x: &[f32], m: usize) -> Vec<f32> {
    assert_eq!(w.len(), rows * k, "gemm_nt: matrix size");
    assert_eq!(x.len(), m * k, "gemm_nt: input size");
    let mut y = vec![0f32; m * rows];
    for i in 0..m {
        let xi = &x[i * k..(i + 1) * k];
        for r in 0..rows {
            let wr = &w[r * k..(r + 1) * k];
            y[i * rows + r] = wr.iter().zip(xi).map(|(a, b)| a * b).sum();
        }
    }
    y
}

/// Router logits for a batch: `router` is [n_expert, n_embd] row-major, `xs` is [n_tok, n_embd].
pub fn route_batch(router: &[f32], n_expert: usize, n_embd: usize, xs: &[f32], n_expert_used: usize) -> Vec<Routing> {
    let n_tok = xs.len() / n_embd;
    let logits = gemm_nt(router, n_expert, n_embd, xs, n_tok);
    (0..n_tok).map(|t| route(&logits[t * n_expert..(t + 1) * n_expert], n_expert_used)).collect()
}

/// Routed expert part for a batch. Tokens are grouped by expert; `load(e)` is called once per expert
/// that at least one token uses. Returns [n_tok, n_embd] with the weighted expert outputs summed.
pub fn experts_forward_grouped<F>(
    routing: &[Routing],
    xs: &[f32],
    n_embd: usize,
    n_expert: usize,
    n_ff: usize,
    mut load: F,
) -> Result<Vec<f32>, String>
where
    F: FnMut(usize) -> Result<ExpertMats, String>,
{
    let n_tok = routing.len();
    assert_eq!(xs.len(), n_tok * n_embd, "experts_forward_grouped: input size");
    let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_expert];
    for (t, r) in routing.iter().enumerate() {
        for (&e, &w) in r.ids.iter().zip(&r.weights) {
            if e >= n_expert {
                return Err(format!("expert id {e} out of range"));
            }
            groups[e].push((t, w));
        }
    }
    let mut out = vec![0f32; n_tok * n_embd];
    for (e, grp) in groups.iter().enumerate() {
        if grp.is_empty() {
            continue;
        }
        let m = grp.len();
        let mut xe = Vec::with_capacity(m * n_embd);
        for &(t, _) in grp {
            xe.extend_from_slice(&xs[t * n_embd..(t + 1) * n_embd]);
        }
        let mats = load(e)?;
        let g = gemm_nt(&mats.gate, n_ff, n_embd, &xe, m);
        let u = gemm_nt(&mats.up, n_ff, n_embd, &xe, m);
        let h: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
        let y = gemm_nt(&mats.down, n_embd, n_ff, &h, m);
        for (i, &(t, w)) in grp.iter().enumerate() {
            let dst = &mut out[t * n_embd..(t + 1) * n_embd];
            for (o, &v) in dst.iter_mut().zip(&y[i * n_embd..(i + 1) * n_embd]) {
                *o += w * v;
            }
        }
    }
    Ok(out)
}

/// Shared expert with its sigmoid gate, for a batch [n_tok, n_embd] -> [n_tok, n_embd].
pub fn shared_forward(sh: &SharedMats, xs: &[f32]) -> Vec<f32> {
    let (d, ff) = (sh.n_embd, sh.n_ff);
    let n_tok = xs.len() / d;
    let g = gemm_nt(&sh.gate, ff, d, xs, n_tok);
    let u = gemm_nt(&sh.up, ff, d, xs, n_tok);
    let h: Vec<f32> = g.iter().zip(&u).map(|(&a, &b)| silu(a) * b).collect();
    let mut y = gemm_nt(&sh.down, d, ff, &h, n_tok);
    let gate_logit = gemm_nt(&sh.gate_inp, 1, d, xs, n_tok);
    for t in 0..n_tok {
        let s = sigmoid(gate_logit[t]);
        for v in &mut y[t * d..(t + 1) * d] {
            *v *= s;
        }
    }
    y
}

/// Read and dequantize expert `e` of a 3-D GGUF tensor with dims [k, rows, n_exp].
/// Only the bytes of that expert are read from the file.
fn read_expert(w: &Weights, name: &str, e: usize, k: usize, rows: usize, n_exp: usize) -> Result<Vec<f32>, String> {
    let t: &TensorInfo = w.g.tensors.get(name).ok_or_else(|| format!("no tensor {name}"))?;
    let want = [k as u64, rows as u64, n_exp as u64];
    if t.dims != want {
        return Err(format!("{name}: dims {:?}, expected {:?}", t.dims, want));
    }
    if e >= n_exp {
        return Err(format!("{name}: expert {e} out of range"));
    }
    let rb = type_bytes(t.ty, k).ok_or_else(|| format!("{name}: unsupported type {:?}", t.ty))?;
    let block = rows * rb;
    let mut f = File::open(&w.g.paths[t.file]).map_err(|e| e.to_string())?;
    f.seek(SeekFrom::Start(t.file_offset + (e * block) as u64)).map_err(|e| e.to_string())?;
    let mut buf = vec![0u8; block];
    f.read_exact(&mut buf).map_err(|e| e.to_string())?;
    dequantize(t.ty, &buf, rows * k).ok_or_else(|| format!("{name}: dequantize failed"))
}

/// Whole tensor as f32 (dequantized), for the shared expert matrices.
fn read_dense(w: &mut Weights, name: &str, dims: &[u64]) -> Result<Vec<f32>, String> {
    let t = w.g.tensors.get(name).cloned().ok_or_else(|| format!("no tensor {name}"))?;
    if t.dims != dims {
        return Err(format!("{name}: dims {:?}, expected {:?}", t.dims, dims));
    }
    let bytes = w.g.read_tensor_bytes(name).map_err(|e| e.to_string())?;
    dequantize(t.ty, &bytes, t.n_elements() as usize).ok_or_else(|| format!("{name}: dequantize failed"))
}

fn expert_mats(w: &Weights, layer: usize, hp: &Hparams, e: usize) -> Result<ExpertMats, String> {
    let (d, ff, ne) = (hp.n_embd, hp.n_ff_exp, hp.n_expert);
    Ok(ExpertMats {
        gate: read_expert(w, &format!("blk.{layer}.ffn_gate_exps.weight"), e, d, ff, ne)?,
        up: read_expert(w, &format!("blk.{layer}.ffn_up_exps.weight"), e, d, ff, ne)?,
        down: read_expert(w, &format!("blk.{layer}.ffn_down_exps.weight"), e, ff, d, ne)?,
    })
}

fn load_shared(w: &mut Weights, layer: usize, hp: &Hparams) -> Result<SharedMats, String> {
    let (d, ffs) = (hp.n_embd as u64, hp.n_ff_shexp as u64);
    Ok(SharedMats {
        n_embd: hp.n_embd,
        n_ff: hp.n_ff_shexp,
        gate: read_dense(w, &format!("blk.{layer}.ffn_gate_shexp.weight"), &[d, ffs])?,
        up: read_dense(w, &format!("blk.{layer}.ffn_up_shexp.weight"), &[d, ffs])?,
        down: read_dense(w, &format!("blk.{layer}.ffn_down_shexp.weight"), &[ffs, d])?,
        gate_inp: read_dense(w, &format!("blk.{layer}.ffn_gate_inp_shexp.weight"), &[d])?,
    })
}

/// MoE block of one layer for a batch of tokens. `xs` is [n_tok, n_embd] (the normalised FFN input).
/// Each used expert is dequantized once for the whole batch.
pub fn moe_forward_batch(w: &mut Weights, hp: &Hparams, layer: usize, xs: &[f32]) -> Result<MoeOutput, String> {
    let (d, ne, nu, ff) = (hp.n_embd, hp.n_expert, hp.n_expert_used, hp.n_ff_exp);
    if xs.len() % d != 0 {
        return Err(format!("moe: input length {} is not a multiple of n_embd {d}", xs.len()));
    }
    let n_tok = xs.len() / d;
    let router = w.f32_tensor(&format!("blk.{layer}.ffn_gate_inp.weight"))?;
    if router.len() != ne * d {
        return Err(format!("moe: router has {} values, expected {}", router.len(), ne * d));
    }
    let routing = route_batch(router, ne, d, xs, nu);
    let shared = load_shared(w, layer, hp)?;

    let routed = {
        let wr: &Weights = w;
        experts_forward_grouped(&routing, xs, d, ne, ff, |e| expert_mats(wr, layer, hp, e))?
    };
    let sh = shared_forward(&shared, xs);
    let out: Vec<f32> = routed.iter().zip(&sh).map(|(a, b)| a + b).collect();
    debug_assert_eq!(out.len(), n_tok * d);
    Ok(MoeOutput { out, routed, routing })
}

#[cfg(test)]
mod tests {
    use super::*;
    use engrammer_gguf::GgufFile;

    /// Deterministic pseudo-random values in [-1, 1) (splitmix64).
    fn rnd_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = s;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn naive_silu_expert(m: &ExpertMats, x: &[f32], d: usize, ff: usize) -> Vec<f32> {
        let mut h = vec![0f32; ff];
        for r in 0..ff {
            let mut g = 0f32;
            let mut u = 0f32;
            for k in 0..d {
                g += m.gate[r * d + k] * x[k];
                u += m.up[r * d + k] * x[k];
            }
            h[r] = g / (1.0 + (-g).exp()) * u;
        }
        let mut y = vec![0f32; d];
        for r in 0..d {
            for k in 0..ff {
                y[r] += m.down[r * ff + k] * h[k];
            }
        }
        y
    }

    #[test]
    fn softmax_sums_to_one_and_is_monotone() {
        let p = softmax(&[1.0, 3.0, 2.0, -4.0]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(p[1] > p[2] && p[2] > p[0] && p[0] > p[3]);
    }

    #[test]
    fn route_selects_top_k_and_normalises() {
        let logits = [0.1f32, 2.0, -1.0, 2.0, 0.5, 1.5];
        let r = route(&logits, 3);
        // ties (1 and 3 both 2.0) keep the lower id first
        assert_eq!(r.ids, vec![1, 3, 5]);
        assert_eq!(r.logits, logits.to_vec());
        let s: f32 = r.weights.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
        let p = softmax(&logits);
        for (k, &e) in r.ids.iter().enumerate() {
            assert!((r.weights[k] - p[e] / (p[1] + p[3] + p[5])).abs() < 1e-6);
        }
    }

    #[test]
    fn route_weights_equal_softmax_over_selected_logits() {
        // full softmax renormalised over the top-k equals a softmax over the k selected logits
        let logits: Vec<f32> = (0..16).map(|i| (i as f32 * 0.37).sin()).collect();
        let r = route(&logits, 4);
        let topk_only = softmax(&r.ids.iter().map(|&e| logits[e]).collect::<Vec<_>>());
        for (a, b) in r.weights.iter().zip(&topk_only) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn gemm_nt_matches_hand_computation() {
        let w = [1.0f32, 2.0, 3.0, -1.0, 0.0, 1.0]; // 2 x 3
        let x = [1.0f32, 1.0, 1.0, 2.0, 0.0, -1.0]; // 2 x 3
        // row 0 = [1,2,3], row 1 = [-1,0,1]; x0 = [1,1,1], x1 = [2,0,-1]
        assert_eq!(gemm_nt(&w, 2, 3, &x, 2), vec![6.0, 0.0, -1.0, -3.0]);
    }

    #[test]
    fn grouped_experts_match_per_token_and_naive() {
        let (d, ff, ne, nu, n_tok) = (8usize, 5usize, 6usize, 2usize, 5usize);
        let mats: Vec<ExpertMats> = (0..ne)
            .map(|e| ExpertMats {
                gate: rnd_vec(ff * d, 1 + e as u64),
                up: rnd_vec(ff * d, 100 + e as u64),
                down: rnd_vec(d * ff, 200 + e as u64),
            })
            .collect();
        let router = rnd_vec(ne * d, 7);
        let xs = rnd_vec(n_tok * d, 9);
        let routing = route_batch(&router, ne, d, &xs, nu);

        let mut calls = vec![0usize; ne];
        let batched = experts_forward_grouped(&routing, &xs, d, ne, ff, |e| {
            calls[e] += 1;
            Ok(mats[e].clone())
        })
        .unwrap();
        for (e, &c) in calls.iter().enumerate() {
            let used = routing.iter().any(|r| r.ids.contains(&e));
            assert_eq!(c, usize::from(used), "expert {e} loaded {c} times");
        }

        for t in 0..n_tok {
            let x = &xs[t * d..(t + 1) * d];
            let mut expect = vec![0f32; d];
            for (&e, &w) in routing[t].ids.iter().zip(&routing[t].weights) {
                let y = naive_silu_expert(&mats[e], x, d, ff);
                for k in 0..d {
                    expect[k] += w * y[k];
                }
            }
            for k in 0..d {
                let got = batched[t * d + k];
                assert!((got - expect[k]).abs() < 1e-5, "token {t} dim {k}: {got} vs {}", expect[k]);
            }
            // single-token call gives the same numbers as the batch
            let single = experts_forward_grouped(&routing[t..t + 1], x, d, ne, ff, |e| Ok(mats[e].clone())).unwrap();
            for k in 0..d {
                assert!((single[k] - batched[t * d + k]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn shared_expert_gate_is_sigmoid_of_dot_product() {
        let (d, ff) = (4usize, 3usize);
        let sh = SharedMats {
            n_embd: d,
            n_ff: ff,
            gate: rnd_vec(ff * d, 11),
            up: rnd_vec(ff * d, 12),
            down: rnd_vec(d * ff, 13),
            gate_inp: vec![0.0; d],
        };
        let x = rnd_vec(d, 14);
        // zero gate weights: sigmoid(0) = 0.5, so the output is half the ungated expert output
        let half = shared_forward(&sh, &x);
        let ungated = naive_silu_expert(&ExpertMats { gate: sh.gate.clone(), up: sh.up.clone(), down: sh.down.clone() }, &x, d, ff);
        for k in 0..d {
            assert!((half[k] - 0.5 * ungated[k]).abs() < 1e-5);
        }
        // large positive gate logit (positive input, so the dot product is large): the gate saturates to ~1
        let sh2 = SharedMats { gate_inp: vec![50.0; d], ..sh.clone() };
        let xp = vec![0.5f32; d];
        let ungated_p = naive_silu_expert(&ExpertMats { gate: sh.gate.clone(), up: sh.up.clone(), down: sh.down.clone() }, &xp, d, ff);
        let full = shared_forward(&sh2, &xp);
        let ungated = ungated_p;
        for k in 0..d {
            assert!((full[k] - ungated[k]).abs() < 1e-3 * ungated[k].abs().max(1.0));
        }
    }

    #[test]
    fn expert_slice_reads_only_that_expert() {
        // a tiny GGUF v3 file with one F32 tensor dims [k, rows, n_exp]; values are their own index
        let (k, rows, n_exp) = (4usize, 3usize, 5usize);
        let path = std::env::temp_dir().join(format!("moe_slice_test_{}.gguf", std::process::id()));
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // n_tensors
        b.extend_from_slice(&0u64.to_le_bytes()); // n_kv
        let name = b"t.weight";
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name);
        b.extend_from_slice(&3u32.to_le_bytes());
        for dim in [k, rows, n_exp] {
            b.extend_from_slice(&(dim as u64).to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes()); // F32
        b.extend_from_slice(&0u64.to_le_bytes()); // offset in data section
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for i in 0..(k * rows * n_exp) {
            b.extend_from_slice(&(i as f32).to_le_bytes());
        }
        std::fs::write(&path, &b).unwrap();
        let g = GgufFile::open(&[&path]).unwrap();
        let w = Weights::new(g);
        for e in 0..n_exp {
            let got = read_expert(&w, "t.weight", e, k, rows, n_exp).unwrap();
            let want: Vec<f32> = ((e * k * rows)..((e + 1) * k * rows)).map(|i| i as f32).collect();
            assert_eq!(got, want, "expert {e}");
        }
        assert!(read_expert(&w, "t.weight", 0, k, rows + 1, n_exp).is_err());
        assert!(read_expert(&w, "t.weight", n_exp, k, rows, n_exp).is_err());
        let _ = std::fs::remove_file(&path);
    }

    /// Real layer-0 weights against ggml (test-only reference tool in tests/reference/refmoe.cpp).
    /// Skipped unless REFMOE is set to the refmoe binary. Optional: REFMOE_MODEL_DIR (directory with the
    /// two GGUF shards), REFMOE_LIBDIR (directory with libggml*.so, put on LD_LIBRARY_PATH).
    #[test]
    fn matches_ggml_on_layer0() {
        let Some(refbin) = std::env::var_os("REFMOE") else {
            eprintln!("matches_ggml_on_layer0: skipped (set REFMOE to the refmoe binary)");
            return;
        };
        let base = "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp";
        let dir = std::env::var("REFMOE_MODEL_DIR")
            .unwrap_or_else(|_| format!("{base}/models/qwen4_gguf/UD-Q4_K_XL"));
        let libdir = std::env::var("REFMOE_LIBDIR").unwrap_or_else(|_| format!("{base}/llama.cpp/build/bin"));
        let shards = [
            format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
            format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
        ];
        let g = GgufFile::open(&shards).unwrap();
        let hp = Hparams::from_gguf(&g).unwrap();
        let mut w = Weights::new(g);
        let d = hp.n_embd;
        let ne = hp.n_expert;
        let nu = hp.n_expert_used;
        let n_tok = 64usize;
        let xs = rnd_vec(n_tok * d, 0x5EED);

        let tmp = std::env::temp_dir().join(format!("moe_ggml_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let xpath = tmp.join("x.f32");
        let opath = tmp.join("ref.bin");
        let xbytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&xpath, &xbytes).unwrap();
        let old_ld = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let status = std::process::Command::new(&refbin)
            .env("LD_LIBRARY_PATH", format!("{libdir}:{old_ld}"))
            .args([&shards[0], &shards[1]])
            .arg("0")
            .arg(&xpath)
            .arg(n_tok.to_string())
            .arg(&opath)
            .status()
            .unwrap();
        assert!(status.success(), "refmoe failed");

        // record layout per token: logits[ne] f32 | ids[nu] i32 | weights[nu] f32 | routed[d] f32 | out[d] f32
        let rb = std::fs::read(&opath).unwrap();
        let rec = (ne + 2 * nu + 2 * d) * 4;
        assert_eq!(rb.len(), rec * n_tok, "refmoe output size");
        let f = |o: usize| f32::from_le_bytes(rb[o..o + 4].try_into().unwrap());
        let i = |o: usize| i32::from_le_bytes(rb[o..o + 4].try_into().unwrap());

        let mine = moe_forward_batch(&mut w, &hp, 0, &xs).unwrap();

        let mut max_logit = 0f32;
        let mut max_w = 0f32;
        let mut max_routed = 0f32;
        let mut max_out = 0f32;
        let mut scale_routed = 0f32;
        let mut scale_out = 0f32;
        let mut set_mismatch_tokens = 0usize;
        let mut pick_mismatches = 0usize;
        let mut boundary_gap_worst = f32::INFINITY;
        let mut mismatch_gap_max = 0f32;
        for t in 0..n_tok {
            let base = t * rec;
            let ref_logits: Vec<f32> = (0..ne).map(|e| f(base + 4 * e)).collect();
            let ref_ids: Vec<usize> = (0..nu).map(|k| i(base + 4 * (ne + k)) as usize).collect();
            let ref_w: Vec<f32> = (0..nu).map(|k| f(base + 4 * (ne + nu + k))).collect();
            let ref_routed: Vec<f32> = (0..d).map(|k| f(base + 4 * (ne + 2 * nu + k))).collect();
            let ref_out: Vec<f32> = (0..d).map(|k| f(base + 4 * (ne + 2 * nu + d + k))).collect();

            let my = &mine.routing[t];
            for e in 0..ne {
                max_logit = max_logit.max((my.logits[e] - ref_logits[e]).abs());
            }
            // expert set comparison, and weight comparison per expert id
            let mut sorted_ref = ref_logits.clone();
            sorted_ref.sort_by(|a, b| b.total_cmp(a));
            let gap = sorted_ref[nu - 1] - sorted_ref[nu];
            let mut mine_sorted = my.ids.clone();
            mine_sorted.sort();
            let mut ref_sorted = ref_ids.clone();
            ref_sorted.sort();
            let mut mismatch_this = 0;
            for &e in &mine_sorted {
                if !ref_sorted.contains(&e) {
                    mismatch_this += 1;
                }
            }
            if mismatch_this > 0 {
                set_mismatch_tokens += 1;
                pick_mismatches += mismatch_this;
                boundary_gap_worst = boundary_gap_worst.min(gap);
                mismatch_gap_max = mismatch_gap_max.max(gap);
            }
            for (k, &e) in ref_ids.iter().enumerate() {
                if let Some(pos) = my.ids.iter().position(|&x| x == e) {
                    max_w = max_w.max((my.weights[pos] - ref_w[k]).abs());
                }
            }
            for k in 0..d {
                max_routed = max_routed.max((mine.routed[t * d + k] - ref_routed[k]).abs());
                max_out = max_out.max((mine.out[t * d + k] - ref_out[k]).abs());
                scale_routed = scale_routed.max(ref_routed[k].abs());
                scale_out = scale_out.max(ref_out[k].abs());
            }
        }
        let rel_routed = max_routed / scale_routed;
        let rel_out = max_out / scale_out;
        eprintln!("refmoe layer 0, {n_tok} tokens, n_expert {ne}, top-{nu}:");
        eprintln!("  router logits: max |rust - ggml| = {max_logit:.3e}");
        eprintln!("  routing weights: max |rust - ggml| = {max_w:.3e}");
        eprintln!("  expert selection: {set_mismatch_tokens}/{n_tok} tokens differ, {pick_mismatches}/{} picks differ", n_tok * nu);
        eprintln!("  routed output: max abs err {max_routed:.3e}, relative to max |ggml| {rel_routed:.3e}");
        eprintln!("  full output:   max abs err {max_out:.3e}, relative to max |ggml| {rel_out:.3e}");
        if set_mismatch_tokens > 0 {
            eprintln!("  smallest 8th-9th logit gap among differing tokens: {mismatch_gap_max:.3e} (max); boundary min {boundary_gap_worst:.3e}");
        }

        assert!(max_logit < 1e-3, "router logits differ by {max_logit}");
        // a differing expert set is only acceptable when the 8th and 9th logits are nearly tied
        assert!(
            mismatch_gap_max <= 2.0 * max_logit.max(1e-6) || set_mismatch_tokens == 0,
            "expert selection differs away from the top-8 boundary"
        );
        assert!(rel_out < 5e-2, "MoE output relative error {rel_out}");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
