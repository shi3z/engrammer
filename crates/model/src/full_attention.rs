//! Full-attention block of Qwen4-35B-A3B (CPU reference), with the QSA indexer and the paged KV store.
//!
//! Semantics, as implemented in llama.cpp `src/models/qwen4exp.cpp` (build_layer_attn, build_qsa_*):
//! - attn_q produces, per query head, [query (256) | gate (256)]. Q and K are RMS-normalized per head
//!   (attn_q_norm, attn_k_norm, eps = rms_eps), then IMRoPE on the first n_rot = 64 dims at the logical position.
//!   V is not normalized and not rotated. Attention scale is 1/sqrt(head_dim). 16 query heads share 2 KV heads
//!   (query head h uses KV head h / 8).
//! - output: per head, attention output * sigmoid(gate), then attn_output (wo). No residual here.
//! - QSA (indexer), on layers with compress_ratio kpool > 0. Each block is kpool consecutive positions
//!   [b*kpool, (b+1)*kpool). Indexer keys: idx_k = k_proj(x) (raw, 128). A block's pooled key is the mean of its raw
//!   keys, then indexer k_norm, then RoPE at the block's first position. Only completed blocks are pooled.
//!   Indexer query: q = indexer q_norm(q_proj(x)) per head (4 heads of 128), then RoPE at the query position.
//!   Score of block b for query i: sum over indexer heads of relu(q_h . pooled_b) * (1/sqrt(128)).
//!   Visibility: block b is visible to query i iff its last position <= i. The top min(visible, top_k / kpool) blocks by
//!   score are kept (top_k = indexer.top_k = 2048, so 512 blocks), ties broken by lower block index.
//!   The attention is then restricted to the keys of the kept blocks plus the tail: the positions of the incomplete
//!   block containing i, up to i. This is a key mask, not a block-level approximation: softmax runs over exactly those keys.
//!   If the query's own block is complete at i it is a pool candidate and there is no tail.
//!
//! The KV cache is the paged store in `full_attention::paged_kv`. Positions are logical and contiguous from 0.

pub mod paged_kv;

pub use paged_kv::{Field, KvError, PagePool, PagedKvConfig, PageTable, SUPPORTED_PAGE_SIZES};

use crate::hparams::Hparams;
use crate::weights::Weights;
use engrammer_gguf::{GgmlType, GgufFile};
use engrammer_ops::{rms_norm, rope_imrope_text, softmax};
use engrammer_quantization::{dequantize, type_bytes};

/// A linear map y = W x with W stored as GGUF [in, out] (row r holds the in_dim weights of output r).
pub enum Linear {
    /// Row-major f32, w[r * in_dim + c].
    Dense { in_dim: usize, out_dim: usize, w: Vec<f32> },
    /// Quantized GGUF bytes, dequantized one row at a time.
    Gguf { ty: GgmlType, in_dim: usize, out_dim: usize, bytes: Vec<u8> },
}

impl Linear {
    pub fn in_dim(&self) -> usize {
        match self {
            Linear::Dense { in_dim, .. } | Linear::Gguf { in_dim, .. } => *in_dim,
        }
    }

    pub fn out_dim(&self) -> usize {
        match self {
            Linear::Dense { out_dim, .. } | Linear::Gguf { out_dim, .. } => *out_dim,
        }
    }

    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.in_dim(), "linear input length");
        match self {
            Linear::Dense { in_dim, out_dim, w } => (0..*out_dim)
                .map(|r| w[r * in_dim..(r + 1) * in_dim].iter().zip(x).map(|(a, b)| a * b).sum())
                .collect(),
            Linear::Gguf { ty, in_dim, out_dim, bytes } => {
                let rb = type_bytes(*ty, *in_dim).expect("linear: unsupported type");
                (0..*out_dim)
                    .map(|r| {
                        let row = dequantize(*ty, &bytes[r * rb..(r + 1) * rb], *in_dim).expect("linear: dequantize");
                        row.iter().zip(x).map(|(a, b)| a * b).sum()
                    })
                    .collect()
            }
        }
    }
}

fn load_linear(w: &mut Weights, name: &str) -> Result<Linear, String> {
    let info = w.g.tensors.get(name).cloned().ok_or(format!("no tensor {name}"))?;
    if info.dims.len() != 2 {
        return Err(format!("{name}: expected a 2-D tensor, got dims {:?}", info.dims));
    }
    let bytes = w.g.read_tensor_bytes(name).map_err(|e| e.to_string())?;
    Ok(Linear::Gguf {
        ty: info.ty,
        in_dim: info.dims[0] as usize,
        out_dim: info.dims[1] as usize,
        bytes,
    })
}

/// Per-layer shape and numeric parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FullAttnConfig {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub freq_base: f32,
    pub rms_eps: f32,
    pub idx_n_head: usize,
    pub idx_dim: usize,
    /// Selected keys per query for the indexer (indexer.top_k, 2048).
    pub top_k: usize,
    /// compress_ratio of this layer: 0 = dense causal attention, > 0 = QSA with blocks of this size.
    pub kpool: usize,
}

impl FullAttnConfig {
    pub fn from_hparams(h: &Hparams, kpool: usize) -> Self {
        Self {
            n_embd: h.n_embd,
            n_head: h.n_head,
            n_head_kv: h.n_head_kv,
            head_dim: h.head_dim,
            n_rot: h.n_rot,
            freq_base: h.freq_base,
            rms_eps: h.rms_eps,
            idx_n_head: h.indexer_n_head,
            idx_dim: h.indexer_head_dim,
            top_k: h.indexer_top_k,
            kpool,
        }
    }

    pub fn kq_scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    fn idx_scale(&self) -> f32 {
        1.0 / (self.idx_dim as f32).sqrt()
    }

    /// Validate the configuration; the errors are the ones the forward pass relies on.
    pub fn check(&self) -> Result<(), String> {
        if self.n_head == 0 || self.n_head_kv == 0 || self.n_head % self.n_head_kv != 0 {
            return Err("query heads must be a multiple of KV heads".into());
        }
        if self.n_rot > self.head_dim || self.n_rot % 2 != 0 {
            return Err("n_rot must be even and at most head_dim".into());
        }
        if self.kpool > 0 {
            if self.top_k < self.kpool {
                return Err("indexer top_k must be at least kpool".into());
            }
            if self.n_rot > self.idx_dim {
                return Err("indexer n_rot exceeds indexer head dim".into());
            }
        }
        Ok(())
    }
}

/// Read `qwen4exp.attention.compress_ratios` (one entry per layer).
pub fn compress_ratios(g: &GgufFile) -> Result<Vec<usize>, String> {
    let arr = g
        .meta("qwen4exp.attention.compress_ratios")
        .and_then(|v| v.as_array())
        .ok_or("missing qwen4exp.attention.compress_ratios")?;
    arr.iter()
        .map(|v| v.as_u64().map(|u| u as usize).ok_or_else(|| "bad compress_ratios entry".to_string()))
        .collect()
}

pub struct IndexerWeights {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

pub struct FullAttnWeights {
    /// [n_embd -> n_head * 2 * head_dim], per head [query | gate].
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    /// [n_head * head_dim -> n_embd].
    pub wo: Linear,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub indexer: Option<IndexerWeights>,
}

impl FullAttnWeights {
    fn check(&self, c: &FullAttnConfig) -> Result<(), String> {
        let hd = c.head_dim;
        let want = [
            ("attn_q", &self.wq, c.n_embd, c.n_head * 2 * hd),
            ("attn_k", &self.wk, c.n_embd, c.n_head_kv * hd),
            ("attn_v", &self.wv, c.n_embd, c.n_head_kv * hd),
            ("attn_output", &self.wo, c.n_head * hd, c.n_embd),
        ];
        for (name, l, i, o) in want {
            if l.in_dim() != i || l.out_dim() != o {
                return Err(format!("{name}: shape [{}, {}], expected [{i}, {o}]", l.in_dim(), l.out_dim()));
            }
        }
        if self.q_norm.len() != hd || self.k_norm.len() != hd {
            return Err("attn q/k norm must have head_dim entries".into());
        }
        match (&self.indexer, c.kpool) {
            (Some(ix), k) if k > 0 => {
                if ix.q_proj.in_dim() != c.n_embd
                    || ix.q_proj.out_dim() != c.idx_n_head * c.idx_dim
                    || ix.k_proj.in_dim() != c.n_embd
                    || ix.k_proj.out_dim() != c.idx_dim
                    || ix.q_norm.len() != c.idx_dim
                    || ix.k_norm.len() != c.idx_dim
                {
                    return Err("indexer tensors have unexpected shapes".into());
                }
                Ok(())
            }
            (None, 0) => Ok(()),
            (Some(_), _) => Err("indexer weights present on a dense layer".into()),
            (None, _) => Err("QSA layer without indexer weights".into()),
        }
    }
}

/// One full-attention layer. `kv_layer` is the layer index inside the page store.
pub struct FullAttention {
    pub cfg: FullAttnConfig,
    pub w: FullAttnWeights,
    pub kv_layer: usize,
}

fn load_f32(w: &mut Weights, name: &str) -> Result<Vec<f32>, String> {
    Ok(w.f32_tensor(name)?.to_vec())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// RMS-normalize `x` with `w`, then rotate its first `n_rot` dims at `pos`.
fn norm_rope(x: &[f32], w: &[f32], eps: f32, n_rot: usize, pos: usize, freq_base: f32) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    rms_norm(x, w, eps, &mut y);
    rope_imrope_text(&mut y, pos, n_rot, freq_base);
    y
}

impl FullAttention {
    /// Load layer `il` (a full-attention layer) from GGUF. `kpool` is its compress_ratio.
    pub fn load(w: &mut Weights, h: &Hparams, il: usize, kpool: usize, kv_layer: usize) -> Result<Self, String> {
        let cfg = FullAttnConfig::from_hparams(h, kpool);
        cfg.check()?;
        let t = |s: &str| format!("blk.{il}.{s}");
        let indexer = if kpool > 0 {
            Some(IndexerWeights {
                q_proj: load_linear(w, &t("indexer.q_proj.weight"))?,
                k_proj: load_linear(w, &t("indexer.k_proj.weight"))?,
                q_norm: load_f32(w, &t("indexer.q_norm.weight"))?,
                k_norm: load_f32(w, &t("indexer.k_norm.weight"))?,
            })
        } else {
            None
        };
        let weights = FullAttnWeights {
            wq: load_linear(w, &t("attn_q.weight"))?,
            wk: load_linear(w, &t("attn_k.weight"))?,
            wv: load_linear(w, &t("attn_v.weight"))?,
            wo: load_linear(w, &t("attn_output.weight"))?,
            q_norm: load_f32(w, &t("attn_q_norm.weight"))?,
            k_norm: load_f32(w, &t("attn_k_norm.weight"))?,
            indexer,
        };
        weights.check(&cfg).map_err(|e| format!("layer {il}: {e}"))?;
        Ok(Self { cfg, w: weights, kv_layer })
    }

    /// The page-store configuration this layer needs (one store can hold every full-attention layer).
    pub fn kv_config(cfg: &FullAttnConfig, page_size: usize, n_layers: usize) -> Result<PagedKvConfig, KvError> {
        let idx = if cfg.kpool > 0 { cfg.idx_dim } else { 0 };
        PagedKvConfig::new(page_size, n_layers, cfg.n_head_kv, cfg.head_dim, idx)
    }

    /// Forward over `x` (T tokens, row-major, T * n_embd floats) at logical positions
    /// [start_pos, start_pos + T). `start_pos` must equal `table.len()`. Prefill is T > 1; decode is T = 1.
    /// Keys and values of the new tokens are written to the store before attention, so every query sees exactly the
    /// positions it is allowed to see (causal, and the indexer selection for QSA layers). Returns T * n_embd floats,
    /// before any residual connection.
    pub fn forward(
        &self,
        pool: &mut PagePool,
        table: &mut PageTable,
        start_pos: usize,
        x: &[f32],
    ) -> Result<Vec<f32>, KvError> {
        let c = &self.cfg;
        let ne = c.n_embd;
        assert_eq!(x.len() % ne, 0, "input is not a multiple of n_embd");
        let t = x.len() / ne;
        if t == 0 {
            return Ok(Vec::new());
        }
        let pc = *pool.config();
        if pc.page_size != table.page_size()
            || self.kv_layer >= pc.n_layers
            || pc.kv_dim() != c.n_head_kv * c.head_dim
            || (c.kpool > 0 && pc.idx_dim != c.idx_dim)
            || (c.kpool > 0 && pc.page_size % c.kpool != 0)
        {
            return Err(KvError::BadConfig("page store does not match this layer".into()));
        }
        // the page table is shared by all full-attention layers: the first layer of a forward extends it, the
        // later layers see the same start and find it already reserved. A gap (start beyond the table) is an error.
        if start_pos > table.len() {
            return Err(KvError::PositionMismatch { expected: table.len(), got: start_pos });
        }
        table.reserve(pool, start_pos + t)?;
        table.prepare_write(pool, start_pos, start_pos + t)?;

        let hd = c.head_dim;
        let qw = c.n_head * hd;
        let kvw = c.n_head_kv * hd;
        let iqw = c.idx_n_head * c.idx_dim;
        let layer = self.kv_layer;

        // 1. projections, norms, RoPE; write K, V and the raw indexer key of each new token
        let mut qs = vec![0f32; t * qw];
        let mut gates = vec![0f32; t * qw];
        let mut iqs = vec![0f32; t * iqw];
        for i in 0..t {
            let pos = start_pos + i;
            let xi = &x[i * ne..(i + 1) * ne];
            let qf = self.w.wq.apply(xi);
            for h in 0..c.n_head {
                let base = h * 2 * hd;
                let q = norm_rope(&qf[base..base + hd], &self.w.q_norm, c.rms_eps, c.n_rot, pos, c.freq_base);
                qs[i * qw + h * hd..i * qw + (h + 1) * hd].copy_from_slice(&q);
                gates[i * qw + h * hd..i * qw + (h + 1) * hd].copy_from_slice(&qf[base + hd..base + 2 * hd]);
            }
            let kf = self.w.wk.apply(xi);
            let vf = self.w.wv.apply(xi);
            let (p, s) = table.locate(pos).ok_or(KvError::OutOfRange { pos, len: table.len() })?;
            let slot = pool.slot_mut(p, layer, s)?;
            let kr = pc.field(Field::K);
            let vr = pc.field(Field::V);
            for g in 0..c.n_head_kv {
                let k = norm_rope(&kf[g * hd..(g + 1) * hd], &self.w.k_norm, c.rms_eps, c.n_rot, pos, c.freq_base);
                slot[kr.start + g * hd..kr.start + (g + 1) * hd].copy_from_slice(&k);
            }
            slot[vr.clone()].copy_from_slice(&vf[..kvw]);
            if let Some(ix) = &self.w.indexer {
                let iq = ix.q_proj.apply(xi);
                for h in 0..c.idx_n_head {
                    let q = norm_rope(
                        &iq[h * c.idx_dim..(h + 1) * c.idx_dim],
                        &ix.q_norm,
                        c.rms_eps,
                        c.n_rot,
                        pos,
                        c.freq_base,
                    );
                    iqs[i * iqw + h * c.idx_dim..i * iqw + (h + 1) * c.idx_dim].copy_from_slice(&q);
                }
                let kr_raw = ix.k_proj.apply(xi);
                let r = pc.field(Field::IdxRaw);
                slot[r].copy_from_slice(&kr_raw);
            }
        }

        // 2. pooled indexer keys of the blocks completed by this call
        if let Some(ix) = &self.w.indexer {
            let kp = c.kpool;
            for i in 0..t {
                let pos = start_pos + i;
                if (pos + 1) % kp != 0 {
                    continue;
                }
                let first = pos + 1 - kp;
                let mut acc = vec![0f32; c.idx_dim];
                for m in first..=pos {
                    let (p, s) = table.locate(m).ok_or(KvError::OutOfRange { pos: m, len: table.len() })?;
                    let raw = &pool.slot(p, layer, s)?[pc.field(Field::IdxRaw)];
                    for (a, r) in acc.iter_mut().zip(raw) {
                        *a += *r;
                    }
                }
                let inv = 1.0 / kp as f32;
                for a in acc.iter_mut() {
                    *a *= inv;
                }
                let pooled = norm_rope(&acc, &ix.k_norm, c.rms_eps, c.n_rot, first, c.freq_base);
                let (p, s) = table.locate(pos).ok_or(KvError::OutOfRange { pos, len: table.len() })?;
                pool.slot_mut(p, layer, s)?[pc.field(Field::IdxPool)].copy_from_slice(&pooled);
            }
        }

        // 3. attention per token over the visible keys, then gate and output projection
        let scale = c.kq_scale();
        let group = c.n_head / c.n_head_kv;
        let mut out = vec![0f32; t * ne];
        for i in 0..t {
            let pos = start_pos + i;
            let sel = self.select_positions(pool, table, pos, &iqs[i * iqw..(i + 1) * iqw])?;
            let mut heads = vec![0f32; qw];
            for h in 0..c.n_head {
                let g = h / group;
                let q = &qs[i * qw + h * hd..i * qw + (h + 1) * hd];
                let mut scores = Vec::with_capacity(sel.len());
                for &p_pos in &sel {
                    let (p, s) = table.locate(p_pos).ok_or(KvError::Evicted(p_pos / pc.page_size))?;
                    let kslot = &pool.slot(p, layer, s)?[pc.field(Field::K)];
                    let k = &kslot[g * hd..(g + 1) * hd];
                    let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                    scores.push(dot * scale);
                }
                softmax(&mut scores);
                let o = &mut heads[h * hd..(h + 1) * hd];
                for (&p_pos, &wgt) in sel.iter().zip(&scores) {
                    let (p, s) = table.locate(p_pos).ok_or(KvError::Evicted(p_pos / pc.page_size))?;
                    let vslot = &pool.slot(p, layer, s)?[pc.field(Field::V)];
                    let v = &vslot[g * hd..(g + 1) * hd];
                    for d in 0..hd {
                        o[d] += wgt * v[d];
                    }
                }
            }
            for (o, gt) in heads.iter_mut().zip(&gates[i * qw..(i + 1) * qw]) {
                *o *= sigmoid(*gt);
            }
            let y = self.w.wo.apply(&heads);
            out[i * ne..(i + 1) * ne].copy_from_slice(&y);
        }
        Ok(out)
    }

    /// Single-token decode at position `pos` (must equal `table.len()`).
    pub fn decode(&self, pool: &mut PagePool, table: &mut PageTable, pos: usize, x: &[f32]) -> Result<Vec<f32>, KvError> {
        assert_eq!(x.len(), self.cfg.n_embd);
        self.forward(pool, table, pos, x)
    }

    /// Positions (ascending) that query `pos` attends to. Dense layers: every resident position <= pos.
    /// QSA layers: the tail of the incomplete block plus all resident positions of the top blocks by indexer score.
    fn select_positions(
        &self,
        pool: &PagePool,
        table: &PageTable,
        pos: usize,
        iq: &[f32],
    ) -> Result<Vec<usize>, KvError> {
        let c = &self.cfg;
        let pc = pool.config();
        let mut out = Vec::new();
        if c.kpool == 0 {
            for p in 0..=pos {
                if table.locate(p).is_some() {
                    out.push(p);
                }
            }
            return Ok(out);
        }
        let kp = c.kpool;
        let n_done = (pos + 1) / kp; // blocks b with (b+1)*kp - 1 <= pos
        let budget = c.top_k / kp;
        let idx_scale = c.idx_scale();
        let mut cand: Vec<(f32, usize)> = Vec::with_capacity(n_done);
        for b in 0..n_done {
            let last = b * kp + kp - 1;
            let Some((p, s)) = table.locate(last) else { continue }; // evicted block
            let pooled = &pool.slot(p, self.kv_layer, s)?[pc.field(Field::IdxPool)];
            let mut score = 0f32;
            for h in 0..c.idx_n_head {
                let q = &iq[h * c.idx_dim..(h + 1) * c.idx_dim];
                let dot: f32 = q.iter().zip(pooled).map(|(a, b)| a * b).sum();
                score += dot.max(0.0) * idx_scale;
            }
            cand.push((score, b));
        }
        let chosen: Vec<usize> = if cand.len() <= budget {
            cand.iter().map(|&(_, b)| b).collect()
        } else {
            cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
            cand[..budget].iter().map(|&(_, b)| b).collect()
        };
        for b in chosen {
            for m in b * kp..b * kp + kp {
                if table.locate(m).is_some() {
                    out.push(m);
                }
            }
        }
        if (pos + 1) % kp != 0 {
            for m in (pos / kp) * kp..=pos {
                if table.locate(m).is_some() {
                    out.push(m);
                }
            }
        }
        out.sort_unstable();
        Ok(out)
    }
}

#[cfg(test)]
mod ggml_check;

#[cfg(test)]
mod tests {
    use super::*;

    /// Small xorshift generator so tests need no external crates.
    pub(crate) struct Rng(u64);
    impl Rng {
        pub(crate) fn new(seed: u64) -> Self {
            Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }
        pub(crate) fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        /// Uniform in [-1, 1).
        pub(crate) fn unit(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        pub(crate) fn shuffle<T>(&mut self, v: &mut [T]) {
            for i in (1..v.len()).rev() {
                let j = (self.next_u64() % (i as u64 + 1)) as usize;
                v.swap(i, j);
            }
        }
    }

    pub(crate) fn small_cfg(kpool: usize, top_k: usize) -> FullAttnConfig {
        FullAttnConfig {
            n_embd: 32,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 16,
            n_rot: 8,
            freq_base: 10000.0,
            rms_eps: 1e-6,
            idx_n_head: 2,
            idx_dim: 8,
            top_k,
            kpool,
        }
    }

    fn dense(rng: &mut Rng, in_dim: usize, out_dim: usize) -> Linear {
        let s = 1.0 / (in_dim as f32).sqrt();
        Linear::Dense { in_dim, out_dim, w: (0..in_dim * out_dim).map(|_| rng.unit() * s).collect() }
    }

    pub(crate) fn synth_layer(c: FullAttnConfig, seed: u64, kv_layer: usize) -> FullAttention {
        let mut rng = Rng::new(seed);
        let hd = c.head_dim;
        let indexer = (c.kpool > 0).then(|| IndexerWeights {
            q_proj: dense(&mut rng, c.n_embd, c.idx_n_head * c.idx_dim),
            k_proj: dense(&mut rng, c.n_embd, c.idx_dim),
            q_norm: (0..c.idx_dim).map(|_| 1.0 + 0.1 * rng.unit()).collect(),
            k_norm: (0..c.idx_dim).map(|_| 1.0 + 0.1 * rng.unit()).collect(),
        });
        let w = FullAttnWeights {
            wq: dense(&mut rng, c.n_embd, c.n_head * 2 * hd),
            wk: dense(&mut rng, c.n_embd, c.n_head_kv * hd),
            wv: dense(&mut rng, c.n_embd, c.n_head_kv * hd),
            wo: dense(&mut rng, c.n_head * hd, c.n_embd),
            q_norm: (0..hd).map(|_| 1.0 + 0.1 * rng.unit()).collect(),
            k_norm: (0..hd).map(|_| 1.0 + 0.1 * rng.unit()).collect(),
            indexer,
        };
        w.check(&c).unwrap();
        FullAttention { cfg: c, w, kv_layer }
    }

    pub(crate) fn kv_cfg(c: &FullAttnConfig, page_size: usize) -> PagedKvConfig {
        FullAttention::kv_config(c, page_size, 2).unwrap()
    }

    fn random_input(rng: &mut Rng, t: usize, ne: usize) -> Vec<f32> {
        (0..t * ne).map(|_| rng.unit()).collect()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn causal_block_geometry() {
        // kpool = 4: the block of position 5 is incomplete, its tail is [4, 5]; position 7 completes block 1.
        let kp = 4usize;
        for (pos, n_done, tail) in [(0, 0, Some(0)), (3, 1, None), (5, 1, Some(4)), (7, 2, None)] {
            assert_eq!((pos + 1) / kp, n_done, "completed blocks at {pos}");
            let t = ((pos + 1) % kp != 0).then(|| (pos / kp) * kp);
            assert_eq!(t, tail, "tail start at {pos}");
        }
    }

    #[test]
    fn select_positions_respects_causality_and_budget() {
        let c = small_cfg(4, 8); // budget = 2 blocks
        let layer = synth_layer(c, 1, 0);
        let pc = kv_cfg(&c, 16);
        let mut pool = PagePool::new(pc, 8);
        let mut table = PageTable::new(16).unwrap();
        let mut rng = Rng::new(9);
        let x = random_input(&mut rng, 30, c.n_embd);
        layer.forward(&mut pool, &mut table, 0, &x).unwrap();
        for pos in [0usize, 5, 9, 17, 29] {
            let iq = vec![0.3f32; c.idx_n_head * c.idx_dim];
            let sel = layer.select_positions(&pool, &table, pos, &iq).unwrap();
            assert!(sel.iter().all(|&p| p <= pos));
            assert!(sel.contains(&pos));
            let n_blocks = (pos + 1) / 4;
            let budget = (c.top_k / 4).min(n_blocks);
            let tail = if (pos + 1) % 4 != 0 { (pos % 4) + 1 } else { 0 };
            assert_eq!(sel.len(), 4 * budget + tail, "selection size at {pos}");
            assert!(sel.windows(2).all(|w| w[0] < w[1]));
        }
    }

    /// (a) The same logical KV in different physical pages gives bit-identical output.
    #[test]
    fn attention_independent_of_physical_page_placement() {
        for kpool in [0usize, 4] {
            let c = small_cfg(kpool, 8);
            let layer = synth_layer(c, 7, 1);
            let t = 45;
            let mut rng = Rng::new(3);
            let x = random_input(&mut rng, t + 1, c.n_embd);
            for ps in [16usize, 32] {
                let pc = kv_cfg(&c, ps);
                let cap = 32;

                let mut pa = PagePool::new(pc, cap);
                let mut ta = PageTable::new(ps).unwrap();
                let ya = layer.forward(&mut pa, &mut ta, 0, &x[..t * c.n_embd]).unwrap();
                let da = layer.decode(&mut pa, &mut ta, t, &x[t * c.n_embd..]).unwrap();

                // scramble the free list so logical pages land on other physical pages
                let mut pb = PagePool::new(pc, cap);
                let mut all: Vec<u32> = (0..cap).map(|_| pb.alloc().unwrap()).collect();
                rng.shuffle(&mut all);
                for p in all {
                    pb.release(p).unwrap();
                }
                let mut tb = PageTable::new(ps).unwrap();
                let yb = layer.forward(&mut pb, &mut tb, 0, &x[..t * c.n_embd]).unwrap();
                let db = layer.decode(&mut pb, &mut tb, t, &x[t * c.n_embd..]).unwrap();
                let placed_differently = (0..ta.n_logical_pages()).any(|lp| ta.physical(lp) != tb.physical(lp));
                assert!(placed_differently, "permutation did not move any page");
                assert_eq!(bits(&ya), bits(&yb), "prefill output, kpool {kpool}, page {ps}");
                assert_eq!(bits(&da), bits(&db), "decode output, kpool {kpool}, page {ps}");

                // (b) export every page of A and import into a scrambled pool C; the result is identical
                let pages: Vec<Vec<u8>> = (0..ta.n_logical_pages())
                    .map(|lp| pa.export_page(ta.physical(lp).unwrap()).unwrap())
                    .collect();
                let mut pcool = PagePool::new(pc, cap);
                let mut junk: Vec<u32> = (0..cap).map(|_| pcool.alloc().unwrap()).collect();
                rng.shuffle(&mut junk);
                for p in junk {
                    pcool.release(p).unwrap();
                }
                let imported: Vec<u32> = pages.iter().map(|b| pcool.import_page(b).unwrap()).collect();
                // the imported pages hold the first t+1 tokens; keep only the first t as the sequence, then decode t
                let mut tc = PageTable::from_pages(ps, &imported, t).unwrap();
                let dc = layer.decode(&mut pcool, &mut tc, t, &x[t * c.n_embd..]).unwrap();
                assert_eq!(bits(&da), bits(&dc), "decode after import, kpool {kpool}, page {ps}");
            }
        }
    }

    /// (c) Prefill over T tokens equals T sequential decodes, bit for bit, for every page size; chunked prefill too.
    #[test]
    fn prefill_equals_sequential_decode() {
        for kpool in [0usize, 4] {
            let c = small_cfg(kpool, 8);
            let layer = synth_layer(c, 11, 0);
            let t = 150; // beyond one 128-token page for page size 128 and beyond 8 pages for 16
            let mut rng = Rng::new(5);
            let x = random_input(&mut rng, t, c.n_embd);
            for ps in SUPPORTED_PAGE_SIZES {
                let pc = kv_cfg(&c, ps);
                let mut p1 = PagePool::new(pc, 64);
                let mut t1 = PageTable::new(ps).unwrap();
                let full = layer.forward(&mut p1, &mut t1, 0, &x).unwrap();

                let mut p2 = PagePool::new(pc, 64);
                let mut t2 = PageTable::new(ps).unwrap();
                let mut seq = Vec::with_capacity(full.len());
                for pos in 0..t {
                    seq.extend(layer.decode(&mut p2, &mut t2, pos, &x[pos * c.n_embd..(pos + 1) * c.n_embd]).unwrap());
                }
                assert_eq!(bits(&full), bits(&seq), "prefill vs decode, kpool {kpool}, page {ps}");

                let mut p3 = PagePool::new(pc, 64);
                let mut t3 = PageTable::new(ps).unwrap();
                let mut chunked = Vec::new();
                for (start, end) in [(0usize, 37usize), (37, 100), (100, 150)] {
                    chunked.extend(layer.forward(&mut p3, &mut t3, start, &x[start * c.n_embd..end * c.n_embd]).unwrap());
                }
                assert_eq!(bits(&full), bits(&chunked), "chunked prefill, kpool {kpool}, page {ps}");
            }
        }
    }

    /// With a budget that covers every block, QSA attends to every causal key and must equal dense attention.
    #[test]
    fn qsa_with_full_budget_equals_dense() {
        let qsa_c = small_cfg(4, 1 << 20);
        let mut rng = Rng::new(21);
        let x = random_input(&mut rng, 40, qsa_c.n_embd);
        let qsa_layer = synth_layer(qsa_c, 13, 0);
        // same projection weights, indexer dropped: dense causal attention
        let mut dense_layer = synth_layer(qsa_c, 13, 0);
        dense_layer.cfg.kpool = 0;
        dense_layer.w.indexer = None;
        let pc = kv_cfg(&qsa_c, 16);
        let mut p1 = PagePool::new(pc, 8);
        let mut t1 = PageTable::new(16).unwrap();
        let mut p2 = PagePool::new(pc, 8);
        let mut t2 = PageTable::new(16).unwrap();
        let a = dense_layer.forward(&mut p1, &mut t1, 0, &x).unwrap();
        let b = qsa_layer.forward(&mut p2, &mut t2, 0, &x).unwrap();
        assert_eq!(bits(&a), bits(&b));
    }

    #[test]
    fn forward_checks_positions_and_store_layout() {
        let c = small_cfg(0, 8);
        let layer = synth_layer(c, 2, 0);
        let pc = kv_cfg(&c, 16);
        let mut pool = PagePool::new(pc, 4);
        let mut table = PageTable::new(16).unwrap();
        let x = vec![0.1f32; c.n_embd];
        assert!(matches!(layer.decode(&mut pool, &mut table, 3, &x), Err(KvError::PositionMismatch { expected: 0, got: 3 })));
        layer.decode(&mut pool, &mut table, 0, &x).unwrap();
        assert_eq!(table.len(), 1);
        let mut wrong = PagePool::new(kv_cfg(&c, 32), 4);
        assert!(matches!(layer.forward(&mut wrong, &mut table, 1, &x), Err(KvError::BadConfig(_))));
        table.evict_all(&mut pool).unwrap();
    }
}
