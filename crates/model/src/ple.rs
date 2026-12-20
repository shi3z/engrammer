//! Per-layer token embedding (PLE) of Qwen4-35B-A3B, CPU reference.
//!
//! Spec: llama.cpp `src/models/qwen4exp.cpp`, `build_inp_ple` (row indices, gather) and `build_ple`
//! (layer block). Only layer 1 carries a PLE block (`qwen4exp.ple.layers = [1]`).
//!
//! Three parts:
//! - `token_rows` / `segment_rows`: the n-gram hash that turns token ids into 16 row indices per token,
//! - `PleTable`: reads only the needed 72-byte IQ4_NL rows of `per_layer_token_embd.weight` with pread,
//! - `PleLayer::apply` / `Ple::forward`: the layer-1 block on the hc-stream hidden state, with an explicit
//!   per-sequence `PleState` (conv history + the last predecessor tokens). Prefill over T tokens and
//!   single-token decode run the same code path and give identical results.
use crate::hparams::Hparams;
use engrammer_gguf::{GgmlType, GgufFile};
use engrammer_quantization::{dequant_iq4_nl, dequantize, type_bytes};
use std::fs::File;
use std::os::unix::fs::FileExt;

pub const TABLE_NAME: &str = "per_layer_token_embd.weight";
pub const SCALE_NAME: &str = "per_layer_token_embd.scale";

/// PLE hyperparameters from the `qwen4exp.ple.*` metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct PleConfig {
    pub n_gram: usize,            // 3
    pub heads_per_ngram: usize,   // 8
    pub n_heads: usize,           // (n_gram - 1) * heads_per_ngram = 16
    pub head_dim: usize,          // 128 (embedding_length_per_layer_input)
    pub eos: u32,                 // 248044
    pub multipliers: Vec<u64>,    // n_gram values
    pub head_offsets: Vec<u64>,   // n_heads values
    pub head_vocab_sizes: Vec<u64>, // n_heads values
    pub conv_kernel: usize,       // 4
    pub layers: Vec<usize>,       // [1]
}

impl PleConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let u = |k: &str| -> Result<u64, String> {
            g.meta(k).and_then(|v| v.as_u64()).ok_or_else(|| format!("missing or non-integer metadata {k}"))
        };
        let arr = |k: &str| -> Result<Vec<u64>, String> {
            let a = g
                .meta(k)
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("missing array metadata {k}"))?;
            a.iter().map(|v| v.as_u64().ok_or_else(|| format!("non-integer element in {k}"))).collect()
        };
        let n_gram = u("qwen4exp.ple.ngram_size")? as usize;
        let heads_per_ngram = u("qwen4exp.ple.heads_per_ngram")? as usize;
        if !(2..=8).contains(&n_gram) {
            return Err(format!("PLE n-gram size {n_gram} out of range"));
        }
        let n_heads = (n_gram - 1) * heads_per_ngram;
        let head_dim = u("qwen4exp.embedding_length_per_layer_input")? as usize;
        let cfg = Self {
            n_gram,
            heads_per_ngram,
            n_heads,
            head_dim,
            eos: u("qwen4exp.ple.eos_token_id")? as u32,
            multipliers: arr("qwen4exp.ple.layer_multipliers")?,
            head_offsets: arr("qwen4exp.ple.head_offsets")?,
            head_vocab_sizes: arr("qwen4exp.ple.head_vocab_sizes")?,
            conv_kernel: u("qwen4exp.ple.conv_kernel")? as usize,
            layers: arr("qwen4exp.ple.layers")?.into_iter().map(|x| x as usize).collect(),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Same checks as llama_model_qwen4exp::load_hparams: sizes, int32-safe row ranges, no overlapping heads.
    pub fn validate(&self) -> Result<(), String> {
        if self.multipliers.len() != self.n_gram {
            return Err("layer_multipliers length must equal ngram_size".into());
        }
        if self.head_offsets.len() != self.n_heads || self.head_vocab_sizes.len() != self.n_heads {
            return Err("head_offsets / head_vocab_sizes length must equal (ngram_size-1)*heads_per_ngram".into());
        }
        for h in 0..self.n_heads {
            let (o, v) = (self.head_offsets[h], self.head_vocab_sizes[h]);
            if v == 0 || o > i32::MAX as u64 || v > i32::MAX as u64 || o + v > i32::MAX as u64 {
                return Err(format!("PLE head {h} range does not fit the int32 row index"));
            }
        }
        for a in 0..self.n_heads {
            for b in a + 1..self.n_heads {
                let (oa, va) = (self.head_offsets[a], self.head_vocab_sizes[a]);
                let (ob, vb) = (self.head_offsets[b], self.head_vocab_sizes[b]);
                if oa < ob + vb && ob < oa + va {
                    return Err(format!("PLE heads {a} and {b} have overlapping row ranges"));
                }
            }
        }
        if self.conv_kernel == 0 {
            return Err("PLE conv kernel must be >= 1".into());
        }
        Ok(())
    }

    /// Rows of the table this config can address (max over heads of offset + vocab size).
    pub fn min_rows(&self) -> u64 {
        (0..self.n_heads).map(|h| self.head_offsets[h] + self.head_vocab_sizes[h]).max().unwrap_or(0)
    }

    /// Predecessors kept per sequence (n_gram - 1).
    pub fn n_prev(&self) -> usize {
        self.n_gram - 1
    }

    /// Conv dilation = n-gram size (qwen4exp build_ple uses `dil = ple_ngram_size`).
    pub fn dilation(&self) -> usize {
        self.n_gram
    }

    /// Conv history rows kept per sequence: (K-1) * dilation.
    pub fn hist_rows(&self) -> usize {
        (self.conv_kernel - 1) * self.dilation()
    }
}

/// Context of one token, as in build_inp_ple: ctx[0] = token, ctx[s] = s-th predecessor.
/// `prev` holds the predecessors of this token of the same sequence, oldest first, most recent last,
/// at most n_gram-1 entries. A missing entry (before the sequence start) or an EOS predecessor cuts the
/// context: that predecessor and all further ones read as EOS. The token's own EOS does not cut.
pub fn context(cfg: &PleConfig, token: u32, prev: &[u32]) -> Vec<u64> {
    let eos = cfg.eos as u64;
    let mut ctx = vec![eos; cfg.n_gram];
    ctx[0] = token as u64;
    let mut cut = false;
    for s in 1..cfg.n_gram {
        let t = if cut || s > prev.len() { None } else { Some(prev[prev.len() - s] as u64) };
        match t {
            Some(v) if v != eos => ctx[s] = v,
            _ => {
                cut = true;
                ctx[s] = eos;
            }
        }
    }
    ctx
}

/// The n_heads row indices of one token (head-major), given its predecessors (see `context`).
pub fn token_rows(cfg: &PleConfig, token: u32, prev: &[u32]) -> Vec<u32> {
    let ctx = context(cfg, token, prev);
    let mut rows = vec![0u32; cfg.n_heads];
    for n in 2..=cfg.n_gram {
        // n-gram order n mixes the first n context entries
        let mut mixed = ctx[0].wrapping_mul(cfg.multipliers[0]);
        for j in 1..n {
            mixed ^= ctx[j].wrapping_mul(cfg.multipliers[j]);
        }
        let base = (n - 2) * cfg.heads_per_ngram;
        for g in 0..cfg.heads_per_ngram {
            let h = base + g;
            rows[h] = (mixed % cfg.head_vocab_sizes[h] + cfg.head_offsets[h]) as u32;
        }
    }
    rows
}

/// Row indices of a token segment (T tokens, flattened T*n_heads, token-major) that follows `prev`
/// (the last <= n_gram-1 tokens already seen in this sequence, most recent last).
pub fn segment_rows(cfg: &PleConfig, prev: &[u32], tokens: &[u32]) -> Vec<u32> {
    let base = prev.len();
    let mut all = Vec::with_capacity(base + tokens.len());
    all.extend_from_slice(prev);
    all.extend_from_slice(tokens);
    let mut out = Vec::with_capacity(tokens.len() * cfg.n_heads);
    for i in 0..tokens.len() {
        let j = base + i;
        let lo = j.saturating_sub(cfg.n_prev());
        out.extend(token_rows(cfg, all[j], &all[lo..j]));
    }
    out
}

/// Reads rows of the PLE table straight from the GGUF shard with pread. Never loads the whole tensor.
pub struct PleTable {
    file: File,
    base: u64,
    row_bytes: usize,
    pub head_dim: usize,
    pub n_rows: u64,
    /// optional per-tensor scale (absent in the UD-Q4_K_XL file)
    pub scale: Option<f32>,
    /// bytes and preads issued by `gather` since the last `reset_counters`
    pub bytes_read: u64,
    pub reads: u64,
    /// (file offset, length) of every pread, when tracing is on (tests)
    pub trace: Option<Vec<(u64, usize)>>,
    /// Whole table in host memory (see `load_resident`); when Some, `gather` reads from here instead of the file.
    resident: Option<Vec<u8>>,
}

impl PleTable {
    pub fn open(g: &GgufFile, cfg: &PleConfig) -> Result<Self, String> {
        let info = g.tensors.get(TABLE_NAME).ok_or_else(|| format!("no tensor {TABLE_NAME}"))?;
        if info.ty != GgmlType::IQ4NL {
            return Err(format!("{TABLE_NAME} has type {:?}, expected IQ4_NL", info.ty));
        }
        let head_dim = info.dims[0] as usize;
        if head_dim != cfg.head_dim {
            return Err(format!("{TABLE_NAME} row length {head_dim} != {}", cfg.head_dim));
        }
        let n_rows = info.dims[1];
        if n_rows < cfg.min_rows() {
            return Err(format!("{TABLE_NAME} has {n_rows} rows, too few for the head ranges"));
        }
        let row_bytes = type_bytes(info.ty, head_dim).ok_or("type")?;
        let file = File::open(&g.paths[info.file]).map_err(|e| e.to_string())?;
        let scale = match g.tensors.get(SCALE_NAME) {
            None => None,
            Some(s) => {
                if s.ty != GgmlType::F32 || s.n_elements() != 1 {
                    return Err(format!("{SCALE_NAME} must be a single F32 value"));
                }
                let sf = File::open(&g.paths[s.file]).map_err(|e| e.to_string())?;
                let mut b = [0u8; 4];
                sf.read_exact_at(&mut b, s.file_offset).map_err(|e| e.to_string())?;
                Some(f32::from_le_bytes(b))
            }
        };
        Ok(Self {
            file,
            base: info.file_offset,
            row_bytes,
            head_dim,
            n_rows,
            scale,
            bytes_read: 0,
            reads: 0,
            trace: None,
            resident: None,
        })
    }

    /// Reads the whole table into host memory once (sequential, in 64 MiB pieces). Serving needs this: every token
    /// gathers `n_heads` rows from rows never read before, and on a rotational disk each cold 72-byte pread costs about
    /// 10 ms, so the per-token gather dominated prefill and decode. The bytes are identical, so outputs do not change.
    pub fn load_resident(&mut self) -> Result<(), String> {
        if self.resident.is_some() {
            return Ok(());
        }
        let total = self.n_rows as usize * self.row_bytes;
        let mut buf = vec![0u8; total];
        const PIECE: usize = 64 << 20;
        let mut done = 0usize;
        while done < total {
            let n = PIECE.min(total - done);
            self.file
                .read_exact_at(&mut buf[done..done + n], self.base + done as u64)
                .map_err(|e| e.to_string())?;
            done += n;
        }
        self.resident = Some(buf);
        Ok(())
    }

    pub fn is_resident(&self) -> bool {
        self.resident.is_some()
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn reset_counters(&mut self) {
        self.bytes_read = 0;
        self.reads = 0;
        if let Some(t) = self.trace.as_mut() {
            t.clear();
        }
    }

    /// Gathers rows (any number) and returns rows.len() * head_dim f32 values, row i at [i*head_dim, ...).
    /// Exactly one pread of `row_bytes` per row.
    pub fn gather(&mut self, rows: &[u32]) -> Result<Vec<f32>, String> {
        let mut out = vec![0f32; rows.len() * self.head_dim];
        let mut buf = vec![0u8; self.row_bytes];
        for (i, &r) in rows.iter().enumerate() {
            let r = r as u64;
            if r >= self.n_rows {
                return Err(format!("row {r} out of range ({} rows)", self.n_rows));
            }
            let off = self.base + r * self.row_bytes as u64;
            let src: &[u8] = match &self.resident {
                Some(mem) => {
                    let a = r as usize * self.row_bytes;
                    &mem[a..a + self.row_bytes]
                }
                None => {
                    self.file.read_exact_at(&mut buf, off).map_err(|e| e.to_string())?;
                    &buf
                }
            };
            self.bytes_read += self.row_bytes as u64;
            self.reads += 1;
            if let Some(t) = self.trace.as_mut() {
                t.push((off, self.row_bytes));
            }
            let dst = &mut out[i * self.head_dim..(i + 1) * self.head_dim];
            dequant_iq4_nl(src, dst);
            if let Some(s) = self.scale {
                for v in dst.iter_mut() {
                    *v *= s;
                }
            }
        }
        Ok(out)
    }
}

/// Per-sequence PLE state: conv history of the layer's conv input and the last predecessor tokens.
/// Owned by the caller; clone it to fork a sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct PleState {
    /// (K-1)*dilation rows of hc_dim values, oldest first. Zero at sequence start (no memory = zeros).
    pub conv_hist: Vec<f32>,
    /// last min(n_gram-1) token ids of the sequence, most recent last.
    pub prev: Vec<u32>,
}

/// Layer-1 PLE block weights, dequantized to f32 (BF16/F16 -> f32 is exact).
#[derive(Debug, Clone)]
pub struct PleLayer {
    pub n_embd: usize,
    pub hc: usize,
    pub eps: f32,
    pub kernel: usize,
    pub dilation: usize,
    /// ple_key [n_embd -> hc*n_embd]: row r at key[r*n_embd..]
    pub key: Vec<f32>,
    /// ple_value [n_embd -> n_embd]
    pub value: Vec<f32>,
    /// per-stream norm weights, [hc*n_embd], stream s at [s*n_embd..]
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// depthwise conv weights, channel c tap k at conv[c*kernel + k]
    pub conv: Vec<f32>,
}

impl PleLayer {
    pub fn hc_dim(&self) -> usize {
        self.hc * self.n_embd
    }

    pub fn new_state(&self, hist_rows: usize) -> PleState {
        PleState { conv_hist: vec![0f32; hist_rows * self.hc_dim()], prev: Vec::new() }
    }

    /// The layer block on a segment of T tokens, in place on `hidden` (T x hc_dim, token-major, stream-major
    /// inside a token). `emb` is T x n_embd (the gathered rows, flattened per token).
    /// Updates `conv_hist` to the last (kernel-1)*dilation conv-input rows.
    pub fn apply(&self, conv_hist: &mut Vec<f32>, emb: &[f32], hidden: &mut [f32]) {
        let ne = self.n_embd;
        let hc = self.hc;
        let hd = self.hc_dim();
        let t_n = emb.len() / ne;
        assert_eq!(emb.len(), t_n * ne, "emb length");
        assert_eq!(hidden.len(), t_n * hd, "hidden length");
        let hist_rows = (self.kernel - 1) * self.dilation;
        assert_eq!(conv_hist.len(), hist_rows * hd, "conv history length");
        let inv_sqrt = 1.0f32 / (ne as f32).sqrt();

        // pass 1 per token: key/value/query, gate, gated value; conv input appended after the history
        let mut ext: Vec<f32> = Vec::with_capacity((hist_rows + t_n) * hd);
        ext.extend_from_slice(conv_hist);
        let mut gated_all = vec![0f32; t_n * hd];
        for t in 0..t_n {
            let e = &emb[t * ne..(t + 1) * ne];
            let key = matvec(&self.key, hd, ne, e);
            let value = matvec(&self.value, ne, ne, e);
            let key_n = rms_grouped(&key, &self.norm_key, ne, hc, self.eps);
            let q = &hidden[t * hd..(t + 1) * hd];
            let q_n = rms_grouped(q, &self.norm_query, ne, hc, self.eps);

            // per-stream dot product, scaled, signed sqrt, sigmoid
            let mut gate = vec![0f32; hc];
            for s in 0..hc {
                let mut dot = 0f32;
                for d in 0..ne {
                    dot += key_n[s * ne + d] * q_n[s * ne + d];
                }
                let sc = dot * inv_sqrt;
                let mag = sc.abs().max(1e-6f32).sqrt();
                let sgn = if sc > 0.0 { 1.0 } else if sc < 0.0 { -1.0 } else { 0.0 };
                gate[s] = sigmoid(sgn * mag);
            }

            let gated = &mut gated_all[t * hd..(t + 1) * hd];
            for s in 0..hc {
                for d in 0..ne {
                    gated[s * ne + d] = value[d] * gate[s];
                }
            }
            let conv_in = rms_grouped(gated, &self.norm_conv, ne, hc, self.eps);
            ext.extend_from_slice(&conv_in);
        }

        // pass 2: depthwise causal conv over history + segment, dilated; SiLU; residual add
        // out[t, c] = sum_k w[c,k] * x[t + k*dil] in ext coordinates (ext row hist_rows + t is the current token)
        for t in 0..t_n {
            for c in 0..hd {
                let mut acc = 0f32;
                for k in 0..self.kernel {
                    acc += self.conv[c * self.kernel + k] * ext[(t + k * self.dilation) * hd + c];
                }
                let h = &mut hidden[t * hd + c];
                *h = *h + (gated_all[t * hd + c] + silu(acc));
            }
        }

        // keep the last hist_rows rows of the conv input (ext has hist_rows + t_n rows)
        conv_hist.clear();
        conv_hist.extend_from_slice(&ext[t_n * hd..]);
    }
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; rows];
    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let mut acc = 0f32;
        for k in 0..cols {
            acc += wr[k] * x[k];
        }
        y[r] = acc;
    }
    y
}

/// RMS norm per stream (stream = n consecutive values), times the per-stream weight.
fn rms_grouped(x: &[f32], w: &[f32], n: usize, hc: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; hc * n];
    for s in 0..hc {
        let xs = &x[s * n..(s + 1) * n];
        let mut ss = 0f32;
        for v in xs {
            ss += v * v;
        }
        let scale = 1.0f32 / (ss / n as f32 + eps).sqrt();
        for d in 0..n {
            out[s * n + d] = xs[d] * scale * w[s * n + d];
        }
    }
    out
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The whole PLE path of layer 1: table gather, then the layer block.
pub struct Ple {
    pub cfg: PleConfig,
    pub table: PleTable,
    pub layer: PleLayer,
}

impl Ple {
    /// Reads the PLE metadata, opens the table (no bulk read) and dequantizes the layer-1 block weights.
    pub fn open(g: &mut GgufFile, hp: &Hparams) -> Result<Self, String> {
        let cfg = PleConfig::from_gguf(g)?;
        if cfg.layers != [1] {
            return Err(format!("this module implements PLE for layer 1 only, file has {:?}", cfg.layers));
        }
        let table = PleTable::open(g, &cfg)?;
        let il = cfg.layers[0];
        let hc = hp.hc_count;
        let ne = hp.n_embd;
        let hd = hc * ne;
        let load = |g: &mut GgufFile, name: String, n: usize| -> Result<Vec<f32>, String> {
            let info = g.tensors.get(&name).cloned().ok_or_else(|| format!("no tensor {name}"))?;
            if info.n_elements() as usize != n {
                return Err(format!("{name} has {} elements, expected {n}", info.n_elements()));
            }
            let bytes = g.read_tensor_bytes(&name).map_err(|e| e.to_string())?;
            dequantize(info.ty, &bytes, n).ok_or_else(|| format!("unsupported type {:?} for {name}", info.ty))
        };
        let layer = PleLayer {
            n_embd: ne,
            hc,
            eps: hp.rms_eps,
            kernel: cfg.conv_kernel,
            dilation: cfg.dilation(),
            key: load(g, format!("blk.{il}.ple_key.weight"), hd * ne)?,
            value: load(g, format!("blk.{il}.ple_value.weight"), ne * ne)?,
            norm_key: load(g, format!("blk.{il}.ple_norm_key.weight"), hd)?,
            norm_query: load(g, format!("blk.{il}.ple_norm_query.weight"), hd)?,
            norm_conv: load(g, format!("blk.{il}.ple_norm_conv.weight"), hd)?,
            conv: load(g, format!("blk.{il}.ple_conv1d.weight"), cfg.conv_kernel * hd)?,
        };
        Ok(Self { cfg, table, layer })
    }

    pub fn new_state(&self) -> PleState {
        self.layer.new_state(self.cfg.hist_rows())
    }

    /// Runs the PLE block for a segment of tokens of one sequence (T >= 1), in place on `hidden`
    /// (T x hc_dim). Prefill passes all prompt tokens; decode passes one token with the same state.
    pub fn forward(&mut self, st: &mut PleState, tokens: &[u32], hidden: &mut [f32]) -> Result<(), String> {
        let rows = segment_rows(&self.cfg, &st.prev, tokens);
        let emb = self.table.gather(&rows)?;
        self.layer.apply(&mut st.conv_hist, &emb, hidden);
        let mut all = st.prev.clone();
        all.extend_from_slice(tokens);
        let keep = all.len().saturating_sub(self.cfg.n_prev());
        st.prev = all[keep..].to_vec();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    const GGUF_DIR_DEFAULT: &str = "/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL";

    fn model_paths() -> Vec<std::path::PathBuf> {
        let dir = std::env::var("ENGRAMMER_GGUF_DIR").unwrap_or_else(|_| GGUF_DIR_DEFAULT.to_string());
        vec![
            format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf").into(),
            format!("{dir}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf").into(),
        ]
    }

    /// Small hand-checkable config: n_gram 3, 2 heads per n-gram, EOS = 2, multipliers 3, 5, 7.
    fn small_cfg() -> PleConfig {
        PleConfig {
            n_gram: 3,
            heads_per_ngram: 2,
            n_heads: 4,
            head_dim: 4,
            eos: 2,
            multipliers: vec![3, 5, 7],
            head_offsets: vec![100, 2000, 200, 5000],
            head_vocab_sizes: vec![7, 1000, 10, 1000],
            conv_kernel: 4,
            layers: vec![1],
        }
    }

    #[test]
    fn index_hand_computed_sequence_start() {
        // no predecessors: ctx = [10, EOS, EOS]; mix2 = 30 ^ 10 = 20, mix3 = 20 ^ 14 = 26
        let cfg = small_cfg();
        assert_eq!(token_rows(&cfg, 10, &[]), vec![106, 2020, 206, 5026]);
    }

    #[test]
    fn index_hand_computed_two_predecessors() {
        // prev = [5, 7]: ctx = [10, 7, 5]; mix2 = 30 ^ 35 = 61, mix3 = 61 ^ 35 = 30
        let cfg = small_cfg();
        assert_eq!(token_rows(&cfg, 10, &[5, 7]), vec![105, 2061, 200, 5030]);
    }

    #[test]
    fn index_eos_in_window_cuts_older_predecessors() {
        let cfg = small_cfg();
        // prev = [2, 7]: ctx = [10, 7, EOS]; mix2 = 61, mix3 = 61 ^ 14 = 51
        assert_eq!(token_rows(&cfg, 10, &[2, 7]), vec![105, 2061, 201, 5051]);
        // prev = [7, 2]: the most recent predecessor is EOS, so everything after it is EOS: ctx = [10, EOS, EOS]
        assert_eq!(token_rows(&cfg, 10, &[7, 2]), token_rows(&cfg, 10, &[]));
    }

    #[test]
    fn index_own_eos_does_not_cut() {
        // token = EOS(2), prev = [7]: ctx = [2, 7, EOS]; mix2 = 6 ^ 35 = 37, mix3 = 37 ^ 14 = 43
        let cfg = small_cfg();
        assert_eq!(token_rows(&cfg, 2, &[7]), vec![102, 2037, 203, 5043]);
    }

    #[test]
    fn index_segment_matches_stepwise() {
        let cfg = small_cfg();
        // tokens [10, 5, 7] from an empty sequence
        let rows = segment_rows(&cfg, &[], &[10, 5, 7]);
        assert_eq!(rows.len(), 3 * cfg.n_heads);
        assert_eq!(&rows[0..4], &[106, 2020, 206, 5026]);
        assert_eq!(&rows[4..8], &[105, 2061, 201, 5051]);
        assert_eq!(&rows[8..12], &[105, 2012, 204, 5074]);
        // the same segment split across calls, with the state's predecessors carried over
        let a = segment_rows(&cfg, &[], &[10, 5]);
        let b = segment_rows(&cfg, &[10, 5], &[7]);
        assert_eq!([a, b].concat(), rows);
    }

    #[test]
    fn index_rows_inside_head_ranges() {
        let cfg = small_cfg();
        for tok in 0..50u32 {
            let rows = token_rows(&cfg, tok, &[tok + 1, tok + 2]);
            for h in 0..cfg.n_heads {
                let lo = cfg.head_offsets[h] as u32;
                let hi = (cfg.head_offsets[h] + cfg.head_vocab_sizes[h]) as u32;
                assert!(rows[h] >= lo && rows[h] < hi, "head {h} row {} outside [{lo},{hi})", rows[h]);
            }
        }
    }

    /// Synthetic layer: n_embd 8, 2 streams (hc_dim 16), kernel 4, dilation 3 (history 9 rows).
    fn synthetic_layer() -> PleLayer {
        let (ne, hc, k, dil) = (8usize, 2usize, 4usize, 3usize);
        let hd = ne * hc;
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let mut v = |n: usize, s: f32| (0..n).map(|_| rnd() * s).collect::<Vec<f32>>();
        PleLayer {
            n_embd: ne,
            hc,
            eps: 1e-6,
            kernel: k,
            dilation: dil,
            key: v(hd * ne, 2.0),
            value: v(ne * ne, 2.0),
            norm_key: v(hd, 1.0).into_iter().map(|x| x + 1.0).collect(),
            norm_query: v(hd, 1.0).into_iter().map(|x| x + 1.0).collect(),
            norm_conv: v(hd, 1.0).into_iter().map(|x| x + 1.0).collect(),
            conv: v(k * hd, 1.0),
        }
    }

    #[test]
    fn block_prefill_equals_sequential_decode() {
        let layer = synthetic_layer();
        let (ne, hd, t_n) = (layer.n_embd, layer.hc_dim(), 7usize);
        let emb: Vec<f32> = (0..t_n * ne).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
        let h0: Vec<f32> = (0..t_n * hd).map(|i| ((i * 53 % 97) as f32 - 48.0) / 30.0).collect();
        let hist_rows = (layer.kernel - 1) * layer.dilation;

        // one shot
        let mut hist_a = vec![0f32; hist_rows * hd];
        let mut ha = h0.clone();
        layer.apply(&mut hist_a, &emb, &mut ha);

        // token by token with one state
        let mut hist_b = vec![0f32; hist_rows * hd];
        let mut hb = h0.clone();
        for t in 0..t_n {
            layer.apply(&mut hist_b, &emb[t * ne..(t + 1) * ne], &mut hb[t * hd..(t + 1) * hd]);
        }
        assert_eq!(ha, hb, "prefill output differs from sequential decode");
        assert_eq!(hist_a, hist_b, "conv history differs");

        // split prefill (3 + 4)
        let mut hist_c = vec![0f32; hist_rows * hd];
        let mut hc_out = h0.clone();
        layer.apply(&mut hist_c, &emb[..3 * ne], &mut hc_out[..3 * hd]);
        layer.apply(&mut hist_c, &emb[3 * ne..], &mut hc_out[3 * hd..]);
        assert_eq!(ha, hc_out, "split prefill differs");
        assert_eq!(hist_a, hist_c);
    }

    #[test]
    fn block_is_causal_and_history_is_per_sequence() {
        let layer = synthetic_layer();
        let (ne, hd, t_n) = (layer.n_embd, layer.hc_dim(), 7usize);
        let hist_rows = (layer.kernel - 1) * layer.dilation;
        let emb: Vec<f32> = (0..t_n * ne).map(|i| ((i * 29 % 61) as f32 - 30.0) / 10.0).collect();
        let h0: Vec<f32> = (0..t_n * hd).map(|i| (i % 13) as f32 / 7.0).collect();

        let mut hist = vec![0f32; hist_rows * hd];
        let mut base = h0.clone();
        layer.apply(&mut hist, &emb, &mut base);

        // changing token 5's embedding must not change tokens 0..5
        let mut emb2 = emb.clone();
        emb2[5 * ne] += 1.0;
        let mut hist2 = vec![0f32; hist_rows * hd];
        let mut out2 = h0.clone();
        layer.apply(&mut hist2, &emb2, &mut out2);
        assert_eq!(&base[..5 * hd], &out2[..5 * hd]);
        assert_ne!(&base[5 * hd..6 * hd], &out2[5 * hd..6 * hd]);
    }

    #[test]
    fn state_clone_forks_independently() {
        let layer = synthetic_layer();
        let st = layer.new_state(3 * 3);
        let mut a = st.clone();
        a.prev.push(9);
        assert!(st.prev.is_empty());
        assert_eq!(st.conv_hist.len(), 9 * layer.hc_dim());
    }

    // ---- real file (ignored: needs the 35 GB model; run with --ignored --nocapture, ideally --release) ----

    fn real_ple() -> (GgufFile, Hparams, PleConfig) {
        let mut g = GgufFile::open(&model_paths()).expect("open GGUF");
        let hp = Hparams::from_gguf(&g).expect("hparams");
        let cfg = PleConfig::from_gguf(&g).expect("ple config");
        let _ = &mut g;
        (g, hp, cfg)
    }

    #[test]
    #[ignore]
    fn real_config_matches_spec() {
        let (_g, hp, cfg) = real_ple();
        eprintln!("ple config: {cfg:?}");
        assert_eq!(hp.hc_count, 4);
        assert_eq!(cfg.n_heads, 16);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.n_gram, 3);
        assert_eq!(cfg.heads_per_ngram, 8);
        assert_eq!(cfg.eos, 248044);
        assert_eq!(cfg.conv_kernel, 4);
        assert_eq!(cfg.dilation(), 3);
        assert_eq!(cfg.hist_rows(), 9);
        assert_eq!(cfg.layers, vec![1]);
    }

    #[test]
    #[ignore]
    fn real_gather_reads_exact_byte_ranges() {
        let (g, _hp, cfg) = real_ple();
        let mut table = PleTable::open(&g, &cfg).expect("table");
        assert_eq!(table.row_bytes(), 72);
        assert_eq!(table.n_rows, 160003584);
        table.trace = Some(Vec::new());
        table.reset_counters();
        let rows = segment_rows(&cfg, &[], &[1234]);
        let out = table.gather(&rows).expect("gather");
        assert_eq!(out.len(), 16 * 128);
        assert_eq!(table.reads, 16);
        assert_eq!(table.bytes_read, 16 * 72, "1 token = 16 rows x 72 bytes = 1152 bytes");
        let tr = table.trace.clone().unwrap();
        assert_eq!(tr.len(), 16);
        for (i, &(off, len)) in tr.iter().enumerate() {
            assert_eq!(len, 72);
            assert_eq!(off, table.base + rows[i] as u64 * 72, "pread {i} at the wrong offset");
        }
        // every value of every gathered row is finite
        assert!(out.iter().all(|v| v.is_finite()));
        eprintln!("1 token: rows {:?} bytes {} preads {}", rows, table.bytes_read, table.reads);
    }

    #[test]
    #[ignore]
    fn real_gather_timing_and_bytes() {
        let (g, _hp, cfg) = real_ple();
        let mut table = PleTable::open(&g, &cfg).expect("table");
        // deterministic pseudo-random token ids over the vocabulary
        let mut s = 12345u64;
        let mut tok = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) % 248320) as u32
        };
        // warm-up
        let _ = table.gather(&segment_rows(&cfg, &[], &[tok()])).unwrap();

        // 1 token, repeated
        let n1 = 200;
        table.reset_counters();
        let t0 = Instant::now();
        for _ in 0..n1 {
            let t = tok();
            let _ = table.gather(&segment_rows(&cfg, &[], &[t])).unwrap();
        }
        let dt1 = t0.elapsed().as_secs_f64();
        assert_eq!(table.bytes_read, n1 * 1152);
        // same tokens again: warm page cache
        let mut s2 = 12345u64;
        let t0 = Instant::now();
        for _ in 0..n1 {
            s2 = s2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let t = ((s2 >> 33) % 248320) as u32;
            let _ = table.gather(&segment_rows(&cfg, &[], &[t])).unwrap();
        }
        eprintln!("gather 1 token, warm re-read: {:.1} us per token", t0.elapsed().as_secs_f64() * 1e6 / n1 as f64);
        eprintln!(
            "gather 1 token: {:.1} us per token over {n1} tokens, {} bytes per token, {} preads per token",
            dt1 * 1e6 / n1 as f64,
            1152,
            16
        );

        // 512 tokens in one call
        let toks: Vec<u32> = (0..512).map(|_| tok()).collect();
        table.reset_counters();
        let t0 = Instant::now();
        let rows = segment_rows(&cfg, &[], &toks);
        let out = table.gather(&rows).unwrap();
        let dt512 = t0.elapsed().as_secs_f64();
        assert_eq!(out.len(), 512 * 2048);
        assert_eq!(table.bytes_read, 512 * 1152);
        eprintln!(
            "gather 512 tokens: {:.2} ms total ({:.1} us per token), {} bytes total, {} preads",
            dt512 * 1e3,
            dt512 * 1e6 / 512.0,
            table.bytes_read,
            table.reads
        );

        // the same rows again: the page cache is warm, so this separates storage latency from the gather itself
        table.reset_counters();
        let t0 = Instant::now();
        let again = table.gather(&rows).unwrap();
        let dt_warm = t0.elapsed().as_secs_f64();
        assert_eq!(again, out);
        eprintln!("gather 512 tokens, warm re-read: {:.2} ms total ({:.1} us per token)", dt_warm * 1e3, dt_warm * 1e6 / 512.0);
    }

    #[test]
    #[ignore]
    fn real_gather_matches_ggml_rows() {
        // needs REFPLE=<path to the refple binary built from tests/reference/refple.cpp>
        let refple = match std::env::var("REFPLE") {
            Ok(p) => p,
            Err(_) => {
                eprintln!("REFPLE not set, skipping ggml cross-check");
                return;
            }
        };
        let (g, _hp, cfg) = real_ple();
        let mut table = PleTable::open(&g, &cfg).expect("table");
        let mut s = 777u64;
        let toks: Vec<u32> = (0..64)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) % 248320) as u32
            })
            .collect();
        let rows = segment_rows(&cfg, &[], &toks);
        let ours = table.gather(&rows).unwrap();

        // unique rows, their raw bytes, and the index of each requested row into that set
        let mut uniq: Vec<u32> = rows.clone();
        uniq.sort();
        uniq.dedup();
        let pos: Vec<i32> = rows.iter().map(|r| uniq.binary_search(r).unwrap() as i32).collect();
        let mut raw = Vec::with_capacity(uniq.len() * 72);
        let mut buf = vec![0u8; 72];
        for &r in &uniq {
            table.file.read_exact_at(&mut buf, table.base + r as u64 * 72).unwrap();
            raw.extend_from_slice(&buf);
        }
        let dir = std::env::temp_dir().join(format!("refple-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (fr, fi, fo) = (dir.join("raw.bin"), dir.join("idx.bin"), dir.join("out.f32"));
        std::fs::write(&fr, &raw).unwrap();
        std::fs::write(&fi, pos.iter().flat_map(|p| p.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let st = std::process::Command::new(&refple)
            .arg(&fr)
            .arg(uniq.len().to_string())
            .arg(&fi)
            .arg(&fo)
            .status()
            .expect("run refple");
        assert!(st.success());
        let gg: Vec<f32> = std::fs::read(&fo)
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(gg.len(), ours.len());
        let max_diff = gg.iter().zip(&ours).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("ggml get_rows vs Rust gather: {} values, max |diff| = {max_diff:e}", gg.len());
        assert_eq!(max_diff, 0.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore]
    fn real_forward_prefill_equals_decode() {
        let mut g = GgufFile::open(&model_paths()).expect("open GGUF");
        let hp = Hparams::from_gguf(&g).unwrap();
        let mut ple = Ple::open(&mut g, &hp).expect("ple open");
        let hd = ple.layer.hc_dim();
        let toks = [248044u32, 5, 77, 1234, 9, 9, 9];
        let h0: Vec<f32> = (0..toks.len() * hd).map(|i| ((i * 31 % 113) as f32 - 56.0) / 40.0).collect();

        let mut st_a = ple.new_state();
        let mut ha = h0.clone();
        ple.forward(&mut st_a, &toks, &mut ha).unwrap();

        let mut st_b = ple.new_state();
        let mut hb = h0.clone();
        for t in 0..toks.len() {
            ple.forward(&mut st_b, &toks[t..t + 1], &mut hb[t * hd..(t + 1) * hd]).unwrap();
        }
        assert_eq!(ha, hb);
        assert_eq!(st_a, st_b);
        assert!(ha.iter().all(|v| v.is_finite()));
        eprintln!("real layer-1 block: prefill(7) == 7 x decode, bitwise");
    }
}
