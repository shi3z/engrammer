//! Full Qwen4-35B-A3B forward pass, assembled from the module files.
//!
//! Layout: the residual is `res[t * hc_dim + s * n_embd + c]` (token-major, stream-major inside a token), the
//! same order as the llama.cpp tensor [n_embd, hc, T] read back as bytes.
//!
//! Per layer (qwen4exp.cpp, layer loop):
//!   [PLE block before layer 1]  -> hc_mix(attn) -> attention or linear attention -> hc_combine
//!   -> hc_mix(ffn) -> MoE (routed + shared) -> hc_combine
//! The final head is hc_head (output_hc_*) followed by output.weight. No cvec is applied (identity).

use crate::full_attention::{FullAttention, FullAttnConfig, KvError, PagePool, PageTable};
use crate::hparams::Hparams;
use crate::hyperconnection::{hc_combine, hc_head, hc_init, hc_mix, HcConfig};
use crate::linear_attention::{self as la, LinearDims, LinearParams, LinearState};
use crate::moe::moe_forward_batch;
use crate::ple::{Ple, PleState};
use crate::weights::Weights;
use engrammer_gguf::GgufFile;

pub enum Block {
    Linear(LinearParams),
    Full { attn: FullAttention, kv_layer: usize },
}

/// Per-sequence state: KV page table, linear-attention states, PLE history. Never shared between sequences
/// except through explicit forks (copy-on-write is handled by PageTable::fork).
pub struct Session {
    pub table: PageTable,
    pub lin: Vec<Option<LinearState>>,
    pub ple: PleState,
    pub pos: usize,
}

pub struct Qwen4 {
    pub hp: Hparams,
    pub hc: HcConfig,
    pub w: Weights,
    pub ple: Ple,
    pub blocks: Vec<Block>,
    pub lin_dims: LinearDims,
    pub pool: PagePool,
    pub page_size: usize,
}

/// Captured intermediate tensors (only when requested): residual after each layer, shape [T, hc_dim].
pub struct Trace {
    pub layers: Vec<Vec<f32>>,
    pub hc_init: Vec<f32>,
}

impl Qwen4 {
    /// Opens the two shards. `pool_pages` fixes the GPU-independent KV page pool capacity (host memory here).
    pub fn open(paths: &[std::path::PathBuf], page_size: usize, pool_pages: usize) -> Result<Self, String> {
        let mut g = GgufFile::open(paths).map_err(|e| format!("{e}"))?;
        let hp = Hparams::from_gguf(&g)?;
        let ple = Ple::open(&mut g, &hp)?;
        let ratios = crate::full_attention::compress_ratios(&g)?;
        let mut w = Weights::new(g);
        let mut blocks = Vec::with_capacity(hp.n_layer);
        let mut kv_layer = 0usize;
        for il in 0..hp.n_layer {
            if hp.recurrent[il] {
                blocks.push(Block::Linear(LinearParams::load(&mut w, il)?));
            } else {
                // the compress ratio of a layer is its indexer pool size (4 on layers 3, 7, ..., 0 elsewhere)
                let kp = ratios[il];
                let attn = FullAttention::load(&mut w, &hp, il, kp, kv_layer)?;
                blocks.push(Block::Full { attn, kv_layer });
                kv_layer += 1;
            }
        }
        let n_full = kv_layer;
        let kp0 = ratios.iter().copied().find(|&r| r > 0).unwrap_or(0);
        let kvcfg = FullAttention::kv_config(&FullAttnConfig::from_hparams(&hp, kp0), page_size, n_full)
            .map_err(|e| format!("{e}"))?;
        Ok(Self {
            hc: HcConfig::from_hparams(&hp),
            lin_dims: LinearDims::from_hparams(&hp),
            pool: PagePool::new(kvcfg, pool_pages),
            page_size,
            hp,
            w,
            ple,
            blocks,
        })
    }

    pub fn new_session(&self) -> Result<Session, String> {
        let table = PageTable::new(self.page_size).map_err(|e| format!("{e}"))?;
        let lin = (0..self.hp.n_layer)
            .map(|il| if self.hp.recurrent[il] { Some(LinearState::zeros(&self.lin_dims)) } else { None })
            .collect();
        Ok(Session { table, lin, ple: self.ple.new_state(), pos: 0 })
    }

    /// Runs `tokens` (prefill when more than one, decode when one) through all layers, updating `sess`.
    /// Returns the logits of the last token. `trace` collects the residual after every layer when Some.
    pub fn forward(&mut self, sess: &mut Session, tokens: &[u32], mut trace: Option<&mut Trace>) -> Result<Vec<f32>, String> {
        let t = tokens.len();
        let ne = self.hp.n_embd;
        let hcd = self.hc.dim();
        // embedding rows, then the hc copies (hc_init)
        let mut res = vec![0.0f32; t * hcd];
        for (i, &tok) in tokens.iter().enumerate() {
            let e = self.w.row("token_embd.weight", tok as usize)?;
            let h = hc_init(&self.hc, &e)?;
            res[i * hcd..(i + 1) * hcd].copy_from_slice(&h);
        }
        if let Some(tr) = trace.as_deref_mut() {
            tr.hc_init = res.clone();
        }
        for il in 0..self.hp.n_layer {
            if il == 1 {
                self.ple.forward(&mut sess.ple, tokens, &mut res)?;
            }
            // attention or linear attention block
            let prefix = format!("blk.{il}.hc_attn");
            let (mixed, inject) = self.mix_all(&prefix, &res, t)?;
            let block_out = match &self.blocks[il] {
                Block::Linear(p) => {
                    let st = sess.lin[il].as_mut().expect("linear state");
                    la::prefill(&mut self.w, il, &self.lin_dims, p, st, &mixed)?
                }
                Block::Full { attn, .. } => attn
                    .forward(&mut self.pool, &mut sess.table, sess.pos, &mixed)
                    .map_err(|e: KvError| format!("{e}"))?,
            };
            res = self.combine_all(&res, &block_out, &inject, t)?;

            // MoE block
            let prefix = format!("blk.{il}.hc_ffn");
            let (mixed, inject) = self.mix_all(&prefix, &res, t)?;
            let moe = moe_forward_batch(&mut self.w, &self.hp, il, &mixed)?;
            res = self.combine_all(&res, &moe.out, &inject, t)?;

            if let Some(tr) = trace.as_deref_mut() {
                tr.layers.push(res.clone());
            }
            debug_assert_eq!(res.len(), t * hcd);
        }
        // head: hc mix without inject, then the output projection of the last token
        let last = &res[(t - 1) * hcd..t * hcd];
        let head = hc_head(&self.hc, &mut self.w, last)?;
        debug_assert_eq!(head.len(), ne);
        let logits = self.w.matvec("output.weight", &head)?;
        sess.pos += t;
        Ok(logits)
    }

    fn mix_all(&mut self, prefix: &str, res: &[f32], t: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        let hcd = self.hc.dim();
        let ne = self.hp.n_embd;
        let hc = self.hp.hc_count;
        let mut mixed = Vec::with_capacity(t * ne);
        let mut inject = Vec::with_capacity(t * hc);
        for i in 0..t {
            let m = hc_mix(&self.hc, &mut self.w, prefix, &res[i * hcd..(i + 1) * hcd])?;
            mixed.extend_from_slice(&m.mixed);
            inject.extend_from_slice(&m.inject);
        }
        Ok((mixed, inject))
    }

    fn combine_all(&self, res: &[f32], block: &[f32], inject: &[f32], t: usize) -> Result<Vec<f32>, String> {
        let hcd = self.hc.dim();
        let ne = self.hp.n_embd;
        let hc = self.hp.hc_count;
        let mut out = Vec::with_capacity(t * hcd);
        for i in 0..t {
            let c = hc_combine(
                &self.hc,
                &res[i * hcd..(i + 1) * hcd],
                &block[i * ne..(i + 1) * ne],
                &inject[i * hc..(i + 1) * hc],
            )?;
            out.extend_from_slice(&c);
        }
        Ok(out)
    }
}
