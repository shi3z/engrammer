//! Analytic device-memory model of the engine (no GPU calls). Every formula mirrors one allocation in `forward.rs`,
//! `forward_b.rs`, `fullattn.rs`, `fullattn_b.rs`, `linattn.rs`, `linattn_b.rs`, `moe.rs`, `moe_b.rs`, `hc.rs`, `ple.rs`,
//! `sample.rs` and `expert_cache.rs`. `examples/mem_breakdown.rs` measures the same classes with cuMemGetInfo and prints
//! both, so a formula that disagrees with the measurement is visible there.
//!
//! A "fixed" byte is paid once per process; a "per sequence" byte is paid by every admitted sequence; a "per row"
//! byte of the batched step scales with B (the batch rows of the step's scratch).

pub const MIB: usize = 1 << 20;

/// Shapes of the linear-attention block (linattn.rs / linattn_b.rs constants).
pub const N_V: usize = 32;
pub const HEAD_DIM: usize = 128;
pub const CONV_CH: usize = 8192;
pub const CONV_HIST: usize = 3;
pub const QKVZ_ROWS: usize = 12288;
pub const BA_ROWS: usize = 64;
pub const VALUE_DIM: usize = 4096;
/// Top-k of `sample::sample` (sample.rs TOPK).
pub const TOPK: usize = 64;
/// Routed experts per layer and experts per token (moe.rs / moe_b.rs).
pub const N_EXPERT: usize = 256;
pub const N_USED: usize = 8;

/// The model dimensions the formulas need (Qwen4-35B-A3B values in `Shape::qwen4_35b_a3b`).
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub n_layer: usize,
    /// Linear-attention layers (recurrent and conv state per sequence).
    pub n_linear: usize,
    /// Full-attention layers (KV pages).
    pub n_full: usize,
    pub n_embd: usize,
    /// Residual streams of the hyper-connection (hc) and the low rank of its mix.
    pub hc: usize,
    pub hc_low_rank: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub idx_n_head: usize,
    pub idx_dim: usize,
    pub n_ff: usize,
    pub n_ff_shexp: usize,
    pub vocab: usize,
}

impl Shape {
    pub fn qwen4_35b_a3b() -> Self {
        Self { n_layer: 40, n_linear: 30, n_full: 10, n_embd: 2048, hc: 4, hc_low_rank: 256, n_head: 16, n_head_kv: 2,
               head_dim: 256, idx_n_head: 4, idx_dim: 128, n_ff: 512, n_ff_shexp: 512, vocab: 248320 }
    }
    /// Width of the hyper-connection residual, hc * n_embd.
    pub fn hc_dim(&self) -> usize {
        self.hc * self.n_embd
    }
}

// ---- per sequence -------------------------------------------------------------------------------------------------

/// Recurrent state of one linear layer: f32 [32][128][128].
pub fn linear_recurrent_bytes() -> usize {
    N_V * HEAD_DIM * HEAD_DIM * 4
}

/// Conv state of one linear layer: f32 [8192][3] (98304 B = 96 KiB).
pub fn linear_conv_bytes() -> usize {
    CONV_CH * CONV_HIST * 4
}

/// Linear-attention state of one sequence over all linear layers.
pub fn linear_state_per_seq(sh: &Shape) -> usize {
    sh.n_linear * (linear_recurrent_bytes() + linear_conv_bytes())
}

/// Bytes of one KV page: all full-attention layers, `page_size` positions, f32 K and V and indexer keys.
pub fn kv_page_bytes(sh: &Shape, page_size: usize) -> usize {
    4 * sh.n_full * page_size * (2 * sh.n_head_kv * sh.head_dim + 2 * sh.idx_dim)
}

/// KV bytes of a sequence holding `tokens` positions (whole pages, as `PageTable::reserve` allocates them).
pub fn kv_seq_bytes(sh: &Shape, page_size: usize, tokens: usize) -> usize {
    tokens.div_ceil(page_size) * kv_page_bytes(sh, page_size)
}

/// PLE conv history of one sequence (ple.rs `new_seq`): (kernel - 1) * dilation rows of hd f32.
pub fn ple_hist_per_seq(kernel: usize, dilation: usize, hd: usize) -> usize {
    kernel.saturating_sub(1) * dilation * hd * 4
}

// ---- fixed --------------------------------------------------------------------------------------------------------

/// KV pool of `pages` pages (one allocation, fullattn.rs KvPool::new).
pub fn kv_pool_bytes(sh: &Shape, page_size: usize, pages: usize) -> usize {
    pages * kv_page_bytes(sh, page_size)
}

/// Bytes of one expert over gate, up and down (expert_cache.rs LayerSpec::expert_bytes).
pub fn expert_bytes(gate: usize, up: usize, down: usize) -> usize {
    gate + up + down
}

/// Slot pools of the expert cache: `mapped` layers x `slots` slots x bytes per expert (tables are KiB, not counted).
pub fn expert_cache_bytes(mapped: usize, slots: usize, bytes_per_expert: usize) -> usize {
    mapped * slots * bytes_per_expert
}

/// Routed experts that stay on the device: (n_layer - mapped) layers, each with its three expert tensors.
pub fn routed_expert_device_bytes(sh: &Shape, mapped: usize, per_layer: usize) -> usize {
    (sh.n_layer - mapped) * per_layer
}

/// Prefill-sized scratch of `GpuModel::open` (every buffer allocated with `max_t` rows), per class, in bytes.
/// `kpool` is the full-attention block size (score rows have max_ctx / kpool entries); `max_ctx` = page_size * kv_pages.
pub struct PrefillScratch {
    pub activations: usize,
    pub hc: usize,
    pub linear: usize,
    pub full_attn: usize,
    pub moe: usize,
}

impl PrefillScratch {
    pub fn total(&self) -> usize {
        self.activations + self.hc + self.linear + self.full_attn + self.moe
    }
}

pub fn prefill_scratch(sh: &Shape, max_t: usize, max_ctx: usize, kpool: usize) -> PrefillScratch {
    let f = 4;
    let (ne, hcd, lr, hc) = (sh.n_embd, sh.hc_dim(), sh.hc_low_rank, sh.hc);
    let qw = sh.n_head * sh.head_dim;
    let kvw = sh.n_head_kv * sh.head_dim;
    let iqw = sh.idx_n_head * sh.idx_dim;
    let max_blocks = (max_ctx / kpool).max(1);
    let np = max_t * N_USED;
    // res_a, res_b (hcd); mixed, attn_out, moe_out, head_out, emb (ne each); inject (hc)
    let activations = f * max_t * (2 * hcd + 5 * ne + hc);
    // HcScratch: xn (hcd), li (lr + hc), lo (lr), gate (hcd)
    let hc_s = f * max_t * (2 * hcd + 2 * lr + hc);
    // LinearScratch: qkvz, ba, beta, decay, cv, gated
    let linear = f * max_t * (QKVZ_ROWS + BA_ROWS + 2 * N_V + CONV_CH + VALUE_DIM);
    // FullAttnScratch: qf (2 qw), q (qw), kraw, kn, vraw (kvw each), iqraw, iq (iqw), ikraw (idx), attn (qw),
    // scores (f32 blocks), mask (u8 blocks)
    let full_attn = f * max_t * (4 * qw + 3 * kvw + 2 * iqw + sh.idx_dim + max_blocks) + max_t * max_blocks;
    // MoeScratch: logits (n_expert), ids, wts (8 each); gate, up, hid (np x n_ff); down (np x ne); shared gate, up,
    // hid (n_ff_shexp each); shared out (ne), shared logit; xh (ne f16); xs; hq (np x n_ff f16); hs, list (np); ptab (np x 24 B);
    // counts (256), offs (257) as u32
    let moe = f * max_t * (N_EXPERT + 2 * N_USED + ne + 1 + 1)
        + f * np * (3 * sh.n_ff + ne + 1 + 1)
        + f * 3 * max_t * sh.n_ff_shexp
        + 2 * max_t * ne
        + 2 * np * sh.n_ff
        + np * 3 * 8
        + f * (256 + 257);
    PrefillScratch { activations, hc: hc_s, linear, full_attn, moe }
}

/// Bytes that the prefill path shares with the decode path since the sharing change (linear, hc and full-attention
/// scratch of `max_t` rows; before it, `GpuModel::open` allocated these twice). Same formulas as `prefill_scratch`.
pub fn prefill_shared_bytes(sh: &Shape, max_t: usize, max_ctx: usize, kpool: usize) -> usize {
    let p = prefill_scratch(sh, max_t, max_ctx, kpool);
    p.linear + p.hc + p.full_attn
}

/// Expert slots per mapped layer that fit: `(free - margin) / bytes of one slot over all mapped layers`, clamped to
/// 1..=n_expert (`GpuModel::open_sized` computes the same expression from `mem_info`).
pub fn expert_slots_fit(free: usize, margin: usize, slot_bytes_all_layers: usize, n_expert: usize) -> usize {
    (free.saturating_sub(margin) / slot_bytes_all_layers.max(1)).clamp(1, n_expert)
}

// ---- batched step --------------------------------------------------------------------------------------------------

/// Batched-step scratch that grows with B: bytes per batch row (forward_b.rs, fullattn_b.rs, linattn_b.rs, moe_b.rs,
/// sample.rs). `kv_pages` sets the page-table row length (BatchTables). Score and mask rows of the batched attention
/// depend on max_len and are not included.
pub fn batched_per_row(sh: &Shape, kv_pages: usize) -> usize {
    let f = 4;
    let qw = sh.n_head * sh.head_dim;
    let kvw = sh.n_head_kv * sh.head_dim;
    let iqw = sh.idx_n_head * sh.idx_dim;
    // BatchScratch: qf (2 qw), kraw, vraw, kn (kvw each), iqraw, iq (iqw each), ikraw (idx), attn, q (qw each)
    let bsc = f * (4 * qw + 3 * kvw + 2 * iqw + sh.idx_dim);
    // LinearBatchScratch: cv, gated
    let lbs = f * (CONV_CH + VALUE_DIM);
    // linear projections: qkvz, ba
    let proj = f * (QKVZ_ROWS + BA_ROWS);
    // MoeBScratch: logits (n_expert), ids, wts, ids_w, list (8 each), ptab (8 x 3 x 8 B), hid (8 x n_ff), dn (8 x ne),
    // shared gate, up, hid (n_ff_shexp each), shared out (ne), shared logit (1)
    let moe = f * (N_EXPERT + 4 * N_USED) + N_USED * 3 * 8 + f * N_USED * sh.n_ff + f * N_USED * sh.n_embd
        + f * 3 * sh.n_ff_shexp + f * sh.n_embd + f;
    // HcRowsScratch: xn (hcd), li (lr + hc), lo (lr), gate (hcd)
    let hcs = f * (2 * sh.hc_dim() + 2 * sh.hc_low_rank + sh.hc);
    // Sampler: cv, ci (TOPK each), flag; RNG state u64; token id i32
    let samp = f * (2 * TOPK + 1) + 8 + 4;
    // BatchTables: seq_len (i32) and seq_pages (u32 x kv_pages); ptr tables: 2 pointers per linear layer
    let tables = 4 + 4 * kv_pages;
    let ptrs = sh.n_linear * 2 * 8;
    bsc + lbs + proj + moe + hcs + samp + tables + ptrs
}

/// Largest B such that `fixed + B * (per_row + per_seq)` fits in `free - floor` (bytes).
pub fn b_ceiling(free: usize, floor: usize, fixed: usize, per_row: usize, per_seq: usize) -> usize {
    let avail = free.saturating_sub(floor).saturating_sub(fixed);
    avail / (per_row + per_seq)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_state_matches_shapes() {
        assert_eq!(linear_recurrent_bytes(), 2 * MIB);
        assert_eq!(linear_conv_bytes(), 98304);
        let sh = Shape::qwen4_35b_a3b();
        assert_eq!(linear_state_per_seq(&sh), 30 * (2 * MIB + 98304));
    }

    #[test]
    fn kv_page_is_f32_per_layer_slot() {
        let sh = Shape::qwen4_35b_a3b();
        // 10 layers x 128 positions x (2 x 2 heads x 256 + 2 x 128) f32
        assert_eq!(kv_page_bytes(&sh, 128), 4 * 10 * 128 * (1024 + 256));
        assert_eq!(kv_seq_bytes(&sh, 128, 512), 4 * kv_page_bytes(&sh, 128));
        assert_eq!(kv_seq_bytes(&sh, 128, 1), kv_page_bytes(&sh, 128));
    }

    #[test]
    fn slots_fit_clamps() {
        let per = 3 * 2301952;
        assert_eq!(expert_slots_fit(0, 512 * MIB, per, 256), 1);
        assert_eq!(expert_slots_fit(usize::MAX / 2, 0, per, 256), 256);
        let f = 512 * MIB + 10 * per;
        assert_eq!(expert_slots_fit(f, 512 * MIB, per, 256), 10);
    }

    #[test]
    fn ceiling_is_monotone_in_free_memory() {
        let a = b_ceiling(500 * MIB, 0, 0, MIB, 63 * MIB);
        let b = b_ceiling(1000 * MIB, 0, 0, MIB, 63 * MIB);
        assert!(b > a);
        assert_eq!(b_ceiling(10, 20, 0, 1, 1), 0);
    }
}
