//! Hyperparameters of Qwen4-35B-A3B read from the GGUF metadata.
use engrammer_gguf::GgufFile;

#[derive(Debug, Clone)]
pub struct Hparams {
    pub n_layer: usize,        // qwen4exp.block_count minus the nextn (MTP) block
    pub n_embd: usize,         // 2048
    pub n_head: usize,         // 16 query heads
    pub n_head_kv: usize,      // 2 KV heads
    pub head_dim: usize,       // 256
    pub n_rot: usize,          // 64 rotary dims (partial rotary)
    pub freq_base: f32,        // 1e7
    pub rms_eps: f32,          // 1e-6
    pub n_expert: usize,       // 256
    pub n_expert_used: usize,  // 8
    pub n_ff_exp: usize,       // 512
    pub n_ff_shexp: usize,     // 512
    pub hc_count: usize,       // 4 residual streams
    pub hc_low_rank: usize,    // 256
    pub ssm_conv_kernel: usize, // 4
    pub ssm_d_inner: usize,    // 4096
    pub ssm_d_state: usize,    // 128
    pub ssm_dt_rank: usize,    // 32
    pub ssm_n_group: usize,    // 16
    pub recurrent: Vec<bool>,  // per layer: true = linear attention, false = full attention
    pub indexer_n_head: usize, // 4
    pub indexer_head_dim: usize, // 128
    pub indexer_top_k: usize,  // 2048
    pub vocab: usize,          // 248320
}

impl Hparams {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let u = |k: &str| -> Result<u64, String> {
            g.meta(k).and_then(|v| v.as_u64()).ok_or_else(|| format!("missing metadata {k}"))
        };
        let f = |k: &str| -> Result<f64, String> {
            g.meta(k).and_then(|v| v.as_f64()).ok_or_else(|| format!("missing metadata {k}"))
        };
        let block_count = u("qwen4exp.block_count")? as usize;
        let n_layer = block_count - 1; // the last block is the nextn (MTP) block
        let recurrent = g
            .meta("qwen4exp.attention.recurrent_layers")
            .and_then(|v| v.as_array())
            .ok_or("missing recurrent_layers")?
            .iter()
            .map(|v| matches!(v, engrammer_gguf::Value::Bool(true)))
            .collect::<Vec<_>>();
        Ok(Self {
            n_layer,
            n_embd: u("qwen4exp.embedding_length")? as usize,
            n_head: u("qwen4exp.attention.head_count")? as usize,
            n_head_kv: u("qwen4exp.attention.head_count_kv")? as usize,
            head_dim: u("qwen4exp.attention.key_length")? as usize,
            n_rot: u("qwen4exp.rope.dimension_count")? as usize,
            freq_base: f("qwen4exp.rope.freq_base")? as f32,
            rms_eps: f("qwen4exp.attention.layer_norm_rms_epsilon")? as f32,
            n_expert: u("qwen4exp.expert_count")? as usize,
            n_expert_used: u("qwen4exp.expert_used_count")? as usize,
            n_ff_exp: u("qwen4exp.expert_feed_forward_length")? as usize,
            n_ff_shexp: u("qwen4exp.expert_shared_feed_forward_length")? as usize,
            hc_count: u("qwen4exp.hyper_connection.count")? as usize,
            hc_low_rank: u("qwen4exp.hyper_connection.low_rank")? as usize,
            ssm_conv_kernel: u("qwen4exp.ssm.conv_kernel")? as usize,
            ssm_d_inner: u("qwen4exp.ssm.inner_size")? as usize,
            ssm_d_state: u("qwen4exp.ssm.state_size")? as usize,
            ssm_dt_rank: u("qwen4exp.ssm.time_step_rank")? as usize,
            ssm_n_group: u("qwen4exp.ssm.group_count")? as usize,
            recurrent,
            indexer_n_head: u("qwen4exp.attention.indexer.head_count")? as usize,
            indexer_head_dim: u("qwen4exp.attention.indexer.key_length")? as usize,
            indexer_top_k: u("qwen4exp.attention.indexer.top_k")? as usize,
            vocab: 248320,
        })
    }
}
