# Rust inference engine: status and Qwen4-35B-A3B inventory

## Status (this commit)
- Implemented and verified: a dependency-free GGUF reader (`crates/gguf`). It reads split files, metadata (all value
  types) and the tensor directory, and returns tensor bytes. Verified on the Qwen4-35B-A3B UD-Q4_K_XL model (2 parts):
  912 tensors and 70 metadata keys, the same counts as the reference loader. Reading the directory takes 0.05 s.
- Not implemented yet: dequantization of the Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL and BF16 formats, the CPU reference
  operators, the forward pass, sampling, and any GPU backend. **The engine cannot generate text yet.**

## Tensor inventory (from the GGUF directory; see `qwen4_tensors.txt`)
Quantization of the file: Q4_K (expert gate/up), Q5_K (expert down, attention and most projections), Q8_0 (hyper-connection
projections, shared experts, linear-attention projections), Q6_K (LM head), IQ4_NL (token embedding and per-layer
token embedding), BF16 (indexer projections), F32 (norms, router, biases, SSM parameters).

Per block (examples from block 0 and block 40):
- Linear attention (blocks 0 to 2, and others marked recurrent): `attn_qkv_gate`, `ssm_beta_alpha`, `ssm_conv1d` (4 x 8192),
  `ssm_a`, `ssm_dt.bias`, `ssm_norm`, `ssm_out`.
- Full attention (every 4th block): `attn_q` (2048 -> 8192), `attn_k` and `attn_v` (2048 -> 512, 2 KV heads of 256),
  `attn_output` (4096 -> 2048), `attn_q_norm` and `attn_k_norm` (256).
- Indexer (full-attention blocks): `indexer.q_proj` (2048 -> 512, 4 heads of 128), `indexer.k_proj` (2048 -> 128),
  `indexer.q_norm`, `indexer.k_norm`.
- Hyper-connections (every block): `hc_attn_norm`, `hc_attn_up` (256 -> 8192), `hc_attn_down_inject` (8192 x 260),
  `hc_ffn_norm`, `hc_ffn_up`, `hc_ffn_down_inject`. The residual has 4 streams of 2048.
- MoE: `ffn_gate_inp` (router, 2048 -> 256 experts), `ffn_gate_exps`, `ffn_up_exps` (2048 -> 512 per expert),
  `ffn_down_exps` (512 -> 2048), top-8 experts; shared expert `ffn_*_shexp` (512) with `ffn_gate_inp_shexp` (gate).
- Global: `token_embd` (IQ4_NL, 2048 x 248320), `per_layer_token_embd` (IQ4_NL, 128 x 160M: 11.5 GB), `output.weight`
  (Q6_K, 2048 x 248320), `output_hc_*`.
- MTP (next-token) layer: `blk.40.nextn.*` (not needed for plain decoding).

## Items that the reference implementation defines and that must be matched exactly
Hyper-connection mixing (`build_hc_mix`, `build_hc_combine`), per-layer embedding (`build_ple`), the gated linear-attention
recurrence (`build_layer_attn_linear`), the QSA indexer and its key pooling (`compress_ratio`, `indexer_kpool`), the
control-vector hook, the MoE router and the shared expert. Source: `llama.cpp/src/models/qwen4exp.cpp` (research reference
only; not a runtime dependency).

## Next steps (in order)
1. Dequantization of each format used by the file, each tested against bytes from the reference loader.
2. CPU operators (RMSNorm, matmul on dequantized weights, RoPE, softmax, SiLU, MoE routing), each unit-tested.
3. Layer-by-layer forward pass for the first block against reference hidden states, then the full model.
4. Greedy generation check against the reference logits (KL, top-1).
5. Virtual KV paging and the GPU backend.
