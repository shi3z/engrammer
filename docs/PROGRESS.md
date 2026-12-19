# Engine progress (measured)

| Step | Status | Evidence |
|---|---|---|
| GGUF loader (2 parts, 912 tensors, 70 metadata keys) | done | `engrammer-cli --verify`: 912 tensors, 36.23 GB, 0 out of range |
| CPU dequantization Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, BF16, F32 | done | bit-exact vs ggml to_float on real tensors, up to 1,048,576 values (`tests/reference/check_dequant.sh`) |
| CUDA quantized GEMV (weights stay quantized, one warp per row) | Q8_0, Q4_K, Q5_K, Q6_K done | `cargo test -p engrammer-backend-cuda`: max relative error 3.3e-7 vs CPU reference on real rows (RTX 3090) |
| RMSNorm, RoPE (Qwen4 IMROPE, text), Softmax, SiLU (CPU reference) | done (CPU) | `cargo test -p engrammer-ops`; `REFOPS=... cargo test -p engrammer-ops --test vs_ggml`: RoPE max abs diff 2.5e-5 at pos 4095, RMSNorm 2.4e-7 vs ggml CPU graph |
| RMSNorm, RoPE, Softmax, Embedding (CUDA) | not started | |
| Linear attention, recurrent state, convolution state | not started | |
| Full attention, indexer, pooled key | not started | |
| Hyper-connection | not started | |
| MoE router, expert FFN, shared expert | not started | |
| Full forward, tokenizer, sampling, generation | not started | |
| Virtual KV page manager | not started | |
| Engramer page selection | not started | |

Notes
- The engine does not link or run llama.cpp or ggml. ggml's `to_float` is used only by `tests/reference/refdeq.cpp`
  to produce reference values.
- nvcc 12.8 emits PTX that the installed driver (565.57, CUDA 12.7 class) rejects; the kernels are built as sm_86
  cubin instead (`kernels/cuda/gemv_quant.cubin`, built with `nvcc -cubin -arch=sm_86`).
- No tokens have been generated yet.
