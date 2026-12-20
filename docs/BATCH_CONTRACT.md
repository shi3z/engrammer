# Batched decode contract (Phase B)

One decode step processes B sequences together, layer by layer. Every kernel below takes the whole batch.

Activations: f32, row-major, one row per sequence: X[B, K]. Residual: res[B, hc, n_embd] (hc = 4, n_embd = 2048).

Per-sequence device tables (allocated once by the scheduler, rewritten each step with one H2D copy from pinned memory):
- seq_len[B] (i32): logical length AFTER this step's token is appended (new token position = seq_len - 1).
- seq_pages[B][max_pages] (u32): physical page id of logical page j of sequence b (row-major, max_pages per row).
- lin_conv[L][B] and lin_rec[L][B] (u64): device pointers to each sequence's linear-attention conv and recurrent state for linear layer L (pointer tables; the state buffers are owned by the sequence).
- PLE history stays per sequence on the CPU side; its row gather happens before the step.

GEMM (W1): gemm_b(kind, W[rows x K] quantized, X[B x K] f32, Y[B x rows] f32, B) reads every weight row ONCE for the whole batch.
Sampling (W4): argmax (and optional temperature/top-k sampling with a per-sequence RNG state) on the device; the step returns token ids [B] (i32) to pinned host memory. Full logits never leave the GPU in serving.

Expert routing (W4): top-8 ids and weights are produced on device for all B tokens; experts are grouped on device; each expert's weights are read once per step for the tokens routed to it.

All batched kernels: no per-call cudaMalloc, no host sync; the only host wait is the step's final sync (token ids copy).
