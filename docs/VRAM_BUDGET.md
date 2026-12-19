# Weight memory of Qwen4-35B-A3B (UD-Q4_K_XL), measured from the GGUF tensor directory

Total tensor data: 36.228 GB (912 tensors). Values are exact byte sums of the tensors in each category.

| Category | GB | Share | Placement in the engine |
|---|---|---|---|
| Routed experts (256 per layer, gate/up/down) | 21.945 | 60.6% | expert cache in VRAM, rest on host (dynamic) |
| Per-layer token embedding (PLE, used by layer 1 only per metadata `ple.layers = [1]`) | 11.520 | 31.8% | host RAM; one row per token |
| Token embedding | 0.286 | 0.8% | host RAM; one row per token |
| Linear attention weights (qkv_gate, ssm_beta_alpha, ssm_out, conv, ssm params) | 1.078 | 3.0% | VRAM (resident) |
| Full attention weights (q, k, v, o, norms) | 0.308 | 0.9% | VRAM (resident) |
| Indexer (BF16 projections) | 0.029 | 0.1% | VRAM (resident) |
| Hyperconnection weights | 0.368 | 1.0% | VRAM (resident) |
| Shared expert | 0.136 | 0.4% | VRAM (resident) |
| MoE router | 0.086 | 0.2% | VRAM (resident) |
| LM head + output hyperconnection | 0.422 | 1.2% | VRAM (resident) |
| Other (block norms) | 0.042 | 0.1% | VRAM (resident) |
| MTP (nextn) | 0.009 | 0.0% | not loaded for plain decoding |

Resident (non-expert) weights in VRAM: about 2.5 GB (sum of the resident rows, measured from the same directory).
Routed experts are 21.9 GB: they fit in the 24 GB card only together with nothing else, so an expert cache is required in practice.
The KV and state sizes are reported separately (see the README measurements once the runtime exists).

## Measured device memory (RTX 3090, cuMemGetInfo, driver 565.57)
- Total device memory: 25.320 GB (23.581 GiB).
- Free after creating the CUDA context: 24.955 GB (23.241 GiB). Context overhead is about 0.37 GB.
- Allocating the routed-expert total (21.945 GB, in 1 GiB chunks plus a tail) succeeds.
- Free after the expert allocation: 3.009 GB (2.802 GiB).
- Resident non-expert weights (table above, sum of rows except PLE, token embedding and MTP): about 2.47 GB.
- Left for KV pool, recurrent and convolution state, indexer state, activations, scratch and CUDA graphs: about 0.54 GB.

Consequence: all routed experts can stay resident, but the room for context state is small. A fixed GPU KV page pool of a few
hundred MB (about 15,000 full-attention tokens at 25.6 KB per token, before scratch) is the realistic upper bound for
resident KV. Longer contexts need the paged design with CPU backing (Virtual KV), not a larger resident buffer.
Measured with `cargo test --release -p engrammer-backend-cuda --test vram_probe -- --nocapture --ignored`.
