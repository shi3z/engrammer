# engrammer

**A Rust + CUDA inference server for Qwen4-35B-A3B, built to run many long-context coding agents on one consumer GPU.**

engrammer runs a 35B-parameter Mixture-of-Experts model on a single NVIDIA RTX 3090 (24 GB). It has no runtime
dependency on llama.cpp, ggml, PyTorch, or any other inference framework: the model loader, the CUDA kernels, the
scheduler, and the HTTP API are all in this repository.

The goal is practical: serve several coding agents at once, each with a long, shared context (repository, tools,
earlier turns), without re-processing that context on every turn.

## Hardware and model

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3090, 24 GB VRAM (sm_86), driven by CUDA 12.8 / driver 565 |
| Host | Intel i7-9700K, 62 GB RAM, PCIe 3.0 x16 (measured ~12 GB/s host-to-device) |
| Model | Qwen4-35B-A3B, UD-Q4_K_XL GGUF (about 34 GB on disk) |
| Architecture | 40 layers; 256 routed experts, top-8 per token; hybrid linear attention (Gated Delta Net, FP32 recurrent state) and full attention; 4 hyperconnection streams |

The 35B weights do not fit in 24 GB. Non-expert weights and the fast expert cache stay on the GPU; most routed experts
live in pinned host memory and are streamed into a device-side LRU cache on demand. Expert selection and model
weights are never changed by the engine.

## Performance on one RTX 3090

Measured through the production batched decode step (`forward_b`), median of repeated runs, context about 64:

| Batch B | ms per step | Aggregate decode tok/s |
|---:|---:|---:|
| 1 | 11.1 | 90 |
| 4 | 22.5 | 177 |
| 8 | 37.2 | 215 |
| 16 | 45.6 | 351 |
| 24 | 57.1 | **421** |
| 32 | 68.6 | **466** |

Configuration: 18 mapped layers, 180 expert slots per mapped layer (the best measured setting for B≥16).

Prefill (processing a prompt) is the current bottleneck:

- Single-sequence prefill: about 300–320 tokens/s on long prompts; about 400 tokens/s on short ones.
- A 512-token MoE prefill step is about 35 ms per mapped layer, of which about half is waiting for expert transfers.

Multi-turn agent conversations (checkpointed prefixes, API, streaming):

| Context | Turn 10 TTFT without checkpoints | Turn 10 TTFT with checkpoints |
|---|---:|---:|
| 8k tokens | 51.2 s | 2.34 s |
| 32k tokens | 219.6 s | 3.56 s |

Correctness: a 46-turn quality suite (1,450 generated tokens) matches the CPU reference token for token on the
default fp32 path. Prefix checkpoints restore bit-identical output at 2k, 8k and 32k prefixes (64 greedy tokens).

### Targets not yet met

- Aggregate decode of 600 tok/s: current best is 466 tok/s at B=32.
- Prefill of 1000 tok/s: current best is about 300–400 tok/s.

## What engrammer does

1. **Serves an OpenAI-style HTTP API** (`/v1/chat/completions`, `/v1/completions`, streaming via SSE, `/stats`).
2. **Continuous batching**: a scheduler admits requests into a shared decode batch and interleaves prefill chunks, so
   long prompts do not stall other sessions.
3. **Prefix checkpoints in host RAM**: when a conversation finishes a turn, its full state (KV pages, linear-attention
   recurrent and conv states, PLE history) is copied to pinned RAM. The next turn restores it and prefills only the new
   message. Restore costs about 0.15 s at 32k tokens.
4. **Expert offloading**: routed experts beyond the GPU cache are fetched from pinned host memory; the expert search
   runs on the device.
5. **Strict numerical reference**: fp32 is the default and the correctness reference. Faster tensor-core paths
   (hi/lo split fp16 MMA, opt-in) exist but are not the default, because their routing decisions can differ on
   near-ties.

## Quick start

```sh
cargo build --release -p engrammer-gpu --example serve_http

# Run under the GPU lock so measurements do not interfere with each other.
flock /tmp/engrammer-gpu.lock env ENGRAMMER_GGUF_DIR=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL \
  target/release/examples/serve_http --port 8080 --mapped 18 --slots 0 \
  --kv-pages 1024 --chunk 512 --cap 8 --ckpt-mib 16384
```

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d \
  '{"messages":[{"role":"user","content":"Explain expert routing in one paragraph."}],"max_tokens":128}'
```

Load testing with agent-like multi-turn traffic:

```sh
python3 -I tools/loadgen.py --url http://127.0.0.1:8080 --concurrency 4 --requests 16 \
  --input-lens 512,2048,8192 --max-tokens 512 --turns 3 --stream --out run.json
```

## Repository layout

| Path | Contents |
|---|---|
| `crates/gpu` | CUDA forward pass, batched decode, MoE, expert cache, scheduler (`sched.rs`), HTTP server (`examples/serve_http.rs`) |
| `crates/model` | CPU reference forward pass and GGUF tensor access |
| `crates/gguf`, `crates/tokenizer`, `crates/quantization` | GGUF reader, byte-level BPE tokenizer, dequantisation |
| `kernels/cuda` | CUDA kernels (`.cu`) and their build products (`.cubin`) |
| `tools/loadgen.py` | Stdlib-only load generator for multi-turn agent workloads |
| `docs/` | Design notes and measurement records (`docs/measurements/*.json`), including `SERVING_HTTP.md` and `H4.md` |

## Status and next steps

- Done: GPU decode path, batched decode to B=32, fused linear attention and hyperconnection for decode, device-side
  expert search, host-RAM prefix checkpoints with bit-identical restore, HTTP serving with admission control.
- In progress: asynchronous expert execution (overlapping expert transfers with resident-expert compute), fused
  prefill kernels, tiered checkpoint storage (GPU / RAM / SSD) with shared prefixes, and concurrent multi-agent load
  tests at 1 to 32 sessions.
- Not planned: changing expert selection, model weights, or model structure.

The earlier README, describing an unrelated context-residual-memory experiment, is kept at
[`docs/CONTEXT_RESIDUAL_MEMORY.md`](docs/CONTEXT_RESIDUAL_MEMORY.md).
