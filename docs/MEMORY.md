# Device memory of the batched engine (RTX 3090, 23.58 GiB)

Measured with `crates/gpu/examples/mem_breakdown.rs` (modes `mirror`, `open`, `standalone`). Raw numbers:
`docs/measurements/memory_breakdown.json`. Analytic model: `crates/gpu/src/memplan.rs`. All sizes MiB = 2^20 unless noted.

## 1. Breakdown (measured)

Configuration: 3 mapped expert layers (37-39), expert cache 128 slots, KV pool 64 pages x 128 positions, max_tokens 512,
prepare_batched(32), one sequence allocated. Mirror of `GpuModel::open` in the same allocation order.

| Class | Measured MiB | Exact MiB | Source |
|---|---|---|---|
| CUDA context + kernel modules | 264 | - | nvidia-smi before/after `Gpu::open` |
| Routed experts, device-resident (37 layers) | 18,714 | 18,714 | cuMemGetInfo per layer; expert split is exact tensor bytes (derived) |
| Resident non-expert weights (hc, attention, router, shared expert, head, output) | 2,788 | 398 (hc + attention + router + shared, derived; head and output in the same row) | cuMemGetInfo per layer, minus expert bytes (derived) |
| Host-mapped routed experts (3 layers) | 0 device | 1,686 host | pinned/mapped host memory, not device |
| Expert cache, 3 layers x 128 slots (pools + tables) | 846 | 843 | cuMemGetInfo |
| KV pool, 64 pages x 6.25 MiB | 400 | 400 | cuMemGetInfo |
| PLE device (key, value, norms, staging, scratch) | 134 | - | cuMemGetInfo |
| Prefill-sized scratch (FullAttn 42, Linear 48, Hc 32, Moe 70) at max_t = 512 | 192 | 245 incl. activations | cuMemGetInfo |
| Activations (res_a, res_b, mixed, inject, attn_out, moe_out, head_out, emb) at max_t | 52 | 52 | cuMemGetInfo |
| Logits buffer (MAX_BATCH 32 x vocab 248320 f32) | 32 | 30.3 | cuMemGetInfo |
| Linear-attention state, 1 sequence (30 x (2 MiB + 96 KiB)) | 60 | 62.8 | cuMemGetInfo (cuMemAlloc rounding) |
| Batched-step scratch for B = 32 (tables, BatchScratch, LinearBatch, MoeB, qkvz/ba, Hc rows, ptr tables) | 8 | 10.4 | cuMemGetInfo |
| Sampling buffers (Sampler, RNG, ids) | ~0 | 0.02 | rounding |
| Pinned host (logits_host, emb_host, ids_host) | 0 device | - | host memory |
| **Total (mirror)** | **23,490 (22.94 GiB)** | | free after: 0.558 GiB |

Cross-checks: the `open` run (real `GpuModel::open`) uses 23,548 MiB by nvidia-smi (context included) and leaves 0.501 GiB
free before prepare_batched. Single-row deltas below 2 MiB read 0 because the driver serves small allocations from
already-reserved 2 MiB chunks; class totals are the reliable figures.

Fixed cost (model + scratch + context + pool, no sequences): about 23,420 MiB at this configuration (sum of the rows
above without the linear state and batched scratch). Per sequence: 62.8 MiB linear state, plus KV at 6.25 MiB per 128
positions (25 MiB at 512 tokens, 100 MiB at 2048), plus 0.33 MiB of batched scratch per row.

Correction to the brief: the batched-step scratch is not sized for 512 tokens. It is sized for max_b (8 MiB at B=32). The
buffers sized for max_tokens = 512 are the prefill-side scratch and activations (276 MiB together).

## 2. Per-sequence and fixed cost

- Linear state per sequence: 30 x (recurrent f32 [32][128][128] = 2 MiB + conv f32 [8192][3] = 98,304 B) = 65,863,680 B = 62.8 MiB.
  Conv state is 96 KiB (98,304 B), not 98 KiB. All 30 layers are needed (each keeps its own recurrent state, read every step).
  The conv state cannot share a buffer with anything: it is read and written every step alongside the recurrent state, and
  both are in FP32 by the quality-gate constraint.
- KV per sequence: f32 storage (not f16). One page of 128 positions over 10 full-attention layers is 6,553,600 B = 6.25 MiB.
  Per token that is 50 KiB, not the 25.6 KB estimated in docs/VRAM_BUDGET.md.
- PLE history per sequence: 294,912 B (0.28 MiB).
- sched.rs default `seq_vram_bytes` is 80 MiB; the measured figure is 63 MiB (+ KV). See the patch in section 6.

## 3. Predicted and measured B ceiling

Predicted (analytic, `memplan`): pool sized to demand (no fixed pool), vram floor 256 MiB, per-sequence = linear + KV at the
stated context + batched row. Fixed costs from the measured breakdown. (Estimates from measured constants; labelled.)

| Mapped layers | Cache slots | B ceiling, ctx 512 | B ceiling, ctx 2048 |
|---|---|---|---|
| 3 | 64 | 14 | 7 |
| 3 | 128 | 9 | 5 |
| 3 | 192 | 4 | 2 |
| 5 | 64 | 22 | 12 |
| 5 | 128 | 14 | 7 |
| 5 | 192 | 6 | 3 |
| 10 | 64 | 43 | 23 |
| 10 | 128 | 27 | 14 |
| 10 | 192 | 11 | 6 |

Measured with the real `GpuModel::open` (`open` mode, prompts of 3 tokens, 4 batched decode steps; contexts stay short):

| Mapped | Slots | B | Result |
|---|---|---|---|
| 3 | 128 | 8 | fits, 0.032 GiB free |
| 3 | 128 | 16 | fails: cuMemAlloc out of memory while creating sequences |
| 10 | 128 | 16 | fits, 1.468 GiB free |
| 10 | 128 | 32 | fits, 0.525 GiB free |

The measured ceiling at the serve configuration (3 mapped, 128 slots, 64 pages) is B = 8, matching the scheduler's
default `b_max`. The predicted 9 at 512 tokens is consistent with it once the fixed 400 MiB serve pool is subtracted
(about 5-6 sequences at 512 tokens). B = 16 and B = 32 at 512 tokens with 10 mapped layers were not run; the prediction
at ctx 512 for 10 mapped / 128 slots is 27, so B = 32 at 512 tokens is not guaranteed.

## 4. Expert cache: slots vs batch (traces, LRU)

Source: the 40 routing traces in `tmp/routing` (layers 37-39, 16 warm-up steps excluded). LRU in expert-id wave order,
the order the cache sees it. Hit rate counts unique-expert accesses.

| B | S=64 | S=128 | S=192 | unique experts per layer per step |
|---|---|---|---|---|
| 1 | 0.84 | 0.94 | 0.96 | 8 |
| 16 | 0.00 | 0.69 | 0.93 | 88 |
| 32 | 0.00 | 0.32 | 0.89 | 129 |
| 64 | 0.00 | 0.30 | 0.89 | 130 |

The B = 1 numbers reproduce `docs/measurements/expert_policy.json` (LRU 0.845 / 0.948 at S = 64 / 128 on the test split).
The brief's 116 unique experts at B = 32 is not what the traces give (129).

Two consequences:
- When unique experts per step exceed the slot count, LRU thrashes (each wave evicts the previous one), so hit rate
  drops to 0. S = 64 is useless at B >= 16.
- Fill traffic per step at B = 32 (3 layers): 895 MB at S = 64, 606 MB at S = 128, 101 MB at S = 192.

Bytes: each expert is 2,301,952 B (2.20 MiB) per layer (exact, from the tensor directory). Removing one slot index saves
2.20 MiB per mapped layer: 6.6 MiB at 3 layers, 22 MiB at 10 layers. S = 128 -> 64 saves 421 MiB at 3 layers. S = 128 -> 192 costs 421 MiB.

## 5. Reductions

| Reduction | Bytes saved | Numerics | Status |
|---|---|---|---|
| (a) Lazy KV: map pool pages on demand (VMM) | capacity minus peak use: 350 MiB at the 1-page ladder point; 200 MiB at B=8 x 512 tokens; zero when the pool is sized to peak | identical: same page addresses, no kernel change | analysis and design only; not implemented |
| (b) Prefill-sized scratch: allocate on first prefill, or chunk prefill to 128 | 276 MiB for decode-only servers; about 207 MiB with 128-token chunks | identical for decode (the batched path uses BatchedState buffers); chunking changes prefill order, needs a chunk-invariance test | not implemented; patch described in section 6 |
| (c) Expert slots 128 -> 64 | 421 MiB (3 layers) | identical (residency changes only); hit rate at B >= 16 drops to 0 | analysis only |
| (c') Expert slots 128 -> 192 | costs 421 MiB; fill traffic at B = 32 falls from 606 to 101 MB per step | identical | analysis only |
| (d) Linear state layout | 0 (all 30 recurrent states and conv states are needed; conv cannot alias) | - | - |

Numerics checked so far: greedy token ids of shared sequences are identical in the three runs (mapped 3 at B = 8, mapped
10 at B = 16 and B = 32): step 0 of sequences 0-7 is `[3516, 1528, 1814, 1528, 1814, 1814, 1814, 24284]` in all of them.
This shows that mapping and batch size do not change outputs. It does not verify the reductions above, because none of
them is implemented in code in this tree.

## 6. Code changes (not applied)

- `docs/patches/memory_sched_seq_bytes.diff`: `sched.rs` default `seq_vram_bytes` 80 MiB -> 64 MiB (measured per-sequence
  state, apply with `git apply`). Scheduler owner should also derive admission from `memplan::b_ceiling` with the live
  `cuMemGetInfo` free value.
- `forward.rs` (owned by the prefill agent; not edited here): `fa_scratch`, `lin_scratch`, `hc_scratch`, `moe_scratch` and
  the activation buffers are allocated in `open` with `max_t = limits.max_tokens`. Making them `Option` and allocating them
  in `run` on the first `t > 1` call saves 276 MiB for decode-only servers. Chunking prefill to 128 tokens saves about 207
  MiB but needs a chunk-invariance check (the linear prefill kernel carries state across chunks).
- `forward.rs`: `EXPERT_CACHE_SLOTS` is a constant. Moving it to `Limits` lets the scheduler choose slots per deployment;
  slots should be >= unique experts per step (about 130 at B = 32) to get hits.
- `forward_b.rs`: nothing needed for memory. Batched scratch is already sized by `max_b`.
- VMM lazy KV (a): cuMemAddressReserve over `capacity * page_bytes`, cuMemCreate + cuMemMap per chunk of pages, page
  addresses unchanged. Not written.

## 7. Corrections to the brief

- Batched scratch is sized by max_b, not by 512 (8 MiB at B = 32).
- Unique experts per layer at B = 32: 129 from the traces, not 116.
- Conv state is 96 KiB.
- KV is f32: 50 KiB per token, not 25.6 KB.
- Scheduler `seq_vram_bytes` default is 80 MiB against a measured 63 MiB.
- The `expert_policy.json` LRU numbers reproduce at B = 1 (section 4).

## 8. Limits of the measurement

- Context length was 3-token prompts in the open-mode ladder; the 512 and 2048 ceilings are predictions.
- The expert-tensor/non-expert split of each MoE layer is derived from exact tensor bytes, not measured separately.
- cuMemGetInfo deltas for small allocations read 0 or rounded; class sums are the reliable figures.
- The hit-rate simulation uses 40 traces and an analytic wave order; the engine's wave order is ascending expert id, the
  same as the simulation.

## 9. Sizing pass: freed VRAM and dynamic expert slots (measured)

Raw numbers: `docs/measurements/vram_budget.json`. Example: `crates/gpu/examples/vram_budget.rs` (real `GpuModel::open_sized`,
free memory from cuMemGetInfo, greedy ids and logit hashes of a B = 8, 8-step batched run). Test: `tests/memplan2_gpu.rs`.

Correction to the mirror in section 1: `mem_breakdown mirror` allocated one copy of the prefill-side scratch. `GpuModel::open`
allocated two (the batched prefill buffers `lin_pf`, `hc_pf`, `attn_pf` next to the decode buffers `lin_scratch`, `hc_scratch`,
`fa_scratch`, same sizes at max_t). The open measurements below are the reference; the mirror totals are about 122 MiB low.

### Changes and what they freed (mapped 3, 128 expert slots fixed, free after `open`)

| Change | Freed MiB | Measurement |
|---|---|---|
| (a) Prefill linear, hc and full-attention scratch use the decode buffers (one set at max_t = 512) | 122 | free 513 -> 635.2; scratch stage 1443 -> 1565 (mapped 10: 5369 -> 5491) |
| (b1) Logits buffers sized by `Sizing::max_batch` (8, not 32) | 24 | 635.2 -> 659.2 |
| (b2) Per-token scratch and activations sized by `Sizing::prefill_chunk` (128, not 512) | 254 | 635.2 -> 889.2 |
| (c) KV pool | 0 | Fixed allocation of `kv_pages` pages (400 MiB at 64 pages); it cannot shrink except by lowering kv_pages. Pages are already allocated lazily by the page table, so only the budget matters |
| (d) Duplicate tensors | 0 | Inspection of the weight uploads: no tensor is uploaded twice. The batched MoE scratch (`moe_sc`, B rows, inside prepare_batched) is now the one `MoeBScratch` of the prefill path: about 2 MiB at max_b 32 (mirror measurement), 0.5 MiB at B 8 |
| (e) CUDA graph | 0 | `graph.rs` allocates nothing in its wrapper; no graph is captured by the engine |

Defaults keep the previous sizes except for the expert cache (`Sizing::default()`: max_batch 32, prefill_chunk = max_tokens,
dynamic slots with a 512 MiB margin). With the defaults the freed 122 MiB goes to slots; the logits and chunk options are opt-in.

### Expert slots (2.30 MB per expert and mapped layer, 6.59 MiB per slot index at 3 layers, 21.95 MiB at 10)

| Mapped | Baseline (fixed) | Default (dynamic, margin 512) | max_batch 8 + chunk 128 (dynamic, margin 512) |
|---|---|---|---|
| 3 | 128 slots | 145 slots (+17), 521 MiB free | 187 slots (+59), 517 MiB free |
| 10 | 128 slots | 220 slots (+92), 547 MiB free | 234 slots (+106), 525 MiB free |

`GpuModel::open_sized` sizes the cache from the free memory left after every other allocation of open: slots =
(free - margin) / (bytes of one slot over the mapped layers), capped at n_expert = 256. The cache constructor takes a
fixed amount beyond its pools (about 90 MiB, the same in the baseline build), so the fit is checked after the
allocation and retried with fewer slots if the margin is not left. The activations and logits are allocated before the
cache, so the margin is measured against the memory that is really left.

The margin is not spent on sequences. Eight sequences take about 8 x 60 MiB of linear state (section 2) plus KV pages, so
at the 512 MiB default the B = 8 run leaves 41 MiB after the eighth sequence at mapped 3. A margin below about 500 MiB
would run out of memory at that batch (seen once while the activations were not yet counted).

### Identity

- Batched decode, B = 8, 8 greedy steps (prompts [760 + i, 6511, 314]): token ids and the FNV hash of every logits row (16 per run,
  prefill and 8 steps) are identical to the pre-change build (HEAD) at mapped 3 and mapped 10, for the dynamic and the fixed
  128-slot cache, and for max_batch 8 with chunk 128.
- Quality gate (98 tokens, reference `gen128.log`): PASS, token-identical, new build with the defaults.
- `cargo test -p engrammer-gpu --test memplan2_gpu`: CPU test and the ignored B = 8 id test pass.
- Expert cache size does not change the numerics: the cache holds the same expert bytes in any slot count.

### Layout notes

- The prefill-path scratch types (`LinearPrefillScratch`, `HcPfScratch`, `AttnPfScratch`) are now aliases of the decode-path
  types with the same layout. Their fields are `pub`/`pub(crate)` so the prefill functions can use them.
- `Limits` is unchanged (26 literals across the crates would have needed editing). The new options are in `Sizing`, passed
  to `GpuModel::open_sized`; `open` keeps its signature.
- `EXPERT_CACHE_SLOTS` (128) remains as a constant for reporting only.
