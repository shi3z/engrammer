# Layout experiment: same quantised values, different device arrangement

GGUF is only the storage format. This experiment keeps the quantised values of Q8_0, Q4_K, Q5_K and Q6_K weights
unchanged (no re-quantisation) and changes only their arrangement on the RTX 3090 (sm_86). Raw data:
`docs/measurements/layout.json`. Code: `crates/gpu/src/layout.rs`, `kernels/cuda/layout_test.cu` (module `layout_test`),
`crates/gpu/tests/layout_gpu.rs`, `crates/gpu/examples/layout_bench.rs`.

## Variants

| tag | layout | what is stored |
|---|---|---|
| a | `gguf` | GGUF block bytes as they are (baseline) |
| b | `soa` | one contiguous array per field over the tensor: f16 scales (d, dmin), unpacked sub-block scale and min bytes (K-quants), qs / qh / ql / qh planes |
| c | `soa_aligned128` | as b, each row's field segment padded to 128 bytes (each 32-row group is then 128-byte aligned too) |
| d | `warp_interleaved32` | for each group of 32 rows, block k of all 32 rows is contiguous (lane = row in group), per field |
| e | `mma_tile16` | 16 rows x 16 K-values tiles; each lane's bytes follow the m16n8k16 A fragment (lane = 4*(row%8) + col/4, register half = row/8, byte = col%4); headers in 16-row groups |

Every variant uses the same kernel template: one thread per row, sequential over K, the same dequantisation expression
`w = s*q - m` and the same accumulation order. Only the address computation differs. This makes the comparison
layout-only, and it means the variants are bitwise equal to each other by construction. The kernel is deliberately
simple (the brief asked for that), so its absolute speed is far below the production kernels (see below).

## Correctness

- All variants vs the GGUF layout: **bitwise equal** (same float operations, only addressing changed). Checked in
  `layouts_are_bitwise_equal_to_gguf_layout` for all four kinds, B = 1, 8, 64, and for every entry of the bench
  (`bitwise_eq_gguf` in `layout.json`, all true).
- Expert-grid scheduling (one block slice per expert) vs plain stacked: **bitwise equal** (per-row arithmetic unchanged).
- GGUF-layout kernel vs production kernels (`gemv_quant` for B = 1, `gemm_b` for B = 8, 64): different summation
  order, max error 0.7e-6 to 2.7e-6 relative to max |y|. Asserted < 1e-5 in `gguf_layout_matches_production_kernels`.
- Split-K (ks = 2, 4, 8): changes the order of the f32 sum over super-blocks. Measured max relative difference vs plain
  1.0e-6 to 3.1e-6 (relative to max |y|). This does **not** meet the 1e-7 bar for an order-changing transform, so it is
  reported as a schedule change, not as a layout change, and it is not part of the recommendation.
- No approximate arithmetic was introduced. Approximate arithmetic belongs to E3.

## Bandwidth (GB/s = GGUF weight bytes / median time, median of 20, CUDA events, 256 threads per block for plain)

Plain schedule, one kernel per variant. "prod" = current production kernel on the GGUF layout (K1 `gemv_quant` for
B = 1, K2 `gemm_b` for B = 8, 64).

| shape (rows x K) | kind | B | a gguf | b soa | c aligned | d warp-int | e tile | prod |
|---|---|---|---|---|---|---|---|---|
| qkvz 12288 x 2048 | Q8_0 | 1 | 81.6 | 87.4 | 85.1 | 182.4 | 175.1 | 725.3 |
| qkvz | Q8_0 | 8 | 61.9 | 65.9 | 65.5 | 117.2 | 101.6 | 300.1 |
| qkvz | Q8_0 | 64 | 13.6 | 13.3 | 11.9 | 14.5 | 14.0 | 187.0 |
| out 2048 x 4096 | Q8_0 | 1 | 12.8 | 13.7 | 13.3 | 28.8 | 26.7 | 590.1 |
| out | Q8_0 | 8 | 9.6 | 10.2 | 10.1 | 17.2 | 14.4 | 181.3 |
| out | Q8_0 | 64 | 2.0 | 2.1 | 1.9 | 2.3 | 2.2 | 75.0 |
| gate, 1 expert 512 x 2048 | Q4_K | 1 | 1.7 | 1.7 | 1.7 | 1.8 | 4.5 | 84.6 |
| gate, 1 expert | Q4_K | 8 | 1.2 | 1.3 | 1.2 | 1.3 | 2.1 | 27.4 |
| gate, 1 expert | Q4_K | 64 | 0.3 | 0.3 | 0.2 | 0.2 | 0.3 | 5.7 |
| gate, 8 experts 4096 x 2048 | Q4_K | 1 | 12.8 | 13.8 | 13.1 | 14.0 | 35.3 | 288.0 |
| gate, 8 experts | Q4_K | 8 | 9.4 | 10.1 | 9.4 | 10.3 | 16.8 | 60.7 |
| gate, 8 experts | Q4_K | 64 | 2.2 | 2.2 | 1.4 | 1.5 | 1.7 | 43.9 |
| down 2048 x 512 | Q6_K | 1 | 13.5 | 5.3 | 5.2 | 7.1 | 18.7 | 140.0 |
| down | Q6_K | 8 | 8.2 | 4.1 | 3.8 | 5.0 | 10.0 | 75.1 |
| down | Q6_K | 64 | 1.8 | 1.6 | 0.8 | 1.7 | 1.8 | 36.5 |
| LM head 248320 x 2048 | Q6_K | 1 | 4.9 | 6.8 | 4.5 | 25.2 | 298.5 | 580.3 |
| LM head | Q6_K | 8 | 7.0 | 8.6 | 4.8 | 22.9 | 148.3 | 170.7 |
| LM head | Q6_K | 64 | 18.5 | 14.0 | 7.1 | 19.7 | 23.8 | 116.3 |

Reading: with this one-thread-per-row kernel, the layout decides the access pattern, and the tile (e) and
warp-interleaved (d) layouts are the only ones that turn into real gains (LM head B = 1: 4.9 to 298.5 GB/s for tile).
SoA alone (b) and SoA aligned (c) gain little, or lose for Q6_K. The production kernels (prod) are 2 to 33 times faster
than the best variant in each row, so **the layout is not what makes the production kernels fast**; their warp-per-row / mma structure
is. The ranking above therefore describes the layouts under this simple kernel only.

Kernel resources (from `cuobjdump --dump-resource-usage`): no spills, no shared memory. B = 1 and B = 8 kernels use
25 to 40 registers (6 blocks per SM at 256 threads, the thread limit); B = 64 kernels use 96 to 114 registers
(2 blocks per SM). Warp stalls were not measured (Nsight Compute counters are not available here). DRAM bytes are a
model (field bytes read per launch, `model_dram_bytes` in the JSON), not counters.

## Split-K and expert grid (512-row and 2048-row shapes, 64 threads per block)

Shapes: 512 rows (Q4_K, K = 2048, one expert and 8 experts stacked) and 2048 rows (Q8_0, K = 4096). SM utilisation =
grid blocks / 82. Full table: `scheduling` in `layout.json`. Examples, GGUF layout:

| shape | B | plain 1 expert (blocks, util) | split-K 2 / 4 / 8 (ms) | plain 8 stacked | expert grid 8 (ms) |
|---|---|---|---|---|---|
| 512 rows | 1 | 0.166 ms (8, 0.10) | 0.087 / 0.047 / 0.026 (util 0.20 / 0.39 / 0.78) | 0.168 ms (64, 0.78) | 0.169 ms (64, 0.78), bitwise = plain |
| 512 rows | 8 | 0.239 ms (8, 0.10) | 0.124 / 0.064 / 0.035 | 0.242 ms | 0.240 ms, bitwise |
| 2048 rows | 1 | 0.377 ms (32, 0.39) | 0.196 / 0.122 / 0.098 (util 0.78 / 1.56 / 3.12) | 0.713 ms (256, 3.12) | 0.712 ms, bitwise |
| 2048 rows | 8 | 0.468 ms (32, 0.39) | 0.242 / 0.154 / 0.128 | 0.968 ms (256, 3.12) | 0.969 ms, bitwise |

The 512-row shape alone uses 8 blocks (10 % of the SMs). Split-K is the only scheduling change that helps one expert on its
own (6.5x at ks = 8, B = 1), at the cost of the 1e-6 order change above. The expert grid gives the same timing as the
plain stacked launch (same block count), and it is bitwise equal to it. Tile (e) is faster than gguf for the 512-row
8-expert shape at B = 1 (0.115 ms vs 0.168 ms).

## VRAM per tensor class (device bytes, exact field geometry)

| class | kind, rows x K | gguf | soa | aligned128 | warp-int | tile |
|---|---|---|---|---|---|---|
| qkvz | Q8_0, 12288 x 2048 | 26,738,688 | 0 % | 0 % | 0 % | 0 % |
| attn out | Q8_0, 2048 x 4096 | 8,912,896 | 0 % | 0 % | 0 % | 0 % |
| expert gate, 1 expert | Q4_K, 512 x 2048 | 589,824 | +2.8 % | +33.3 % | +2.8 % | +2.8 % |
| expert gate, 256 experts | Q4_K, 131072 x 2048 | 150,994,944 | +2.8 % | +33.3 % | +2.8 % | +2.8 % |
| expert down, 256 experts | Q5_K, 524288 x 512 | 184,549,376 | +2.3 % | +154.5 % | +2.3 % | +2.3 % |
| down, 1 | Q6_K, 2048 x 512 | 860,160 | 0 % | +52.4 % | 0 % | 0 % |
| LM head | Q6_K, 248320 x 2048 | 417,177,600 | 0 % | +6.7 % | 0 % | 0 % |

SoA adds bytes only for the unpacked 6-bit sub-block scales and mins (+4 bytes per super-block for Q4_K/Q5_K). Padding to
128 bytes per row is the expensive part: for small per-row fields (8 bytes per super-block for K = 2048) the padding
dominates. Tile and warp-interleaved cost no extra bytes.

## Conversion and disk cache (real tensors from the Qwen4-35B-A3B UD-Q4_K_XL shards)

Conversion runs on the device from the GGUF bytes already in VRAM (no host round trip). Timed with CUDA events, median of
five. Cache write = device-to-host plus file write; cache load = file read plus host-to-device upload. GGUF load =
`upload_tensor` wall time (read from the shard plus upload; page-cache state not controlled).

| tensor | gguf bytes | convert ms: gguf / soa / aligned / warp / tile | cache file bytes (tile) | cache write / load ms (tile) | GGUF upload ms |
|---|---|---|---|---|---|
| blk.0.attn_qkv_gate (Q8_0, 12288 x 2048) | 26,738,688 | 0.9 / 1.2 / 1.2 / 2.6 / 1.4 | 26,738,830 | 64.2 / 53.2 | 42.1 |
| blk.0.ffn_gate_exps (Q4_K, 131072 x 2048) | 150,994,944 | 1.5 / 48.2 / 47.4 / 66.3 / 21.5 | 155,189,390 | 282.9 / 331.2 | 214.3 |
| output.weight (Q6_K, 248320 x 2048) | 417,177,600 | 2.9 / 157.6 / 156.4 / 197.4 / 87.0 | 417,177,729 | 716.6 / 793.5 | 607.6 |

Cache file = payload + 142 bytes of header (file name, tensor name, size, mtime, layout, shape); the key is the GGUF file
name, tensor name, tensor byte size and the file's mtime, and a changed key misses. Measured: a stale mtime misses, and
the load path returns bytes identical to the converted layout (`cache_round_trip` test).

Finding: conversion is cheap here (for the three tensors: 0.1 s total with tile, 0.27 s with warp-interleaved), but a cache
load is not faster than the GGUF upload (LM head: 793 ms cache load vs 608 ms GGUF upload; disk bound). The cache therefore
does not save start-up time on this machine.

## Recommendation

1. **Do not adopt a layout into the model yet.** No measured layout beats the production kernel on GGUF at any shape
   and batch (best case LM head B = 1: 298.5 GB/s tile vs 580.3 GB/s production). The layout effect is real only under the
   thread-per-row kernel. Adoption needs a layout-aware production kernel to be measured first, so no patch is written
   under `docs/patches/`: a patch that swapped the production path for a slower kernel would be a regression.
2. If a layout-aware kernel is built, the candidates are **tile (e)** for Q6_K and Q4_K (largest gains at B = 1 and 8, no
   extra VRAM) and **warp-interleaved (d)** for Q8_0 (about 2x at B = 1, no extra VRAM).
3. **Reject SoA-aligned (c)** for VRAM reasons: +6.7 % on the LM head and up to +154 % on the Q5_K expert down tensor,
   with no bandwidth benefit.
4. Split-K is a scheduling option, not a layout result: it helps single-expert 512-row work (up to 6.5x at ks = 8) but
   changes the summation order (1e-6). Decide it separately (E3 or the scheduling owner).
5. Caches: keep the conversion on the device. Do not build a disk cache for startup time; it does not beat the GGUF
   upload here.

## Caveats

- Random weights with valid f16 headers: timings are representative, outputs are not meaningful.
- GB/s uses GGUF weight bytes for every layout (same numerator), so a layout that stores more bytes is not credited for
  them; SoA stores 0 to 3 % more bytes (see VRAM table).
- One run of the whole measurement under the GPU lock (`flock $CLAUDE_JOB_DIR/tmp/gpu.lock`).
- The bandwidth and experiment shapes use synthetic weights of the real shapes; the real tensors (blk.0 qkvz, blk.0 gate
  experts, output.weight) are used only for the conversion and cache timings.
