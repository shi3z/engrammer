# Split-K for the batched GEMM and MoE expert kernels (E8)

Device: RTX 3090 (sm_86, 82 SMs). Timing: CUDA events, median of 20 calls after 3 warm-up calls, under the GPU lock.
Raw data: `docs/measurements/splitk.json` (dense sweep, error table, MoE rows). Sweep: `crates/gpu/examples/splitk_sweep.rs`.
Weight values are synthetic (f16 scales 0.0625); timings are representative.

## What was built

- **Small path** (B <= 8, Q8_0 / Q4_K / Q5_K / Q6_K): `gemm_b_sksmall*` (partials per K part), and three second stages
  on the same partials: `TwoStage` (grid of row groups x parts, then `gemm_b_splitk_reduce`), `Persistent` (a grid of
  `4 x SMs` blocks loops over the (row group, part) items), `LastBlock` (`gemm_b_skdone`: per-row atomic counter; the
  part that brings it to ks - 1 sums the partials in part order and resets the counter to 0, so no per-launch memset).
  Intra-row reduction is the existing warp-shuffle (`gb_warp_sum`).
- **MMA path** (B > 8): existing `blockIdx.z` split of the mma kernels plus `gemm_b_splitk_reduce` (two-stage).
- **MoE expert GEMVs** (`moe_b`): the f32 GEMV and the mma kernels take `grid.z = ks` parts of K; gate/up write raw
  gate and up partials, down writes raw partials; `mb_gu_sum` (sum, then SwiGLU) and `mb_dn_sum` (sum) reduce them
  for the pairs of the wave's experts only.
- **Dispatch**: `splitk::choose(kind, rows, k, batch, tokens_per_expert)` (dense) and `splitk::choose_moe(kind, rows,
  k, batch)` (experts). Both read measured tables (`TABLE`, `MOE_TABLE` in `crates/gpu/src/splitk.rs`).
- **Scratch**: `splitk::Scratch::new(gpu, stream, max_rows, max_b, max_ks)` allocates once. Bytes =
  `max_ks * max_b * max_rows * 4 + max_rows * 4` (partials + per-row counters, zero at allocation).
  MoE partial buffers are inside `MoeBScratch` (allocated at its construction, `splitk::TABLE_MAX_KS = 8` parts):
  `8 * (2 * np * ff + np * max(d, ff)) * 4` bytes with `np = max_b * 8`; at max_b = 64 that is 25.2 MB, at max_b = 32
  12.6 MB. Dense scratch for qkvz (12288 rows, max_b 32, 8 parts) is 12.6 MB.
- **API for the integration (E12)**:
  - dense: `gemm_b::gemm_b_auto(gpu, &scratch, kind, w, x, y, rows, k, batch, s)` (dispatch via `choose`; ks = 1 is
    exactly `gemm_b`). Lower-level: `gemm_b_small_splitk(gpu, SkVariant, ...)`, `gemm_b_split(gpu, Path::Mma, ...)`.
  - MoE: `moe_b::forward` (dispatch via `choose_moe`), `moe_b::forward_splitk(..., ks_gu, ks_dn, ...)` for explicit parts.
  - All launches allocate nothing; `check_ks` rejects a split that does not hold whole K-quant superblocks.

## Split-K = 1 is unchanged

With the tables empty, the ks = 1 path is bitwise identical to git HEAD: a dump of `gemm_b::gemm_b` (Q8_0, Q4_K, Q5_K,
Q6_K at B = 1, 4, 8, 16, 32) and of `moe_b::forward` (layer 0, B = 8, 16, 32, th = 4 and 0) gives byte-identical output
(30 files, `cmp`). The small kernels now take an explicit X stride with the same arithmetic; the MoE copy of a whole
row is the same contiguous `cp.async` as before.

## Errors and their source

Against the ks = 1 output (dense, all valid (shape, B, ks) pairs with B in {1, 8, 32}): max relative L2 3.0e-7, max
absolute 3.7e-4 (values of order 1 to 100). Against an f64 reference (first 128 rows): split max 2.4e-7, production
path max 3.0e-7. The source is only the f32 summation order: each part sums a shorter run and the parts are added in
a fixed order, so the rounding differs at the level of a few ulp per output. The three small-path variants are bitwise
equal to each other in all 156 comparisons (same partials, same order). MoE against expert-parallel (layer 0, real
weights): relative L2 2.3e-7 to 4.3e-5 (the larger value for ks_gate_up = 8; the f16 mma path contributes the rest).

Quality measure for E12: logit KL and top-1 agreement need a full forward and are measured there. The per-GEMM and
per-layer errors above are at the f32 rounding level, so no split is rejected on quality.

## Best split per shape and B (dense)

Speed-up is production (ks = 1) time over the best split; GB/s on the weight bytes of the call. Only entries with a
gain of at least 5% are in `TABLE`; others stay on ks = 1.

| shape (kind) | B | production ms / GB/s | best | ms | speed-up | GB/s |
|---|---|---|---|---|---|---|
| qkvz 2048->12288 (Q8_0) | 1 | 0.0379 / 706 | none (ks 2 x0.93) | | | |
| | 8 | 0.0963 / 278 | none (ks 2 x0.91) | | | |
| | 16 | 0.0881 / 304 | mma ks 8 | 0.0789 | 1.12 | 339 |
| | 24 | 0.0963 / 278 | mma ks 2 | 0.0881 | 1.09 | 304 |
| | 32 | 0.0973 / 275 | mma ks 2 | 0.0901 | 1.08 | 297 |
| attn/linattn out 4096->2048 (Q8_0) | 1 | 0.0154 / 580 | none | | | |
| | 4 | 0.0317 / 281 | small ks 2 last-block | 0.0287 | 1.11 | 311 |
| | 16 | 0.0666 / 134 | mma ks 4 | 0.0307 | 2.17 | 290 |
| | 32 | 0.0747 / 119 | mma ks 4 | 0.0358 | 2.09 | 249 |
| attn q 2048->8192 (Q8_0) | all | 0.026-0.066 / 272-696 | none (best x0.85-0.89) | | | |
| k, v and shared gate/up 2048->512 (Q8_0) | 2 | 0.0082 / 136 | small ks 4 last-block | 0.0072 | 1.14 | 155 |
| | 4 | 0.0113 / 99 | small ks 2 last-block | 0.0092 | 1.22 | 121 |
| | 8 | 0.0154 / 73 | small ks 4 last-block | 0.0113 | 1.36 | 99 |
| | 16 | 0.0317 / 35 | mma ks 8 | 0.0102 | 3.10 | 109 |
| | 32 | 0.0358 / 31 | mma ks 8 | 0.0102 | 3.50 | 109 |
| shared down 512->2048 (Q8_0) | 16 | 0.0106 / 106 | mma ks 2 | 0.0092 | 1.15 | 121 |
| | 32 | 0.0123 / 91 | mma ks 2 | 0.0113 | 1.09 | 99 |
| LM head 2048->248320 (Q6_K) | all | 0.70-2.75 / 146-596 | none (best x0.85-1.00) | | | |

Not split by the table: router (F32; the F32 kernels have no split path), the ssm/beta-alpha and the small
expert-shape GEMVs (the dense sweep of expert shapes is in the JSON; the expert kernels are measured separately below).

Note on the small path: for B <= 8 the production kernel (one warp per row, no partials) is the fastest choice in most
cases. Over the 44 (shape, B in {1, 2, 4, 8}) cases, the best small-path split beats production in 14, all with the
last-block variant; the table takes those that gain at least 5% (attn out B = 4; k/v and shared gate/up B = 2, 4, 8).
Splitting adds a second pass over the partials, which costs more than the extra row-level parallelism on these shapes.

## Expert-parallel vs split-K (moe_b, layer 0, resident experts, real weights)

Expert-parallel = production (one block per expert, `ks_gate_up = ks_down = 1`). Times in ms per MoE call; GB/s on the
bytes of the touched experts; `rel-L2` against expert-parallel.

| B | expert-parallel | gate/up ks 2 | gate/up ks 4 | gate/up ks 8 | down ks 2 |
|---|---|---|---|---|---|
| 8 | 0.4014 (242 GB/s) | 0.4229 (x0.95) | 0.4792 (x0.84) | 0.6053 (x0.66) | 0.4782 (x0.84 with gate/up 2) |
| 16 | 0.8827 (174 GB/s) | 0.8069 (x1.09, 191 GB/s) | 0.8491 (x1.04) | 1.0363 (x0.85) | 0.8796 (x1.00) |
| 32 | 1.2974 (188 GB/s) | 1.1919 (x1.09, 204 GB/s) | 1.3220 (x0.98) | 1.6364 (x0.79) | 1.3353 (x0.97) |

Result: the expert GEMVs gain only at B = 16 and 32 on gate/up (9%), and never on down (its K = 512 holds two
superblocks, so ks = 2 is the only split and it loses). At B = 8 the expert-parallel layout wins: each expert has
about two pairs, so there is no work to split. The MoE table (`MOE_TABLE`) therefore splits gate/up only, for B in
16..32, ks = 2.

## Dispatch tables

`TABLE` (dense, `choose`), from the rows above:

| kind | rows | K | B range | ks | variant |
|---|---|---|---|---|---|
| Q8_0 | 12288 | 2048 | 16 | 8 | mma two-stage |
| Q8_0 | 12288 | 2048 | 24-32 | 2 | mma two-stage |
| Q8_0 | 2048 | 4096 | 4 | 2 | small last-block |
| Q8_0 | 2048 | 4096 | 16-32 | 4 | mma two-stage |
| Q8_0 | 512 | 2048 | 2 | 4 | small last-block |
| Q8_0 | 512 | 2048 | 4 | 2 | small last-block |
| Q8_0 | 512 | 2048 | 8 | 4 | small last-block |
| Q8_0 | 512 | 2048 | 16-32 | 8 | mma two-stage |
| Q8_0 | 2048 | 512 | 16-32 | 2 | mma two-stage |

`MOE_TABLE` (`choose_moe`): Q4_K and Q5_K, rows 512, K 2048, B 16-32, ks 2 (two-stage).

## Persistent and last-block variants

Small path only (B <= 8), 44 (shape, B) cases. Best small-path variant per case: last-block 19 (14 faster than
production, 5 slower), two-stage 19 (all slower), persistent 6 (all slower). Counts from
`docs/measurements/splitk.json`. All three variants give bitwise the same output.

## Limits and open items

- Splits must hold whole K-quant superblocks (256 values): K = 512 (expert down) admits ks <= 2; K = 2048 admits
  ks <= 8 for K-quants on the mma path (16 is not valid there). Invalid splits return an error, they do not run.
- The router (F32) and the F32 / BF16 kernels are not split.
- The Q6_K expert down uses byte-wise staging in the split case (210-byte superblocks are not 16-byte aligned), which
  is slower than the 16-byte path. Its split is not in the table.
- Whole-step effect (step time at B = 24, target 60 ms) is E12's measurement: the forward path does not call the
  dispatcher yet.
