# Split-K integration into the batched decode step (E12 / integration B)

Scope: `crates/gpu/src/forward_b.rs` (batched step), `crates/gpu/src/forward.rs` (profiling hook rename only),
`crates/gpu/examples/step_breakdown.rs` (new), `docs/measurements/integration_b.json` (new). Kernels, `moe_b.rs`,
`splitk.rs`, `gemm_b.rs` and `expert_cache.rs` are not changed. Raw numbers: `docs/measurements/integration_b.json`.
Device RTX 3090 (sm_86). Nothing here is committed.

## What changed

- Every dense projection of the batched step goes through `gemm_b_auto` with one `splitk::Scratch`: qkvz, ba, linear
  out, q/k/v/o, the indexer q/k projections, the hc mix projections (no table entry, so ks = 1), and the LM head (no table
  entry, ks = 1). The scratch is allocated in `prepare_batched`, sized for the largest table entry (rows 12288,
  ks 8, B = `max_b`), so 12.6 MB at max_b 32. It is allocated after `open`, not at `open`, because the batch capacity is
  only known at `prepare_batched`.
- `ENGRAMMER_SPLITK=0` (or `set_splitk(false)`) routes the dense GEMMs to `gemm_b`, the pre-integration path, in the same
  binary. Used for the before/after numbers. ks = 1 is `gemm_b` by construction (`gemm_b_auto`).
- `ENGRAMMER_DENSE_TILE=1` (or `set_dense_tile(true)`, measurement only) sends dense GEMMs at B > 8 to `Path::Tile`.
- Stage timing has two modes: the existing sync mode (`set_profiling`, host time per stage) and an event mode
  (`set_event_profiling` / `take_event_profile`) that records CUDA events on the compute stream without a host sync.
  The reference path in `forward.rs` (`decode_batch`) keeps the sync helper `mark_sync`, so its behaviour is unchanged.
- Expert GEMMs: already dispatched by `moe_b` through `splitk::choose_moe` before this work (HEAD). Not changed.

## Not done: shared expert

The shared expert GEMMs (2048 to 512 gate/up, 512 to 2048 down) are issued inside `moe_b.rs` (`shared_stage`, the
`q8_rows` closure, line 339) as a plain `gemm_b` call. They are therefore not split. The table has entries for these
shapes (B16 to 32), so the change to make is one line in `moe_b.rs` (call `gemm_b_auto` with a scratch), which is a kernel
file and was out of scope. Expected effect follows from the table (x1.07 to 3.5 per shape at B16 to 32), not measured here.

## Identity and quality

- `forward_b_gpu` (`batched_step_matches_decode_batch`, `--ignored`, Split-K on): PASS. Token ids equal to
  `decode_batch` at every step, and relative logit difference below the test's 1e-3 bound.
- `memplan2_gpu` (`b8_decode_ids_match_pre_change_build`, `--ignored`, Split-K on): PASS. B = 8 token ids equal to the
  pre-change build.
- Quality gate (98 tokens): not run for this change. `quality_gate` drives the single-sequence `forward` path, which does
  not call the batched step, so Split-K cannot change its output. (Stated as a reasoning result, not a measurement.)
- Logits, split against unsplit (same binary, `step_breakdown logits`, B = 8, 128 expert slots, two lockstep groups fed the
  same teacher-forced tokens from `multi_planets_t0`):
  - steps 0 to 16: relative L2 at most 2.4e-4, max abs 3.2e-3;
  - over 63 steps the largest relative L2 is 2.40e-2 at step 20 (max abs 0.373). It decays to 1.9e-4 by step 60. The
    spike is consistent with a discontinuous MoE routing choice at one layer for one token, but this was not checked per
    layer;
  - KL against the CPU reference (top-20, renormalised, 32 recorded positions): split on mean 9.13e-6 (max 2.92e-4),
    split off mean 9.12e-6 (max 2.92e-4). Argmax of split and unsplit agree at 31 of 31 positions.

## Before and after

Specified configuration (mapped 10, automatic expert slots, fill on), `decode_sweep`, three runs each, alternated:

| B | before (ENGRAMMER_SPLITK=0) | after (Split-K) |
|---|---|---|
| 8 | median 42.36 ms/step, 188.9 tok/s (runs 42.35, 42.36, 42.61) | median 42.49 ms/step, 188.3 tok/s (runs 42.24, 42.49, 42.52) |
| 16 | OOM at the 16th sequence (free 525 MiB before, 3 MiB at failure) | same |
| 24, 32 | not reached (sweep stops at the first OOM) | not reached |

At B = 8 there is no measurable change. The specified configuration cannot hold B >= 16 in this build: the 512 MiB
margin is consumed by the sequences (about 60 MiB of linear state each), so the batch does not fit.

Reduced expert slots (128 per mapped layer, a different configuration, used only to get B = 16 and 24 to run; fill on;
`step_breakdown time`, one process per variant, 3 reps of 8 steps, median of the per-step means):

| B | plain (gemm_b) | Split-K (production) | Tile (Path::Tile) | expert misses per step (median) |
|---|---|---|---|---|
| 16 | 74.25 ms, 215.5 tok/s | 72.96 ms, 219.3 tok/s | 123.10 ms, 130.0 tok/s | 62 to 98 |
| 24 | 89.72 ms, 267.5 tok/s | 87.24 ms, 275.1 tok/s | 138.72 ms, 173.0 tok/s | 71 to 104 |

B = 32 was not measured at 128 slots (KV pages ran out in the 20-step run; not repeated).
No-fill step time: not measured. There is no switch that disables the expert fill and `expert_cache.rs` is out of scope.
The expert misses per step above are the fill traffic that the fill-off diagnostic would remove.

## Tensor-core comparison (B = 16, 24)

`gemm_b::pick` selects `Path::Small` only for B <= 8, so above 8 the production choice is `Path::Mma` and there is no
small path to compare against. The only other dense path at B > 8 is `Path::Tile` (f32 FMA), which was measured:

- Mma with Split-K (production) is faster than Tile end to end at both B: 1.69x at B = 16 and 1.59x at B = 24.
- Split-K against plain Mma (ks = 1): 1.8% at B = 16 and 2.8% at B = 24. The B = 16 plain spread (71.8 to 78.1 ms) is
  larger than the gap.
- Kept: the dispatcher's Mma with Split-K.

## Stage breakdown (B = 24, 128 slots, Split-K on, fill on)

CUDA event intervals on the compute stream, 8 steps, no host sync inside the step. Wall time per step (separate pass) 88.06
ms; GPU chain sum 87.07 ms. The intervals are disjoint, so their sum is the chain.

| category | ms/step | share |
|---|---|---|
| MoE experts (router, top-8, group, ptab, issue, fill wait, gate/up, down, combine) | 45.08 | 51.8% |
| linear attention (qkvz, ba, recurrent core, out projection, one mark) | 17.19 | 19.7% |
| hc mixes | 11.64 | 13.4% |
| shared expert | 3.68 | 4.2% |
| full attention | 3.49 | 4.0% |
| LM head | 2.81 | 3.2% |
| PLE (stage 0.39, apply 2.04) | 2.44 | 2.8% |
| residual combine | 0.50 | 0.6% |
| dispatch (host prologue, H2D, d2h) | 0.16 | 0.2% |
| sampling | 0.10 | 0.1% |

Largest single stages: linear attention 17.2 ms, MoE gate/up 16.7 ms, MoE fill wait 15.8 ms, hc mixes 11.6 ms, MoE down
9.1 ms. The fill wait is the expert fill stalling the MoE, and it is not in the 50 ms no-fill target, which this run does
not measure. The linear-attention mark covers four kernels and is not split further.
