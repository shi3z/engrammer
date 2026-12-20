# E1 integrated decode measurement (forward_b)

Source: `docs/measurements/e1_integrated.json` (raw rows), example `crates/gpu/examples/e1_sweep.rs`, figure `docs/measurements/figures/e1_tokps_vs_B.png`.

## Build and active optimisations

- Built from HEAD `a5b1fb9afaef326d464be98f5e4809db06ee9e61` via `git archive` (so the uncommitted `crates/gpu/src/hc.rs` and `docs/measurements/state_fp16.json` in the working tree are NOT part of this build). Only `e1_sweep.rs` was added.
- K1 expert cp.async kernels in `moe_b`: active (`mb_gu_mma`, `mb_down_mma` in `kernels/cuda/moe_b.cubin`).
- K2 GEMM v2 `pick()`: active (`gemm_b_*` cubins, `gemm_b::pick` path selection).
- K3 expert cache per-pair path: active (`moe_b::forward_cached`, 3 or 10 mapped layers).
- **Not applied:** `docs/patches/expert_cache_batch_plan.diff` (K3 batch plan). Its commit message says the measured batched fill is slower, so the caller patch is not applied.

## Protocol

Context 64 tokens, 16 warm-up steps, 16 timed steps, 8 separate profile steps (stage timing, not in the timed numbers). Per configuration one process under one `flock gpu.lock` hold; lock wait is excluded because timing starts after the model is open. GPU is shared: another process held 10.7 GB at the start and 3.9 GB later, so free memory is not identical between runs.

## Table: total decode throughput (measured)

| mapped | B | tok/s total | tok/s per seq | ITL p50 ms | ITL p95 ms | free after prepare MiB | used MiB | free >= 512 | launches/step | syncs/step | cache hits/step | cache misses/step | PCIe bytes/step (misses x 2,301,952 B) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 1 | 69.0 | 69.0 | 12.6 | 20.8 | 339 | 23808 | no | 1257 | 1.0 | 20.3 | 3.7 | 8.49 MB |
| 3 | 2 | 67.8 | 33.9 | 31.0 | 53.5 | 279 | 23868 | no | 1449 | 1.0 | 41.2 | 6.8 | 15.5 MB |
| 3 | 4 | 158.1 | 39.5 | 25.3 | 27.4 | 159 | 23988 | no | 1833 | 1.0 | 89.0 | 7.0 | 16.1 MB |
| 3 | 8 | OOM | | | | 399 at prepare, 3 at failure | | | | | | | |
| 10 | 1 | 72.3 | 72.3 | 13.3 | 17.4 | 2291 | 21856 | yes | 1285 | 1.0 | 68.5 | 11.5 | 26.5 MB |
| 10 | 2 | 101.6 | 50.8 | 19.6 | 22.1 | 2231 | 21916 | yes | 1442 | 1.0 | 140.8 | 19.2 | 44.3 MB |
| 10 | 4 | 142.2 | 35.5 | 28.3 | 31.1 | 2111 | 22036 | yes | 1756 | 1.0 | 299.0 | 21.0 | 48.3 MB |
| 10 | 8 | 124.2 | 15.5 | 54.4 | 136.6 | 1871 | 22276 | yes | 2384 | 1.0 | 612.2 | 27.8 | 64.0 MB |
| 10 | 16 | 120.8 | 7.6 | 108.8 | 242.0 | 1391 | 22756 | yes | 1450 | 1.0 | 1210.9 | 69.1 | 159.1 MB |
| 10 | 24 | **163.5** | 6.8 | 120.5 | 214.9 | 911 | 23236 | yes | 1576 | 1.0 | 3748.6 | 91.4 | 210.5 MB |
| 10 | 32 | 102.0 | 3.2 | 266.9 | 761.1 | 425 | 23722 | **no** | 1632 | 1.0 | 4930.3 | 189.7 | 436.7 MB |

PCIe bytes are measured misses times the expert-pair size. Every layer's pair size is 2,301,952 B (min = max in the CONFIG line), so the byte figure is exact for this model. Cache hits and misses are measured from the device counters on the real timed steps.

Per-step ITL here is the host wall time of `decode_step_batched`, including its single sync.

## Stage breakdown (host-synced marks, ms per step, from the separate profile pass)

Stage hooks sync the stream at each boundary, so these are host wall times with sync overhead, not CUDA-event times. Resident and mapped MoE layers share the same mark names at B > 8, so the MoE sub-stages cannot be split by layer type. `issue` and `fill_wait` appear only on mapped layers.

| stage | mapped 3 B=1 | mapped 3 B=4 | mapped 10 B=1 | mapped 10 B=8 | mapped 10 B=24 |
|---|---|---|---|---|---|
| hc_mix (attn and ffn) | 2.76 | 4.31 | 2.60 | 6.58 | 13.03 |
| lin_attn | 2.79 | 5.69 | 2.66 | 10.05 | 20.37 |
| full_attn | 1.09 | 1.50 | 1.02 | 3.29 | 4.80 |
| MoE (moe legacy, or router+group+ptab+shared+gate_up+down+combine) | 3.85 | 9.24 | 2.87 (resident legacy 'moe'); mapped marks: shared 2.13, gate_up 0.45, down 0.39, router 0.09, top8 0.15, group 0.06, issue 0.14, combine 0.11 | 14.87 (resident legacy 'moe'); mapped marks: shared 7.98, gate_up 3.73, down 1.78, issue 0.39, router 0.15, top8 0.17, group 0.07, combine 0.15 | 27.33 shared + 21.02 gate_up + 9.93 down + 1.44 issue + 1.17 fill_wait + 0.66 combine |
| head (LM head) | 0.73 | 1.39 | 0.70 | 2.52 | 3.10 |
| sample | 0.10 | 0.09 | 0.10 | 0.10 | 0.10 |
| ple_stage (host PLE staging) | 0.03 | 0.08 | 0.03 | 42.31 | 96.48 |
| stage sum vs timed step | 13.2 vs 14.5 | 26.0 vs 25.3 | 14.1 vs 13.8 | 95.7 vs 64.4 | 205.2 vs 146.8 |

Caveat: at B >= 8 the stage sum is inconsistent with the timed step (B=8: 95.7 vs 64.4 ms; B=16: 237 vs 133 ms). The profile pass is a separate set of steps, so the breakdown at B >= 8 is not reliable. At B <= 4 the sums agree with the timed step to within 1 to 2 ms.

## Critical path (best configuration: mapped 10, B=24)

- Largest stage by host time at B=24: `ple_stage` (96 ms of 147 ms timed step on this sweep). It is CPU-side PLE staging before the first GPU stage. The conclusion is only as good as the profile pass, which is inconsistent at this B.
- Next: MoE expert gate_up plus shared expert ~48 ms, linear attention 20 ms, hc_mix 13 ms, full attention 5 ms, head 3 ms.
- GPU kernel time versus CPU launch or wait time: not separated. The `launches/step` (1576) and `syncs/step` (1.0) counters are measured; `nsys` was not run for this sweep, so the split is not measured.

## Comparison with earlier numbers (same B, same ctx)

- 164 tok/s best of the earlier sweep: `decode_sweep_out/out_10.txt` B=24 measured 163.6 tok/s. E1 gives 163.5 tok/s, so the best point reproduces.
- 188 tok/s at B=8 (mapped 3, earlier `final_m3.log`): with the other tenant absent the device used 24098 MiB, so only ~49 MiB was free. E1 OOMs at B=8 under the current tenant (399 MiB free after prepare). Not reproducible under current GPU contention.
- B=8 mapped 10: earlier 146.4 (`decode_sweep_out`) and 172.1 (`final_m10.log`); E1 124.2. The spread between earlier runs is about 15 to 20 percent, so the change cannot be attributed to a code change. The earlier builds were not verified against HEAD.

## Best configuration with >= 512 MiB free, and the gap

- Best measured total throughput with >= 512 MiB free: mapped 10, B=24, **163.5 tok/s**. Gap to 400 tok/s is 236.5 tok/s, a factor of 2.45.
- No mapped-3 point meets the 512 MiB free criterion (B=1 already has 339 MiB free).

## Requested extras (coordinator): status

- Registers and shared memory per kernel (measured, `cuobjdump --dump-resource-usage`): moe_b `mb_gu_mma` 125 regs, 27648 B shared; `mb_down_mma` 72 regs, 18432 B shared; `mb_gu_f32` 69 regs, 0 shared; `mb_down_f32` 61 regs, 0 shared. gemm_b Q8_0 MMA variants 128 to 164 regs and 41 to 47 KB shared for the 32 to 64 batch variants; Q4_K 79 to 171 regs. fullattn_b `fab_attn` 112 regs, 8256 B shared. linattn_b `linattn_b_delta` 255 regs (with 56 B stack).
- Achieved occupancy (blocks per SM): NOT measured. No driver-API occupancy query was added and no ncu run was done.
- DRAM bytes moved: NOT measured (Nsight Compute counters not collected). The byte model with measured time is not computed in this write-up.
- Compute-only bound for mapped layers 37-39 (resident-copy path at the same routing): NOT measured.
- Expert duplication rate and expert bytes read at B=24/32 from the real decode counters: NOT measured. The sweep reports cache hits and misses per step, but not unique experts per step. This needs a counter in src (`moe_b::forward_cached`), which I have not added.

## Figure

`docs/measurements/figures/e1_tokps_vs_B.png`: total tok/s vs B, both configurations. Filled markers are points with >= 512 MiB free after prepare.
