# E11 stage critical path (mapped-10, HEAD c2f726c engine)

Source: `docs/measurements/e11_stage_chain.json`. Stage times are CUDA events on the compute stream (one stream, so the chain is the critical path and nothing is added twice). Plain step times are from blocks with the recorder off. The two reps differ by the shared GPU, so ratios are reported next to absolute ms.

## Stage chain per B (mean over reps and steps; GPU chain ms, share of chain, CPU-limited estimate)

### B = 8

| class | GPU chain ms | share | host enqueue ms | CPU-limited ms (est.) |
|---|---|---|---|---|
| prologue | 0.13 | 0.003 | 0.13 | 0.00 |
| PLE | 0.94 | 0.018 | 0.40 | 0.00 |
| linear attention | 9.18 | 0.179 | 0.53 | 0.00 |
| full attention | 3.27 | 0.064 | 1.15 | 0.00 |
| hyper-connections | 5.93 | 0.115 | 3.59 | 0.00 |
| MoE (mapped, cache) | 29.53 | 0.575 | 15.86 | 0.00 |
| LM head | 2.32 | 0.045 | 0.03 | 0.00 |
| sampling | 0.09 | 0.002 | 0.01 | 0.00 |

Chain total (GPU, compute stream) 51.39 ms; plain step 51.84 ms (reps 52.0, 53.1, 50.3).

### B = 16

| class | GPU chain ms | share | host enqueue ms | CPU-limited ms (est.) |
|---|---|---|---|---|
| prologue | 0.17 | 0.002 | 0.16 | 0.00 |
| PLE | 1.75 | 0.019 | 0.64 | 0.00 |
| linear attention | 14.24 | 0.155 | 2.15 | 0.00 |
| full attention | 4.03 | 0.044 | 3.91 | 0.00 |
| hyper-connections | 10.42 | 0.113 | 8.16 | 0.00 |
| MoE (mapped, cache) | 58.59 | 0.638 | 12.99 | 0.00 |
| LM head | 2.57 | 0.028 | 0.04 | 0.00 |
| sampling | 0.10 | 0.001 | 0.01 | 0.00 |

Chain total (GPU, compute stream) 91.86 ms; plain step 92.04 ms (reps 85.5, 93.2, 97.4).

### B = 24

| class | GPU chain ms | share | host enqueue ms | CPU-limited ms (est.) |
|---|---|---|---|---|
| prologue | 0.23 | 0.002 | 0.21 | 0.00 |
| PLE | 2.57 | 0.023 | 0.91 | 0.00 |
| linear attention | 18.32 | 0.161 | 2.33 | 0.00 |
| full attention | 4.70 | 0.041 | 4.00 | 0.00 |
| hyper-connections | 11.71 | 0.103 | 10.59 | 0.00 |
| MoE (mapped, cache) | 73.29 | 0.645 | 18.41 | 0.00 |
| LM head | 2.77 | 0.024 | 0.66 | 0.00 |
| sampling | 0.10 | 0.001 | 0.01 | 0.00 |

Chain total (GPU, compute stream) 113.68 ms; plain step 114.43 ms (reps 112.5, 112.4, 118.4).

### B = 32

| class | GPU chain ms | share | host enqueue ms | CPU-limited ms (est.) |
|---|---|---|---|---|
| prologue | 0.28 | 0.002 | 0.25 | 0.00 |
| PLE | 3.40 | 0.020 | 1.18 | 0.00 |
| linear attention | 22.42 | 0.132 | 2.90 | 0.00 |
| full attention | 5.05 | 0.030 | 4.52 | 0.00 |
| hyper-connections | 11.96 | 0.070 | 12.46 | 0.49 |
| MoE (mapped, cache) | 123.96 | 0.729 | 21.13 | 0.00 |
| LM head | 2.81 | 0.017 | 0.77 | 0.00 |
| sampling | 0.10 | 0.001 | 0.01 | 0.00 |

Chain total (GPU, compute stream) 169.99 ms; plain step 169.77 ms (reps 166.3, 167.8, 175.2).

## Budget (400 tok/s needs step <= B/400 s)

| B | budget ms | plain step ms (mean) | factor over budget | gap ms | gap owner (class) | owner gap ms |
|---|---|---|---|---|---|---|
| 8 | 20.0 | 51.8 | 2.59x | 31.8 | MoE (mapped, cache) | 18.0 |
| 16 | 40.0 | 92.0 | 2.30x | 52.0 | MoE (mapped, cache) | 33.1 |
| 24 | 60.0 | 114.4 | 1.91x | 54.4 | MoE (mapped, cache) | 34.6 |
| 32 | 80.0 | 169.8 | 2.12x | 89.8 | MoE (mapped, cache) | 65.6 |


## Reading the MoE critical path (B = 24)

- Chain: step 113.7 ms (GPU, compute stream). MoE class 73.3 ms = shared expert 41.0 + gate_up 18.9 + down 8.8 + lookup/issue 1.3 + router/group/top8 1.8 + fill_wait 1.1 + combine 0.5.
- The fill (copy stream, 35.7 ms in the E10 run) is launched in `issue` (after the lookup) and runs while the compute stream executes the shared expert (41 ms). The compute stream only reaches `fill_wait` after the shared expert; the measured stall is 1.07 ms (fill_wait). Hidden fraction = 1 - stall/fill = 1 - 1.07/35.7 = 0.970 (E10 measured 0.963 at the same B on another run).
- Definition of the overlap ratio: fraction of the fill time that completed before the compute stream needed the expert (i.e. was hidden behind compute). It does not measure what the fill cost: the copy engine and PCIe are occupied for the full fill, and fill writes compete for device memory bandwidth with the shared expert (not separated here). Hidden is not free.
- Reconciling with E10: the E10 MoE span of 46.6 ms (issue to expert end) = lookup + shared + stall + expert kernels in that run. E10 reported expert kernels 8.8 ms, but this run measures gate_up + down = 27.6 ms (rep spread 27.6 to 27.7 ms, so the difference is not run-to-run noise). The E10 expert timing is therefore not consistent with the stage chain; the stage chain is the reference here. The E10 absolute numbers (step 200 ms) were taken under heavier shared-GPU load than this run (step 114 ms).

## Shared expert stage (new finding)

`shared_stage` launches `mb_q8_rows` with grid (rows/8, b, 1): one grid row per token, so the shared-expert Q8 weights are re-read once per token and get no reuse across the batch. Shared stage ms per step: 10.4 (B=8), 30.7 (B=16), 41.0 (B=24), 86.3 (B=32): roughly linear in B. This is the largest MoE term at B >= 16. It lives in `kernels/cuda/moe_b.cu` / `crates/gpu/src/moe_b.rs`, which I have not changed (E8 owns moe_b.cu). Candidate: a batched shared-expert GEMM (`gemm_b`, which reuses weights across rows) in place of the per-token mb_q8_rows.

## Budget interpretation

Budget = B / 400 s (B=8 20 ms, B=16 40 ms, B=24 60 ms, B=32 80 ms). Gap owner by the proportional rule (stage time minus its share of the chain times the budget): MoE (mapped, cache), with the shared expert as the largest term inside it. Stage shares are the stable quantity: MoE 58% (B=8), 64% (B=16), 65% (B=24), 73% (B=32); linear attention 13 to 18%; hyper-connections 7 to 12%; full attention 3 to 6%; LM head 2 to 5%; PLE 2%; prologue and sampling under 1%.

## Absolute times and run-to-run spread

Absolute times differ between runs on the shared GPU. The E1 mapped-10 sweep gave 146.8 ms at B=24 (163.5 tok/s), the E10 ON pass 200 ms, and this run 114.4 ms (plain, mean of three blocks). The ratio between stages is stable across the three reps (see per-rep spread above), so the shares are reported alongside absolute ms.
