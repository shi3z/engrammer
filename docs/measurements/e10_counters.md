# E10 counters (mapped-10, measurement side)

Source: `docs/measurements/e10_counters.json`. Example `crates/gpu/examples/e10_counters.rs` with an instrumented copy of HEAD (`e10.rs`, hooks in `moe_b::run` and `expert_cache::issue`); the working tree is not changed. All numbers are measured unless marked byte model. GPU idle from nsys: see the nsys section if present.

## Per step (mean over 16 steps)

| B | pairs (all mapped layers) | unique experts | misses (fills) | unique hits | PCIe MB (byte model on misses) | GPU compute ms (expert kernels) | PCIe transfer ms (fill events) | transfer wait ms (stall) | critical path ms (MoE chain) | overlap ratio | CPU dispatch ms | OFF step ms | ON step ms | overhead % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 80 | 80.0 | 4.8 | 75.2 | 10.9 | 0.85 | 2.28 | 0.01 | 3.49 | 0.993 | 0.51 | 19.52 | 18.54 | -5.0 |
| 8 | 640 | 424.1 | 28.0 | 396.1 | 64.5 | 5.38 | 10.48 | 0.01 | 16.65 | 0.998 | 1.72 | 84.79 | 77.50 | -8.6 |
| 16 | 1280 | 632.0 | 58.4 | 573.6 | 134.5 | 7.67 | 21.98 | 0.01 | 30.99 | 0.999 | 3.89 | 148.50 | 161.83 | 9.0 |
| 24 | 1920 | 736.5 | 81.9 | 654.6 | 188.6 | 8.75 | 35.73 | 1.19 | 46.56 | 0.963 | 6.57 | 197.34 | 200.16 | 1.4 |
| 32 | 2560 | 904.8 | 191.2 | 713.5 | 440.2 | 10.05 | 75.61 | 1.20 | 88.33 | 0.983 | 8.07 | 414.36 | 313.01 | -24.5 |

Per-pair counters (global, per pair per wave): hits and misses per step are in the JSON; hits double-count at waves = 2 (B >= 24).


## Instrumentation overhead (interleaved, min of 3 OFF/ON blocks)

| B | min OFF step ms | min ON step ms | overhead |
|---|---|---|---|
| 8 | 50.2 | 50.3 | +0.1% |
| 24 | 109.1 | 103.7 | -5.0% |
| 32 | 167.6 | 168.2 | +0.4% |

Spread across the three blocks of one configuration is 2 to 7x (shared GPU), so these numbers only bound the overhead to within about +/-5% at B=8 and B=24. The earlier sequential OFF-then-ON run (table above) is not used for the overhead claim.

## GPU idle (nsys, B=24, timed window of 16 steps)

- Window 1804.5 ms; kernel busy union 1729.7 ms (96%); idle 72 ms (4.0%). Compute-stream-only busy (excluding cache_fill on the copy stream): 1197 ms of 1770 ms (68%).
- Kernel time share: cache_fill (copy stream) 31.7%, gemm_b_mma32_q8_0 16.7%, linattn_b_delta 11.6%, mb_gu_f32 9.0%, mb_gu_mma 8.5%, mb_down_f32 6.2%, mb_q8_rows 3.6%, others below 2.5%.
- Launches per step 1576 (1257 to 2384 across B); the compute stream is gap-bound between kernels (about 36 ms per step of compute-stream idle in this run), not waiting on PCIe (transfer_wait is about 1.2 ms per step).

## Per-unique counts (B=24, mean per step)

- Pairs 1920 (= 24 x 8 x 10); unique experts 736.5; pair/unique duplication 2.61x.
- Misses (fills) 81.9; unique hits 654.6; per-unique hit rate 0.889.
- Global per-pair counter (per pair per wave): 3758 hits per step; this includes the double count at waves = 2.

## Patch

The instrumented copy of HEAD is in `docs/measurements/e10_instrumentation.patch` (new `e10.rs`, hooks in `moe_b::run` cached branch, fill events and `miss_count_ptr` in `expert_cache::issue`, `e10_counters.rs` example). The working tree was not changed.
