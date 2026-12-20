# E12b fill launch configuration (mapped-10, HEAD 27ca2f8 engine)

Source: `docs/measurements/e12b_fill_grid.json`. Patch: `docs/measurements/e12b_fill_grid.patch` (grid-only, against HEAD; rebuild the cubin with `kernels/cuda/build.sh`).

| grid | fill BW alone GB/s (median, min-max) | expert_cache2 test | step B=8 ms | step B=16 ms | step B=24 ms | step B=32 ms | shared/layer B=24 ms |
|---|---|---|---|---|---|---|---|
| 0 | 5.74 (4.4-8.0) | PASS | 50.4 | 86.6 | 106.3 | 142.9 | 3.415 |
| 1 | 7.63 (5.9-9.0) | PASS | 49.3 | 81.1 | 100.0 | 123.7 | 0.336 |
| 2 | 8.88 (6.7-11.8) | PASS | 47.4 | 76.4 | 93.8 | 116.9 | 0.350 |
| 4 | 11.07 (6.6-12.1) | PASS | 47.5 | 77.0 | 93.9 | 120.4 | 0.379 |
| 8 | 9.77 (6.8-11.6) | PASS | 47.1 | 74.8 | 91.8 | 114.9 | 0.419 |
| 16 | 9.39 (5.8-11.4) | PASS | 47.0 | 74.6 | 91.2 | 114.9 | 0.507 |
| 32 | 5.49 (4.1-6.8) | PASS | 47.6 | 79.3 | 98.3 | 129.8 | 0.838 |
| no fill | - | - | 41.1 | 55.3 | 67.8 | 76.8 | 0.332 |

Chosen: grid 4 (fill 11.1 GB/s alone, above the 10 GB/s bar, and the shared stage at B=24 falls from 3.4 to 0.38 ms per layer). B=24 step 106 to 94 ms; B=32 143 to 120 ms. Grid 16 gives a slightly lower B=24 step but a slower shared stage and a slower fill. Grid 32 is worst on both counts.

