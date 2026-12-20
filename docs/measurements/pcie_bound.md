# E1 PCIe bound and overlap (mapped-10, forward_b)

Source: `docs/measurements/pcie_bound.json`, example `crates/gpu/examples/e1_pcie.rs`. Byte-model numbers are labelled (byte model); everything else is measured. Lock held only for the GPU run.

| B | waves | step ms (timed) | tok/s | pairs/layer/step | unique experts | hit rate | misses/step | PCIe MB/step (byte model) | fill BW GB/s (measured, median) | PCIe serial ms (byte model) | fill_wait ms (profile, perturbed) | overlap hidden (byte model) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 15.28 | 65.4 | 8 | not measured | 0.856 | 11.5 | 26.5 (byte model) | 7.26 | 3.6 (byte model) | 0.02 | 1.00 (byte model) |
| 8 | 1 | 50.84 | 157.4 | 64 | not measured | 0.956 | 27.9 | 64.2 (byte model) | 6.39 | 10.0 (byte model) | 0.02 | 1.00 (byte model) |
| 16 | 1 | 89.87 | 178.0 | 128 | not measured | 0.946 | 69.1 | 159.0 (byte model) | 5.30 | 30.0 (byte model) | 0.03 | 1.00 (byte model) |
| 24 | 2 | 112.47 | 213.4 | 192 | not measured | 0.976 | 91.3 | 210.2 (byte model) | n/a | n/a | 1.58 | n/a |
| 32 | 2 | 267.57 | 119.6 | 256 | not measured | 0.963 | 189.3 | 435.8 (byte model) | n/a | n/a | 1.20 | n/a |

## Counter note (measured)

At B=1, 8, 16 hits+misses per step equals B x 8 x 10 exactly (for example B=8: 612.1 + 27.9 = 640). At B=24 and B=32 (2 waves) hits+misses equals 2 x B x 8 x 10 (B=24: 3748.7 + 91.3 = 3840), so the hit counter counts each pair once per wave. The miss counter is unaffected because each wave fills distinct experts. The hit rates at B=24/32 are therefore computed on a double-counted hit total and are indicative only.

## Per-layer misses (measured, waves = 1 only)

- B=1: mean misses per mapped layer (layers 30..39): 0.50, 0.38, 0.50, 0.38, 0.25, 0.75, 1.00, 0.62, 1.00, 1.12
- B=8: mean misses per mapped layer (layers 30..39): 2.25, 1.88, 2.50, 3.62, 6.12, 4.25, 3.25, 2.88, 3.38, 3.88
- B=16: mean misses per mapped layer (layers 30..39): 5.62, 5.25, 6.62, 7.88, 9.50, 7.75, 6.88, 5.50, 6.00, 7.75

## Stage profile: not reliable in this run

The profile pass in this run reports ple_stage of 123 ms at B=1, while the timed step is 15 ms, and the same stage was 0.03 ms in the E1 sweep profile pass. The stage-sum disagrees with the timed step at every B. The stage marks are therefore not used for the decomposition, and the fill_wait values below are only indicative.

## Not measured (needs source change)

- Unique experts per mapped layer per step: the batched MoE scratch (ids, pairs) and routing trace are not reachable from an example for the batched path. Needs a debug copy in `forward_b.rs` / `moe_b.rs`.
- Expert compute time per layer, transfer wait via CUDA events around `wait_fill`: need events in `moe_b::run` and `expert_cache.rs` (`fill_end` exists but is global).
- Compute-only bound for layers 37-39 (resident copy at the same routing): needs a resident-copy bench at the same routing.
- Decomposition step = resident compute + mapped compute + mapped PCIe wait + other: the resident and mapped compute terms cannot be separated with the current marks, so the decomposition is not completed here.
