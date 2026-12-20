# Quality suite

Harness: `crates/gpu/examples/quality_suite.rs`. Prompts: `docs/quality/prompts.json` (12 main prompts plus 30 exact-answer items).
Raw results: `docs/measurements/quality_suite.json`, `docs/quality/report_baseline.json` (current build, tag `baseline`).
CPU reference (top-20 logits and chosen-token log-softmax per teacher-forced position): `docs/quality/ref/<id>_t<k>.json`.

Phases: `tokens`, `gpu` and `gpu-layers` (GPU, under the lock), `cpu [--only ids]` and `cpu-layers` (CPU, no lock), `report [--tag T]`.

## Method

- GPU: `GpuModel::forward`, greedy, `max_new` 128 (256 for the story continuations). Stops at end-of-generation.
- CPU reference: `Qwen4::forward`, teacher-forced on the GPU token ids for the first 32 decode positions, so each position compares both paths on the same context. The first divergence is the first position where the CPU argmax differs from the GPU token.
- Logit rel = max abs difference / max |CPU logit|. KL = KL(p_cpu || p_gpu) in nats over the full vocabulary. KL16 = first 16 positions.
- Layer rel = max abs / max |reference| (residual after each layer, 5-token ref prompt, llama.cpp dumps in `$CLAUDE_JOB_DIR/tmp/ref5`).
- Checks: exact answer (whole-word match; Unicode subscript digits normalised to ASCII), Python and Rust code run in a sandbox (`timeout`, cleared environment, private directory; Rust built with `rustc --test`), substring context checks for multi-turn and reading prompts. A prompt PASSes only if every applicable check passes and CPU top-1 agrees at every compared position. Prompts with no content check are UNCHECKED (judged by reading), never PASS on end-of-generation alone.

## Results (current build, `baseline`)

| prompt | top-1 agree (32) | first divergence | KL16 max | checks | verdict |
|---|---|---|---|---|---|
| fact1 | 1.000 | none | 3.5e-10 | answer Canberra: yes | PASS |
| fact2 | 1.000 | none | 8.6e-11 | answer Au: yes | PASS |
| fact3 | 1.000 | none | 2.0e-10 | answer 1945: yes | PASS |
| code_py | 1.000 | none | 5.3e-12 | tests: pass (TESTS-OK) | PASS |
| code_rs | 1.000 | none | 5.6e-10 | rustc --test: pass | PASS |
| read_reservoir | 1.000 | none | 2.4e-5 | facts 3/3 | PASS |
| read_release | 1.000 | none | 4.1e-10 | facts 3/3 | PASS |
| multi_plants (3 turns) | 1.000 all turns | none | 2.8e-10 | context 1/2 | FAIL (context) |
| multi_planets (3 turns) | 1.000 all turns | none | 2.9e-10 | context 2/2 | PASS |
| story_lighthouse (256) | 1.000 | none | 1.5e-10 | - | UNCHECKED (reading) |
| story_marsh (256) | 1.000 | none | 1.7e-10 | - | UNCHECKED (reading) |
| ja_tourism | 1.000 | none | 5.0e-10 | - | UNCHECKED (reading) |
| exact01-30 (arith and fact) | 1.000 each | none | max 9.1e-10 (exact03) | 30/30 | PASS |

Exact-answer accuracy: arithmetic 15/15, facts 15/15, short factual 3/3 (after Unicode subscript normalisation; `exact27` answered `H₂O`).

Reading checks (reading prompts): read_reservoir gives "Completed in 1974", "1,140 people", "irrigation intakes of the Corrow valley farms". read_release gives "Partition 37 ... copied again on 6 March ... 10 percent of traffic".

Code: the Python function passes the unit tests (is_prime on 0, 1, 2, 97, 91, 2147483647). The Rust reverse_words compiles under `rustc --test` and passes its #[test].

Multi-turn: `multi_planets` turn 2 answers "Earth is the largest of the four inner planets" (correct; the list was Mercury, Venus, Earth, Mars) and turn 3 is "La Tierra es el planeta más grande..." (uses the earlier answer). `multi_plants` turn 2 names the snake plant, but turn 3's checklist never names it, so the context check fails. The checklist content (water sparingly, bright indirect light, succulent mix, wipe leaves) is plausible, but the plant is not named.

Quality judgement (quoted text):
- ja_tourism: fluent and mostly correct, but one name is garbled: "Shibuya（渋谷）– ヒカルダモシ交差点" (the Shibuya crossing is not called that). The text is cut at 128 tokens. Verdict: one factual error.
- story_marsh: coherent literary prose, e.g. "The village had grown quiet. Not silent—there was always the wind off the marsh". No repetition.
- story_lighthouse: coherent and on topic, but it turns the opening into an expository history ("Calder Point is a lighthouse on the Oregon coast, built in 1892") rather than continuing the letter. No repetition.
- Repeated 8-gram fraction over all outputs of 64 or more tokens: 0.000 (no repetition loops).

## Layer table (5-token ref prompt, `l_last_<L>.bin`)

- Layer 0: GPU vs ref rel 1.062e-2; CPU vs ref rel 1.0618e-2. The CPU path, an independent implementation, shows the same error, so the 1.06% is a property of the reference dump (activation quantisation), not of the GPU path.
- Across layers 0..39: max GPU-vs-ref rel 5.42e-2 and max CPU-vs-ref rel 5.42e-2 (identical to each other); the errors grow with depth as expected for quantised reference activations.
- GPU vs CPU: max rel 3.57e-6 (max abs 4.5e-6), at layer 0. No layer exceeds 1e-4. The GPU and CPU paths match to better than 1e-4 at every layer.

## Limits and open items

- Expert-selection agreement is not measured. The GPU exposes `routing_trace`, but the CPU `Trace` has no route field, and `crates/model` is outside this harness. This needs a route hook on the CPU side.
- The reference stores top-20 logits and chosen-token log-softmax only. Full-vocabulary KL cannot be recomputed from the stored reference without storing full distributions (about 0.9 GB for this suite).
- There is no separate FP32 high-precision reference. The CPU path is f32, so a class B (summation order) gate cannot be measured against an independent high-precision reference yet.
- Teacher-forced GPU runs are not a separate pass: the greedy GPU run already uses the same token sequence the CPU is fed.
- CPU runs are single-threaded (about 4 s per token). The full suite took about 1 hour on 8 processes.
