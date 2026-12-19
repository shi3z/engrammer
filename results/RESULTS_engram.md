# Context Residual memory (Engramer-style sparse corrections), minimal experiment

Model: Qwen4-35B-A3B, UD-Q4_K_XL GGUF (34 GB, 4-bit), llama.cpp (master), MoE experts on CPU, attention/dense on RTX 3090.
(Qwen4 Flash Next is ~180 GB and Qwen3.8-27B ~56 GB in BF16: not runnable on one 24 GB GPU.)
Teacher: 8,565-token facts document (synthetic: pseudo-names, codes, budgets, ports, leads, companies, dates).
Student: last ~26 lines of the same document (566 tokens incl. chat header).
Residual: r_j = log p_T - log p_S on gold answer tokens (teacher forced), top-K/2 positive + top-K/2 negative per step.

## Baselines (exact match, gold answer tokens teacher-forced = greedy-equivalent)
| kind | Long | Short | RAG (same source, keyword lines) |
|---|---|---|---|
| build (asked at construction) | 0.975 | 0.050 | 1.00 |
| para (reworded, not built) | 0.975 | 0.050 | 1.00 |
| unk_attr (same entity, other attribute) | 0.925 | 0.125 | 1.00 |
| unk (unseen entity) | 1.000 | 0.075 | 1.00 |
| irrelevant (10) | 0.80 | 0.80 | 1.00* |
*RAG irrelevant: answer contains gold string (all 10).

## Memory (K=32, fp16), exact match, matched rate
| key | alpha | build | para | unk_attr | unk | false accept (unk_attr) |
|---|---|---|---|---|---|---|
| ent (code only) | 1.0 | 0.425 | 0.20 | 0.125 | 0.075 | 1.0 |
| ent_attr | 1.0 | 0.925 | 0.55 | 0.125 | 0.075 | 0 |
| ent_attr | 2.0 | 0.900 | 0.85 | 0.125 | 0.075 | 0 |
| comb (ent_attr + cos) | 2.0 | 0.900 | 0.85 | 0.125 | 0.075 | 0 |
| fin (last hidden, centred) | 1.0 | 0.925 | 0.025 | 0.125 | 0.025 | 0.12 on unk |
Calibration (entities 40-47): fin tau 0.765 (J=0.06, poor separation); comb = entity+attribute gate.

## Capacity (ent_attr, alpha 2.0)
K=8/16/32/64/128: build 0.85/0.875/0.90/0.90/0.90; para 0.80/0.80/0.85/0.875/0.875.
Quantization at K=32: fp16/int8/int4 identical exact match (0.90 / 0.85); bytes per record 800 / 650 / 570.

## Size
One record (5-6 answer steps, K=32, fp16): ~0.8 KB. 40 build questions: ~32 KB total.
Teacher state for the 8.5K context (llama.cpp seq state): 286 MB. Record bytes are not comparable to tokens; the
comparison is the bytes needed to reproduce the answer behaviour (~1 KB per fact question) vs the KV/state of the context.

## Speed (llama-server, same GGUF, CPU MoE)
Teacher prefill 8.5K tokens: 203 tok/s (llama-tokenizer dump run). Decode median 27 tok/s (RAG prompts).
Injection cost per decode step: one sparse vector add over the 248K vocab logits (not separately timed).

## Qwen3-8B (BF16, HF, earlier run, same protocol)
Build 0.05 short -> 0.625 at alpha 1.0 (ent_attr), paraphrase 0.25; unk unchanged. alpha 2 not run.

## Not done / limits
- No hidden-state keys from middle layers (llama.cpp dump only gives final-layer embedding); mid-key baseline missing for Qwen4.
- Counterfactual, composition, inference-from-memory, contradiction tests not run yet.
- RAG is a keyword-based retrieval with the entity code (near-oracle); it wins on accuracy.
- Teacher-forced EM stands in for greedy decoding (identical when all steps match the gold path).
- Engramer library was not used directly; the residual store and key matching are implemented here (its ideas: sparse suffix corrections, prompt index with entity keys).
- Single seed, 40 questions per kind: differences of one question (0.025) are not significant.
