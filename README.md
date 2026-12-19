# Context Residual Memory: replacing a long context with a short context plus a sparse external memory

This repository contains a minimal experiment that tests whether the effect of a long context (8.5K tokens) on a
language model's answers can be reproduced with a short context (about 550 tokens) plus a small external memory of
**context residuals**.

A context residual at a token is the difference between the teacher's log-probabilities (the model with the full
document) and the student's log-probabilities (the same weights with only a short window). The residual is stored
sparsely (top-K positive and top-K negative entries) and added to the student's logits when the matching question is
answered.

No weights are changed and no training is done.

## Summary of results

- **Model**: Qwen4-35B-A3B, UD-Q4_K_XL GGUF (4-bit, 34 GB), run with llama.cpp. The MoE expert weights are kept on the
  CPU (about 32 GB of system RAM); the rest is on an RTX 3090 (about 3.5 GB of VRAM).
- **Document**: a synthetic facts document of 8,565 tokens (pseudo-names, project codes, budgets, ports, leads,
  companies, dates). None of this is in pretraining data.
- **Key result**: a sparse residual memory built from question-answer pairs restores most of the long-context answers
  from a short context, and it generalizes to reworded questions.

| Condition | Built questions | Reworded questions | Unseen entities | Same entity, other attribute |
|---|---|---|---|---|
| Long context (8.5K) | 0.975 | 0.975 | 1.000 | 0.925 |
| Short context (~550 tokens) | 0.050 | 0.050 | 0.075 | 0.125 |
| Short + residual memory (`ent_attr` key, alpha = 2.0, K = 32) | **0.900** | **0.850** | 0.075 | 0.125 |
| Short + standard RAG (same source, keyword lines) | 1.000 | 1.000 | 1.000 | 1.000 |

Exact match over 40 questions per kind. Memory residuals were built only from the built questions. The residual memory
does not fire on unseen entities or on other attributes of the same entity (zero false accepts for `ent_attr`).

![Qwen4 results](figures/engram_qwen4.png)

*Left: injection strength alpha for each key (solid = built questions, dashed = reworded questions). Center: number of
stored entries per step K. Right: memory size per fact against the 286 MB state of the 8.5K context (log scale).*

### Memory size

- One record (5 to 6 answer steps, K = 32, fp16) is about **0.8 KB**; with int4 values it is about **0.6 KB**.
- The 40 built questions need about 32 KB in total.
- The llama.cpp state of the 8.5K teacher context is **286 MB**.

### Capacity and quantization

| K | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| Built questions | 0.85 | 0.875 | 0.90 | 0.90 | 0.90 |
| Reworded questions | 0.80 | 0.80 | 0.85 | 0.875 | 0.875 |

At K = 32, fp16, int8 and int4 give the same exact match (0.90 / 0.85). The bytes per record are 800, 650 and 570.

### Retrieval keys

| Key | Behaviour |
|---|---|
| `ent` (project code only) | Fires on the same entity's other attributes: 1.0 false accepts on the "other attribute" questions |
| `ent_attr` (code + attribute) | No false accepts; the best key |
| `comb` (`ent_attr` + cosine gate) | Same as `ent_attr` in this setting |
| `fin` (final hidden state, centred) | Poor separation (calibration J = 0.06); fails on reworded questions |

### Speed (llama.cpp, same GGUF, CPU-offloaded experts)

- Teacher prefill of the 8.5K document: about 203 tokens/s.
- Decode (median over RAG prompts): about 27 tokens/s.
- The injection cost (one sparse vector add per answer step over a 248K-entry logit vector) was not timed separately.

## Earlier run on Qwen3-8B (BF16, Hugging Face)

Same protocol, 34 questions per kind. The `ent_attr` key with alpha = 1.0 raised the built questions from 0.05 to 0.625
and the reworded questions from 0.05 to 0.25. Unseen questions were unchanged. The Qwen4 run is stronger, which
suggests the effect depends on the model.

## What was not done

These parts of the research plan are **not** implemented or measured yet:

- Question-independent memory (residuals built from the document alone). A first C++ tool
  (`experiment/pos_resid.cpp`) is included, but it has been compiled and not validated.
- Hidden-state residuals and layer-wise injection (25%, 50%, 75%, final, multi-layer).
  llama.cpp's eval callback has not been wired up.
- Composition of memories (e.g. person → company → location) and temporal updates.
- Automatic retrieval compared with Oracle retrieval, and semantic-embedding keys.
- 200 or more questions per condition and multiple random seeds. Each kind here has 40 questions and one seed.
- Full timing of TTFT, retrieval time and injection time.
- Contradictory-information and "inference from memory" tests.

## Files

- `experiment/data.py`: synthetic facts document and question sets.
- `experiment/make_jobs.py`: builds the input for the C++ teacher-forcing tool, using the Qwen4 chat template.
- `experiment/tf_dump.cpp`: llama.cpp program that dumps teacher and student log-probabilities and the final hidden state
  for each question (prefix states are saved once and restored per question).
- `experiment/tok_list.cpp`: vocabulary-only tokenizer used to turn gold answers into token IDs.
- `experiment/analyze_q4.py`, `experiment/run_q4.py`, `experiment/sweep_q4.py`: residual memory construction, retrieval
  keys, injection, and the K and quantization sweeps.
- `experiment/exp.py`, `experiment/run.py`: the earlier Qwen3-8B experiment (Hugging Face Transformers).
- `experiment/pos_resid.cpp`: position-indexed residual tool (not validated yet).
- `results/`: JSON result files and `RESULTS_engram.md`.

## Reproduce

1. Download `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`) and build llama.cpp (master) with CUDA.
2. Build the tools against the llama.cpp build:
   `g++ -O2 -std=c++17 -I llama.cpp/include -I llama.cpp/ggml/include -o tf_dump experiment/tf_dump.cpp -L llama.cpp/build/bin -lllama -lggml -lggml-base`
3. `python experiment/make_jobs.py`, then `./tf_dump <model.gguf> jobs.bin dump_q4.bin`.
4. `python experiment/run_q4.py` and `python experiment/sweep_q4.py`.

The HF-based Qwen3-8B experiment uses `experiment/exp.py` and `experiment/run.py`; they expect the Qwen3-8B weights at a local path.
