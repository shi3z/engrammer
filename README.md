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

---

## Update: hidden-state residuals, Oracle checks, and question-independent memory (negative results)

### Implementation (llama.cpp, no weight changes)
- **Capture**: the eval callback (`cb_eval`) reads the residual stream after layer L (`l_last-L`, averaged over the
  four hyper-connection streams). The same tensor is used for capture and injection.
- **Injection in the graph**: Qwen4's graph adds a per-layer control vector to the residual stream after each layer
  (`build_cvec`, a `ggml_add`). `llama_set_adapter_cvec` sets this vector before each single-token decode, so the
  delta is added at layer L for the token being decoded (all hyper-connection streams).
- Layers: 10 / 20 / 30 / 39 (the 25%, 50%, 75% and final positions of the 40-layer graph). Layer 39 is the last
  layer whose output tensor is named in the graph (`l_last-40` is not present).
- Tools: `experiment/hidden_state/hid_tool.cpp` (modes `resid`, `gen`, `oracle`). Built against llama.cpp master.

### Results (details: `results/hidden_state/RESULTS_hidden_state.md`)

![Oracle grid and residual norms](figures/fig_oracle_and_norms.png)

*Left: Oracle hidden-state residual (teacher's own answer, same layer, same step). Right: residual norms (log scale).
Fact positions inside the first 512 tokens have exactly zero residual.*

| Experiment | Outcome |
|---|---|
| Long-context residual injected at the final layer (technical check) | Recovers "France" (layer 39, alpha 0.5 to 4). Not a compression result: it uses the long-context run on the same question. |
| Same, at layers 10 / 20 / 30 | Does not recover the answer (layer 30 gives a wrong country) |
| Question-independent residual at fact positions (2, 10, 17), layers 10-39 | Zero residual, no effect |
| Question-independent residual at the document end or middle | Wrong entity (Alice) or no effect |
| Multi-hop composition (summed residuals at positions 2, 10, 17) | No France |
| Standard RAG (three facts in the prompt) | France |

### Conclusions so far
- Residual injection in the residual stream works mechanically, and its effect depends on the layer. The useful
  residual is the one computed for the same question, which is the question-dependent case the research is trying to avoid.
- A question-independent residual built from the document alone does not carry the facts in this setup. Facts that
  are inside the student's window produce zero residual; facts outside it are not represented at the positions where the
  residual is taken.
- Composition by adding residuals failed. RAG succeeded.

### Not done yet
- Automatic retrieval (Oracle first, as requested), intermediate-layer memory with multi-layer injection, the
  temporal-update test, and the 200-question, multi-seed evaluation. The hidden-state tests here are single questions.
- A test where the facts sit outside the window and the residual is taken at a position that asks about them
  (e.g. a later mention of Alice in the document).

### Credits
This repository is an independent implementation. The idea of sparse next-token corrections learned from text and
retrieved by prompt/entity keys comes from **Engramer** by Summer110622 (https://github.com/Summer110622/Engramer),
whose `EngramAdapter`, `PromptIndex` and `ConfidenceGate` are the reference design. Our residual construction (teacher
minus short-context student, hidden-state capture and injection through llama.cpp) is separate code and was not
taken from Engramer's package.

---

## Update: unknown multi-hop questions from a question-independent hidden-state memory (negative result)

Setup: an 8,146-token document with fictional names. The four facts (Mira Sollen works for Varnex Group; Varnex Group
is headquartered in Kelbrin; Kelbrin is in the country of Ostra; the capital of Ostra is Velde) are at the start, outside
the 512-token student window. Later passages mention Mira, Varnex and Kelbrin. The memory is built from the document alone
(hidden-state residual, teacher minus 512-token student, layers 10/20/30/39). Questions are 1- to 4-hop with 10 unseen
phrasings per hop; gold answers are used only for scoring. Details: `results/multihop/RESULTS_multihop.md`.

![Multi-hop results](figures/fig_v4_multihop.png)

| Condition | 1-hop | 2-hop | 3-hop | 4-hop |
|---|---|---|---|---|
| Teacher 8K | 1.0 | 1.0 | 1.0 | 1.0 |
| Keyword RAG | 1.0 | 1.0 | 1.0 | 0.9 |
| Student 512 (no memory) | 0.0 | 0.0 | 0.0 | 0.0 |
| Question-independent hidden residual (all variants tested) | 0.0 | 0.0 | 0.0 | 0.0 |

Failure analysis: injection at the later mention positions changes the text (57 to 100% of answers at alpha 0.5 to 2 with
8 positions summed), but the changed answers are garbled or generic, and a non-entity control produces the same disruption.
Single positions at small alpha change nothing. The residual encodes the document's continuation at that position, not the
fact chain, so summed residuals do not compose a multi-hop answer.

The Oracle (same-question teacher residual at the final layer) answers all four sample questions correctly, which confirms
that the injection path works; it is a ceiling, not compression.

Not yet done: external K/V memory, quantization, low-rank compression, Engramer-style address prediction, the temporal
update test, automatic retrieval, 200+ questions per condition, and multiple seeds.

---

## Update: External K/V memory and hybrid (Qwen4) state checkpoints: first results

**Phase 1 (Qwen3-8B, all-attention, HF):** restoring the teacher's cached K/V reproduces the answer for 40/40 unseen
questions, with 40/40 identical first-step argmax. Max |logit difference| 0.56 (bf16 numerical path).

**Hybrid state (Qwen4-35B-A3B Q4, llama.cpp):** the full sequence state (attention KV + recurrent states) can be saved
during document prefill and restored. Resuming from checkpoints at 2K, 4K, 6K and 8K gives identical answers (8/8 each).
Restore takes 20 to 55 ms for the 8K document, and resuming from 32K takes 179 ms.

![Hybrid state size and resume timing](figures/fig_hybrid_state.png)

| Context | State (MB) | Attention KV (MB) | Recurrent (MB) |
|---|---|---|---|
| 2K | 118.7 | 52.5 | 66.2 |
| 8K | 276.3 | 210 | 66.2 |
| 32K | 906.6 | 840 | 66.2 |

The attention KV grows with context (25.6 KB per token, 10 full-attention layers). The recurrent state stays at 66 MB.
Measured on the same llama.cpp Q4 configuration; prefill runs at about 270 tokens/s with the MoE experts on the CPU.

**Not done yet:** selective attention-KV memory on Qwen4 (llama.cpp's hybrid memory removes attention and recurrent state
together), the recurrent-state ablations and compression, 128K contexts, decode and VRAM per context, Oracle selective
budgets, context-independent K/V, Engramer address prediction, and K/V quantization. The Qwen4 answers used for the
identity test contain reasoning text, so accuracy on the unknown set needs corrected stop-token scoring before it can be reported.

---

## Update: selective KV memory on Qwen4 (corrected evaluation)

Details: `results/selective_kv/RESULTS_selective_kv.md`. Code: `experiment/selective_kv/`. llama.cpp research patch:
`experiment/selective_kv/llamacpp_research_patch.diff`.

**Corrections.** Qwen4's sparse indexer cache must be evicted together with the attention cache; evicting only the
attention cells made the logits identical across conditions and triggered an assertion. This is fixed. Earlier substring
scoring and sentence answers are replaced by exact match on the final `ANSWER:` line. Generation stops on any EOG token
(checked by token id). The fact token positions are recomputed with the evaluation tokenizer. Earlier numbers from
before these fixes are invalid.

**Smoke test (256 tokens, one question): PASS** for tokenization, fact spans, selective eviction, attention and indexer
cell consistency, recurrent checksum, EOG stop by token id, answer extraction and exact match.

**Selective KV on the scattered-fact document (v5, 8,672 tokens, 40 unseen questions, 1 to 4 hops):**

![Selective KV and static page selection](figures/fig_selective_kv_and_pages.png)

| Condition | KV tokens | Accuracy |
|---|---|---|
| Full KV | 8,672 | 1.00 |
| Oracle: the fact tokens only | 100 | 1.00 (all hops) |
| Random, same count | 100 | 0.00 |
| Most recent 4,096 | 4,096 | 0.50 (1 and 2 hops only) |
| Recurrent state only | 0 | 0.00 |

The logit-based evaluation agrees: the Oracle 100-token cache keeps the correct candidate on top with a margin of 10.9
(full: 14.2) and a first-token KL of 0.02 from the full cache. Random and recency selections do not.

**Engramer-style static page selection (budgets 32 to 256 tokens, v5):** the Oracle reaches 1.00 at 64 tokens. The
Engramer-style address table reaches 0.90 at 128 tokens, and the unweighted n-gram baseline reaches 0.88. Engramer is
lower at 64 tokens (0.60 against 0.82). **The advantage of Engramer over n-gram is not shown by these results.**

**Not done:** attention-query selection, dynamic page loading during decoding (blocked by the lack of a cell insertion
API), 32K and 128K contexts, the GPU-resident and external memory measurements (VRAM, TTFT, decode speed, page transfer).
Logical eviction does not shrink the allocated GPU KV buffer. The serialization discrepancy between direct eviction and
eviction after save and restore is open and is tracked separately.

---

## Status: Phase 1 (KV save and restore), in progress

Direct eviction (path C) and eviction followed by save and restore (path D) keep the same logical positions and
byte-identical key rows, and the recurrent state is preserved in both. The physical slot layout differs (C keeps the
original slots, D compacts them into the first free slots), and the first-question logits differ (cosine about 0.96 to
0.97). The cause is not yet isolated; details in `results/phase1_kv_restore/RESULTS_phase1.md`.

The following are **not implemented yet** and are not reported as measured results: dynamic page export, import,
eviction, prefetch and pinning; physical GPU page pools with a fixed capacity; NVMe and CPU tiers; the 8K to 1M context
evaluations; the agent benchmark; the multi-agent shared-prefix design; and the 400 tok/s target.

---

## Update: Phase 1 diagnosis (second round)

Per-layer tensor comparison (`results/phase1_kv_restore/RESULTS_phase1_v2.md`) finds the first differences at layer 3
(cosine 0.999998) with identical keys, values, indexer keys and logically identical masks. A placement control shows that
physical placement alone gives bit-identical logits for the full state. A numerical control (same bytes, batched versus
token-by-token decode) gives logit differences of the same size as the sparse C/D difference (cosine 0.959, top-10 overlap
7/10). The sparse C/D difference is therefore at the level of reduction-order noise for this model, and no save/restore
bug was found. Bit-exact sparse equality is not met, and the page-level export/import API (Phase 2) is not implemented:
the llama.cpp API has no way to insert cells at arbitrary physical slots yet.

---

## Update: Phase 2, first KV page operation (export, evict, import into other physical cells)

Implemented in the llama.cpp research patch: `llama_memory_hybrid_page_export`, `llama_memory_hybrid_page_import` (with a
start-cell hint), and the existing `llama_memory_seq_rm` for eviction. Recurrent state is not touched.

Unit test (`experiment/phase2_kv_pages/pagetest.cpp`, 16-token page, smoke document): the imported page has byte-identical
K and V at the same logical positions (16/16 attention, 16/16 indexer), all other cells are unchanged, the recurrent state
is unchanged, and the page moved from physical cells 40 to 55 to 312 to 327.

Measured effect on the first question token: relocation gives top-1 agreement with the full reference and first-token
KL 0.029, against 0.0017 for a token-by-token noise control. The relocation difference is therefore larger than numerical
noise, so the strict pass criterion is not met yet. The cause is the attention reduction order over physically ordered
cells (the first difference is in the first full-attention layer). A page table that makes the attention iterate in logical
order is the next change.

Not yet done: page faults during generation, N-gram page selection, asynchronous transfers, a fixed GPU page pool, and the
long-context and VRAM measurements.

---

## Update: pooled-key hypothesis (rejected for pool layout; open at a recurrent layer)

A full export, drop and import of the attention and indexer cells (no relocation) changes the first-token logits
(max abs 8.9, KL 0.038), even though K/V bytes, indexer rows (raw and pooled), physical cells and the recurrent
checksum are identical. Rebuilding the pool layout on import makes no difference. The first divergence is in layer 1
(a linear-attention, recurrent layer) with an identical input. The open candidate is recurrent-side state that the
recurrent checksum does not cover. Details: `results/phase2_kv_pages/RESULTS_pooled_key_hypothesis.md`.
