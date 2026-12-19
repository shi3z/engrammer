# Selective KV memory on Qwen4-35B-A3B (Q4, llama.cpp): results and corrections

## Corrections made during this round (earlier numbers are superseded)
1. **Indexer mismatch (bug).** Qwen4 has a sparse-attention indexer cache whose cells must match the attention cells.
   Removing only the attention cells left the indexer cache intact; the first eviction run produced identical
   logits for every condition (max |diff| 19.83) and a GGML assertion when eviction was attempted. Fix: attention-only
   removal now removes the matching indexer cells and marks the pooled indexer keys stale from the first removed
   position (`llama_memory_hybrid_idx::attn_seq_rm`). After the fix all conditions give different logits, and the
   kept-token count derived from the state size equals the requested count.
2. **Answer scoring.** Substring credit was removed. Results are now scored on the final `ANSWER:` line by exact match.
   Earlier substring-based numbers are invalid.
3. **Stop token.** Generation stops on any end-of-generation token (`llama_vocab_is_eog`; Qwen4 EOG ids 248044,
   248046, 248063, 248064, 248065). The smoke test checks the stop reason and the stop token id.
4. **Token layout.** Fact positions were first computed with a line-by-line tokenizer that did not match the
   evaluation tokenizer (8,257 vs 8,672 tokens for v5). All layouts are now computed with the same whole-file tokenizer
   (`tokfile`) and the spans were checked against decoded tokens.
5. **Prompt format.** The question asks for `ANSWER: <value>` in every condition (the same instruction for all
   conditions). Without it the model answers with sentences, and exact match was 0.00 for every condition, including
   the full cache.

## Known open problem (not fixed here)
Direct eviction (path C) and eviction followed by save and restore (path D) produce different first-token logits
(cosine 0.96, L2 307 on the 576-cell case). Both paths keep exactly the same physical cells (checked in the cell dumps:
576 and 4096 cells, same positions in the attention and indexer caches). The difference therefore lies in the cell
contents or in the indexer pooled keys after restore. This is a serialization issue and is handled as a separate task.
All accuracy results below use path C (direct eviction, no save and restore).

## Smoke test (256-token document, one question): PASS
Tokenization, fact spans, selective eviction, attention cells = kept positions, indexer cells = attention cells,
recurrent checksum unchanged by eviction, generation stop by `<|im_end|>` (token 248046), final-answer extraction and
exact match.

## Selective KV on two document layouts (40 unseen questions, 1 to 4 hops, path C)
v4: the four facts are at the start (tokens 16 to 59) and three later passages mention Mira Sollen, Varnex Group and
Kelbrin. v5: the same seven key sentences are scattered at random positions over 8,672 tokens.

| Condition | KV tokens | v4 acc | v5 acc | v5 1-hop | v5 2-hop | v5 3-hop | v5 4-hop |
|---|---|---|---|---|---|---|---|
| Full KV | 8,484 / 8,672 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Oracle: fact tokens only | 100 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Random, same count | 100 | - | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| First 64 + last 512 | 576 | 1.00 | - | - | - | - | - |
| First 128 + last 512 | 640 | 1.00 | - | - | - | - | - |
| Most recent 4,096 | 4,096 | 0.50 | 0.50 | 1.00 | 1.00 | 0.00 | 0.00 |
| Recurrent state only | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

v4 is not discriminative: its facts sit in the first 64 tokens, so keeping the start is enough. v5 is the test that
matters. The logit evaluation (teacher forcing of " ANSWER: <candidate>" over the four candidates Varnex Group,
Kelbrin, Ostra, Velde; `results/selective_kv/logit_v5_summary.json`):

| Condition | top-1 candidate | mean log p(gold) | margin over best wrong candidate | KL of first-token distribution from full KV |
|---|---|---|---|---|
| Full KV | 1.00 | -6.44 | +14.18 | 0 |
| Oracle facts (100 KV) | 1.00 | -8.11 | +10.94 | 0.020 |
| Random (100 KV) | 0.30 | -37.33 | -5.98 | 0.091 |
| Most recent 4,096 | 0.50 | -20.08 | -5.23 | 0.076 |
| Recurrent only | 0.20 | -36.05 | -7.66 | 0.087 |

## Static page selection at equal KV budget (v5, 16-token pages, 40 questions, path C)
Each method sees only the document and the question text (no answer, no gold). Budgets are in kept tokens.
Oracle keeps the token spans of the sentences the hop chain needs (about 27 tokens on average), so its budget is an upper bound.

| Method | 32 | 64 | 128 | 256 |
|---|---|---|---|---|
| Oracle (needed facts) | 0.75 | 1.00 | 1.00 | 1.00 |
| Engramer-style address table (static) | 0.50 | 0.60 | 0.90 | 0.90 |
| Unweighted n-gram | 0.50 | 0.82 | 0.88 | 0.88 |
| Recency | 0.00 | 0.00 | 0.00 | 0.50 |
| Random | 0.03 | 0.03 | 0.05 | 0.03 |

Engramer-style selection is not better than the unweighted n-gram baseline: it is lower at 64 tokens and equal within
noise at 128 and 256 tokens (40 questions, so one question is 0.025). **The advantage of Engramer over n-gram is not
demonstrated by this experiment.**

## Not done
- Attention-query page selection (needs attention weights from inside the graph; not available through the API used here).
- Dynamic multi-hop loading of pages during decoding. Restoring evicted cells in the middle of a decode needs a cell
  insertion API, which does not exist yet.
- 32K and 128K contexts, multiple distractor-entity and contradictory-fact sets, and temporal updates.
- GPU-resident versus external KV memory measurements, VRAM, TTFT, decode tokens per second, page transfer times.
  Logical eviction does not reduce the allocated GPU KV buffer, which is sized for the full context; physical reduction
  would require allocating only the kept cells.
- The serialization discrepancy (path C versus path D) above.
