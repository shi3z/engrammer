# External K/V memory and hybrid state checkpoints: first results

## Phase 1, Qwen3-8B (all-attention model, HF Transformers, bf16): exact K/V restoration
The teacher prefix (8,146-token v4 document, K/V cache of 1.20 GB) was prefilled once. For each of the 40 unseen
questions, the cached K/V was restored and the question decoded. Reference: a fresh forward pass over prefix + question.
- Gold answer reproduced: 40/40 (greedy, 12 tokens).
- First-step argmax identical to the fresh pass: 40/40.
- Max |logit difference|: 0.56; mean 0.42 (bf16 numerical path difference, not a logic difference).

## Phase 3 of the checkpoint study, Qwen4-35B-A3B Q4 (llama.cpp, hybrid model): recurrent state checkpoints
Checkpoint = full sequence state (attention KV of the 10 full-attention layers + recurrent states of the linear-attention
layers) saved with `llama_state_seq_get_data` during document prefill.
Test: restore checkpoint at k tokens, prefill the remainder, answer 8 questions (2 per hop), compare with the
uninterrupted run.

| Checkpoint (tokens) | State size (MB) | Restore (ms) | Remaining prefill (s) | Answers identical |
|---|---|---|---|---|
| 2,048 | 118.7 | 20.1 | 23.2 | 8/8 |
| 4,096 | 171.2 | 29.1 | 16.1 | 8/8 |
| 6,144 | 223.7 | 37.8 | 9.1 | 8/8 |
| 8,192 | 276.3 | 54.3 | 1.6 | 8/8 |

Save time per checkpoint: 61 ms (2K) to 156 ms (8K).

## Memory scaling (Qwen4 hybrid state, measured on a repeated 33.9K-token document)
| Context (tokens) | State (MB) | Restore (ms) |
|---|---|---|
| 2,048 | 118.7 | 20.1 |
| 8,192 | 276.3 | 55.4 |
| 16,384 | 486.4 | 92.1 |
| 24,576 | 696.5 | 130.1 |
| 32,768 | 906.6 | 178.6 |

Split (from the slope and the intercept): attention KV 25.6 KB per token (about 0.84 GB at 32K); recurrent state
66.2 MB, constant in context length. Checkpoint resume at 8K, 16K, 24K and 32K: 8/8 identical answers each.
Prefill speed on this configuration: 270 tokens/s (MoE experts on CPU).

## Not done yet
- Selective attention-KV memory on Qwen4 (requires separating the attention and recurrent parts of the hybrid memory in
  llama.cpp; `seq_rm` currently removes both).
- Recurrent-state ablation (full KV + full recurrent vs selective KV + initialized recurrent vs KV-free) and recurrent
  state compression (FP16/INT8/INT4/low-rank/sparse, checkpoint deltas).
- 128K context, decode tok/s and VRAM per context length, and accuracy on the unknown multi-hop set with corrected stop-token
  scoring (the Qwen4 reference answers above contain reasoning text; the 8 questions were used only for state identity).
- Phase 2 (Oracle selective KV budgets 16 to 1024), Phase 3 (context independence and position correction),
  Phase 4 (Engramer as an address predictor), Phase 5 (K/V quantization).
