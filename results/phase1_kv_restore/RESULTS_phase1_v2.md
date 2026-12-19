# Phase 1, second round: where does direct eviction (C) differ from evict + save + restore (D)?

## Layer-by-layer comparison of the question decode (Qwen4, 312-token smoke document, 22 kept cells)
Tensors captured with the eval callback during the question decode, compared between C and D:

| Layer | Residual `l_last` | Attention output `attn_output` | Indexer top-k (selected rows) | Key `Kcur` |
|---|---|---|---|---|
| 0, 1, 2 (linear attention, recurrent) | identical | identical | - | - |
| 3 (first full-attention layer) | max abs 5.3e-3, cos 0.999998 | max abs 6.0e-3, cos 0.999996 | identical | identical |
| 4 to 6 | max abs up to 2.4e-2, cos > 0.9999 | max abs up to 8e-4 | - | - |
| 7 (indexer layer) | max abs 2.6e-2, cos 0.99987 | max abs 9.9e-2, cos 0.9996 | 6 of 2048 entries differ | max abs 0.43, cos 0.9998 |

Per-cell contents of the cache (key and value checksums, attention and indexer caches, 22 cells each): **all identical by
logical position**. The attention mask has the same number of unmasked entries (1,232) and the same logical keys; only the
physical cell indices of the gathered columns differ.

## Physical placement alone (full state, no eviction)
The same full state restored into cells starting at 0 and at 50 gives **bit-identical** logits (max abs 0).

## Numerical noise floor (control)
The same full state and the same question, decoded as one 32-token batch versus token by token (different kernels and
reduction order, same bytes): max abs 3.88, **cos 0.959, top-10 overlap 7/10**. The C versus D difference (cos 0.96 to 0.97,
top-10 overlap 7/10) has the same size.

## Conclusion
- K, V, indexer keys, masks (logically), positions, recurrent state and the top-1 answer agree.
- The sparse C/D logit difference is at the level of reduction-order noise for this model. It is amplified through the MoE
  routing and the quantized kernels, so bit-exact equality is not expected between computations with different reduction
  order.
- No save/restore bug was found. The earlier suspicion (a bug in sparse serialization) is not supported by these tests.
- Not done: an exact bit-level match for sparse eviction (would need a canonical reduction order in the attention kernel);
  the page-level export/import API (Phase 2) — the current llama.cpp API has no way to insert cells at arbitrary physical
  slots, so one-page export and import is not implemented yet.
