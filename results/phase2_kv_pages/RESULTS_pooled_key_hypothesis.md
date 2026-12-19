# Is the indexer pooled key needed for state restoration? (hypothesis test)

## Round trip (export all, drop attention and indexer cells, import from cell 0), no relocation, same input
Reference: full state restored, question decoded. Round trip: restored, round-tripped, question decoded.

| Check | Result |
|---|---|
| Indexer row size | includes raw key and pooled key (row size matches raw + pooled per layer) |
| Attention and indexer K/V bytes per position | identical |
| Physical cell per position | identical |
| Recurrent state checksum (before the question) | identical to the prefill value |
| Pool layout rebuilt on import (stale) vs kept as is | identical results (no difference) |
| First-token logits vs reference | max abs 8.93, KL 0.0384, top-1 same, top-10 4/10 |
| Relocation before the round trip | identical result to the round trip without relocation |

## Layer-by-layer (first divergence)
- Layers 0: identical (input, attention output, residual).
- Layer 1 (linear attention, recurrent): the residual `l_last-1` differs (max abs 9e-2), and so does the attention output
  (2.7e-3). The layer input is identical.
- Layer 3 (first full-attention layer): indexer scores and top-K bytes differ, and the attention output differs more.

## Interpretation
- The pooled key is not what makes the difference: the pool layout does not matter (rebuild or keep give identical
  logits), and the pooled rows are already in the exported blob.
- The first divergence is in a recurrent layer whose input and recurrent-state checksum are both identical. So the state
  that changes is not covered by `llama_memory_hybrid_recr_checksum` (for example conv state or recurrent cell bookkeeping),
  or the round trip changes a recurrent-side bookkeeping value. This is not yet identified.
- Hypothesis status: "pooled key needed" is rejected for the pool layout and the pooled rows; a recurrent-side state
  outside the checksum is the open candidate.

## Earlier numbers
An earlier control reported max abs 10.5, KL 0.00087. That run did not restore the state before the round trip and is
invalid. The valid round-trip numbers are the ones above.
