# Phase 1: direct eviction (C) versus eviction followed by save and restore (D)

## What is verified
- Recurrent state checksum: unchanged by eviction (C), and by save and restore (D), before the question.
- Logical positions: the kept positions are exactly the requested ones in the attention cache and in the indexer cache,
  for both C and D (cell dumps).
- Key content: the key row of every kept cell, identified by logical position, is byte-identical between C and D
  (attention and indexer caches; 22 cells in the 312-token smoke document).
- Full-state save and restore (no eviction) reproduces the reference logits exactly (path E equals path B).

## What differs
- Physical cell slots: C keeps the original slots (for example 41 to 51 and 173); D restores the kept cells into the
  first free slots (0 to 21).
- First-question logits: C and D differ on the 312-token smoke document (cosine 0.97, L2 327) and on the 8.6K document
  (cosine 0.96, L2 307). The top-1 candidate is the same, the top-10 overlap is lower.

## Status
The cause is not isolated. The candidates are (a) the indexer or attention path depends on physical slot order, and
(b) a runtime indexer pooling state that is not part of the saved state. The fix is not in place. Consequently, the
selective-KV accuracy results in the README use path C (direct eviction), which is the path whose physical layout matches
the original document.

Reproduce: `cdiff` (experiment/phase1_kv_restore/cdiff.cpp) against the patched llama.cpp in
experiment/selective_kv/llamacpp_research_patch.diff.
