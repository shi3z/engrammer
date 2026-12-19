# Phase 2, first step: one KV page export, evict, import into other physical cells, continue

Document: 312-token smoke prefix (Qwen4, llama.cpp). Page: logical positions 40 to 55 (16 tokens, attention and indexer
caches). Recurrent state is never read or written by the page API.

## Unit test results (`experiment/phase2_kv_pages/pagetest.cpp`)
| Check | Result |
|---|---|
| Export, evict through the public API, import | succeeded; 409,760 bytes exported |
| Page positions present after import | 16/16 (attention and indexer) |
| K and V bytes at the same logical positions vs the original cells | 16/16 identical (attention), 16/16 identical (indexer) |
| Other cells (296 positions) unchanged, including physical slots | 296/296 |
| Recurrent state checksum before and after | unchanged |
| Physical cells of the page: before to after | 40 to 55  ->  312 to 327 (relocated, start-cell hint 200) |

## First-token logits of the question (reference = full KV, question in one batch)
| Condition | Max abs | Cosine | Top-1 | Top-10 overlap | First-token KL |
|---|---|---|---|---|---|
| Noise control (same state, question token by token) | 3.9 | 0.959 | same | 7/10 | 0.0017 |
| Page evicted and imported at the original slots | 0 | 1.000000 (bit-identical) | same | 10/10 | 0 |
| Page relocated to physical cells 312 to 327 | 5.5 | 0.931 | same | 6/10 | 0.0285 |

## Diagnosis of the relocation difference
- The page contents and the logical positions are identical. The physical placement is not monotone in logical position
  (the page now sits after the other cells). The attention kernel reduces over cells in physical order, so the reduction
  order changes. The first differences appear in the first full-attention layer (layer 3, cosine 0.999998) and grow with depth.
- The relocation KL (0.029) is about 16 times the token-by-token noise control (0.0017). The relocated result therefore
  does NOT meet the strict criterion "no logit change beyond numerical noise". Top-1 is preserved.
- A physical offset that keeps the logical order (cells shifted by 50, whole state) gives bit-identical logits. So the
  dependence comes from the reduction order over physically ordered cells, not from the placement as such.

## Not yet done
- Attention iteration in logical order (a page table that maps logical positions to physical cells, used by the
  attention and the indexer kernels). This is the change that should make relocation bit-identical.
- Dynamic page faults during generation (the page is currently used before the question, not added mid-decode).
- N-gram page selection, asynchronous transfers, pinned host memory, a fixed GPU page pool, and the 8K to 128K measurements.
