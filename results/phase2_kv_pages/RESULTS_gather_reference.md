# Gather reference test (logical-order rewrite of all cells) and a correction to the earlier diagnosis

## Test
Full state of the 312-token smoke prefix. Optional relocation of the page 40-55 to cells 200+. Then ALL attention and
indexer cells are exported in ascending logical position, dropped (attention and indexer only), and imported from cell 0.
The question is decoded and compared with the full-KV reference (no relocation, no rewrite).

## Results
| Check after the rewrite | Result |
|---|---|
| Attention and indexer K/V bytes per logical position | identical (312/312 each) |
| Physical cell of each position | identical to the original layout (312/312 each) |
| Recurrent state checksum | identical to the prefill value |
| First-token logits vs full reference, WITH relocation before the rewrite | max abs 8.9, KL 0.0385, top-1 same |
| First-token logits vs full reference, WITHOUT relocation (export, drop, import only) | max abs 10.5, KL 0.00087, top-1 same |

## Correction
The earlier conclusion (relocation changes the result because attention sums over cells in physical order) is NOT
established. The control without relocation shows that a plain export, drop and import of all cells, which leaves the
K/V bytes, the physical layout and the recurrent state unchanged, already changes the logits. The remaining difference is
therefore in state that the page API does not save or restore: the indexer's pooled keys, which the graph builds from the
stored raw keys and which persist in the runtime pool layout. A partial import (page at its original slots) was
bit-identical because only the pools from the page start on were rebuilt; a full import rebuilds all pools and differs.

## Status
- The Gather reference is not yet valid as a reference: it changes the result even without any relocation.
- Next: export and import the indexer pool state together with the cells (or make the pool rebuild bit-identical to the
  incremental build), then repeat the relocation and rewrite tests.
