# Virtual Context Engine (VCE)

Code: `crates/gpu/src/vce.rs`. Checks: `crates/gpu/tests/vce_gpu.rs`. Measurements: `crates/gpu/examples/vce_bench.rs`.
The VCE manages the full-attention KV store (K, V and both indexer keys) as a fixed GPU page pool with a pinned host
backing store. It does not own any other sequence state.

## 1. Where each state lives

| State | Owner | Lives in | Moved by VCE | Index used by the kernels |
|---|---|---|---|---|
| Logical position p of a token | sequence | nothing stored; it is the index | no | RoPE angle, causal mask, indexer block boundaries (`p / kpool`), `seq_len - 1` |
| Physical page id | VCE | `Seq::loc` (`Loc::Gpu(id)`) and the page list uploaded per forward (`seq_pages` row) | changes on relocation, restore, copy-on-write | page pointer of logical page `p / page_size` |
| Per-sequence KV table | VCE | `Seq::loc`, logical page -> `Loc::Gpu(phys)` or `Loc::Host(slot)` | yes | `seq_pages[b][j]` |
| K, V, indexer raw and pooled keys | sequence (via pages) | one slot per token and full layer inside a page (`PagedKvConfig`, 5120 B per token per layer at f32) | D2H / H2D / D2D as whole pages | `pages` pointer + slot offset |
| Recurrent state of linear layers (`[32][128][128]` f32, 2 MiB per layer) | caller (`linattn::LinearStateGpu`) | its own device buffer, one per sequence and linear layer | never | `lin_rec[L][B]` pointer table |
| Conv state of linear layers (`[8192][3]` f32, 96 KiB per layer) | caller | its own device buffer, one per sequence and linear layer | never | `lin_conv[L][B]` pointer table |
| PLE history | sequence | CPU, per sequence | never | row gather before the step |

Rules that follow:
- Recurrent and conv states are never placed in KV pages. The VCE has no API for them, and `evict_page` / `relocate` /
  `fork` do not touch them. A forked sequence must copy its linear states itself (the caller's `clone_on_device`).
- Logical positions are never remapped. Only the physical id changes, so a relocated page holds the same bytes and
  the kernels read it through the new id. No kernel sees a physical id as a position.
- Indexer keys live inside the KV page. They are therefore evicted, restored and shared with the KV data, and need no
  separate table.

## 2. Synchronisation

- Copies run on one copy stream. An eviction waits (device side) for an event recorded on the compute stream, so the
  D2H copy comes after every queued read of the page. The physical page is reusable only after an event recorded
  behind the copy has completed (`reap`, non-blocking).
- A restore is an H2D copy on the copy stream. It records a ready event that the next `forward` of that sequence waits
  on (`cuStreamWaitEvent` on compute). The host never waits for it.
- A physical page that is still in the retire list (its last use or its copy is in flight) can be claimed for a new use
  without a host wait: the claiming stream waits on the retire event device side (`take_page`, `claim_gpu`). Copies on the
  copy stream stay ordered with the eviction copy that vacated the page.
- The page list of each forward is staged in a pinned ring (256 slots). A slot is reused only after the event recorded
  behind its copy has completed. A host wait happens only if the ring is full (`stats.ring_waits`, 0 in the runs below).
- Host waits in the VCE: `checkpoint` (explicit), `Vce::free`, and the ring case above. Nothing else.
- Host slots and GPU pages released by copies are reclaimed only at `reap` (called by `checkpoint`, `restore_seq`,
  `make_room`). The host can run ahead of the GPU, so the scheduler must call `checkpoint` (or reap after the step's
  sync) once per step. Without it the host backing store can run out (`no free host slot`); this is an error, not a
  hang. The batched contract already has one host sync per step, which is the place for it.

## 3. Batched layout (docs/BATCH_CONTRACT.md)

- `Vce::seq_pages_table(ids, max_pages)` returns `seq_pages[B][max_pages]` row-major for the sequences of the step
  (zero after the last logical page). The scheduler copies it with one H2D per step.
- `Vce::schedule(id)` stamps a sequence at the start of its turn (used by `SeqLruPolicy`).
- Relocation between steps: the next step's row is taken from the table after the move. Checked in the test (2b) at
  every step.

## 4. Eviction and prefetch policy

- `LruPolicy`: demotes the page with the smallest last-touch tick. Forward touches every page it reads, so for decode
  this demotes the least recently used sequence first, all its pages before any other sequence's.
- `SeqLruPolicy`: the same order at sequence level, keyed by `schedule` ticks. The measured traffic is identical to
  `LruPolicy` (table in section 6).
- `restore_seq(compute, id, policy)` restores all host pages of a sequence when it is scheduled, demoting other pages
  by the policy. The tail page of a sequence is never demoted.
- The N-gram prefetch (`NgramPrefetch`) is on hold by the user. It is not used by any policy and is kept for a later
  rerun.

## 5. Capacity (full-attention layers, f32 pages as in `fullattn::KvPool`)

- 10 full-attention layers, 30 linear layers (hparams).
- Per token per full layer: 5120 B = K 2048 + V 2048 + indexer raw 512 + indexer pooled 512.
- Per token, all full layers: 51200 B (KV 40960 B, indexer 10240 B). The pooled indexer key is stored in every token
  slot but is read only at block ends (kpool 4), so 5120 B per token (10%) is unused.
- Page bytes: 819200 B at 16 tokens, 6553600 B at 128 tokens.
- 128K context per sequence: 131072 tokens, 6710886400 B (6.25 GiB) of KV, 8192 pages of 16 tokens or 1024 pages of
  128 tokens. Plus linear states 65863680 B (62.8 MiB) per sequence, which are not pages.
- Sequences at 128K that fit a pool: 4 GiB 0, 8 GiB 1, 12 GiB 1, 16 GiB 2 (with linear states; KV only: 0, 1, 1, 2).
  Scheduler rule: `floor(pool_bytes / (51200 * ctx + 65863680))`.
- `docs/VRAM_BUDGET.md` assumes 25.6 KB per token (half of this). The code stores f32, so the budget is off by a
  factor of two unless the store moves to 2-byte elements. This needs a decision; it is a change to the kernels, not
  to the VCE.

## 6. Measurements (RTX 3090, layers 3 and 7 run for real)

Restore latency, pages of 128 tokens (6553600 B each). "Copy time" is the first copy start to the last copy end on the
copy stream (CUDA events). "Stall" is the compute-stream time of one decode forward (layers 3 and 7, one token) queued
right behind the restore, minus the same forward with resident pages. No prefetch.

| pages | bytes | copy time median (max) | bandwidth | host issue | compute stall median (max) |
|---|---|---|---|---|---|
| 1 | 6.2 MiB | 0.539 ms (0.557) | 12.2 GB/s | 5 us | 0.536 ms (0.558) |
| 8 | 50.0 MiB | 4.490 ms (4.753) | 11.7 GB/s | 33 us | 4.454 ms (4.734) |
| 64 | 400.0 MiB | 35.493 ms (38.645) | 11.8 GB/s | 252 us | 35.235 ms (38.398) |

Without a prefetch the compute stream waits for the whole restore (the forward reads every page of the sequence), so the
stall equals the copy time. The resident forward baseline grows with context (0.87 ms at 2 pages, 7.8 ms at 65 pages).

Traffic: 8 sequences of 256 tokens (16 pages of 16 tokens, 128 pages in total), GPU pool 64 pages (half), host 256
slots, prefill then 200 decode turns (one token per turn, layers 3 and 7). Round-robin: sequence `turn % 8`. Skewed:
80% of turns to the two hot sequences, 20% to the other six (seeded).

| schedule | policy | pages restored per token | H2D MiB per token | D2H MiB per token | turns that needed a restore | ring waits |
|---|---|---|---|---|---|---|
| round-robin | LRU (page) | 16.28 | 12.72 | 12.78 | 100.0% | 0 |
| round-robin | seq-LRU | 16.28 | 12.72 | 12.78 | 100.0% | 0 |
| 80/20 | LRU (page) | 2.50 | 1.95 | 2.02 | 21.0% | 0 |
| 80/20 | seq-LRU | 2.50 | 1.95 | 2.02 | 21.0% | 0 |

Round-robin is the worst case for LRU: the sequence about to run is always the least recently used one, so every turn
restores all of its pages. Half the total pages in the pool holds four sequences, which is not enough for an
eight-way cycle. The 80/20 schedule keeps the hot pair resident and restores about 2.5 pages per token.

## 7. Correctness checks (`vce_gpu.rs`, all pass)

1. VCE forward equals the existing `FullAttnLayer::forward` path, bit for bit (layers 3 and 7).
2. Relocation of every page to random free ids, probe bit-identical.
2b. Before each step (positions 0..40): relocation of all pages (every third step) or evict-all and restore with no
   checkpoint (every fourth step). Every step's layer-7 output is bit-identical to the existing path. The batched
   `seq_pages` row equals the sequence's ids at every step. 24 relocations and 10 evict/restore cycles; ids changed at
   20 of 40 step boundaries.
3. Eviction round trip to pinned host slots and restore to other ids: page images byte-identical, probe bit-identical.
3b. Evict and restore with no checkpoint in between (3 pages still retiring at the restore): images and probe
   bit-identical.
4. Copy-on-write: fork, first write copies the shared tail, fork output equals the reference, parent unchanged,
   refcounts and free pages return after release.
5. Host budget of 2 slots refuses an eviction of 3 pages with an error.

## 8. What other code needs

- `fullattn.rs`: no change for the VCE. Its kernels take a device page pointer per call; the VCE passes the sequence's
  row. The batched kernels need the row offset per sequence (`seq_pages[b]`), which is their agent's change.
- Scheduler: call `checkpoint` (or reap after the step's sync) once per step; upload `seq_pages_table` once per step
  rather than per forward. Restore the sequence with `restore_seq` on its turn, after `schedule(id)`.
- Open: f32 versus the 25.6 KB per token in `VRAM_BUDGET.md`; a 2-byte store would change `PagedKvConfig` (not the VCE
  logic) and the kernels.
- Not measured: a policy that keeps a fixed subset of sequences resident under round-robin (for example MRU at
  sequence level). It would serve some of the turns without a restore; that is a hypothesis until it is run.

## 9. Page-budget residency on the real model (C5)

Code: `fullattn::ResidencyHook` and `PageTable::{enable_hook, unmap, map, release_hooked}` (the hook state lives on the
sequence's page table, so `forward.rs` is unchanged); kernels `fa_shadow_copy`, `fa_scores_sh`, `fa_hook` in
`kernels/cuda/fullattn.cu` (appended; existing kernels and signatures unchanged, since `prefill.rs` launches them directly);
driver `vce::PageResidency`, `GpuModel::{residency_enable, residency_boundary, residency_end}`; policies
`vce::ResidentPolicy` (Lru, Recency, Importance, Engram; unchanged). Tests: `crates/gpu/tests/vce3_gpu.rs` (2600 positions).
Eval: `crates/gpu/examples/page_residency_eval.rs`, output `docs/measurements/page_residency_real.json`.

### Hook API
- Off by default: a `PageTable` without `enable_hook` runs the unchanged path (no extra launch, same mask pointer).
- `GpuModel::residency_enable(seq, policy, budget_pages, window)`: after prefill. Allocates the hook, fills the indexer
  shadow from the pool, applies the first placement. Requires QSA (kpool > 0) on every full layer.
- Per decode step, the layer loop is unchanged from the host's point of view. With the hook on, `fa_scores_sh` scores
  every completed block from the shadow (never paged), `fa_select` is the model's real top-k over all blocks, and
  `fa_hook` masks selected blocks whose logical page is not resident. It also counts selected blocks per page, selected-but-missing blocks,
  and the sum of scores per page, accumulated over the layers of the step.
- `residency_boundary(seq, drv, cycle)`: one small D2H of the statistics on the compute stream and a host sync (the only
  host wait), `SelectionWindow::record`, policy `choose`, then the moves on the copy stream (eviction: D2H of the page image
  to pinned host memory, the GPU page goes back to the pool; restore: H2D into a free page). The next forward waits
  device-side on the copy stream's event. Restores take effect at the next step, not inside the step that missed.
- `cycle = true` evicts every page and restores all of them to shuffled physical ids (identity test only).
- Attention reads only resident pages: masked blocks are never loaded, so evicted physical pages are never read.

### Identity (real model, `vce3_gpu.rs` and the 8K eval, prompt 0)
- (a) hook on, all pages resident: token ids and every logit vector bit-identical to hook off. PASS (6 steps, 2600
  positions; 32 steps at 8155 tokens, same result in the eval).
- (b) evict and restore every page at every step boundary (2048 restores over 32 steps at 8K): ids and logits
  bit-identical. PASS.
- Caveat: the synthetic 2600-token test prompt produces the same token at every step (id 96225), so the test is strong on
  logits but weak on text.

### Needle retrieval, 8K context (8137 to 8155 prompt tokens + 32 generated; 64 pages of 128; 8 needles at depths
0.05 to 0.93; success = exact code in the first 32 generated tokens; greedy, one sequence, f32 pool)
Budget 32 of 64 pages (50%):

| policy | success | early (3) | middle (2) | late (3) | missed selected pages | missed selected blocks | H2D per step (steady) | host time per step |
|---|---|---|---|---|---|---|---|---|
| full (hook off) | 8/8 | 3/3 | 2/2 | 3/3 | 0 | 0 | 0 | - |
| hook, all resident | 8/8 (identical) | | | | 0 | 0 | 0 | - |
| LRU | 4/8 | 0/3 | 1/2 | 3/3 | 50.0% | 58.3% | 0 | 21 us |
| recency (2 sinks) | 4/8 | 0/3 | 1/2 | 3/3 | 50.0% | 50.3% | 0 | 22 us |
| importance | 4/8 | 0/3 | 1/2 | 3/3 | 50.0% | 58.3% | 0 | 15 us |
| engram | 4/8 | 0/3 | 1/2 | 3/3 | 50.0% | 58.3% | 0 | 16 us |

Teacher-forced LRU against the full run (32 steps, per prompt): max |dlogit| 13 to 18, mean |dlogit| 0.6 to 1.2, top-1
agreement 24 to 28 of 32. Identity of the 50%-budget runs to the full run is lost from the first generated tokens (first
id divergence at step 2 to 9 on most prompts).

What the table says, measured:
- Every page is selected in every decode step. With top-k = 2048 positions (512 blocks of 4) spread over 64 pages, each
  page holds about 8 selected blocks per step. Under this workload no page is cold, so the policies have no signal:
  missed pages is exactly 32 of 64 (50%) for all four policies, the resident set never changes after the first
  boundary, and H2D per step is 0. The policies therefore behave identically here, and the 50% results are the cost of
  a fixed half of the context.
- The steady-state transfer is zero; the one-time placement at enable moves 32 pages (about 208 MB) and is not in the
  per-step figures. The restore path is exercised by the cycle test (2048 restores), not by the policies.
- Page granularity (128 tokens) is too coarse for this selection; the block granularity (4 tokens) would be needed for
  residency to pay. This is the finding of C5, not a bug in the policies.

### Not measured or not done
- Miss rate per step on a workload with cold pages (the policies would only differ there). Not available with this model and
  this prompt family; a shorter-selection or cold-prefix trace would be needed.
- Overlap: restores are waited for by the next step's compute stream (device-side), so copy time adds to the step
  (about 12 GB/s per the table in section 6). Hiding it needs the wait inside the attention kernels (forward.rs).
- The hook covers the single-sequence decode path only. `prefill.rs` (t > 1) and `fullattn_b.cu` (batched decode,
  scheduler) are not hooked. The batched path is therefore not residency-aware yet.
- Decision cost: host time per boundary 15 to 22 us (stats wait plus policy plus enqueue) at 8K, 32 pages, 10 full layers.
- Shipping recommendation: none. Page-level residency needs cold pages, which this model does not produce at 8K. Next
  step: block-level residency (4-token blocks) or a larger context where top-k covers a smaller fraction of pages.
