# HTTP serving layer (serve_http)

Status: built and unit-tested without the GPU (`cargo test -p engrammer-gpu --example serve_http`: 12 tests pass).
Not yet run on the GPU. No measurements in this document.

## Files

| File | Role |
|---|---|
| `crates/gpu/examples/serve_http.rs` | The server binary (std only): JSON parser/serializer, HTTP/1.1 and SSE framing, scheduler thread, connection threads, unit tests. |
| `crates/gpu/src/sched.rs` | Minimal addition (see below). No behaviour change to existing paths. |
| `tools/loadgen.py` | Agent-like load generator, Python 3 stdlib only. Run with `python3 -I`. |
| `docs/SERVING_HTTP.md` | This file. |

Not touched: `crates/gpu/src/moe_b.rs`, `kernels/cuda/moe_b.cu`, `forward.rs` prefill MoE dispatch.

### Change to sched.rs (documented)

The scheduler reported tokens only at completion (`Finished`), so streaming needed a per-token channel. Additions:

- `Active::accept` now returns `Option<u32>` (the emitted id, `None` for a stop id). Its two call sites push `(request id, token)` into a new field `Scheduler::emitted`.
- `Scheduler::take_emitted(&mut self) -> Vec<(u64, u32)>`: tokens since the last call, in emission order.
- `Scheduler::reserved_pages(&self) -> usize`: KV pages reserved by admitted sequences.
- `Scheduler::cancel(&mut self, m: &mut GpuModel, id: u64) -> Result<bool, String>`: removes a queued request, or releases an active sequence (slot, KV pages, device state, via `release_sequence`) without a `Finished` record. Call between steps only.

Nothing else in sched.rs changed. `admission_check` is reused as is.

## Architecture

- Main thread: opens the tokenizer, binds the port, starts the scheduler thread, waits for its warm-up, then accepts.
- Scheduler thread: the only owner of `GpuModel` and `Scheduler`. Loop: drain commands (`Cmd::Submit`, `Cmd::Cancel`), run one `Scheduler::step`, deliver `take_emitted` tokens and `take_finished` completions to the per-request channels, enforce per-request deadlines, publish a metrics snapshot about 5 times per second.
- Connection threads (one per connection, `Connection: close`, at most 256): parse the request, tokenize (chat renderer or raw prompt, `Tokenizer::encode`), submit, then turn the per-request `Ev` stream into JSON or SSE. The incremental text decoder holds back text ending in U+FFFD until the next token completes the UTF-8 sequence.
- Stop ids and the greedy choice come from `sched` (`SchedConfig::default()`, `sample::STOP_IDS`). The stop token is not emitted and not counted.

### Endpoints

- `POST /v1/chat/completions`: `messages` (roles system, developer, user, assistant, tool; content string or text parts), `max_tokens` (default 256, 1..`--max-new-cap`), `stream` (bool). Other fields (temperature, etc.) are ignored: decoding is greedy.
- `POST /v1/completions`: `prompt` (string), `max_tokens`, `stream`.
- Non-streaming: one JSON object with `choices[0].message.content` (or `text`), `finish_reason` (`stop` or `length`), `usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`).
- Streaming: `text/event-stream`. One event per generated token (`delta.content` or `text`, possibly empty while a UTF-8 sequence is incomplete), then one event with `finish_reason` and `usage`, then `data: [DONE]`. Each event is a single JSON line.
- `GET /metrics` (also `/stats`): `active`, `queued`, `kv_pages_used`, `kv_pages_total`, `free_vram_mib`, `total_vram_mib`, `tok_s` (over the last 10 s, or since start if shorter), `completed`, `rejected_503`, `rejected_other`, `timeouts`, `cancelled`, `sched_steps`, `max_batch_seen`, `config`.
- `GET /health`: `ok`.

### Admission and errors

- Queue full (`--queue-max`, counted in the scheduler queue), or the request's KV pages or VRAM are not available now: HTTP 503 with `Retry-After: 1` and a JSON error (`queue_full`, `kv_pages_unavailable`, `vram_unavailable`). The check is `precheck` (pure, unit-tested), built on `admission_check`. Slots are not checked there: a request that fits pages and VRAM waits in the scheduler queue.
- Prompt plus max_tokens larger than the whole KV pool: HTTP 413 (`request_too_large`).
- Bad JSON, missing fields, bad roles, `max_tokens` out of range: HTTP 400. Unknown path 404, wrong method 405.
- Timeout (`--req-timeout-s`, default 900, measured from arrival, so it includes queue wait): the request is cancelled. Before any token, the response is HTTP 504 JSON. After streaming started, the stream gets an error event (`{"error":{"type":"timeout",...}}`) and `[DONE]`.
- Client disconnect: detected by a failed write, or by a non-blocking peek during the 250 ms wait loop. The connection thread sends `Cmd::Cancel`, and the scheduler calls `Scheduler::cancel`, which releases the sequence. A failed token send in the scheduler also cancels.
- Device error in `step` or `cancel`: all in-flight requests get a 500 event and the process exits with status 2. No restart.

### Logging

One stderr line per finished request: `req id=N endpoint=chat|completions stream=B prompt_tokens=P output_tokens=O ttft_ms=T total_ms=M finish=stop|length|timeout|client_gone|...`. TTFT is measured from scheduler arrival to the first token. Rejections log `reject ... status=... reason=...`. Cancellations log `cancel req=N reason=...`.

## Start the server (run under the GPU lock)

The binary does not take the lock. Build first (no GPU needed), then run the built binary under `flock`. The server runs until killed, so the lock is held for its lifetime.

```sh
cd /home/shi3z/.claude/jobs/f3672067/tmp/engrammer_repo
cargo build --release -p engrammer-gpu --example serve_http

flock $CLAUDE_JOB_DIR/tmp/gpu.lock env ENGRAMMER_GGUF_DIR=/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/models/qwen4_gguf/UD-Q4_K_XL \
  target/release/examples/serve_http --host 127.0.0.1 --port 8080 --mapped 18 --slots 0 \
  --kv-pages 1024 --chunk 512 --cap 8 --queue-max 64 --req-timeout-s 900
```

Flags: `--host` (127.0.0.1; there is no auth, keep it on loopback), `--port` (8080), `--mapped` M (18), `--slots` S (0 = dynamic), `--kv-pages` (1024, pages of 128 positions; must fit VRAM with the weights, check with `mem_breakdown` or the startup log), `--chunk` (512, prefill tokens per step; also the model's `max_tokens` limit, and the prefill scratch size), `--cap` (b_max = batch capacity, 8), `--queue-max` (64), `--req-timeout-s` (900), `--max-new-cap` (4096), `--vram-floor-mib` (24), `--seq-vram-mib` (64).

Startup prints `READY http://host:port ...` after the warm-up. Startup failures (model open, prepare_batched for `--cap`, warm-up) exit with status 1.

Smoke requests (after READY):

```sh
curl -s localhost:8080/metrics
curl -s localhost:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"Say hi."}],"max_tokens":16}'
curl -sN localhost:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"Say hi."}],"max_tokens":16,"stream":true}'
```

## Load generator

```sh
python3 -I tools/loadgen.py --url http://127.0.0.1:8080 --concurrency 4 --requests 16 \
    --input-lens 512,2048,8192,16384 --max-tokens 512 --turns 3 --stream --seed 1 \
    --client-timeout-s 900 --out /path/outside/repo/run.json
```

- `--requests` is the total number of requests. Conversations hold `--turns` requests each, and later turns append the previous answer plus a new user message of about max(64, L/8) tokens.
- `--input-lens` is round-robin over conversations. The first turn sends about L tokens of deterministic prose and code (`--seed`, `--chars-per-token`, default 3.5). The actual counts are the server's `usage`, and the output reports them.
- `--stream` measures TTFT (first SSE token event) and ITL (gaps between token events). Without it, TTFT equals the total time.
- Output JSON: `wall_s`, `ok`, `errors` (by error type), `timeouts`, `timeout_rate`, `output_tokens`, `agg_output_tok_s` (over the wall clock), `ttft_ms` (p50, p95, mean), `itl_ms_pooled`, `itl_ms_per_request_p50/p95`, `per_request_tok_s`, `prompt_tokens`, `by_input_len`, and with `--per-request` one record per request. Percentiles are nearest-rank.

Tested against a local stdlib mock with the same SSE and JSON shapes (not the GPU server): streaming and non-streaming, multi-turn, 413 error counting, completions endpoint. The mock lives outside the repo.

## Tests without the GPU

`cargo test -p engrammer-gpu --example serve_http` (also passes in the debug profile):

- JSON: all value kinds, escapes, surrogate pairs, raw UTF-8, malformed inputs (trailing commas, leading zeros, lone surrogates, control characters, trailing text), depth limit 128, serialization and round trip, NaN to null.
- SSE framing: one `data:` line per event (newlines in content escaped).
- Incremental text: multi-byte UTF-8 split across tokens is held back and emitted whole; `finish` flushes an incomplete tail; concatenation equals the full decode.
- HTTP request head parsing.
- Admission (`precheck`): queue-full, KV-page and VRAM refusals with the exact thresholds.
- Argument parsing defaults and errors.

Also compiled: all `engrammer-gpu` test targets (`cargo test -p engrammer-gpu --no-run`), so the sched.rs change does not break `tests/sched_gpu.rs`.

Not tested: anything that touches the GPU, the scheduler loop with real requests, the cancel path against a live sequence, and the HTTP connection code paths beyond parsing.

## Open risks

1. Prefix sharing is not used. `Scheduler::open_sequence` only reuses checkpoints, and this server never calls `store_checkpoint`. Multi-turn load (`--turns > 1`) therefore re-prefills the whole conversation each turn. This is the largest effect on TTFT in agent-like runs. A follow-up could store a checkpoint at the end of each completed request (the prefix must be page-aligned, and this costs VRAM for the copies).
2. Scheduler under many streams. Decode runs as one batch of up to `--cap`. Slots are not checked at submit, so requests beyond `--cap` wait in the FIFO queue (head-of-line blocking; the queue head blocks the others). One prefill chunk per step means a 16k prompt takes about 32 steps at chunk 512, and each step also includes a decode call, so ITL rises while prefills run. The scheduler's step cost and its synchronisation counts were not measured in this change.
3. Stale admission. The submit-time VRAM and page check can pass and then fail when the queue head is admitted later. Then the head waits until its request timeout. There is no re-check or early 503 for queued requests.
4. Cancellation latency. A cancel takes effect between steps, so up to one decode step plus one prefill chunk passes before the sequence is released. Disconnects are noticed within 250 ms while idle, or on the next write while streaming.
5. Non-streaming disconnects are detected only by the 250 ms peek loop. A long non-streaming request can keep running for that long after the client leaves (it is cancelled, not completed).
6. Special-token text in prompts. `Tokenizer::encode` parses special tokens, so user text containing `<|im_end|>` becomes control tokens (see the note in `tokenizer/src/chat.rs`). The raw `/v1/completions` prompt has the same property. Use `encode_opts(.., false)` for message content if this matters.
7. `--chunk` is also the model's `max_tokens`. Scratch rows are `max(chunk, MAX_BATCH)` (`forward.rs`), so `--cap` up to MAX_BATCH works for any chunk. A large chunk costs scratch VRAM, which is not measured here.
8. Decoding cost. Each token re-decodes the whole output so far (O(n²) per request, small for 4096 tokens but not free). The held-back U+FFFD also delays the last characters until the next token, or the finish event.
9. Fatal device errors exit the process (status 2). There is no supervisor and no restart.
10. HTTP is minimal: HTTP/1.1 with `Connection: close` on every response, no keep-alive, no chunked request bodies (411), no TLS, no auth. Keep it on loopback.
11. The "3-column token streaming" in the request: I could not identify a specific issue in sched.rs that matches it. If you meant the three prompt-length classes of serve_mix (128/2048/8192) or the three mapped-layer columns, tell me which and I will look at it.
12. Timeouts count queue wait, so a short `--req-timeout-s` under load turns queueing into 504s. The loadgen reports this as `timeout_rate`.
