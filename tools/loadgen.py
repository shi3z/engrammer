#!/usr/bin/env python3
"""Agent-like load generator for the serve_http server (Python 3 stdlib only).

Run as:  python3 -I tools/loadgen.py --url http://127.0.0.1:8080 --concurrency 4 --requests 16 \
             --input-lens 512,2048,8192,16384 --max-tokens 512 --turns 3 --stream --out run.json

Conversations: --requests counts requests in total. A conversation has --turns requests (the last one may be
shorter). Turn 1 sends a deterministic document of about L tokens (L taken round-robin from --input-lens). Each later
turn appends the server's previous answer and a new user message of about max(64, L/8) tokens, so the prefix is shared
across turns. Client threads (--concurrency) pull conversations from a queue; each conversation runs its turns in
order. A conversation stops at its first failed turn.

Text: prose and code-like blocks generated from --seed (not random bytes). Token counts are approximate when
generated (--chars-per-token); the recorded counts are the server's usage.prompt_tokens / completion_tokens.

Output: one JSON object on stdout (and in --out if given). Times are in milliseconds. For non-streaming requests the
TTFT is the total time (there is no first event).
"""
import argparse
import http.client
import json
import math
import queue
import random
import socket
import sys
import threading
import time
import urllib.parse

WORDS = (
    "agent tool context memory cache latency throughput prefill decode token batch slot page kernel register warp "
    "stream queue scheduler request response model layer expert routing attention gradient buffer device host bandwidth "
    "measure report summary plan review change file path config option value error timeout retry backoff session "
    "document section paragraph result step input output system user assistant evidence test build deploy rollback "
    "budget limit window sample median tail percentile"
).split()
IDENTS = ("alpha beta gamma delta buffer cursor index offset limit weight bias scale state tokens pages slots "
          "logits sample route expert cache queue batch step").split()


def sentence(rng):
    n = rng.randint(8, 20)
    s = " ".join(rng.choice(WORDS) for _ in range(n))
    return s[:1].upper() + s[1:] + rng.choice([".", ".", ".", "?", "!"])


def prose(rng, chars):
    out = []
    size = 0
    while size < chars:
        para = " ".join(sentence(rng) for _ in range(rng.randint(3, 6))) + "\n\n"
        out.append(para)
        size += len(para)
    return "".join(out)


def code_block(rng):
    name = "_".join(rng.choice(IDENTS) for _ in range(2))
    lines = []
    if rng.random() < 0.6:
        args = ", ".join(rng.choice(IDENTS) for _ in range(rng.randint(1, 4)))
        lines.append(f"def {name}({args}):")
        lines.append(f'    """{sentence(rng)}"""')
        for _ in range(rng.randint(3, 10)):
            v, w = rng.choice(IDENTS), rng.choice(IDENTS)
            k = rng.randint(0, 255)
            kind = rng.random()
            if kind < 0.5:
                lines.append(f"    {v} = {w}[{k}] * {rng.random():.4f} + {rng.choice(IDENTS)}")
            elif kind < 0.8:
                lines.append(f"    if {v} > {k}:  # {rng.choice(WORDS)} {rng.choice(WORDS)}")
                lines.append(f"        {v} = max({v}, {k})")
            else:
                lines.append(f"    {v} = [{w} for {w} in range({k})]")
        lines.append(f"    return {rng.choice(IDENTS)}")
    else:
        lines.append(f"fn {name}(xs: &[f32], n: usize) -> f32 {{")
        for _ in range(rng.randint(3, 8)):
            lines.append(f"    let {rng.choice(IDENTS)} = xs[{rng.randint(0, 255)}] * {rng.random():.3f};")
        lines.append(f"    // {sentence(rng)}")
        lines.append("    n as f32")
        lines.append("}")
    return "\n".join(lines) + "\n\n"


def code(rng, chars):
    out = []
    size = 0
    while size < chars:
        b = code_block(rng)
        out.append(b)
        size += len(b)
    return "".join(out)


def make_text(rng, tokens, cpt):
    """Deterministic document of about `tokens` tokens: alternating prose and code sections."""
    chars = max(16, int(tokens * cpt))
    parts = []
    size = 0
    while size < chars:
        piece = prose(rng, rng.randint(600, 1500)) if rng.random() < 0.5 else code(rng, rng.randint(600, 1500))
        parts.append(piece)
        size += len(piece)
    text = "".join(parts)[:chars]
    return text + "\n\nQuestion " + str(rng.randint(1000, 9999)) + ": summarize the material above in a few sentences."


def pct(values, p):
    """Nearest-rank percentile; None when empty."""
    if not values:
        return None
    v = sorted(values)
    return v[int(round((len(v) - 1) * p))]


def summary(values):
    if not values:
        return {"n": 0, "p50": None, "p95": None, "mean": None}
    return {"n": len(values), "p50": round(pct(values, 0.5), 2), "p95": round(pct(values, 0.95), 2),
            "mean": round(sum(values) / len(values), 2)}


class Target:
    def __init__(self, url):
        u = urllib.parse.urlsplit(url)
        if u.scheme != "http" or not u.hostname:
            raise SystemExit("--url must be http://host:port")
        self.host = u.hostname
        self.port = u.port or 80
        self.prefix = u.path.rstrip("/")


def post_request(target, path, payload, stream, timeout):
    """One request. Returns a record dict (no text kept except `text`)."""
    rec = {"status": "ok", "http_status": None, "error_type": None, "finish_reason": None,
           "prompt_tokens": None, "output_tokens": 0, "ttft_ms": None, "total_ms": None, "itl_ms": [],
           "text": ""}
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(target.host, target.port, timeout=timeout)
    t0 = time.monotonic()
    token_times = []
    try:
        conn.request("POST", target.prefix + path, body=body,
                     headers={"Content-Type": "application/json",
                              "Accept": "text/event-stream" if stream else "application/json"})
        resp = conn.getresponse()
        rec["http_status"] = resp.status
        if resp.status != 200:
            data = resp.read()
            try:
                err = json.loads(data.decode("utf-8")).get("error", {})
            except (ValueError, AttributeError):
                err = {}
            rec["error_type"] = err.get("type") or f"http_{resp.status}"
            rec["status"] = "timeout" if resp.status == 504 else "error"
        elif not stream:
            obj = json.loads(resp.read().decode("utf-8"))
            ch = obj["choices"][0]
            rec["text"] = (ch.get("message") or {}).get("content", ch.get("text", "")) or ""
            rec["finish_reason"] = ch.get("finish_reason")
            u = obj.get("usage") or {}
            rec["prompt_tokens"] = u.get("prompt_tokens")
            rec["output_tokens"] = u.get("completion_tokens", 0)
            rec["total_ms"] = (time.monotonic() - t0) * 1e3
            rec["ttft_ms"] = rec["total_ms"]
        else:
            pieces = []
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                ev = json.loads(data.decode("utf-8"))
                if "error" in ev:
                    rec["error_type"] = ev["error"].get("type", "error")
                    rec["status"] = "timeout" if rec["error_type"] == "timeout" else "error"
                    continue
                ch = ev["choices"][0]
                delta = ch.get("delta", {}) if "delta" in ch else {"content": ch.get("text")}
                if delta.get("content") is not None:
                    token_times.append(time.monotonic())
                    pieces.append(delta["content"])
                if ch.get("finish_reason"):
                    rec["finish_reason"] = ch["finish_reason"]
                if "usage" in ev:
                    rec["prompt_tokens"] = ev["usage"].get("prompt_tokens")
                    rec["output_tokens"] = ev["usage"].get("completion_tokens", 0)
            rec["text"] = "".join(pieces)
            rec["total_ms"] = (time.monotonic() - t0) * 1e3
            if token_times:
                rec["ttft_ms"] = (token_times[0] - t0) * 1e3
                rec["itl_ms"] = [(b - a) * 1e3 for a, b in zip(token_times, token_times[1:])]
            if rec["output_tokens"] == 0:
                rec["output_tokens"] = len(token_times)
    except socket.timeout:
        rec["status"] = "client_timeout"
        rec["error_type"] = "client_timeout"
        rec["total_ms"] = (time.monotonic() - t0) * 1e3
    except (OSError, http.client.HTTPException, ValueError) as e:
        rec["status"] = "error"
        rec["error_type"] = type(e).__name__
        rec["total_ms"] = (time.monotonic() - t0) * 1e3
    finally:
        conn.close()
    if rec["status"] == "ok" and rec["finish_reason"] is None:
        rec["status"] = "error"
        rec["error_type"] = rec["error_type"] or "no_finish_reason"
    return rec


def run_conversation(plan, args, target, results, lock, done_counter, shared_ctx=""):
    rng = random.Random(f"{args.seed}:{plan['conv']}")
    L = plan["input_len"]
    messages = []
    prompt = ""
    for turn in range(plan["turns"]):
        tokens = L if turn == 0 else (args.followup_tokens or max(64, L // 8))
        if shared_ctx and turn == 0:
            # branching agents: one shared context, then this agent's own question
            user = shared_ctx + "\n\nAgent " + str(plan["conv"]) + " question: " + make_text(rng, 64, args.chars_per_token)
        else:
            user = make_text(rng, tokens, args.chars_per_token)
        extra = {"share_prefix_tokens": args.share_prefix_tokens} if args.share_prefix_tokens else {}
        if args.endpoint == "chat":
            messages.append({"role": "user", "content": user})
            payload = {"messages": messages, "max_tokens": args.max_tokens, "stream": args.stream, **extra}
            path = "/v1/chat/completions"
        else:
            prompt = (prompt + "\n\n" if prompt else "") + user
            payload = {"prompt": prompt, "max_tokens": args.max_tokens, "stream": args.stream, **extra}
            path = "/v1/completions"
        rec = post_request(target, path, payload, args.stream, args.client_timeout_s)
        rec.update({"conv": plan["conv"], "turn": turn, "input_len": L})
        text = rec.pop("text")
        with lock:
            results.append(rec)
            done_counter[0] += 1
            n = done_counter[0]
        if args.progress:
            sys.stderr.write(f"[{n}/{args.requests}] conv {plan['conv']} turn {turn} status {rec['status']} "
                             f"prompt {rec['prompt_tokens']} out {rec['output_tokens']} "
                             f"ttft {rec['ttft_ms'] and round(rec['ttft_ms'])} ms total {round(rec['total_ms'] or 0)} ms\n")
            sys.stderr.flush()
        if rec["status"] != "ok":
            return
        if args.endpoint == "chat":
            messages.append({"role": "assistant", "content": text})
        else:
            prompt = prompt + "\n\n" + text


def build_plans(args):
    n_conv = math.ceil(args.requests / args.turns)
    plans = []
    remaining = args.requests
    for c in range(n_conv):
        turns = min(args.turns, remaining)
        remaining -= turns
        plans.append({"conv": c, "turns": turns, "input_len": args.input_lens[c % len(args.input_lens)]})
    return plans


def aggregate(results, wall, args):
    ok = [r for r in results if r["status"] == "ok"]
    errors = {}
    for r in results:
        if r["status"] != "ok":
            key = r["error_type"] or r["status"]
            errors[key] = errors.get(key, 0) + 1
    timeouts = sum(1 for r in results if r["status"] in ("timeout", "client_timeout"))
    out_tokens = sum(int(r["output_tokens"] or 0) for r in results)
    ttft = [r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]
    pooled_itl = [x for r in ok for x in r["itl_ms"]]
    per_req_itl_p50 = [pct(r["itl_ms"], 0.5) for r in ok if r["itl_ms"]]
    per_req_itl_p95 = [pct(r["itl_ms"], 0.95) for r in ok if r["itl_ms"]]
    per_req_tok_s = [r["output_tokens"] / (r["total_ms"] / 1e3) for r in ok
                     if r["total_ms"] and r["output_tokens"]]
    latency = [r["total_ms"] for r in ok if r["total_ms"] is not None]
    # time per output token after the first: (total - ttft) / (output tokens - 1)
    tpot = [(r["total_ms"] - r["ttft_ms"]) / (r["output_tokens"] - 1) for r in ok
            if r["total_ms"] is not None and r["ttft_ms"] is not None and (r["output_tokens"] or 0) > 1]
    prompt_tokens = [r["prompt_tokens"] for r in results if r["prompt_tokens"] is not None]
    by_len = {}
    for L in args.input_lens:
        rs = [r for r in results if r["input_len"] == L]
        rok = [r for r in rs if r["status"] == "ok"]
        by_len[str(L)] = {
            "requests": len(rs),
            "ok": len(rok),
            "ttft_ms_p50": summary([r["ttft_ms"] for r in rok if r["ttft_ms"] is not None])["p50"],
            "itl_ms_p50": pct([x for r in rok for x in r["itl_ms"]], 0.5),
        }
    out = {
        "config": {
            "url": args.url, "endpoint": args.endpoint, "concurrency": args.concurrency, "requests": args.requests,
            "input_lens": args.input_lens, "max_tokens": args.max_tokens, "turns": args.turns, "stream": args.stream,
            "seed": args.seed, "client_timeout_s": args.client_timeout_s,
        },
        "wall_s": round(wall, 2),
        "requests_done": len(results),
        "ok": len(ok),
        "errors": errors,
        "error_count": len(results) - len(ok),
        "timeouts": timeouts,
        "timeout_rate": round(timeouts / len(results), 4) if results else None,
        "output_tokens": out_tokens,
        "agg_output_tok_s": round(out_tokens / wall, 2) if wall > 0 else None,
        "ttft_ms": summary(ttft),
        "itl_ms_pooled": summary(pooled_itl),
        "itl_ms_per_request_p50": summary(per_req_itl_p50),
        "itl_ms_per_request_p95": summary(per_req_itl_p95),
        "per_request_tok_s": summary(per_req_tok_s),
        "request_latency_ms": summary(latency),
        "tpot_ms": summary(tpot),
        "prompt_tokens": {"sum": sum(prompt_tokens), "mean": round(sum(prompt_tokens) / len(prompt_tokens), 1)
                          if prompt_tokens else None},
        "by_input_len": by_len,
    }
    if args.per_request:
        out["per_request"] = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items() if k != "itl_ms"}
                              for r in results]
    return out


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8080", help="server base URL")
    p.add_argument("--endpoint", choices=["chat", "completions"], default="chat")
    p.add_argument("--concurrency", "-C", type=int, default=4, help="client threads")
    p.add_argument("--requests", "-N", type=int, default=16, help="total requests (turns included)")
    p.add_argument("--input-lens", default="512,2048,8192,16384", help="comma list of input sizes in tokens")
    p.add_argument("--max-tokens", type=int, default=512, help="output tokens per request (1..4096)")
    p.add_argument("--turns", type=int, default=1, help="requests per conversation (later turns share the prefix)")
    p.add_argument("--stream", action="store_true", help="use SSE streaming (ITL and TTFT are measured)")
    p.add_argument("--followup-tokens", type=int, default=0,
                   help="size of each later user message in tokens (default max(64, L/8))")
    p.add_argument("--shared-context-tokens", type=int, default=0,
                   help="branching agents: every conversation starts with the same context of about this many tokens, "
                        "then its own question (turn 1 is then context + question)")
    p.add_argument("--share-prefix-tokens", type=int, default=0,
                   help="send share_prefix_tokens: the server stores one checkpoint for the first N prompt tokens")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--chars-per-token", type=float, default=3.5, help="text generation density (approximate)")
    p.add_argument("--client-timeout-s", type=float, default=900.0, help="socket timeout per request")
    p.add_argument("--out", help="also write the JSON result to this file")
    p.add_argument("--per-request", action="store_true", help="include one record per request in the output")
    p.add_argument("--quiet", action="store_true", help="no progress lines on stderr")
    args = p.parse_args(argv)
    try:
        args.input_lens = [int(x) for x in args.input_lens.split(",") if x.strip()]
    except ValueError:
        p.error("--input-lens must be a comma list of integers")
    if not args.input_lens or min(args.input_lens) < 1:
        p.error("--input-lens must be positive")
    if not (1 <= args.max_tokens <= 4096):
        p.error("--max-tokens must be in 1..4096")
    if args.concurrency < 1 or args.requests < 1 or args.turns < 1:
        p.error("--concurrency, --requests and --turns must be at least 1")
    args.progress = not args.quiet
    return args


def main(argv):
    args = parse_args(argv)
    target = Target(args.url)
    plans = build_plans(args)
    q = queue.Queue()
    for pl in plans:
        q.put(pl)
    results = []
    lock = threading.Lock()
    counter = [0]

    shared_ctx = [""]

    def worker():
        while True:
            try:
                pl = q.get_nowait()
            except queue.Empty:
                return
            run_conversation(pl, args, target, results, lock, counter, shared_ctx[0])

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(min(args.concurrency, len(plans)))]
    if args.shared_context_tokens:
        shared_ctx[0] = make_text(random.Random(f"{args.seed}:shared"), args.shared_context_tokens, args.chars_per_token)
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0
    out = aggregate(results, wall, args)
    text = json.dumps(out, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
