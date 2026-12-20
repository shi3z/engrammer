#!/usr/bin/env python3
"""Batched expert-cache simulation on recorded routing traces (pure Python, analysis only).

Replays decode steps of B concurrent sequences against one layer's expert cache. Each step the cache sees the union of
the B sequences' top-8 experts (set-level plan). Policies:
  LRU(S)            S slots, exact LRU over slots not needed in the step (the device plan's semantics)
  pinned F + LRU    F slots hold the top-F TRAIN-frequency experts of the layer (never evicted), S-F slots LRU
  pair (F=0)        the device's previous per-pair LRU (lookup in token order), for comparison: refetches
Streams: 20 prompts x decode offsets (0, 43, 86) plus 4 prompts at offset 107 = 64 streams, so every batch size
(1, 8, 16, 32) divides the stream count. A stream at offset o reads decode token (o + t) mod L_k at step t (L_k = 128,
or 60 for test long_2, which wraps on itself). Batches are consecutive groups of B streams in a fixed order; each batch
runs H = 128 steps from a cold cache.
Bytes are misses (unique experts not resident at the step, both filled and zero-copy served) x 2.30 MB, divided by
the decoded tokens of the batch (B x H). The pinned set's warm-up fills (F per layer per batch) are reported apart.
Usage: python3 -I sim.py <trace_dir> <out_json>
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

TOP_K = 8
N_EXPERT = 256
EXPERT_BYTES = 2.30e6
MAPPED = [37, 38, 39]
COMPARE = [5, 20, 30]
LAYERS = MAPPED + COMPARE
SLOTS = [16, 32, 64, 96, 128, 192, 256]
PINS = [0, 8, 16, 32, 64]
BATCHES = [1, 8, 16, 32]
OFFSETS = [0, 43, 86]
BUDGET = 3 * 128  # total slots for the 3 mapped layers (uniform 128 each)

DATA = {}   # split -> {'decode': [trace][layer][L][8], 'streams': [(trace, offset)], 'freq': {layer: [count]}}


def load(trace_dir):
    for split in ('train', 'test'):
        traces = []
        for path in sorted(glob.glob(os.path.join(trace_dir, f'trace_*_{split}_*.json'))):
            with open(path) as f:
                d = json.load(f)
            routing = d['routing']  # [layer][token][8]
            n_p = d['prompt_tokens']
            dec = [[row for row in layer[n_p:]] for layer in routing]
            traces.append(dict(id=d['id'], domain=d['domain'], dec=dec, L=len(dec[0])))
        traces.sort(key=lambda t: t['id'])
        L = 128  # steps per batch run; a trace shorter than L (test long_2 has 60 generated tokens) wraps on itself
        streams = []
        for off in OFFSETS:
            for k in range(len(traces)):
                streams.append((k, off))
        # 20 prompts x 3 offsets = 60 streams; 4 more (first four prompts at offset 107) make 64 so every batch size in
        # BATCHES divides the stream count
        for k in range(4):
            streams.append((k, 107))  # 64 streams in total
        freq = {l: [0] * N_EXPERT for l in LAYERS}
        if split == 'train':
            for t in traces:
                for l in LAYERS:
                    for row in t['dec'][l]:
                        for e in row:
                            freq[l][e] += 1
        DATA[split] = dict(traces=traces, streams=streams, L=L, freq=freq)


def pins_for(split_train, layer, F):
    """Top-F experts by TRAIN decode-token frequency (ties: lower id)."""
    cnt = DATA['train']['freq'][layer]
    return sorted(range(N_EXPERT), key=lambda e: (-cnt[e], e))[:F]


def batch_ids(split, layer, batch_streams):
    """[H][B*8] expert ids: step t takes decode token (offset + t) mod L of each stream."""
    d = DATA[split]
    H = d['L']
    out = []
    for t in range(H):
        row = []
        for (k, off) in batch_streams:
            tr = d['traces'][k]
            row.extend(tr['dec'][layer][(off + t) % tr['L']])
        out.append(row)
    return out


def sim_set(steps, B, S, pin):
    """Set-level plan: hits refresh, misses (sorted by id) take the LRU slots not needed in this step."""
    F = len(pin)
    nlru = S - F
    pinset = set(pin)
    owner = [-1] * nlru
    stamp = [0] * nlru
    table = {}
    misses = fills = host = uniq = pair_hits = pairs = 0
    for t, row in enumerate(steps):
        cur = t + 1
        need = set(row)
        pairs += len(row)
        uniq += len(need)
        for e in row:
            if e in pinset or e in table:
                pair_hits += 1
        mlist = []
        for e in sorted(need):
            if e in pinset:
                continue
            s = table.get(e)
            if s is not None:
                stamp[s] = cur
            else:
                mlist.append(e)
        misses += len(mlist)
        if not mlist:
            continue
        elig = [s for s in range(nlru) if owner[s] < 0 or owner[s] not in need]
        elig.sort(key=lambda s: (stamp[s], s))
        k = min(len(mlist), len(elig))
        for i in range(k):
            e, v = mlist[i], elig[i]
            old = owner[v]
            if old >= 0:
                del table[old]
            owner[v] = e
            table[e] = v
            stamp[v] = cur
        fills += k
        host += len(mlist) - k
    return dict(pairs=pairs, unique=uniq, pair_hits=pair_hits, misses=misses, fills=fills, host=host, double=0)


def sim_pair(steps, B, S, pin):
    """Device per-pair plan of the earlier cache_lookup: pairs in token order, a miss evicts the LRU slot whose stamp is
    not the current step (touched earlier in the same step). Counts refetches: fills of experts that were resident at
    the start of the step and were evicted earlier in the same step (the set-level plan never does this)."""
    F = len(pin)
    nlru = S - F
    pinset = set(pin)
    owner = [-1] * nlru
    stamp = [0] * nlru
    table = {}
    misses = fills = host = pair_hits = pairs = double = 0
    for t, row in enumerate(steps):
        cur = t + 1
        pre = set(table)  # resident at step start
        for e in row:
            pairs += 1
            if e in pinset:
                pair_hits += 1
                continue
            s = table.get(e)
            if s is not None:
                stamp[s] = cur
                pair_hits += 1
                continue
            misses += 1
            cands = [v for v in range(nlru) if stamp[v] != cur]
            if not cands:
                host += 1
                continue
            v = min(cands, key=lambda v: (stamp[v], v))
            old = owner[v]
            if old >= 0:
                del table[old]
            owner[v] = e
            table[e] = v
            stamp[v] = cur
            fills += 1
            if e in pre:
                double += 1  # refetch

    return dict(pairs=pairs, unique=None, pair_hits=pair_hits, misses=misses, fills=fills, host=host, double=double)


def run_job(job):
    split, layer, B, S, F, mode = job
    pin = pins_for('train', layer, F)[:F] if F else []
    tot = dict(pairs=0, unique=0, pair_hits=0, misses=0, fills=0, host=0, double=0, tokens=0)
    d = DATA[split]
    streams = d['streams']
    nb = len(streams) // B
    for b in range(nb):
        bs = streams[b * B:(b + 1) * B]
        steps = batch_ids(split, layer, bs)
        r = sim_set(steps, B, S, pin) if mode == 'set' else sim_pair(steps, B, S, pin)
        for k, v in r.items():
            if v is not None:
                tot[k] += v
        tot['tokens'] += B * d['L']
    tok = tot['tokens']
    res = dict(split=split, layer=layer, B=B, S=S, F=F, mode=mode, tokens=tok, batches=nb)
    res['pair_hit_rate'] = round(tot['pair_hits'] / tot['pairs'], 4)
    if mode == 'set':
        res['unique_miss_rate'] = round(tot['misses'] / tot['unique'], 4)
    res['pair_miss_rate'] = round(1 - tot['pair_hits'] / tot['pairs'], 4)
    res['bytes_per_token'] = round(tot['misses'] * EXPERT_BYTES / tok, 1)
    res['fills_per_token'] = round(tot['fills'] / tok, 3)
    res['host_per_token'] = round(tot['host'] / tok, 3)
    res['refetches'] = tot['double']  # pair mode only: fills of experts resident at step start
    res['warmup_bytes_per_run'] = F * EXPERT_BYTES * nb  # pinned preload, per layer, all batches of the split
    return res


def main():
    trace_dir, out_path = sys.argv[1], sys.argv[2]
    load(trace_dir)
    jobs = []
    for split in ('train', 'test'):
        for layer in LAYERS:
            for B in BATCHES:
                for S in SLOTS:
                    for F in PINS:
                        if F <= S:
                            jobs.append((split, layer, B, S, F, 'set'))
                    jobs.append((split, layer, B, S, 0, 'pair'))
    with Pool(8) as p:
        results = p.map(run_job, jobs, chunksize=4)
    out = dict(config=dict(top_k=TOP_K, experts=N_EXPERT, expert_bytes=EXPERT_BYTES, mapped=MAPPED, compare=COMPARE,
                           slots=SLOTS, pins=PINS, batches=BATCHES, offsets=OFFSETS, budget=BUDGET,
                           decode_len=DATA['test']['L'], streams=len(DATA['test']['streams'])),
               results=results)
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=1)
    print('jobs', len(results), 'written', out_path)


if __name__ == '__main__':
    main()
