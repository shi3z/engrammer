#!/usr/bin/env python3
"""Tokens per expert per layer per step for batched decode (B = 8, 16, 24, 32) on the recorded routing traces.

Same stream layout as analysis/expert_cache/sim.py: test-split traces, 64 streams (offsets 0, 43, 86 for each trace and
107 for the first four), decode step t of a stream at offset o reads decode token (o + t) mod L. Batches are consecutive
groups of B streams (floor(64 / B) batches; B = 24 leaves 16 streams unused). Each (batch, step, layer) gives B * 8
(token, slot) pairs over experts; an expert's count is the number of pairs routed to it. The histogram counts
(batch, step, layer, expert) with count > 0 in the buckets 1, 2-4, 5-16, >16, separately for the mapped layers (37, 38, 39)
and the resident layers (all other layers).
Usage: python3 -I histogram.py <trace_dir> <out_json>
"""
import glob
import json
import os
import sys
from collections import Counter

MAPPED = [37, 38, 39]
BATCHES = [8, 16, 24, 32]
N_EXPERT = 256
BUCKETS = [('1', 1, 1), ('2-4', 2, 4), ('5-16', 5, 16), ('>16', 17, 10 ** 9)]


def load(trace_dir):
    traces = []
    for path in sorted(glob.glob(os.path.join(trace_dir, 'trace_*_test_*.json'))):
        with open(path) as f:
            d = json.load(f)
        n_p = d['prompt_tokens']
        dec = [layer[n_p:] for layer in d['routing']]   # [layer][token][8]
        traces.append(dict(id=d['id'], dec=dec, L=len(dec[0])))
    traces.sort(key=lambda t: t['id'])
    return traces


def streams(traces):
    s = [(k, off) for off in (0, 43, 86) for k in range(len(traces))]
    s += [(k, 107) for k in range(4)]
    return s   # 64 streams


def bucket_of(c):
    for name, lo, hi in BUCKETS:
        if lo <= c <= hi:
            return name
    return None


def main():
    traces = load(sys.argv[1])
    st = streams(traces)
    H = 128
    out = {'batches': {}, 'note': 'per (B, class) counts of experts with count>0 over batch steps; pairs = B*8 per step'}
    for B in BATCHES:
        nb = len(st) // B
        res = {}
        for cls, layers in (('mapped', MAPPED), ('resident', [l for l in range(40) if l not in MAPPED])):
            hist = Counter()
            pairs_in = Counter()
            uniq_sum = 0
            steps = 0
            maxc = 0
            for b in range(nb):
                bs = st[b * B:(b + 1) * B]
                for t in range(H):
                    for l in layers:
                        cnt = [0] * N_EXPERT
                        for (k, off) in bs:
                            tr = traces[k]
                            for e in tr['dec'][l][(off + t) % tr['L']]:
                                cnt[e] += 1
                        steps += 1
                        for e, c in enumerate(cnt):
                            if c:
                                hist[bucket_of(c)] += 1
                                uniq_sum += 1
                                pairs_in[bucket_of(c)] += c
                                maxc = max(maxc, c)
            total = sum(hist.values())
            res[cls] = {
                'layer_steps': steps,
                'unique_experts_per_layer_step': round(uniq_sum / steps, 2),
                'experts_by_bucket': {n: hist[n] for n, _, _ in BUCKETS},
                'share_of_experts': {n: round(hist[n] / total, 4) for n, _, _ in BUCKETS},
                'share_of_pairs': {n: round(pairs_in[n] / (B * 8 * steps), 4) for n, _, _ in BUCKETS},
                'max_count': maxc,
            }
        out['batches'][str(B)] = {'batches_used': nb, **res}
    with open(sys.argv[2], 'w') as f:
        json.dump(out, f, indent=1)
    for B in BATCHES:
        for cls in ('mapped', 'resident'):
            r = out['batches'][str(B)][cls]
            print(f"B={B:2d} {cls:8s} uniq/layer-step={r['unique_experts_per_layer_step']:6.2f} "
                  f"experts%={r['share_of_experts']} pairs%={r['share_of_pairs']} max={r['max_count']}")


if __name__ == '__main__':
    main()
