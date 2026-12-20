#!/usr/bin/env python3
"""Chooses the pinned count F and the per-layer slot allocation on TRAIN, evaluates on TEST (analysis only).

Reads analysis/expert_cache/sim_results.json (from sim.py). Objective on TRAIN: bytes per decoded token summed over
B in {1, 8, 16, 32} (set-level plan). Greedy allocation: each mapped layer starts at 16 slots; repeatedly the grid step
with the largest TRAIN byte reduction per added slot is taken while the total stays within the budget (3 x 128).
Writes analysis/expert_cache/report.json and PNG figures into docs/measurements/figures/.
Usage: python3 -I report.py <sim_results.json> <report.json> <figure_dir>
"""
import json
import sys

from PIL import Image, ImageDraw, ImageFont

MAPPED = [37, 38, 39]
COMPARE = [5, 20, 30]
SLOTS = [16, 32, 64, 96, 128, 192, 256]
PINS = [0, 8, 16, 32, 64]
BATCHES = [1, 8, 16, 32]
BUDGET = 384


def main():
    sim_path, out_path, fig_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    R = json.load(open(sim_path))
    idx = {}
    for r in R['results']:
        idx[(r['split'], r['layer'], r['B'], r['S'], r['F'], r['mode'])] = r

    def bytes_tok(split, layer, B, S, F):
        return idx[(split, layer, B, S, F, 'set')]['bytes_per_token']

    def train_obj(layer, S, F):  # sum over B of TRAIN bytes per token
        return sum(bytes_tok('train', layer, B, S, F) for B in BATCHES)

    # best F per (layer, S) on TRAIN (F <= S)
    best_F = {}
    best_curve = {}
    for l in MAPPED:
        for S in SLOTS:
            cands = [(train_obj(l, S, F), F) for F in PINS if F <= S]
            v, F = min(cands)
            best_F[(l, S)] = F
            best_curve[(l, S)] = v

    # uniform allocations at 128 slots: LRU, and the F that is best for the sum of the mapped layers on TRAIN
    uni_F = min([F for F in PINS], key=lambda F: sum(train_obj(l, 128, F) for l in MAPPED))

    def greedy(restrict_lru):
        state = {l: 0 for l in MAPPED}  # index into SLOTS
        def cost(l, i):
            S = SLOTS[i]
            return best_curve[(l, S)] if not restrict_lru else train_obj(l, S, 0)
        def used():
            return sum(SLOTS[state[l]] for l in MAPPED)
        steps = []
        while True:
            best = None
            for l in MAPPED:
                i = state[l]
                if i + 1 >= len(SLOTS):
                    continue
                dS = SLOTS[i + 1] - SLOTS[i]
                if used() + dS > BUDGET:
                    continue
                gain = (cost(l, i) - cost(l, i + 1)) / dS
                if best is None or gain > best[0]:
                    best = (gain, l)
            if best is None:
                break
            state[best[1]] += 1
            steps.append((best[1], SLOTS[state[best[1]]], round(best[0], 1)))
        alloc = {l: SLOTS[state[l]] for l in MAPPED}
        pins = {l: (0 if restrict_lru else best_F[(l, alloc[l])]) for l in MAPPED}
        return alloc, pins, steps

    def total_test_tmp(alloc, pins, B):
        return sum(bytes_tok('test', l, B, alloc[l], pins[l]) for l in MAPPED)

    g_lru, g_lru_pins, g_lru_steps = greedy(True)
    g_pin, g_pin_pins, g_pin_steps = greedy(False)

    def total_test(alloc, pins, B):
        return sum(bytes_tok('test', l, B, alloc[l], pins[l]) for l in MAPPED)

    # exhaustive check of the greedy: every grid allocation of the three mapped layers within the budget, F from TRAIN
    import itertools
    best_ex = None
    for combo in itertools.product(SLOTS, repeat=3):
        if sum(combo) > BUDGET:
            continue
        alloc = dict(zip(MAPPED, combo))
        pins = {l: best_F[(l, alloc[l])] for l in MAPPED}
        v = sum(train_obj(l, alloc[l], pins[l]) for l in MAPPED)
        if best_ex is None or v < best_ex[0]:
            best_ex = (v, alloc, pins)
    exhaustive = dict(train_objective=best_ex[0], alloc=best_ex[1], F=best_ex[2],
                      test_bytes_per_token={B: total_test_tmp(best_ex[1], best_ex[2], B) for B in BATCHES})

    uniform = {l: 128 for l in MAPPED}
    rows = []
    for B in BATCHES:
        rows.append(dict(
            B=B,
            uniform_lru_128=total_test(uniform, {l: 0 for l in MAPPED}, B),
            uniform_pinned_128=total_test(uniform, {l: uni_F for l in MAPPED}, B),
            per_layer_lru=total_test(g_lru, {l: 0 for l in MAPPED}, B),
            per_layer_pinned_lru=total_test(g_pin, g_pin_pins, B),
            per_layer_pinned_lru_alloc=dict(g_pin),
            per_layer_pinned_lru_F=dict(g_pin_pins),
        ))
    # unique-miss rates and per-pair device refetch counts, TEST, mapped layers at 128 uniform LRU
    device_cmp = []
    for B in BATCHES:
        for l in MAPPED:
            s = idx[('test', l, B, 128, 0, 'set')]
            p = idx[('test', l, B, 128, 0, 'pair')]
            device_cmp.append(dict(B=B, layer=l, set_bytes_per_token=s['bytes_per_token'],
                                   pair_bytes_per_token=p['bytes_per_token'], pair_refetches=p['refetches'],
                                   set_unique_miss_rate=s['unique_miss_rate'], pair_pair_miss_rate=p['pair_miss_rate']))
    # full TEST table (bytes per token and unique miss rate), every layer, B, S, F
    table = []
    for l in MAPPED + COMPARE:
        for B in BATCHES:
            for S in SLOTS:
                for F in PINS:
                    if F > S:
                        continue
                    r = idx[('test', l, B, S, F, 'set')]
                    table.append(dict(layer=l, B=B, S=S, F=F, unique_miss_rate=r['unique_miss_rate'],
                                      bytes_per_token=r['bytes_per_token'], host_per_token=r['host_per_token'],
                                      warmup_bytes_per_run=r['warmup_bytes_per_run'] // max(1, r['batches'])))
    out = dict(
        note='All numbers are simulations on recorded routing traces (sim.py). Choices use TRAIN only; the rows '
             'in summary are TEST.',
        objective='TRAIN bytes per decoded token summed over B in {1,8,16,32}',
        budget_slots=BUDGET,
        uniform_pinned_F_at_128=uni_F,
        best_F_train={f'{l}_S{S}': best_F[(l, S)] for l in MAPPED for S in SLOTS},
        greedy_lru={'alloc': g_lru, 'steps': g_lru_steps},
        greedy_pinned={'alloc': g_pin, 'F': g_pin_pins, 'steps': g_pin_steps},
        summary_test_bytes_per_token_sum_over_mapped=rows,
        exhaustive_pinned_allocation=exhaustive,
        device_plan_vs_per_pair_test=device_cmp,
        table_test=table,
    )
    json.dump(out, open(out_path, 'w'), indent=1)
    for r in rows:
        print(r['B'], round(r['uniform_lru_128']), round(r['uniform_pinned_128']), round(r['per_layer_lru']),
              round(r['per_layer_pinned_lru']), r['per_layer_pinned_lru_alloc'], r['per_layer_pinned_lru_F'])
    print('uniform pinned F', uni_F, 'greedy LRU', g_lru, 'greedy pinned', g_pin, g_pin_pins)
    make_figures(idx, best_F, fig_dir)


def make_figures(idx, best_F, fig_dir):
    """Line charts of MB per decoded token against slots per layer (TEST, set-level plan). Points are placed by slot
    count; a series without a value at a slot count is simply not drawn there."""
    font = ImageFont.load_default()
    W, H = 900, 540
    x0, y0, x1, y1 = 110, 70, W - 40, H - 80
    colors = {'LRU': '#1f4e79', 'pinned F=64 + LRU': '#c55a11'}

    def chart(path, title, series):
        im = Image.new('RGB', (W, H), 'white')
        d = ImageDraw.Draw(im)
        vals = [v for s_ in series for _, v in s_['pts']]
        ymax = max(vals) * 1.1
        d.text((x0, 16), title, fill='#222222', font=font)
        d.text((x0, 36), 'y: MB transferred per decoded token, this layer only (simulation)', fill='#555555', font=font)
        for k in range(6):
            yy = y1 - (y1 - y0) * k / 5
            d.line([(x0, yy), (x1, yy)], fill='#dddddd')
            d.text((x0 - 52, yy - 6), f'{ymax * k / 5:.2f}', fill='#222222', font=font)
        xpos = {S: x0 + (x1 - x0) * i / (len(SLOTS) - 1) for i, S in enumerate(SLOTS)}
        for S in SLOTS:
            d.text((xpos[S] - 10, y1 + 8), str(S), fill='#222222', font=font)
        d.text((x0, y1 + 30), 'slots per layer (pinned slots included)', fill='#222222', font=font)
        for i, s_ in enumerate(series):
            pts = [(xpos[S], y1 - (y1 - y0) * v / ymax) for S, v in s_['pts']]
            if len(pts) > 1:
                d.line(pts, fill=s_['color'], width=3)
            for x, y in pts:
                d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=s_['color'])
            d.text((x1 - 190, y0 + 18 * i), s_['name'], fill=s_['color'], font=font)
        im.save(path)

    for layer in [37]:
        for B in [1, 32]:
            series = []
            for name, F in [('LRU', 0), ('pinned F=64 + LRU', 64)]:
                pts = [(S, idx[('test', layer, B, S, F, 'set')]['bytes_per_token'] / 1e6) for S in SLOTS if F <= S]
                series.append(dict(name=name, color=colors[name], pts=pts))
            chart(f'{fig_dir}/expert_cache_bytes_vs_slots_L{layer}_B{B}.png',
                  f'Layer {layer}, B={B}, TEST (simulation): LRU vs pinned 64 + LRU', series)


if __name__ == '__main__':
    main()
