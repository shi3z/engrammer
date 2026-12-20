#!/usr/bin/env python3
"""Expert placement study on recorded MoE routing traces (CPU only, analysis).

Reads trace_<domain>_<split>_<i>.json written by crates/gpu/examples/routing_record.rs.
Computes per-layer usage and locality statistics, simulates expert placement policies on decode
tokens for the mapped layers 37-39, and writes the numbers to a JSON file and PNG figures.

Usage: python3 -I policy_sim.py <trace_dir> <out_json> <figure_dir>
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

N_EXPERTS = 256
TOP_K = 8
EXPERT_BYTES = 2.30e6  # one expert fill for layers 37-39 (given in the task)
MAPPED = [37, 38, 39]
COMPARE_LAYER = 20
S_VALUES = [64, 128, 256]
POLICIES = ['zero_copy', 'static', 'lru', 'lfu', 'hybrid', 'ngram', 'recency']
DOMAINS = ['ja', 'en', 'code', 'math', 'long']
AGEING_PERIOD = 128  # LFU: halve every count every 128 tokens
NGRAM_ORDER = 2
WINDOW = 32
LOCAL_WINDOW = 8


def load(trace_dir):
    out = []
    for path in sorted(glob.glob(os.path.join(trace_dir, 'trace_*.json'))):
        with open(path) as f:
            d = json.load(f)
        routing = np.asarray(d['routing'], dtype=np.int32)  # [layers, tokens, 8]
        assert routing.shape[2] == TOP_K and routing.shape[1] == len(d['tokens'])
        out.append(dict(file=os.path.basename(path), id=d['id'], domain=d['domain'], split=d['split'],
                        index=d['index'], n_prompt=d['prompt_tokens'], n_gen=d['generated_tokens'],
                        n_tokens=routing.shape[1], n_layers=routing.shape[0], routing=routing))
    return out


def membership(routing_l):
    """[T, 8] expert ids -> [T, 256] boolean membership matrix."""
    T = routing_l.shape[0]
    M = np.zeros((T, N_EXPERTS), dtype=bool)
    M[np.repeat(np.arange(T), TOP_K), routing_l.reshape(-1)] = True
    return M


def usage_locality(sessions, layer):
    Ms = [membership(s['routing'][layer]) for s in sessions]
    counts = np.sum([M.sum(axis=0) for M in Ms], axis=0).astype(np.int64)
    n_tokens = int(sum(M.shape[0] for M in Ms))
    p = counts / counts.sum()
    nz = p[p > 0]
    entropy = float(-(nz * np.log2(nz)).sum())
    distinct_win = []
    for M in Ms:
        for w0 in range(0, M.shape[0] - WINDOW + 1, WINDOW):
            distinct_win.append(int(M[w0:w0 + WINDOW].any(axis=0).sum()))
    num1 = den1 = numW = denW = base_num = base_den = 0
    for M in Ms:
        A, B = M[:-1], M[1:]
        num1 += int((A & B).sum())
        den1 += int(A.sum())
        T = M.shape[0]
        if T < 2:
            continue
        C = np.vstack([np.zeros((1, N_EXPERTS), np.int64), np.cumsum(M, axis=0, dtype=np.int64)])
        t = np.arange(1, T)
        lo = np.maximum(0, t - LOCAL_WINDOW)
        W = (C[t] - C[lo]) > 0  # used within the last 8 tokens (before t)
        Y = M[t]
        numW += int((W & Y).sum())
        denW += int(W.sum())
        base_num += int(Y.sum())
        base_den += int(Y.size)
    return dict(
        tokens=n_tokens,
        experts_used=int((counts > 0).sum()),
        usage_entropy_bits=round(entropy, 4),
        usage_entropy_max_bits=round(float(np.log2(N_EXPERTS)), 4),
        top8_share_of_slots=round(float(np.sort(p)[::-1][:TOP_K].sum()), 4),
        max_expert_share_of_slots=round(float(p.max()), 4),
        distinct_per_32_tokens_mean=round(float(np.mean(distinct_win)), 2) if distinct_win else None,
        distinct_per_32_windows=len(distinct_win),
        p_used_t_given_used_t_minus_1=round(num1 / den1, 4) if den1 else None,
        p_used_t_given_used_in_last_8=round(numW / denW, 4) if denW else None,
        p_used_t_unconditional=round(base_num / base_den, 4) if base_den else None,
    )


def build_ngram(sessions, layer):
    """Key = union of the expert sets of the last two tokens of this layer; value = top-8 experts that followed."""
    tab = defaultdict(Counter)
    for s in sessions:
        R = s['routing'][layer].tolist()
        for t in range(NGRAM_ORDER, len(R)):
            key = frozenset(R[t - 2]) | frozenset(R[t - 1])
            tab[key].update(R[t])
    return {k: [e for e, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_K]] for k, c in tab.items()}


def rank_by_train(sessions, layer):
    cnt = np.zeros(N_EXPERTS, np.int64)
    for s in sessions:
        cnt += membership(s['routing'][layer]).sum(axis=0)
    return sorted(range(N_EXPERTS), key=lambda e: (-int(cnt[e]), e))


def evict_one(dyn, exclude, policy, st, counting):
    cands = [e for e in dyn if e not in exclude]
    if not cands:
        return
    if policy == 'lfu':
        v = min(cands, key=lambda e: (dyn[e]['freq'], dyn[e]['last']))
    else:
        v = min(cands, key=lambda e: dyn[e]['last'])
    if dyn[v]['pf'] and counting:
        st['pf_wasted'] += 1
    del dyn[v]


def simulate(sessions, layer, S, policy, rank=None, table=None):
    """Replays decode tokens (prompt tokens only warm the state) for one layer, cold start per session."""
    st = Counter()
    if policy == 'zero_copy':
        n_pin, dyn_cap = 0, 0
    elif policy == 'static':
        n_pin, dyn_cap = S, 0  # pinned set only; a miss is a transient fill that is not kept
    elif policy == 'hybrid':
        n_pin, dyn_cap = S // 2, S - S // 2
    else:
        n_pin, dyn_cap = 0, S
    pin_list = rank[:n_pin] if n_pin else []
    for s in sessions:
        R = s['routing'][layer].tolist()
        T = len(R)
        n_p = s['n_prompt']
        pinned = set(pin_list)
        dyn = {}
        st['preload_experts'] += len(pinned)
        for t in range(T):
            counting = t >= n_p
            cur = R[t]
            cur_set = set(cur)
            if policy in ('ngram', 'recency') and dyn_cap > 0 and t >= 1:
                if policy == 'recency':
                    pred = R[t - 1]
                else:
                    key = frozenset(R[t - 2]) | frozenset(R[t - 1]) if t >= NGRAM_ORDER else None
                    pred = table.get(key, []) if key is not None else []
                    if counting:
                        st['key_tot'] += 1
                        st['key_seen'] += int(key in table)
                for e in pred:
                    if e in dyn or e in pinned:
                        continue
                    if len(dyn) >= dyn_cap:
                        evict_one(dyn, set(), policy, st, counting)
                    dyn[e] = {'last': t - 0.5, 'freq': 0, 'pf': True}
                    if counting:
                        st['fill_pf'] += 1
            for e in cur:
                if e in pinned:
                    if counting:
                        st['hit'] += 1
                elif e in dyn:
                    ent = dyn[e]
                    if counting:
                        st['hit'] += 1
                    if ent['pf']:
                        ent['pf'] = False
                        if counting:
                            st['pf_used'] += 1
                    ent['last'] = t
                    ent['freq'] += 1
                else:
                    if counting:
                        st['miss'] += 1
                        st['fill_demand'] += 1
                    if dyn_cap > 0:
                        if len(dyn) >= dyn_cap:
                            evict_one(dyn, cur_set, policy, st, counting)
                        dyn[e] = {'last': t, 'freq': 1, 'pf': False}
            if counting:
                st['req'] += len(cur)
                st['dec'] += 1
            if policy == 'lfu' and (t + 1) % AGEING_PERIOD == 0:
                for ent in dyn.values():
                    ent['freq'] //= 2
        if policy in ('ngram', 'recency'):
            st['pf_wasted'] += sum(1 for ent in dyn.values() if ent['pf'])
    return st


def run(pool, policy, S, ranks, tables):
    tot = Counter()
    for L in MAPPED:
        tot.update(simulate(pool, L, S, policy, ranks.get(L), tables.get(L)))
    dec_per_layer = tot['dec'] / len(MAPPED)
    fills = tot['fill_demand'] + tot['fill_pf']
    out = dict(
        S=S,
        decode_tokens=int(dec_per_layer),
        required_expert_uses=int(tot['req']),
        hit_rate=round(tot['hit'] / tot['req'], 4) if tot['req'] else None,
        misses_per_token=round(tot['miss'] / dec_per_layer, 3),
        demand_fills_per_token=round(tot['fill_demand'] / dec_per_layer, 3),
        prefetch_fills_per_token=round(tot['fill_pf'] / dec_per_layer, 3),
        bytes_per_token_MB=round(fills * EXPERT_BYTES / dec_per_layer / 1e6, 3),
        prefetched_unused_per_token=round(tot['pf_wasted'] / dec_per_layer, 3),
        prefetch_precision=round(tot['pf_used'] / tot['fill_pf'], 4) if tot['fill_pf'] else None,
        resident_cache_MB_all_mapped_layers=round(S * len(MAPPED) * EXPERT_BYTES / 1e6, 1),
        pinned_preload_MB_per_session=round(tot['preload_experts'] * EXPERT_BYTES / 1e6 / max(1, len(pool)), 1),
    )
    if policy == 'ngram':
        out['ngram_key_coverage'] = round(tot['key_seen'] / tot['key_tot'], 4) if tot['key_tot'] else None
    return out


def main():
    trace_dir, out_json, fig_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    sessions = load(trace_dir)
    train = [s for s in sessions if s['split'] == 'train']
    test = [s for s in sessions if s['split'] == 'test']
    assert len(train) == 20 and len(test) == 20, (len(train), len(test))

    tokens = {}
    for d in DOMAINS:
        tokens[d] = {}
        for sp, pool in (('train', train), ('test', test)):
            sub = [s for s in pool if s['domain'] == d]
            tokens[d][sp] = dict(sessions=len(sub), prompt_tokens=sum(s['n_prompt'] for s in sub),
                                 generated_tokens=sum(s['n_gen'] for s in sub),
                                 recorded_tokens=sum(s['n_tokens'] for s in sub))

    layers = sorted(set(MAPPED + [COMPARE_LAYER]))
    usage = {}
    for L in layers:
        usage[L] = {}
        for d in DOMAINS + ['all']:
            usage[L][d] = {}
            for sp, pool in (('train', train), ('test', test)):
                sub = [s for s in pool if d == 'all' or s['domain'] == d]
                usage[L][d][sp] = usage_locality(sub, L)

    ranks = {L: rank_by_train(train, L) for L in MAPPED}
    tables = {L: build_ngram(train, L) for L in MAPPED}

    policy_results = {}
    for sp, pool in (('test', test), ('train', train)):
        policy_results[sp] = {}
        for pol in POLICIES:
            policy_results[sp][pol] = {}
            for S in ([0] if pol == 'zero_copy' else S_VALUES):
                policy_results[sp][pol][S] = run(pool, pol, S, ranks, tables)

    per_domain = {}
    for d in DOMAINS:
        sub = [s for s in test if s['domain'] == d]
        per_domain[d] = {pol: run(sub, pol, 0 if pol == 'zero_copy' else 128, ranks, tables)
                         for pol in POLICIES}

    result = dict(
        note=('Traces are greedy generations of this model on 40 hand-written prompts (5 domains x 4 train + 4 test). '
              'usage/locality/policy numbers are simulated or counted from those traces (measured on traces). '
              'bytes are fills x 2.30 MB (estimate of transfer volume, not a timed measurement). '
              'Placement policies simulate decode tokens for layers 37-39 with a cold start per prompt; the prompt '
              'tokens only warm the state. Static and hybrid pins and the N-gram table come from TRAIN only.'),
        config=dict(experts=N_EXPERTS, top_k=TOP_K, expert_bytes=EXPERT_BYTES, mapped_layers=MAPPED,
                    compare_layer=COMPARE_LAYER, slot_budgets=S_VALUES, lfu_ageing_period=AGEING_PERIOD,
                    ngram_order=NGRAM_ORDER, locality_window=LOCAL_WINDOW, distinct_window=WINDOW),
        tokens_recorded=tokens,
        usage_and_locality=usage,
        policies={'test': policy_results['test'], 'train': policy_results['train']},
        per_domain_test_S128={d: per_domain[d] for d in DOMAINS},
    )
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print('wrote', out_json)
    for L in layers:
        for d in ['all']:
            for sp in ('train', 'test'):
                print(L, d, sp, json.dumps(usage[L][d][sp]))
    for sp in ('test', 'train'):
        for pol in POLICIES:
            for S, r in policy_results[sp][pol].items():
                print(sp, pol, S, json.dumps({k: r[k] for k in ('hit_rate', 'misses_per_token', 'bytes_per_token_MB',
                                                              'prefetched_unused_per_token', 'prefetch_precision')}))
    make_figures(result, fig_dir)
    return result


# ---- figures (PIL; matplotlib is not installed) -------------------------------------------------
# Light surface, categorical slots 1-6 of the reference palette in fixed order (validated adjacent pairs),
# every series also carries a direct label and the legend (contrast WARN -> relief rule).
SURFACE = (252, 252, 251)
INK = (11, 11, 11)
INK2 = (82, 81, 78)
GRID = (226, 225, 221)
SLOT = {'static': (42, 120, 214), 'lru': (235, 104, 52), 'lfu': (27, 175, 122), 'hybrid': (237, 161, 0),
        'ngram': (232, 123, 164), 'recency': (0, 131, 0)}
LABEL = {'zero_copy': 'zero-copy (S=0)', 'static': 'static frequency', 'lru': 'LRU', 'lfu': 'LFU + ageing',
         'hybrid': 'hybrid (LRU + pinned S/2)', 'ngram': 'N-gram prefetch', 'recency': 'recency prefetch'}
FONT_PATHS = ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/dejavu/DejaVuSans.ttf']


def _font(size):
    from PIL import ImageFont
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _line_chart(path, title, ylabel, xs, series, yfmt, ref=None, ref_label=None, ymax=None):
    from PIL import Image, ImageDraw
    W, H = 1000, 640
    L, R, T, B = 90, 230, 70, 80
    img = Image.new('RGB', (W, H), SURFACE)
    d = ImageDraw.Draw(img)
    f, fs, ft = _font(15), _font(13), _font(20)
    ymax = ymax or max([v for _, vals, _ in series for v in vals] + ([ref] if ref is not None else []))
    x0, x1, y0, y1 = L, W - R, H - B, T
    px = lambda x: x0 + (x - xs[0]) / (xs[-1] - xs[0]) * (x1 - x0)
    py = lambda y: y0 - y / ymax * (y0 - y1)
    d.text((L, 22), title, fill=INK, font=ft)
    for k in range(6):
        yv = ymax * k / 5
        d.line([(x0, py(yv)), (x1, py(yv))], fill=GRID, width=1)
        d.text((x0 - 10, py(yv)), yfmt(yv), fill=INK2, font=fs, anchor='rm')
    d.line([(x0, y0), (x1, y0)], fill=INK2, width=1)
    for x in xs:
        d.text((px(x), y0 + 14), f'S={x}', fill=INK2, font=fs, anchor='mt')
    d.text((x0 + (x1 - x0) / 2, H - 22), 'slot budget per layer (of 256 experts)', fill=INK2, font=fs, anchor='mm')
    d.text((18, (y0 + y1) / 2), ylabel, fill=INK2, font=fs, anchor='lm')
    if ref is not None:
        d.line([(x0, py(ref)), (x1, py(ref))], fill=INK2, width=2)
        d.text((x1 + 8, py(ref)), ref_label, fill=INK2, font=fs, anchor='lm')
    ends = []
    for name, vals, color in series:
        pts = [(px(x), py(v)) for x, v in zip(xs, vals)]
        d.line(pts, fill=color, width=3)
        for (x, y) in pts:
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=color)
        ends.append((pts[-1][1], LABEL[name]))
    # end labels: sorted by height, pushed apart so that coincident series stay readable
    ends.sort()
    last = -1e9
    for y, text in ends:
        y = max(y, last + 17)
        d.text((x1 + 10, y), text, fill=INK, font=fs, anchor='lm')
        last = y
    img.save(path)


def _bar_chart(path, title, ylabel, groups, series, ymax=1.0):
    from PIL import Image, ImageDraw
    W, H = 1100, 640
    L, R, T, B = 90, 240, 70, 90
    img = Image.new('RGB', (W, H), SURFACE)
    d = ImageDraw.Draw(img)
    f, fs, ft = _font(15), _font(13), _font(20)
    d.text((L, 22), title, fill=INK, font=ft)
    x0, x1, y0, y1 = L, W - R, H - B, T
    py = lambda y: y0 - y / ymax * (y0 - y1)
    for k in range(6):
        yv = ymax * k / 5
        d.line([(x0, py(yv)), (x1, py(yv))], fill=GRID, width=1)
        d.text((x0 - 10, py(yv)), f'{yv:.1f}', fill=INK2, font=fs, anchor='rm')
    d.line([(x0, y0), (x1, y0)], fill=INK2, width=1)
    d.text((18, (y0 + y1) / 2), ylabel, fill=INK2, font=fs, anchor='lm')
    gw = (x1 - x0) / len(groups)
    bw = (gw * 0.8) / len(series)
    for gi, g in enumerate(groups):
        gx = x0 + gi * gw + gw * 0.1
        for si, (name, vals, color) in enumerate(series):
            v = vals[gi]
            bx = gx + si * bw
            d.rectangle([bx + 1, py(v), bx + bw - 3, y0], fill=color)
        d.text((x0 + gi * gw + gw / 2, y0 + 14), g, fill=INK2, font=fs, anchor='mt')
    for si, (name, vals, color) in enumerate(series):
        ly = y1 + 10 + si * 22
        d.rectangle([x1 + 14, ly, x1 + 28, ly + 12], fill=color)
        d.text((x1 + 36, ly + 6), LABEL[name], fill=INK, font=fs, anchor='lm')
    img.save(path)


def make_figures(result, fig_dir):
    os.makedirs(fig_dir, exist_ok=True)
    test = result['policies']['test']
    pols = ['static', 'lru', 'lfu', 'hybrid', 'ngram', 'recency']
    xs = S_VALUES
    _line_chart(os.path.join(fig_dir, 'hit_rate_vs_S.png'), 'Hit rate vs slot budget (TEST traces, layers 37-39)',
                'hit rate', xs,
                [(p, [test[p][S]['hit_rate'] for S in xs], SLOT[p]) for p in pols],
                lambda v: f'{v:.2f}', ref=test['zero_copy'][0]['hit_rate'], ref_label='zero-copy: 0',
                ymax=1.0)
    zc_mb = test['zero_copy'][0]['bytes_per_token_MB']
    _line_chart(os.path.join(fig_dir, 'bytes_per_token_vs_S.png'),
                'Transfer per decoded token vs slot budget (TEST, layers 37-39 summed)',
                'MB per token', xs,
                [(p, [test[p][S]['bytes_per_token_MB'] for S in xs], SLOT[p]) for p in pols],
                lambda v: f'{v:.0f}', ref=zc_mb, ref_label=f'zero-copy: {zc_mb:.1f} MB', ymax=zc_mb)
    pd = result['per_domain_test_S128']
    groups = DOMAINS
    series = [(p, [pd[d][p]['hit_rate'] for d in DOMAINS], SLOT[p]) for p in pols]
    _bar_chart(os.path.join(fig_dir, 'hit_rate_per_domain_S128.png'),
               'Hit rate per domain at S=128 (TEST traces, layers 37-39)', 'hit rate', groups, series, ymax=1.0)


if __name__ == '__main__':
    main()
