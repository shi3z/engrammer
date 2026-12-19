import json, sys, numpy as np, torch
sys.argv = sys.argv[:1]
import analyze_q4 as A
from analyze_q4 import its, dev, V, make_rec, dense_bias, pick, tf_em, tf_top1, kl, KINDS, code_of, attr_of
import torch.nn.functional as F
gl = [list(map(int, l.split())) for l in open('gold_ids.txt')]
for it, g in zip(its, gl):
    it['_gold_ids'] = g
    assert len(g) == it['_tl'].shape[0], (len(g), it['_tl'].shape)
# extra negatives (same entity other attributes, entities 40-47) are items with kind cal_unk_attr
it_long = {}
for it in its:
    if it.get('_gold_ids') is None: continue
    it['long_em'] = tf_em(it['_tl'], it['_gold_ids'])
    it['short_em'] = tf_em(it['_sl'], it['_gold_ids'])
    it['long_top1'] = tf_top1(it['_tl'], it['_gold_ids'])
    it['short_top1'] = tf_top1(it['_sl'], it['_gold_ids'])
print('baseline TF EM (greedy-equivalent) by kind:')
for k in KINDS + ['cal_build', 'cal_para', 'cal_unk_attr']:
    xs = [it for it in its if it['kind'] == k and it.get('_gold_ids')]
    if not xs: continue
    print(f"  {k:12s} n={len(xs):3d} long={np.mean([x['long_em'] for x in xs]):.3f} short={np.mean([x['short_em'] for x in xs]):.3f} long_top1={np.mean([x['long_top1'] for x in xs]):.3f} short_top1={np.mean([x['short_top1'] for x in xs]):.3f}")

EVAL_KINDS = ['build', 'para', 'unk_attr', 'unk', 'irr']
def build_store(kind_set, K, quant):
    return [make_rec(it, K, quant) for it in its if it['kind'] in kind_set and it.get('_gold_ids') is not None and it['_tl'] is not None]
def store_eval(K=32, quant='fp16'): return [make_rec(it, K, quant) for it in its if it['kind'] == 'build']
def store_cal(K=32, quant='fp16'): return [make_rec(it, K, quant) for it in its if it['kind'] == 'cal_build']

# ---- calibration (entities 40-47): Youden J for each key with a threshold ------------------------------
cal_pos = [it for it in its if it['kind'] == 'cal_para']
cal_neg = [it for it in its if (it['kind'] == 'unk' and it['ent'] in range(20, 40)) or it['kind'] == 'cal_unk_attr']
cal = store_cal(32, 'fp16')
MU = torch.stack([r['key'] for r in cal]).mean(0)
for it in its:
    it['_keyc'] = F.normalize(it['_key'] - MU, dim=0)
for r in cal: r['key'] = F.normalize(r['key'] - MU, dim=0)
taus = {}
for key in ['fin', 'comb']:
    rows = []
    for it in cal_pos + cal_neg:
        rec, cos = pick(cal, key, it['q'], it['_keyc'], -1.0)
        ok = rec is not None and rec['code'] == it['code'] and rec['attr'] == it['attr']
        rows.append((cos, it in cal_pos, ok))
    best = None
    for tau in sorted(set(round(r[0], 5) for r in rows)):
        tpr = np.mean([ok and cos > tau for cos, p, ok in rows if p])
        fpr = np.mean([cos > tau for cos, p, ok in rows if not p])
        if best is None or tpr - fpr > best[0]: best = (tpr - fpr, tau, tpr, fpr)
    taus[key] = best[1]
    print(f"calibration {key}: tau={best[1]:.4f} J={best[0]:.3f} tpr={best[2]:.3f} fpr={best[3]:.3f}")
taus['ent'] = taus['ent_attr'] = 0.0

eval_items = [it for it in its if it['kind'] in EVAL_KINDS]
def evaluate(store, key, alpha, tau, label):
    st = {k: dict(n=0, em=0, top1=0.0, kl=0.0, matched=0, correct=0, false=0) for k in EVAL_KINDS}
    for it in eval_items:
        k = it['kind']; s = st[k]; s['n'] += 1
        rec, cos = pick(store, key, it['q'], it['_keyc'], tau) if key in ('fin', 'comb') else pick(store, key, it['q'], it['_key'], 0.0)
        if rec is not None:
            s['matched'] += 1
            right = rec['code'] == it['code'] and rec['attr'] == it['attr']
            s['correct'] += int(right); s['false'] += int(not right)
        if it.get('_gold_ids') is None:   # irrelevant questions have gold too (short answers); handled via TF
            pass
        if rec is None or alpha == 0:
            em = it['short_em']; t1 = it['short_top1']; klv = None
            lg = it['_sl']
        else:
            Lq = it['_sl'].shape[0]
            bias = dense_bias(rec, alpha)[:Lq] + [torch.zeros(V, device=dev)] * max(0, Lq - rec['L'])
            lg = it['_sl'] + torch.stack(bias)
            em = tf_em(lg, it['_gold_ids']); t1 = tf_top1(lg, it['_gold_ids'])
        s['em'] += int(em); s['top1'] += t1
        if it.get('_tl') is not None:
            s['kl'] += kl(it['_tl'], lg)
    out = {}
    for k, s in st.items():
        n = max(s['n'], 1)
        out[k] = dict(em=s['em'] / n, top1=s['top1'] / n, kl=s['kl'] / n, matched=s['matched'] / n,
                      correct_match=(s['correct'] / s['matched']) if s['matched'] else None,
                      false_accept=s['false'] / n)
    print(label, {k: round(v['em'], 3) for k, v in out.items()}, 'matched', {k: round(v['matched'], 2) for k, v in out.items()}, flush=True)
    return out

store = store_eval(32, 'fp16')
for r in store: r['key'] = F.normalize(r['key'] - MU, dim=0)
results = {'taus': taus, 'configs': {}, 'baseline': {}}
for k in KINDS:
    xs = [it for it in its if it['kind'] == k and it.get('_gold_ids') is not None]
    results['baseline'][k] = dict(long_em=float(np.mean([x['long_em'] for x in xs])), short_em=float(np.mean([x['short_em'] for x in xs])))
for key in ['ent', 'ent_attr', 'fin', 'comb']:
    for alpha in [0.25, 0.5, 1.0, 2.0]:
        name = f'{key}|a{alpha}|K32|fp16'
        results['configs'][name] = evaluate(store, key, alpha, taus.get(key, 0.0), name)
json.dump(results, open('results_q4.json', 'w'), indent=1, default=float)
print('saved results_q4.json')
