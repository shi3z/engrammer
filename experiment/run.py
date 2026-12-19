import os, sys, json, time, re
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp, data
from exp import enc, HEAD, tok, model, cacheT, cacheS, LT, LS, EOS, V, OUT, greedy, dense, match, match_hidden, make_record, prepare
from transformers import DynamicCache

items = prepare(data.items())
ENT = data.ENT
# calibration-only extra negatives: same entity, other attribute (entities 40-47 are not in the eval memory)
cal_neg_attr = []
for e in range(40, 48):
    for q, g, a in [(data.q_lead(ENT[e]['code']), ENT[e]['lead'], 'lead'), (data.q_company(ENT[e]['code']), ENT[e]['company'], 'company')]:
        it = dict(kind='cal_unk_attr', ent=e, q=q, gold=g, attr=a, code=ENT[e]['code'])
        it['_suf'] = exp.suffix(q); it['_gold'] = enc(g) + [EOS]
        tl, _ = exp.teacher_forced(cacheT, LT, it['_suf'], it['_gold'])
        sl, keys = exp.teacher_forced(cacheS, LS, it['_suf'], it['_gold'], hs=True)
        it['_tf'] = (tl, sl, keys); it['_keys'] = keys
        cal_neg_attr.append(it)

def build_store(kind_list, K, quant):
    recs = []
    for it in items:
        if it['kind'] in kind_list:
            recs.append(make_record(it, it['_tf'][0], it['_tf'][1], it['_tf'][2][0], it['_tf'][2][1], K, quant))
    return recs

def store_for_eval(K=32, quant='fp16'): return build_store(['build'], K, quant)
def store_for_cal(K=32, quant='fp16'):
    recs = []
    for it in items + cal_neg_attr:
        if it['kind'] == 'cal_build':
            recs.append(make_record(it, it['_tf'][0], it['_tf'][1], it['_tf'][2][0], it['_tf'][2][1], K, quant))
    return recs

# ---- baselines (no memory): Long, Short, RAG -----------------------------------------------------------
def rag_lines(it):
    if it['code'] is None or it['attr'] is None: return []
    kw = {'budget': 'budget', 'port': 'port', 'lead': 'led by', 'company': 'company'}[it['attr']]
    return [l for l in data.LINES if it['code'] in l and kw in l]

def gold_ok(pred, gold):
    return pred.strip().lower() == gold.strip().lower() if pred is not None else False

def score_em(pred, it):
    if it['kind'] == 'irr': return it['gold'].lower() in pred.lower()
    return pred.strip().lower() == it['gold'].strip().lower()

BASE = {}
for it in items + cal_neg_attr:
    if it['kind'] == 'cal_build':  # not evaluated
        continue
    suf = it['_suf']
    it['long'] = greedy(cacheT, LT, suf)
    it['short'] = greedy(cacheS, LS, suf)
    lines = rag_lines(it)
    cR = DynamicCache()
    rag_ids = enc(HEAD + ('\n'.join(lines) + '\n\n' if lines else ''))
    with torch.no_grad(): exp.model(input_ids=torch.tensor([rag_ids], device='cuda'), past_key_values=cR, use_cache=True)
    it['rag'] = greedy(cR, len(rag_ids), suf)
    it['rag_len'] = len(rag_ids)
print('baselines done', flush=True)

EVAL_KINDS = ['build', 'para', 'unk_attr', 'unk', 'irr']
eval_items = [it for it in items if it['kind'] in EVAL_KINDS]

def tf_metrics(it, sl, alpha, rec):
    tl = it['_tf'][0]
    gold = it['_gold']
    if rec is None or alpha == 0:
        lg = sl
    else:
        lg = sl + torch.stack([dense(rec, j, alpha) for j in range(len(gold))])
    pt = F.log_softmax(tl, -1); pc = F.log_softmax(lg, -1)
    kl = (pt.exp() * (pt - pc)).sum(-1).mean().item()
    top1 = (lg.argmax(-1) == torch.tensor(gold, device=lg.device)).float().mean().item()
    return kl, top1

import torch.nn.functional as F

def evaluate(store, key, alpha, tau, label):
    """Run every eval item under one memory configuration. Items with no match keep the Short output."""
    stats = {k: dict(n=0, em=0, top1=0.0, kl=0.0, matched=0, correct_match=0, false_accept=0) for k in EVAL_KINDS}
    t_ret = 0.0; t_gen = 0.0; n_gen = 0
    for it in eval_items:
        k = it['kind']; st = stats[k]; st['n'] += 1
        t0 = time.perf_counter()
        if key in ('ent', 'ent_attr'):
            rec, cos = match(store, key, it['q'], tau)
        else:
            if it.get('_keys') is None: rec, cos = None, 0.0
            else: rec, cos = match_hidden(store, key, it['q'], it['_keys'][0], it['_keys'][1], tau)
        t_ret += time.perf_counter() - t0
        if rec is not None:
            st['matched'] += 1
            right = (it['code'] == rec['code'] and it['attr'] == rec['attr'])
            st['correct_match'] += int(right)
            if not right: st['false_accept'] += 1
        if rec is None or alpha == 0:
            pred = it['short']
        else:
            bias = [dense(rec, j, alpha) for j in range(rec['L'])]
            t1 = time.perf_counter()
            pred = greedy(cacheS, LS, it['_suf'], bias)
            t_gen += time.perf_counter() - t1; n_gen += len(pred.split()) + 1
        st['em'] += int(score_em(pred, it))
        if k != 'irr' and it.get('_tf') is not None:
            sl = it['_tf'][1]
            kl, top1 = tf_metrics(it, sl, alpha if rec is not None else 0.0, rec)
            st['kl'] += kl; st['top1'] += top1
    out = {}
    for k, st in stats.items():
        n = max(st['n'], 1)
        out[k] = dict(n=st['n'], em=st['em'] / n, top1=st['top1'] / n if k != 'irr' else None,
                      kl=st['kl'] / n if k != 'irr' else None, matched=st['matched'] / n,
                      correct_match=(st['correct_match'] / st['matched']) if st['matched'] else None,
                      false_accept=st['false_accept'] / n)
    out['_timing'] = dict(retrieval_ms_per_q=1000 * t_ret / len(eval_items), decode_ms_per_matched=(1000 * t_gen / max(1, sum(stats[k]['matched'] for k in stats))))
    out['_label'] = label
    print(label, json.dumps({k: (round(v['em'], 3), v['matched']) for k, v in out.items() if k[0] != '_'}), flush=True)
    return out

def baselines_summary():
    res = {}
    for name in ['long', 'short', 'rag']:
        d = {}
        for k in EVAL_KINDS:
            xs = [it for it in eval_items if it['kind'] == k]
            em = np.mean([score_em(it[name], it) for it in xs])
            d[k] = dict(n=len(xs), em=float(em))
        res[name] = d
    # teacher-forced Long (top1 agreement with gold)
    tl = {}
    for k in EVAL_KINDS:
        if k == 'irr': continue
        xs = [it for it in eval_items if it['kind'] == k]
        tl[k] = float(np.mean([(it['_tf'][0].argmax(-1) == torch.tensor(it['_gold'], device='cuda')).float().mean().item() for it in xs]))
    res['long_tf_top1'] = tl
    return res

if __name__ == '__main__':
    t = time.time()
    results = {'baselines': baselines_summary(), 'configs': {}}
    print(json.dumps({k: {kk: round(vv['em'], 3) for kk, vv in v.items()} if isinstance(v, dict) and 'long' not in k else v for k, v in results['baselines'].items()}, indent=1)[:900], flush=True)
    # ---- calibration: choose tau per hidden-state key with Youden's J on calibration items -----------------------
    cal_store = store_for_cal(32, 'fp16')
    cal_pos = [it for it in items if it['kind'] == 'cal_para']
    cal_neg = [it for it in items if it['kind'] == 'unk' and it['ent'] in range(20, 40)] + cal_neg_attr
    taus = {}
    for key in ['mid', 'fin', 'comb']:
        scores = []
        for it in cal_pos + cal_neg:
            rec, cos = match_hidden(cal_store, key, it['q'], it['_keys'][0], it['_keys'][1], -1.0)
            pos = it in cal_pos
            ok = rec is not None and rec['code'] == it['code'] and rec['attr'] == it['attr']
            scores.append((cos, pos, ok, rec is not None))
        best = None
        for tau in sorted(set(round(s[0], 4) for s in scores)):
            tpr = np.mean([ok and cos > tau for cos, pos, ok, _ in scores if pos]) if any(p for _, p, _, _ in scores) else 0
            fpr = np.mean([(cos > tau) for cos, pos, ok, _ in scores if not pos])
            J = tpr - fpr
            if best is None or J > best[0]: best = (J, tau, tpr, fpr)
        taus[key] = best[1]
        print(f'calibration {key}: tau={best[1]:.4f} J={best[0]:.3f} tpr={best[2]:.3f} fpr={best[3]:.3f}', flush=True)
    results['tau'] = taus
    # ---- evaluation memory (entities 0-19) --------------------------------------------------------------------
    store = store_for_eval(32, 'fp16')
    results['bytes_per_record_K32_fp16'] = float(np.mean([r['bytes'] for r in store]))
    # main grid
    for key in ['ent', 'ent_attr', 'mid', 'fin', 'comb']:
        for alpha in [0.25, 0.5, 1.0]:
            name = f'{key}|a{alpha}|K32|fp16'
            results['configs'][name] = evaluate(store, key, alpha, taus.get(key, 0.0), name)
    json.dump(results, open(os.path.join(OUT, 'results.json'), 'w'), indent=1, default=float)
    print('saved part 1, %.0fs' % (time.time() - t), flush=True)
