import json, sys, numpy as np, torch
sys.argv = sys.argv[:1]
import run_q4 as R   # reruns the grid once (cheap) and exposes helpers
from run_q4 import its, store_eval, evaluate, MU, KINDS
import torch.nn.functional as F
out = {'K': {}, 'quant': {}}
for K in [8, 16, 32, 64, 128]:
    st = store_eval(K, 'fp16')
    for r in st: r['key'] = F.normalize(r['key'] - MU, dim=0)
    res = evaluate(st, 'ent_attr', 2.0, 0.0, f'K{K} ent_attr a2.0')
    nb = float(np.mean([r['bytes'] for r in st]))
    out['K'][K] = dict(res=res, bytes_per_record=nb)
for q in ['fp16', 'int8', 'int4']:
    st = store_eval(32, q)
    for r in st: r['key'] = F.normalize(r['key'] - MU, dim=0)
    res = evaluate(st, 'ent_attr', 2.0, 0.0, f'K32 {q} ent_attr a2.0')
    out['quant'][q] = dict(res=res, bytes_per_record=float(np.mean([r['bytes'] for r in st])))
json.dump(out, open('sweep_q4.json', 'w'), indent=1, default=float)
print('saved sweep_q4.json')
