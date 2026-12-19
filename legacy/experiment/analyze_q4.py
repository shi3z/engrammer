"""Residual memory on Qwen4-35B-A3B (Q4_K_XL via llama.cpp dump). Same protocol as the Qwen3-8B run."""
import json, re, sys, numpy as np, torch, torch.nn.functional as F
meta = json.load(open('jobs_meta.json')); its = meta['items']
f = open('dump_q4.bin', 'rb')
V, E, n = np.frombuffer(f.read(12), dtype=np.int32)
dump = []
for i in range(n):
    L = int(np.frombuffer(f.read(4), dtype=np.int32)[0])
    tl = np.frombuffer(f.read(L * V * 2), dtype=np.float16).reshape(L, V)
    sl = np.frombuffer(f.read(L * V * 2), dtype=np.float16).reshape(L, V)
    key = np.frombuffer(f.read(E * 4), dtype=np.float32).copy()
    dump.append((torch.from_numpy(tl.copy()), torch.from_numpy(sl.copy()), torch.from_numpy(key)))
assert len(dump) == len(its)
dev = 'cuda'
for it, (tl, sl, key) in zip(its, dump):
    it['_tl'] = tl.float().to(dev); it['_sl'] = sl.float().to(dev); it['_key'] = F.normalize(key, dim=0).to(dev)
    it['_gold_ids'] = None

KINDS = ['build', 'para', 'unk_attr', 'unk', 'irr']
def attr_of(q):
    ql = q.lower()
    return 'budget' if ('budget' in ql or 'dollars' in ql) else ('port' if 'port' in ql else None)
def code_of(q):
    m = re.search(r'[A-Z][a-z]+-\d{3}', q); return m.group(0) if m else None

def make_rec(it, K, quant):
    r = it['_tl'] - it['_sl']                       # log p_T - log p_S (both log-softmax)
    h = K // 2
    top = torch.topk(r, h, dim=-1); bot = torch.topk(-r, h, dim=-1)
    idx = torch.cat([top.indices, bot.indices], -1)
    val = torch.cat([top.values, -bot.values], -1)
    if quant != 'fp16':
        lv = {'int8': 127, 'int4': 7}[quant]
        s = val.abs().amax(-1, keepdim=True).clamp_min(1e-9) / lv
        val = torch.round(val / s).clamp(-lv, lv) * s
    L = r.shape[0]
    bits = {'fp16': 16, 'int8': 8, 'int4': 4}[quant]
    return dict(code=it['code'], attr=it['attr'], idx=idx, val=val, L=L, key=it['_key'],
                bytes=L * K * (3 + bits / 8) + (L * 2 if quant != 'fp16' else 0))

def dense_bias(rec, alpha):
    out = []
    for j in range(rec['L']):
        d = torch.zeros(V, device=dev); d.index_add_(0, rec['idx'][j], alpha * rec['val'][j]); out.append(d)
    return out

def pick(store, key, q, qkey, tau):
    code = code_of(q)
    if key == 'ent':
        c = [r for r in store if r['code'] == code]; return (c[0], 1.0) if c else (None, 0.0)
    if key == 'ent_attr':
        c = [r for r in store if r['code'] == code and r['attr'] == attr_of(q)]; return (c[0], 1.0) if c else (None, 0.0)
    pool = store
    if key == 'comb':
        pool = [r for r in store if r['code'] == code and r['attr'] == attr_of(q)]
    if not pool: return None, 0.0
    cos = torch.stack([r['key'] for r in pool]) @ qkey
    i = int(cos.argmax())
    if float(cos[i]) > tau: return pool[i], float(cos[i])
    return None, float(cos[i])

def tf_em(lg, gold):
    return bool((lg.argmax(-1) == torch.tensor(gold, device=dev)).all())

def tf_top1(lg, gold):
    return float((lg.argmax(-1) == torch.tensor(gold, device=dev)).float().mean())

def kl(tl, lg):
    pt = tl.exp()
    return float((pt * (tl - F.log_softmax(lg, -1))).sum(-1).mean())

def golds(it):
    return None  # gold token ids are not stored in the dump; use the teacher's greedy prefix check instead

# Gold token IDs: the dump stores logprobs only, so derive gold ids as the teacher's argmax path
# and verify they spell the gold answer by the Long-context decode (teacher argmax per step).
for it in its: it['_gold_ids'] = None
