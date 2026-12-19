"""Context Residual memory, minimal experiment.
Teacher: Qwen3-8B with the full 8K facts document. Student: same weights, only the last 512 tokens.
Residual r_j = log p_T(.|q, gold_<j) - log p_S(.|q, gold_<j), teacher forced on the gold answer tokens.
Stored sparsely (top-K/2 positive + top-K/2 negative per step), optionally quantized.
At decode the matched record's residual is added to the student logits (alpha * r_j).
Keys: ent (entity code), ent_attr (entity + attribute), mid / fin (student hidden state, cosine threshold),
comb (ent_attr + mid cosine). Calibration entities 40-47 choose the threshold; eval uses build entities 0-19."""
import os, re, json, time, sys
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data

M = '/home/shi3z/.claude/jobs/f3672067/tmp/solospec/models/Qwen3-8B'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
os.makedirs(OUT, exist_ok=True)
dev = 'cuda'
MID = 18
S_LEN = 512
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, device_map={'': dev},
                                             attn_implementation='sdpa').eval()
EOS = tok.convert_tokens_to_ids('<|im_end|>')
V = model.config.vocab_size
SPLIT = 'XXSPLITXX'
tmpl = tok.apply_chat_template([{'role': 'user', 'content': SPLIT}], tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
HEAD, TAIL = tmpl.split(SPLIT)
INSTR = '\nAnswer with the value only.'

def enc(s): return tok.encode(s, add_special_tokens=False)
def suffix(q): return enc(q + INSTR + TAIL)

# ---- prefixes and caches --------------------------------------------------------------------------------
T_ids = enc(HEAD + data.DOC + '\n\n')
S_ids = enc(HEAD + tok.decode(enc(data.DOC)[-S_LEN:]) + '\n\n')
print('teacher prefix', len(T_ids), 'student prefix', len(S_ids), flush=True)
with torch.no_grad():
    cacheT = DynamicCache(); model(input_ids=torch.tensor([T_ids], device=dev), past_key_values=cacheT, use_cache=True)
    cacheS = DynamicCache(); model(input_ids=torch.tensor([S_ids], device=dev), past_key_values=cacheS, use_cache=True)
LT, LS = len(T_ids), len(S_ids)

@torch.no_grad()
def fwd(cache, plen, ids, hs=False):
    cache.crop(plen)
    return model(input_ids=torch.tensor([ids], device=dev), past_key_values=cache, use_cache=True,
                 output_hidden_states=hs)

@torch.no_grad()
def greedy(cache, plen, suf, bias=None, maxn=12):
    """Greedy decode. bias: list of dense [V] vectors added to the logits at each answer step (or None)."""
    o = fwd(cache, plen, suf)
    lg = o.logits[0, -1].float(); out = []
    for j in range(maxn):
        l = lg if (bias is None or j >= len(bias)) else lg + bias[j]
        nxt = int(l.argmax())
        if nxt == EOS: break
        out.append(nxt)
        o = model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=cache, use_cache=True)
        lg = o.logits[0, -1].float()
    cache.crop(plen)
    return tok.decode(out).strip()

@torch.no_grad()
def teacher_forced(cache, plen, suf, gold_ids, hs=False):
    o = fwd(cache, plen, suf + gold_ids, hs=hs)
    lg = o.logits[0, len(suf) - 1: len(suf) - 1 + len(gold_ids)].float()
    keys = None
    if hs:
        keys = (o.hidden_states[MID][0, len(suf) - 1].float(), o.hidden_states[-1][0, len(suf) - 1].float())
    cache.crop(plen)
    return lg, keys

# ---- residual records -------------------------------------------------------------------------------
QBITS = {'fp16': 16, 'int8': 8, 'int4': 4}
def quantize(v, mode):
    if mode == 'fp16': return v.half().float()
    lv = {'int8': 127, 'int4': 7}[mode]
    s = v.abs().amax(-1, keepdim=True).clamp_min(1e-9) / lv
    return (torch.round(v / s).clamp(-lv, lv)) * s

def make_record(item, tlg, slg, keyM, keyF, K, quant):
    r = F.log_softmax(tlg, -1) - F.log_softmax(slg, -1)           # [L, V]
    h = K // 2
    top = torch.topk(r, h, dim=-1); bot = torch.topk(-r, h, dim=-1)
    idx = torch.cat([top.indices, bot.indices], -1)
    val = quantize(torch.cat([top.values, -bot.values], -1), quant)
    L = r.shape[0]
    nbytes = L * K * (3 + QBITS.get(quant, 16) / 8) + (L * 2 if quant != 'fp16' else 0)   # 3-byte index
    return dict(code=item['code'], attr=item['attr'], idx=idx, val=val, L=L, bytes=nbytes,
                mid=F.normalize(keyM, dim=0), fin=F.normalize(keyF, dim=0))

def build_records(items, K, quant):
    return [make_record(it, *it['_tf'], K, quant) for it in items]

def dense(rec, j, alpha):
    d = torch.zeros(V, device=dev)
    if j < rec['L']:
        d.index_add_(0, rec['idx'][j], alpha * rec['val'][j])
    return d

def attr_of(q):
    ql = q.lower()
    return 'budget' if ('budget' in ql or 'dollars' in ql) else ('port' if 'port' in ql else None)

def match(store, key, q, tau):
    """Return (record or None, cosine). Entity code is read from the question text (as an entity extractor would)."""
    m = re.search(r'[A-Z][a-z]+-\d{3}', q)
    code = m.group(0) if m else None
    if key == 'ent':
        c = [r for r in store if r['code'] == code]
        return (c[0], 1.0) if c else (None, 0.0)
    if key == 'ent_attr':
        c = [r for r in store if r['code'] == code and r['attr'] == attr_of(q)]
        return (c[0], 1.0) if c else (None, 0.0)
    if key in ('mid', 'fin', 'comb'):
        return None, 0.0   # filled by caller (needs the query hidden state)
    raise ValueError(key)

def match_hidden(store, key, q, hm, hf, tau):
    code = re.search(r'[A-Z][a-z]+-\d{3}', q)
    code = code.group(0) if code else None
    pool = store
    if key == 'comb':
        pool = [r for r in store if r['code'] == code and r['attr'] == attr_of(q)]
        if not pool: return None, 0.0
    if not pool: return None, 0.0
    vecs = torch.stack([r['mid' if key in ('mid', 'comb') else 'fin'] for r in pool])
    qv = F.normalize(hm if key in ('mid', 'comb') else hf, dim=0)
    cos = vecs @ qv
    i = int(cos.argmax())
    if float(cos[i]) > tau: return pool[i], float(cos[i])
    return None, float(cos[i])

# ---- stage 1: teacher-forced residuals and keys for every item ----------------------------------------
def prepare(items):
    t0 = time.time()
    for it in items:
        if it['kind'] == 'irr':
            it['_suf'] = suffix(it['q']); it['_gold'] = enc(it['gold']) + [EOS]
            it['_ss'] = None
            continue
        suf = suffix(it['q']); gold = enc(it['gold']) + [EOS]
        tl, _ = teacher_forced(cacheT, LT, suf, gold)
        sl, keys = teacher_forced(cacheS, LS, suf, gold, hs=True)
        it['_suf'] = suf; it['_gold'] = gold
        it['_tf'] = (tl, sl, keys)
        it['_keys'] = keys
    print('prepared', len(items), 'items in %.0fs' % (time.time() - t0), flush=True)
    return items

if __name__ == '__main__':
    items = prepare(data.items())
    torch.save({'n': len(items)}, os.path.join(OUT, 'stage1_ok.pt'))
    print('teacher prefix KV bytes %.2f GB' % (sum(l.keys.numel() + l.values.numel() for l in cacheT.layers) * 2 / 1e9))
