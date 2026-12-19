"""External K/V memory experiments on Qwen3-8B (all-attention model: K/V can be selected per token).
Phase 1: exact K/V restoration (teacher prefix K/V restored into a new decode, compared with a fresh full prefill).
Phase 2: selective K/V memory with Oracle-chosen fact tokens and budgets."""
import json, sys, time, torch, copy
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
M = '/home/shi3z/.claude/jobs/f3672067/tmp/solospec/models/Qwen3-8B'
D = '/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/'
tok = AutoTokenizer.from_pretrained(M)
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 'cuda'}).eval()
EOS = tok.convert_tokens_to_ids('<|im_end|>')
SPLIT = 'XXSPLITXX'
tmpl = tok.apply_chat_template([{'role': 'user', 'content': SPLIT}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
HEAD, TAIL = tmpl.split(SPLIT)
doc = open(D + 'doc_v4.txt').read()
Q = json.load(open(D + 'v4_questions.json')); gold = Q['gold']; hop = Q['hop']
suf = json.load(open(D + 'v4_suffix.json'))
suffix_text = {q: s.replace('\\n', '\n') for q, s in suf.items()}
def enc(s): return tok.encode(s, add_special_tokens=False)
prefix_text = HEAD + doc + '\n\n'
enc_pref = tok(prefix_text, add_special_tokens=False, return_offsets_mapping=True)
P_ids = enc_pref['input_ids']; OFF = enc_pref['offset_mapping']
T0 = len(P_ids)
print('prefix tokens', T0, flush=True)

@torch.no_grad()
def prefill_cache():
    c = DynamicCache()
    model(input_ids=torch.tensor([P_ids], device='cuda'), past_key_values=c, use_cache=True)
    return c

def clone_cache(c):
    n = DynamicCache()
    for li, layer in enumerate(c.layers):
        n.update(layer.keys.clone(), layer.values.clone(), li)
    return n

def kv_bytes(c):
    return sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size() for l in c.layers)

@torch.no_grad()
def greedy_from(cache, past_len, sfx_ids, n_new=12, pos0=None):
    """Continue from cache (already holding past_len tokens). Positions of new tokens are absolute (pos0 + i)."""
    ids = torch.tensor([sfx_ids], device='cuda')
    pos = torch.arange(pos0, pos0 + len(sfx_ids), device='cuda')[None] if pos0 is not None else None
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, position_ids=pos)
    lg = out.logits[0, -1].float(); first = lg.clone(); gen = []
    cur = pos0 + len(sfx_ids) if pos0 is not None else past_len + len(sfx_ids)
    for _ in range(n_new):
        nxt = int(lg.argmax())
        if nxt == EOS: break
        gen.append(nxt)
        out = model(input_ids=torch.tensor([[nxt]], device='cuda'), past_key_values=cache, use_cache=True,
                    position_ids=torch.tensor([[cur]], device='cuda'))
        cur += 1; lg = out.logits[0, -1].float()
    return tok.decode(gen).strip(), first

if __name__ == '__main__' and 'phase1' in sys.argv:
    t = time.time()
    base = prefill_cache(); print('prefill %.1fs, K/V bytes %.2f GB' % (time.time() - t, kv_bytes(base) / 1e9), flush=True)
    res = []
    for qid in sorted(suffix_text, key=lambda x: (hop[x], x)):
        s_ids = enc(suffix_text[qid] + '') if False else enc(suffix_text[qid])
        # reference: one fresh forward over prefix + suffix (no cache reuse)
        with torch.no_grad():
            full = model(input_ids=torch.tensor([P_ids + s_ids], device='cuda'), use_cache=False).logits[0, -1].float()
        ref_first = full
        ref_text, first_c = greedy_from(clone_cache(base), T0, s_ids)
        # restored: copy of the prefix K/V, then decode the suffix
        rc = clone_cache(base)
        txt, first_r = greedy_from(rc, T0, s_ids)
        diff = (first_r - ref_first).abs().max().item()
        res.append(dict(qid=qid, hop=hop[qid], restored=txt, gold_ok=gold[qid].lower() in txt.lower(),
                        logit_maxdiff=diff, same_argmax=int(first_r.argmax()) == int(ref_first.argmax())))
        print(qid, txt[:40], round(diff, 4), flush=True)
    json.dump(res, open(D + 'kv_phase1.json', 'w'), indent=1)
    import statistics as st
    print('phase1 exact-argmax', sum(r['same_argmax'] for r in res), '/', len(res), 'gold', sum(r['gold_ok'] for r in res), 'max logit diff', max(r['logit_maxdiff'] for r in res))
