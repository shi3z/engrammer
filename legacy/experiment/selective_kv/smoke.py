"""Smoke test (256-token document, 1 question). Every stage prints PASS/FAIL; the script exits non-zero on any failure.
Stages: tokenization, fact token positions, selective KV eviction (direct path C), attention+indexer cell consistency,
recurrent-state checksum preserved, answer generation with EOG stop, final-answer extraction, exact-match scoring."""
import json, random, subprocess, os, sys, re
D='/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/'
ENV={**os.environ,'LD_LIBRARY_PATH':D+'llama.cpp/build/bin'}
GG=D+'models/qwen4_gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
fails=[]
def check(name, ok, info=''):
    print(('PASS ' if ok else 'FAIL ')+name+(('  ('+info+')') if info else ''))
    if not ok: fails.append(name)
def toks_of(text):
    open(D+'smoke_tmp.txt','w').write(text)
    out=subprocess.run([D+'tokfile',GG,D+'smoke_tmp.txt'],capture_output=True,text=True,env=ENV).stdout
    return [int(x) for x in out.split()]
# ---- build the 256-token document with four facts (the question concerns the first two) and filler
m=json.load(open(D+'jobs_meta.json')); HEAD,TAIL=m['HEAD'],m['TAIL']
import sys as _s; _s.path.insert(0,D); import data
facts=["Mira Sollen works for Varnex Group.", "Varnex Group is headquartered in Kelbrin.",
       "Kelbrin is in the country of Ostra.", "The capital of Ostra is Velde."]
rng=random.Random(3)
filler=[l for l in data.LINES if 'Alice' not in l]
rng.shuffle(filler)
n_filler=12
body=filler[:n_filler]
pos=sorted(rng.sample(range(n_filler+len(facts)), len(facts)))
pieces=[]; fi=0; ki=0
for i in range(n_filler+len(facts)):
    if i in pos:
        pieces.append(facts[ki]); ki+=1
    else:
        pieces.append(body[fi]); fi+=1
doc='\n'.join(pieces)
prefix=HEAD+doc+'\n\n'
open(D+'smoke_prefix.txt','w').write(prefix)
ids=toks_of(prefix)
check('document tokenizes to a 200-400 token prefix', 200 <= len(ids) <= 400, f'{len(ids)} tokens')
T=len(ids)
# ---- fact token spans (the sentences that carry the chain: Mira->Varnex, Varnex->Kelbrin)
spans={}
for s in facts:
    c=prefix.index(s); a=len(toks_of(prefix[:c])); b=a+len(toks_of(s)); spans[s]=(a,b)
chain=[spans[facts[0]], spans[facts[1]]]
check('fact spans found inside the prefix', all(0<=a<b<=T for a,b in chain), str(chain))
# ---- question and answer format
Q='Which company does Mira Sollen work for?\nReply in exactly this form and nothing else: ANSWER: <value>'+TAIL
open(D+'smoke_suffix.tsv','w').write('h1_smoke\t'+Q.replace('\n','\\n')+'\n')
gold='Varnex Group'
# ---- path C (direct eviction) with cell and checksum checks, via the verification tool
keep=f"{chain[0][0]}-{chain[0][1]},{chain[1][0]}-{chain[1][1]}"
open(D+'smoke_q.txt','w').write(Q)
r=subprocess.run([D+'kvpaths',GG,D+'smoke_prefix.txt',D+'smoke_q.txt',keep,D+'smoke_cells'],capture_output=True,text=True,env=ENV)
out=r.stdout
check('kvpaths runs to completion', r.returncode==0 and 'METRICS' in out)
check('recurrent checksum unchanged by eviction (path C)', 'recr after live eviction (C, before question)' in out and 'match=YES' in [l for l in out.splitlines() if 'live eviction' in l][0])
def cells(path, which):
    used=set(); pos=[]
    for l in open(path):
        p=l.split()
        if len(p)>=9 and p[0]==which and p[1]=='cell' and p[4]=='0':
            used.add(int(p[2])); pos.append(int(p[6]))
    return sorted(pos)
kept_expected=set(range(chain[0][0],chain[0][1]))|set(range(chain[1][0],chain[1][1]))
attn_pos=cells(D+'smoke_cells_C.txt','attn'); idx_pos=cells(D+'smoke_cells_C.txt','idx')
check('attention cells = exactly the kept positions', set(attn_pos)==kept_expected, f'{len(attn_pos)} cells')
check('indexer cells = attention cells (same positions)', attn_pos==idx_pos)
# ---- answers: full and fact-only, with EOG stop, answer extraction and exact match
open(D+'smoke_conds.tsv','w').write('')
def run_answers(conds):
    args=[D+'kvlive',GG,D+'smoke_prefix.txt',D+'smoke_suffix.tsv','40']+conds
    r=subprocess.run(args,capture_output=True,text=True,env=ENV)
    return r.stdout
o=run_answers([f'full=0-{T}', f'facts={keep}'])
ans={}
for l in o.splitlines():
    p=l.split('\t')
    if p[0]=='ANS': ans[p[1]]=p[3] if len(p)>3 else ''
stops={}
for l in o.splitlines():
    p=l.split('\t')
    if p[0]=='STOP': stops[p[1]]=(p[3], int(p[4]), int(p[5]))
EOG_IDS={248044,248046,248063,248064,248065}
for c in ['full','facts']:
    reason,tid,ntok=stops.get(c,('missing',-1,-1))
    check(f'{c}: stopped by EOG token (reason and token id)', reason=='eog' and tid in EOG_IDS, f'reason={reason} token_id={tid} generated={ntok}')
sys.path.insert(0,D); import score_answer as SA
for c in ['full','facts']:
    v=SA.extract(ans.get(c,''))
    check(f'{c}: final answer extracted', v is not None, repr(ans.get(c,'')[:60]))
    check(f'{c}: exact match to gold', v==gold.lower(), repr(v))
print('SMOKE', 'PASSED' if not fails else 'FAILED: '+', '.join(fails))
sys.exit(1 if fails else 0)
