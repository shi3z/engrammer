"""Scoring without substring credit.
strict  : normalized full final output == gold (after removing thinking text, special tokens, markdown, punctuation)
bold    : the output has exactly one bold span and it equals gold (common final-answer marker); no other candidates
contains: gold appears somewhere (reported only to show how much the lenient rule would overstate)"""
import json, sys, re, collections
D='/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/'
Q=json.load(open(D+'v4_questions.json')); gold=Q['gold']; hop=Q['hop']
CANDIDATES=['Varnex Group','Kelbrin','Ostra','Velde']
def clean(s):
    s=re.sub(r'<think>.*?</think>','',s,flags=re.S)
    s=re.sub(r'</?think>','',s)
    s=re.sub(r'<\|[^|]*\|>','',s)
    return s.strip()
def norm(s):
    s=clean(s).replace('**','').strip().lower()
    s=re.sub(r'\s+',' ',s).rstrip('.').strip()
    return s
def bold_answer(s, g):
    spans=re.findall(r'\*\*(.+?)\*\*', clean(s))
    if len(spans)!=1: return False
    if norm(spans[0])!=norm(g): return False
    return sum(c.lower() in clean(s).lower() for c in CANDIDATES)==1
def score_file(path):
    ans=collections.defaultdict(dict); kept={}
    for l in open(path):
        p=l.rstrip('\n').split('\t')
        if p[0]=='ANS': ans[p[1]][p[2]]=p[3] if len(p)>3 else ''
        if p[0]=='CONDITION': kept[p[1]]=int(p[3])
    return ans, kept
if __name__=='__main__':
    out={}
    for path in sys.argv[1:]:
        ans,kept=score_file(path)
        for c in ans:
            qs=[q for q in gold if q in ans[c]]
            res={}
            for mode in ['strict','bold','contains']:
                per={}
                for h in [1,2,3,4]:
                    hs=[q for q in qs if hop[q]==h]
                    if mode=='strict': ok=[norm(ans[c][q])==norm(gold[q]) for q in hs]
                    elif mode=='bold': ok=[bold_answer(ans[c][q],gold[q]) for q in hs]
                    else: ok=[gold[q].lower() in ans[c][q].lower() for q in hs]
                    per[h]=sum(ok)/max(1,len(ok))
                allq=[q for q in qs]
                if mode=='strict': o=sum(norm(ans[c][q])==norm(gold[q]) for q in allq)/len(allq)
                elif mode=='bold': o=sum(bold_answer(ans[c][q],gold[q]) for q in allq)/len(allq)
                else: o=sum(gold[q].lower() in ans[c][q].lower() for q in allq)/len(allq)
                res[mode]=dict(per_hop=per, overall=o)
            key=path.split('/')[-1]+':'+c
            out[key]=dict(kept=kept.get(c), n=len(qs), **res)
            print(f"{key:40s} kept={str(kept.get(c,'-')):>6s} n={len(qs):2d} strict={res['strict']['overall']:.2f} bold={res['bold']['overall']:.2f} contains={res['contains']['overall']:.2f} | strict h1-4: "+' '.join(f"{res['strict']['per_hop'][h]:.2f}" for h in [1,2,3,4]))
    json.dump(out, open(D+'scores_strict.json','w'), indent=1)
