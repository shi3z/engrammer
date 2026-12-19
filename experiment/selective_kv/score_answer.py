"""Final-answer extraction + exact match.
The question asks for the form 'ANSWER: <value>'. The final answer is the text after the first 'ANSWER:' up to the end
of that line (thinking text and special tokens removed, markdown and final punctuation stripped). Exact match with gold.
Outputs without 'ANSWER:' are incorrect. A correct-looking value inside reasoning text does not count."""
import json, sys, re, collections
D='/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/'
Q=json.load(open(D+'v4_questions.json')); gold=Q['gold']; hop=Q['hop']
def clean(s):
    s=re.sub(r'<think>.*?</think>','',s,flags=re.S); s=re.sub(r'</?think>','',s); s=re.sub(r'<\|[^|]*\|>','',s); return s
def extract(s):
    s=clean(s)
    m=re.search(r'ANSWER:\s*(.*)', s)
    if not m: return None
    v=m.group(1).strip().replace('**','').strip().rstrip('.').strip()
    return v.lower()
def correct(out, g):
    v=extract(out)
    return v is not None and v == g.strip().lower()
def load(path):
    ans=collections.defaultdict(dict); kept={}
    for l in open(path):
        p=l.rstrip('\n').split('\t')
        if p[0]=='ANS': ans[p[1]][p[2]]=p[3] if len(p)>3 else ''
        if p[0]=='CONDITION': kept[p[1]]=int(p[3])
    return ans, kept
if __name__=='__main__':
    res={}
    for path in sys.argv[1:]:
        ans,kept=load(path)
        for c in ans:
            qs=[q for q in gold if q in ans[c]]
            per={h: sum(correct(ans[c][q],gold[q]) for q in qs if hop[q]==h)/max(1,sum(1 for q in qs if hop[q]==h)) for h in [1,2,3,4]}
            overall=sum(correct(ans[c][q],gold[q]) for q in qs)/max(1,len(qs))
            extracted=sum(extract(ans[c][q]) is not None for q in qs)/max(1,len(qs))
            key=c; res[key]=dict(kept=kept.get(c), n=len(qs), overall=overall, per_hop=per, extracted_rate=extracted)
            print(f"{c:24s} kept={str(kept.get(c,'-')):>6s} n={len(qs):2d} acc={overall:.2f} | h1 {per[1]:.2f} h2 {per[2]:.2f} h3 {per[3]:.2f} h4 {per[4]:.2f} | ANSWER-tag rate {extracted:.2f}")
    json.dump(res, open(D+'scores_answer.json','w'), indent=1)
