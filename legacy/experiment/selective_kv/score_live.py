import json, sys, collections
D='/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/'
Q=json.load(open(D+'v4_questions.json')); gold=Q['gold']; hop=Q['hop']
src=sys.argv[1]
ans=collections.defaultdict(dict); kept={}
for l in open(src):
    p=l.rstrip('\n').split('\t')
    if p[0]=='ANS': ans[p[1]][p[2]]=p[3] if len(p)>3 else ''
    if p[0]=='CONDITION': kept[p[1]]=int(p[3])
out={}
print(f"{'condition':22s}{'kept':>6s}  h1    h2    h3    h4    all   (n)")
for c in ans:
    per={}
    for h in [1,2,3,4]:
        qs=[q for q in gold if hop[q]==h and q in ans[c]]
        per[h]=sum(gold[q].lower() in ans[c][q].lower() for q in qs)/max(1,len(qs))
    allq=[q for q in gold if q in ans[c]]
    overall=sum(gold[q].lower() in ans[c][q].lower() for q in allq)/len(allq)
    out[c]=dict(kept=kept.get(c), per_hop=per, overall=overall, n=len(allq))
    print(f"{c:22s}{str(kept.get(c,'-')):>6s}  {per[1]:.2f}  {per[2]:.2f}  {per[3]:.2f}  {per[4]:.2f}  {overall:.2f}  ({len(allq)})")
json.dump(out,open(src+'.scores.json','w'),indent=1)
