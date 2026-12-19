"""Static KV page selection on the scattered document v5 (page = 16 tokens).
Inputs available before the question: the document tokens (pieces) and the question text (no answer, no gold).
Methods, all with the same kept-token budget B:
  recency   : the last B/16 pages
  random    : B/16 pages drawn uniformly (seed fixed per question)
  ngram     : pages ranked by the number of distinct question content words they contain (unweighted)
  engramer  : address table built from the document alone: word, capitalized-entity and bigram keys with IDF weights;
              a page's score is the IDF-weighted overlap with the question's keys (entities x3, bigrams x2, words x1)
  oracle    : the token spans of the sentences that the question's hop chain needs (uses the hop index, not the answer)
Output: jobs TSV lines  method@B <TAB> qid <TAB> suffix <TAB> ranges  (ranges are token ranges of the selected pages)."""
import json, re, math, random, collections
D='/home/shi3z/.claude/jobs/f3672067/tmp/engram_exp/'
PAGE=16
pieces=[l.rstrip('\n').replace('\x01','\n') for l in open(D+'v5_pieces.txt')]
T=len(pieces)
L=json.load(open(D+'v5_layout.json'))
spans=[tuple(x) for x in L['spans']]          # the seven key sentences: Mira->Varnex, Varnex->Kelbrin, Kelbrin->Ostra, Ostra->Velde, and three later mentions
chain_need={1:[0],2:[0,1],3:[0,1,2],4:[0,1,2,3]}   # spans needed per hop (indices into the four fact sentences)
Q=json.load(open(D+'v4_questions.json')); hop=Q['hop']
sfx=dict(l.rstrip('\n').split('\t',1) for l in open(D+'kvdrop_suffixes_v2.tsv'))
def qtext(qid): return sfx[qid].replace('\\n','\n').split('\n')[0]   # the question sentence only
STOP=set('the a an of is in to for on at by and or what which who where when how does do with that this from it its be'.split())
ntok=len(pieces)
npages=(T+PAGE-1)//PAGE
page_text=[''.join(pieces[p*PAGE:(p+1)*PAGE]).lower() for p in range(npages)]
page_words=[set(re.findall(r'[a-z]+', t)) for t in page_text]
def page_caps(p):
    txt=''.join(pieces[p*PAGE:(p+1)*PAGE])
    return set(re.findall(r'\b[A-Z][a-z]+\b', txt))
page_ents=[page_caps(p) for p in range(npages)]
def page_bigrams(p):
    w=re.findall(r'[a-z]+', page_text[p])
    return set(zip(w,w[1:]))
page_bg=[page_bigrams(p) for p in range(npages)]
df=collections.Counter()
for ws in page_words: df.update(ws)
N=len(page_words)
def idf(w): return math.log((N+1)/(df.get(w,0)+1))+1
def q_keys(q):
    words=[w for w in re.findall(r'[a-z]+', q.lower()) if w not in STOP]
    ents=[w for w in re.findall(r'\b[A-Z][a-z]+\b', q) if w not in ('Which','Who','What','Where','When','How')]
    w2=re.findall(r'[a-z]+', q.lower()); bgs=set(zip(w2,w2[1:]))
    return set(words), set(e.lower() for e in ents), bgs
def score_ngram(q):
    words,_,_=q_keys(q)
    return [len(words & page_words[p]) for p in range(npages)]
def score_engramer(q):
    words,ents,bgs=q_keys(q)
    s=[]
    for p in range(npages):
        sc=0.0
        for e in ents:
            if e in {x.lower() for x in page_ents[p]}: sc+=3*idf(e)
        for b in bgs:
            if b in page_bg[p]: sc+=2*(idf(b[0])+idf(b[1]))/2
        for w in words:
            if w in page_words[p]: sc+=idf(w)
        s.append(sc)
    return s
def top_pages(scores, k, tiebreak_recent=True):
    order=sorted(range(npages), key=lambda p:(-scores[p], -p if tiebreak_recent else p))
    return order[:k]
def pages_to_ranges(pages):
    rs=[]
    for p in sorted(pages):
        a=p*PAGE; b=min(T,(p+1)*PAGE)
        if rs and rs[-1][1]==a: rs[-1]=(rs[-1][0],b)
        else: rs.append((a,b))
    return rs
def oracle_ranges(qid, budget):
    need=chain_need[hop[qid]]
    rs=[]; used=0
    for i in need:
        a,b=spans[i]
        n=b-a
        if used+n>budget: n=max(0,budget-used)
        if n>0: rs.append((a,a+n)); used+=n
    return rs
jobs=[]
for B in [32,64,128,256]:
    k=B//PAGE
    for qid in sorted(sfx, key=lambda x:(hop[x],x)):
        q=qtext(qid)
        import zlib; rng=random.Random(zlib.crc32(qid.encode())+B)
        sel={
          'recency': pages_to_ranges(list(range(npages-k,npages))),
          'random': pages_to_ranges(rng.sample(range(npages),k)),
          'ngram': pages_to_ranges(top_pages(score_ngram(q),k)),
          'engramer': pages_to_ranges(top_pages(score_engramer(q),k)),
          'oracle': oracle_ranges(qid,B),
        }
        for m,rs in sel.items():
            kept=sum(b-a for a,b in rs)
            rstr=','.join(f'{a}-{b}' for a,b in rs) or 'none'
            jobs.append(f"{m}@{B}\t{qid}\t{sfx[qid]}\t{rstr}\t{kept}")
open(D+'page_jobs.tsv','w').write('\n'.join(jobs)+'\n')
print('jobs', len(jobs))
