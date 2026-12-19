"""Synthetic facts document (~8K tokens) and question sets for the Context Residual experiment.
Facts are not in pretraining data (random pseudo-names, codes, numbers)."""
import random
SYL = ['vo','ra','ki','mu','sel','tar','nim','bro','qua','dex','fen','lor','ji','pa','zun','hal','rem','tos']
rng = random.Random(7)
def word(n=2): return ''.join(rng.choice(SYL) for _ in range(n)).capitalize()
ENT = []
for e in range(81):   # 0-63 are question entities; 64-80 are filler (lines only)
    code = f"{word(2)}-{rng.randint(100, 999)}"
    while any(x['code'] == code for x in ENT):
        code = f"{word(2)}-{rng.randint(100, 999)}"
    ENT.append(dict(id=e, code=code, budget=str(rng.randint(1000, 9999)), port=str(rng.randint(1024, 9999)),
                    lead=f"{word(2)} {word(2)}", company=f"{word(2)}{word(1)} Labs",
                    year=str(rng.randint(2019, 2026)), q=f"Q{rng.randint(1, 4)}"))
LINES = []
for E in ENT:
    LINES += [f"Project {E['code']} was opened in {E['year']} and is led by {E['lead']}.",
              f"The approved budget for project {E['code']} is {E['budget']} thousand dollars.",
              f"The API of project {E['code']} listens on TCP port {E['port']}.",
              f"Project {E['code']} is run by the company {E['company']}.",
              f"Status note: project {E['code']} will be reviewed in quarter {E['q']}."]
rng.shuffle(LINES)
DOC = '\n'.join(LINES)

def q_budget(c): return f"What is the approved budget of project {c} in thousand dollars?"
def p_budget(c): return f"How many thousand dollars were approved for {c}?"
def q_port(c): return f"Which TCP port does the API of project {c} listen on?"
def p_port(c): return f"On what port is the {c} API served?"
def q_lead(c): return f"Who leads project {c}?"
def q_company(c): return f"Which company runs project {c}?"
IRR = [("What is the boiling point of water at sea level in Celsius?", "100"),
       ("What is the chemical symbol for gold?", "Au"), ("How many days are in a leap year?", "366"),
       ("What is the capital of Japan?", "Tokyo"), ("What is 12 times 12?", "144"),
       ("Which planet is known as the red planet?", "Mars"), ("What language is spoken in Brazil?", "Portuguese"),
       ("How many sides does a hexagon have?", "6"), ("What is the largest ocean on Earth?", "Pacific"),
       ("What gas do plants absorb from the air?", "carbon dioxide")]

def items():
    out = []
    def add(kind, e, q, gold, attr):
        out.append(dict(kind=kind, ent=e, q=q, gold=gold, attr=attr, code=ENT[e]['code']))
    for e in range(0, 20):    # memory construction entities
        add('build', e, q_budget(ENT[e]['code']), ENT[e]['budget'], 'budget')
        add('build', e, q_port(ENT[e]['code']), ENT[e]['port'], 'port')
    for e in range(0, 20):    # same facts, reworded (not used for construction)
        add('para', e, p_budget(ENT[e]['code']), ENT[e]['budget'], 'budget')
        add('para', e, p_port(ENT[e]['code']), ENT[e]['port'], 'port')
    for e in range(0, 20):    # same entity, other attributes (never asked at construction)
        add('unk_attr', e, q_lead(ENT[e]['code']), ENT[e]['lead'], 'lead')
        add('unk_attr', e, q_company(ENT[e]['code']), ENT[e]['company'], 'company')
    for e in range(20, 40):   # facts in the context, unseen entities
        add('unk', e, q_budget(ENT[e]['code']), ENT[e]['budget'], 'budget')
        add('unk', e, q_port(ENT[e]['code']), ENT[e]['port'], 'port')
    for e in range(40, 48):   # calibration entities (threshold selection only)
        add('cal_build', e, q_budget(ENT[e]['code']), ENT[e]['budget'], 'budget')
        add('cal_build', e, q_port(ENT[e]['code']), ENT[e]['port'], 'port')
        add('cal_para', e, p_budget(ENT[e]['code']), ENT[e]['budget'], 'budget')
        add('cal_para', e, p_port(ENT[e]['code']), ENT[e]['port'], 'port')
    for q, a in IRR:
        out.append(dict(kind='irr', ent=None, q=q, gold=a, attr=None, code=None))
    return out

if __name__ == '__main__':
    it = items()
    from collections import Counter
    print('doc lines', len(LINES), 'chars', len(DOC))
    print(Counter(x['kind'] for x in it))
    for x in it[:3]: print(x)
