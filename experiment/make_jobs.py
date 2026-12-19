import struct, re, json, sys
sys.path.insert(0, '.')
import jinja2
import data
from transformers import AutoTokenizer
tmpl = open('chat_template_q4_fixed.jinja').read()
full = jinja2.Template(tmpl).render(messages=[{'role': 'user', 'content': 'XXSPLITXX'}],
                                    add_generation_prompt=True, enable_thinking=False)
HEAD, TAIL = full.split('XXSPLITXX')
INSTR = '\nAnswer with the value only.'
qtok = AutoTokenizer.from_pretrained('/home/shi3z/.claude/jobs/f3672067/tmp/solospec/models/Qwen3-8B')  # rough length only
# student context: last lines of the document, about 512 tokens (counted with a similar BPE tokenizer)
lines = data.LINES
k = 1
while len(qtok.encode('\n'.join(lines[-k:]), add_special_tokens=False)) < 512 and k < len(lines):
    k += 1
student_lines = lines[-k:]
T_text = HEAD + data.DOC + '\n\n'
S_text = HEAD + '\n'.join(student_lines) + '\n\n'
its = data.items()
for e in range(40, 48):
    for q, g, a in [(data.q_lead(data.ENT[e]['code']), data.ENT[e]['lead'], 'lead'),
                    (data.q_company(data.ENT[e]['code']), data.ENT[e]['company'], 'company')]:
        its.append(dict(kind='cal_unk_attr', ent=e, q=q, gold=g, attr=a, code=data.ENT[e]['code']))
buf = bytearray(struct.pack('<i', len(its)))
def put(s):
    b = s.encode('utf-8'); buf.extend(struct.pack('<i', len(b))); buf.extend(b)
put(T_text); put(S_text)
for it in its:
    put(it['q'] + INSTR + TAIL)
    put(it['gold'] + '<|im_end|>')
open('jobs.bin', 'wb').write(bytes(buf))
json.dump(dict(items=its, student_lines=k, HEAD=HEAD, TAIL=TAIL), open('jobs_meta.json', 'w'), ensure_ascii=False, default=str)
print('items', len(its), 'student lines', k, 'student tokens(approx)', len(qtok.encode(S_text, add_special_tokens=False)))
print('HEAD', repr(HEAD[:120])); print('TAIL', repr(TAIL))
