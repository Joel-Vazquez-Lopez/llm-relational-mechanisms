"""E8 pre-check 2 (approved 24 Dec 2026, "do that"): which real-text skills vary in timing across PolyPythias-14M seeds?

Streams one public checkpoint at a time (EleutherAI/pythia-14m[-seedN], revision stepS, pytorch_model.bin, ~53 MB),
loads plain weights (weights_only=True), scores a fixed item bank, deletes the file. Exploratory: its only use is to
choose where (if anywhere) a real-scale fork test is worth running. No claim is made from it.

Item families (each item: prompt, target, foil):
  ioi       "When Mary and John went to the store, John gave a drink to" -> Mary vs John      (target > foil)
  agree     "The keys to the cabinet" -> are vs is                                             (target > foil)
  seq       "Monday, Tuesday, Wednesday," -> Thursday vs Wednesday (continue vs repeat last)  (target > foil)
  count     "1, 2, 3, 4," -> 5 vs 4                                                             (target > foil)
  brackets  "( ( a ) b" -> ) vs ]  (right vs wrong closing type)                                (target > foil)
Output: runs/e8/skills.jsonl, one line per seed x step with per-item correctness and margin.
"""
import json, os, subprocess, sys, urllib.request
import torch
from tokenizers import Tokenizer
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f'{HERE}/runs/e8'; os.makedirs(OUT, exist_ok=True)
TMP = os.environ.get('E8_TMP', 'e8tmp'); os.makedirs(TMP, exist_ok=True)
STEPS = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else '2000,4000,8000,16000,32000,64000,143000').split(',')]
SEEDS = [int(x) for x in os.environ.get('E8_SEEDS', '0,1,2,3,4,5,6,7,8,9').split(',')]
repo = lambda s: 'EleutherAI/pythia-14m' + ('' if s == 0 else f'-seed{s}')
for name in ('config.json', 'tokenizer.json'):
    if not os.path.exists(f'{TMP}/{name}'):
        urllib.request.urlretrieve(f'https://huggingface.co/EleutherAI/pythia-14m/raw/main/{name}', f'{TMP}/{name}')
cfg = GPTNeoXConfig.from_json_file(f'{TMP}/config.json'); tok = Tokenizer.from_file(f'{TMP}/tokenizer.json')

PAIRS = [('Mary', 'John'), ('Sarah', 'David'), ('Emma', 'James'), ('Anna', 'Peter'), ('Lisa', 'Mark'), ('Kate', 'Tom')]
IOI = []
for a, b in PAIRS:
    IOI += [(f'When {a} and {b} went to the store, {b} gave a drink to', f' {a}', f' {b}'),
            (f'Then, {a} and {b} had a long argument. Afterwards {b} said to', f' {a}', f' {b}')]
AGREE = [(p, t, f) for p, t, f in [
    ('The keys to the cabinet', ' are', ' is'), ('The key to the cabinets', ' is', ' are'),
    ('The dogs in the garden', ' are', ' is'), ('The dog in the gardens', ' is', ' are'),
    ('The teachers of the student', ' are', ' is'), ('The teacher of the students', ' is', ' are'),
    ('The books on the shelf', ' are', ' is'), ('The book on the shelves', ' is', ' are'),
    ('The cars near the house', ' are', ' is'), ('The car near the houses', ' is', ' are'),
    ('The girls who met the boy', ' are', ' is'), ('The girl who met the boys', ' is', ' are')]]
SEQ = [('Monday, Tuesday, Wednesday,', ' Thursday'), ('January, February, March,', ' April'),
       ('Tuesday, Wednesday, Thursday,', ' Friday'), ('April, May, June,', ' July'),
       ('one, two, three, four,', ' five'), ('first, second, third,', ' fourth'),
       ('a, b, c, d,', ' e'), ('A B C D E', ' F'), ('Sunday, Monday,', ' Tuesday'), ('June, July, August,', ' September')]
COUNT = [(', '.join(str(i) for i in range(s, s + 4)) + ',', f' {s + 4}') for s in (1, 3, 5, 7, 11, 20, 31, 46)] + \
        [('2, 4, 6, 8,', ' 10'), ('10, 20, 30,', ' 40')]
BRACKETS = [('( ( a ) b', ' )', ' ]'), ('[ [ x ] y', ' ]', ' )'), ('{ { k } v', ' }', ' )'), ('( a ( b ) c', ' )', ' ]'),
            ('f(g(x)', ')', ']'), ('[1, [2, 3]', ']', ')'), ('((a)', ')', ']'), ('{"a": {"b": 1}', '}', ']')]
last = lambda p: ' ' + p.rstrip(',').replace(',', ' ').split()[-1]  # foil for seq/count: repeat the last item
ITEMS = [('ioi', p, t, f) for p, t, f in IOI] + [('agree', p, t, f) for p, t, f in AGREE] + \
        [('seq', p, t, last(p)) for p, t in SEQ] + [('count', p, t, last(p)) for p, t in COUNT] + \
        [('brackets', p, t, f) for p, t, f in BRACKETS]
enc = lambda s: tok.encode(s).ids


@torch.no_grad()
def score(m):
    out = []
    for fam, p, t, f in ITEMS:
        ids = torch.tensor([enc(p)]); lp = torch.log_softmax(m(ids).logits[0, -1].float(), -1)
        ti = enc(t)[0]
        if f is None:
            top = int(lp.argmax()); others = lp.clone(); others[ti] = -1e9
            out.append((fam, int(top == ti), round(float(lp[ti] - others.max()), 3)))
        else:
            d = float(lp[ti] - lp[enc(f)[0]]); out.append((fam, int(d > 0), round(d, 3)))
    return out


res = f'{OUT}/skills.jsonl'; done = set()
if os.path.exists(res):
    for line in open(res): r = json.loads(line); done.add((r['seed'], r['step']))
if __name__ == '__main__':
    for sd in SEEDS:
        for st in STEPS:
            if (sd, st) in done: continue
            fpath = f'{TMP}/w.bin'
            url = f'https://huggingface.co/{repo(sd)}/resolve/step{st}/pytorch_model.bin'
            if subprocess.run(['curl', '-sfL', '--retry', '6', '--retry-delay', '30', '--retry-all-errors',
                               '-o', fpath, url]).returncode:
                print('download failed', sd, st, flush=True); continue
            m = GPTNeoXForCausalLM(cfg)
            ld = m.load_state_dict(torch.load(fpath, map_location='cpu', weights_only=True), strict=False)
            assert not ld.missing_keys and all(k.endswith(('attention.bias', 'masked_bias', 'inv_freq'))
                                               for k in ld.unexpected_keys), ld
            os.remove(fpath); m.eval()
            sc = score(m)
            r = dict(seed=sd, step=st, correct=[c for _, c, _ in sc], margin=[g for _, _, g in sc])
            open(res, 'a').write(json.dumps(r) + '\n')
            fam = {}
            for (f_, c, _) in sc: fam.setdefault(f_, []).append(c)
            print(sd, st, {k: round(sum(v) / len(v), 2) for k, v in fam.items()}, flush=True)
