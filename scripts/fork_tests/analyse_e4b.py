"""E4b (exploratory, see EXPERIMENTS_PLAN.md): run-normalised label-free signals vs remaining time."""
import csv, numpy as np, random
from collections import defaultdict
from math import inf
import analyse_e4 as A

rows = defaultdict(dict)
for d in csv.DictReader(open(f'{A.HERE}/runs/fork/signals.csv')):
    rows[(d['parent'], int(d['child']))][int(d['step'])] = {k: float(d[k]) for k in A.SIG}
fork = {}
for (p, c), tr in rows.items():
    if A.START in tr: fork.setdefault(p, tr[A.START])
obs = []
for (p, c), tr in rows.items():
    ex = A.exit_time(f'{A.BASE}/{p}/c{c}')
    for s in sorted(tr):
        if s <= A.START: continue
        if s >= ex: break
        rem = (ex - s) if ex < inf else (A.CAP - s)
        obs.append((p, rem, ex < inf, {k: tr[s][k] - fork[p][k] for k in A.SIG},
                    {k: tr[s][k] / (abs(fork[p][k]) + 1e-9) for k in A.SIG}))
parents = sorted({o[0] for o in obs})
print(len(obs), 'observations,', len(parents), 'parents')
def heldout(kind, s, fit, test):
    def col(sub):
        sel = [o for o in obs if o[0] in sub]
        return (np.array([o[3 if kind == 'diff' else 4][s] for o in sel]), np.array([o[1] for o in sel]),
                np.array([o[2] for o in sel]))
    v, t, e = col(fit); sign = 1 if A.harrell(v, t, e) >= 0.5 else -1
    v, t, e = col(test); return A.harrell(sign * v, t, e)
rng = random.Random(0)
splits = [(set(parents[::2]), set(parents[1::2]))]
for _ in range(199):
    q = parents[:]; rng.shuffle(q); splits.append((set(q[:6]), set(q[6:])))
for kind in ('diff', 'ratio'):
    for s in A.SIG:
        cs = [heldout(kind, s, f, t) for f, t in splits[:1] + [(b, a) for a, b in splits[:1]]]
        many = [heldout(kind, s, f, t) for f, t in splits[1:]]
        print(f'{kind:5s} {s:13s} fixed split {cs[0]:.3f}/{cs[1]:.3f}  200 splits median {np.median(many):.3f} '
              f'[{np.percentile(many, 10):.3f}, {np.percentile(many, 90):.3f}]', flush=True)
