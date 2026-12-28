"""Seed audit (27 Dec 2026, exploratory, after all runs): are parents and data orders chosen at random, and does any
shared data stream favour its children? Reads runs/ only. python3 seed_check.py"""
import json, os, random
import survival_analysis as S

inf = float('inf')

# 1. E3 parents: the pre-stated draw from the 35 runs on the plateau at 25,600 updates.
pool = [f"i{i}_d{d}" for (i, d), tr in S.load_origins().items() if tr.get(25600) and S.on_plateau_origins(tr[25600])]
draw = sorted(random.Random(2026).sample(sorted(pool), 12))
used = sorted(os.listdir('runs/fork/runs'))
print(f'E3: pool {len(pool)} runs; seeded draw == the 12 parents used: {draw == used}')

# 2. E6 parents: seeds from 101 in order, replacing any that had already exited at the fork step.
pj = json.load(open('runs/e6/fork/parents.json'))
print(f"E6: parents {pj['parents']}; replaced {pj['replaced_already_exited']}")


def e6(seed, k):
    for line in open(f'runs/e6/fork/s{seed}/c{k}/eval.jsonl'):
        x = json.loads(line)
        if x['copy_acc'] >= 0.80:
            return x['step']
    return inf


def e3(par, k):
    d = f'runs/fork/runs/{par}/c{k}'
    for t in sorted(int(f[4:-5]) for f in os.listdir(d) if f.startswith('step') and f.endswith('.json')):
        if t > 25600 and json.load(open(f'{d}/step{t}.json'))['C_query'] >= 0.90:
            return t
    return inf


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for q in range(i, j + 1):
            r[o[q]] = (i + j) / 2 + 1
        i = j + 1
    return r


def stream_effect(M, n=10000):
    """Mean within-parent rank of each shared stream; p from permuting ranks within parents."""
    R = [ranks(row) for row in M if len(set(row)) > 1]
    k = len(R[0]); mid = (k + 1) / 2
    stat = lambda RR: sum((sum(r[j] for r in RR) / len(RR) - mid) ** 2 for j in range(k))
    s0 = stat(R); rng = random.Random(1)
    ge = sum(stat([rng.sample(r, k) for r in R]) >= s0 - 1e-12 for _ in range(n))
    return len(R), [round(sum(r[j] for r in R) / len(R), 2) for j in range(k)], (ge + 1) / (n + 1)


# 3. Children k = 1..5 of every parent share data streams (E3 order seeds 49001-49005, E6 data seeds 59001-59005).
for name, M in [('E3', [[e3(p, k) for k in range(1, 6)] for p in used]),
                ('E6', [[e6(s, k) for k in range(1, 6)] for s in pj['parents']])]:
    n, means, p = stream_effect(M)
    print(f'{name}: shared-stream effect over {n} parents with untied children: mean ranks {means}, p = {p:.2f}')
