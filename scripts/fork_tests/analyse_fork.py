"""E3 analysis, as fixed in EXPERIMENTS_PLAN.md (second round) before any E3 result was read."""
import csv, json, os, random, statistics as st
from math import inf
from scipy.stats import spearmanr

BASE, START, CAP = 'runs/fork/runs', 25600, 76800

def child_exit(d):
    """(remaining time to exit or inf if censored at CAP, finished?)."""
    steps = sorted(int(f[4:-5]) for f in os.listdir(d) if f.startswith('step') and f.endswith('.json'))
    for s in steps:
        if s > START and json.load(open(f'{d}/step{s}.json'))['C_query'] >= 0.90:
            return s - START, True
    return inf, steps[-1] >= CAP

def load():
    res = {}
    for par in sorted(os.listdir(BASE)):
        res[par] = {c: child_exit(f'{BASE}/{par}/c{c}') for c in range(6) if os.path.isdir(f'{BASE}/{par}/c{c}')}
    return res

def rank_icc(groups):
    vals = sorted(v for g in groups for v in g)
    def rank(v):  # average rank, ties (incl. all censored) share the mean rank
        lo = vals.index(v); hi = len(vals) - vals[::-1].index(v) - 1
        return (lo + hi) / 2 + 1
    R = [[rank(v) for v in g] for g in groups]
    k = len(R[0]); n = len(R); grand = st.mean(x for g in R for x in g)
    msb = k * sum((st.mean(g) - grand) ** 2 for g in R) / (n - 1)
    msw = sum((x - st.mean(g)) ** 2 for g in R for x in g) / (n * (k - 1))
    icc = (msb - msw) / (msb + (k - 1) * msw)
    stat = st.pvariance([st.mean(g) for g in R])
    flat = [x for g in R for x in g]; rng = random.Random(2026); ge = 0
    for _ in range(10000):
        rng.shuffle(flat)
        if st.pvariance([st.mean(flat[i*k:(i+1)*k]) for i in range(n)]) >= stat - 1e-12: ge += 1
    return icc, (ge + 1) / 10001

if __name__ == '__main__':
    res = load()
    complete = {p: r for p, r in res.items() if all(c in r and r[c][1] for c in range(1, 6))}
    print(f'parents complete: {len(complete)}/{len(res)}')
    for p, r in res.items():
        print(p, {c: (round(t) if t < inf else ('cens' if done else 'running')) for c, (t, done) in r.items()})
    if len(complete) >= 2:
        groups = [[complete[p][c][0] for c in range(1, 6)] for p in complete]
        icc, pv = rank_icc(groups)
        print(f'PRIMARY rank-ICC {icc:.3f}, permutation p {pv:.4f} (n parents {len(groups)})')
        orig = {(r['init'], r['order']): float(r['exit']) for r in csv.DictReader(open('origins_runs.csv'))}
        e1 = {}
        for m in os.listdir('runs/continuation/runs'):
            for s in range(54400, 102401, 3200):
                if json.load(open(f'runs/continuation/runs/{m}/step{s}.json'))['C_query'] >= 0.9: e1[m] = s; break
        po, med = [], []
        for p in complete:
            k = (p[1:6], p[8:13]); x = orig[k]
            if x == inf: x = e1.get(p, 1e9)
            po.append(x); med.append(st.median(complete[p][c][0] for c in range(1, 6)))
        print('SECONDARY a: parent exit vs children median remaining time', spearmanr(po, med))
        allc = [v for g in groups for v in g]
        print(f'SECONDARY b: exited by +51.2k {sum(v < inf for v in allc)}/{len(allc)} = {sum(v < inf for v in allc)/len(allc):.2f} (constant-rate prediction 0.78)')
        print('SECONDARY c: replay child vs parent original:', {p: (res[p].get(0, (None,))[0], orig[(p[1:6], p[8:13])]) for p in complete})
