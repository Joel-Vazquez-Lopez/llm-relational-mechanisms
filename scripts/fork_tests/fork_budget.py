"""How small can a fork test be? (Practical procedure, Paper I; exploratory re-analysis, no new training.)

Re-uses the finished induction-task forks: E13 (fork at step 0 and 200, 5 children), E7 A (500, 1,000, 1,500) and
E6 (2,200, 5 children), 12 parents each. For each fork step, draws 400 random sub-designs of P parents x K children
(P in 4, 6, 8, 12; K in 2, 3, 5) and records how often forktest.timing_test reaches the full design's verdict and how
often it says 'state' (ICC >= 0.50, p < .01; 2,000 permutations). Also: how well the median of K children predicts a
held-out child's exit rank across parents (Spearman), the per-run use of a fork.
    python3 fork_budget.py   ->   runs/fork_budget.out
"""
import json, os, random, statistics, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/forktest'); import forktest as ft
from scipy.stats import spearmanr, rankdata
import numpy as np
_NP = np.random.default_rng(0)

def fast_timing_test(sub, n_perm=2000):
    """Same statistic and rule as forktest.timing_test (rank-ICC(1) on pooled ranks; permutation of outcomes across
    parents), vectorised with numpy for the many sub-designs; checked against forktest on the full designs."""
    G = np.array([sub[p] for p in sorted(sub)], float); n, k = G.shape
    r = rankdata(G.ravel()).reshape(n, k); gm = r.mean(); m = r.mean(1)
    msb = k * ((m - gm) ** 2).sum() / (n - 1); msw = ((r - m[:, None]) ** 2).sum() / (n * (k - 1))
    icc = (msb - msw) / (msb + (k - 1) * msw); stat = ((m - m.mean()) ** 2).mean()
    P = np.argsort(_NP.random((n_perm, n * k)), axis=1); pm = r.ravel()[P].reshape(n_perm, n, k).mean(2)
    ge = (((pm - pm.mean(1, keepdims=True)) ** 2).mean(1) >= stat - 1e-12).sum(); p = (ge + 1) / (n_perm + 1)
    v = 'state' if icc >= 0.50 and p < .01 else 'memoryless' if icc <= 0.20 and p > .05 else 'partial'
    return {'icc': round(float(icc), 3), 'p': round(float(p), 4), 'verdict': v}
PARENTS = list(range(101, 113)); CAP = 5800

def exit_step(d):
    if not os.path.exists(f'{d}/eval.jsonl'): return None
    for line in open(f'{d}/eval.jsonl'):
        r = json.loads(line)
        if r['copy_acc'] >= 0.80: return r['step']
    return CAP + 100

def children(path_of, ks):
    g = {}
    for s in PARENTS:
        v = [exit_step(path_of(s, k)) for k in ks]
        if all(x is not None for x in v): g[s] = v
    return g

SETS = {
    0: children(lambda s, k: f'{HERE}/runs/e13/E13/s{s}/f0/c{k}', range(1, 6)),
    200: children(lambda s, k: f'{HERE}/runs/e13/E13/s{s}/f200/c{k}', range(1, 6)),
    2200: children(lambda s, k: f'{HERE}/runs/e6/fork/s{s}/c{k}', range(1, 6)),
}
for t in (500, 1000, 1500):
    d = f'{HERE}/runs/e7/A/s101/f{t}'
    ks = sorted(int(x[1:]) for x in os.listdir(d) if x.startswith('c')) if os.path.isdir(d) else []
    SETS[t] = children(lambda s, k, t=t: f'{HERE}/runs/e7/A/s{s}/f{t}/c{k}', ks)
def main():
    out = []
    rng = random.Random(0)
    for t in sorted(SETS):
        g = SETS[t]; nk = min(len(v) for v in g.values()) if g else 0
        if len(g) < 12 or nk < 2: out.append(f'fork {t}: incomplete ({len(g)} parents, {nk} children)'); continue
        full = ft.timing_test({s: {f'c{i}': v[i] for i in range(nk)} for s, v in g.items()}, [f'c{i}' for i in range(nk)], 2000)
        chk = fast_timing_test({s: v[:nk] for s, v in g.items()})
        out.append(f'\nfork {t}: full design {len(g)} x {nk}: {full}; numpy check: {chk}')
        for P in (4, 6, 8, 12):
            for K in (2, 3, 5):
                if K > nk: continue
                same = state = 0; iccs = []
                for _ in range(400 if P < 12 or K < nk else 1):
                    ps = rng.sample(sorted(g), P)
                    sub = {s: rng.sample(g[s], K) for s in ps}
                    r = fast_timing_test(sub)
                    same += r['verdict'] == full['verdict']; state += r['verdict'] == 'state'; iccs.append(r['icc'])
                n = 400 if P < 12 or K < nk else 1
                out.append(f'  P={P:2d} K={K}: same verdict {same / n:.2f}, "state" {state / n:.2f}, ICC median {statistics.median(iccs):.2f}')
        for K in range(1, nk):
            rhos = []
            for _ in range(200):
                held = {s: rng.randrange(nk) for s in g}
                pred = [statistics.median(rng.sample([v for i, v in enumerate(g[s]) if i != held[s]], K)) for s in sorted(g)]
                act = [g[s][held[s]] for s in sorted(g)]
                rhos.append(spearmanr(pred, act).statistic)
            out.append(f'  predict a held-out child from K={K}: Spearman median {statistics.median(rhos):.2f}')
        print('\n'.join(out[-14:]), flush=True)
    open(f'{HERE}/runs/fork_budget.out', 'w').write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
