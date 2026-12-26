"""E7 (EXPERIMENTS_PLAN.md): when is the clock set (part A), can a stuck run be moved (part B). Induction task (E6).

  python e7.py B          -> 12 parents x 4 interventions x 3 data seeds, from the E6 parent states at 2,200
  python e7.py A          -> re-train parents to 500/1,000/1,500, fork 5 children each
  python e7.py analyse
Runs go under runs/e7/. Uses e5_induction.py with E5_DATA=synth (and E7_INT for part B).
"""
import json, os, subprocess, sys, random, statistics
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
E6 = f'{HERE}/runs/e6/fork'; ROOT = f'{HERE}/runs/e7'
PARENTS = list(range(101, 113)); CAP = 5800; F6 = 2200
INTS = ['optreset', 'noise', 'lrbump', 'reinit1']; ASTEPS = [500, 1000, 1500]


def sh(args, log, env_extra=None):
    env = dict(os.environ, E5_DATA='synth', **(env_extra or {}))
    with open(log, 'a') as f:
        return subprocess.run([PY, f'{HERE}/e5_induction.py'] + args, stdout=f, stderr=f, env=env).returncode


def child(seed, state, ds, out, log, intv=None):
    if os.path.exists(f'{out}/state.pt'): return
    sh(['--seed', str(seed), '--resume', state, '--data-seed', str(ds), '--end', str(CAP), '--out', out,
        '--stop-on-exit'], log, {'E7_INT': intv} if intv else None)


def partB():
    os.makedirs(f'{ROOT}/B', exist_ok=True); log = f'{ROOT}/B/all.log'
    jobs = [(s, f'{E6}/s{s}/parent/state.pt', 59000 + k, f'{ROOT}/B/s{s}/{i}/c{k}', log, i)
            for s in PARENTS for i in INTS for k in (1, 2, 3)]
    random.Random(7).shuffle(jobs)
    with ThreadPoolExecutor(4) as ex: list(ex.map(lambda j: child(*j), jobs))


def parentA(s):
    log = f'{ROOT}/A/all.log'; prev = None
    for t in ASTEPS:
        out = f'{ROOT}/A/s{s}/parent{t}'
        if not os.path.exists(f'{out}/state.pt'):
            args = ['--seed', str(s), '--end', str(t), '--out', out] + (['--resume', prev] if prev else [])
            sh(args, log)
        prev = f'{out}/state.pt'


def partA():
    os.makedirs(f'{ROOT}/A', exist_ok=True); log = f'{ROOT}/A/all.log'
    with ThreadPoolExecutor(4) as ex: list(ex.map(parentA, PARENTS))
    jobs = [(s, f'{ROOT}/A/s{s}/parent{t}/state.pt', 59000 + k, f'{ROOT}/A/s{s}/f{t}/c{k}', log)
            for s in PARENTS for t in ASTEPS for k in range(1, 6)]
    random.Random(7).shuffle(jobs)
    with ThreadPoolExecutor(4) as ex: list(ex.map(lambda j: child(*j), jobs))


def exit_step(d):
    p = f'{d}/eval.jsonl'
    if not os.path.exists(p): return None
    for line in open(p):
        r = json.loads(line)
        if r['copy_acc'] >= 0.80: return r['step']
    return CAP + 100  # censored: tied at the top


def perm_p(G, n=10000):  # identical to e5_stage2.analyse (E3/E6 primary statistic)
    from e5_stage2 import rank_icc
    icc, stat, _ = rank_icc(G); rng = random.Random(0); flat = [v for g in G for v in g]; ge = 0
    for _ in range(n):
        rng.shuffle(flat); it = iter(flat)
        if rank_icc([[next(it) for _ in g] for g in G])[1] >= stat - 1e-12: ge += 1
    return icc, (ge + 1) / (n + 1)


def analyse():
    from scipy.stats import spearmanr, binomtest
    out = []
    ctrl = {s: [exit_step(f'{E6}/s{s}/c{k}') - F6 for k in (1, 2, 3)] for s in PARENTS}
    out.append('Part B (fork at 2,200; remaining steps, median of 3 children; control = E6 c1-c3)')
    out.append('parent  control  ' + '  '.join(f'{i:>8}' for i in INTS))
    res = {i: {} for i in INTS}
    for s in PARENTS:
        row = [f's{s}', f'{statistics.median(ctrl[s]):>7}']
        for i in INTS:
            v = [exit_step(f'{ROOT}/B/s{s}/{i}/c{k}') for k in (1, 2, 3)]
            if None in v: row.append(f'{"-":>8}'); continue
            res[i][s] = statistics.median([x - F6 for x in v]); row.append(f'{res[i][s]:>8}')
        out.append('  '.join(row))
    for i in INTS:
        ps = sorted(res[i])
        if len(ps) < len(PARENTS): out.append(f'{i}: incomplete ({len(ps)}/12)'); continue
        d = [res[i][s] - statistics.median(ctrl[s]) for s in ps]
        neg, pos = sum(x < 0 for x in d), sum(x > 0 for x in d)
        p = binomtest(neg, neg + pos, 0.5).pvalue if neg + pos else 1.0
        rho = spearmanr([statistics.median(ctrl[s]) for s in ps], [res[i][s] for s in ps])
        cens = sum(v > CAP - F6 for v in res[i].values())
        out.append(f'{i}: median diff {statistics.median(d):+.0f} steps (shorter in {neg}, longer in {pos}, '
                   f'sign p={p:.4f}); clock {"kept" if rho.statistic >= 0.70 else "reset" if rho.statistic <= 0.30 else "partial"} rho={rho.statistic:.2f} (p={rho.pvalue:.3f}); censored medians {cens}')
    out.append('\nPart A (rank-ICC of remaining time over 5 children, 10,000 permutations)')
    for t in ASTEPS:
        g = [[exit_step(f'{ROOT}/A/s{s}/f{t}/c{k}') for k in range(1, 6)] for s in PARENTS]
        if any(None in x for x in g): out.append(f'fork {t}: incomplete'); continue
        g = [[v - t for v in x] for x in g]; icc, p = perm_p(g)
        out.append(f'fork {t}: ICC {icc:.3f}, p {p:.4f}; median remaining {statistics.median([v for x in g for v in x])}')
    txt = '\n'.join(out); print(txt); open(f'{ROOT}/analyse.out', 'w').write(txt + '\n')


if __name__ == '__main__':
    {'A': partA, 'B': partB, 'analyse': analyse}[sys.argv[1]]()
