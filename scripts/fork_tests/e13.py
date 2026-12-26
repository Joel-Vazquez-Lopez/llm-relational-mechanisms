"""Fifth round (EXPERIMENTS_PLAN.md): E10b (targeted two-copy data at the 2,200 fork) and E13 (fork at step 0 and 200).

  python e13.py run       -> E10b 12 parents x 2 arms x 3 children; E13 12 seeds x 2 fork steps x 5 children (laptop, 4 parallel)
  python e13.py analyse   -> runs/e13/analyse.out
"""
import json, os, random, statistics, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
sys.path.insert(0, f'{HERE}/forktest'); import forktest as ft  # noqa: E402

E6 = f'{HERE}/runs/e6/fork'; ROOT = f'{HERE}/runs/e13'
PARENTS = list(range(101, 113)); CAP = 5800; F6 = 2200
ARMS = {'T1_half': 'twocopyhalf', 'T2_all': 'twocopy'}


def sh(args, env_extra=None):
    env = dict(os.environ, E5_DATA='synth', **(env_extra or {}))
    with open(f'{ROOT}/all.log', 'a') as f:
        subprocess.run([PY, f'{HERE}/e5_induction.py', *args], stdout=f, stderr=f, env=env)


def job(kind, s, x, k):
    if kind == 'E10b':
        out = f'{ROOT}/E10b/s{s}/{x}/c{k}'
        if os.path.exists(f'{out}/state.pt'): return
        sh(['--seed', str(s), '--resume', f'{E6}/s{s}/parent/state.pt', '--data-seed', str(59000 + k), '--end', str(CAP),
            '--out', out, '--stop-on-exit'], {'E10_DATA': ARMS[x]})
    else:
        out = f'{ROOT}/E13/s{s}/f{x}/c{k}'
        if os.path.exists(f'{out}/state.pt'): return
        res = [] if x == 0 else ['--resume', f'{ROOT}/E13/s{s}/parent{x}/state.pt']
        sh(['--seed', str(s), *res, '--data-seed', str(59000 + k), '--end', str(CAP), '--out', out, '--stop-on-exit'])


def run():
    os.makedirs(ROOT, exist_ok=True)
    for s in PARENTS:  # E13 parents at 200, on their own data stream (as E7 A)
        if not os.path.exists(f'{ROOT}/E13/s{s}/parent200/state.pt'):
            sh(['--seed', str(s), '--end', '200', '--out', f'{ROOT}/E13/s{s}/parent200'])
    jobs = [('E10b', s, a, k) for s in PARENTS for a in ARMS for k in (1, 2, 3)]
    jobs += [('E13', s, t, k) for s in PARENTS for t in (0, 200) for k in range(1, 6)]
    random.Random(13).shuffle(jobs)
    with ThreadPoolExecutor(4) as ex: list(ex.map(lambda j: job(*j), jobs))


def exit_step(d):
    if not os.path.exists(f'{d}/state.pt'): return None
    for line in open(f'{d}/eval.jsonl'):
        r = json.loads(line)
        if r['copy_acc'] >= 0.80: return r['step']
    return CAP + 100  # censored: tied at the top


def analyse():
    os.makedirs(ROOT, exist_ok=True); out = ['E10b (fork at 2,200; remaining steps; control = E6 c1-c3)']
    res = {s: {f'ctl{k}': exit_step(f'{E6}/s{s}/c{k}') - F6 for k in (1, 2, 3)} for s in PARENTS}
    for a in ARMS:
        v = {s: [exit_step(f'{ROOT}/E10b/s{s}/{a}/c{k}') for k in (1, 2, 3)] for s in PARENTS}
        if any(None in x for x in v.values()): out.append(f'{a}: incomplete'); continue
        for s in PARENTS:
            for k, x in zip((1, 2, 3), v[s]): res[s][f'{a}{k}'] = x - F6
        r = ft.intervention_test(res, ['ctl1', 'ctl2', 'ctl3'], [f'{a}{k}' for k in (1, 2, 3)])
        out.append(f'{a}: {r} censored children {sum(x > CAP for x in sum(v.values(), []))}')
        out.append('  per parent (median remaining): ' + ' '.join(f's{s}={statistics.median(v[s]) - F6:.0f}' for s in PARENTS))
    out.append('\nE13 (rank-ICC of exit step over 5 children per seed, 10,000 permutations)')
    ex6 = [statistics.median(exit_step(f'{E6}/s{s}/c{k}') for k in range(1, 6)) for s in PARENTS]
    for t in (0, 200):
        g = {s: {f'c{k}': exit_step(f'{ROOT}/E13/s{s}/f{t}/c{k}') for k in range(1, 6)} for s in PARENTS}
        if any(None in d.values() for d in g.values()): out.append(f'fork {t}: incomplete'); continue
        r = ft.timing_test(g, [f'c{k}' for k in range(1, 6)])
        med = [statistics.median(g[s].values()) for s in PARENTS]; rho = spearmanr(med, ex6)
        out.append(f'fork {t}: {r}; [exploratory] median exit vs E6-fork exit: rho {rho.statistic:.2f} (p={rho.pvalue:.4f})')
        out.append('  per seed (exit steps): ' + '; '.join(f's{s} ' + ','.join(str(x) for x in g[s].values()) for s in PARENTS))
    txt = '\n'.join(out); print(txt); open(f'{ROOT}/analyse.out', 'w').write(txt + '\n')


if __name__ == '__main__':
    {'run': run, 'analyse': analyse}[sys.argv[1]]()
