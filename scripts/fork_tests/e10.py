"""E10 (targeted data at the fork) and E11 (which part of layer 1 carries the clock). Plan: EXPERIMENTS_PLAN.md.

  python e10.py run       -> 12 E6 parents x 6 arms x 3 data seeds, forked at 2,200 (laptop, 4 in parallel)
  python e10.py analyse   -> forktest.intervention_test per arm against the E6 control children c1-c3
Runs go under runs/e10/. Same child settings as E7 part B.
"""
import json, os, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
sys.path.insert(0, f'{HERE}/forktest'); import forktest as ft  # noqa: E402

E6 = f'{HERE}/runs/e6/fork'; ROOT = f'{HERE}/runs/e10'
PARENTS = list(range(101, 113)); CAP = 5800; F6 = 2200
ARMS = {'D1_short': {'E10_DATA': 'short'}, 'D2_long': {'E10_DATA': 'long'}, 'D3_probe': {'E10_DATA': 'probe'},
        'A1_qk': {'E7_INT': 'reinit1qk'}, 'A2_ov': {'E7_INT': 'reinit1ov'}, 'A3_layer2': {'E7_INT': 'reinit2'}}


def child(s, arm, k):
    out = f'{ROOT}/s{s}/{arm}/c{k}'
    if os.path.exists(f'{out}/state.pt'): return
    env = dict(os.environ, E5_DATA='synth', **ARMS[arm])
    with open(f'{ROOT}/all.log', 'a') as f:
        subprocess.run([PY, f'{HERE}/e5_induction.py', '--seed', str(s), '--resume', f'{E6}/s{s}/parent/state.pt',
                        '--data-seed', str(59000 + k), '--end', str(CAP), '--out', out, '--stop-on-exit'],
                       stdout=f, stderr=f, env=env)


def run():
    os.makedirs(ROOT, exist_ok=True)
    jobs = [(s, a, k) for s in PARENTS for a in ARMS for k in (1, 2, 3)]
    random.Random(10).shuffle(jobs)
    with ThreadPoolExecutor(4) as ex: list(ex.map(lambda j: child(*j), jobs))


def exit_step(d):
    p = f'{d}/eval.jsonl'
    if not os.path.exists(p): return None
    for line in open(p):
        r = json.loads(line)
        if r['copy_acc'] >= 0.80: return r['step']
    return CAP + 100  # censored: tied at the top


def analyse():
    os.makedirs(ROOT, exist_ok=True); out = ['E10/E11 (fork at 2,200; remaining steps; control = E6 children c1-c3)']
    res = {s: {f'ctl{k}': exit_step(f'{E6}/s{s}/c{k}') - F6 for k in (1, 2, 3)} for s in PARENTS}
    for a in ARMS:
        v = {s: [exit_step(f'{ROOT}/s{s}/{a}/c{k}') for k in (1, 2, 3)] for s in PARENTS}
        if any(None in x for x in v.values()): out.append(f'{a}: incomplete'); continue
        for s in PARENTS:
            for k, x in zip((1, 2, 3), v[s]): res[s][f'{a}{k}'] = x - F6
        r = ft.intervention_test(res, ['ctl1', 'ctl2', 'ctl3'], [f'{a}{k}' for k in (1, 2, 3)])
        cens = sum(x > CAP for x in sum(v.values(), []))
        out.append(f'{a}: {r} censored children {cens}')
    txt = '\n'.join(out); print(txt); open(f'{ROOT}/analyse.out', 'w').write(txt + '\n')


if __name__ == '__main__':
    {'run': run, 'analyse': analyse}[sys.argv[1]]()
