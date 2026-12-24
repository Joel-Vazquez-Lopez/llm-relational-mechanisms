"""E5 stage 2 driver: freeze F and the cap from the pilot (rule in EXPERIMENTS_PLAN.md), then run the fork test.

  python e5_stage2.py freeze           -> prints pilot exits, CV, F, cap; writes runs/e5/frozen.json
  python e5_stage2.py run              -> parents to F (replacing any that already exited), 6 children each
  python e5_stage2.py analyse          -> rank-ICC + permutation test, as E3
"""
import json, os, subprocess, sys, random
from concurrent.futures import ThreadPoolExecutor
from math import inf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.environ.get('E5_ROOT', f'{HERE}/runs/e5')
PY = sys.executable; EXIT = 0.80


def first_exit(path):
    if not os.path.exists(path): return inf
    for l in open(path):
        x = json.loads(l)
        if x['copy_acc'] >= EXIT: return x['step']
    return inf


def freeze():
    ex = [first_exit(f'{R}/pilot/s{s}/eval.jsonl') for s in range(1, 9)]
    print('pilot exits', ex)
    fin = np.array([e for e in ex if e < inf], float)
    if len(fin) < 6: sys.exit('fewer than 6 pilot seeds exited by 8,000: report; plan does not cover this')
    cv = fin.std(ddof=1) / fin.mean(); print(f'CV {cv:.3f}')
    F = int((np.percentile(fin, 10) - 300) // 100 * 100); med = float(np.median(fin))
    cap = int(F + 4 * (med - F)) // 100 * 100
    out = dict(pilot_exits=[None if e == inf else e for e in ex], cv=round(float(cv), 4), F=F, cap=cap, too_uniform=bool(cv < 0.10))
    print(out); json.dump(out, open(f'{R}/frozen.json', 'w'), indent=1)


def sh(args, log):
    with open(log, 'a') as f: return subprocess.run([PY, f'{HERE}/e5_induction.py'] + args, stdout=f, stderr=f).returncode


def run():
    fz = json.load(open(f'{R}/frozen.json')); F, cap = fz['F'], fz['cap']
    if fz['too_uniform']: sys.exit('pilot too uniform: plan says halve lr and repeat the pilot first')
    os.makedirs(f'{R}/fork', exist_ok=True); log = f'{R}/fork/all.log'
    parents, seed, replaced = [], 101, []
    while len(parents) < 12:
        batch = list(range(seed, seed + 12 - len(parents))); seed += len(batch)
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda s: sh(['--seed', str(s), '--end', str(F), '--out', f'{R}/fork/s{s}/parent'], log), batch))
        for s in batch:
            (replaced if first_exit(f'{R}/fork/s{s}/parent/eval.jsonl') <= F else parents).append(s)
    json.dump({'parents': parents, 'replaced_already_exited': replaced}, open(f'{R}/fork/parents.json', 'w'))
    jobs = []
    for s in parents:
        st = f'{R}/fork/s{s}/parent/state.pt'
        for k in range(6):
            a = ['--seed', str(s), '--resume', st, '--end', str(cap), '--out', f'{R}/fork/s{s}/c{k}', '--stop-on-exit']
            if k: a += ['--data-seed', str(59000 + k)]
            jobs.append(a)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda a: sh(a, log), jobs))
    print('done', parents, 'replaced', replaced)


def rank_icc(groups):
    vals = [v for g in groups for v in g]
    order = sorted(range(len(vals)), key=lambda i: vals[i]); ranks = [0.0] * len(vals); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]: j += 1
        for k in range(i, j + 1): ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    it = iter(ranks); rg = [[next(it) for _ in g] for g in groups]
    k = len(rg[0]); n = len(rg); gm = np.mean(ranks)
    msb = k * sum((np.mean(g) - gm) ** 2 for g in rg) / (n - 1)
    msw = sum(sum((x - np.mean(g)) ** 2 for x in g) for g in rg) / (n * (k - 1))
    return (msb - msw) / (msb + (k - 1) * msw), np.var([np.mean(g) for g in rg]), ranks


def analyse():
    fz = json.load(open(f'{R}/frozen.json')); F = fz['F']; ps = json.load(open(f'{R}/fork/parents.json'))['parents']
    G = []
    for s in ps:
        rem = [first_exit(f'{R}/fork/s{s}/c{k}/eval.jsonl') - F for k in range(6)]
        print(s, rem); G.append(rem[1:])
    icc, stat, ranks = rank_icc(G)
    rng = random.Random(0); flat = [v for g in G for v in g]; ge = 0
    for _ in range(10000):
        rng.shuffle(flat); it = iter(flat)
        if rank_icc([[next(it) for _ in g] for g in G])[1] >= stat - 1e-12: ge += 1
    print(f'PRIMARY rank-ICC {icc:.3f}, permutation p {(ge + 1) / 10001:.4f} (n parents {len(G)})')
    print('pooled exited by cap:', sum(v < inf for v in flat), '/', len(flat))


if __name__ == '__main__':
    {'freeze': freeze, 'run': run, 'analyse': analyse}[sys.argv[1]]()
