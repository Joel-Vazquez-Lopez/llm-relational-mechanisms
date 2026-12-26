"""E4 analysis, as fixed in EXPERIMENTS_PLAN.md (second round) before any E4 result was read.

For each child, observations = checkpoints at which it is still on the plateau (C_query < 0.90, not yet exited);
target = remaining updates to exit (censored at the 76,800 cap). Harrell's concordance between a signal (or its
change since the previous checkpoint) and the remaining time. The direction is not known in advance, so it is
fitted on one half of the parents and C is evaluated on the other half (both splits reported, and their mean).
Lead test: for children that exit, z of the signal at the last checkpoint before exit against the child's own
first three plateau checkpoints; share with |z| > 2.
"""
import csv, json, os
from collections import defaultdict
from math import inf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE, START, CAP = f'{HERE}/runs/fork/runs', 25600, 76800
SIG = ['collapse', 'spec_entropy', 'attn_entropy', 'grad_norm', 'grad_cos']


def exit_time(d):
    for s in sorted(int(f[4:-5]) for f in os.listdir(d) if f.startswith('step') and f.endswith('.json')):
        if s > START and json.load(open(f'{d}/step{s}.json'))['C_query'] >= 0.90:
            return s
    return inf


def harrell(score, time, event):
    """C for 'higher score -> shorter remaining time'."""
    num = den = 0.0
    for i in range(len(time)):
        if not event[i]:
            continue
        for j in range(len(time)):
            if time[i] < time[j]:
                den += 1
                num += 1.0 if score[i] > score[j] else 0.5 if score[i] == score[j] else 0.0
    return num / den if den else float('nan')


def main():
    rows = defaultdict(dict)
    for d in csv.DictReader(open(f'{HERE}/runs/fork/signals.csv')):
        rows[(d['parent'], int(d['child']))][int(d['step'])] = {k: float(d[k]) for k in SIG}
    obs = []  # (parent, child, step, remaining, event, signals, deltas)
    for (par, c), traj in rows.items():
        ex = exit_time(f'{BASE}/{par}/c{c}')
        steps = sorted(traj)
        for a, b in zip(steps, steps[1:]):
            if b >= ex:
                break
            rem = (ex - b) if ex < inf else (CAP - b)
            obs.append((par, c, b, rem, ex < inf, traj[b], {k: traj[b][k] - traj[a][k] for k in SIG}))
    parents = sorted({o[0] for o in obs})
    halves = (set(parents[::2]), set(parents[1::2]))
    print(f'{len(obs)} plateau observations, {len(parents)} parents')
    for kind in ('level', 'change'):
        for s in SIG:
            cs = []
            for fit, test in (halves, halves[::-1]):
                def col(sub):
                    sel = [o for o in obs if o[0] in sub]
                    v = [(o[5] if kind == 'level' else o[6])[s] for o in sel]
                    return np.array(v), np.array([o[3] for o in sel]), np.array([o[4] for o in sel])
                v, t, e = col(fit)
                sign = 1 if harrell(v, t, e) >= 0.5 else -1
                v, t, e = col(test)
                cs.append(harrell(sign * v, t, e))
            print(f'{kind:6s} {s:13s} held-out C {cs[0]:.3f} / {cs[1]:.3f}  mean {np.mean(cs):.3f}')
    print('LEAD (share of exiting children with |z| > 2 at the last pre-exit checkpoint):')
    for s in SIG:
        hits = n = 0
        for (par, c), traj in rows.items():
            ex = exit_time(f'{BASE}/{par}/c{c}')
            pre = [t for t in sorted(traj) if t < ex]
            if ex == inf or len(pre) < 5:
                continue
            base = np.array([traj[t][s] for t in pre[:3]])
            z = (traj[pre[-1]][s] - base.mean()) / (base.std() + 1e-9)
            hits += abs(z) > 2; n += 1
        print(f'  {s:13s} {hits}/{n}')


if __name__ == '__main__':
    main()
