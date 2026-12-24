"""Summarise E2 by learning stage (definitions as in survival_analysis.py / EXPERIMENTS_PLAN.md)."""
import csv, statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
traj = {(r['init'], r['order'], int(float(r['step']))): r for r in csv.DictReader(open(HERE / 'origins_trajectories.csv'))}
rows = list(csv.DictReader(open(HERE / 'runs/probe/probe_names_results.csv')))


def stage(r):
    t = traj[(r['init'], r['order'], int(r['step']))]
    cq, em, col = float(t['C_query']), float(t['event_mass']), float(t['collapsed'])
    if int(r['step']) == 0:
        return '0 untrained'
    if cq >= 0.90:
        return '3 exited'
    if em >= 0.95 and col >= 0.90:
        return '2 plateau'
    return '1 before plateau'


g = defaultdict(lambda: defaultdict(list))
for r in rows:
    s = stage(r)
    for k in ('probe_test', 'shuffled_test', 'behaviour_test'):
        g[(s, r['layer'])][k].append(float(r[k]))

def q(x):
    x = sorted(x); n = len(x)
    return f'{st.mean(x):.3f} [{x[n // 10]:.2f}–{x[(9 * n) // 10]:.2f}]'

print(f'{"stage":<18}{"layer":<12}{"n":>4}  {"probe (held-out quartets)":<26}{"shuffled":<22}{"behaviour":<22}')
for (s, layer) in sorted(g):
    d = g[(s, layer)]
    print(f'{s:<18}{layer:<12}{len(d["probe_test"]):>4}  {q(d["probe_test"]):<26}{q(d["shuffled_test"]):<22}{q(d["behaviour_test"]):<22}')

# Per plateau checkpoint: best layer, and the pre-stated criterion
best = defaultdict(dict)
for r in rows:
    if stage(r) == '2 plateau':
        best[(r['init'], r['order'], r['step'])][r['layer']] = (float(r['probe_test']), float(r['behaviour_test']))
hits = [max(v.values())[0] for v in best.values()]
beh = [list(v.values())[0][1] for v in best.values()]
print(f'\nPlateau checkpoints: {len(best)}; best-layer probe mean {st.mean(hits):.3f};'
      f' share with probe >= 0.75: {sum(h >= 0.75 for h in hits) / len(hits):.2f}; behaviour mean {st.mean(beh):.3f}')
untrained = [max(float(r['probe_test']) for r in rows if r['init'] == i and r['order'] == o and r['step'] == '0')
             for (i, o) in {(r['init'], r['order']) for r in rows}]
print(f'Untrained (step 0) best-layer probe mean {st.mean(untrained):.3f}')
