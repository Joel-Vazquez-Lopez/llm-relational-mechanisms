"""E2b around the jump: per model that exits, best-layer name-role probe at checkpoints relative to its exit."""
import csv, statistics as st
from collections import defaultdict
from pathlib import Path
H = Path(__file__).resolve().parent
traj = {(r['init'], r['order'], int(float(r['step']))): r for r in csv.DictReader(open(H / 'origins_trajectories.csv'))}
best = defaultdict(dict)
for r in csv.DictReader(open(H / 'runs/probe/probe_names_results.csv')):
    k = (r['init'], r['order']); t = int(r['step'])
    best[k][t] = max(best[k].get(t, 0), float(r['probe_test']))
STEPS = [0, 800, 1600, 3200, 6400, 12800, 25600, 51200]
rel = defaultdict(list); pairs = []
for k, d in best.items():
    ex = [t for t in STEPS[1:] if float(traj[(*k, t)]['C_query']) >= 0.90]
    if not ex:
        continue
    e = STEPS.index(ex[0])
    for j in range(-3, 2):
        if 0 <= e + j < len(STEPS) and STEPS[e + j] > 0:
            rel[j].append(d[STEPS[e + j]])
    if e - 1 >= 1:
        pairs.append((d[STEPS[e - 1]], d[STEPS[e]], d[0]))
print('checkpoints relative to the first exited checkpoint (0 = first exited):')
for j in sorted(rel):
    print(f'  {j:+d}: n={len(rel[j]):2d}  best-layer probe {st.mean(rel[j]):.3f}')
up = sum(b > a for a, b, _ in pairs)
print(f'paired last-before vs first-after exit: {up}/{len(pairs)} increase; mean {st.mean(a for a,_,_ in pairs):.3f} -> {st.mean(b for _,b,_ in pairs):.3f}')
below = sum(a < u for a, _, u in pairs)
print(f'last checkpoint before exit below the same model\'s untrained value: {below}/{len(pairs)}')
