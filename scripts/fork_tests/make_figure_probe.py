"""Figure: role decodability at the participants, aligned to each run's exit (E2b). Static SVG, one series."""
import csv, statistics as st
from collections import defaultdict
traj = {(r['init'], r['order'], int(float(r['step']))): r for r in csv.DictReader(open('origins_trajectories.csv'))}
best = defaultdict(dict)
for r in csv.DictReader(open('runs/probe/probe_names_results.csv')):
    k = (r['init'], r['order']); t = int(r['step']); best[k][t] = max(best[k].get(t, 0), float(r['probe_test']))
STEPS = [0, 800, 1600, 3200, 6400, 12800, 25600, 51200]
lines, rel = [], defaultdict(list)
for k, d in best.items():
    ex = [t for t in STEPS[1:] if float(traj[(*k, t)]['C_query']) >= 0.90]
    if not ex: continue
    e = STEPS.index(ex[0]); pts = []
    for j in range(-3, 2):
        if 1 <= e + j < len(STEPS): pts.append((j, d[STEPS[e + j]])); rel[j].append(d[STEPS[e + j]])
    lines.append(pts)
untrained = st.mean(d[0] for d in best.values())
W, H, L, T, PW, PH = 560, 300, 64, 44, 440, 200
INK, MUTED, RULE, BLUE, PALE = '#1f1f1f', '#5f5f5f', '#d9d9d9', '#257de0', '#257de033'
X = lambda j: L + (j + 3) / 4 * PW
Y = lambda v: T + PH - (v - 0.4) / 0.6 * PH
o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif"><rect width="{W}" height="{H}" fill="#fff"/>',
     f'<text x="{L}" y="{T-20}" font-size="12.5" font-weight="bold" fill="{INK}">Role (agent/patient) decodable at each participant, around the exit</text>']
for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    o.append(f'<line x1="{L}" x2="{L+PW}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{RULE}"/><text x="{L-8}" y="{Y(v)+4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v:.1f}</text>')
for v, lab in ((untrained, f'untrained network ({untrained:.2f})'), (0.5, 'chance / shuffled labels')):
    o.append(f'<line x1="{L}" x2="{L+PW}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{MUTED}" stroke-dasharray="4 4"/><text x="{L+PW-4}" y="{Y(v)-5:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{lab}</text>')
for pts in lines:
    o.append('<polyline fill="none" stroke="' + PALE + '" stroke-width="1" points="' + ' '.join(f'{X(j):.1f},{Y(v):.1f}' for j, v in pts) + '"/>')
mean = [(j, st.mean(rel[j])) for j in sorted(rel)]
o.append('<polyline fill="none" stroke="' + BLUE + '" stroke-width="2" points="' + ' '.join(f'{X(j):.1f},{Y(v):.1f}' for j, v in mean) + '"/>')
for j, v in mean:
    o.append(f'<circle cx="{X(j):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{BLUE}" stroke="#fff" stroke-width="2"><title>{v:.3f} (n={len(rel[j])})</title></circle>')
    o.append(f'<text x="{X(j):.1f}" y="{Y(v)-10:.1f}" font-size="11" fill="{INK}" text-anchor="middle">{v:.2f}</text>')
for j in range(-3, 2):
    lab = 'first exited' if j == 0 else f'{j:+d}'
    o.append(f'<text x="{X(j):.1f}" y="{T+PH+18}" font-size="11" fill="{MUTED}" text-anchor="middle">{lab}</text>')
o.append(f'<text x="{L+PW/2}" y="{T+PH+38}" font-size="11" fill="{MUTED}" text-anchor="middle">Checkpoint relative to the run\'s first exited checkpoint (spacing doubles)</text>')
o.append(f'<text transform="translate(16,{T+PH/2}) rotate(-90)" font-size="11" fill="{MUTED}" text-anchor="middle">Held-out probe accuracy (best layer)</text>')
o.append('</svg>')
open('figure3_probe_exit.svg', 'w').write('\n'.join(o))
print(len(lines), 'runs;', [(j, round(v, 3), len(rel[j])) for j, v in mean])
