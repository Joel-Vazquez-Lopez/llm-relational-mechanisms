"""Figure: remaining time to plateau exit for forked children, E3 (binding) and E6 (induction).
One row per parent, ordered by the children's median; filled dots = children 1-5 (new data orders), ring = replay
child (parent's own order), triangle at the right edge = still on the plateau at the cap (censored).
Writes figure_fork.svg. Data from analyse_fork's exit rule (E3) and runs/e6 (E6)."""
import json, os
from math import inf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, BLUE = '#191919', '#666666', '#e6e6e6', '#257de0'


def e3():
    base, start = f'{HERE}/runs/fork/runs', 25600
    out = {}
    for p in sorted(os.listdir(base)):
        rem = []
        for k in range(6):
            d = f'{base}/{p}/c{k}'; ex = inf
            for s in sorted(int(f[4:-5]) for f in os.listdir(d) if f.startswith('step') and f.endswith('.json')):
                if s > start and json.load(open(f'{d}/step{s}.json'))['C_query'] >= 0.90: ex = s; break
            rem.append(ex - start)
        out[p.replace('_', ' ')] = rem
    return out, 51200


def e6():
    R = f'{HERE}/runs/e6'; F = json.load(open(f'{R}/frozen.json'))['F']
    out = {}
    for s in json.load(open(f'{R}/fork/parents.json'))['parents']:
        rem = []
        for k in range(6):
            ex = inf
            for l in open(f'{R}/fork/s{s}/c{k}/eval.jsonl'):
                x = json.loads(l)
                if x['copy_acc'] >= 0.80: ex = x['step']; break
            rem.append(ex - F)
        out[f'seed {s}'] = rem
    return out, json.load(open(f'{R}/frozen.json'))['cap'] - F


def panel(svg, x0, y0, w, h, data, cap, title, unit, ticks):
    rows = sorted(data, key=lambda p: (np.median([v if v < inf else cap * 2 for v in data[p][1:]]), p))
    n = len(rows); lx = 118; pw = w - lx - 16; dy = (h - 60) / n
    X = lambda v: x0 + lx + pw * min(v, cap) / cap
    svg.append(f'<text x="{x0}" y="{y0 + 14}" font-size="13" font-weight="600" fill="{INK}">{title}</text>')
    for t in ticks:
        svg.append(f'<line x1="{X(t):.1f}" y1="{y0 + 28}" x2="{X(t):.1f}" y2="{y0 + 28 + n * dy}" stroke="{GRID}"/>')
        svg.append(f'<text x="{X(t):.1f}" y="{y0 + 44 + n * dy}" font-size="10" fill="{INK2}" text-anchor="middle">{(f"{t/1000:g}k" if t else "0") if unit == "k" else t}</text>')
    svg.append(f'<text x="{x0 + lx + pw / 2:.1f}" y="{y0 + 58 + n * dy}" font-size="10.5" fill="{INK2}" text-anchor="middle">updates after the fork until exit</text>')
    for i, p in enumerate(rows):
        y = y0 + 28 + (i + 0.5) * dy
        svg.append(f'<text x="{x0 + lx - 8}" y="{y + 3.5:.1f}" font-size="10" fill="{INK2}" text-anchor="end">{p}</text>')
        r = data[p]
        for k, v in enumerate(r):
            jit = (k - 2.5) * 0.9  # tiny vertical spread so tied children stay visible
            if v == inf:
                cx = X(cap) + 6; svg.append(f'<path d="M{cx - 4:.1f},{y - 4 + jit:.1f} L{cx + 4:.1f},{y + jit:.1f} L{cx - 4:.1f},{y + 4 + jit:.1f} Z" fill="{"none" if k == 0 else INK2}" stroke="{INK2}" stroke-width="1.2"/>')
            elif k == 0:
                svg.append(f'<circle cx="{X(v):.1f}" cy="{y + jit:.1f}" r="5" fill="none" stroke="{INK}" stroke-width="1.4"/>')
            else:
                svg.append(f'<circle cx="{X(v):.1f}" cy="{y + jit:.1f}" r="4" fill="{BLUE}" fill-opacity="0.75" stroke="#ffffff" stroke-width="1"/>')


def main():
    W, H = 840, 430
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    d3, c3 = e3(); d6, c6 = e6()
    panel(svg, 10, 10, 400, 380, d3, c3, 'A  Role binding (E3), 12 plateau runs', 'k', [0, 12800, 25600, 38400, 51200])
    panel(svg, 425, 10, 395, 380, d6, c6, 'B  Induction (E6), 12 plateau runs', '', [0, 1200, 2400, 3600])
    ly = H - 18
    svg.append(f'<circle cx="30" cy="{ly}" r="4" fill="{BLUE}" fill-opacity="0.75"/><text x="40" y="{ly + 4}" font-size="10.5" fill="{INK}">5 copies on new data orders</text>')
    svg.append(f'<circle cx="230" cy="{ly}" r="5" fill="none" stroke="{INK}" stroke-width="1.4"/><text x="241" y="{ly + 4}" font-size="10.5" fill="{INK}">copy replaying the parent\'s own order</text>')
    svg.append(f'<path d="M466,{ly - 4} L474,{ly} L466,{ly + 4} Z" fill="{INK2}"/><text x="482" y="{ly + 4}" font-size="10.5" fill="{INK}">still on the plateau at the cap</text>')
    svg.append('</svg>')
    open(f'{HERE}/figure_fork.svg', 'w').write('\n'.join(svg)); print('wrote figure_fork.svg')


if __name__ == '__main__':
    main()
