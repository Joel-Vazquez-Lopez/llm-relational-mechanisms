"""Figure 2 (draft_v4 §6-§7), induction task.
A: agreement between copies (rank-ICC) by fork step, from runs/e13_analyse.out, runs/e7/analyse.out, runs/e6/analyse.out.
B: each parent's remaining steps with and without a change at step 2,200 (median of 3 children), runs/e7/analyse.out:
   learning rate x3 for 500 steps (order kept) and re-initialised first attention layer (order erased).
Writes figure_timing.svg. Reads only saved analysis outputs; no recomputation."""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID, BLUE, ORANGE = '#191919', '#666666', '#e6e6e6', '#257de0', '#d9730d'


def icc_by_step():
    pts = {}
    for m in re.finditer(r"fork (\d+): \{'icc': ([0-9.]+)", open(f'{HERE}/runs/e13_analyse.out').read()): pts[int(m[1])] = float(m[2])
    for m in re.finditer(r'fork (\d+): ICC ([0-9.]+)', open(f'{HERE}/runs/e7/analyse.out').read()): pts[int(m[1])] = float(m[2])
    pts[2200] = float(re.search(r'PRIMARY rank-ICC ([0-9.]+)', open(f'{HERE}/runs/e6/analyse.out').read())[1])
    return sorted(pts.items())


def partB():
    rows = [l.split() for l in open(f'{HERE}/runs/e7/analyse.out') if re.match(r's1\d\d ', l)]
    head = 'parent control optreset noise lrbump reinit1'.split()
    return [{h: (r[0] if h == 'parent' else int(r[i])) for i, h in enumerate(head)} for r in rows]


def main():
    W, H = 840, 380; svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
                            f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    t = lambda x, y, s, sz=10, c=INK2, a='middle', w='400': svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{sz}" fill="{c}" text-anchor="{a}" font-weight="{w}">{s}</text>')
    # Panel A
    x0, y0, pw, ph = 60, 50, 320, 250; X = lambda s: x0 + pw * s / 2200; Y = lambda v: y0 + ph * (1 - v)
    t(10, 22, 'A  When is the order set?', 13, INK, 'start', '600')
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        svg.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x0 + pw}" y2="{Y(v):.1f}" stroke="{GRID}"/>'); t(x0 - 8, Y(v) + 3.5, f'{v:g}', a='end')
    for s in (0, 500, 1000, 1500, 2200): t(X(s), y0 + ph + 16, f'{s:,}')
    t(x0 + pw / 2, y0 + ph + 34, 'step at which the copies were made')
    svg.append(f'<text x="18" y="{y0 + ph / 2}" font-size="10" fill="{INK2}" text-anchor="middle" transform="rotate(-90 18 {y0 + ph / 2})">agreement between copies (rank-ICC)</text>')
    svg.append(f'<line x1="{x0}" y1="{Y(0.5):.1f}" x2="{x0 + pw}" y2="{Y(0.5):.1f}" stroke="{INK2}" stroke-dasharray="4 3"/>')
    t(x0 + pw - 2, Y(0.5) + 13, 'bar for "set by the state"', 9.5, a='end')
    P = icc_by_step(); svg.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (BLUE, ' '.join(f'{X(s):.1f},{Y(v):.1f}' for s, v in P)))
    for s, v in P:
        svg.append(f'<circle cx="{X(s):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{BLUE}" stroke="#fff" stroke-width="1.2"/>'); lab = f'{v + 1e-9:.2f}'  # 0.415 -> 0.42, as in the text
        if s < 500: t(X(s) + (2 if s else 6), Y(v) + 18, lab, 9.5, INK, 'middle' if s else 'start')
        else: t(X(s) + (10 if s < 2200 else -4), Y(v) - 8, lab, 9.5, INK, 'start' if s < 2200 else 'end')
    # Panel B
    x1, pw2 = 490, 290; M = 1900; XB = lambda v: x1 + pw2 * v / M; YB = lambda v: y0 + ph * (1 - v / M)
    t(440, 22, 'B  What changes the wait, and the order?', 13, INK, 'start', '600')
    for v in (0, 500, 1000, 1500):
        svg.append(f'<line x1="{x1}" y1="{YB(v):.1f}" x2="{x1 + pw2}" y2="{YB(v):.1f}" stroke="{GRID}"/>'); t(x1 - 8, YB(v) + 3.5, f'{v:,}', a='end')
        svg.append(f'<line x1="{XB(v):.1f}" y1="{y0}" x2="{XB(v):.1f}" y2="{y0 + ph}" stroke="{GRID}"/>'); t(XB(v), y0 + ph + 16, f'{v:,}')
    svg.append(f'<line x1="{XB(0):.1f}" y1="{YB(0):.1f}" x2="{XB(M):.1f}" y2="{YB(M):.1f}" stroke="{INK2}" stroke-dasharray="4 3"/>')
    t(XB(1480), YB(1180), 'no change (diagonal)', 9.5, a='start')
    t(x1 + pw2 / 2, y0 + ph + 34, 'remaining steps without a change')
    svg.append(f'<text x="448" y="{y0 + ph / 2}" font-size="10" fill="{INK2}" text-anchor="middle" transform="rotate(-90 448 {y0 + ph / 2})">remaining steps with the change</text>')
    B = partB()
    for r in B:
        svg.append(f'<circle cx="{XB(r["control"]):.1f}" cy="{YB(r["reinit1"]):.1f}" r="4.5" fill="{ORANGE}" fill-opacity="0.85" stroke="#fff" stroke-width="1"/>')
        svg.append(f'<circle cx="{XB(r["control"]):.1f}" cy="{YB(r["lrbump"]):.1f}" r="4.5" fill="{BLUE}" fill-opacity="0.85" stroke="#fff" stroke-width="1"/>')
    ly = H - 16
    svg.append(f'<circle cx="440" cy="{ly - 4}" r="4.5" fill="{BLUE}"/>'); t(450, ly, 'learning rate ×3 for 500 steps: shorter, order kept (ρ 0.98)', 10, INK, 'start')
    svg.append(f'<circle cx="440" cy="{ly - 20}" r="4.5" fill="{ORANGE}"/>'); t(450, ly - 16, 're-initialise attention layer 1: order erased (ρ 0.01)', 10, INK, 'start')
    t(10, ly, 'Induction task, 12 runs; 5 copies per run (A), 3 per change (B; medians).', 10, INK2, 'start')
    svg.append('</svg>'); open(f'{HERE}/figure_timing.svg', 'w').write('\n'.join(svg)); print('wrote figure_timing.svg', P, len(B))


if __name__ == '__main__':
    main()
