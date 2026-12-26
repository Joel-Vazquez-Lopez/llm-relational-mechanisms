"""Figure 1: per-seed trajectories in the 16-seed replication (data parsed from replication_table.txt). Static SVG."""
import re
rows = [l.split() for l in open("replication_table.txt") if re.match(r"\s*271\d\d\s", l)]
data = {}
for r in rows:
    data.setdefault(int(r[0]), []).append((int(r[1]), float(r[2]), float(r[4]), float(r[6])))
final = {s: v[-1][1] for s, v in data.items()}
at25 = {s: v[2][1] for s, v in data.items()}
def group(s):
    if at25[s] >= 90: return 0
    if final[s] >= 50: return 1
    return 2
G = [("Binds by 25.6k", "#257de0", ""), ("Binds by 51.2k", "#f47230", "6 4"), ("Not by 51.2k", "#00b894", "2 3")]
counts = [sum(group(s) == g for s in data) for g in range(3)]
steps = [6400, 12800, 25600, 51200]
W, H, PW, PH, L, T = 1000, 320, 250, 190, 60, 50
INK, MUTED, RULE = "#1f1f1f", "#5f5f5f", "#d9d9d9"
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
def panel(x0, title, idx):
    X = lambda i: x0 + i * PW / 3
    Y = lambda v: T + PH - v / 100 * PH
    out.append(f'<text x="{x0}" y="{T-18}" font-size="13" fill="{INK}" font-weight="bold">{title}</text>')
    for v in (0, 25, 50, 75, 100):
        out.append(f'<line x1="{x0}" x2="{x0+PW}" y1="{Y(v)}" y2="{Y(v)}" stroke="{RULE}" stroke-width="1"/>')
        out.append(f'<text x="{x0-8}" y="{Y(v)+4}" font-size="11" fill="{MUTED}" text-anchor="end">{v}%</text>')
    for i, s in enumerate(steps):
        out.append(f'<text x="{X(i)}" y="{T+PH+18}" font-size="11" fill="{MUTED}" text-anchor="middle">{s//100/10:g}k</text>')
    out.append(f'<text x="{x0+PW/2}" y="{T+PH+36}" font-size="11" fill="{MUTED}" text-anchor="middle">training updates</text>')
    for g in (2, 1, 0):
        for s in sorted(data):
            if group(s) != g: continue
            pts = [(X(i), Y(p[idx])) for i, p in enumerate(data[s])]
            name, col, dash = G[g]
            d = " ".join(f"{'M' if k==0 else 'L'}{x:.1f},{y:.1f}" for k, (x, y) in enumerate(pts))
            out.append(f'<path d="{d}" fill="none" stroke="#ffffff" stroke-width="4" stroke-linejoin="round"/>')
            out.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" stroke-dasharray="{dash}" opacity="0.9"/>')
            for x, y in pts:
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
panel(L, "A. Answers from the wrong event", 3)
panel(L + PW + 80, "B. Same answer for both roles", 2)
panel(L + 2 * (PW + 80), "C. Items fully correct (strict)", 1)
# legend row (identity never colour alone: line style + label + count)
lx = L
for g, (name, col, dash) in enumerate(G):
    out.append(f'<line x1="{lx}" x2="{lx+28}" y1="{H-22}" y2="{H-22}" stroke="{col}" stroke-width="2.5" stroke-dasharray="{dash}"/>')
    out.append(f'<text x="{lx+36}" y="{H-18}" font-size="11.5" fill="{INK}">{name} (n={counts[g]})</text>')
    lx += 230
out.append("</svg>")
open("figure1_trajectories.svg", "w").write("\n".join(out))
print("groups", counts)
