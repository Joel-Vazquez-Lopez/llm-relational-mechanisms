"""Figure 2 extended with E1 (76.8k, 102.4k from runs/continuation; the 45 runs exited by 51.2k are carried forward as exited, not re-measured): share of the 64 origins runs in each stage at each checkpoint (from origins_trajectories.csv). Static SVG."""
import csv
rows = list(csv.DictReader(open("origins_trajectories.csv")))
steps = [800, 1600, 3200, 6400, 12800, 25600, 51200, 76800, 102400]
def stage(r):
    c, col, em = float(r["C_query"]), float(r["collapsed"]), float(r["event_mass"])
    if c >= 0.9: return 2                      # binds roles
    if col >= 0.90 and em >= 0.95: return 1    # plateau: right event, same answer for both roles
    return 0                                   # still learning which event, or mid-transition
cnt = {s: [0, 0, 0] for s in steps}
for r in rows:
    s = int(r["step"])
    if s in cnt: cnt[s][stage(r)] += 1
import json, os
cont = sorted(os.listdir("runs/continuation/runs"))
assert len(cont) == 19
for s in (76800, 102400):
    for m in cont:
        d = json.load(open(f"runs/continuation/runs/{m}/step{s}.json"))
        cnt[s][stage(dict(C_query=d["C_query"], collapsed=d["collapsed"], event_mass=d["event_mass"]))] += 1
    cnt[s][2] += 64 - 19   # exited by 51.2k, carried forward
NAMES = [("Learning which event, or mid-exit", "#00b894"), ("Plateau: one answer for both roles", "#f47230"), ("Binds roles (strict ≥90%)", "#257de0")]
W, H, L, T, PW, PH = 720, 330, 60, 40, 600, 220
INK, MUTED, RULE = "#1f1f1f", "#5f5f5f", "#d9d9d9"
o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif"><rect width="{W}" height="{H}" fill="#fff"/>']
Y = lambda v: T + PH - v / 64 * PH
for v in (0, 16, 32, 48, 64):
    o.append(f'<line x1="{L}" x2="{L+PW}" y1="{Y(v)}" y2="{Y(v)}" stroke="{RULE}"/><text x="{L-8}" y="{Y(v)+4}" font-size="11" fill="{MUTED}" text-anchor="end">{v}</text>')
o.append(f'<text x="{L}" y="{T-16}" font-size="12.5" font-weight="bold" fill="{INK}">Runs in each stage (of 64), by training updates; 76.8k and 102.4k: the 19 continued runs</text>')
bw = PW / len(steps)
for k, s in enumerate(steps):
    x = L + k * bw + bw * 0.18; w = bw * 0.64; base = 0
    for g in (2, 1, 0):  # binds at the baseline, plateau above, learning on top
        n = cnt[s][g]
        if n:
            y0, y1 = Y(base + n), Y(base)
            o.append(f'<rect x="{x:.1f}" y="{y0+1:.1f}" width="{w:.1f}" height="{max(0,y1-y0-2):.1f}" fill="{NAMES[g][1]}" rx="2"/>')
            if n >= 4: o.append(f'<text x="{x+w/2:.1f}" y="{(y0+y1)/2+4:.1f}" font-size="11" fill="#ffffff" text-anchor="middle">{n}</text>')
        base += n
    if s == 76800: o.append(f'<line x1="{x-bw*0.18:.1f}" x2="{x-bw*0.18:.1f}" y1="{T}" y2="{T+PH}" stroke="{MUTED}" stroke-dasharray="3 3"/>')
    o.append(f'<text x="{x+w/2:.1f}" y="{T+PH+18}" font-size="11" fill="{MUTED}" text-anchor="middle">{s/1000:g}k</text>')
lx = L
for g in (2, 1, 0):
    o.append(f'<rect x="{lx}" y="{H-30}" width="12" height="12" rx="2" fill="{NAMES[g][1]}"/><text x="{lx+18}" y="{H-20}" font-size="11.5" fill="{INK}">{NAMES[g][0]}</text>')
    lx += 215
o.append("</svg>")
open("figure2_stages_e1.svg", "w").write("\n".join(o))
print({s: cnt[s] for s in steps})
