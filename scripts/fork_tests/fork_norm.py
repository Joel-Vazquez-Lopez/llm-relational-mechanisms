"""Does the weight norm at the fork predict escape order? (reviewer check after Khanh et al. 2026; exploratory,
saved states only, no training). For each fork step, per parent: squared norm of all weights and per layer, vs the
median exit step of its children (Spearman over 12 parents). Compared with the ICC of the full fork.
    python3 fork_norm.py -> runs/fork_norm.out"""
import os, statistics, torch
from scipy.stats import spearmanr
from fork_budget import SETS, HERE
P = lambda t, s: {0: f'{HERE}/runs/e13/E13/s{s}/parent0', 200: f'{HERE}/runs/e13/E13/s{s}/parent200',
                  2200: f'{HERE}/runs/e6/fork/s{s}/parent'}.get(t, f'{HERE}/runs/e7/A/s{s}/parent{t}') + '/state.pt'
out = []
for t in sorted(SETS):
    g = SETS[t]; ps = [s for s in sorted(g) if os.path.exists(P(t, s))]
    if len(ps) < 8: out.append(f'fork {t}: only {len(ps)} parent states'); continue
    med = [statistics.median(g[s]) for s in ps]; norms = {}
    for s in ps:
        st = torch.load(P(t, s), map_location='cpu', weights_only=False); sd = st.get('model', st)
        for k, v in sd.items():
            if torch.is_tensor(v) and v.is_floating_point():
                key = 'all'; norms.setdefault((s, key), 0.0); norms[(s, key)] += float((v.double() ** 2).sum())
                lay = next((p for p in k.split('.') if p.isdigit()), None)
                if lay is not None: norms.setdefault((s, f'layer{lay}'), 0.0); norms[(s, f'layer{lay}')] += float((v.double() ** 2).sum())
    keys = sorted({k for _, k in norms})
    row = []
    for k in keys:
        r = spearmanr([norms[(s, k)] for s in ps], med); row.append(f'{k} rho {r.statistic:+.2f} (p={r.pvalue:.3f})')
    out.append(f'fork {t} ({len(ps)} parents): ' + '; '.join(row))
    print(out[-1], flush=True)
open(f'{HERE}/runs/fork_norm.out', 'w').write('\n'.join(out) + '\n')
