"""Exact per-run interval-censored cure-mixture fit (replaces the approximate bound in survival_analysis.py).

Model: a run on the plateau at its first plateau checkpoint t0 either never exits (probability pi) or exits at a
constant rate r from t0. Per run, conditional on being on the plateau at t0:
  exit observed in (a, b]:  (1 - pi) * (exp(-r (a - t0)) - exp(-r (b - t0)))
  still not exited at c:    pi + (1 - pi) * exp(-r (c - t0))
Origins runs use their checkpoints to 51.2k and, for the 19 continued runs (E1), the 3.2k-spaced checkpoints to
102.4k. Replication seeds use their checkpoints to 51.2k (the earlier 6.4k extension of four seeds is not used:
per-seed identities were not kept in the table). Exploratory; defined after E1 was read.
"""
import json, math, os
from survival_analysis import load_origins, load_replication, on_plateau_origins, on_plateau_rep, exited, STEPS

def histories(runs, plateau, extra=None):
    out = []
    for key, traj in runs.items():
        traj = dict(traj)
        if extra and key in extra: traj.update(extra[key])
        steps = sorted(traj)
        t0 = next((s for s in steps if plateau(traj[s])), None)
        if t0 is None: continue
        prev, hit = t0, None
        for s in steps:
            if s <= t0: continue
            if exited(traj[s]): hit = s; break
            prev = s
        out.append((t0, prev, hit))          # hit None => censored at prev
    return out

def e1_extra():
    ex = {}
    base = 'runs/continuation/runs'
    for m in os.listdir(base):
        i, d = m[1:6], m[8:13]
        ex[(i, d)] = {}
        for f in os.listdir(f'{base}/{m}'):
            if f.endswith('.json'):
                j = json.load(open(f'{base}/{m}/{f}'))
                ex[(i, d)][int(j['step'])] = {'C': j['C_query'], 'em': j['event_mass'], 'col': j['collapsed'], 'rolep': j['role_p']}
    return ex

def loglik(h, pi, r):
    ll = 0.0
    for t0, a, b in h:
        if b is None:
            p = pi + (1 - pi) * math.exp(-r * (a - t0))
        else:
            p = (1 - pi) * (math.exp(-r * (a - t0)) - math.exp(-r * (b - t0)))
        ll += math.log(max(p, 1e-300))
    return ll

def profile(name, h):
    rs = [i * 2e-7 for i in range(1, 1000)]          # up to 2.0 per 10k updates
    prof = [(pi / 200, max(loglik(h, pi / 200, r) for r in rs)) for pi in range(0, 160)]
    best = max(l for _, l in prof); mle = max(prof, key=lambda x: x[1])[0]
    ok = [pi for pi, l in prof if best - l <= 1.92]
    r_hat = max(rs, key=lambda r: loglik(h, mle, r))
    n_exit = sum(b is not None for *_, b in h)
    print(f'{name}: {len(h)} runs on plateau, {n_exit} exits observed; stuck fraction MLE {mle:.3f}, '
          f'95% profile interval {min(ok):.3f}-{max(ok):.3f}; rate at MLE {r_hat*1e4:.2f} per 10k updates')
    return mle, min(ok), max(ok), r_hat

if __name__ == '__main__':
    o = histories(load_origins(), on_plateau_origins)
    oe = histories(load_origins(), on_plateau_origins, e1_extra())
    rep = histories(load_replication(), on_plateau_rep)
    profile('origins, to 51.2k', o)
    profile('origins + E1, to 102.4k', oe)
    profile('pooled (origins + E1, replication)', oe + rep)
