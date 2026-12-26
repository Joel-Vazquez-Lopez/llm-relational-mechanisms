"""
Are the models that are still stuck at the end of training a different kind of model, or the same kind, observed
too early? Survival analysis of plateau exit, on results already extracted (read-only):

  origins_trajectories.csv   64 models (8 initialisations x 8 data orders), checkpoints 0 .. 51,200
  replication_table.txt      16 seeds, checkpoints 6,400 .. 51,200

Checkpoints double (…, 12.8k, 25.6k, 51.2k), so an exit time is only known to lie between two checkpoints
(interval-censored), and a model that has not exited by 51.2k is right-censored, not "failed".

Tests
  1. Discrete hazard per interval: P(exit in interval | on the plateau at its start). A trap shows up as a hazard that
     falls towards zero; a single slow population as a hazard that stays flat or rises.
  2. Signature test: among models on the plateau at 25.6k, compare the ones that exit by 51.2k with the ones that do
     not, on every plateau measure (permutation test). Indistinguishable signatures are what censoring predicts.
  3. Forecast: under a constant hazard per doubling of training, how many of the stuck models should exit by 102.4k?
     This is a prediction for the continuation run, written down before it is run.

Exploratory analysis; nothing here was pre-registered.
"""
import csv
import math
import random
import re
from collections import defaultdict

random.seed(2026)
HERE = __file__.rsplit('/', 1)[0]
STEPS = [800, 1600, 3200, 6400, 12800, 25600, 51200]

# ── load ──────────────────────────────────────────────────────────────────────
def load_origins():
    runs = defaultdict(dict)
    for r in csv.DictReader(open(f'{HERE}/origins_trajectories.csv')):
        s = int(float(r['step']))
        runs[(r['init'], r['order'])][s] = {
            'C': float(r['C_query']),
            'em': float(r['event_mass']),
            'rolep': float(r['role_p']),
            'col': float(r['collapsed']),
        }
    return runs


def load_replication():
    runs = defaultdict(dict)
    for line in open(f'{HERE}/replication_table.txt'):
        m = re.match(r'\s*(\d{5})\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', line)
        if not m:
            continue
        seed, step, C, acc4, col, rev, wev = m.groups()
        runs[seed][int(step)] = {'C': float(C) / 100, 'col': float(col) / 100, 'wev': float(wev) / 100}
    return runs


# ── stages ────────────────────────────────────────────────────────────────────
def exited(p):
    return p['C'] >= 0.90


def on_plateau_origins(p):
    # Event chosen (event mass high) but no role discrimination (same participant for both roles).
    return p['em'] >= 0.95 and p['col'] >= 0.90 and not exited(p)


def on_plateau_rep(p):
    return p['col'] >= 0.90 and not exited(p)


def exit_interval(traj, steps):
    """(last checkpoint before exit, first checkpoint after exit) or (last checkpoint, None) if censored."""
    prev = 0
    for s in steps:
        if s in traj and exited(traj[s]):
            return prev, s
        if s in traj:
            prev = s
    return prev, None


# ── 1. discrete hazard ────────────────────────────────────────────────────────
def hazard(runs, plateau, steps):
    rows = []
    for a, b in zip(steps, steps[1:]):
        at_risk = [k for k, t in runs.items() if a in t and plateau(t[a])]
        out = [k for k in at_risk if b in runs[k] and exited(runs[k][b])]
        rows.append((a, b, len(at_risk), len(out)))
    return rows


def rate(h, length):
    """Constant exit rate per update that gives probability h over an interval of this many updates."""
    return -math.log(1 - h) / length if h < 1 else float('inf')


def print_hazard(name, rows):
    print(f'\n{name}: P(exit by next checkpoint | on plateau now)')
    print(f'  {"interval":>16} {"at risk":>8} {"exit":>5} {"hazard":>7}   95% CI (Wilson)   rate per 10k updates')
    for a, b, n, k in rows:
        if n == 0:
            continue
        lo, hi = wilson(k, n)
        r = rate(k / n, b - a) * 1e4
        rlo, rhi = rate(lo, b - a) * 1e4, rate(hi, b - a) * 1e4
        print(f'  {a:>7}–{b:<8} {n:>8} {k:>5} {k / n:>7.2f}   [{lo:.2f}, {hi:.2f}]      {r:.2f} [{rlo:.2f}, {rhi:.2f}]')


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


# ── 2. signature test at 25.6k ────────────────────────────────────────────────
def signature_test(runs, plateau, keys):
    at = [k for k, t in runs.items() if 25600 in t and plateau(t[25600])]
    late = [k for k in at if exited(runs[k][51200])]
    stuck = [k for k in at if not exited(runs[k][51200])]
    print(f'\nModels on the plateau at 25.6k: {len(at)}  (exit by 51.2k: {len(late)}, still stuck: {len(stuck)})')
    print(f'  {"measure at 25.6k":>22} {"later exit":>11} {"stuck":>9} {"diff":>8}  permutation p')
    out = {}
    for key in keys:
        a = [runs[k][25600][key] for k in late]
        b = [runs[k][25600][key] for k in stuck]
        if not a or not b:
            continue
        obs = mean(a) - mean(b)
        pool = a + b
        hits = 0
        n_perm = 20000
        for _ in range(n_perm):
            random.shuffle(pool)
            if abs(mean(pool[: len(a)]) - mean(pool[len(a):])) >= abs(obs) - 1e-12:
                hits += 1
        p = (hits + 1) / (n_perm + 1)
        out[key] = (mean(a), mean(b), obs, p)
        print(f'  {key:>22} {mean(a):>11.4f} {mean(b):>9.4f} {obs:>+8.4f}  {p:.3f}')
    return late, stuck, out


def mean(x):
    return sum(x) / len(x)


# ── 3. forecast for the continuation run ──────────────────────────────────────
def forecast(rows, n_stuck, label):
    """Constant exit rate per update, estimated from 12.8k on (exits / plateau-updates at risk, interval-weighted)."""
    late_rows = [(a, b, n, k) for a, b, n, k in rows if a >= 12800 and n > 0]
    # Maximum-likelihood rate for interval-censored exponential exits within each interval:
    # solve sum_i k_i * L_i * e^{-r L_i} / (1 - e^{-r L_i}) = sum_i (n_i - k_i) * L_i  by bisection.
    def score(r):
        return sum(k * (b - a) * math.exp(-r * (b - a)) / (1 - math.exp(-r * (b - a))) - (n - k) * (b - a)
                   for a, b, n, k in late_rows)
    lo_r, hi_r = 1e-9, 1e-2
    for _ in range(200):
        mid = (lo_r + hi_r) / 2
        lo_r, hi_r = (mid, hi_r) if score(mid) > 0 else (lo_r, mid)
    r = (lo_r + hi_r) / 2
    # Bootstrap over models at risk for an interval on the rate.
    units = [(a, b, 1 if i < k else 0) for a, b, n, k in late_rows for i in range(n)]
    boots = []
    for _ in range(2000):
        sample = [random.choice(units) for _ in units]
        agg = defaultdict(lambda: [0, 0])
        for a, b, e in sample:
            agg[(a, b)][0] += 1
            agg[(a, b)][1] += e
        rows_b = [(a, b, n, k) for (a, b), (n, k) in agg.items()]
        def sc(x):
            return sum(k * (b - a) * math.exp(-x * (b - a)) / (1 - math.exp(-x * (b - a))) - (n - k) * (b - a)
                       for a, b, n, k in rows_b)
        l, h = 1e-9, 1e-2
        for _ in range(100):
            m = (l + h) / 2
            l, h = (m, h) if sc(m) > 0 else (l, m)
        boots.append((l + h) / 2)
    boots.sort()
    rlo, rhi = boots[50], boots[1949]
    print(f'\n{label}: constant exit rate from 12.8k = {r * 1e4:.2f} per 10k updates [{rlo * 1e4:.2f}, {rhi * 1e4:.2f}]'
          f'  (mean wait on the plateau ≈ {1 / r / 1000:.0f}k updates)')
    print(f'  Forecast for continuing the {n_stuck} stuck models from 51.2k (same population, constant rate):')
    for extra, step in [(51200, '102.4k'), (153600, '204.8k')]:
        f = lambda x: n_stuck * (1 - math.exp(-x * extra))
        print(f'    exit by {step}: {f(r):.1f} of {n_stuck} expected  (95% range {f(rlo):.1f}–{f(rhi):.1f});'
              f' a trap predicts ~0.')


if __name__ == '__main__':
    origins = load_origins()
    rep = load_replication()

    print('=' * 78)
    print('ORIGINS cohort: 64 models')
    ex = [exit_interval(t, STEPS) for t in origins.values()]
    print('  exit intervals:', sorted(((a, b) for a, b in ex), key=lambda x: (x[1] is None, x[1] or 0, x[0])).__len__(), 'models')
    counts = defaultdict(int)
    for a, b in ex:
        counts[b] += 1
    for b in STEPS + [None]:
        if counts[b]:
            print(f'    first seen exited at {b if b else "not by 51.2k (censored)"}: {counts[b]}')
    rows_o = hazard(origins, on_plateau_origins, STEPS)
    print_hazard('Origins hazard', rows_o)
    late_o, stuck_o, _ = signature_test(origins, on_plateau_origins, ['em', 'rolep', 'col', 'C'])
    forecast(rows_o, len(stuck_o), 'Origins')

    print('\n' + '=' * 78)
    print('REPLICATION cohort: 16 seeds')
    steps_r = [6400, 12800, 25600, 51200]
    rows_r = hazard(rep, on_plateau_rep, steps_r)
    print_hazard('Replication hazard', rows_r)
    late_r, stuck_r, _ = signature_test(rep, on_plateau_rep, ['col', 'wev', 'C'])
    forecast(rows_r, len(stuck_r), 'Replication')

    print('\n' + '=' * 78)
    print('POOLED (both cohorts, plateau-at-risk counts from 12.8k on)')
    pooled = [(a, b, n1 + n2, k1 + k2) for (a, b, n1, k1), (_, _, n2, k2) in zip(rows_o[-3:], rows_r[-3:])]
    print_hazard('Pooled hazard', pooled)
    forecast(pooled, len(stuck_o) + len(stuck_r), 'Pooled')


# ── 4. how large a permanently stuck subgroup is compatible with the data? ───
def cure_profile(rows):
    """Mixture: a fraction pi never exits; the rest exit at constant rate r. Profile likelihood over pi."""
    late = [(a, b, n, k) for a, b, n, k in rows if a >= 12800 and n > 0]
    # Individual at-risk histories are needed for an exact mixture likelihood; approximate with the
    # sequential at-risk table: among those at risk at a, the share still 'curable' is updated by Bayes.
    def loglik(pi, r):
        ll, cur = 0.0, 1 - pi  # share of the at-risk pool that can still exit, at the first interval
        for a, b, n, k in late:
            p_exit = cur * (1 - math.exp(-r * (b - a)))
            p_exit = min(max(p_exit, 1e-12), 1 - 1e-12)
            ll += k * math.log(p_exit) + (n - k) * math.log(1 - p_exit)
            stay_cur = cur * math.exp(-r * (b - a))
            cur = stay_cur / (stay_cur + (1 - cur))
        return ll
    grid_r = [i * 1e-6 for i in range(1, 400)]
    prof = [(pi / 100, max(loglik(pi / 100, r) for r in grid_r)) for pi in range(0, 90)]
    best = max(l for _, l in prof)
    ok = [pi for pi, l in prof if best - l <= 1.92]  # 95% profile-likelihood interval
    mle = max(prof, key=lambda x: x[1])[0]
    print(f'  Permanently stuck fraction (among plateau models at 12.8k): best estimate {mle:.2f},'
          f' 95% interval {min(ok):.2f}–{max(ok):.2f}')


if __name__ == '__main__':
    print('\n' + '=' * 78)
    print('MIXTURE CHECK (pooled)')
    o, r = load_origins(), load_replication()
    ro, rr = hazard(o, on_plateau_origins, STEPS), hazard(r, on_plateau_rep, [6400, 12800, 25600, 51200])
    cure_profile([(a, b, n1 + n2, k1 + k2) for (a, b, n1, k1), (_, _, n2, k2) in zip(ro[-3:], rr[-3:])])
    # The earlier direct test: 4 stuck replication seeds continued for 6,400 updates, 1 resumed.
    p = 1 - math.exp(-0.30e-4 * 6400)
    print(f'  Earlier continuation test (4 models, +6,400 updates): expected {4 * p:.1f} exits at the pooled rate;'
          f' P(at least 1) = {1 - (1 - p) ** 4:.2f}; observed 1.')
