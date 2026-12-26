"""forktest: is it the data or the state?

Copy one saved training state into several children, change only one thing per child (the future data
order, or one intervention), and read off whether the outcome is set by the state, by the data, or by chance.

Library-agnostic: you supply `run_child(state_path, spec) -> outcome`; forktest plans the children,
runs them, and applies pre-stated decision rules. Two kinds of outcome are supported:

- time to an event (steps until a plateau ends / a skill appears): `timing_test`
- whether an event happens (a loss spike recurs within a window): `event_test`

Statistics are the ones used in the paper's E3/E6/E7/E9 analyses (rank-ICC with a permutation test;
exact sign test; exact binomial for recurrence rates), re-implemented without scipy.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field, asdict
from typing import Callable, Sequence


# ---------------------------------------------------------------- specs

@dataclass(frozen=True)
class ChildSpec:
    name: str
    data_seed: int | None = None      # None = replay the parent's own data order
    intervention: str | None = None   # e.g. 'optreset', 'lrbump', 'reinit:att0', 'skip'
    params: dict = field(default_factory=dict)


def plan(n_fresh: int = 5, interventions: Sequence[str] = (), n_per_intervention: int = 3,
         base_seed: int = 59001, replay: bool = True) -> list[ChildSpec]:
    """Standard child set: one replay, n_fresh new data orders, and n_per_intervention children per fix."""
    out = [ChildSpec('replay')] if replay else []
    out += [ChildSpec(f'data{k}', data_seed=base_seed + k) for k in range(n_fresh)]
    for iv in interventions:
        out += [ChildSpec(f'{iv}{k}', data_seed=base_seed + k, intervention=iv) for k in range(n_per_intervention)]
    return out


def run(parents: dict[str, str], specs: Sequence[ChildSpec],
        run_child: Callable[[str, ChildSpec], float | bool | None], log: str | None = None) -> dict:
    """Run every spec from every parent state. Returns {parent: {child_name: outcome}}.
    If `log` is given, results are appended as JSON lines and already-logged pairs are skipped (resumable)."""
    done: dict = {}
    if log:
        try:
            for line in open(log):
                r = json.loads(line); done.setdefault(r['parent'], {})[r['child']] = r['outcome']
        except FileNotFoundError:
            pass
    for p, path in parents.items():
        for s in specs:
            if s.name in done.get(p, {}): continue
            y = run_child(path, s)
            done.setdefault(p, {})[s.name] = y
            if log:
                with open(log, 'a') as f: f.write(json.dumps({'parent': p, 'child': s.name, 'spec': asdict(s), 'outcome': y}) + '\n')
    return done


# ---------------------------------------------------------------- statistics

def _ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i]); r = [0.0] * len(vals); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]: j += 1
        for k in range(i, j + 1): r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def _mean(x): return sum(x) / len(x)


def rank_icc(groups: Sequence[Sequence[float]]):
    """One-way ICC(1) on pooled ranks. Returns (icc, between-group variance of mean ranks)."""
    vals = [v for g in groups for v in g]; it = iter(_ranks(vals))
    rg = [[next(it) for _ in g] for g in groups]
    k, n = len(rg[0]), len(rg); gm = _mean([v for g in rg for v in g])
    msb = k * sum((_mean(g) - gm) ** 2 for g in rg) / (n - 1)
    msw = sum(sum((x - _mean(g)) ** 2 for x in g) for g in rg) / (n * (k - 1))
    means = [_mean(g) for g in rg]; mm = _mean(means)
    return (msb - msw) / (msb + (k - 1) * msw), sum((m - mm) ** 2 for m in means) / len(means)


def icc_perm_p(groups, n_perm: int = 10000, seed: int = 0):
    """Permutation p for rank-ICC: shuffle outcomes across parents, keep group sizes."""
    icc, stat = rank_icc(groups); rng = random.Random(seed); flat = [v for g in groups for v in g]; ge = 0
    for _ in range(n_perm):
        rng.shuffle(flat); it = iter(flat)
        if rank_icc([[next(it) for _ in g] for g in groups])[1] >= stat - 1e-12: ge += 1
    return icc, (ge + 1) / (n_perm + 1)


def binom_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial p (sum of outcomes no more likely than the observed one)."""
    if n == 0: return 1.0
    pm = [math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(n + 1)]
    return min(1.0, sum(q for q in pm if q <= pm[k] * (1 + 1e-7)))


def sign_test(diffs: Sequence[float]):
    neg, pos = sum(d < 0 for d in diffs), sum(d > 0 for d in diffs)
    return neg, pos, binom_two_sided(neg, neg + pos)


def spearman(x, y):
    rx, ry = _ranks(list(x)), _ranks(list(y)); mx, my = _mean(rx), _mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float('nan')


def _median(x):
    s = sorted(x); n = len(s); return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


# ---------------------------------------------------------------- decision rules (pre-stated in the paper)

def timing_test(res: dict, fresh: Sequence[str], n_perm: int = 10000) -> dict:
    """Is time-to-event set by the state? `res[parent][child]` = remaining steps; `fresh` = new-data children.
    Reading: ICC >= 0.50 and p < .01 -> 'state'; ICC <= 0.20 and p > .05 -> 'memoryless'; else 'partial'."""
    G = [[res[p][c] for c in fresh] for p in sorted(res)]
    icc, p = icc_perm_p(G, n_perm)
    verdict = 'state' if icc >= 0.50 and p < .01 else 'memoryless' if icc <= 0.20 and p > .05 else 'partial'
    return {'icc': round(icc, 3), 'p': round(p, 4), 'parents': len(G), 'children': len(fresh), 'verdict': verdict}


def intervention_test(res: dict, control: Sequence[str], treated: Sequence[str]) -> dict:
    """Does a fix change time-to-event, and does it keep or reset the run's own clock?
    Compares per-parent medians. 'shortens'/'lengthens' if the sign test gives p < .01;
    clock 'kept' if Spearman rho >= 0.70 across parents, 'reset' if rho <= 0.30."""
    ps = sorted(res)
    c = [_median([res[p][k] for k in control]) for p in ps]; t = [_median([res[p][k] for k in treated]) for p in ps]
    neg, pos, p = sign_test([b - a for a, b in zip(c, t)]); rho = spearman(c, t)
    eff = 'shortens' if p < .01 and neg > pos else 'lengthens' if p < .01 and pos > neg else 'no clear effect'
    clock = 'kept' if rho >= 0.70 else 'reset' if rho <= 0.30 else 'partly kept'
    return {'median_change': _median([b - a for a, b in zip(c, t)]), 'shorter': neg, 'longer': pos,
            'p': round(p, 4), 'rho': round(rho, 2), 'effect': eff, 'clock': clock}


def event_test(res: dict, replay: Sequence[str], skip: Sequence[str]) -> dict:
    """Does a loss spike come back? `res[parent][child]` = True if the event recurred.
    Reading (pre-stated, E9): replay >= 70% and skip <= 30% with p < .01 -> 'data-triggered';
    both >= 70% -> 'state-determined'; both <= 30% -> 'transient'; else 'partial'.
    p: sign test over parents of (replay rate - skip rate)."""
    ps = sorted(res)
    rr = [_mean([bool(res[p][k]) for k in replay]) for p in ps]; sr = [_mean([bool(res[p][k]) for k in skip]) for p in ps]
    R, S = _mean(rr), _mean(sr); neg, pos, p = sign_test([s - r for r, s in zip(rr, sr)])
    if R >= .7 and S <= .3 and p < .01 and neg > pos: v = 'data-triggered'
    elif R >= .7 and S >= .7: v = 'state-determined'
    elif R <= .3 and S <= .3: v = 'transient'
    else: v = 'partial'
    return {'replay_rate': round(R, 3), 'skip_rate': round(S, 3), 'p': round(p, 4), 'parents': len(ps), 'verdict': v}
