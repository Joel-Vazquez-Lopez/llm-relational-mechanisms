"""E14 stage-0 gate (rules fixed in EXPERIMENTS_PLAN.md before any pilot run): does copying onset vary across seeds?

  python e14_gate.py RUNS/pilot        -> prints the verdict and writes RUNS/pilot/gate.json

Onset rule. theta = midpoint between the median over seeds of copy accuracy at step 100 and the median at the final
step; computed once over all seeds before any seed's onset is read. A seed's onset is the first of two consecutive
evaluations with copy accuracy >= theta; censored if there is none.
Gate: proceed to the fork test only if (1) every seed has an onset, (2) the coefficient of variation of onset steps
is >= 0.20, and (3) theta - median accuracy at step 100 >= 0.20 (a real rise, not noise; if not, no seed has an
onset). Otherwise stop and report.
Descriptive: each seed's rise width (steps from 10% to 90% of its own rise), to judge whether onset is abrupt.
"""
import json, statistics, sys
from pathlib import Path


def load(d):
    return [json.loads(l) for l in open(d / 'eval.jsonl') if l.strip()]


def main(root):
    root = Path(root); seeds = sorted(p for p in root.iterdir() if (p / 'eval.jsonl').exists() and (p / 'done').exists())  # finished seeds only
    runs = {p.name: load(p) for p in seeds}; final = min(r[-1]['step'] for r in runs.values())
    at = lambda r, s: next(e['copy_acc'] for e in r if e['step'] == s)
    lo = statistics.median(at(r, 100) for r in runs.values()); hi = statistics.median(at(r, final) for r in runs.values())
    theta = (lo + hi) / 2; onset, width = {}, {}
    for k, r in runs.items():
        a = [(e['step'], e['copy_acc']) for e in r if e['step'] <= final]
        onset[k] = next((s for (s, x), (_, y) in zip(a, a[1:]) if x >= theta and y >= theta), None)
        base, top = at(r, 100), max(x for _, x in a)
        if top - base > 0.05:
            s10 = next(s for s, x in a if x >= base + 0.1 * (top - base)); s90 = next(s for s, x in a if x >= base + 0.9 * (top - base))
            width[k] = s90 - s10
    if theta - lo < 0.20: onset = {k: None for k in onset}  # no real rise: no seed has an onset
    got = [v for v in onset.values() if v is not None]
    cv = statistics.pstdev(got) / statistics.mean(got) if len(got) > 1 else 0.0
    ok = dict(no_censoring=len(got) == len(runs), cv_ge_020=cv >= 0.20, real_rise=theta - lo >= 0.20)
    out = dict(seeds=len(runs), final_step=final, acc_step100_median=lo, acc_final_median=hi, theta=round(theta, 4),
               onset=onset, onset_cv=round(cv, 3), rise_width=width, checks=ok,
               verdict='PROCEED to the fork test' if all(ok.values()) else 'STOP and report (gate not met)')
    (root / 'gate.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
