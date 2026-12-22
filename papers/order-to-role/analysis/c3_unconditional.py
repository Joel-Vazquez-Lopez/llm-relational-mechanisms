"""Exploratory unconditional C3 on stored test-set-0 transplants (no inference).

    python papers/order-to-role/analysis/c3_unconditional.py results


Role coefficient under ordinary questions vs the failing question, using ALL failing-question
items, plus the frozen-style wrong-only and the correct-only strata. Same within-(base, slot)
OLS on order/function/role as c3_selection_control.py (source-slot nuisance omitted, as there).
2,000 name-pair-family bootstrap draws, seed 2026, paired across files by family.
"""
import glob, json, random, sys
from collections import defaultdict
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else '.'
MODELS = [('Gemma', 'google__gemma-4-31B-it'), ('Qwen3.8', 'Qwen__Qwen3.8-27B'),
          ('phi-4', 'microsoft__phi-4'), ('OLMo', 'allenai__Olmo-3.1-32B-Instruct'),
          ('Granite', 'ibm-granite__granite-4.2-30b'),
          ('Llama 70B', 'meta-llama__Llama-3.3-70B-Instruct'), ('Qwen2.5 72B', 'Qwen__Qwen2.5-72B-Instruct')]


def load(pattern):
    fs = sorted(glob.glob(f'{D}/{pattern}'))
    assert len(fs) == 1, (pattern, fs)
    d = json.load(open(fs[0]))
    assert len(d['layers']) == 1
    return d['records']


def moments(recs, fam_index):
    groups = defaultdict(list)
    for r in recs:
        groups[r['base_id'], r['k']].append(r)
    F = len(fam_index)
    aa, bb = np.zeros((F, 3, 3)), np.zeros((F, 3))
    for g in groups.values():
        x = np.array([[r['x'][c] for c in ('order', 'function', 'role')] for r in g], float)
        y = np.array([r['y'][0] for r in g], float)
        x -= x.mean(0); y -= y.mean()
        f = fam_index[g[0]['family_id']]
        aa[f] += x.T @ x; bb[f] += x.T @ y
    return aa, bb


def boot_role(aa, bb, W):
    A = np.einsum('bf,fij->bij', W, aa); B = W @ bb
    est = np.linalg.solve(aa.sum(0), bb.sum(0))[2]
    bs = np.linalg.solve(A, B[..., None])[..., 0][:, 2]
    return est, bs


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5]); return lo, hi


rows = []
for name, slug in MODELS:
    ordr = load(f'otr03_{slug}_test0_2*.json')
    fail = [r for r in load(f'otr03_{slug}_test0_aq_*.json') if r['role_asked'] == 'agent']
    fams = sorted({r['family_id'] for r in ordr} | {r['family_id'] for r in fail})
    idx = {f: i for i, f in enumerate(fams)}
    rng = random.Random(2026)
    W = np.array([[0] * len(fams)] * 0, float)
    draws = [[rng.randrange(len(fams)) for _ in fams] for _ in range(2000)]
    W = np.array([np.bincount(d, minlength=len(fams)) for d in draws], float)
    sets = {'ord': ordr, 'fail_all': fail,
            'fail_wrong': [r for r in fail if r['base_correct'] is False],
            'fail_correct': [r for r in fail if r['base_correct'] is True]}
    est, bs = {}, {}
    for k, s in sets.items():
        est[k], bs[k] = boot_role(*moments(s, idx), W)
    row = dict(model=name, n_fail=len({r['base_id'] for r in fail}),
               n_wrong=len({r['base_id'] for r in sets['fail_wrong']}))
    for k in sets:
        row[k] = est[k]; row[k + '_ci'] = ci(bs[k])
    for k in ('fail_all', 'fail_wrong'):
        row['ord_minus_' + k] = est['ord'] - est[k]; row['ord_minus_' + k + '_ci'] = ci(bs['ord'] - bs[k])
    rows.append(row)

fmt = lambda v, c: f"{v:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}]"
print('model | ordinary | failing ALL | failing wrong | failing correct | ord-all | ord-wrong | n bases (wrong)')
for r in rows:
    print(' | '.join([r['model'], fmt(r['ord'], r['ord_ci']), fmt(r['fail_all'], r['fail_all_ci']),
                      fmt(r['fail_wrong'], r['fail_wrong_ci']), fmt(r['fail_correct'], r['fail_correct_ci']),
                      fmt(r['ord_minus_fail_all'], r['ord_minus_fail_all_ci']),
                      fmt(r['ord_minus_fail_wrong'], r['ord_minus_fail_wrong_ci']),
                      f"{r['n_fail']} ({r['n_wrong']})"]))
json.dump(rows, open(f'{D}/c3_unconditional_test0.json', 'w'), indent=1, default=float)

# table for the paper repository
import csv, pathlib
out = pathlib.Path(__file__).resolve().parents[1] / 'results' / 'tables' / 'test0_c3_unconditional.csv'
with open(out, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['model', 'role_ordinary', 'ci_lo', 'ci_hi', 'role_failing_all', 'ci_lo', 'ci_hi',
                'role_failing_wrong', 'ci_lo', 'ci_hi', 'role_failing_correct', 'ci_lo', 'ci_hi',
                'ordinary_minus_failing_all', 'ci_lo', 'ci_hi', 'ordinary_minus_failing_wrong', 'ci_lo', 'ci_hi',
                'n_failing_bases', 'n_wrong_bases'])
    for r in rows:
        w.writerow([r['model']] + [round(float(x), 4) for k in ('ord', 'fail_all', 'fail_wrong', 'fail_correct',
                    'ord_minus_fail_all', 'ord_minus_fail_wrong') for x in (r[k], *r[k + '_ci'])]
                   + [r['n_fail'], r['n_wrong']])
print('wrote', out)
